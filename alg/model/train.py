"""Training entry: encoder load, Accelerate, warmup, alternating calibration/sprint."""

import os

import torch
from accelerate import Accelerator
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import Config
from .dataset import MultiPerspectiveDataset, make_collate_fn
from .models import MetaGatingNetwork
from .trainer import MetaPMSTrainer


def pretrain_meta_net(trainer, dataloader, epochs=1, accelerator=None):
    """Warm-starts the meta-net with calibration-only steps."""
    if accelerator is None or accelerator.is_main_process:
        print("\n>>> Starting Meta-Net Pre-training (Warm-up)...")
    for epoch in range(epochs):
        loss_sum = 0
        pbar = tqdm(
            dataloader,
            desc=f"Warmup Epoch {epoch + 1}",
            disable=accelerator is not None and not accelerator.is_local_main_process,
        )
        for batch in pbar:
            loss = trainer.calibration_step(batch, tau_meta=2.0)
            loss_sum += loss
            pbar.set_postfix({"meta_loss": loss_sum / (pbar.n + 1)})
    if accelerator is None or accelerator.is_main_process:
        print(">>> Warm-up Complete.\n")


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device_for_encoder = f"cuda:{local_rank}"

    print(f"[Rank {local_rank}] Loading text encoder on {device_for_encoder}...")
    text_encoder = SentenceTransformer(
        Config.sentence_bert_path,
        tokenizer_kwargs={"padding_side": "left"},
        device=device_for_encoder,
    )
    for param in text_encoder.parameters():
        param.requires_grad = False
    text_encoder.eval()

    accelerator = Accelerator()
    device = accelerator.device

    if accelerator.is_main_process:
        print(f"Device: {device}")
        if not os.path.exists(Config.OUTPUT_DIR):
            os.makedirs(Config.OUTPUT_DIR)

    if accelerator.is_main_process:
        print("Loading Tokenizers...")
    tokenizer = AutoTokenizer.from_pretrained(Config.STUDENT_MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = MultiPerspectiveDataset(
        Config.DATA_PATH,
        tokenizer,
        Config.MAX_SEQ_LEN,
        num_perspectives=Config.NUM_PERSPECTIVES,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        collate_fn=make_collate_fn(Config.NUM_PERSPECTIVES),
    )

    if accelerator.is_main_process:
        print("Initializing Student Model...")

    student_model = AutoModelForCausalLM.from_pretrained(
        Config.STUDENT_MODEL_PATH,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    student_model.config.use_cache = False
    student_model.gradient_checkpointing_enable()
    accelerator.print("Student model loaded.")

    if accelerator.is_main_process:
        print("Initializing Meta-Gating Network...")
    meta_net = MetaGatingNetwork(
        hidden_dim=Config.HIDDEN_DIM,
        num_perspectives=Config.NUM_PERSPECTIVES,
        initial_bias=Config.INITIAL_BIAS,
    ).to(device)

    trainer = MetaPMSTrainer(
        student_model,
        meta_net,
        text_encoder,
        device,
        accelerator=accelerator,
    )

    student_model, trainer.opt_student, dataloader = accelerator.prepare(
        student_model,
        trainer.opt_student,
        dataloader,
    )

    trainer.student = student_model

    pretrain_meta_net(trainer, dataloader, epochs=1, accelerator=accelerator)

    if accelerator.is_main_process:
        print(">>> Starting Online Distillation...")
    global_step = 0

    for epoch in range(Config.EPOCHS):
        current_temp = Config.TEMP_START - (Config.TEMP_START - Config.TEMP_END) * (
            epoch / Config.EPOCHS
        )

        pbar = tqdm(
            dataloader,
            desc=f"Epoch {epoch + 1} (T={current_temp:.2f})",
            disable=not accelerator.is_local_main_process,
        )

        for batch in pbar:
            global_step += 1

            if global_step % Config.CALIBRATE_PERIOD == 0:
                loss_val = trainer.calibration_step(batch, tau_meta=1.0)
                pbar.set_postfix({"mode": "calib", "meta_loss": loss_val})
            else:
                loss_val = trainer.sprint_step(batch, temperature=current_temp)
                pbar.set_postfix({"mode": "sprint", "stu_loss": loss_val})

        if accelerator.is_main_process:
            save_path = os.path.join(Config.OUTPUT_DIR, f"checkpoint-epoch-{epoch + 1}")
            os.makedirs(save_path, exist_ok=True)

            unwrapped_student = accelerator.unwrap_model(student_model)
            unwrapped_student.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)

            unwrapped_meta = accelerator.unwrap_model(meta_net)
            torch.save(unwrapped_meta.state_dict(), os.path.join(save_path, "meta_net.pt"))

    if accelerator.is_main_process:
        print("Training Finished!")


if __name__ == "__main__":
    main()
