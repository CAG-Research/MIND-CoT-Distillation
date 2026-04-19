"""Meta-PMS trainer: calibration (ListNet) and sprint (weighted SFT + MCC)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config


class MetaPMSTrainer:
    """Alternates meta-net calibration with student updates on top-k perspectives."""

    def __init__(self, student_model, meta_net, text_encoder, device, accelerator):
        self.student = student_model
        self.meta_net = meta_net
        self.text_encoder = text_encoder
        self.device = device
        self.accelerator = accelerator

        self.K = Config.NUM_PERSPECTIVES
        self.top_k = Config.TOP_K

        self.opt_student = torch.optim.AdamW(
            student_model.parameters(), lr=Config.LEARNING_RATE_STUDENT
        )
        self.opt_meta = torch.optim.AdamW(
            meta_net.parameters(), lr=Config.LEARNING_RATE_META
        )

        self.ce_loss_none = nn.CrossEntropyLoss(reduction="none", ignore_index=-100)

    def get_embeddings(self, raw_q, raw_cots, encode_batch_size=4):
        """Encodes questions and per-perspective CoTs with the frozen text encoder."""
        q_instruct = (
            "Instruct: Given a math problem, find the most relevant and correct reasoning process\n"
            "Query: "
        )

        self.text_encoder.eval()

        with torch.no_grad():
            try:
                encoder_device = next(self.text_encoder.parameters()).device
            except StopIteration:
                encoder_device = self.device

            q_texts = [q_instruct + q for q in raw_q]

            q_emb_chunks = []
            for i in range(0, len(q_texts), encode_batch_size):
                batch_texts = q_texts[i : i + encode_batch_size]
                batch_emb = self.text_encoder.encode(
                    batch_texts,
                    convert_to_tensor=True,
                    device=encoder_device,
                    show_progress_bar=False,
                )
                q_emb_chunks.append(batch_emb)

            q_emb = torch.cat(q_emb_chunks, dim=0)

            batch_size = len(raw_q)
            assert len(raw_cots) == batch_size, "raw_cots length must match batch size"
            for c in raw_cots:
                assert len(c) == self.K, "each raw_cots row must have K perspectives"

            transposed_cots = [
                [raw_cots[i][k] for i in range(batch_size)] for k in range(self.K)
            ]

            cot_embs_list = []

            for k in range(self.K):
                cot_texts = transposed_cots[k]
                k_emb_chunks = []

                for i in range(0, batch_size, encode_batch_size):
                    batch_texts = cot_texts[i : i + encode_batch_size]
                    batch_emb = self.text_encoder.encode(
                        batch_texts,
                        convert_to_tensor=True,
                        device=encoder_device,
                        show_progress_bar=False,
                    )
                    k_emb_chunks.append(batch_emb)

                k_emb = torch.cat(k_emb_chunks, dim=0)
                cot_embs_list.append(k_emb)

            cot_embs = torch.stack(cot_embs_list, dim=1)

            if encoder_device != self.device:
                q_emb = q_emb.to(self.device)
                cot_embs = cot_embs.to(self.device)

        return q_emb, cot_embs

    def compute_student_loss_no_grad(self, student_inputs):
        """Per-sample CE loss per perspective [B, K] without grad (for meta targets)."""
        self.student.eval()
        losses = []
        with torch.no_grad():
            for k in range(self.K):
                input_ids = student_inputs[k]["input_ids"].to(self.device)
                attn_mask = student_inputs[k]["attention_mask"].to(self.device)
                labels = student_inputs[k]["labels"].to(self.device)

                outputs = self.student(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                )

                logits = outputs.logits

                shift_logits = logits[..., :-1, :]
                shift_labels = labels[..., 1:]

                loss_flat = self.ce_loss_none(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                )
                loss_matrix = loss_flat.reshape(shift_labels.shape)

                non_ignore = (shift_labels != -100).sum(dim=1)
                sample_loss = loss_matrix.sum(dim=1) / non_ignore.clamp(min=1)

                losses.append(sample_loss)

        self.student.train()
        return torch.stack(losses, dim=1)

    def calibration_step(self, batch, tau_meta=1.0):
        """Updates meta-net with KL(ListNet target || softmax(logits))."""
        raw_q = batch["raw"]["question"]
        raw_cots = batch["raw"]["cots"]

        real_losses = self.compute_student_loss_no_grad(batch["student_inputs"])

        self.meta_net.train()
        q_emb, cot_embs = self.get_embeddings(raw_q, raw_cots)
        pred_logits = self.meta_net(q_emb, cot_embs)

        target_dist = F.softmax(-real_losses / tau_meta, dim=1)
        loss_meta = F.kl_div(
            F.log_softmax(pred_logits / tau_meta, dim=1),
            target_dist,
            reduction="batchmean",
        )

        self.opt_meta.zero_grad()
        loss_meta.backward()

        if self.accelerator.is_local_main_process:
            self.opt_meta.step()

        self.accelerator.wait_for_everyone()
        self.accelerator.broadcast_parameters(self.meta_net.parameters())

        return loss_meta.item()

    def sprint_step(self, batch, temperature):
        """Weighted SFT on top-k perspectives plus optional JS MCC on answer regions."""
        raw_q = batch["raw"]["question"]
        raw_cots = batch["raw"]["cots"]
        student_inputs = batch["student_inputs"]

        self.meta_net.eval()
        with torch.no_grad():
            q_emb, cot_embs = self.get_embeddings(raw_q, raw_cots)
            pred_logits = self.meta_net(q_emb, cot_embs)

            full_weights = F.softmax(pred_logits / temperature, dim=1)

            topk_vals, topk_indices = torch.topk(full_weights, k=self.top_k, dim=1)

            topk_weights = topk_vals / topk_vals.sum(dim=1, keepdim=True)

        self.student.train()
        total_student_loss = 0

        all_input_ids = torch.stack(
            [student_inputs[k]["input_ids"] for k in range(self.K)], dim=1
        ).to(self.device)
        all_att_mask = torch.stack(
            [student_inputs[k]["attention_mask"] for k in range(self.K)], dim=1
        ).to(self.device)
        all_labels = torch.stack(
            [student_inputs[k]["labels"] for k in range(self.K)], dim=1
        ).to(self.device)
        all_ans_mask = torch.stack(
            [student_inputs[k]["ans_mask"] for k in range(self.K)], dim=1
        ).to(self.device)

        batch_size = len(raw_q)
        topk_outputs = []

        for k_rank in range(self.top_k):
            indices = topk_indices[:, k_rank]
            weights = topk_weights[:, k_rank]

            idx_expanded = indices.view(batch_size, 1, 1).expand(
                -1, 1, Config.MAX_SEQ_LEN
            )

            sel_input_ids = torch.gather(all_input_ids, 1, idx_expanded).squeeze(1)
            sel_att_mask = torch.gather(all_att_mask, 1, idx_expanded).squeeze(1)
            sel_labels = torch.gather(all_labels, 1, idx_expanded).squeeze(1)
            sel_ans_mask = torch.gather(all_ans_mask, 1, idx_expanded).squeeze(1)

            outputs = self.student(
                input_ids=sel_input_ids.to(self.device),
                attention_mask=sel_att_mask.to(self.device),
            )

            logits = outputs.logits
            shift_logits = logits[..., :-1, :]
            shift_labels = sel_labels[..., 1:].to(self.device)

            loss_flat = self.ce_loss_none(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
            )
            loss_mat = loss_flat.reshape(shift_labels.shape)
            non_ignore = (shift_labels != -100).sum(dim=1).clamp(min=1)
            sample_loss = loss_mat.sum(dim=1) / non_ignore

            weighted_sft = (sample_loss * weights).mean()
            total_student_loss += weighted_sft

            topk_outputs.append(
                {
                    "logits": logits,
                    "ans_mask": sel_ans_mask.to(self.device),
                    "weight": weights,
                }
            )

        def get_ans_dist(logits, mask):
            mask_ex = mask.unsqueeze(-1)
            denom = mask.sum(dim=1, keepdim=True).clamp(min=1)
            pooled_logits = (logits * mask_ex).sum(dim=1) / denom
            return F.softmax(pooled_logits, dim=-1)

        mcc_loss = 0
        if self.top_k > 1:
            for i in range(self.top_k):
                for j in range(i + 1, self.top_k):
                    out_i = topk_outputs[i]
                    out_j = topk_outputs[j]

                    p = get_ans_dist(out_i["logits"], out_i["ans_mask"])
                    q = get_ans_dist(out_j["logits"], out_j["ans_mask"])

                    eps = 1e-8
                    p_safe = p.clamp(min=eps)
                    q_safe = q.clamp(min=eps)
                    m = 0.5 * (p_safe + q_safe)

                    kl_pm = F.kl_div(m.log(), p_safe, reduction="none").sum(-1)
                    kl_qm = F.kl_div(m.log(), q_safe, reduction="none").sum(-1)
                    js_div = 0.5 * (kl_pm + kl_qm)

                    pair_weight = out_i["weight"] * out_j["weight"]
                    mcc_loss += (pair_weight * js_div).mean()

            total_student_loss += Config.MCC_LAMBDA * mcc_loss

        self.opt_student.zero_grad()
        self.accelerator.backward(total_student_loss)
        self.opt_student.step()

        return total_student_loss.item()
