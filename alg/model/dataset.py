"""JSONL multi-perspective dataset and batch collation."""

import json
from functools import partial

import torch
from torch.utils.data import Dataset


class MultiPerspectiveDataset(Dataset):
    """JSONL with `question` and `responses` list of `{cot, answer}` per perspective."""

    def __init__(self, data_path, tokenizer, max_length, num_perspectives):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_perspectives = num_perspectives
        self.pad_token_id = tokenizer.pad_token_id

        self.im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.im_end_id = tokenizer.convert_tokens_to_ids("<|redacted_im_end|>")

        assistant_tokens = tokenizer.encode("assistant", add_special_tokens=False)
        self.assistant_token_id = assistant_tokens[0] if assistant_tokens else None

        newline_tokens = tokenizer.encode("\n", add_special_tokens=False)
        self.newline_id = newline_tokens[0] if newline_tokens else None

        self.system_prompt = (
            "You are a helpful math assistant. Solve the problem step by step "
            "and put your final answer within \\boxed{}."
        )

        print(
            "Special tokens initialized:\n"
            f"  <|im_start|> = {self.im_start_id}\n"
            f"  <|redacted_im_end|> = {self.im_end_id}\n"
            f"  'assistant' = {self.assistant_token_id}\n"
            f"  '\\n' = {self.newline_id}"
        )

        self.data = self._load_data(data_path)

    def _load_data(self, data_path):
        all_data = []
        print(f"\nLoading data from {data_path}...")

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                try:
                    item = json.loads(line)

                    if "question" not in item or "responses" not in item:
                        continue

                    if len(item["responses"]) != self.num_perspectives:
                        continue

                    valid = True
                    for resp in item["responses"]:
                        if "cot" not in resp or "answer" not in resp:
                            valid = False
                            break

                    if valid:
                        all_data.append(item)

                except json.JSONDecodeError:
                    continue

        print(f"Total valid samples: {len(all_data)}\n")
        if len(all_data) == 0:
            raise ValueError("No valid samples loaded! Please check your data format.")

        return all_data

    def __len__(self):
        return len(self.data)

    def _find_assistant_response_start(self, input_ids):
        im_start_positions = (input_ids == self.im_start_id).nonzero(as_tuple=True)[0]

        if len(im_start_positions) >= 3:
            assistant_im_start_idx = im_start_positions[2].item()

            if (
                assistant_im_start_idx + 2 < len(input_ids)
                and input_ids[assistant_im_start_idx + 1] == self.assistant_token_id
                and input_ids[assistant_im_start_idx + 2] == self.newline_id
            ):
                return assistant_im_start_idx + 3

        return None

    def _find_answer_span(self, input_ids, answer_text):
        valid_len = (input_ids != self.pad_token_id).sum().item()
        search_start = int(valid_len * 0.7)
        search_end = valid_len

        def try_match_in_range(text_to_match):
            target_ids = self.tokenizer.encode(text_to_match, add_special_tokens=False)
            if len(target_ids) == 0:
                return None, None

            input_list = input_ids[search_start:search_end].tolist()
            target_len = len(target_ids)

            for i in range(len(input_list) - target_len, -1, -1):
                if input_list[i : i + target_len] == target_ids:
                    return search_start + i, search_start + i + target_len

            return None, None

        formats_to_try = [
            f"$$\n\\boxed{{{answer_text}}}\n$$",
            f"\\boxed{{{answer_text}}}\n",
            answer_text,
        ]

        for fmt in formats_to_try:
            start, end = try_match_in_range(fmt)
            if start is not None:
                return start, end

        boxed_patterns = [
            "\\boxed{",
            "\\boxed",
            "boxed{",
            "boxed",
        ]

        for pattern in boxed_patterns:
            pattern_tokens = self.tokenizer.encode(pattern, add_special_tokens=False)

            if len(pattern_tokens) == 0:
                continue

            input_list = input_ids[:valid_len].tolist()
            pattern_len = len(pattern_tokens)

            for i in range(len(input_list) - pattern_len, -1, -1):
                if input_list[i : i + pattern_len] == pattern_tokens:
                    return i, valid_len

        fallback_start = max(0, int(valid_len * 0.9))
        return fallback_start, valid_len

    def __getitem__(self, idx):
        item = self.data[idx]
        question = item["question"]
        responses = item["responses"]

        raw_texts = {
            "question": question,
            "cots": [r["cot"] for r in responses],
        }

        student_inputs = []

        for perspective_idx, r in enumerate(responses):
            cot_text = r["cot"]
            ans_text = r["answer"]
            full_response = cot_text

            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": question},
                {"role": "assistant", "content": full_response},
            ]

            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

            enc = self.tokenizer(
                text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            input_ids = enc.input_ids.squeeze(0)
            attention_mask = enc.attention_mask.squeeze(0)

            labels = input_ids.clone()

            response_start = self._find_assistant_response_start(input_ids)

            if response_start is not None:
                labels[:response_start] = -100
            else:
                print(
                    f"[Warning] Sample {idx}, Perspective {perspective_idx}: "
                    "Cannot find assistant response start, using fallback"
                )
                mask_len = int(len(labels) * 0.6)
                labels[:mask_len] = -100

            labels[input_ids == self.pad_token_id] = -100

            ans_mask = torch.zeros_like(input_ids, dtype=torch.float)

            ans_start, ans_end = self._find_answer_span(input_ids, ans_text)

            if ans_start is not None and ans_end is not None:
                ans_mask[ans_start:ans_end] = 1.0
            else:
                valid_len = (input_ids != self.pad_token_id).sum().item()
                fallback_start = max(0, int(valid_len * 0.9))
                ans_mask[fallback_start:valid_len] = 1.0

                print(
                    f"[Warning] Sample {idx}, Perspective {perspective_idx}: "
                    f"Cannot find answer span for '{ans_text}', using fallback"
                )

            student_inputs.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                    "ans_mask": ans_mask,
                }
            )

        return {
            "raw": raw_texts,
            "student_inputs": student_inputs,
        }


def collate_multi_perspective(batch, num_perspectives):
    """Stacks batch items per perspective for the student and keeps raw text lists."""
    raw_q = [b["raw"]["question"] for b in batch]
    raw_cots = [b["raw"]["cots"] for b in batch]

    student_inputs_list = []

    for k in range(num_perspectives):
        input_ids = torch.stack([b["student_inputs"][k]["input_ids"] for b in batch])
        att_mask = torch.stack([b["student_inputs"][k]["attention_mask"] for b in batch])
        labels = torch.stack([b["student_inputs"][k]["labels"] for b in batch])
        ans_mask = torch.stack([b["student_inputs"][k]["ans_mask"] for b in batch])

        student_inputs_list.append(
            {
                "input_ids": input_ids,
                "attention_mask": att_mask,
                "labels": labels,
                "ans_mask": ans_mask,
            }
        )

    return {
        "raw": {"question": raw_q, "cots": raw_cots},
        "student_inputs": student_inputs_list,
    }


def make_collate_fn(num_perspectives):
    """Returns a DataLoader collate_fn bound to ``num_perspectives``."""
    return partial(collate_multi_perspective, num_perspectives=num_perspectives)
