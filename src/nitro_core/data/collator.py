"""
NitroCore — Data Collator para SFT
Padding dinámico por batch, labels con -100 en padding.
"""
import torch
from dataclasses import dataclass
from transformers import PreTrainedTokenizer


@dataclass
class SFTCollator:
    tokenizer:   PreTrainedTokenizer
    pad_token_id: int = 0
    ignore_index: int = -100

    def __call__(self, batch: list[dict]) -> dict:
        input_ids_list = [torch.tensor(ex["input_ids"], dtype=torch.long) for ex in batch]
        labels_list    = [torch.tensor(ex["labels"],    dtype=torch.long) for ex in batch]

        # Padding dinámico al máximo del batch
        max_len = max(x.shape[0] for x in input_ids_list)

        input_ids_padded = []
        labels_padded    = []
        attention_masks  = []

        for ids, lbs in zip(input_ids_list, labels_list):
            pad = max_len - ids.shape[0]

            input_ids_padded.append(
                torch.cat([ids, torch.full((pad,), self.pad_token_id, dtype=torch.long)])
            )
            labels_padded.append(
                torch.cat([lbs, torch.full((pad,), self.ignore_index, dtype=torch.long)])
            )
            attention_masks.append(
                torch.cat([torch.ones(ids.shape[0], dtype=torch.long),
                           torch.zeros(pad, dtype=torch.long)])
            )

        return {
            "input_ids":      torch.stack(input_ids_padded),
            "labels":         torch.stack(labels_padded),
            "attention_mask": torch.stack(attention_masks),
        }