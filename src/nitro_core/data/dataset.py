"""
NitroCore — Dataset SFT con chat template de Qwen
"""
import json
import random
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from nitro_core.config.settings import StageConfig, TrainingConfig
from nitro_core.data.validators import validate_file
from nitro_core.observability.logger import get_logger

log = get_logger("Dataset")

# ─── System prompt de identidad ───────────────────────────────────────────────
NITRO_SYSTEM_PROMPT = (
    "Eres NitroGPT, un asistente de IA en español creado por Nitro Core. "
    "Eres conciso, claro y preciso. No inventas información. "
    "Si no sabes algo, lo dices claramente. "
    "Respondes siempre en el idioma del usuario."
)


def format_example(example: dict, tokenizer: PreTrainedTokenizer) -> dict:
    """
    Convierte un ejemplo SFT al chat template de Qwen.
    Solo el contenido del assistant genera gradiente (labels).
    """
    system = example.get("system", NITRO_SYSTEM_PROMPT) or NITRO_SYSTEM_PROMPT

    messages = [
        {"role": "system",    "content": system},
        {"role": "user",      "content": example["user"]},
        {"role": "assistant", "content": example["assistant"]},
    ]

    # Multi-turn opcional
    fu = example.get("followup_user", "")
    fa = example.get("followup_assistant", "")
    if fu and fa:
        messages.append({"role": "user",      "content": fu})
        messages.append({"role": "assistant", "content": fa})

    # Tokenizar con chat template de Qwen
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    tokenized = tokenizer(
        full_text,
        truncation=True,
        max_length=2048,
        padding=False,
        return_tensors=None,
    )

    input_ids = tokenized["input_ids"]

    # ── Labels: solo el contenido del assistant genera gradiente ──────────────
    labels = [-100] * len(input_ids)

    # Encontrar posiciones del assistant en el texto
    # Qwen usa <|im_start|>assistant\n ... <|im_end|>
    assistant_token = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    end_token       = tokenizer.encode("<|im_end|>", add_special_tokens=False)

    i = 0
    while i < len(input_ids):
        # Buscar inicio de bloque assistant
        if input_ids[i:i+len(assistant_token)] == assistant_token:
            i += len(assistant_token)
            # Desde aquí hasta <|im_end|> → labels = input_ids
            while i < len(input_ids):
                if input_ids[i:i+len(end_token)] == end_token:
                    break
                labels[i] = input_ids[i]
                i += 1
        else:
            i += 1

    return {
        "input_ids": input_ids,
        "labels":    labels,
    }


class StageMixDataset(Dataset):
    def __init__(
        self,
        paths,
        stage_cfg:    StageConfig,
        training_cfg: TrainingConfig,
        tokenizer:    PreTrainedTokenizer,
        is_main:      bool = True,
    ):
        self.tokenizer    = tokenizer
        self.examples     = []

        mix = stage_cfg.mix

        # ── Cargar y validar cada tier ────────────────────────────────────────
        tier_data = {}
        for tier_name, filepath in [
            ("tier1", paths.tier1_file),
            ("tier2", paths.tier2_file),
            ("tier3", paths.tier3_file),
        ]:
            examples, total, rejected = validate_file(filepath)
            tier_data[tier_name] = examples
            if is_main:
                log.info(f"  {tier_name}: {len(examples):,} válidos / {total:,} total ({rejected} rechazados)")

        # ── Mezcla por ratio ──────────────────────────────────────────────────
        target_total = training_cfg.target_total
        mixed = []

        for tier_name, ratio in mix.items():
            n    = int(target_total * ratio)
            data = tier_data[tier_name]
            if n <= len(data):
                sampled = random.sample(data, n)
            else:
                sampled = (data * (n // len(data) + 1))[:n]
                random.shuffle(sampled)
            mixed.extend(sampled)

        random.shuffle(mixed)
        self.raw_examples = mixed

        if is_main:
            log.info(
                f"Dataset mezclado: {len(mixed):,} ejemplos "
                f"(T1={int(mix['tier1']*100)}% "
                f"T2={int(mix['tier2']*100)}% "
                f"T3={int(mix['tier3']*100)}%)"
            )

    def __len__(self):
        return len(self.raw_examples)

    def __getitem__(self, idx):
        ex = self.raw_examples[idx]
        return format_example(ex, self.tokenizer)