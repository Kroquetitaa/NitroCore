"""
NitroCore — Configuración central
"""
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────
@dataclass
class PathsConfig:
    # Datos
    tier1_file: str = "data/sft/core/tier1_haiku.jsonl"
    tier2_file: str = "data/sft/core/tier2_sonnet.jsonl"
    tier3_file: str = "data/sft/core/tier3_edge.jsonl"

    # Checkpoints
    ckpt_dir:   str = "data/checkpoints"
    output_dir: str = "data/output"

    # HuggingFace
    hf_model_repo:   str = field(default_factory=lambda: os.getenv("HF_MODEL_REPO", "kroquetita/nitro-core-ultra"))
    hf_dataset_repo: str = field(default_factory=lambda: os.getenv("HF_DATASET_REPO", "kroquetita/nitro-core-dataset"))
    hf_token:        str = field(default_factory=lambda: os.getenv("HF_TOKEN", ""))


# ─── Modelo base ──────────────────────────────────────────────────────────────
@dataclass
class ModelConfig:
    base_model_id: str = field(default_factory=lambda: os.getenv("BASE_MODEL_ID", "Qwen/Qwen2.5-32B-Instruct"))
    max_seq_len:   int = 2048
    torch_dtype:   str = "bfloat16"
    attn_impl:     str = "flash_attention_2"  # Flash Attention 2 en H200


# ─── Stage configs ────────────────────────────────────────────────────────────
@dataclass
class StageConfig:
    name:          str   = ""
    mix:           dict  = field(default_factory=dict)
    lr:            float = 2e-6
    min_lr:        float = 5e-7
    max_steps:     int   = 1000
    warmup_steps:  int   = 50
    ckpt_suffix:   str   = ""


STAGE_CONFIGS = {
    "A": StageConfig(
        name         = "Stability + Instruction",
        mix          = {"tier1": 0.50, "tier2": 0.40, "tier3": 0.10},
        lr           = 2e-6,
        min_lr       = 5e-7,
        max_steps    = 1000,
        warmup_steps = 100,
        ckpt_suffix  = "stage_a",
    ),
    "B": StageConfig(
        name         = "IQ Técnico",
        mix          = {"tier1": 0.20, "tier2": 0.70, "tier3": 0.10},
        lr           = 1e-6,
        min_lr       = 2e-7,
        max_steps    = 1500,
        warmup_steps = 100,
        ckpt_suffix  = "stage_b",
    ),
    "C": StageConfig(
        name         = "Comportamiento Tier3",
        mix          = {"tier1": 0.10, "tier2": 0.20, "tier3": 0.70},
        lr           = 5e-7,
        min_lr       = 1e-7,
        max_steps    = 800,
        warmup_steps = 50,
        ckpt_suffix  = "stage_c",
    ),
}


# ─── Training ─────────────────────────────────────────────────────────────────
@dataclass
class TrainingConfig:
    batch_size:   int   = 2       # por GPU — 32B necesita batch pequeño
    grad_accum:   int   = 8       # batch efectivo = 2×8×4GPUs = 64
    weight_decay: float = 0.01
    grad_clip:    float = 1.0
    save_every:   int   = 250
    eval_every:   int   = 250
    log_every:    int   = 10
    eval_batches: int   = 40
    seed:         int   = 42
    target_total: int   = 10_000  # ejemplos por stage


# ─── WandB ────────────────────────────────────────────────────────────────────
@dataclass
class WandbConfig:
    project: str = field(default_factory=lambda: os.getenv("WANDB_PROJECT", "nitro-core"))
    entity:  str = field(default_factory=lambda: os.getenv("WANDB_ENTITY", "kroquetita"))
    api_key: str = field(default_factory=lambda: os.getenv("WANDB_API_KEY", ""))