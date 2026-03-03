"""
NitroCore — SFT por Stages sobre Qwen2.5-32B
Full SFT con curriculum A → B → C

Uso (RunPod 4x H200):
    PYTHONPATH=/workspace/NitroCore torchrun --nproc_per_node=4 scripts/training/sft_stages.py --stage A
    PYTHONPATH=/workspace/NitroCore torchrun --nproc_per_node=4 scripts/training/sft_stages.py --stage B
    PYTHONPATH=/workspace/NitroCore torchrun --nproc_per_node=4 scripts/training/sft_stages.py --stage C
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.distributed as dist
from dotenv import load_dotenv

from nitro_core.config.settings import (
    PathsConfig, ModelConfig, TrainingConfig, WandbConfig, STAGE_CONFIGS
)
from nitro_core.training.trainer import train_stage
from nitro_core.observability.logger import get_logger

load_dotenv()
log = get_logger("NitroCore-Stages")


def setup_ddp():
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group("nccl")
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        is_main = local_rank == 0
    else:
        device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        local_rank = 0
        is_main    = True
    return device, local_rank, is_main


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="A", choices=["A", "B", "C"])
    args, _ = parser.parse_known_args()

    device, local_rank, is_main = setup_ddp()
    torch.manual_seed(42 + local_rank)

    paths        = PathsConfig()
    model_cfg    = ModelConfig()
    training_cfg = TrainingConfig()
    wandb_cfg    = WandbConfig()
    stage_cfg    = STAGE_CONFIGS[args.stage]

    if is_main:
        log.info(f"NitroCore SFT | Device: {device}")
        log.info(f"Modelo base: {model_cfg.base_model_id}")
        log.info(f"Stage: {args.stage} — {stage_cfg.name}")

    train_stage(
        stage_name   = args.stage,
        stage_cfg    = stage_cfg,
        paths        = paths,
        model_cfg    = model_cfg,
        training_cfg = training_cfg,
        wandb_cfg    = wandb_cfg,
        device       = device,
        local_rank   = local_rank,
        is_main      = is_main,
    )