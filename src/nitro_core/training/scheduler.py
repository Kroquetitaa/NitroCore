"""
NitroCore — Cosine LR Scheduler con warmup
"""
import math


def get_lr(
    step:         int,
    lr:           float,
    min_lr:       float,
    warmup_steps: int,
    max_steps:    int,
) -> float:
    """
    Cosine decay con warmup lineal.
    
    - 0 → warmup_steps: sube linealmente de 0 a lr
    - warmup_steps → max_steps: baja con cosine de lr a min_lr
    """
    if step < warmup_steps:
        return lr * step / max(1, warmup_steps)

    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff    = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (lr - min_lr)


def get_optimizer(model, lr: float, weight_decay: float, device_type: str):
    """
    AdamW con weight decay separado para parámetros 2D+ vs LayerNorm/bias/embedding.
    Fused AdamW en CUDA para mayor velocidad.
    """
    import torch

    decay_params    = [
        p for n, p in model.named_parameters()
        if p.requires_grad and p.dim() >= 2
        and not any(nd in n for nd in ["norm", "ln", "embed"])
    ]
    no_decay_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and (
            p.dim() < 2 or any(nd in n for nd in ["norm", "ln", "embed"])
        )
    ]

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params,    "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=(device_type == "cuda"),
    )

    return optimizer