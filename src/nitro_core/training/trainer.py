"""
NitroCore — Training loop principal SFT
"""
import contextlib
import os
import random
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer

from nitro_core.config.settings import (
    PathsConfig, ModelConfig, TrainingConfig, StageConfig, WandbConfig
)
from nitro_core.data.dataset import StageMixDataset
from nitro_core.data.collator import SFTCollator
from nitro_core.training.scheduler import get_lr, get_optimizer
from nitro_core.training.checkpoint import CheckpointManager
from nitro_core.observability.logger import get_logger
from nitro_core.observability.wandb_logger import WandbLogger

log = get_logger("Trainer")


def load_model_and_tokenizer(model_cfg: ModelConfig, device, is_main: bool):
    if is_main:
        log.info(f"Cargando modelo base: {model_cfg.base_model_id}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg.base_model_id,
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.base_model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation=model_cfg.attn_impl,
        trust_remote_code=True,
    ).to(device)

    if is_main:
        params = sum(p.numel() for p in model.parameters())
        log.info(f"Modelo cargado — {params:,} parámetros")

    return model, tokenizer


@torch.no_grad()
def evaluate(model, val_loader, device, device_type, max_batches: int) -> float:
    model.eval()
    total = 0.0
    n     = 0

    for batch in val_loader:
        if n >= max_batches:
            break

        input_ids      = batch["input_ids"].to(device, non_blocking=True)
        labels         = batch["labels"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
        total += outputs.loss.item()
        n     += 1

    model.train()
    return total / max(1, n)


def generate_sample(model, tokenizer, device, stage_name: str) -> str:
    model.eval()
    messages = [
        {"role": "system",    "content": "Eres NitroGPT, un asistente conciso en español."},
        {"role": "user",      "content": "¿Qué es una API REST?"},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.3,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    sample    = tokenizer.decode(generated, skip_special_tokens=True).strip()
    model.train()
    return sample


def train_stage(
    stage_name:   str,
    stage_cfg:    StageConfig,
    paths:        PathsConfig,
    model_cfg:    ModelConfig,
    training_cfg: TrainingConfig,
    wandb_cfg:    WandbConfig,
    device,
    local_rank:   int,
    is_main:      bool,
):
    device_type = device.type

    if is_main:
        log.info(f"\n{'='*60}")
        log.info(f"STAGE {stage_name} — {stage_cfg.name}")
        log.info(f"  LR: {stage_cfg.lr} → {stage_cfg.min_lr} | Steps: {stage_cfg.max_steps}")
        log.info(f"  Mix: T1={stage_cfg.mix['tier1']*100:.0f}% T2={stage_cfg.mix['tier2']*100:.0f}% T3={stage_cfg.mix['tier3']*100:.0f}%")
        log.info(f"{'='*60}")

    # ── Seed ──────────────────────────────────────────────────────────────────
    torch.manual_seed(training_cfg.seed + local_rank)
    random.seed(training_cfg.seed + local_rank)

    # ── Modelo y tokenizador ──────────────────────────────────────────────────
    model, tokenizer = load_model_and_tokenizer(model_cfg, device, is_main)

    # ── Checkpoint manager ────────────────────────────────────────────────────
    ckpt_mgr = CheckpointManager(paths, stage_cfg.ckpt_suffix, is_main)

    # Cargar checkpoint
    start_step = 0
    best_loss  = float("inf")

    existing = ckpt_mgr.load(model, device)
    if existing:
        start_step = existing.get("step", 0)
        best_loss  = existing.get("best_loss", float("inf"))
        if is_main:
            log.info(f"Resumiendo stage {stage_name} desde step {start_step}")
    else:
        prev_path = ckpt_mgr.get_prev_best_path(stage_name)
        if prev_path:
            ckpt_mgr.load_from_path(model, prev_path, device)
            if is_main:
                log.info(f"Cargado stage anterior: {prev_path}")
        else:
            if is_main:
                log.info("Partiendo desde modelo base Qwen2.5-32B")

    # ── Dataset ───────────────────────────────────────────────────────────────
    full_dataset = StageMixDataset(paths, stage_cfg, training_cfg, tokenizer, is_main)
    collator     = SFTCollator(tokenizer=tokenizer, pad_token_id=tokenizer.pad_token_id)

    n_val   = max(100, len(full_dataset) // 10)
    n_train = len(full_dataset) - n_val
    train_dataset, val_dataset = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(training_cfg.seed)
    )

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if dist.is_initialized() else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_cfg.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        collate_fn=collator,
        num_workers=4,
        pin_memory=(device_type == "cuda"),
        prefetch_factor=2,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=training_cfg.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
        pin_memory=(device_type == "cuda"),
    )

    # ── DDP ───────────────────────────────────────────────────────────────────
    ddp_model = None
    if dist.is_initialized():
        model     = DDP(model, device_ids=[local_rank], gradient_as_bucket_view=True, broadcast_buffers=False)
        ddp_model = model
        if is_main:
            log.info(f"DDP activo — {dist.get_world_size()} GPUs")

    raw_model = model.module if isinstance(model, DDP) else model

    # ── Optimizer ─────────────────────────────────────────────────────────────
    optimizer = get_optimizer(raw_model, stage_cfg.lr, training_cfg.weight_decay, device_type)

    if existing and "optimizer" in existing:
        try:
            optimizer.load_state_dict(existing["optimizer"])
        except Exception as e:
            if is_main:
                log.warning(f"No se pudo restaurar optimizer: {e}")

    # ── WandB ─────────────────────────────────────────────────────────────────
    wandb_logger = WandbLogger(
        config     = type("cfg", (), {"wandb": wandb_cfg, "model": model_cfg, "training": training_cfg}),
        stage_name = stage_name,
    ) if is_main else None

    # ── Training loop ─────────────────────────────────────────────────────────
    if is_main:
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        eff_batch  = training_cfg.batch_size * training_cfg.grad_accum * world_size
        log.info(f"Iniciando stage {stage_name} — steps {start_step+1}→{stage_cfg.max_steps} | batch {training_cfg.batch_size}×{training_cfg.grad_accum}×{world_size}={eff_batch}")

    model.train()
    step      = start_step
    data_iter = iter(train_loader)
    epoch     = 0

    def next_batch():
        nonlocal data_iter, epoch
        try:
            return next(data_iter)
        except StopIteration:
            epoch += 1
            if train_sampler:
                train_sampler.set_epoch(epoch)
            data_iter = iter(train_loader)
            if is_main:
                log.info(f"Epoch {epoch} — reiniciando dataloader")
            return next(data_iter)

    while step < stage_cfg.max_steps:
        step += 1

        lr = get_lr(step, stage_cfg.lr, stage_cfg.min_lr, stage_cfg.warmup_steps, stage_cfg.max_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_toks = 0

        for micro_step in range(training_cfg.grad_accum):
            batch = next_batch()

            input_ids      = batch["input_ids"].to(device, non_blocking=True)
            labels         = batch["labels"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)

            is_last = (micro_step == training_cfg.grad_accum - 1)
            ctx = contextlib.nullcontext() if (is_last or ddp_model is None) else ddp_model.no_sync()

            with ctx:
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    outputs     = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss_scaled = outputs.loss / training_cfg.grad_accum
                loss_scaled.backward()

            accum_loss += outputs.loss.item()
            accum_toks += (labels != -100).sum().item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), training_cfg.grad_clip)
        optimizer.step()

        # ── Log ───────────────────────────────────────────────────────────────
        if step % training_cfg.log_every == 0 and is_main:
            avg_loss = accum_loss / training_cfg.grad_accum
            log.info(
                f"[{stage_name}] Step {step:5d}/{stage_cfg.max_steps} | "
                f"loss: {avg_loss:.4f} | lr: {lr:.2e} | toks: {accum_toks:,}"
            )
            if wandb_logger:
                wandb_logger.log({"train/loss": avg_loss, "train/lr": lr, "train/tokens": accum_toks}, step)

        # ── Eval ──────────────────────────────────────────────────────────────
        if step % training_cfg.eval_every == 0 and is_main:
            val_loss = evaluate(model, val_loader, device, device_type, training_cfg.eval_batches)
            log.info(f"[{stage_name}] Step {step} | VAL loss: {val_loss:.4f}")

            sample = generate_sample(raw_model, tokenizer, device, stage_name)
            log.info(f"[{stage_name}] Sample: {sample[:300]}")

            if wandb_logger:
                wandb_logger.log({"val/loss": val_loss}, step)
                wandb_logger.log_sample("¿Qué es una API REST?", sample, step)

        # ── Save ──────────────────────────────────────────────────────────────
        if step % training_cfg.save_every == 0 and is_main:
            avg_loss  = accum_loss / training_cfg.grad_accum
            best_loss = ckpt_mgr.save(raw_model, optimizer, step, avg_loss, best_loss, epoch, stage_name)

    # ── Final save ────────────────────────────────────────────────────────────
    if is_main:
        avg_loss  = accum_loss / training_cfg.grad_accum
        best_loss = ckpt_mgr.save(raw_model, optimizer, step, avg_loss, best_loss, epoch, stage_name)
        log.info(f"✅ Stage {stage_name} completado — {step} steps | best_loss: {best_loss:.4f}")

        if wandb_logger:
            wandb_logger.finish()

    if dist.is_initialized():
        dist.destroy_process_group()