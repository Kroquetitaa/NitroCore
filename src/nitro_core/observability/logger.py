"""
NitroCore — WandB Logger
"""
import os
import wandb
from nitro_core.observability.logger import get_logger

log = get_logger("WandB")


class WandbLogger:
    def __init__(self, config, stage_name: str, run_name: str = None):
        self.enabled = bool(os.getenv("WANDB_API_KEY"))

        if not self.enabled:
            log.warning("WANDB_API_KEY no encontrado — WandB desactivado")
            return

        wandb.init(
            project = config.wandb.project,
            entity  = config.wandb.entity,
            name    = run_name or f"stage_{stage_name}_{wandb.util.generate_id()}",
            config  = {
                "stage":        stage_name,
                "base_model":   config.model.base_model_id,
                "batch_size":   config.training.batch_size,
                "grad_accum":   config.training.grad_accum,
                "max_seq_len":  config.model.max_seq_len,
            },
            tags = ["nitro-core", f"stage-{stage_name}", "sft"],
        )
        log.info(f"WandB iniciado — proyecto: {config.wandb.project} | run: {wandb.run.name}")

    def log(self, metrics: dict, step: int):
        if not self.enabled:
            return
        wandb.log(metrics, step=step)

    def log_sample(self, prompt: str, response: str, step: int):
        if not self.enabled:
            return
        wandb.log({
            "sample": wandb.Table(
                columns=["step", "prompt", "response"],
                data=[[step, prompt, response]]
            )
        }, step=step)

    def finish(self):
        if not self.enabled:
            return
        wandb.finish()
        log.info("WandB run finalizado")