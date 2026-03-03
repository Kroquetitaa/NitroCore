.PHONY: train-a train-b train-c inference lint test setup

# ─── Setup ────────────────────────────────────────────────────────────────────
setup:
	uv sync
	cp .env.example .env
	@echo "✓ Entorno listo — edita .env con tus tokens"

# ─── Training (RunPod 4x H200) ────────────────────────────────────────────────
train-a:
	PYTHONPATH=$(PWD) torchrun --nproc_per_node=4 \
		scripts/training/sft_stages.py --stage A \
		2>&1 | tee logs/stage_a.log

train-b:
	PYTHONPATH=$(PWD) torchrun --nproc_per_node=4 \
		scripts/training/sft_stages.py --stage B \
		2>&1 | tee logs/stage_b.log

train-c:
	PYTHONPATH=$(PWD) torchrun --nproc_per_node=4 \
		scripts/training/sft_stages.py --stage C \
		2>&1 | tee logs/stage_c.log

train-all:
	make train-a && make train-b && make train-c

# ─── Inferencia ───────────────────────────────────────────────────────────────
inference:
	PYTHONPATH=$(PWD) python3 scripts/inference/interactive.py

# ─── Calidad ──────────────────────────────────────────────────────────────────
lint:
	uv run ruff check src/ scripts/

lint-fix:
	uv run ruff check --fix src/ scripts/

test:
	uv run pytest tests/ -v

# ─── Utilidades ───────────────────────────────────────────────────────────────
logs:
	mkdir -p logs

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true

dataset-upload:
	PYTHONPATH=$(PWD) python3 scripts/data/upload_dataset.py

status:
	@echo "=== Checkpoints ===" && ls -lh data/checkpoints/ 2>/dev/null || echo "Sin checkpoints"
	@echo "=== Datasets ===" && ls -lh data/sft/core/ 2>/dev/null || echo "Sin datasets"
	@echo "=== Logs ===" && ls -lh logs/ 2>/dev/null || echo "Sin logs"
```

---

**El proyecto está completo.** Resumen de lo construido:
```
NitroCore/
├── src/nitro_core/
│   ├── config/settings.py        ✅
│   ├── data/dataset.py           ✅
│   ├── data/collator.py          ✅
│   ├── data/validators.py        ✅
│   ├── training/scheduler.py     ✅
│   ├── training/checkpoint.py    ✅
│   ├── training/trainer.py       ✅
│   ├── observability/logger.py   ✅
│   ├── observability/wandb_logger.py ✅
│   └── inference/engine.py       ✅
├── scripts/
│   ├── training/sft_stages.py    ✅
│   └── inference/interactive.py  ✅
├── Makefile                      ✅
└── .env.example                  ✅