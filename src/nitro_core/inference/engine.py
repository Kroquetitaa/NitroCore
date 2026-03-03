"""
NitroCore — Motor de inferencia reutilizable
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from nitro_core.observability.logger import get_logger

log = get_logger("InferenceEngine")

NITRO_SYSTEM_PROMPT = (
    "Eres NitroGPT, un asistente de IA en español creado por Nitro Core. "
    "Eres conciso, claro y preciso. No inventas información. "
    "Si no sabes algo, lo dices claramente. "
    "Respondes siempre en el idioma del usuario."
)


class InferenceEngine:
    def __init__(
        self,
        model_id:    str,
        ckpt_path:   str = None,
        device:      str = "auto",
        temperature: float = 0.7,
        top_p:       float = 0.9,
        max_tokens:  int   = 512,
        rep_penalty: float = 1.3,
    ):
        self.temperature = temperature
        self.top_p       = top_p
        self.max_tokens  = max_tokens
        self.rep_penalty = rep_penalty

        # ── Device ────────────────────────────────────────────────────────────
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        log.info(f"Device: {self.device}")

        # ── Tokenizador ───────────────────────────────────────────────────────
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # ── Modelo ────────────────────────────────────────────────────────────
        log.info(f"Cargando modelo: {model_id}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto" if self.device.type == "cuda" else None,
        )

        if self.device.type != "cuda":
            self.model = self.model.to(self.device)

        # ── Cargar checkpoint SFT si existe ───────────────────────────────────
        if ckpt_path:
            self._load_checkpoint(ckpt_path)

        self.model.eval()
        params = sum(p.numel() for p in self.model.parameters())
        log.info(f"Modelo listo — {params:,} parámetros")

        # ── Historial de conversación ─────────────────────────────────────────
        self.history: list[dict] = []

    def _load_checkpoint(self, ckpt_path: str):
        import os
        if not os.path.exists(ckpt_path):
            log.warning(f"Checkpoint no encontrado: {ckpt_path}")
            return

        ckpt       = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        state_dict = ckpt.get("model", ckpt)

        if any(k.startswith("module.") for k in state_dict):
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        log.info(f"Checkpoint cargado: {ckpt_path}")
        if missing:    log.info(f"  Missing: {len(missing)}")
        if unexpected: log.info(f"  Unexpected: {len(unexpected)}")

    def chat(self, user_input: str, system: str = None) -> str:
        """
        Genera una respuesta manteniendo el historial de conversación.
        """
        system = system or NITRO_SYSTEM_PROMPT

        # Construir mensajes con historial
        messages = [{"role": "system", "content": system}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": user_input})

        # Aplicar chat template
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                repetition_penalty=self.rep_penalty,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        response  = self.tokenizer.decode(generated, skip_special_tokens=True).strip()

        # Actualizar historial
        self.history.append({"role": "user",      "content": user_input})
        self.history.append({"role": "assistant",  "content": response})

        return response

    def reset(self):
        """Limpia el historial de conversación."""
        self.history = []
        log.info("Historial reseteado")