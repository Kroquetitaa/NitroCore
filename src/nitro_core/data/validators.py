"""
NitroCore — Validación y limpieza de ejemplos SFT
"""
from nitro_core.observability.logger import get_logger

log = get_logger("Validators")


# ─── Longitudes mínimas ───────────────────────────────────────────────────────
MIN_USER_CHARS      = 10
MIN_ASSISTANT_CHARS = 30
MAX_ASSISTANT_CHARS = 8000


def is_valid(example: dict) -> tuple[bool, str]:
    """
    Valida un ejemplo SFT. Retorna (válido, motivo_rechazo).
    """
    user      = example.get("user", "").strip()
    assistant = example.get("assistant", "").strip()

    if not user:
        return False, "user vacío"

    if not assistant:
        return False, "assistant vacío"

    if len(user) < MIN_USER_CHARS:
        return False, f"user demasiado corto ({len(user)} chars)"

    if len(assistant) < MIN_ASSISTANT_CHARS:
        return False, f"assistant demasiado corto ({len(assistant)} chars)"

    if len(assistant) > MAX_ASSISTANT_CHARS:
        return False, f"assistant demasiado largo ({len(assistant)} chars)"

    # Sin placeholders sin rellenar
    for placeholder in ["[PLACEHOLDER]", "TODO", "FIXME", "xxx", "TBD"]:
        if placeholder in assistant:
            return False, f"placeholder encontrado: {placeholder}"

    # Assistant no puede ser igual al user
    if user.strip() == assistant.strip():
        return False, "user == assistant"

    return True, ""


def clean(example: dict) -> dict:
    """
    Limpia espacios y normaliza campos del ejemplo.
    """
    return {
        **example,
        "user":      example.get("user", "").strip(),
        "assistant": example.get("assistant", "").strip(),
        "system":    example.get("system", "").strip(),
    }


def validate_file(filepath: str) -> tuple[list[dict], int, int]:
    """
    Lee un jsonl, valida y limpia cada ejemplo.
    Retorna (ejemplos_válidos, total, rechazados).
    """
    import json

    valid    = []
    total    = 0
    rejected = 0

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                ex = json.loads(line)
                ex = clean(ex)
                ok, reason = is_valid(ex)
                if ok:
                    valid.append(ex)
                else:
                    rejected += 1
                    log.debug(f"Rechazado: {reason} — {ex.get('user', '')[:50]}")
            except json.JSONDecodeError as e:
                rejected += 1
                log.warning(f"JSON inválido: {e}")

    log.info(f"{filepath}: {total} total | {len(valid)} válidos | {rejected} rechazados")
    return valid, total, rejected