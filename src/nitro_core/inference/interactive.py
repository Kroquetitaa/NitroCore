"""
NitroCore — Inferencia interactiva en terminal
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from nitro_core.inference.engine import InferenceEngine
from nitro_core.observability.logger import get_logger

log = get_logger("Interactive")

BANNER = """
╔══════════════════════════════════════════╗
║         NitroGPT v3-Ultra 32B           ║
║     Asistente de IA en Español          ║
║  Escribe 'exit' para salir             ║
║  Escribe 'reset' para nueva sesión     ║
╚══════════════════════════════════════════╝
"""


def main():
    model_id  = os.getenv("BASE_MODEL_ID", "Qwen/Qwen2.5-32B-Instruct")
    ckpt_path = os.getenv("CKPT_PATH", None)  # opcional

    print(BANNER)

    engine = InferenceEngine(
        model_id    = model_id,
        ckpt_path   = ckpt_path,
        temperature = 0.7,
        top_p       = 0.9,
        max_tokens  = 512,
        rep_penalty = 1.3,
    )

    print("\nNitroGPT listo.\n")

    while True:
        try:
            user_input = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            break

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print("Hasta luego.")
            break

        if user_input.lower() == "reset":
            engine.reset()
            print("Nueva sesión iniciada.\n")
            continue

        response = engine.chat(user_input)
        print(f"\nNitroGPT: {response}\n")


if __name__ == "__main__":
    main()