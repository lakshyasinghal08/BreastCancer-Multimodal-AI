"""CLI entrypoint for real model inference via src.deployment.MultimodalInferencePipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.deployment.inference import MultimodalInferencePipeline
from src.utils.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multimodal inference using saved weights.")
    parser.add_argument("--input-json", required=True, help="Path to JSON file containing latent vectors.")
    parser.add_argument("--patient-id", default="PATIENT_001", help="Patient identifier.")
    parser.add_argument("--backend", default=None, choices=["pytorch", "torchscript", "onnx"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = parser.parse_args()

    payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    config = load_config()
    pipeline = MultimodalInferencePipeline(config=config, backend=args.backend, device=args.device)
    result = pipeline.predict_from_latents(args.patient_id, payload)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
