#!/usr/bin/env python3
"""Run the SafeSpeech live API server."""

from __future__ import annotations

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SafeSpeech Hindi moderation API")
    parser.add_argument(
        "--classifier-path", type=str, required=True, help="Path to classifier checkpoint"
    )
    parser.add_argument("--mlm-path", type=str, required=True, help="Path to MLM checkpoint")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind")
    parser.add_argument("--device", type=str, default=None, help="Inference device (cpu/cuda)")
    args = parser.parse_args()

    os.environ["SAFESPEECH_CLASSIFIER_PATH"] = args.classifier_path
    os.environ["SAFESPEECH_MLM_PATH"] = args.mlm_path
    if args.device:
        os.environ["SAFESPEECH_DEVICE"] = args.device

    uvicorn.run("safespeech.api.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
