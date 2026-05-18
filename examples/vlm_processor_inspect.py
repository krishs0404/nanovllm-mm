#!/usr/bin/env python3
"""Inspect Qwen2-VL processor output shapes (no GPU model weights required for template)."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nanovllm.multimodal.messages import ImageInput, VlmMessage
from nanovllm.multimodal.processor import Qwen2VLProcessorWrapper, is_qwen_vl_model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        default=os.environ.get("VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct"),
        help="HF model id or local path",
    )
    p.add_argument(
        "--image",
        default=None,
        help="Image path (default: synthetic gradient written to /tmp/nanovllm_mm_test.jpg)",
    )
    args = p.parse_args()

    if not is_qwen_vl_model(args.model):
        print(f"Warning: {args.model} may not be Qwen2-VL — trying anyway.")

    if args.image is None:
        from PIL import Image

        img = Image.new("RGB", (448, 448), color=(64, 128, 200))
        args.image = "/tmp/nanovllm_mm_test.jpg"
        img.save(args.image)
        print(f"Wrote test image → {args.image}")

    proc = Qwen2VLProcessorWrapper(args.model)
    batch = proc.apply_chat(
        [
            VlmMessage.user(
                "Describe this image in one sentence.",
                ImageInput(args.image),
            )
        ]
    )

    print(f"Model: {args.model}")
    for key, val in batch.items():
        if hasattr(val, "shape"):
            print(f"  {key}: shape={tuple(val.shape)} dtype={val.dtype}")
        else:
            print(f"  {key}: {type(val).__name__}")


if __name__ == "__main__":
    main()
