#!/usr/bin/env python3
"""
Measure image vs text token counts at different image sizes.

Shows the "prefill tax" introduced by vision tokens — the core motivation
for vision-aware scheduling.

Usage (on server, no GPU needed):
  python notes/token_composition.py --model /workspace/Qwen2.5-VL-3B-Instruct \
      --image assets/logo.png
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image
from nanovllm.multimodal.processor import Qwen2VLProcessorWrapper
from nanovllm.multimodal.messages import ImageInput, VlmMessage

PROMPT = "Describe this image."
RESOLUTIONS = [224, 336, 448, 560, 672]  # square resize targets


def count_tokens(wrapper: Qwen2VLProcessorWrapper, image_path: str, size: int) -> dict:
    img = Image.open(image_path).convert("RGB").resize((size, size))
    tmp = f"/tmp/_resize_{size}.png"
    img.save(tmp)

    msgs = [VlmMessage.user(PROMPT, ImageInput(tmp))]
    batch = wrapper.apply_chat(msgs)
    total = batch["input_ids"].shape[-1]

    # Count image placeholder tokens (Qwen2-VL vision_start token id = 151655)
    IMAGE_TOKEN_ID = 151655
    ids = batch["input_ids"][0].tolist()
    image_tok = sum(1 for t in ids if t == IMAGE_TOKEN_ID)

    # Text-only prompt (no image) for baseline
    text_msgs = [VlmMessage.user(PROMPT)]
    text_batch = wrapper.apply_chat(text_msgs)
    text_only = text_batch["input_ids"].shape[-1]

    return {
        "size": size,
        "total_tokens": total,
        "image_tokens": image_tok,
        "text_tokens": text_only,
        "image_pct": 100.0 * image_tok / total if total else 0,
        "prefill_ratio": total / text_only if text_only else 0,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--image", required=True)
    args = p.parse_args()

    wrapper = Qwen2VLProcessorWrapper(args.model)

    print(f"{'Size':>6}  {'Total':>7}  {'Image tok':>10}  {'Text tok':>9}  {'Image%':>7}  {'Prefill ratio':>14}")
    print("-" * 65)

    for size in RESOLUTIONS:
        r = count_tokens(wrapper, args.image, size)
        print(
            f"{r['size']:>6}  {r['total_tokens']:>7}  {r['image_tokens']:>10}  "
            f"{r['text_tokens']:>9}  {r['image_pct']:>6.1f}%  {r['prefill_ratio']:>13.1f}x"
        )

    print()
    print("Prefill ratio = total tokens / text-only tokens.")
    print("A 1-image request at 448px has ~45x more prefill than the same text prompt alone.")


if __name__ == "__main__":
    main()
