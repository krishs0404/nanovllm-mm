#!/usr/bin/env python3
"""
End-to-end VLM generation via HuggingFace bridge (multimodal path).

Requires GPU + model weights for reasonable speed:
  huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct --local-dir ~/models/Qwen2.5-VL-3B-Instruct

  python examples/vlm_hf_generate.py --model ~/models/Qwen2.5-VL-3B-Instruct --image /path/to.jpg
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nanovllm.multimodal.hf_engine import HfVlmEngine
from nanovllm.multimodal.messages import ImageInput, VlmMessage
from nanovllm.sampling_params import SamplingParams


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF model path or repo id")
    p.add_argument("--image", required=True, help="Image file path")
    p.add_argument("--prompt", default="Describe this image briefly.")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.01)
    args = p.parse_args()

    engine = HfVlmEngine(args.model)
    out = engine.generate(
        [VlmMessage.user(args.prompt, ImageInput(args.image))],
        SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens),
    )

    print(f"Latency: {out.latency_s:.2f}s")
    print(f"Tokens: prompt={out.prompt_tokens} completion={out.completion_tokens}")
    print(f"Output: {out.text!r}")


if __name__ == "__main__":
    main()
