#!/usr/bin/env python3
"""
End-to-end VLM generation through the native nanovllm engine (not HF bridge).

Vision path: HF Qwen2-VL ViT  →  get_merged_embeds  →  inputs_embeds
Text decode: nanovllm Qwen3ForCausalLM backbone  →  continuous batching

Usage:
  python examples/vlm_native_generate.py \
      --model ~/models/Qwen2.5-VL-3B-Instruct \
      --image assets/logo.png \
      --prompt "Describe this image in one sentence."
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nanovllm.multimodal.llm import VlmLLM
from nanovllm.multimodal.messages import ImageInput, VlmMessage
from nanovllm.sampling_params import SamplingParams


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path to Qwen2-VL checkpoint")
    p.add_argument("--image", required=True, help="Image path or URL")
    p.add_argument("--prompt", default="Describe this image in one sentence.")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0)
    args = p.parse_args()

    print(f"Loading VlmLLM from {args.model} ...")
    engine = VlmLLM(args.model, enforce_eager=True)

    sp = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)
    msg = [VlmMessage.user(args.prompt, ImageInput(args.image))]

    print("Generating ...")
    out = engine.generate(msg, sp)

    print(f"\nLatency:    {out.latency_s:.2f}s")
    print(f"Tokens:     prompt={out.prompt_tokens}  completion={out.completion_tokens}")
    print(f"Output:     {out.text!r}")


if __name__ == "__main__":
    main()
