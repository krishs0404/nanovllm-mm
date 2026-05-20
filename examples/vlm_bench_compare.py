#!/usr/bin/env python3
"""
Compare text-only vs image+text on the HF bridge (latency / tokens).

Useful before porting vision into native model_runner — establishes baseline.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nanovllm.multimodal.hf_engine import HfVlmEngine
from nanovllm.multimodal.messages import ImageInput, VlmMessage
from nanovllm.sampling_params import SamplingParams


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("-n", type=int, default=3)
    args = p.parse_args()

    engine = HfVlmEngine(args.model)
    sp = SamplingParams(temperature=0.01, max_tokens=32)

    text_only = [VlmMessage.user("What is 2+2? Reply with one number.")]
    with_image = [VlmMessage.user("What color dominates this image? One word.", ImageInput(args.image))]

    for label, msgs in [("text_only", text_only), ("image+text", with_image)]:
        times = []
        for _ in range(args.n):
            out = engine.generate(msgs, sp)
            times.append(out.latency_s)
        mean = sum(times) / len(times)
        print(f"{label:12}  mean_latency={mean:.3f}s  last_out={out.text[:80]!r}...")


if __name__ == "__main__":
    main()
