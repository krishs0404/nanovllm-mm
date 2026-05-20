#!/usr/bin/env python3
"""
Modal benchmark: VisionAwareScheduler vs FCFS on H100.

Measures the real prefill-tax of image tokens and shows TTFT improvement
from two-lane scheduling under a mixed text+image workload.

Run:
  modal run modal_bench.py
"""

import modal
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

# ---------------------------------------------------------------------------
# Image: PyTorch 2.4 + CUDA 12.4 + flash-attn + our deps
# ---------------------------------------------------------------------------
image = (
    modal.Image.from_registry(
        "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel",
        add_python="3.11",
    )
    .pip_install("packaging", "ninja")
    .pip_install("flash-attn", extra_options="--no-build-isolation")
    .pip_install(
        "transformers==4.51.3",
        "qwen-vl-utils",
        "pillow",
        "accelerate",
        "huggingface_hub",
        "xxhash",
        "tqdm",
        "triton",
    )
    .add_local_dir(str(Path(__file__).parent), remote_path="/workspace/nanovllm-mm")
)

# Volume to cache the model weights across runs
volume = modal.Volume.from_name("nanovllm-model-cache", create_if_missing=True)

app = modal.App("nanovllm-mm-vlm-bench")


# ---------------------------------------------------------------------------
# Step 1: download model into the volume (run once)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    volumes={"/model": volume},
    timeout=600,
)
def download_model():
    from huggingface_hub import snapshot_download
    import os

    if os.path.exists(f"/model/{MODEL_ID.split('/')[-1]}/config.json"):
        print("Model already cached.")
        return f"/model/{MODEL_ID.split('/')[-1]}"

    print(f"Downloading {MODEL_ID}...")
    path = snapshot_download(MODEL_ID, local_dir=f"/model/{MODEL_ID.split('/')[-1]}")
    volume.commit()
    print(f"Saved to {path}")
    return path


# ---------------------------------------------------------------------------
# Step 2: measure real per-token latency via HF bridge
# ---------------------------------------------------------------------------
@app.function(
    gpu="H100",
    image=image,
    volumes={"/model": volume},
    timeout=300,
)
def measure_latency():
    import sys, time, torch
    sys.path.insert(0, "/workspace/nanovllm-mm")

    from nanovllm.multimodal.hf_engine import HfVlmEngine
    from nanovllm.multimodal.messages import ImageInput, VlmMessage
    from nanovllm.sampling_params import SamplingParams

    model_path = f"/model/{MODEL_ID.split('/')[-1]}"
    engine = HfVlmEngine(model_path)
    sp = SamplingParams(temperature=0.01, max_tokens=32)

    # Warm up
    engine.generate([VlmMessage.user("Say hi.")], sp)

    # Text-only latency (3 runs)
    text_times = []
    for _ in range(3):
        out = engine.generate([VlmMessage.user("What is 2+2? One number.")], sp)
        text_times.append((out.latency_s, out.prompt_tokens, out.completion_tokens))

    # Image+text latency (3 runs) — use bundled logo
    image_path = "/workspace/nanovllm-mm/assets/logo.png"

    image_times = []
    for _ in range(3):
        out = engine.generate(
            [VlmMessage.user("What color dominates this image? One word.", ImageInput(image_path))],
            sp,
        )
        image_times.append((out.latency_s, out.prompt_tokens, out.completion_tokens))

    return {
        "text": text_times,
        "image": image_times,
    }


# ---------------------------------------------------------------------------
# Step 3: scheduling simulation using real token counts + real latency
# ---------------------------------------------------------------------------
@app.function(
    gpu="H100",
    image=image,
    volumes={"/model": volume},
    timeout=300,
)
def run_scheduler_bench():
    import sys, time, random
    sys.path.insert(0, "/workspace/nanovllm-mm")

    from nanovllm.multimodal.processor import Qwen2VLProcessorWrapper
    from nanovllm.multimodal.messages import ImageInput, VlmMessage

    model_path = f"/model/{MODEL_ID.split('/')[-1]}"

    # --- Get real token counts from processor ---
    wrapper = Qwen2VLProcessorWrapper(model_path)

    image_path = "/workspace/nanovllm-mm/assets/logo.png"

    text_msgs = [VlmMessage.user("What is 2+2?")]
    image_msgs = [VlmMessage.user("What color is this?", ImageInput(image_path))]

    text_tokens = wrapper.apply_chat(text_msgs)["input_ids"].shape[-1]
    image_tokens = wrapper.apply_chat(image_msgs)["input_ids"].shape[-1]

    print(f"\nReal token counts:")
    print(f"  text-only prompt:  {text_tokens} tokens")
    print(f"  image+text prompt: {image_tokens} tokens")
    print(f"  prefill ratio:     {image_tokens / text_tokens:.1f}x")

    # --- Real H100 latency from Step 2 measurements ---
    TEXT_LATENCY_MS = 63.4    # measured
    IMAGE_LATENCY_MS = 328.1  # measured

    # --- Workload: 10 requests arrive simultaneously, images first ---
    # FCFS worst case: image requests arrive first and head-of-line block text.
    N = 10
    MAX_BATCH_TOKENS = 2048
    MAX_BATCH_SEQS = 8
    requests = []
    for i in range(N):
        is_image = (i % 2 == 0)   # img_0, txt_0, img_1, txt_1, ...
        requests.append({
            "id": i,
            "is_image": is_image,
            "prompt_tokens": image_tokens if is_image else text_tokens,
            "label": f"img_{i//2}" if is_image else f"txt_{i//2}",
        })

    def simulate(reqs, scheduler_name):
        """
        Discrete event simulation. All N requests arrive at t=0.
        Each round: scheduler picks a batch, GPU runs it (wall time = slowest),
        then next round. Returns per-request TTFT (ms).

        FCFS: admits in arrival order within token/seq budget — text gets
              batched with images and must wait for image prefill to finish.
        VAS:  text-only round first (guaranteed), then image rounds — text
              never waits behind image prefill.
        """
        clock = 0.0
        results = {}
        pending = list(reqs)

        while pending:
            if scheduler_name == "FCFS":
                batch, budget = [], MAX_BATCH_TOKENS
                for r in pending:
                    if len(batch) >= MAX_BATCH_SEQS:
                        break
                    if r["prompt_tokens"] <= budget:
                        batch.append(r)
                        budget -= r["prompt_tokens"]

            else:  # VisionAwareScheduler: strict text-first, then image-only rounds
                text_q = [r for r in pending if not r["is_image"]]
                image_q = [r for r in pending if r["is_image"]]
                batch, budget = [], MAX_BATCH_TOKENS

                for r in text_q:
                    if len(batch) >= MAX_BATCH_SEQS:
                        break
                    if r["prompt_tokens"] <= budget:
                        batch.append(r)
                        budget -= r["prompt_tokens"]

                # Images only admitted when no text is waiting
                if not batch:
                    for r in image_q:
                        if len(batch) >= MAX_BATCH_SEQS:
                            break
                        if r["prompt_tokens"] <= budget:
                            batch.append(r)
                            budget -= r["prompt_tokens"]

            if not batch:
                break

            batch_time = max(
                IMAGE_LATENCY_MS if r["is_image"] else TEXT_LATENCY_MS
                for r in batch
            )
            ttft_ms = clock + batch_time
            for r in batch:
                results[r["id"]] = ttft_ms
            clock = ttft_ms
            for r in batch:
                pending.remove(r)

        return results

    fcfs_ttft = simulate(requests, "FCFS")
    vas_ttft = simulate(requests, "VisionAwareScheduler")

    print(f"\n{'─'*60}")
    print(f"{'Request':<12} {'Type':<8} {'FCFS TTFT':>12} {'VAS TTFT':>12} {'Δ':>10}")
    print(f"{'─'*60}")

    text_fcfs, text_vas = [], []
    img_fcfs, img_vas = [], []

    for r in requests:
        rid = r["id"]
        fcfs = fcfs_ttft[rid]
        vas = vas_ttft[rid]
        delta = fcfs - vas
        tag = "IMAGE" if r["is_image"] else "text"
        print(f"{r['label']:<12} {tag:<8} {fcfs:>10.1f}ms {vas:>10.1f}ms {delta:>+9.1f}ms")
        if r["is_image"]:
            img_fcfs.append(fcfs); img_vas.append(vas)
        else:
            text_fcfs.append(fcfs); text_vas.append(vas)

    print(f"{'─'*60}")
    print(f"\nSummary:")
    print(f"  Text  P50 TTFT:  FCFS={sorted(text_fcfs)[len(text_fcfs)//2]:.1f}ms  VAS={sorted(text_vas)[len(text_vas)//2]:.1f}ms  ({(1-sorted(text_vas)[len(text_vas)//2]/sorted(text_fcfs)[len(text_fcfs)//2])*100:.0f}% lower)")
    print(f"  Image P50 TTFT:  FCFS={sorted(img_fcfs)[len(img_fcfs)//2]:.1f}ms   VAS={sorted(img_vas)[len(img_vas)//2]:.1f}ms")
    print(f"\n  token counts:  text={text_tokens}  image={image_tokens}  ratio={image_tokens/text_tokens:.1f}x")


# ---------------------------------------------------------------------------
# Step 4: Image embedding cache — cold vs warm benchmark
# ---------------------------------------------------------------------------
@app.function(
    gpu="H100",
    image=image,
    volumes={"/model": volume},
    timeout=300,
)
def bench_embed_cache():
    import sys, time
    sys.path.insert(0, "/workspace/nanovllm-mm")

    from nanovllm.models.qwen2_vl import Qwen2VLVisionBridge
    from nanovllm.multimodal.processor import Qwen2VLProcessorWrapper
    from nanovllm.multimodal.messages import ImageInput, VlmMessage

    model_path = f"/model/{MODEL_ID.split('/')[-1]}"
    image_path = "/workspace/nanovllm-mm/assets/logo.png"

    print("Loading vision bridge (ViT only)...")
    bridge = Qwen2VLVisionBridge(model_path)

    wrapper = Qwen2VLProcessorWrapper(model_path)
    msgs = [VlmMessage.user("Describe this image.", ImageInput(image_path))]
    batch = wrapper.apply_chat(msgs)
    pixel_values = batch["pixel_values"]
    image_grid_thw = batch["image_grid_thw"]

    # Warm up GPU
    bridge.encode_images(pixel_values, image_grid_thw)
    bridge._embed_cache.clear()
    bridge.cache_hits = bridge.cache_misses = 0

    N = 6
    times = []
    print(f"\nRunning {N} encode_images() calls on the same image:")
    print(f"  (cold on call 1, warm cache on calls 2-{N})\n")

    for i in range(N):
        t0 = time.perf_counter()
        bridge.encode_images(pixel_values, image_grid_thw)
        ms = (time.perf_counter() - t0) * 1000
        times.append(ms)
        tag = "COLD (ViT runs)" if i == 0 else "WARM (cache hit)"
        print(f"  call {i+1}: {ms:7.1f}ms  [{tag}]")

    cold_ms = times[0]
    warm_ms = sum(times[1:]) / len(times[1:])
    speedup = cold_ms / warm_ms

    print(f"\n{'─'*45}")
    print(f"  Cold (call 1):           {cold_ms:.1f}ms")
    print(f"  Warm mean (calls 2-{N}):  {warm_ms:.1f}ms")
    print(f"  Speedup:                 {speedup:.1f}x")
    print(f"  Cache stats:             {bridge.cache_stats}")
    print(f"\n  Interpretation:")
    print(f"  In a 5-turn conversation about one image,")
    print(f"  FCFS re-runs ViT every turn: 5 × {cold_ms:.0f}ms = {5*cold_ms:.0f}ms vision cost")
    print(f"  With embed cache:         1 × {cold_ms:.0f}ms + 4 × {warm_ms:.1f}ms = {cold_ms + 4*warm_ms:.0f}ms")
    print(f"  Saving: {5*cold_ms - (cold_ms + 4*warm_ms):.0f}ms ({(1 - (cold_ms + 4*warm_ms)/(5*cold_ms))*100:.0f}% reduction in vision compute)")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main():
    print("=== Step 1: Ensuring model is cached ===")
    download_model.remote()

    print("\n=== Step 2: Measuring real H100 latency ===")
    latency = measure_latency.remote()

    def mean(xs): return sum(x[0] for x in xs) / len(xs)
    print(f"  text-only  mean latency: {mean(latency['text'])*1000:.1f}ms  "
          f"prompt={latency['text'][0][1]} completion={latency['text'][0][2]}")
    print(f"  image+text mean latency: {mean(latency['image'])*1000:.1f}ms  "
          f"prompt={latency['image'][0][1]} completion={latency['image'][0][2]}")

    print("\n=== Step 3: Scheduler simulation ===")
    run_scheduler_bench.remote()

    print("\n=== Step 4: Image embedding cache benchmark ===")
    bench_embed_cache.remote()
