# HF Bridge Baseline Results

**Server:** H100 SXM5, CUDA 13.0, torch 2.11.0+cu130  
**Model:** Qwen2.5-VL-3B-Instruct  
**transformers:** 4.51.3, `attn_implementation="eager"`  
**Date:** 2026-05-18

---

## A4 — End-to-End HF Generate

```
python examples/vlm_hf_generate.py \
  --model /workspace/Qwen2.5-VL-3B-Instruct \
  --image assets/logo.png \
  --prompt "Describe this image in one sentence." \
  --max-tokens 64
```

```
Latency: 1.56s
Tokens: prompt=694 completion=39
Output: 'The image features the logo for "Nano-vLLM," which includes a stylized
         blue hummingbird and a background of hexagonal patterns, suggesting a
         connection to nanotechnology or advanced computing.'
```

---

## A5 — Text-only vs Image+Text Latency (n=5)

```
python examples/vlm_bench_compare.py \
  --model /workspace/Qwen2.5-VL-3B-Instruct \
  --image assets/logo.png -n 5
```

| Mode       | Mean latency | Last output |
|------------|-------------|-------------|
| text_only  | 0.162s      | `'4'`       |
| image+text | 0.210s      | `'Blue'`    |

Vision overhead: **+48ms (+30%)** over text-only at 32-token decode budget.  
Prompt tokens with image: 694 (vs ~10 text-only) — most latency is prefill encoding.
