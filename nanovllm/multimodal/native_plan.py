"""
Roadmap: native Qwen2-VL inside nano-vllm model_runner (not implemented yet).

Integration points in upstream nano-vllm:
  - engine/sequence.py     — optional pixel_values + image_grid_thw metadata
  - engine/model_runner.py — prefill: inputs_embeds = merge(vision, text embeds)
  - models/qwen2_vl.py     — ViT + merger + Qwen2 decoder (port from HF weights)
  - layers/attention.py    — mrope / multimodal position ids for Qwen2-VL

Phases:
  1. HF bridge (hf_engine.py) — DONE
  2. Processor-only bench — token/grid counts without GPU
  3. Vision prefill in ModelRunner — run ViT once, cache vision KV or embeds
  4. Decode on native Qwen3/2 backbone with expanded sequence length
  5. Scheduler: multimodal request metadata for host-side profiling (see vlm-sched-perf)
"""

NATIVE_STATUS = "hf_bridge_only"
