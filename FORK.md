# Fork: nanovllm-mm

Based on [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) (readable ~1.2k LOC vLLM-style engine).

## Why fork

- **agentserve** — custom Llama engine + agent scheduling (separate repo)
- **vlm-sched-perf** — SGLang multimodal *scheduler* profiling ([Modal IPC cache story](https://modal.com/blog/boosting-multimodal-inference-performance-by-greater-than-10-with-a-single-python-dictionary))
- **nanovllm-mm** — extend nano-vllm with **multimodal model** support (Qwen2-VL), eventually native vision in `model_runner`

## Status

| Layer | Status |
|-------|--------|
| Text Qwen3 path (upstream) | Unchanged |
| `multimodal/processor.py` | Qwen2-VL AutoProcessor wrapper |
| `multimodal/hf_engine.py` | Full HF generate bridge (works with GPU + weights) |
| Native ViT + merged prefill in `ModelRunner` | Not started — see `multimodal/native_plan.py` |

## Related repos

```
code/
  nano-vllm-reference/   upstream mirror (read-only reference)
  nanovllm-mm/           this fork — multimodal experiments
  agentserve/            agent-aware scheduling
  vlm-sched-perf/        SGLang scheduler benchmarks
```
