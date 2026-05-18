<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# nanovllm-mm

Fork of [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) for **multimodal (Qwen2-VL)** experiments. See [FORK.md](FORK.md).

Upstream text inference is unchanged. Multimodal work lives under `nanovllm/multimodal/`:

| Component | Purpose |
|-----------|---------|
| `processor.py` | Qwen2-VL `AutoProcessor` — images + chat template |
| `hf_engine.py` | Full-model HF bridge (generate with image) |
| `native_plan.py` | Roadmap to port vision into `model_runner` |

### Multimodal quick start

```bash
pip install -e ".[mm]"
huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct --local-dir ~/models/Qwen2.5-VL-3B-Instruct

# Inspect processor tensors (downloads processor config)
python examples/vlm_processor_inspect.py --model ~/models/Qwen2.5-VL-3B-Instruct --image ./assets/logo.png

# End-to-end generation (GPU)
python examples/vlm_hf_generate.py --model ~/models/Qwen2.5-VL-3B-Instruct --image ./assets/logo.png
```

Native nano-vllm scheduling + CUDA graphs for VLMs are **not implemented yet** — use the HF bridge to validate workloads, then port ViT/merger per `nanovllm/multimodal/native_plan.py`.

---

# Nano-vLLM (upstream)

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)