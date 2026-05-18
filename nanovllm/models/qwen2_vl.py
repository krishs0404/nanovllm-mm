"""
Qwen2-VL native model (skeleton).

Port plan:
  1. VisionTransformer + patch embed from HF state_dict keys
  2. merger MLP → hidden_size
  3. Reuse Qwen3 decoder layers with mrope position ids during prefill

Until implemented, use nanovllm.multimodal.HfVlmEngine.
"""

raise NotImplementedError(
    "Native Qwen2-VL is not wired into ModelRunner yet. "
    "Use: from nanovllm.multimodal.hf_engine import HfVlmEngine"
)
