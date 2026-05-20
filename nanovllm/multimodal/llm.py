"""
VlmLLM — native multimodal generation through nanovllm's engine.

Flow:
  1. Process image + text through Qwen2VLProcessorWrapper (get token_ids,
     pixel_values, image_grid_thw).
  2. Run Qwen2VLVisionBridge.get_merged_embeds() to produce inputs_embeds:
     vision ViT output spliced into text token positions.
  3. Create a Sequence with is_multimodal=True and inputs_embeds attached.
  4. Submit to LLMEngine; model_runner.prepare_prefill uses inputs_embeds
     directly (B3 path) instead of the token embedding table.
  5. Decode normally — after prefill, all remaining steps are text-only.

Limitations (documented):
  - enforce_eager=True only: CUDA graphs capture input_ids shape, not
    inputs_embeds — multimodal prefill bypasses graph capture (safe but
    slower than CUDA graph decode).
  - M-RoPE approximation: standard 1-D RoPE used for position embeddings;
    spatial height/width frequencies are not applied.  See qwen2_vl.py.
  - Single image per request only.  Multi-image batching is straightforward
    to add but not yet implemented.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.sequence import Sequence
from nanovllm.multimodal.messages import ImageInput, VlmMessage
from nanovllm.multimodal.processor import Qwen2VLProcessorWrapper
from nanovllm.models.qwen2_vl import Qwen2VLVisionBridge
from nanovllm.sampling_params import SamplingParams


@dataclass
class VlmOutput:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class VlmLLM:
    """
    Native multimodal engine — image goes through HF vision tower,
    text decodes through nanovllm's Qwen2/3 backbone.

    Args:
        model: Path to Qwen2-VL / Qwen2.5-VL checkpoint.
        enforce_eager: Must be True for multimodal prefill (no CUDA graph).
        **engine_kwargs: Forwarded to LLMEngine (max_num_seqs, etc.).
    """

    def __init__(
        self,
        model: str,
        *,
        enforce_eager: bool = True,
        dtype: torch.dtype = torch.float16,
        **engine_kwargs,
    ):
        if not enforce_eager:
            raise ValueError(
                "VlmLLM requires enforce_eager=True — multimodal prefill uses "
                "inputs_embeds which is incompatible with CUDA graph capture."
            )
        self.model_path = model
        self.dtype = dtype
        self.processor = Qwen2VLProcessorWrapper(model)
        self.vision = Qwen2VLVisionBridge(model, dtype=dtype)
        self.engine = LLMEngine(model, enforce_eager=enforce_eager, **engine_kwargs)

    # ── Internal helpers ───────────────────────────────────────────────────

    def _build_sequence(
        self,
        messages: list[VlmMessage],
        sampling_params: SamplingParams,
    ) -> Sequence:
        batch = self.processor.apply_chat(messages)
        token_ids: list[int] = batch["input_ids"][0].tolist()
        has_image = "pixel_values" in batch and batch["pixel_values"] is not None

        seq = Sequence(token_ids, sampling_params)
        if has_image:
            pixel_values = batch["pixel_values"]
            image_grid_thw = batch["image_grid_thw"]
            embed_tokens = self.engine.model_runner.model.model.embed_tokens
            inputs_embeds = self.vision.get_merged_embeds(
                token_ids, pixel_values, image_grid_thw, embed_tokens
            )
            seq.is_multimodal = True
            seq.inputs_embeds = inputs_embeds.cpu()   # CPU until prefill step
            seq.image_grid_thw = image_grid_thw
        return seq

    # ── Public API ─────────────────────────────────────────────────────────

    def generate(
        self,
        messages: list[VlmMessage],
        sampling_params: SamplingParams,
    ) -> VlmOutput:
        """Generate for a single conversation (one image supported)."""
        t0 = time.perf_counter()
        seq = self._build_sequence(messages, sampling_params)
        prompt_len = seq.num_prompt_tokens
        self.engine.scheduler.add(seq)

        outputs: dict[int, list[int]] = {}
        while not self.engine.is_finished():
            out, _ = self.engine.step()
            for seq_id, tok_ids in out:
                outputs[seq_id] = tok_ids

        latency = time.perf_counter() - t0
        tok_ids = outputs[seq.seq_id]
        text = self.engine.tokenizer.decode(tok_ids, skip_special_tokens=True)
        return VlmOutput(
            text=text,
            prompt_tokens=prompt_len,
            completion_tokens=len(tok_ids),
            latency_s=latency,
        )
