"""
HuggingFace bridge for Qwen2-VL — run full model while native vision is WIP.

This is intentionally separate from nano-vllm's CUDA graph / paged-KV path.
Use it to validate prompts, processors, and multimodal workloads before
porting the vision tower into nanovllm.models.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
try:
    from transformers import AutoModelForVision2Seq
except ImportError:
    # transformers ≥5.0 renamed AutoModelForVision2Seq
    from transformers import AutoModelForImageTextToText as AutoModelForVision2Seq
from transformers import AutoProcessor

from nanovllm.multimodal.messages import VlmMessage
from nanovllm.multimodal.processor import is_qwen_vl_model
from nanovllm.sampling_params import SamplingParams


@dataclass
class VlmGenerateOutput:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class HfVlmEngine:
    """Minimal VLM engine API shaped like nano-vllm LLM.generate."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str | None = None,
        dtype: torch.dtype = torch.float16,
    ):
        if not is_qwen_vl_model(model_path):
            raise ValueError(f"Not a Qwen2-VL model: {model_path}")
        self.model_path = model_path
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map=device if device != "cpu" else None,
            trust_remote_code=True,
            attn_implementation="eager",
        )
        if device == "cpu":
            self.model = self.model.to(device)
        self.model.eval()

    def _prepare_inputs(self, messages: list[VlmMessage]) -> dict[str, Any]:
        from nanovllm.multimodal.processor import Qwen2VLProcessorWrapper

        return Qwen2VLProcessorWrapper(self.model_path).apply_chat(messages)

    @torch.inference_mode()
    def generate(
        self,
        messages: list[VlmMessage],
        sampling_params: SamplingParams,
    ) -> VlmGenerateOutput:
        inputs = self._prepare_inputs(messages)
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        t0 = time.perf_counter()
        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=sampling_params.max_tokens,
            do_sample=sampling_params.temperature > 0,
            temperature=max(sampling_params.temperature, 1e-5),
        )
        latency = time.perf_counter() - t0

        prompt_len = inputs["input_ids"].shape[-1]
        gen_ids = out_ids[0, prompt_len:]
        text = self.processor.decode(gen_ids, skip_special_tokens=True)
        return VlmGenerateOutput(
            text=text,
            prompt_tokens=prompt_len,
            completion_tokens=len(gen_ids),
            latency_s=latency,
        )

    def generate_batch(
        self,
        batch: list[list[VlmMessage]],
        sampling_params: SamplingParams,
    ) -> list[VlmGenerateOutput]:
        return [self.generate(msgs, sampling_params) for msgs in batch]
