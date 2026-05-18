"""HuggingFace Qwen2-VL processor wrapper — token + vision tensor prep."""

from __future__ import annotations

import os
from typing import Any

from transformers import AutoConfig, AutoProcessor

from nanovllm.multimodal.messages import ImageInput, VlmMessage


def is_qwen_vl_model(model_path: str) -> bool:
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model_type = getattr(cfg, "model_type", "") or ""
    architectures = getattr(cfg, "architectures", []) or []
    arch = " ".join(architectures).lower()
    return "qwen2_vl" in model_type or "qwen2_5_vl" in model_type or "qwen2vl" in arch


def _open_image(source: str | os.PathLike):
    try:
        from PIL import Image
    except ImportError as e:
        raise ImportError("Install multimodal extras: pip install 'nanovllm-mm[mm]'") from e
    path = str(source)
    if path.startswith(("http://", "https://")):
        import requests

        resp = requests.get(path, timeout=30)
        resp.raise_for_status()
        from io import BytesIO

        return Image.open(BytesIO(resp.content)).convert("RGB")
    return Image.open(path).convert("RGB")


def _build_hf_content(msg: VlmMessage) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for img in msg.images:
        parts.append({"type": "image", "image": _open_image(img.source)})
    if msg.text:
        parts.append({"type": "text", "text": msg.text})
    return parts


class Qwen2VLProcessorWrapper:
    """Prepares model inputs via official Qwen2-VL AutoProcessor."""

    def __init__(self, model_path: str):
        if not is_qwen_vl_model(model_path):
            raise ValueError(
                f"Model at {model_path} does not look like Qwen2-VL. "
                "Use a Qwen2-VL / Qwen2.5-VL checkpoint."
            )
        self.model_path = model_path
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    def apply_chat(
        self,
        messages: list[VlmMessage],
        *,
        add_generation_prompt: bool = True,
    ) -> dict[str, Any]:
        """Return processor batch (pixel_values, input_ids, attention_mask, ...)."""
        hf_messages = []
        for m in messages:
            hf_messages.append({"role": m.role, "content": _build_hf_content(m)})
        text = self.processor.apply_chat_template(
            hf_messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        images = []
        for m in messages:
            for img in m.images:
                images.append(_open_image(img.source))
        if images:
            return self.processor(text=[text], images=images, return_tensors="pt")
        return self.processor(text=[text], return_tensors="pt")
