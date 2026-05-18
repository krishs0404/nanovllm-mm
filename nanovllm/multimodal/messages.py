"""Multimodal chat message types (minimal vLLM-style)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union


@dataclass(frozen=True)
class ImageInput:
    """Image attached to a user turn."""

    source: Union[str, Path]  # filesystem path or http(s) URL
    max_pixels: int | None = None  # passed through to qwen-vl-utils when set


@dataclass(frozen=True)
class VlmMessage:
    role: str
    text: str
    images: tuple[ImageInput, ...] = ()

    @staticmethod
    def user(text: str, *images: ImageInput) -> "VlmMessage":
        return VlmMessage(role="user", text=text, images=images)
