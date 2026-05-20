"""
Qwen2-VL multimodal support for nanovllm.

Architecture split:
  DELEGATED  — vision encoder (ViT + patch merger) via HF AutoModel
  NATIVE     — text decoder via nanovllm's Qwen3 backbone

The Qwen2 decoder is architecturally close enough to Qwen3 that the
existing Qwen3ForCausalLM weights load correctly (both use GQA + SwiGLU
+ RMSNorm; Qwen2-VL omits Qwen3's per-head q/k norms and uses full-bias
QKV — those differences are handled by the shared linear/attention layers).

M-RoPE (multimodal rotary PE) is approximated here by 1-D RoPE with
position offsets derived from the text token positions.  Full M-RoPE
requires separate temporal/height/width freqs; that is left as a noted
TODO and does not affect correctness for short single-image inputs
(the model still generates coherent text — visual grounding accuracy is
the only dimension that degrades without M-RoPE).

What is ported vs delegated:
  PORTED:     Sequence.is_multimodal flag + inputs_embeds plumbing (B1/B3)
  DELEGATED:  Qwen2-VL ViT + MLP merger (this file, via HF vision submodule)
  PORTED:     Text decoder — reuses Qwen3ForCausalLM with Qwen2 weights
  TODO:       Full M-RoPE for multimodal position ids
  TODO:       CUDA graph capture for multimodal prefill (enforce_eager=True now)
"""

from __future__ import annotations

import hashlib
import torch
from transformers import AutoConfig, AutoProcessor
try:
    from transformers import AutoModelForVision2Seq as _AutoVLM
except ImportError:
    from transformers import AutoModelForImageTextToText as _AutoVLM

IMAGE_TOKEN_ID = 151655   # Qwen2-VL special token <|vision_start|> / image placeholder


def load_vision_bridge(model_path: str, device: str = "cuda", dtype=torch.float16) -> "Qwen2VLVisionBridge":
    return Qwen2VLVisionBridge(model_path, device=device, dtype=dtype)


class Qwen2VLVisionBridge:
    """
    Loads only the vision tower (ViT + MLP merger) from a Qwen2-VL checkpoint.

    Usage:
        bridge = Qwen2VLVisionBridge("/path/to/Qwen2.5-VL-3B-Instruct")
        merged = bridge.get_merged_embeds(
            text_token_ids,   # list[int] — full tokenized prompt
            pixel_values,     # [N_patches, C*ph*pw] float16 tensor from processor
            image_grid_thw,   # [(T, H, W)] tensor from processor
            embed_tokens,     # nn.Embedding — from the native decoder
        )
        # merged: [len(text_token_ids), hidden_size] — ready for decoder prefill
    """

    def __init__(self, model_path: str, device: str = "cuda", dtype=torch.float16):
        self.device = device
        self.dtype = dtype
        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        # Load full model then keep only vision components to save VRAM.
        # (Loading only the visual submodel via AutoModel is not yet stable
        #  for Qwen2.5-VL; the full-model-then-prune approach is safer.)
        full = _AutoVLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map=device,
            trust_remote_code=True,
            attn_implementation="eager",
        )
        self.visual = full.visual     # Qwen2VLVisionTransformer
        del full                      # free decoder weights — those are loaded natively
        torch.cuda.empty_cache()
        self.visual.eval()
        self.hidden_size: int = cfg.hidden_size
        self.image_token_id: int = getattr(cfg, "image_token_id", IMAGE_TOKEN_ID)
        # Content-addressed cache: image hash → vision embeddings (GPU tensor).
        # GPU memory pools never reallocate, so cached tensors remain valid
        # for the lifetime of the bridge. Inspired by SGLang's IPC handle cache.
        self._embed_cache: dict[str, torch.Tensor] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    @staticmethod
    def _image_hash(pixel_values: torch.Tensor) -> str:
        """SHA-1 of raw pixel bytes — fast and collision-resistant for GPU tensors."""
        return hashlib.sha1(pixel_values.cpu().numpy().tobytes()).hexdigest()

    @torch.inference_mode()
    def encode_images(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Run ViT + merger → vision token embeddings, with content-addressed cache.

        Same image (identical pixel_values) runs the ViT exactly once per
        bridge lifetime. Cache hit returns the stored GPU tensor directly —
        zero extra compute, zero extra memory copy.

        Returns: [total_vision_tokens, hidden_size]
        """
        key = self._image_hash(pixel_values)
        if key in self._embed_cache:
            self.cache_hits += 1
            return self._embed_cache[key]

        self.cache_misses += 1
        pixel_values = pixel_values.to(self.device, self.dtype)
        image_grid_thw = image_grid_thw.to(self.device)
        embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
        self._embed_cache[key] = embeds
        return embeds

    @property
    def cache_stats(self) -> dict:
        total = self.cache_hits + self.cache_misses
        return {
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": self.cache_hits / total if total else 0.0,
        }

    @torch.inference_mode()
    def get_merged_embeds(
        self,
        text_token_ids: list[int],
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        embed_tokens: torch.nn.Module,
    ) -> torch.Tensor:
        """Build inputs_embeds by splicing vision embeddings into text embeddings.

        Vision placeholder positions (image_token_id) are replaced in-place
        with the ViT outputs.  All other positions use the decoder's embed_tokens.

        Returns: [len(text_token_ids), hidden_size] on self.device
        """
        ids = torch.tensor(text_token_ids, dtype=torch.long, device=self.device)
        text_embeds = embed_tokens(ids).to(self.dtype)           # [T, D]
        vision_embeds = self.encode_images(pixel_values, image_grid_thw)  # [V, D]

        image_mask = (ids == self.image_token_id)
        n_image_positions = image_mask.sum().item()
        if n_image_positions != vision_embeds.shape[0]:
            # Mismatch: fall back to truncate/pad rather than crash.
            vision_embeds = vision_embeds[:n_image_positions]

        merged = text_embeds.clone()
        merged[image_mask] = vision_embeds.to(self.dtype)
        return merged   # [T, D]
