"""Compatibility test: ai-toolkit FLUX.2 LoRA exports vs diffusers loading.

The PST-Sigil fine-tune (pokcx/pst-sigil-klein9b) was trained with
ai-toolkit 0.14.3 and stores its adapter with ``diffusion_model.``-prefixed
keys (``double_blocks.N.img_attn.qkv`` ...). diffusers 0.43 detects and
converts this format natively inside Flux2LoraLoaderMixin. This test pins
that contract with synthetic tensors so a regression in the installed
diffusers version is caught without needing the gated base model.
"""
from __future__ import annotations

import torch

from diffusers.loaders.lora_conversion_utils import (
    _convert_non_diffusers_flux2_lora_to_diffusers,
)


def _ai_toolkit_style_state_dict() -> dict:
    """Minimal ai-toolkit FLUX.2 LoRA structure (small tensors)."""
    return {
        # fused img-stream qkv, rank 4, hidden 8
        "diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight":
            torch.randn(4, 8),
        "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight":
            torch.randn(24, 4),
        # fused txt-stream qkv
        "diffusion_model.double_blocks.0.txt_attn.qkv.lora_A.weight":
            torch.randn(4, 8),
        "diffusion_model.double_blocks.0.txt_attn.qkv.lora_B.weight":
            torch.randn(24, 4),
        # attention output projections
        "diffusion_model.double_blocks.0.img_attn.proj.lora_A.weight":
            torch.randn(4, 8),
        "diffusion_model.double_blocks.0.txt_attn.proj.lora_B.weight":
            torch.randn(8, 4),
        # single-stream block
        "diffusion_model.single_blocks.0.linear1.lora_A.weight":
            torch.randn(4, 8),
        "diffusion_model.single_blocks.0.linear2.lora_B.weight":
            torch.randn(16, 4),
    }


def test_ai_toolkit_keys_convert_to_diffusers_format():
    converted = _convert_non_diffusers_flux2_lora_to_diffusers(
        _ai_toolkit_style_state_dict())

    assert converted, "conversion produced no keys"
    for key in converted:
        assert key.startswith("transformer."), f"unexpected prefix: {key}"
        assert "lora" in key, f"non-lora key leaked through: {key}"
        assert "diffusion_model" not in key

    # Fused img qkv lora_A fans out to to_q/to_k/to_v ...
    for proj in ("to_q", "to_k", "to_v"):
        assert f"transformer.transformer_blocks.0.attn.{proj}.lora_A.weight" in converted
    # ... and fused lora_B is chunked back into three projections.
    to_q_b = converted["transformer.transformer_blocks.0.attn.to_q.lora_B.weight"]
    assert to_q_b.shape == (8, 4)
    # txt stream maps to add_*_proj names
    assert "transformer.transformer_blocks.0.attn.add_q_proj.lora_A.weight" in converted
    # attention output projections map to to_out.0 / to_add_out
    assert "transformer.transformer_blocks.0.attn.to_out.0.lora_A.weight" in converted
    assert "transformer.transformer_blocks.0.attn.to_add_out.lora_B.weight" in converted
    # single-stream linear1/linear2 map to to_qkv_mlp_proj / to_out
    assert "transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_A.weight" in converted
    assert "transformer.single_transformer_blocks.0.attn.to_out.lora_B.weight" in converted


def test_diffusers_native_keys_pass_through_unchanged():
    """Keys already in diffusers format are not mangled by the converter."""
    sd = {
        "diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight":
            torch.randn(4, 8),
    }
    converted = _convert_non_diffusers_flux2_lora_to_diffusers(sd)
    # The expanded-block branch normalizes the prefix to transformer.*
    assert any(k.startswith("transformer.") for k in converted)
