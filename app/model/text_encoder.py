"""Load the quantized Qwen3 text encoder without unpacking it.

transformers expands a GGUF text encoder to full size while loading. For
Qwen3 8B that peaks above 30 GB of memory, and on a 32 GB computer Windows
starts swapping to disk and one prompt takes minutes. Here the weights stay
in their GGUF blocks and are unpacked one layer at a time on the GPU.

The FLUX.2 Klein pipeline only reads the hidden states of layers 9, 18 and
27, so the layers after that are never loaded.
"""
from __future__ import annotations

import logging
from pathlib import Path

from ..utils.errors import UserFacingError
from ..utils.paths import qwen3_config_dir

log = logging.getLogger("immg.model.text_encoder")

LAST_LAYER_USED = 27

_TOP = {"token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.norm.weight"}
_LAYER = {
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj", "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
}


def map_name(name: str, layers: int) -> str | None:
    """llama.cpp tensor name to transformers name; None if not needed."""
    if name in _TOP:
        return _TOP[name]
    parts = name.split(".")
    if len(parts) != 4 or parts[0] != "blk" or parts[2] not in _LAYER:
        return None
    if int(parts[1]) >= layers:
        return None
    return f"model.layers.{parts[1]}.{_LAYER[parts[2]]}.{parts[3]}"


def load_text_encoder(path: Path, dtype):
    """Return a Qwen3ForCausalLM on the CPU with packed weights."""
    import gguf
    import numpy as np
    import torch
    from accelerate import init_empty_weights
    from diffusers.quantizers.gguf.utils import (GGUFLinear, GGUFParameter,
                                                 dequantize_gguf_tensor)
    from transformers import AutoConfig, AutoModelForCausalLM

    class PackedEmbedding(torch.nn.Module):
        """Unpacks only the rows it is asked for."""

        def __init__(self, weight):
            super().__init__()
            self.weight = weight

        def forward(self, ids):
            rows = GGUFParameter(self.weight.as_tensor()[ids.reshape(-1)],
                                 quant_type=self.weight.quant_type)
            return dequantize_gguf_tensor(rows).to(dtype).reshape(
                *ids.shape, -1)

    config = AutoConfig.from_pretrained(str(qwen3_config_dir()),
                                        local_files_only=True)
    config.num_hidden_layers = min(config.num_hidden_layers,
                                   LAST_LAYER_USED + 1)
    if getattr(config, "layer_types", None):
        config.layer_types = config.layer_types[:config.num_hidden_layers]
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)
    # Only the hidden states are used, never the word predictions.
    model.lm_head = torch.nn.Identity()

    plain = {gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16}
    for tensor in gguf.GGUFReader(str(path)).tensors:
        name = map_name(tensor.name, config.num_hidden_layers)
        if name is None:
            continue
        parent_name, attr = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        data = torch.from_numpy(np.array(tensor.data))   # copy off the disk map
        if tensor.tensor_type in plain:
            parent.register_parameter(attr, torch.nn.Parameter(
                data.to(dtype), requires_grad=False))
            continue
        weight = GGUFParameter(data, quant_type=tensor.tensor_type)
        holder_name, child = parent_name.rsplit(".", 1)
        holder = model.get_submodule(holder_name)
        if child == "embed_tokens":
            setattr(holder, child, PackedEmbedding(weight))
        else:
            with init_empty_weights():
                packed = GGUFLinear(parent.in_features, parent.out_features,
                                    parent.bias is not None, dtype)
            packed.weight = weight
            setattr(holder, child, packed)

    missing = [n for n, p in model.named_parameters() if p.is_meta]
    if missing:
        raise UserFacingError(
            "Text encoder incomplete",
            f"{path.name} is missing {len(missing)} parts ({missing[0]}).",
            "Delete the file and get it again from the Models tab.")
    # Rotary embeddings are computed, not stored, so rebuild them for real.
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config)
    log.info("Text encoder loaded packed: %d layers", config.num_hidden_layers)
    return model.eval()
