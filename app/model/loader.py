"""Build a FLUX.2 Klein pipeline from the files the library found.

Weights stay packed (GGUF) and are unpacked one layer at a time on the GPU,
which is how a 9B model runs on an ordinary gaming card. Styles (LoRA) are
separate and can be switched without loading the model again.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from ..utils.errors import UserFacingError
from .library import BaseModel, Library, Style
from .text_encoder import load_text_encoder

log = logging.getLogger("immg.model.loader")

MIN_VRAM_GB = 5.5
# Room the text encoder and the image need next to the model itself.
KEEP_ALL_ON_GPU_GB = 8.0
STYLE_ADAPTER = "style"

Report = Callable[[str], None]


def fits_all_at_once(model_bytes: int, vram_gb: float) -> bool:
    """False means model and text encoder take turns on the graphics card."""
    return vram_gb >= model_bytes / 1024 ** 3 + KEEP_ALL_ON_GPU_GB


def check_can_run(model: BaseModel, vram_gb: float, cuda: bool) -> None:
    if not cuda:
        raise UserFacingError(
            "No NVIDIA graphics card found",
            "Making maps needs an NVIDIA card. Painting layouts, fixing walk "
            "maps and exporting game maps all work without one.",
            "If you do have an NVIDIA card, update its driver from nvidia.com "
            "and start the app again.")
    size = model.size / 1024 ** 3
    if vram_gb < MIN_VRAM_GB or size + 1.5 > vram_gb:
        raise UserFacingError(
            "This model is too big for your graphics card",
            f"{model.path.name} is {size:.1f} GB and your card has "
            f"{vram_gb:.0f} GB of memory.",
            "Pick a smaller one on the Models tab.")


def load_transformer(path: Path, components: Path, dtype):
    from diffusers import Flux2Transformer2DModel, GGUFQuantizationConfig

    return Flux2Transformer2DModel.from_single_file(
        str(path), config=str(components / "transformer"),
        quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
        torch_dtype=dtype, local_files_only=True)


def compute_dtype():
    """bf16 where the card has it (RTX 30 and newer), else fp16."""
    import torch

    return torch.bfloat16 if torch.cuda.is_bf16_supported(
        including_emulation=False) else torch.float16


def load_pipeline(model: BaseModel, lib: Library, distilled: bool,
                  vram_gb: float, report: Report = lambda _s: None):
    """Return (pipeline, keep_all_on_gpu)."""
    import torch

    check_can_run(model, vram_gb, torch.cuda.is_available())
    if lib.text_encoder is None or lib.components is None:
        raise UserFacingError(
            "Some model files are missing",
            "The model is here, but the text encoder or shared parts are not.",
            "Open the Models tab and press Get missing files.")
    try:
        from diffusers import (AutoencoderKLFlux2,
                               FlowMatchEulerDiscreteScheduler,
                               Flux2KleinPipeline)
        from transformers import AutoTokenizer

        dtype = compute_dtype()
        parts = lib.components
        keep = fits_all_at_once(model.size, vram_gb)
        report("Loading the image model")
        transformer = load_transformer(model.path, parts, dtype).to("cuda")
        report("Loading the text encoder")
        encoder = load_text_encoder(lib.text_encoder, dtype)
        if keep:
            encoder.to("cuda")
        report("Loading the shared parts")
        vae = AutoencoderKLFlux2.from_pretrained(
            str(parts / "vae"), torch_dtype=dtype, local_files_only=True)
        vae.to("cuda")
        if not keep:
            vae.enable_tiling()
        pipeline = Flux2KleinPipeline(
            scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
                str(parts / "scheduler"), local_files_only=True),
            tokenizer=AutoTokenizer.from_pretrained(
                str(parts / "tokenizer"), local_files_only=True),
            vae=vae, text_encoder=encoder, transformer=transformer,
            is_distilled=distilled)
        pipeline.set_progress_bar_config(disable=True)
        return pipeline, keep
    except UserFacingError:
        raise
    except torch.cuda.OutOfMemoryError as exc:
        raise UserFacingError(
            "Not enough graphics memory",
            f"{model.path.name} did not fit on your graphics card.",
            "Close games and other programs that use the card, or pick a "
            "smaller model on the Models tab.") from exc
    except Exception as exc:
        log.exception("Loading failed")
        raise UserFacingError(
            "The model could not be loaded",
            f"{model.path.name}: {exc}",
            "The file may be damaged. Delete it and download it again from "
            "the Models tab.") from exc


def set_style(pipeline, style: Style | None, strength: float = 1.0) -> None:
    """Swap the style on a loaded pipeline. None takes it off."""
    if pipeline.get_list_adapters():
        pipeline.unload_lora_weights()
    if style is None:
        return
    if not style.fits:
        raise UserFacingError(
            "This style is for a different model",
            f"{style.name} was not trained on Klein 9B, so it can't be used "
            "here.", "Pick another style on the Models tab.")
    try:
        # Reads ai-toolkit, kohya and peft key names without any remapping.
        pipeline.load_lora_weights(str(style.path), adapter_name=STYLE_ADAPTER)
    except Exception as exc:
        log.exception("Style failed to load")
        raise UserFacingError(
            "The style could not be loaded", f"{style.path.name}: {exc}",
            "Download or train it again, or pick another one on the Models "
            "tab.") from exc
    # A file with unknown key names loads "fine" and changes nothing.
    if not pipeline.get_list_adapters():
        raise UserFacingError(
            "The style has no effect",
            f"Nothing in {style.path.name} matches this model.",
            "Pick another style on the Models tab.")
    set_strength(pipeline, strength)


def set_strength(pipeline, strength: float) -> None:
    if pipeline.get_list_adapters():
        pipeline.set_adapters([STYLE_ADAPTER], [strength])
