"""Generation metadata preservation.

Every saved map gets:

1. metadata embedded in the PNG itself (tEXt chunks), so the information
   travels with the image through any tool that understands PNG metadata, and
2. a JSON sidecar file (``<name>.json`` next to the PNG) for tools that would
   rather read a plain file.

The original generated resolution is always preserved; nothing is resized or
re-compressed by this application.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

log = logging.getLogger("immg.generation.metadata")

# Keys written into PNG tEXt chunks. Short keys keep the chunks small.
PNG_TEXT_KEYS = {
    "prompt": "prompt",
    "negative_prompt": "negative_prompt",
    "seed": "seed",
    "steps": "steps",
    "guidance_scale": "guidance_scale",
    "width": "width",
    "height": "height",
    "model": "model",
    "model_repo": "model",
    "created": "created",
    "generator": "generator",
}


def build_metadata(settings_dict: dict, seed_used: int, model_repo: str,
                   extra: dict | None = None) -> dict:
    """Assemble the full metadata record for one generation."""
    meta = {
        "prompt": settings_dict.get("prompt", ""),
        "negative_prompt": settings_dict.get("negative_prompt", ""),
        "seed": seed_used,
        "steps": settings_dict.get("steps"),
        "guidance_scale": settings_dict.get("guidance_scale"),
        "width": settings_dict.get("width"),
        "height": settings_dict.get("height"),
        "num_images": settings_dict.get("num_images"),
        "model_repo": model_repo,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "generator": "InfinityEngineMapGenerator",
    }
    if extra:
        meta.update(extra)
    return meta


def save_image_with_metadata(image: Image.Image, path: Path | str,
                             metadata: dict) -> tuple[Path, Path | None]:
    """Save ``image`` as PNG with embedded metadata plus a JSON sidecar.

    Returns (png_path, sidecar_path). The PNG is written at the image's
    native resolution; no resizing or recompression happens.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    png_info = PngInfo()
    for key, value in metadata.items():
        png_key = PNG_TEXT_KEYS.get(key, key)
        try:
            png_info.add_text(png_key, str(value))
        except (ValueError, TypeError):
            log.debug("Skipping non-text metadata key %s", key)
    png_info.add_text("Software", "InfinityEngineMapGenerator")

    # Lossless PNG write at original resolution.
    image.save(str(path), format="PNG", pnginfo=png_info, compress_level=6)

    sidecar = path.with_suffix(".json")
    try:
        sidecar.write_text(json.dumps(metadata, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    except OSError as exc:
        # The PNG itself already carries the metadata; a missing sidecar is
        # not fatal.
        log.warning("Could not write metadata sidecar %s: %s", sidecar, exc)
        sidecar = None  # type: ignore[assignment]

    log.info("Saved %s (seed %s)", path.name, metadata.get("seed"))
    return path, sidecar


def read_metadata(path: Path | str) -> dict | None:
    """Best-effort metadata read: sidecar first, then PNG chunks."""
    path = Path(path)
    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        try:
            return json.loads(sidecar.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    try:
        with Image.open(path) as img:
            text = dict(img.text or {})
        return text or None
    except (OSError, AttributeError):
        return None