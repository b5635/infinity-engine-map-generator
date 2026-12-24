"""Cuts pictures and game maps into training tiles with captions.

A training set is a plain folder of PNG and TXT pairs, so it can be checked,
trimmed or edited by hand before training.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..generation.prompts import compose
from ..utils.errors import UserFacingError

log = logging.getLogger("immg.training.dataset")

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MIN_SIDE = 512
MIN_TILES = 8
INFO_FILE = "training.json"
Image.MAX_IMAGE_PIXELS = 400_000_000      # big areas are fine


@dataclass
class Source:
    """One picture or game area and what it shows."""
    label: str
    description: str
    load: Callable[[], Image.Image]


@dataclass
class SetInfo:
    name: str
    trigger: str
    tiles: int = 0
    skipped: int = 0
    test_prompt: str = ""


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40]


def image_sources(paths: list[Path], description: str) -> list[Source]:
    def opener(path: Path):
        def load() -> Image.Image:
            with Image.open(path) as im:
                return im.convert("RGB")
        return load

    return [Source(p.name, description, opener(p)) for p in paths]


def cut(image: Image.Image, size: int) -> tuple[list[Image.Image], int]:
    """Overlapping square tiles, leaving out mostly black and empty ones.
    Returns the tiles and how many were left out."""
    w, h = image.size
    if min(w, h) < MIN_SIDE:
        return [], 1
    tw, th = (min(size, s) // 32 * 32 for s in (w, h))

    def starts(length: int, tile: int) -> list[int]:
        # About a third of overlap. The last tile sits against the edge.
        steps = max(1, round((length - tile) / (tile * .65))) \
            if length > tile else 0
        return [round(i * (length - tile) / steps) for i in range(steps + 1)] \
            if steps else [0]

    tiles, spare, skipped = [], None, 0
    for y in starts(h, th):
        for x in starts(w, tw):
            tile = image.crop((x, y, x + tw, y + th))
            small = np.asarray(tile.resize((128, 128)).convert("L"), float)
            detail = small.std()
            if (small < 12).mean() > .35 or detail < 10:
                skipped += 1
                if spare is None or detail > spare[0]:
                    spare = (detail, tile)
            else:
                tiles.append(tile)
    if not tiles and spare and spare[0] >= 10:
        return [spare[1]], skipped - 1
    return tiles, skipped


def build(folder: Path, name: str, trigger: str, palette: str,
          sources: list[Source], tile_size: int = 1024,
          progress: Callable[[int, int, str], None] = lambda *_a: None,
          cancelled: Callable[[], bool] = lambda: False) -> SetInfo:
    """Write the training set. Replaces an earlier one in the same folder."""
    if not sources:
        raise UserFacingError("Nothing to learn from",
                              "Add some pictures or game areas first.")
    if not re.fullmatch(r"[a-z0-9]{4,24}", trigger):
        raise UserFacingError(
            "That trigger word won't work",
            "Use 4 to 24 small letters and digits, without spaces.",
            "Pick something that isn't a normal word, like myswampart.")
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()) and not (folder / INFO_FILE).is_file():
        raise UserFacingError(
            "That folder is already in use",
            f"{folder} has other files in it.", "Pick another style name.")
    for old in folder.glob("tile_*"):
        old.unlink()
    info = SetInfo(name, trigger)
    # Written first, so a cancelled run can be started over in this folder.
    _save_info(folder, info)
    for i, source in enumerate(sources):
        if cancelled():
            return info
        progress(i, len(sources), source.label)
        try:
            image = source.load()
        except (OSError, ValueError, KeyError, UserFacingError) as exc:
            log.warning("Skipping %s: %s", source.label, exc)
            info.skipped += 1
            continue
        caption = compose(source.description, trigger, palette=palette)
        info.test_prompt = info.test_prompt or caption
        tiles, skipped = cut(image, tile_size)
        info.skipped += skipped
        for tile in tiles:
            stem = folder / f"tile_{info.tiles:04d}"
            tile.save(stem.with_suffix(".png"))
            stem.with_suffix(".txt").write_text(caption, encoding="utf-8")
            info.tiles += 1
    progress(len(sources), len(sources), "")
    _save_info(folder, info)
    if info.tiles < MIN_TILES:
        raise UserFacingError(
            "Not enough to learn from",
            f"That gave {info.tiles} usable tiles. Training needs at least "
            f"{MIN_TILES}, and 50 or more works better.",
            f"Add more or bigger pictures. Each one has to be at least "
            f"{MIN_SIDE} pixels on its short side and not mostly black.")
    return info


def _save_info(folder: Path, info: SetInfo) -> None:
    (folder / INFO_FILE).write_text(json.dumps(asdict(info), indent=2),
                                    encoding="utf-8")


def load_info(folder: Path) -> SetInfo | None:
    try:
        info = SetInfo(**json.loads((folder / INFO_FILE).read_text("utf-8")))
    except (OSError, ValueError, TypeError):
        return None
    # The folder may have been edited by hand since.
    info.tiles = len(read_tiles(folder))
    return info


def read_tiles(folder: Path) -> list[tuple[Path, str]]:
    found = []
    for path in sorted(folder.iterdir()):
        note = path.with_suffix(".txt")
        if path.suffix.lower() in IMAGE_TYPES and note.is_file():
            found.append((path, note.read_text(encoding="utf-8").strip()))
    return found


def suggested_steps(tiles: int) -> int:
    """244 tiles got 2000 steps for the Sigil style. Small sets
    start copying their pictures if they get as many."""
    return max(600, min(2500, round(tiles * 8 / 100) * 100))
