"""Generation history.

Every generation is recorded with its settings, seed, prompt and the path of
the saved image. The history survives restarts (JSON in AppData) and powers
the bottom strip in the main window, including "generate again with these
settings" reproduction.

Thumbnails are a UI cache only; the saved PNG is never modified.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path

from PIL import Image

from ..generation.metadata import save_image_with_metadata
from ..utils.paths import history_path, thumbnails_dir

log = logging.getLogger("immg.history")

THUMB_WIDTH = 200


@dataclass
class HistoryEntry:
    id: str
    created: str
    image_path: str
    sidecar_path: str | None
    prompt: str
    seed: int
    settings: dict
    thumbnail_path: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "HistoryEntry":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


class HistoryStore:
    def __init__(self, path: Path | None = None, max_entries: int = 200):
        self._path = path or history_path()
        self._max_entries = max_entries
        self._entries: list[HistoryEntry] = []
        self._load()

    # -- persistence -----------------------------------------------------
    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self._entries = [HistoryEntry.from_dict(d) for d in data.get("entries", [])]
        except (json.JSONDecodeError, OSError, TypeError) as exc:
            log.warning("Could not read history (%s); starting fresh.", exc)
            self._entries = []

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"entries": [e.to_dict() for e in self._entries]}
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                           encoding="utf-8")
            tmp.replace(self._path)
        except OSError as exc:
            log.error("Could not save history: %s", exc)

    # -- queries -----------------------------------------------------------
    @property
    def entries(self) -> list[HistoryEntry]:
        return list(reversed(self._entries))  # newest first

    def get(self, entry_id: str) -> HistoryEntry | None:
        for e in self._entries:
            if e.id == entry_id:
                return e
        return None

    # -- mutations ---------------------------------------------------------
    def add(self, image: Image.Image, metadata: dict, settings: dict,
            output_dir: Path | str, name_hint: str = "") -> HistoryEntry:
        """Save the image (PNG + sidecar), build a thumbnail, record the entry."""
        output_dir = Path(output_dir)
        seed = metadata.get("seed", -1)
        stamp = time.strftime("%Y-%m-%d_%H%M%S")
        base = _sanitize(name_hint) if name_hint else f"map_{stamp}_seed{seed}"
        image_path = output_dir / f"{base}.png"
        # Avoid overwriting an existing file with the same generated name.
        counter = 1
        while image_path.exists():
            image_path = output_dir / f"{base}_{counter}.png"
            counter += 1

        png_path, sidecar = save_image_with_metadata(image, image_path, metadata)
        entry_id = uuid.uuid4().hex[:12]
        thumb = _make_thumbnail(png_path, entry_id)

        entry = HistoryEntry(
            id=entry_id,
            created=time.strftime("%Y-%m-%dT%H:%M:%S"),
            image_path=str(png_path),
            sidecar_path=str(sidecar) if sidecar else None,
            prompt=metadata.get("prompt", ""),
            seed=int(seed) if str(seed).lstrip("-").isdigit() else -1,
            settings=settings,
            thumbnail_path=str(thumb) if thumb else None,
        )
        self._entries.append(entry)
        self._trim()
        self._save()
        log.info("History entry %s added for %s", entry.id, png_path.name)
        return entry

    def remove(self, entry_id: str, delete_file: bool = False) -> None:
        entry = self.get(entry_id)
        if entry is None:
            return
        if delete_file:
            _safe_unlink(entry.image_path)
            if entry.sidecar_path:
                _safe_unlink(entry.sidecar_path)
            if entry.thumbnail_path:
                _safe_unlink(entry.thumbnail_path)
        self._entries = [e for e in self._entries if e.id != entry_id]
        self._save()

    def clear(self, delete_files: bool = False) -> None:
        if delete_files:
            for e in self._entries:
                _safe_unlink(e.image_path)
                if e.sidecar_path:
                    _safe_unlink(e.sidecar_path)
                if e.thumbnail_path:
                    _safe_unlink(e.thumbnail_path)
        self._entries = []
        self._save()

    # -- internals -----------------------------------------------------------
    def _trim(self) -> None:
        while len(self._entries) > self._max_entries:
            oldest = self._entries.pop(0)
            if oldest.thumbnail_path:
                _safe_unlink(oldest.thumbnail_path)


def _sanitize(name: str) -> str:
    # Windows forbids these characters in file names; spaces are allowed.
    bad = '<>:\"/\\|?*'
    out = "".join(ch for ch in name if ch not in bad and ord(ch) >= 32)
    out = " ".join(out.split()).strip(".")
    return out[:60].strip(" .") or "map"


def _make_thumbnail(png_path: Path, entry_id: str) -> Path | None:
    try:
        with Image.open(png_path) as img:
            img = img.convert("RGB")
            ratio = THUMB_WIDTH / img.width
            thumb = img.resize((THUMB_WIDTH, max(1, int(img.height * ratio))))
            thumb_path = thumbnails_dir() / f"{entry_id}.jpg"
            thumb.save(thumb_path, "JPEG", quality=80)
            return thumb_path
    except (OSError, ValueError) as exc:
        log.debug("Thumbnail failed for %s: %s", png_path, exc)
        return None


def _safe_unlink(path_str: str | None) -> None:
    if not path_str:
        return
    try:
        Path(path_str).unlink(missing_ok=True)
    except OSError:
        pass