"""Ideas for the description box.

The bundled ones live in ``assets/presets/``. Ideas the user saves go to
AppData. The same file lists the light, colour and "add something" choices.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict, field
from pathlib import Path

from ..utils.paths import bundled_presets_dir, custom_presets_dir

log = logging.getLogger("immg.presets")

CUSTOM_FILENAME = "custom_presets.json"


@dataclass
class Preset:
    id: str
    name: str
    category: str
    prompt: str
    layout: str = ""        # name of a layout template that suits it
    notes: str = ""
    custom: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Preset":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


def _load_bundled() -> list[Preset]:
    presets: list[Preset] = []
    directory = bundled_presets_dir()
    if not directory.exists():
        return presets
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("Skipping preset file %s: %s", path.name, exc)
            continue
        for item in data.get("presets", []):
            try:
                presets.append(Preset.from_dict(item))
            except (TypeError, KeyError) as exc:
                log.warning("Skipping malformed preset in %s: %s", path.name, exc)
    return presets


def _load_custom() -> list[Preset]:
    path = custom_presets_dir() / CUSTOM_FILENAME
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [Preset.from_dict(item) for item in data.get("presets", [])
                if isinstance(item, dict)]
    except (json.JSONDecodeError, OSError, TypeError) as exc:
        log.warning("Could not read custom presets: %s", exc)
        return []


def load_presets() -> list[Preset]:
    """Bundled ideas, then the user's own. The same id replaces a bundled
    one."""
    merged = {p.id: p for p in _load_bundled()}
    for preset in _load_custom():
        preset.custom = True
        merged[preset.id] = preset
    return list(merged.values())


def load_choices(kind: str) -> list[tuple[str, str]]:
    """(name, words) pairs for "light", "palette" or "add"."""
    try:
        data = json.loads((bundled_presets_dir() / "environment_presets.json")
                          .read_text(encoding="utf-8"))
        return [(item["name"], item["words"]) for item in data[kind]]
    except (OSError, ValueError, KeyError) as exc:
        log.warning("Could not read the %s choices: %s", kind, exc)
        return []


def categories(presets: list[Preset]) -> list[str]:
    seen: list[str] = []
    for p in presets:
        if p.category not in seen:
            seen.append(p.category)
    return seen


def save_custom_presets(presets: list[Preset]) -> None:
    """Persist the full set of custom presets (user edits included)."""
    custom = [p for p in presets if p.custom]
    path = custom_presets_dir() / CUSTOM_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"presets": [p.to_dict() for p in custom]}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    log.info("Saved %d custom presets", len(custom))
