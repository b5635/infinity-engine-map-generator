"""Persistent user settings.

Settings are stored as JSON in the per-user AppData folder so they survive
moves of the project folder and never need administrator rights. The file is
written atomically and tolerates corruption by falling back to defaults.

Storage paths (model weights, generated maps) have an additional, stronger
source of truth: the project's ``.env`` file (gitignored). Resolution order
for both paths is:

    .env (IMMG_MODEL_DIR / IMMG_OUTPUT_DIR)  >  settings  >  in-repo default

Everything the app saves defaults to *inside the project folder* (``models/``
and ``output/``, both gitignored); when the user picks another location the
choice is written to ``.env`` so it survives restarts.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass, field, asdict
from pathlib import Path

from ..utils import envfile
from ..utils.paths import default_model_dir, default_output_dir, settings_path

log = logging.getLogger("immg.settings")

SETTINGS_VERSION = 3


@dataclass
class AppSettings:
    # Model storage
    model_dir: str = ""
    # Where generated maps are saved
    output_dir: str = ""
    # Folders with models the user already has, for example from ComfyUI
    extra_model_dirs: list[str] = field(default_factory=list)
    # Game folders the user added by hand
    extra_game_dirs: list[str] = field(default_factory=list)
    # What was picked on the Models tab (file paths; "" = pick for me)
    model: str = ""
    style: str = ""
    style_strength: float = 1.0
    # The Create tab as it was left
    last: dict = field(default_factory=dict)
    seen_welcome: bool = False
    version: int = SETTINGS_VERSION

    def resolved_model_dir(self) -> Path:
        """.env override > stored setting > in-repo default."""
        env_value = envfile.get_env(envfile.ENV_MODEL_DIR_KEY)
        if env_value:
            return Path(env_value).expanduser()
        if self.model_dir:
            return Path(self.model_dir)
        return default_model_dir()

    def resolved_output_dir(self) -> Path:
        """.env override > stored setting > in-repo default."""
        env_value = envfile.get_env(envfile.ENV_OUTPUT_DIR_KEY)
        if env_value:
            return Path(env_value).expanduser()
        if self.output_dir:
            return Path(self.output_dir)
        return default_output_dir()


def remember_model_dir(path: Path | str) -> AppSettings:
    """Persist a user-chosen model storage location (.env + settings)."""
    s = load_settings()
    s.model_dir = str(path)
    save_settings(s)
    envfile.set_env_value(envfile.ENV_MODEL_DIR_KEY, str(path))
    return s


def remember_output_dir(path: Path | str) -> AppSettings:
    """Persist a user-chosen generated-maps location (.env + settings)."""
    s = load_settings()
    s.output_dir = str(path)
    save_settings(s)
    envfile.set_env_value(envfile.ENV_OUTPUT_DIR_KEY, str(path))
    return s


def _default_settings() -> AppSettings:
    return AppSettings(
        output_dir=str(default_output_dir()),
    )


def load_settings() -> AppSettings:
    path = settings_path()
    settings = _default_settings()
    if not path.exists():
        return settings
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Could not read settings (%s); using defaults.", exc)
        backup = path.with_suffix(".corrupt.json")
        try:
            path.replace(backup)
            log.warning("Corrupt settings moved to %s", backup)
        except OSError:
            pass
        return settings

    stored_version = int(data.get("version", 1)) if isinstance(data, dict) else 1
    if not isinstance(data, dict):
        data = {}
    for key, value in data.items():
        if hasattr(settings, key) and key != "version":
            setattr(settings, key, value)

    # Migration v1 -> v2: storage paths moved under .env management (the
    # in-repo defaults models/ and output/ win unless .env says otherwise).
    # Old versions stored explicit paths in settings.json; drop them so the
    # new policy applies. Users who had custom locations should re-create
    # them via the UI (which writes .env) or by editing .env directly.
    if stored_version < 2:
        settings.model_dir = ""
        settings.output_dir = ""
        log.info("Migrated settings from v1 to v2; storage paths now follow .env.")

    return settings


def save_settings(settings: AppSettings) -> None:
    path = settings_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(asdict(settings), fh, indent=2, ensure_ascii=False)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except OSError as exc:
        log.error("Could not save settings: %s", exc)
