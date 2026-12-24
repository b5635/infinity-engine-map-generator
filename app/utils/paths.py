"""Filesystem path helpers.

Everything that knows *where* things live goes through this module so the
rest of the code never hardcodes locations.
"""
from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Root of the InfinityEngineMapGenerator installation.

    This file lives at <root>/app/utils/paths.py.
    """
    return Path(__file__).resolve().parents[2]


def config_dir() -> Path:
    return project_root() / "config"


def model_config_path() -> Path:
    return config_dir() / "model.json"


def defaults_config_path() -> Path:
    return config_dir() / "defaults.json"


def qwen3_config_dir() -> Path:
    """config.json for the text encoder. The GGUF file doesn't carry one."""
    return config_dir() / "qwen3-8b"


def venv_dir() -> Path:
    return project_root() / ".venv"


def default_model_dir() -> Path:
    """Default location for downloaded model weights, inside the project
    folder but excluded from Git (see .gitignore). The user can change it."""
    return project_root() / "models"


def logs_dir() -> Path:
    d = project_root() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def appdata_dir() -> Path:
    """Per-user application data (settings, history, custom presets).

    Uses the standard roaming AppData folder; works without admin rights.
    """
    base = os.environ.get("APPDATA")
    if not base:
        base = str(Path.home() / "AppData" / "Roaming")
    d = Path(base) / "InfinityEngineMapGenerator"
    d.mkdir(parents=True, exist_ok=True)
    return d


def settings_path() -> Path:
    return appdata_dir() / "settings.json"


def history_path() -> Path:
    return appdata_dir() / "history.json"


def thumbnails_dir() -> Path:
    d = appdata_dir() / "thumbnails"
    d.mkdir(parents=True, exist_ok=True)
    return d


def custom_presets_dir() -> Path:
    d = appdata_dir() / "presets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def bundled_presets_dir() -> Path:
    return project_root() / "assets" / "presets"


def default_output_dir() -> Path:
    """Default location for generated maps, inside the project folder but
    excluded from Git (see .gitignore). The user can change it; a user-chosen
    location is stored in the project's .env file (also gitignored)."""
    return project_root() / "output"


def training_dir() -> Path:
    """Training sets and test pictures (gitignored)."""
    return project_root() / "training"
