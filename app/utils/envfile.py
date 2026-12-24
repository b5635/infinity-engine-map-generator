"""Repository ``.env`` file for user-chosen storage paths.

Defaults keep everything the app saves *inside the project folder* (models\\
and output\\, both gitignored). When the user chooses a different location -
for model weights or for generated maps - the choice is persisted to
``<project>/.env`` (also gitignored) so it survives restarts and travels with
the project folder.

Keys
----
IMMG_MODEL_DIR    where downloaded model weights live
IMMG_OUTPUT_DIR   where generated maps are saved

The file is a flat ``KEY=VALUE`` list; lines starting with ``#`` are
comments. Values may be quoted (single or double) when they contain spaces.
No third-party dependency is needed to read or write it.
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

from .paths import project_root

log = logging.getLogger("immg.utils.envfile")

ENV_MODEL_DIR_KEY = "IMMG_MODEL_DIR"
ENV_OUTPUT_DIR_KEY = "IMMG_OUTPUT_DIR"


def env_file_path() -> Path:
    """Location of the .env file (project root, gitignored)."""
    return project_root() / ".env"


def load_env(path: Path | None = None) -> dict[str, str]:
    """Parse the .env file. Missing or unreadable files yield {}."""
    path = path or env_file_path()
    result: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            result[key] = value
    return result


def get_env(key: str, path: Path | None = None) -> str | None:
    """Return the value for *key*, or None when unset/empty."""
    value = load_env(path).get(key)
    if value:
        return value
    return None


def _render(entries: dict[str, str]) -> str:
    """Format entries as .env content (stable key ordering)."""
    order = [ENV_MODEL_DIR_KEY, ENV_OUTPUT_DIR_KEY]
    keys = [k for k in order if k in entries]
    keys += sorted(k for k in entries if k not in order)
    lines = ["# InfinityEngineMapGenerator - user-chosen storage paths.",
             "# This file is gitignored. Delete a line to fall back to the",
             "# in-repo default (models/ and output/ inside the project folder)."]
    for k in keys:
        v = entries[k]
        if " " in v or "#" in v:
            v = '"' + v.replace('"', '\\"') + '"'
        lines.append(f"{k}={v}")
    return "\n".join(lines) + "\n"


def _write_atomic(path: Path, content: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except OSError as exc:
        log.error("Could not write %s: %s", path, exc)


def set_env_value(key: str, value: str, path: Path | None = None) -> None:
    """Set (or update) *key* in the .env file, preserving other entries.

    The write is atomic; the file is created when missing. Values containing
    spaces or '#' are quoted.
    """
    path = path or env_file_path()
    entries = load_env(path)
    entries[key] = str(value)
    _write_atomic(path, _render(entries))


def delete_env_value(key: str, path: Path | None = None) -> None:
    """Remove *key* from the .env file (no-op when absent).

    When the file becomes empty it is removed, so the app falls back to the
    in-repo defaults.
    """
    path = path or env_file_path()
    entries = load_env(path)
    if key not in entries:
        return
    entries.pop(key)
    if not entries:
        try:
            path.unlink()
        except OSError:
            pass
        return
    _write_atomic(path, _render(entries))