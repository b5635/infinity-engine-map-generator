"""Shared fixtures."""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# GUI tests must not open real windows.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def private_folders(tmp_path, monkeypatch):
    """No test may touch the real settings, history, thumbnails or .env."""
    from app.utils import envfile

    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setattr(envfile, "env_file_path", lambda: tmp_path / ".env")


@pytest.fixture
def game_folder(tmp_path):
    """An empty game that only has what tests put into override."""
    folder = tmp_path / "game"
    (folder / "override").mkdir(parents=True)
    (folder / "chitin.key").write_bytes(
        b"KEY V1  " + struct.pack("<IIII", 0, 0, 24, 24))
    return folder
