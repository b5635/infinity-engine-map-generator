"""Tests for presets, application settings and the bundled preset library."""
from __future__ import annotations

import json

import pytest

from app.generation import presets as presets_mod
from app.generation.presets import Preset, load_presets, save_custom_presets
from app.settings.app_settings import AppSettings, load_settings, save_settings


# ---------------------------------------------------------------- presets

def test_bundled_presets_load():
    bundled = presets_mod._load_bundled()
    assert len(bundled) >= 10
    ids = {p.id for p in bundled}
    assert "hive_square" in ids
    assert "crypt" in ids
    for p in bundled:
        assert p.prompt.strip()
        assert p.category.strip()
        assert not p.custom


def test_preset_categories_unique_and_ordered():
    bundled = presets_mod._load_bundled()
    cats = presets_mod.categories(bundled)
    assert len(cats) == len(set(cats))


def test_every_idea_names_a_real_layout():
    from app.layout.plan import TEMPLATES

    names = {t.name for t in TEMPLATES}
    assert all(p.layout in names for p in presets_mod._load_bundled())


def test_custom_presets_roundtrip(tmp_path, monkeypatch):
    custom_dir = tmp_path / "presets"
    monkeypatch.setattr(presets_mod, "custom_presets_dir", lambda: custom_dir)
    monkeypatch.setattr(presets_mod, "bundled_presets_dir", lambda: tmp_path / "none")

    preset = Preset(id="my-place", name="My place", category="My presets",
                    prompt="a very original environment", custom=True)
    save_custom_presets([preset])
    loaded = load_presets()
    assert len(loaded) == 1
    assert loaded[0].prompt == "a very original environment"
    assert loaded[0].custom


def test_custom_overrides_bundled(tmp_path, monkeypatch):
    bundled_dir = tmp_path / "bundled"
    bundled_dir.mkdir()
    (bundled_dir / "p.json").write_text(json.dumps({"presets": [
        {"id": "x", "name": "X", "category": "C", "prompt": "original"}]})),
    custom_dir = tmp_path / "custom"
    monkeypatch.setattr(presets_mod, "bundled_presets_dir", lambda: bundled_dir)
    monkeypatch.setattr(presets_mod, "custom_presets_dir", lambda: custom_dir)

    save_custom_presets([Preset(id="x", name="X", category="C",
                                prompt="edited", custom=True)])
    loaded = {p.id: p for p in load_presets()}
    assert loaded["x"].prompt == "edited"


# -------------------------------------------------------------- settings

def test_settings_roundtrip(tmp_path, monkeypatch):
    from app.settings import app_settings as mod

    fake = tmp_path / "settings.json"
    monkeypatch.setattr(mod, "settings_path", lambda: fake)

    s = AppSettings(extra_model_dirs=["D:/models"], style="none",
                    style_strength=.8, last={"description": "hello"})
    save_settings(s)
    assert load_settings() == s


def test_corrupt_settings_falls_back(tmp_path, monkeypatch):
    from app.settings import app_settings as mod

    fake = tmp_path / "settings.json"
    fake.write_text("{broken json", encoding="utf-8")
    monkeypatch.setattr(mod, "settings_path", lambda: fake)

    s = load_settings()  # must not raise
    assert s.style_strength == 1.0
    assert (tmp_path / "settings.corrupt.json").exists()


def test_resolved_dirs(tmp_path, monkeypatch):
    from app.utils import envfile

    # No .env present -> defaults apply (both inside the project folder).
    monkeypatch.setattr(envfile, "env_file_path",
                        lambda: tmp_path / "missing.env")
    s = AppSettings()
    assert s.resolved_model_dir().name == "models"
    assert s.resolved_output_dir().name == "output"
    assert s.resolved_model_dir().parent == s.resolved_output_dir().parent