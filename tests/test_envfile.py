"""Tests for the repository .env storage-path layer and settings migration."""
from __future__ import annotations

import json

import pytest

from app.settings.app_settings import AppSettings, load_settings
from app.utils import envfile
from app.utils.paths import default_model_dir, default_output_dir, project_root


# ---------------------------------------------------------------- envfile

def test_env_roundtrip(tmp_path):
    env = tmp_path / ".env"
    assert envfile.load_env(env) == {}
    envfile.set_env_value(envfile.ENV_MODEL_DIR_KEY, r"D:\models", env)
    assert envfile.get_env(envfile.ENV_MODEL_DIR_KEY, env) == r"D:\models"
    # A second key is preserved when the first is updated.
    envfile.set_env_value("CUSTOM", "value two", env)  # contains a space
    data = envfile.load_env(env)
    assert data["CUSTOM"] == "value two"
    assert data[envfile.ENV_MODEL_DIR_KEY] == r"D:\models"


def test_env_quoting_and_comments(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        '# comment line\n'
        'IMMG_MODEL_DIR="C:\\my models"\n'
        "OTHER=plain\n"
        '\n',
        encoding="utf-8")
    data = envfile.load_env(env)
    assert data[envfile.ENV_MODEL_DIR_KEY] == "C:\\my models"
    assert data["OTHER"] == "plain"
    assert len(data) == 2


def test_delete_env_value(tmp_path):
    env = tmp_path / ".env"
    envfile.set_env_value("A", "1", env)
    envfile.set_env_value("B", "2", env)
    envfile.delete_env_value("A", env)
    data = envfile.load_env(env)
    assert "A" not in data and data["B"] == "2"
    envfile.delete_env_value("A", env)  # no-op, must not raise
    envfile.delete_env_value("B", env)
    assert not env.exists()  # emptied file is removed -> defaults apply


# ------------------------------------------------------- resolution order

def test_env_value_wins_over_settings(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    envfile.set_env_value(envfile.ENV_MODEL_DIR_KEY,
                          str(tmp_path / "env-models"), env)
    monkeypatch.setattr(envfile, "env_file_path", lambda: env)
    s = AppSettings(model_dir=str(tmp_path / "settings-models"))
    assert s.resolved_model_dir() == tmp_path / "env-models"


def test_settings_used_when_no_env(tmp_path, monkeypatch):
    monkeypatch.setattr(envfile, "env_file_path",
                        lambda: tmp_path / "missing.env")
    s = AppSettings(model_dir=str(tmp_path / "settings-models"),
                    output_dir=str(tmp_path / "settings-maps"))
    assert s.resolved_model_dir() == tmp_path / "settings-models"
    assert s.resolved_output_dir() == tmp_path / "settings-maps"


def test_defaults_live_inside_the_repo(monkeypatch):
    """Fresh installs: everything saves inside the project folder."""
    monkeypatch.setattr(envfile, "env_file_path",
                        lambda: project_root() / "definitely-missing.env")
    s = AppSettings()
    assert s.resolved_model_dir() == default_model_dir()
    assert s.resolved_output_dir() == default_output_dir()
    assert default_model_dir().parent == project_root()
    assert default_output_dir().parent == project_root()
    # ...and both default folders are gitignored.
    gitignore = (project_root() / ".gitignore").read_text(encoding="utf-8")
    assert "/models/" in gitignore
    assert "/output/" in gitignore
    assert ".env" in gitignore


# ------------------------------------------------------------- migration

def test_v1_migration_drops_stale_paths(tmp_path, monkeypatch):
    from app.settings import app_settings as mod

    fake = tmp_path / "settings.json"
    fake.write_text(json.dumps({
        "version": 1,
        "model_dir": str(tmp_path / "old-models"),
        "output_dir": str(tmp_path / "old-maps"),
        "style_strength": 0.5,
        "last_prompt": "from an old version",
    }), encoding="utf-8")
    monkeypatch.setattr(mod, "settings_path", lambda: fake)
    monkeypatch.setattr(envfile, "env_file_path",
                        lambda: tmp_path / "no.env")

    s = load_settings()
    # Path fields are dropped so the .env/default policy applies...
    assert s.model_dir == ""
    assert s.output_dir == ""
    # ...while unrelated settings survive.
    assert s.style_strength == 0.5


def test_remember_helpers_write_env(tmp_path, monkeypatch):
    from app.settings import app_settings as mod

    fake = tmp_path / "settings.json"
    env = tmp_path / ".env"
    monkeypatch.setattr(mod, "settings_path", lambda: fake)
    monkeypatch.setattr(envfile, "env_file_path", lambda: env)

    mod.remember_model_dir(tmp_path / "chosen-models")
    assert envfile.get_env(envfile.ENV_MODEL_DIR_KEY, env) == str(tmp_path / "chosen-models")
    mod.remember_output_dir(tmp_path / "chosen-maps")
    assert envfile.get_env(envfile.ENV_OUTPUT_DIR_KEY, env) == str(tmp_path / "chosen-maps")
    # Both keys coexist in one file.
    data = envfile.load_env(env)
    assert len(data) == 2