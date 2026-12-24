r"""Checks the whole app without model files. For development.

Dependency versions, imports, config files, settings and history on disk, the
hardware check, and the window itself (offscreen). Settings go to a temporary
folder, never to your own profile.

    .venv\Scripts\python.exe scripts\validate_app.py

Exit code 0 means everything passed.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

results: list[tuple[str, bool]] = []


def check(name: str):
    """Decorator: run the function now and note how it went."""
    def run(fn):
        try:
            note = fn()
            results.append((name, True))
            print(f"  PASS  {name}" + (f"  ({note})" if note else ""))
        except Exception:
            results.append((name, False))
            print(f"  FAIL  {name}")
            traceback.print_exc()
        return fn
    return run


def main() -> int:
    @check("dependency versions match requirements.txt")
    def _():
        text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        pins = re.findall(r"^([\w.\-]+)==([^;\s]+)", text, re.M)
        assert pins
        wrong = [f"{name}: {have}, pinned {want}" for name, want in pins
                 if (have := importlib.metadata.version(name)).split("+")[0]
                 != want.split("+")[0]]
        assert not wrong, "\n".join(wrong)
        return f"{len(pins)} packages"

    @check("every module imports")
    def _():
        names = [".".join(p.relative_to(ROOT).with_suffix("").parts)
                 for p in sorted((ROOT / "app").rglob("*.py"))]
        for name in names:
            importlib.import_module(name.removesuffix(".__init__"))
        return f"{len(names)} modules"

    @check("config files")
    def _():
        from app.generation.settings import GenerationSettings
        from app.model.config import load_model_config

        config = load_model_config()
        assert config.repo_id and config.variant("fast") and \
            config.variant("base")
        data = json.loads((ROOT / "config" / "defaults.json")
                          .read_text(encoding="utf-8"))
        assert data["generation"]
        s = GenerationSettings(width=1001, height=511, num_images=99)
        s.normalize()
        assert s.width % 16 == 0 and s.height % 16 == 0
        return config.repo_id

    @check("ideas and layouts")
    def _():
        from app.generation.presets import load_presets
        from app.layout.plan import TEMPLATES

        names = {t.name for t in TEMPLATES}
        presets = load_presets()
        assert len(presets) >= 10
        assert all(p.prompt and (p.custom or p.layout in names)
                   for p in presets)
        return f"{len(presets)} ideas, {len(names)} layouts"

    @check("settings and history on disk")
    def _():
        from PIL import Image

        from app.generation.metadata import read_metadata
        from app.history.history import HistoryStore
        from app.settings.app_settings import (AppSettings, load_settings,
                                               save_settings)

        saved = AppSettings(style="none", last={"description": "x"})
        save_settings(saved)
        assert load_settings() == saved
        maps = Path(os.environ["APPDATA"]) / "maps"
        store = HistoryStore()
        entry = store.add(Image.new("RGB", (64, 64)),
                          {"prompt": "x", "seed": 1}, {}, maps)
        assert read_metadata(entry.image_path)["prompt"] == "x"
        assert len(HistoryStore().entries) == 1

    @check("walk map guess")
    def _():
        from PIL import Image

        from app.walkmap.guess import guess_walkable
        assert guess_walkable(Image.new("RGB", (640, 480))).shape == (40, 40)

    @check("hardware check")
    def _():
        from app.utils.system import probe

        info = probe()
        assert info.system_ram_total_gb > 0 and info.disk_free_gb
        return info.gpu.summary

    @check("the window opens and closes")
    def _():
        from PySide6.QtWidgets import QApplication

        from app.history.history import HistoryStore
        from app.model.config import load_model_config
        from app.session import Session
        from app.settings.app_settings import AppSettings
        from app.widgets.theme import apply_theme
        from app.window import MainWindow

        app = QApplication.instance() or QApplication([])
        apply_theme(app)
        window = MainWindow(Session(AppSettings(), load_model_config(),
                                    HistoryStore()))
        window.show()
        for key in window.pages:
            if key != "games":          # would search the disks
                window.show_tab(key)
                app.processEvents()
        assert window.close()
        return f"{window.tabs.count()} tabs"

    failed = [name for name, ok in results if not ok]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        os.environ["APPDATA"] = folder
        code = main()
    sys.exit(code)
