"""The whole window, offscreen, with a stand-in engine."""
from __future__ import annotations

import time

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QEventLoop, QPointF, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.generation.engine import GeneratedImage
from app.history.history import HistoryStore
from app.model.config import load_model_config
from app.model.library import BaseModel, Library, Style
from app.pages import walk_page
from app.session import OpenMap, Session
from app.settings.app_settings import AppSettings, load_settings
from app.utils.system import GpuInfo, SystemInfo
from app.widgets import common
from app.window import MainWindow


class FakeEngine:
    def __init__(self, model):
        self.model, self.cancelled, self.style = model, False, None
        self.wait = False
        self.calls = []

    def set_style(self, style, _strength):
        self.style = style

    def request_cancel(self):
        self.cancelled = True

    def generate(self, settings, progress, layout, note, on_image):
        self.calls.append((settings, layout, note))
        progress(0, settings.steps, "Painting")
        while self.wait:
            time.sleep(.01)
            progress(1, settings.steps, "Painting")
        on_image(GeneratedImage(
            Image.new("RGB", (settings.width, settings.height)),
            {"prompt": settings.prompt, "seed": 5}, 5))

    def repaint(self, image, mask, settings, _progress):
        self.calls.append((settings, mask))
        return GeneratedImage(image, {"prompt": settings.prompt, "seed": 6}, 6)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    errors = []
    for module in ("create_page", "walk_page", "models_page", "games_page",
                   "train_page", "layout_page"):
        monkeypatch.setattr(f"app.pages.{module}.show_error",
                            lambda _p, exc: errors.append(exc))
    session = Session(AppSettings(output_dir=str(tmp_path / "maps")),
                      load_model_config(), HistoryStore())
    window = MainWindow(session)
    window.errors = errors
    window.show()
    yield window
    session.training = False
    if session.map and session.map.walk:
        session.map.walk.dirty = False
    window.close()


@pytest.fixture
def ready(window, tmp_path):
    """A window with a card, a model, a style and a loaded engine."""
    s = window.session
    model = BaseModel(tmp_path / "f.gguf", "fast", "Q4_K_M", 5)
    s._probed(SystemInfo(gpu=GpuInfo(True, "Card", 16.0)))
    s._scanned(Library([model], [
        Style(tmp_path / "s.safetensors", "Sigil", "pstsigil", 1, True),
        Style(tmp_path / "o.safetensors", "Old", "", 1, False)],
        tmp_path, tmp_path))
    s.engine = FakeEngine(model)
    return window


def wait_for(check, seconds=10):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "timed out"
        # QTest.qWait holds Python's lock, so worker threads would crawl.
        loop = QEventLoop()
        QTimer.singleShot(10, loop.quit)
        loop.exec()


# -- start -------------------------------------------------------------------

def test_opens_without_a_model_and_says_what_to_do(window):
    s = window.session
    s._probed(SystemInfo(gpu=GpuInfo(True, "Card", 16.0)))
    s._scanned(Library())
    assert not window.create.make.isEnabled()
    assert "Models tab" in window.create.note.text()
    window.create.to_models.click()
    assert window.tabs.currentWidget() is window.models
    box, get = window.models.offers["fast"]
    assert box.currentData().id == "Q6_K" and get.isEnabled()


def test_without_a_card_the_other_tabs_still_work(window):
    window.session._probed(SystemInfo())
    window.session._scanned(Library())
    assert "NVIDIA" in window.create.note.text()
    assert window.plan.isEnabled() and window.walk.isEnabled()


def test_every_button_has_text_and_every_brush_a_tooltip(ready):
    from PySide6.QtWidgets import QPushButton, QToolButton

    for b in ready.findChildren(QPushButton):
        assert b.text().strip()
    for page in (ready.plan, ready.walk):
        assert all(b.toolTip() for b in page.brushes.findChildren(QToolButton))


# -- create ------------------------------------------------------------------

def test_make_a_map(ready):
    page = ready.create
    page.text.setPlainText("a well")
    page.make.click()
    assert not page.make.isEnabled()
    wait_for(lambda: not ready.session.busy)
    settings, layout, _note = ready.session.engine.calls[0]
    assert settings.prompt.startswith("pstsigil, isometric") and layout is None
    assert ready.session.map.path.is_file()
    assert page.strip.count() == 1 and page.make.isEnabled()
    assert not ready.errors
    page.text.clear()
    page.use_settings(ready.session.history.entries[0].settings)
    assert page.text.toPlainText() == "a well" and page.seed.value() == 5


def test_stop(ready):
    ready.session.engine.wait = True
    ready.create.text.setPlainText("a well")
    ready.create.generate()
    wait_for(lambda: "Painting" in ready.create.progress.text.text())
    ready.create.progress.stop.click()
    wait_for(lambda: not ready.session.busy)
    assert ready.session.map is None and not ready.errors
    assert ready.create.progress.isHidden()


def test_empty_description_and_engine_errors(ready):
    ready.create.generate()
    assert "Write what" in ready.create.note.text()
    ready.session.engine.generate = lambda *_a, **_k: 1 / 0
    ready.create.text.setPlainText("a well")
    ready.create.generate()
    wait_for(lambda: ready.errors)
    wait_for(lambda: ready.create.make.isEnabled())


def test_layout_makes_a_matching_walk_map(ready):
    ready.plan._use()
    assert ready.tabs.currentWidget() is ready.create
    ready.create.text.setPlainText("a square")
    ready.create.generate()
    wait_for(lambda: not ready.session.busy)
    settings, layout, note = ready.session.engine.calls[0]
    assert layout.size == (settings.width, settings.height)
    assert "tan is open walkable ground" in note
    opened = ready.session.map
    assert (opened.walk.grid == ready.plan.plan.to_walk_grid()).all()
    assert opened.walk_path.is_file()
    ready.session.open_picture(opened.path)     # found again from disk
    assert (ready.session.map.walk.grid == opened.walk.grid).all()


def test_fix_a_spot(ready):
    ready.session.open_map(OpenMap(Image.new("RGB", (640, 480))))
    page = ready.create
    page.spot.click()
    page._mark(QPointF(100, 100), QPointF(200, 100))
    page.spot_text.setText("a well")
    page.spot_go.click()
    wait_for(lambda: not ready.session.busy)
    settings, mask = ready.session.engine.calls[0]
    assert "a well" in settings.prompt and mask.size == (640, 480)
    assert mask.getpixel((150, 100)) == 255 and mask.getpixel((150, 300)) == 0


def test_extended_map_keeps_its_walk_map():
    from app.pages.create_page import CreatePage
    from app.walkmap.grid import WalkMap

    before = OpenMap(Image.new("RGB", (640, 480)),
                     walk=WalkMap(np.ones((40, 40), np.uint8)))
    for shift, blocked in (((0, 0), np.s_[:, 40:]), ((320, 0), np.s_[:, :20])):
        grid, note = CreatePage._carry_walk(
            before, Image.new("RGB", (960, 480)), shift)
        assert grid.shape == (40, 60) and grid.sum() == 1600 and note
        assert not grid[blocked].any()


# -- painting with the mouse -------------------------------------------------

def drag(canvas, start, stop):
    view = canvas.viewport()
    a, b = (canvas.mapFromScene(QPointF(*p)) for p in (start, stop))
    QTest.mousePress(view, Qt.LeftButton, pos=a)
    for i in range(1, 6):
        QTest.mouseMove(view, a + (b - a) * i / 5)
    QTest.mouseRelease(view, Qt.LeftButton, pos=b)


def test_paint_layout_with_the_mouse(ready):
    ready.show_tab("layout")
    page = ready.plan
    page.brushes.group.button(5).click()
    before = page.plan.labels.copy()
    drag(page.canvas, (300, 600), (700, 600))
    assert page.plan.labels[150, 125] == 5
    page.undo_button.click()
    assert (page.plan.labels == before).all()
    page.tools.button(1).click()
    drag(page.canvas, (300, 500), (700, 700))
    assert (page.plan.labels[130:170, 80:170] == 5).all()


def test_walk_map_tab(ready, monkeypatch, tmp_path):
    ready.session.open_map(OpenMap(Image.new("RGB", (640, 480), (90, 70, 50))))
    ready.show_tab("walk")
    page = ready.walk
    assert "Nothing is walkable" in page.checks.text()
    drag(page.canvas, (100, 200), (500, 200))
    assert page.walk.grid[200 // 12, 300 // 16] == 1
    page.brushes.group.button(walk_page.BRUSHES.index(None)).click()
    drag(page.canvas, (100, 200), (500, 200))
    assert not page.walk.changed
    page.undo_button.click()
    monkeypatch.setattr(walk_page.QFileDialog, "getExistingDirectory",
                        lambda *_a: str(tmp_path))
    monkeypatch.setattr(walk_page, "ask", lambda *_a: True)
    opened = []
    monkeypatch.setattr(walk_page, "open_path", opened.append)
    page.export_button.click()
    wait_for(lambda: opened or ready.errors)
    assert (tmp_path / "AR9500" / "AR9500SR.BMP").is_file()


def test_guess_button(ready):
    ready.session.open_map(OpenMap(Image.new("RGB", (640, 480), (90, 70, 50))))
    ready.walk.guess_button.click()
    wait_for(lambda: not ready.walk._guessing, 30)
    assert not ready.errors


# -- models ------------------------------------------------------------------

def test_pick_style_and_remember_it(ready):
    page = ready.models
    radios = page.style_group.buttons()
    assert [r.isEnabled() for r in radios] == [True, False, True]
    radios[2].click()
    assert ready.session.style is None
    assert load_settings().style == "none"
    assert "pstsigil" not in ready.create.current_settings().prompt


def test_download_asks_first(ready, monkeypatch):
    from app.model import library
    from app.model.library import DownloadPlan
    from app.pages import models_page

    asked = []
    monkeypatch.setattr(library, "plan_model", lambda *_a: DownloadPlan(
        "x", [], [("Klein", 5_000_000_000)]))
    monkeypatch.setattr(models_page, "ask", lambda _p, _t, text, _y:
                        asked.append(text))
    monkeypatch.setattr(models_page, "download_jobs", lambda *_a:
                        pytest.fail("downloaded without a yes"))
    ready.models.offers["base"][1].click()
    wait_for(lambda: asked)
    assert "5.0 GB" in asked[0]
    wait_for(lambda: ready.models.task is None)


# -- game maps and training --------------------------------------------------

def test_game_area_to_walk_map(ready, game_folder, tmp_path):
    from app.infinity.detect import identify
    from app.infinity.export import export_area

    grid = np.ones((40, 40), np.uint8)
    for path in export_area(Image.new("RGB", (640, 480), (90, 70, 50)), grid,
                            "AR9500", tmp_path / "out"):
        path.replace(game_folder / "override" / path.name)
    page = ready.games
    page._searched = True
    page._found([identify(game_folder)])
    wait_for(lambda: page.areas.count() == 1)
    page.areas.setCurrentRow(0)
    wait_for(lambda: page.canvas.has_picture)
    page.train.click()
    assert ready.train.sources.count() == 1
    page.edit.click()
    wait_for(lambda: ready.session.map is not None)
    assert "own walk map" in ready.session.map.walk_source
    assert ready.tabs.currentWidget() is ready.walk


def test_training_tab_explains_what_is_missing(ready):
    page = ready.train
    assert not page.build.isEnabled()
    page.name.setText("Swamp villages")
    assert page.trigger.text() == "swampvillages"
    assert "Klein 9B Base" in page.note.text()
    assert not page.train.isEnabled()


# -- errors ------------------------------------------------------------------

def test_error_box_has_the_hint_and_no_traceback(app, monkeypatch):
    from app.utils.errors import UserFacingError

    shown = []
    monkeypatch.setattr(common.QMessageBox, "exec",
                        lambda box: shown.append(box.informativeText()))
    common.show_error(None, UserFacingError("T", "what", "do this"))
    common.show_error(None, PermissionError(13, "denied", "C:/x"))
    assert "do this" in shown[0] and "C:/x" in shown[1]
    assert "Traceback" not in "".join(shown)
