"""Train tab: teach the model a style from pictures or game maps."""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QInputDialog, QLineEdit,
                               QListWidget, QListWidgetItem, QSpinBox,
                               QVBoxLayout, QWidget)

from ..generation.presets import load_choices
from ..infinity.area import render_area
from ..session import Session
from ..training.dataset import (IMAGE_TYPES, Source, build, image_sources,
                                load_info, slug, suggested_steps)
from ..training.train import TrainJob, steps_done
from ..utils.paths import training_dir
from ..widgets.canvas import MapCanvas
from ..widgets.common import (Card, ProgressRow, ask, button, label, open_path,
                              restyle, row, show_error, side_panel)
from ..workers.task import run_task
from ..workers.training import run_training

MIN_TRAIN_VRAM = 11.5
START_TEXT = "a town street with old houses, packed dirt ground"


def duration(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60} min"


class TrainPage(QWidget):
    goto = Signal(str)

    def __init__(self, session: Session):
        super().__init__()
        self.setObjectName("page")
        self.session = session
        self.info = None
        self.set_task = self.train_task = None
        self.name = QLineEdit(placeholderText="Swamp villages")
        self.name.setToolTip("Shows up under Styles on the Models tab.")
        self.name.textChanged.connect(self._name_changed)
        self.trigger = QLineEdit(placeholderText="swampvillage")
        self.trigger.setToolTip(
            "A made-up word that switches the style on. The app adds it to "
            "your descriptions for you, so you never have to type it.")
        self.palette_box = QComboBox()
        for text, words in load_choices("palette"):
            self.palette_box.addItem(text, words)
        self.palette_box.setToolTip("The colors your pictures share.")
        form = QFormLayout()
        form.addRow("Style name", self.name)
        form.addRow("Trigger word", self.trigger)
        form.addRow("Colors", self.palette_box)

        self.sources = QListWidget()
        self.sources.setSelectionMode(QListWidget.ExtendedSelection)
        self.sources.setMinimumHeight(180)
        self.sources.setToolTip("Double-click one to say what it shows.")
        self.sources.itemDoubleClicked.connect(lambda _i: self._describe())
        self.sources.itemSelectionChanged.connect(self._buttons)
        self.describe = button(
            "Say what they show...", self._describe, "The model learns better "
            "when it's told what's in the picture. Pick several to give them "
            "the same text.")
        self.remove = button("Remove", self._remove)
        self.tile = QComboBox()
        self.tile.addItem("1024 (best)", 1024)
        self.tile.addItem("768 (faster, less memory)", 768)
        self.tile.setToolTip("Pictures are cut into squares of this size.")
        self.build = button("1. Make the training set", self._build_set,
                            "Cuts everything into tiles you can look through "
                            "before training.")
        self.set_text = label("", "help")
        self.open_set = button("Look through the tiles", self._open_set,
                               "Delete tiles you don't like. Each one has a "
                               "text file that says what it shows, and you can "
                               "edit those too.")
        self.steps = QSpinBox(minimum=100, maximum=6000, singleStep=100,
                              value=1000)
        self.steps.setToolTip("More steps copy the style more closely. Too "
                              "many and it only repeats your pictures.")
        self.steps.valueChanged.connect(lambda _v: self._buttons())
        self.train = button("2. Start training", self._start, primary=True)
        self.keep_on = button("Continue the last training", self._continue,
                              "Goes on from where it was saved. Raise the "
                              "steps first.")
        self.note = label("", "help")
        self.progress = ProgressRow()
        self.progress.stop_clicked.connect(self._stop)

        self.canvas = MapCanvas(
            "Test pictures show up here while it trains, so you can see the "
            "style getting closer.\n\n"
            "How it works: add at least 10 pictures or game areas in one "
            "style, say what they show, make the training set, then start. "
            "Training runs for a few hours. You can stop any time and keep "
            "what it learned.")
        self.log_text = label("", "help")
        self.log_text.setContentsMargins(10, 4, 10, 4)
        right = QVBoxLayout()
        right.setSpacing(0)
        right.addWidget(self.canvas, 1)
        right.addWidget(self.log_text)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        left = QVBoxLayout()
        left.setSpacing(0)
        left.addWidget(side_panel(
            Card("Your style").add(form),
            Card("Pictures to learn from").add(
                row(button("Add pictures...", self._add_pictures),
                    button("Add game areas", lambda: self.goto.emit("games"),
                           "Pick areas on the Game maps tab, then press Train "
                           "a style on these.")),
                self.sources, row(self.describe, self.remove)),
            Card("Training set").add(row(label("Tile size"), self.tile,
                                         stretch=False),
                                     self.build, self.set_text,
                                     row(self.open_set)),
            width=370), 1)
        # Always in sight, however far the cards are scrolled.
        bottom = QVBoxLayout()
        bottom.setContentsMargins(12, 8, 12, 12)
        bottom.setSpacing(8)
        bottom.addLayout(row(label("Steps"), self.steps, stretch=False))
        for part in (self.note, self.progress, self.train, self.keep_on):
            bottom.addWidget(part)
        left.addLayout(bottom)
        outer.addLayout(left)
        outer.addLayout(right, 1)
        for signal in (session.library_changed, session.system_changed,
                       session.busy_changed):
            signal.connect(lambda *_a: self._buttons())
        self._buttons()

    # -- the list of pictures ------------------------------------------------
    def _add_sources(self, sources: list[Source]) -> None:
        for source in sources:
            item = QListWidgetItem()
            item.setData(Qt.UserRole, source)
            self._label_item(item)
            self.sources.addItem(item)
        self._buttons()

    @staticmethod
    def _label_item(item: QListWidgetItem) -> None:
        source = item.data(Qt.UserRole)
        item.setText(f"{source.label}: {source.description}")

    def add_areas(self, game, names: list[str]) -> None:
        self._add_sources([
            Source(name, START_TEXT, lambda n=name: render_area(game, n))
            for name in names])

    def _add_pictures(self) -> None:
        kinds = " ".join(f"*{t}" for t in sorted(IMAGE_TYPES))
        paths, _filter = QFileDialog.getOpenFileNames(
            self, "Add pictures", "", f"Pictures ({kinds})")
        self._add_sources(image_sources([Path(p) for p in paths], START_TEXT))

    def _describe(self) -> None:
        items = self.sources.selectedItems()
        if not items:
            return
        text, ok = QInputDialog.getText(
            self, "What do they show?",
            "The place, the ground and the buildings, in one sentence.\nLeave "
            "out the art style, that's what the trigger word is for.",
            text=items[0].data(Qt.UserRole).description)
        if ok and text.strip():
            for item in items:
                source = item.data(Qt.UserRole)
                item.setData(Qt.UserRole, Source(source.label, text.strip(),
                                                 source.load))
                self._label_item(item)

    def _remove(self) -> None:
        for item in self.sources.selectedItems():
            self.sources.takeItem(self.sources.row(item))
        self._buttons()

    # -- state ---------------------------------------------------------------
    @property
    def _folder(self) -> Path:
        return training_dir() / (slug(self.name.text()) or "style")

    @property
    def _output(self) -> Path:
        return self.session.settings.resolved_model_dir() / "loras" / (
            (slug(self.name.text()) or "style") + ".safetensors")

    def _name_changed(self) -> None:
        self.info = load_info(self._folder / "tiles") \
            if slug(self.name.text()) else None
        if self.info:
            self.trigger.setText(self.info.trigger)
            self.steps.setValue(suggested_steps(self.info.tiles))
        elif not self.trigger.isModified():
            self.trigger.setText(slug(self.name.text()).replace("_", "")[:24])
        self._buttons()

    def _why_not(self) -> str:
        session = self.session
        gpu = session.system.gpu
        if not session.scanned or not session.system_known:
            return "Checking your models and graphics card..."
        if not gpu.available or gpu.vram_gb < MIN_TRAIN_VRAM:
            return ("Training needs an NVIDIA card with at least 12 GB. "
                    f"Yours: {gpu.summary}.")
        if session.library.training_model() is None:
            return ("Training needs Klein 9B Base, which you don't have yet. "
                    "Download it on the Models tab. The Good quality one is "
                    "5.9 GB and fits a 12 GB card.")
        if not session.library.ready:
            return "Some model files are missing. Get them on the Models tab."
        if session.busy:
            return "Wait until the picture on the Create tab is done."
        if not self.info or not self.info.tiles:
            return "Make the training set first."
        return ""

    def _buttons(self) -> None:
        working = self.set_task is not None or self.train_task is not None
        picked = bool(self.sources.selectedItems())
        self.describe.setEnabled(picked)
        self.remove.setEnabled(picked)
        named = bool(slug(self.name.text()))
        self.build.setEnabled(named and self.sources.count() > 0
                              and not working)
        self.build.setToolTip("" if named else "Give the style a name first.")
        self.open_set.setVisible(bool(self.info))
        self.set_text.setText(
            f"{self.info.tiles} tiles ready."
            + (f" {self.info.skipped} were left out for being too dark, empty "
               "or small." if self.info.skipped else "")
            if self.info else
            "Not made yet." if named else "Give the style a name first.")
        problem = self._why_not()
        self.train.setEnabled(not problem and not working)
        reached = steps_done(self._output) if named else 0
        self.keep_on.setVisible(0 < reached)
        self.keep_on.setEnabled(not problem and not working
                                and reached < self.steps.value())
        self.keep_on.setText(f"Continue from step {reached}")
        if problem:
            restyle(self.note, "warn", problem)
        elif not working:
            pace = 12.4 if self.tile.currentData() == 1024 else 7
            restyle(self.note, "help",
                    f"About {duration(self.steps.value() * pace)} on an RTX "
                    "4060 Ti. The graphics card is busy the whole time, so you "
                    "can't make maps meanwhile.")
        for widget in (self.name, self.trigger, self.palette_box, self.tile):
            widget.setEnabled(not working)

    # -- the training set ----------------------------------------------------
    def _build_set(self) -> None:
        sources = [self.sources.item(i).data(Qt.UserRole)
                   for i in range(self.sources.count())]
        folder, name = self._folder / "tiles", self.name.text().strip()
        if self.info and not ask(
                self, "Make it again?", "This replaces the training set you "
                "already made for this style, including tiles and texts you "
                "edited by hand.", "Replace it"):
            return
        trigger = self.trigger.text().strip()
        palette, size = self.palette_box.currentData(), self.tile.currentData()

        def done(info) -> None:
            self.info = load_info(folder)
            self.steps.setValue(suggested_steps(info.tiles))

        def finished() -> None:
            self.set_task = None
            self.progress.finish()
            self._buttons()
        self.progress.start("Cutting tiles")
        self.set_task = run_task(
            lambda task: build(folder, name, trigger, palette, sources, size,
                               lambda d, t, text: task.report(
                                   d, t, f"Cutting {text}"),
                               lambda: task.should_stop),
            on_done=done, on_progress=self.progress.update_progress,
            on_error=lambda exc: show_error(self, exc), on_finished=finished)
        self._buttons()

    def _open_set(self) -> None:
        open_path(self._folder / "tiles")

    # -- training ------------------------------------------------------------
    def _continue(self) -> None:
        self._start(resume=True)

    def _start(self, resume: bool = False) -> None:
        self.info = load_info(self._folder / "tiles")   # may be edited by hand
        if self._why_not():
            self._buttons()
            return
        if not resume and self._output.exists() and not ask(
                self, "Start over?", f"You already have a style called "
                f"{self.name.text()}. Starting over replaces it.",
                "Start over"):
            return
        session, lib = self.session, self.session.library
        job = TrainJob(
            name=self.name.text().strip(), trigger=self.info.trigger,
            dataset=str(self._folder / "tiles"), output=str(self._output),
            model=str(lib.training_model().path),
            text_encoder=str(lib.text_encoder), components=str(lib.components),
            work=str(self._folder), steps=self.steps.value(),
            test_prompt=self.info.test_prompt, resume=resume)
        session.unload()                # training needs the whole card
        session.training = True
        session.busy_changed.emit(False)
        self._preview_at = 0
        self.progress.start("Starting")

        def finished() -> None:
            session.training = False
            self.train_task = None
            self.progress.finish()
            session.rescan()
            session.busy_changed.emit(False)

        def done(event) -> None:
            if event["step"]:
                self.log_text.setText(
                    f"Trained for {event['step']} steps. Pick {job.name} under "
                    "Styles on the Models tab to use it.")
        self.train_task = run_task(
            lambda task: run_training(job, task), on_item=self._event,
            on_done=done, on_error=lambda exc: show_error(self, exc),
            on_finished=finished, on_stop=job.stop_file.touch)
        self._buttons()

    def _event(self, event: dict) -> None:
        if "loss" in event:
            self.progress.update_progress(
                event["step"], event["total"],
                f"Step {event['step']} of {event['total']}, about "
                f"{duration(event['seconds_left'])} left")
        elif "stage" in event:
            self.progress.update_progress(event.get("done", 0),
                                          event.get("total", 0)
                                          if "done" in event else 0,
                                          event["stage"])
        elif "preview" in event:
            from PIL import Image

            try:
                with Image.open(event["preview"]) as im:
                    self.canvas.set_picture(im.convert("RGB"), fit=True)
                self.log_text.setText(f"Test picture after {event['step']} "
                                      f"steps, {time.strftime('%H:%M')}")
            except OSError:
                pass
        elif "warning" in event:
            self.log_text.setText(event["warning"])

    def _stop(self) -> None:
        for task in (self.set_task, self.train_task):
            if task is not None:
                task.stop()
