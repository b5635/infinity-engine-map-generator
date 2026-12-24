"""Create tab: describe a map, make it, then fix or extend it."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QInputDialog, QLineEdit, QMenu,
                               QPlainTextEdit, QSlider, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget)

from ..generation.metadata import save_image_with_metadata
from ..generation.presets import (Preset, categories, load_choices,
                                  load_presets, save_custom_presets)
from ..generation.prompts import compose
from ..generation.settings import (MAX_SEED, RANDOM_SEED, GenerationSettings,
                                   load_generation_defaults)
from ..layout.plan import Layout
from ..session import OpenMap, Session, progress_for
from ..utils.qtutils import pil_to_qimage
from ..walkmap.grid import CELL_H, CELL_W, grid_size
from ..widgets.canvas import MapCanvas
from ..widgets.common import (Card, ProgressRow, ask, button, label, open_path,
                              restyle, row, show_error, side_panel)
from ..widgets.history_strip import HistoryStrip

EMPTY = ("Describe a place on the left and press Make map.\n\n"
         "Not sure what to write? Press Ideas.\n"
         "Want to decide where things go? Draw it on the Paint layout tab.\n"
         "You can also drop a picture here to work on it.")


class CreatePage(QWidget):
    goto = Signal(str)               # name of another tab

    def __init__(self, session: Session):
        super().__init__()
        self.setObjectName("page")
        self.session = session
        self.layout_plan: Layout | None = None
        self.task = None
        self._mask: Image.Image | None = None
        self._variant = None
        self._limits = load_generation_defaults()
        self._build()
        self._restore()
        for signal in (session.library_changed, session.system_changed,
                       session.busy_changed):
            signal.connect(lambda *_a: self.refresh())
        session.map_changed.connect(self._show_map)
        session.history_changed.connect(self._fill_history)
        self._fill_history()
        self.refresh()

    # -- building ------------------------------------------------------------
    def _build(self) -> None:
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText(
            "A muddy market square with a stone well, crooked timber houses "
            "along the top")
        self.text.setFixedHeight(120)
        self.text.setAccessibleName("Description of the map")
        self.text.setToolTip(
            "Say what is where: the ground, the buildings, what stands around."
            "\nOne or two sentences work best. Leave out people, the model "
            "wasn't taught to draw them well.")
        self.text.textChanged.connect(self._prompt_changed)
        self.ideas = QToolButton(text="Ideas")
        self.ideas.setPopupMode(QToolButton.InstantPopup)
        self.ideas.setToolTip("Ready-made places. Pick one, then change it.")
        self.add_menu = QToolButton(text="Add...")
        self.add_menu.setPopupMode(QToolButton.InstantPopup)
        self.add_menu.setToolTip("Adds a detail to your description.")
        menu = QMenu(self.add_menu)
        for name, words in load_choices("add"):
            menu.addAction(name, lambda w=words: self._add_words(w))
        self.add_menu.setMenu(menu)
        self.light = self._choices("light", "Time of day and light.")
        self.palette_box = self._choices(
            "palette", "The overall colors. The Sigil style leans to rust and "
            "brown whatever you pick.")
        form = QFormLayout()
        form.addRow("Light", self.light)
        form.addRow("Colors", self.palette_box)
        self.sent = label("", "help")
        self.sent.setToolTip(
            "The app adds the style's trigger word and the camera angle for "
            "you, because the model was trained with them.")
        describe = Card("What should the map show?").add(
            self.text, row(self.ideas, button(
                "Surprise me", self._surprise, "Picks a random idea."),
                self.add_menu), form, self.sent)

        self.layout_label = label("", "help")
        self.layout_drop = button("Remove", self.clear_layout,
                                  "Go back to using only the description.")
        plan = Card("Layout").add(
            self.layout_label,
            row(button("Paint a layout", lambda: self.goto.emit("layout"),
                       "Draw where the streets, houses and water go."),
                self.layout_drop))

        self.size = QComboBox()
        for w, h in self._limits.get("sizes", [[1024, 768]]):
            self.size.addItem(f"{w} x {h}", (w, h))
        self.size.setToolTip(
            "In pixels, at the game's own scale: a person is about 60 pixels "
            "tall.\nFor a bigger area, make one of these and use Extend.")
        self.count = QSpinBox(minimum=1, maximum=4)
        self.count.setToolTip("Makes several versions with different seeds, so "
                              "you can pick the best.")
        self.seed = QSpinBox(minimum=0, maximum=MAX_SEED)
        self.seed.setToolTip(
            "The same seed with the same description gives the same picture."
            "\nKeep it when you want to try a small change to the text.")
        self.seed_new = QCheckBox("New every time")
        self.seed_new.setChecked(True)
        self.seed_new.toggled.connect(self.seed.setDisabled)
        self.seed.setDisabled(True)
        self.steps = QSpinBox(minimum=1, maximum=50)
        self.steps.setToolTip(
            "How often the model goes over the picture. More steps take "
            "longer.\nThe Fast model is made for 4, the Base model for about "
            "24.")
        self.guidance = QDoubleSpinBox(minimum=1, maximum=10, singleStep=.5)
        self.guidance.setToolTip(
            "How strictly the model follows the description.\nAround 4 is "
            "good. Higher gets harsh and oversaturated.")
        self.avoid = QLineEdit(placeholderText="people, text, sky")
        self.avoid.setToolTip("Things you don't want to see.")
        self.form = QFormLayout()
        self.form.addRow("Size", self.size)
        self.form.addRow("Pictures", self.count)
        self.form.addRow("Seed", row(self.seed, self.seed_new, stretch=False))
        self.form.addRow("Steps", self.steps)
        self.form.addRow("Guidance", self.guidance)
        self.form.addRow("Avoid", self.avoid)
        settings = Card("Settings").add(self.form)

        self.make = button("Make map", self.generate, "Ctrl+Enter",
                           primary=True)
        self.make.setShortcut("Ctrl+Return")
        self.note = label("", "help")
        self.to_models = button("Open the Models tab",
                                lambda: self.goto.emit("models"))
        self.progress = ProgressRow()
        self.progress.stop_clicked.connect(self._stop)
        bottom = QWidget()
        box = QVBoxLayout(bottom)
        box.setContentsMargins(12, 8, 12, 12)
        for widget in (self.note, self.to_models, self.progress, self.make):
            box.addWidget(widget)
        bottom.setFixedWidth(360)

        left = QVBoxLayout()
        left.setSpacing(0)
        left.addWidget(side_panel(describe, plan, settings, width=360), 1)
        left.addWidget(bottom)

        self.canvas = MapCanvas(EMPTY)
        self.canvas.file_dropped.connect(self.open_file)
        self.canvas.stroke_started.connect(lambda p: self._mark(p, p))
        self.canvas.stroke_moved.connect(self._mark)
        self.strip = HistoryStrip()
        self.strip.opened.connect(self._open_entry)
        self.strip.reuse.connect(lambda e: self.use_settings(e.settings))
        self.strip.show_in_folder.connect(
            lambda e: self._reveal(e.image_path))
        self.strip.remove.connect(self._remove_entry)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        right.addWidget(self._build_tools())
        right.addWidget(self._build_spot_bar())
        right.addWidget(self.canvas, 1)
        right.addWidget(self.strip)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addLayout(left)
        outer.addLayout(right, 1)
        self._fill_ideas()

    def _build_tools(self) -> QWidget:
        self.title = label("", "help")
        self.title.setWordWrap(False)
        self.spot = QToolButton(text="Fix a spot", checkable=True)
        self.spot.setToolTip(
            "Paint over something you don't like and have only that part "
            "painted again.")
        self.spot.toggled.connect(self._spot_mode)
        self.extend = QToolButton(text="Extend")
        self.extend.setPopupMode(QToolButton.InstantPopup)
        self.extend.setToolTip(
            "Paints more map on one side, so areas can get bigger than one "
            "picture.")
        menu = QMenu(self.extend)
        for side, text in (("left", "To the left"), ("right", "To the right"),
                           ("top", "Upwards"), ("bottom", "Downwards")):
            sub = menu.addMenu(text)
            for amount in (256, 512, 768):
                sub.addAction(f"{amount} pixels",
                              lambda s=side, a=amount: self._extend(s, a))
        self.extend.setMenu(menu)
        self.map_tools = [self.spot, self.extend, button(
            "Walk map", lambda: self.goto.emit("walk"),
            "Mark where people can walk, then export the area for the game."),
            button("Save as...", self.save_as, "Save a copy somewhere else."),
            button("Copy", self.copy, "Copy the picture to the clipboard.")]
        bar = QWidget()
        line = QHBoxLayout(bar)
        line.setContentsMargins(10, 8, 10, 8)
        for tool in self.map_tools:
            line.addWidget(tool)
        line.addWidget(self.title, 1)
        line.addWidget(button("Fit", self._fit, "Show the whole picture."))
        line.addWidget(button("1:1", self._actual, "Show it at the size it has "
                              "in the game."))
        return bar

    def _build_spot_bar(self) -> QWidget:
        self.spot_bar = QWidget()
        self.spot_text = QLineEdit(
            placeholderText="What should be there? For example: empty dirt "
                            "ground")
        self.spot_text.setToolTip("Leave this empty to use the description on "
                                  "the left.")
        self.spot_size = QSlider(Qt.Horizontal, minimum=16, maximum=300,
                                 value=90)
        self.spot_size.setFixedWidth(120)
        self.spot_size.setToolTip("Brush size")
        self.spot_size.valueChanged.connect(
            lambda v: self.canvas.set_brush(v if self.spot.isChecked() else 0))
        line = QHBoxLayout(self.spot_bar)
        line.setContentsMargins(10, 0, 10, 8)
        line.addWidget(label("Paint over the spot, then:"))
        line.addWidget(self.spot_text, 1)
        line.addWidget(self.spot_size)
        line.addWidget(button("Clear", self._clear_mask, "Unmark everything."))
        self.spot_go = button("Repaint", self._repaint, primary=True)
        line.addWidget(self.spot_go)
        self.spot_bar.hide()
        return self.spot_bar

    @staticmethod
    def _choices(kind: str, tip: str) -> QComboBox:
        box = QComboBox()
        for name, words in load_choices(kind):
            box.addItem(name, words)
        box.setToolTip(tip)
        return box

    def _fill_ideas(self) -> None:
        self.presets = load_presets()
        menu = QMenu(self.ideas)
        for category in categories(self.presets):
            sub = menu.addMenu(category)
            for preset in self.presets:
                if preset.category == category:
                    sub.addAction(preset.name,
                                  lambda p=preset: self._use_idea(p))
        menu.addSeparator()
        menu.addAction("Save my description as an idea...", self._save_idea)
        mine = [p for p in self.presets if p.custom]
        if mine:
            sub = menu.addMenu("Delete one of mine")
            for preset in mine:
                sub.addAction(preset.name,
                              lambda p=preset: self._delete_idea(p))
        self.ideas.setMenu(menu)

    # -- state ---------------------------------------------------------------
    def refresh(self) -> None:
        """Bring everything in line with the picked model and what's going on."""
        session = self.session
        variant = session.variant()
        if variant and variant != self._variant:
            # Steps and guidance only make sense for the model they're set for.
            self._variant = variant
            self.steps.setValue(variant.steps)
            self.guidance.setValue(variant.guidance_scale)
        guided = variant is not None and not variant.distilled
        for field in (self.guidance, self.avoid):
            self.form.setRowVisible(field, guided)
        problem = session.why_not()
        ready = not problem and not session.busy
        self.make.setEnabled(ready)
        self.spot_go.setEnabled(ready)
        self.extend.setEnabled(ready and session.map is not None)
        self.to_models.setVisible("Models tab" in problem)
        if problem:
            restyle(self.note, "warn", problem)
        elif session.busy:
            restyle(self.note, "help", "")
        else:
            style = session.style.name if session.style else "no style"
            loaded = session.engine and session.engine.model == session.model
            restyle(self.note, "help",
                    f"{variant.name}, {style}." + (
                        "" if loaded else " The first map takes about half a "
                        "minute longer, because the model has to load."))
        for tool in self.map_tools[2:] + [self.spot]:
            tool.setEnabled(session.map is not None)
        self._prompt_changed()
        self._show_layout()

    def _trigger(self) -> str:
        return self.session.style.trigger if self.session.style else ""

    def _prompt_changed(self) -> None:
        text = self.text.toPlainText().strip()
        trigger = self._trigger()
        self.sent.setText(
            "The app adds the camera angle"
            + (f" and the trigger word {trigger}" if trigger else "")
            + " for you." if text else
            "One or two sentences about the ground, the buildings and what "
            "stands around.")

    def _add_words(self, words: str) -> None:
        text = self.text.toPlainText().strip().rstrip(".,")
        self.text.setPlainText(f"{text}, {words}" if text else words)

    def _surprise(self) -> None:
        self._use_idea(random.choice(self.presets))

    def _use_idea(self, preset: Preset) -> None:
        self.text.setPlainText(preset.prompt)

    def _save_idea(self) -> None:
        text = self.text.toPlainText().strip()
        if not text:
            self.note.setText("Write a description first.")
            return
        name, ok = QInputDialog.getText(self, "Save idea", "Name for this idea")
        name = name.strip()
        if ok and name:
            keep = [p for p in self.presets if p.id != f"my_{name.lower()}"]
            save_custom_presets(keep + [Preset(
                f"my_{name.lower()}", name, "Mine", text, custom=True)])
            self._fill_ideas()

    def _delete_idea(self, preset: Preset) -> None:
        if ask(self, "Delete idea", f"Delete your idea \"{preset.name}\"?",
               "Delete"):
            save_custom_presets([p for p in self.presets if p is not preset])
            self._fill_ideas()

    def set_layout(self, plan: Layout) -> None:
        self.layout_plan = plan
        self.refresh()

    def clear_layout(self) -> None:
        self.layout_plan = None
        self.refresh()

    def _show_layout(self) -> None:
        plan = self.layout_plan
        self.layout_drop.setVisible(plan is not None)
        self.size.setEnabled(plan is None)
        self.layout_label.setText(
            f"Following your painted layout, {plan.width} x {plan.height}. The "
            "walk map comes from it too." if plan else
            "None. The model decides where everything goes.")

    def current_settings(self) -> GenerationSettings:
        width, height = (self.layout_plan.width, self.layout_plan.height) \
            if self.layout_plan else self.size.currentData()
        guided = self._variant is not None and not self._variant.distilled
        said = self.text.toPlainText().strip()
        return GenerationSettings(
            prompt=self._compose(said) if said else "", description=said,
            light=self.light.currentText(),
            palette=self.palette_box.currentText(),
            negative_prompt=self.avoid.text() if guided else "",
            width=width, height=height,
            seed=RANDOM_SEED if self.seed_new.isChecked() else self.seed.value(),
            steps=self.steps.value(),
            guidance_scale=self.guidance.value() if guided else 1.0,
            num_images=self.count.value())

    def _compose(self, text: str) -> str:
        return compose(text, self._trigger(), self.light.currentData() or "",
                       self.palette_box.currentData() or "")

    def use_settings(self, data: dict) -> None:
        """Put the settings of an earlier map back into the form."""
        used = GenerationSettings.from_dict(data)
        self.text.setPlainText(used.description or used.prompt)
        self.light.setCurrentIndex(max(0, self.light.findText(used.light)))
        self.palette_box.setCurrentIndex(
            max(0, self.palette_box.findText(used.palette)))
        at = self.size.findText(f"{used.width} x {used.height}")
        if at >= 0:
            self.size.setCurrentIndex(at)
        self.count.setValue(used.num_images)
        self.seed_new.setChecked(used.seed < 0)
        self.seed.setValue(max(0, used.seed))
        self.avoid.setText(used.negative_prompt)

    def _restore(self) -> None:
        if self.session.settings.last:
            self.use_settings(self.session.settings.last)

    def remember(self) -> None:
        self.session.settings.last = self.current_settings().to_dict()

    # -- making pictures -----------------------------------------------------
    def _run(self, work, text: str, on_done, on_item=None) -> None:
        self.progress.start(text)
        self.task = self.session.run_engine(
            work, on_done=on_done, on_error=self._failed,
            on_progress=self.progress.update_progress, on_item=on_item,
            on_stopped=self.progress.finish)

    def _stop(self) -> None:
        if self.task is not None:
            self.task.stop()

    def _failed(self, exc) -> None:
        self.progress.finish()
        show_error(self, exc)

    def generate(self) -> None:
        settings = self.current_settings()
        if not settings.description:
            self.note.setText("Write what the map should show first, or press "
                              "Ideas.")
            self.text.setFocus()
            return
        plan = self.layout_plan
        image = plan.to_image() if plan else None
        note = plan.note() if plan else ""
        walk = plan.to_walk_grid() if plan else None

        def work(engine, task):
            engine.generate(settings, progress_for(task), image, note,
                            on_image=task.item.emit)

        def got(result) -> None:
            used = settings.to_dict() | {"seed": result.seed_used,
                                         "num_images": 1}
            self.session.open_map(self.session.save_result(
                result.image, result.metadata, used, settings.description,
                walk, "Made from your painted layout" if plan else ""))

        self._run(work, "Getting ready", lambda _r: self.progress.finish(), got)

    def _edit(self, work, text: str, suffix: str, shift=(0, 0)) -> None:
        before = self.session.map

        def got(result) -> None:
            self.progress.finish()
            self.session.open_map(self.session.save_result(
                result.image, result.metadata, before.settings,
                f"{self._name_of(before)[:44]} {suffix}",
                *self._carry_walk(before, result.image, shift)))

        self._run(work, text, got)

    @staticmethod
    def _name_of(opened: OpenMap) -> str:
        said = opened.settings.get("description")
        return said or (opened.path.stem if opened.path else "map")

    @staticmethod
    def _carry_walk(before: OpenMap, image: Image.Image, shift):
        """The walk map for a changed picture. ``shift`` is how far the old
        picture moved right and down. New parts start out blocked."""
        if before.walk is None:
            return None, ""
        if image.size == before.image.size:
            return before.walk.grid, "Kept from before the repaint"
        old = before.walk.grid
        grid = np.zeros(grid_size(*image.size), old.dtype)
        r, c = round(shift[1] / CELL_H), round(shift[0] / CELL_W)
        spot = grid[r:r + old.shape[0], c:c + old.shape[1]]
        spot[:] = old[:spot.shape[0], :spot.shape[1]]
        return grid, "Kept from before. The new part is still blocked"

    def _edit_settings(self, text: str = "") -> GenerationSettings:
        settings = self.current_settings()
        said = text or settings.description
        if not said and self.session.map:
            said = self.session.map.settings.get("description", "")
        settings.description = said
        settings.prompt = self._compose(said or "packed dirt ground")
        # The seed that made this picture would paint the same picture again
        # into the new part.
        settings.seed = -1
        return settings

    def _extend(self, side: str, amount: int) -> None:
        if self.session.map is None:
            return
        image, settings = self.session.map.image, self._edit_settings()
        self._edit(lambda engine, task: engine.extend(
            image, side, amount, settings, progress_for(task)),
            "Getting ready", "extended",
            {"left": (amount, 0), "top": (0, amount)}.get(side, (0, 0)))

    # -- fixing a spot -------------------------------------------------------
    def _spot_mode(self, on: bool) -> None:
        self.spot_bar.setVisible(on)
        self.canvas.set_brush(self.spot_size.value() if on else 0)
        self._clear_mask()

    def _clear_mask(self) -> None:
        self._mask = None
        self.canvas.set_overlay(None)

    def _mark(self, start, stop) -> None:
        opened = self.session.map
        if opened is None or not self.spot.isChecked():
            return
        w, h = opened.image.size
        if self._mask is None:
            self._mask = Image.new("L", (w // 2, h // 2))
        draw, r = ImageDraw.Draw(self._mask), self.spot_size.value() / 4
        x0, y0, x1, y1 = (v / 2 for v in (start.x(), start.y(), stop.x(),
                                          stop.y()))
        draw.line((x0, y0, x1, y1), fill=255, width=round(r * 2))
        for x, y in ((x0, y0), (x1, y1)):
            draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
        shade = np.zeros((*self._mask.size[::-1], 4), np.uint8)
        shade[np.asarray(self._mask) > 0] = (230, 90, 60, 130)
        self.canvas.set_overlay(shade)

    def _repaint(self) -> None:
        if self.session.map is None or self._mask is None:
            self.note.setText("Paint over the spot in the picture first.")
            return
        image = self.session.map.image
        mask = self._mask.resize(image.size)
        settings = self._edit_settings(self.spot_text.text().strip())
        self._edit(lambda engine, task: engine.repaint(
            image, mask, settings, progress_for(task)),
            "Getting ready", "fixed")

    # -- the open map --------------------------------------------------------
    def _show_map(self) -> None:
        opened = self.session.map
        self._clear_mask()
        self.canvas.set_picture(opened.image if opened else None)
        if opened:
            w, h = opened.image.size
            name = opened.path.name if opened.path else opened.title
            self.title.setText(f"{w} x {h}  {name[:60]}")
        self.refresh()

    def _fit(self) -> None:
        self.canvas.fit()

    def _actual(self) -> None:
        self.canvas.actual_size()

    def open_file(self, path: str) -> None:
        try:
            self.session.open_picture(path)
        except Exception as exc:
            show_error(self, exc)

    def save_as(self) -> None:
        opened = self.session.map
        if opened is None:
            return
        start = self.session.settings.resolved_output_dir() / (
            opened.path.name if opened.path else "map.png")
        path, _filter = QFileDialog.getSaveFileName(
            self, "Save picture as", str(start), "PNG picture (*.png)")
        if path:
            try:
                save_image_with_metadata(opened.image, path, opened.settings)
            except OSError as exc:
                show_error(self, exc)

    def copy(self) -> None:
        if self.session.map:
            QApplication.clipboard().setImage(
                pil_to_qimage(self.session.map.image))
            old = self.title.text()
            self.title.setText("Copied")
            QTimer.singleShot(1500, lambda: self.title.setText(old))

    # -- earlier maps --------------------------------------------------------
    def _fill_history(self) -> None:
        self.strip.fill(self.session.history.entries)

    def _open_entry(self, entry) -> None:
        self.open_file(entry.image_path)
        if self.session.map and str(self.session.map.path) == entry.image_path:
            self.session.map.settings = entry.settings

    def _remove_entry(self, entry) -> None:
        self.session.history.remove(entry.id)
        self._fill_history()

    @staticmethod
    def _reveal(path: str) -> None:
        open_path(Path(path).parent)
