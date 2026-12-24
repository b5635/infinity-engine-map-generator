"""Walk map tab: mark where people can walk, clean it up and export."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QLineEdit, QSlider,
                               QToolButton, QVBoxLayout, QWidget)

from ..session import Session
from ..walkmap.grid import (CELL_H, CELL_W, TERRAINS, WALKABLE, WalkMap,
                            grid_size, load_grid)
from ..widgets.brushes import BrushPicker
from ..widgets.canvas import MapCanvas
from ..widgets.common import (Card, ask, button, label, open_path, restyle, row,
                              show_error, side_panel)
from ..workers.task import run_task

EMPTY = ("Open a map first.\n\nMake one on the Create tab, take one from a "
         "game on the Game maps tab, or drop a picture here.")
# Order of the brushes: the common ones first. None puts the original back.
BRUSHES = (1, 0, None, 7, 5, 2, 8, 12, 6, 4, 3, 10, 14)
TOOLS = (("Brush", "Paint cells. B"), ("Fill", "Click to fill one connected "
                                      "patch of the same kind. F"))
GAMES = (("Baldur's Gate / Icewind Dale", "bg2", False),
         ("Planescape: Torment, Enhanced Edition", "pst", False),
         ("Planescape: Torment, original", "pst", True))


def overlay_colors() -> np.ndarray:
    """What each terrain looks like on top of the picture."""
    table = np.zeros((16, 4), np.uint8)
    for t in TERRAINS:
        table[t.value] = (90, 200, 110, 90) if t.walkable else (220, 60, 50, 130)
    table[[7, 4]] = (170, 190, 210, 100)
    table[[5, 15]] = (60, 160, 60, 110)
    table[[2, 3, 9]] = (210, 160, 60, 100)
    table[[6, 11]] = (70, 190, 210, 110)
    table[8] = (240, 140, 40, 140)
    table[12] = (40, 80, 230, 140)
    table[14] = (240, 80, 220, 160)
    return table


class WalkPage(QWidget):
    goto = Signal(str)

    def __init__(self, session: Session):
        super().__init__()
        self.setObjectName("page")
        self.session = session
        self.colors = overlay_colors()
        self._guessing = False
        items = []
        for value in BRUSHES:
            if value is None:
                items.append(("Original", (240, 240, 240),
                              "Brings back the walk map as it was when you "
                              "opened it, only where you paint."))
            else:
                t = TERRAINS[value]
                name = {1: "Walkable", 0: "Blocked"}.get(value, t.name)
                items.append((name, tuple(int(c) for c in self.colors[value][:3]),
                              t.help))
        self.brushes = BrushPicker(items)
        self.tools = QButtonGroup(self)
        tool_row = QHBoxLayout()
        for i, (name, tip) in enumerate(TOOLS):
            tool = QToolButton(text=name, checkable=True)
            tool.setToolTip(tip)
            self.tools.addButton(tool, i)
            tool_row.addWidget(tool)
            QShortcut(QKeySequence(tip[-1]), self, tool.click,
                      context=Qt.WidgetWithChildrenShortcut)
        tool_row.addStretch(1)
        self.tools.button(0).setChecked(True)
        self.tools.idClicked.connect(lambda _i: self._update_brush())
        self.size = QSlider(Qt.Horizontal, minimum=1, maximum=24, value=4)
        self.size.setToolTip("Brush size in cells. A person is about one or "
                             "two cells wide. [ and ] change it too.")
        self.size.valueChanged.connect(lambda _v: self._update_brush())
        self.opacity = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=75)
        self.opacity.setToolTip("How strongly the walk map covers the picture.")
        self.opacity.valueChanged.connect(lambda _v: self._show_overlay())

        self.undo_button = button("Undo", self._undo, "Ctrl+Z")
        self.redo_button = button("Redo", self._redo, "Ctrl+Y")
        self.revert_button = button(
            "Back to original", self._revert, "Throws away all your changes. "
            "Undo brings them back.")
        self.source = label("", "help")
        self.guess_button = button(
            "Guess from the picture", self._guess,
            "Looks at the picture and marks what seems walkable. It learned "
            "from the original games. Expect to fix some edges.")
        self.tidy = button(
            "Clean up edges", lambda: self._auto("clean_up"),
            "Removes specks and smooths ragged edges.")
        self.pockets = button(
            "Block cut-off spots", lambda: self._auto("close_pockets"),
            "Blocks every walkable patch nobody can reach from the main area.")
        self.checks = label("", "help")
        self.name = QLineEdit("AR9500")
        self.name.setMaxLength(6)
        self.name.setToolTip("Two letters and four digits. Pick a number the "
                             "game doesn't use yet.")
        self.game = QComboBox()
        for text, game_id, classic in GAMES:
            self.game.addItem(text, (game_id, classic))
        self.outdoor = QCheckBox("Outdoors")
        self.outdoor.setChecked(True)
        self.outdoor.setToolTip("Outdoor areas get day, night and weather.")
        form = QFormLayout()
        form.addRow("Area name", self.name)
        form.addRow("Game", self.game)
        form.addRow("", self.outdoor)
        self.save_button = button("Save", self.save, "Ctrl+S. Saves the walk "
                                  "map next to the picture.")
        self.export_button = button(
            "Export for the game...", self._export, "Writes area files to a "
            "folder you pick. Never into the game itself.", primary=True)

        start = Card("Where can people walk?", "Green is walkable, red is "
                     "blocked.").add(self.source, self.guess_button)
        paint = Card("Paint").add(
            tool_row, self.brushes,
            row(label("Size"), self.size, stretch=False),
            row(label("Overlay"), self.opacity, stretch=False),
            row(self.undo_button, self.redo_button, self.revert_button))
        clean = Card("Tidy up").add(row(self.tidy, self.pockets), self.checks)
        files = Card("Save and export").add(
            row(self.save_button,
                button("Load...", self._load, "Load a search map (SR.BMP) or a "
                       "black and white picture, white being walkable."),
                button("Save as...", self._save_as,
                       "Save the search map as a BMP the game can read.")),
            form, self.export_button)

        self.canvas = MapCanvas(EMPTY)
        self.canvas.stroke_started.connect(self._start)
        self.canvas.stroke_moved.connect(self._move)
        self.canvas.stroke_ended.connect(self._finish)
        self.canvas.hovered.connect(self._hover)
        self.canvas.file_dropped.connect(self._dropped)
        self.under = label("", "help")
        self.under.setContentsMargins(10, 4, 10, 4)
        right = QVBoxLayout()
        right.setSpacing(0)
        right.addWidget(self.canvas, 1)
        right.addWidget(self.under)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(side_panel(start, paint, clean, files, width=380))
        outer.addLayout(right, 1)
        for keys, slot in (("Ctrl+Z", self._undo), ("Ctrl+Y", self._redo),
                           ("Ctrl+S", self.save),
                           ("[", lambda: self.size.setValue(
                               self.size.value() - 1)),
                           ("]", lambda: self.size.setValue(
                               self.size.value() + 1))):
            QShortcut(QKeySequence(keys), self, slot,
                      context=Qt.WidgetWithChildrenShortcut)
        session.map_changed.connect(self._map_changed)
        self._update_brush()
        self._map_changed()

    # -- showing -------------------------------------------------------------
    @property
    def walk(self) -> WalkMap | None:
        return self.session.map.walk if self.session.map else None

    def _map_changed(self) -> None:
        opened = self.session.map
        self.canvas.set_picture(opened.image if opened else None)
        if opened and opened.walk is None:
            opened.walk = WalkMap.blank(*opened.image.size, value=0)
            opened.walk_source = ("Nothing marked yet. Press Guess from the "
                                  "picture to get a start.")
        self._changed()

    def _changed(self) -> None:
        """After every finished edit."""
        walk = self.walk
        for widget in (self.guess_button, self.tidy, self.pockets,
                       self.save_button, self.export_button):
            widget.setEnabled(walk is not None and not self._guessing)
        self.undo_button.setEnabled(bool(walk and walk.can_undo))
        self.redo_button.setEnabled(bool(walk and walk.can_redo))
        self.revert_button.setEnabled(bool(walk and walk.changed))
        self.source.setText(self.session.map.walk_source if walk else "")
        problems = walk.problems() if walk else []
        if walk and not problems:
            restyle(self.checks, "good", "No problems found.")
        else:
            restyle(self.checks, "warn", "\n".join(problems))
        self._show_overlay()

    def _show_overlay(self) -> None:
        walk = self.walk
        self.canvas.set_overlay(self.colors[walk.grid] if walk else None,
                                self.opacity.value() / 100)

    def _update_brush(self) -> None:
        self.canvas.set_brush(self.size.value() * CELL_W
                              if self.tools.checkedId() == 0 else 1)

    def _hover(self, at) -> None:
        walk = self.walk
        if walk is None:
            return
        r, c = self._cell(at)
        if 0 <= r < walk.grid.shape[0] and 0 <= c < walk.grid.shape[1]:
            t = TERRAINS[walk.grid[r, c]]
            self.under.setText(f"{t.name}: {t.help}   Cell {c}, {r}. Pixel "
                               f"{int(at.x())}, {int(at.y())}.")

    # -- painting ------------------------------------------------------------
    @staticmethod
    def _cell(at) -> tuple[int, int]:
        return int(at.y() // CELL_H), int(at.x() // CELL_W)

    def _start(self, at) -> None:
        walk, value = self.walk, BRUSHES[self.brushes.current]
        if walk is None:
            return
        cell = self._cell(at)
        if self.tools.checkedId() == 1:
            if value is None:
                self.under.setText("Fill doesn't work with Original. Use the "
                                   "brush, or press Back to original.")
                return
            walk.fill(*cell, value)
            self._changed()
            return
        walk.begin()
        walk.paint(cell, cell, self.size.value(), value)
        self._show_overlay()

    def _move(self, before, now) -> None:
        if self.walk is not None and self.tools.checkedId() == 0:
            self.walk.paint(self._cell(before), self._cell(now),
                            self.size.value(), BRUSHES[self.brushes.current])
            self._show_overlay()

    def _finish(self, _at) -> None:
        if self.walk is not None:
            self.walk.end()
            self._changed()

    def _undo(self) -> None:
        if self.walk and self.walk.undo():
            self._changed()

    def _redo(self) -> None:
        if self.walk and self.walk.redo():
            self._changed()

    def _revert(self) -> None:
        if self.walk and self.walk.revert():
            self._changed()

    def _auto(self, method: str) -> None:
        if self.walk is None:
            return
        cells = getattr(self.walk, method)()
        self._changed()
        self.under.setText(f"Changed {cells} cells. Ctrl+Z takes it back."
                           if cells else "Nothing to change.")

    def _guess(self) -> None:
        opened = self.session.map
        if opened is None:
            return
        image = opened.image

        def work(_task):
            from ..walkmap.guess import guess_walkable
            return guess_walkable(image)

        def got(grid) -> None:
            opened.walk.replace(grid)
            opened.walk.clean_up()
            opened.walk_source = "Guessed from the picture"

        def finished() -> None:
            self._guessing = False
            self.guess_button.setText("Guess from the picture")
            self._changed()

        self._guessing = True
        self.guess_button.setText("Looking at the picture...")
        self._changed()
        run_task(work, on_done=got, on_finished=finished,
                 on_error=lambda exc: show_error(self, exc))

    # -- files ---------------------------------------------------------------
    def _dropped(self, path: str) -> None:
        try:
            if path.lower().endswith("sr.bmp") and self.walk is not None:
                self._load_file(path)
            else:
                self.session.open_picture(path)
        except Exception as exc:
            show_error(self, exc)

    def save(self) -> bool:
        """Save next to the picture. False if it couldn't be saved."""
        opened = self.session.map
        if opened is None or opened.walk is None:
            return True
        if opened.walk_path is None:
            return self._save_as()
        try:
            opened.walk.save_bmp(opened.walk_path)
        except OSError as exc:
            show_error(self, exc)
            return False
        self.under.setText(f"Saved as {opened.walk_path.name}")
        return True

    def _save_as(self) -> bool:
        opened = self.session.map
        if opened is None or opened.walk is None:
            return False
        folder = self.session.settings.resolved_output_dir()
        path, _filter = QFileDialog.getSaveFileName(
            self, "Save walk map", str(folder / f"{self.name.text()}SR.BMP"),
            "Search map (*.bmp)")
        if not path:
            return False
        try:
            opened.walk.save_bmp(path)
        except OSError as exc:
            show_error(self, exc)
            return False
        return True

    def _load(self) -> None:
        if self.walk is None:
            self.under.setText("Open a map first.")
            return
        path, _filter = QFileDialog.getOpenFileName(
            self, "Load walk map",
            str(self.session.settings.resolved_output_dir()),
            "Pictures (*.bmp *.png)")
        if path:
            try:
                self._load_file(path)
            except Exception as exc:
                show_error(self, exc)

    def _load_file(self, path: str) -> None:
        opened = self.session.map
        opened.walk.replace(load_grid(path, grid_size(*opened.image.size)),
                            as_original=True)
        opened.walk_source = f"Loaded from {path.replace(chr(92), '/').rsplit('/', 1)[-1]}"
        self._changed()

    def _export(self) -> None:
        opened = self.session.map
        if opened is None or not WALKABLE[opened.walk.grid].any():
            self.under.setText("Mark some walkable ground first.")
            return
        problems = opened.walk.problems()
        if problems and not ask(self, "Export anyway?", "\n".join(problems),
                                "Export anyway", "Go back"):
            return
        folder = QFileDialog.getExistingDirectory(
            self, "Pick a folder for the area files",
            str(self.session.settings.resolved_output_dir()))
        if not folder:
            return
        image, grid = opened.image, opened.walk.grid.copy()
        name, outdoor = self.name.text(), self.outdoor.isChecked()
        game_id, classic = self.game.currentData()

        def work(_task):
            from ..infinity.export import export_area
            return export_area(image, grid, name, folder, outdoor, game_id,
                               classic)

        def done(files) -> None:
            self.under.setText(f"Exported {len(files)} files. README.txt in "
                               "that folder says how to try them in the game.")
            open_path(files[0].parent)

        self.export_button.setEnabled(False)
        run_task(work, on_done=done, on_finished=self._changed,
                 on_error=lambda exc: show_error(self, exc))
