"""Game maps tab: look through the areas of installed games."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog,
                               QHBoxLayout, QLineEdit, QListWidget,
                               QVBoxLayout, QWidget)

from ..infinity.area import load_search_map, render_area
from ..infinity.detect import find_games, identify
from ..infinity.game import Game, GameInstall
from ..session import OpenMap, Session
from ..utils.errors import UserFacingError
from ..walkmap.grid import WalkMap, fit_grid, grid_size
from ..widgets.canvas import MapCanvas
from ..widgets.common import (Card, ProgressRow, button, label, open_path, row,
                              show_error, side_panel)
from ..workers.task import run_task


class GamesPage(QWidget):
    goto = Signal(str)
    train_on = Signal(object, list)         # Game, area names

    def __init__(self, session: Session):
        super().__init__()
        self.setObjectName("page")
        self.session = session
        self.game: Game | None = None
        self.wanted = ""                    # area that should be on screen
        self.shown: tuple | None = None     # (name, picture)
        self._cache: OrderedDict = OrderedDict()
        self._loading = False
        self._searched = False
        self.games = QComboBox()
        self.games.setToolTip("Only reads from the game. Nothing in it is "
                              "ever changed.")
        self.games.currentIndexChanged.connect(self._open_game)
        self.status = label("", "help")
        self.search = QLineEdit(placeholderText="Filter, for example AR04")
        self.search.textChanged.connect(self._filter)
        self.areas = QListWidget()
        self.areas.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.areas.setMinimumHeight(330)
        self.areas.setToolTip("Hold Ctrl or Shift to pick more than one.")
        self.areas.currentTextChanged.connect(self._show)
        self.areas.itemSelectionChanged.connect(self._buttons)
        self.edit = button("Open this map", self._edit, "Opens the picture and "
                           "its walk map so you can work on them. The game "
                           "stays as it is.", primary=True)
        self.save = button("Save as pictures...", self._save,
                           "Saves the picked areas as PNG files.")
        self.train = button("Train a style on these", self._train,
                            "Takes the picked areas to the Train tab.")
        self.progress = ProgressRow()
        self.progress.stop_clicked.connect(
            lambda: self.task.stop() if self.task else None)
        self.task = None
        self.canvas = MapCanvas("Pick a game and an area on the left.\n\n"
                                "Works with Planescape: Torment, Baldur's Gate "
                                "1 and 2 and Icewind Dale, both the originals "
                                "and the Enhanced Editions.")
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(side_panel(
            Card("Your games").add(self.games, self.status, row(
                button("Add a game folder...", self._add,
                       "The folder that has chitin.key in it."),
                button("Search again", self.find))),
            Card("Areas").add(self.search, self.areas, self.edit,
                              row(self.save, self.train), self.progress),
            width=360))
        right = QVBoxLayout()
        right.addWidget(self.canvas)
        outer.addLayout(right, 1)
        self._buttons()

    def showEvent(self, event):
        super().showEvent(event)
        if not self._searched:
            self.find()

    # -- finding games -------------------------------------------------------
    def find(self) -> None:
        self._searched = True
        self.status.setText("Looking for games. This takes a few seconds.")
        extra = list(self.session.settings.extra_game_dirs)
        run_task(lambda _t: find_games(extra), on_done=self._found,
                 on_error=lambda exc: show_error(self, exc))

    def _found(self, games: list[GameInstall]) -> None:
        self.games.blockSignals(True)
        self.games.clear()
        for game in games:
            self.games.addItem(f"{game.name}  ({game.path})", game)
        self.games.blockSignals(False)
        if games:
            self._open_game()
        else:
            self.status.setText("No games found. If you have one, add its "
                                "folder below.")

    def _add(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Pick the game folder (the one with chitin.key)")
        if not path:
            return
        game = identify(path)
        if game is None:
            show_error(self, UserFacingError(
                "No game in that folder", "There's no chitin.key in it.",
                "Pick the folder the game itself is installed in, for example "
                "C:\\GOG Games\\Baldur's Gate 2."))
            return
        dirs = self.session.settings.extra_game_dirs
        if str(game.path) not in dirs:
            dirs.append(str(game.path))
            self.session.save()
        self.find()

    def _open_game(self) -> None:
        install = self.games.currentData()
        if install is None:
            return
        self.status.setText("Reading the area list...")

        def work(_task):
            game = Game(install.path)
            return install, game, game.areas()
        run_task(work, on_done=self._opened,
                 on_error=lambda exc: (self.status.setText(""),
                                       show_error(self, exc)))

    def _opened(self, result) -> None:
        install, game, names = result
        if install is not self.games.currentData():
            return                      # another game was picked meanwhile
        self.game = game
        self._cache.clear()
        self.areas.clear()
        self.areas.addItems(names)
        self.status.setText(f"{len(names)} areas in {install.path}")
        self._filter(self.search.text())

    def _filter(self, text: str) -> None:
        for i in range(self.areas.count()):
            item = self.areas.item(i)
            item.setHidden(text.strip().lower() not in item.text().lower())

    # -- showing an area -----------------------------------------------------
    def _show(self, name: str) -> None:
        self.wanted = name
        if name and not self._loading:
            self._load(name)

    def _load(self, name: str) -> None:
        if name in self._cache:
            self._loaded((self.game, name, self._cache[name]))
            return
        game = self.game
        self._loading = True

        def failed(exc) -> None:
            self._loading = False
            self.canvas.set_picture(None)
            self.status.setText(f"{name} can't be shown: {exc}")
            if self.wanted != name:
                self._load(self.wanted)
        run_task(lambda _t: (game, name, render_area(game, name)),
                 on_done=self._loaded, on_error=failed)

    def _loaded(self, result) -> None:
        game, name, image = result
        self._loading = False
        if game is self.game:
            self._cache[name] = image
            while len(self._cache) > 6:
                self._cache.popitem(last=False)
        if name == self.wanted and game is self.game:
            self.shown = (name, image)
            self.canvas.set_picture(image, fit=True)
            self.status.setText(f"{name}, {image.width} x {image.height}")
        elif self.wanted:
            self._load(self.wanted)     # clicked on while this one loaded
        self._buttons()

    def _picked(self) -> list[str]:
        return [i.text() for i in self.areas.selectedItems()
                if not i.isHidden()]

    def _buttons(self) -> None:
        picked = self._picked()
        self.edit.setEnabled(len(picked) == 1)
        for widget in (self.save, self.train):
            widget.setEnabled(bool(picked))

    # -- using areas ---------------------------------------------------------
    def _edit(self) -> None:
        picked, game = self._picked(), self.game
        if len(picked) != 1:
            return
        name = picked[0]

        def work(_task) -> OpenMap:
            image = render_area(game, name)
            walk = source = None
            try:
                walk = WalkMap(fit_grid(load_search_map(game, name),
                                        grid_size(*image.size)))
                source = f"The game's own walk map of {name}"
            except (KeyError, OSError, ValueError, UserFacingError):
                pass                    # some areas come without one
            return OpenMap(image, None, name, walk, source or "")

        def done(opened) -> None:
            self.session.open_map(opened)
            self.goto.emit("walk")
        run_task(work, on_done=done, on_error=lambda exc: show_error(self, exc))

    def _save(self) -> None:
        picked, game = self._picked(), self.game
        folder = QFileDialog.getExistingDirectory(
            self, "Where should the pictures go?",
            str(self.session.settings.resolved_output_dir()))
        if not folder:
            return

        def work(task):
            failed = []
            for i, name in enumerate(picked):
                if task.should_stop:
                    break
                task.report(i, len(picked), f"Saving {name}")
                try:
                    render_area(game, name).save(Path(folder) / f"{name}.png")
                except (KeyError, ValueError, UserFacingError):
                    failed.append(name)
            return failed

        def done(failed) -> None:
            self.status.setText(
                f"Saved {len(picked) - len(failed)} pictures." + (
                    f" These couldn't be read: {', '.join(failed)}"
                    if failed else ""))
            open_path(folder)
        self.progress.start("Saving")
        self.task = run_task(
            work, on_done=done, on_progress=self.progress.update_progress,
            on_finished=self.progress.finish,
            on_error=lambda exc: show_error(self, exc))

    def _train(self) -> None:
        self.train_on.emit(self.game, self._picked())
        self.goto.emit("train")
