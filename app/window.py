"""The main window: the tabs, the menus and the status bar."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QDialog, QFileDialog, QLabel, QMainWindow,
                               QTabWidget, QTextBrowser, QVBoxLayout)

from . import __version__
from .pages.create_page import CreatePage
from .pages.games_page import GamesPage
from .pages.layout_page import LayoutPage
from .pages.models_page import ModelsPage
from .pages.train_page import TrainPage
from .pages.walk_page import WalkPage
from .session import Session
from .utils.paths import logs_dir, project_root
from .widgets.common import ask, button, open_path, show_error
from .workers.task import stop_all

APP_NAME = "InfinityEngineMapGenerator"
TITLE = "Infinity Engine Map Generator"


class MainWindow(QMainWindow):
    def __init__(self, session: Session):
        super().__init__()
        self.session = session
        self.setWindowTitle(TITLE)
        self.resize(1360, 860)
        self.setMinimumSize(980, 640)
        self.create = CreatePage(session)
        self.plan = LayoutPage(session)
        self.walk = WalkPage(session)
        self.models = ModelsPage(session)
        self.games = GamesPage(session)
        self.train = TrainPage(session)
        self.tabs = QTabWidget(documentMode=True)
        self.tabs.tabBar().setDrawBase(False)
        self.pages = {}
        for key, page, title, tip in (
                ("create", self.create, "Create",
                 "Describe a map and make it"),
                ("layout", self.plan, "Paint layout",
                 "Draw where things go before making the map"),
                ("walk", self.walk, "Walk map",
                 "Fix where people can walk and export for the game"),
                ("games", self.games, "Game maps",
                 "Look at maps from the games you have installed"),
                ("train", self.train, "Train",
                 "Teach the model your own style"),
                ("models", self.models, "Models",
                 "What you have, what's in use and what you can download")):
            index = self.tabs.addTab(page, title)
            self.tabs.setTabToolTip(index, tip)
            self.pages[key] = index
        self.setCentralWidget(self.tabs)
        for page in (self.create, self.walk, self.games, self.train):
            page.goto.connect(self.show_tab)
        self.plan.use_layout.connect(self._use_layout)
        self.games.train_on.connect(self.train.add_areas)

        self.model_status, self.gpu_status = QLabel(), QLabel()
        self.statusBar().addWidget(self.model_status)
        self.statusBar().addPermanentWidget(self.gpu_status)
        for signal in (session.library_changed, session.system_changed,
                       session.engine_changed, session.busy_changed):
            signal.connect(lambda *_a: self._update_status())
        self._update_status()
        self._build_menus()

    def show_tab(self, key: str) -> None:
        self.tabs.setCurrentIndex(self.pages[key])

    def _use_layout(self, plan) -> None:
        self.create.set_layout(plan)
        self.show_tab("create")

    def _update_status(self) -> None:
        session = self.session
        if not session.scanned:
            text = "Looking for models..."
        elif session.training:
            text = "Training"
        elif session.model is None:
            text = "No model yet"
        else:
            text = (f"{session.variant().name}, "
                    f"{session.style.name if session.style else 'no style'}, "
                    + ("working" if session.busy else
                       "loaded" if session.engine else "not loaded"))
        self.model_status.setText(text)
        self.gpu_status.setText(session.system.gpu.summary
                                if session.system_known else "")

    # -- menus ---------------------------------------------------------------
    def _build_menus(self) -> None:
        def add(menu, text, slot, keys=None) -> None:
            action = QAction(text, self)
            action.triggered.connect(lambda _c=False: slot())
            if keys:
                action.setShortcut(keys)
            menu.addAction(action)

        menu = self.menuBar().addMenu("&File")
        add(menu, "&Open a picture...", self._open, QKeySequence.Open)
        add(menu, "Save picture &as...", self.create.save_as,
            QKeySequence.SaveAs)
        menu.addSeparator()
        add(menu, "Open &maps folder", self._open_output)
        add(menu, "&Change maps folder...", self._change_output)
        menu.addSeparator()
        add(menu, "E&xit", self.close)
        menu = self.menuBar().addMenu("&Help")
        add(menu, "&How it works", self.show_help, QKeySequence.HelpContents)
        add(menu, "Open &log folder", lambda: open_path(logs_dir()))
        add(menu, "&About", self._about)

    def _open(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, "Open a picture",
            str(self.session.settings.resolved_output_dir()),
            "Pictures (*.png *.jpg *.jpeg *.webp *.bmp)")
        if path:
            try:
                self.session.open_picture(path)
            except Exception as exc:
                show_error(self, exc)

    def _open_output(self) -> None:
        folder = self.session.settings.resolved_output_dir()
        folder.mkdir(parents=True, exist_ok=True)
        open_path(folder)

    def _change_output(self) -> None:
        from .settings.app_settings import remember_output_dir

        path = QFileDialog.getExistingDirectory(
            self, "Where should new maps go?",
            str(self.session.settings.resolved_output_dir()))
        if path:
            remember_output_dir(path)
            self.session.settings.output_dir = path

    def show_help(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("How it works")
        dialog.resize(680, 640)
        text = QTextBrowser()
        text.setOpenExternalLinks(True)
        text.setMarkdown((project_root() / "docs" / "GUIDE.md")
                         .read_text(encoding="utf-8"))
        layout = QVBoxLayout(dialog)
        layout.addWidget(text)
        layout.addWidget(button("Close", dialog.accept, primary=True))
        dialog.exec()

    def _about(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        QMessageBox.about(
            self, "About", f"<b>{TITLE} {__version__}</b><p>Makes area art in "
            "the style of the Infinity Engine games with FLUX.2 Klein 9B. "
            "Everything runs on your own computer.</p><p>License: "
            f"{self.session.config.license_name}</p>")

    # -- closing -------------------------------------------------------------
    def closeEvent(self, event):
        if self.session.training and not ask(
                self, "Training is still running",
                "Closing the app stops the training. What it learned so far "
                "is saved, and you can continue later.", "Stop and close",
                "Keep training"):
            event.ignore()
            return
        opened = self.session.map
        if opened and opened.walk and opened.walk.dirty:
            if ask(self, "Save the walk map?", "You changed the walk map and "
                   "haven't saved it.", "Save", "Don't save") \
                    and not self.walk.save():
                event.ignore()
                return
        self.create.remember()
        self.session.save()
        # Training needs time to write its file before the process ends.
        stop_all(120_000 if self.session.training else 15_000)
        event.accept()


def picture_from_args(args: list[str]) -> str | None:
    """A picture dropped on Start.bat."""
    return next((a for a in args if Path(a).is_file()), None)
