"""Entry point. The window opens right away; the hardware check and the look
through the model folders run in the background."""
from __future__ import annotations

import logging
import sys

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from . import __version__
from .history.history import HistoryStore
from .model.config import load_model_config
from .session import Session
from .settings.app_settings import load_settings
from .utils.logging_setup import setup_logging
from .utils.paths import project_root
from .widgets.common import show_error
from .widgets.theme import apply_theme
from .window import APP_NAME, MainWindow, picture_from_args

log = logging.getLogger("immg.main")


def _install_exception_hook() -> None:
    def hook(kind, value, trace) -> None:
        log.error("Unhandled exception", exc_info=(kind, value, trace))
        if not issubclass(kind, KeyboardInterrupt):
            show_error(QApplication.activeWindow(), value)

    sys.excepthook = hook


def main() -> int:
    setup_logging()
    log.info("%s %s starting", APP_NAME, __version__)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    apply_theme(app)
    _install_exception_hook()
    icon = project_root() / "assets" / "icons" / "app_icon.png"
    if icon.is_file():
        app.setWindowIcon(QIcon(str(icon)))
    try:
        config = load_model_config()
    except ValueError as exc:
        QMessageBox.critical(None, "Can't read the model list", str(exc))
        return 1
    session = Session(load_settings(), config, HistoryStore())
    window = MainWindow(session)
    window.show()
    session.probe_system()
    session.rescan()
    picture = picture_from_args(sys.argv[1:])
    if picture:
        try:
            session.open_picture(picture)
        except Exception as exc:
            show_error(window, exc)
    # The first-run help dialog was removed for now; the guide stays in the
    # Help menu.
    # if not session.settings.seen_welcome:
    #     session.settings.seen_welcome = True
    #     session.save()
    #     window.show_help()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
