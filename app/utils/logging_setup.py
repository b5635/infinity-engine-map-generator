"""Logging setup.

A rotating file log under ``logs/`` plus console output. The file log is what
users share when reporting problems ("diagnostic log").
"""
from __future__ import annotations

import logging
import logging.handlers
import os

from .paths import logs_dir

_LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
_MAX_BYTES = 2 * 1024 * 1024
_BACKUP_COUNT = 3
_configured = False


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure the root application logger exactly once."""
    global _configured
    root = logging.getLogger("immg")
    if _configured:
        return root
    _configured = True

    root.setLevel(logging.DEBUG)
    root.handlers.clear()

    file_handler = logging.handlers.RotatingFileHandler(
        logs_dir() / "app.log",
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    root.addHandler(file_handler)

    console = logging.StreamHandler()
    console.setLevel(getattr(logging, level.upper(), logging.INFO))
    console.setFormatter(logging.Formatter(_LOG_FORMAT))
    root.addHandler(console)

    # Third-party libraries stay quiet unless they are useful.
    for noisy in ("urllib3", "httpx", "huggingface_hub.file_download",
                  "huggingface_hub.utils", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"immg.{name}")
