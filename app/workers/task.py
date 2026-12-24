"""Runs any function in a background thread and reports back to the window.

The function gets the Task itself, so it can report progress and check for a
stop request. Results come back as signals on the GUI thread.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from PySide6.QtCore import QObject, QThread, Signal, Slot

from ..generation.engine import GenerationCancelled
from ..model.downloader import DownloadCancelled

log = logging.getLogger("immg.workers.task")


class TaskStopped(Exception):
    """Raise inside a task to end it without an error."""


# Threads must outlive the widget that started them, or Qt aborts the app.
_running: set["Task"] = set()


class Task(QThread):
    progress = Signal(object, object, str)      # done, total (0 = unknown), text
    item = Signal(object)                       # a partial result
    succeeded = Signal(object)
    failed = Signal(object)                     # the exception
    stopped = Signal()

    def __init__(self, work: Callable[["Task"], object],
                 on_stop: Callable[[], None] | None = None):
        super().__init__()
        self._work = work
        self._on_stop = on_stop
        self._stop = threading.Event()

    def begin(self) -> "Task":
        # Connected last. Dropping the task any earlier would delete the relay
        # before it delivered on_finished.
        self.finished.connect(self._forget)
        _running.add(self)
        self.start()
        return self

    def _forget(self) -> None:
        self.wait()
        _running.discard(self)

    # -- called from the GUI -------------------------------------------------
    def stop(self) -> None:
        self._stop.set()
        if self._on_stop:
            self._on_stop()

    # -- called from the work function ---------------------------------------
    @property
    def should_stop(self) -> bool:
        return self._stop.is_set()

    def report(self, done, total, text: str = "") -> None:
        self.progress.emit(done, total, text)

    def run(self) -> None:
        try:
            result = self._work(self)
        except (TaskStopped, GenerationCancelled, DownloadCancelled):
            self.stopped.emit()
        except Exception as exc:
            log.exception("Task failed")
            self.failed.emit(exc)
        else:
            self.succeeded.emit(result)


class _Relay(QObject):
    """Lives on the GUI thread. A signal connected straight to a lambda would
    run it on the worker thread, where touching widgets crashes Qt."""

    def __init__(self, callbacks: dict):
        super().__init__()
        self._callbacks = callbacks

    def _call(self, name: str, *args) -> None:
        callback = self._callbacks.get(name)
        if callback is not None:
            callback(*args)

    @Slot(object)
    def done(self, result) -> None:
        self._call("done", result)

    @Slot(object)
    def error(self, exc) -> None:
        self._call("error", exc)

    @Slot(object, object, str)
    def progress(self, done, total, text) -> None:
        self._call("progress", done, total, text)

    @Slot(object)
    def item(self, item) -> None:
        self._call("item", item)

    @Slot()
    def stopped(self) -> None:
        self._call("stopped")

    @Slot()
    def finished(self) -> None:
        self._call("finished")


def run_task(work, *, on_done=None, on_error=None, on_progress=None,
             on_item=None, on_stopped=None, on_finished=None, on_stop=None
             ) -> Task:
    """Start a task. All callbacks except ``on_stop`` run on the GUI thread;
    ``on_finished`` comes last, however the task ended."""
    task = Task(work, on_stop)
    relay = _Relay({"done": on_done, "error": on_error, "item": on_item,
                    "progress": on_progress, "stopped": on_stopped,
                    "finished": on_finished})
    task.relay = relay
    task.succeeded.connect(relay.done)
    task.failed.connect(relay.error)
    task.progress.connect(relay.progress)
    task.item.connect(relay.item)
    task.stopped.connect(relay.stopped)
    task.finished.connect(relay.finished)
    return task.begin()


def stop_all(wait_ms: int = 8000) -> None:
    """Ask every task to stop and wait for them. Used when the app closes."""
    tasks = list(_running)
    for task in tasks:
        task.stop()
    for task in tasks:
        task.wait(wait_ms)
