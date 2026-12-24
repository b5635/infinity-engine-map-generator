"""Background tasks report back on the GUI thread, in order."""
from __future__ import annotations

import gc
import threading
import time

import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from app.workers import task as mod


@pytest.fixture(scope="module", autouse=True)
def app():
    return QApplication.instance() or QApplication([])


def run(work, stop=False):
    """Start a task without keeping it, like most buttons do."""
    events, threads = [], set()

    def note(name):
        def callback(*args):
            events.append((name, *args))
            threads.add(threading.current_thread())
        return callback
    started = mod.run_task(work, on_done=note("done"), on_error=note("error"),
                           on_progress=note("progress"),
                           on_stopped=note("stopped"),
                           on_finished=note("finished"))
    if stop:
        started.stop()
    del started
    gc.collect()
    end = time.monotonic() + 10
    while ("finished",) not in events:
        assert time.monotonic() < end, events
        loop = QEventLoop()
        QTimer.singleShot(5, loop.quit)
        loop.exec()
    assert threads == {threading.main_thread()}
    return events


def test_result_then_finished():
    def work(task):
        task.report(1, 2, "half")
        return 5
    assert run(work) == [("progress", 1, 2, "half"), ("done", 5),
                         ("finished",)]
    assert not mod._running


def test_error():
    events = run(lambda _t: 1 / 0)
    assert [e[0] for e in events] == ["error", "finished"]
    assert isinstance(events[0][1], ZeroDivisionError)


def test_stop():
    def work(task):
        while not task.should_stop:
            time.sleep(.005)
        raise mod.TaskStopped
    assert run(work, stop=True) == [("stopped",), ("finished",)]
