"""Starts the training process and passes on what it reports."""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

from ..training.train import TrainJob
from ..utils.errors import UserFacingError
from ..utils.paths import logs_dir, project_root
from .task import Task

log = logging.getLogger("immg.workers.training")


def run_training(job: TrainJob, task: Task) -> dict:
    """Runs until training ends. Every event goes out through ``task.item``.
    Returns the last "done" event."""
    path = job.save()
    # pythonw has no console, so use the plain python next to it.
    python = Path(sys.executable).with_name("python.exe")
    if not python.is_file():
        python = Path(sys.executable)
    log_path = logs_dir() / "training.log"
    done: dict = {}
    error = None
    with log_path.open("w", encoding="utf-8") as errors:
        process = subprocess.Popen(
            [str(python), "-m", "app.training.train", str(path)],
            cwd=project_root(), stdout=subprocess.PIPE, stderr=errors,
            text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for line in process.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue                # a library printed something
            if "error" in event:
                error = event["error"]
            if "done" in event and "stage" not in event:
                done = event
            task.item.emit(event)
        code = process.wait()
    if error:
        raise UserFacingError(*error)
    if code or not done:
        log.error("Training process ended with code %s", code)
        raise UserFacingError(
            "Training stopped unexpectedly",
            "The training program closed without saying why.",
            f"What it saved so far is still there. The details are in "
            f"{log_path}.")
    return done
