"""What the tabs share: settings, models, the engine and the open map."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QObject, Signal

from .generation.engine import GenerationCancelled, GenerationEngine
from .history.history import HistoryStore
from .model import library
from .model.config import ModelConfig, Variant
from .model.library import BaseModel, Library, Style
from .model.quant import recommend_quant
from .settings.app_settings import AppSettings, save_settings
from .utils.errors import UserFacingError
from .utils.system import SystemInfo, probe
from .walkmap.grid import WalkMap, grid_size, load_grid
from .workers.task import Task, run_task

log = logging.getLogger("immg.session")

WALK_SUFFIX = "_SR.BMP"


@dataclass
class OpenMap:
    """The picture being worked on and its walk map."""
    image: Image.Image
    path: Path | None = None        # where the PNG is, if it was saved
    title: str = ""
    walk: WalkMap | None = None
    walk_source: str = ""           # how the walk map came to be
    settings: dict = field(default_factory=dict)

    @property
    def walk_path(self) -> Path | None:
        return self.path.with_name(self.path.stem + WALK_SUFFIX) \
            if self.path else None

    def load_walk(self) -> None:
        """Pick up the walk map saved next to the picture, if there is one."""
        path = self.walk_path
        if self.walk is None and path and path.is_file():
            try:
                self.walk = WalkMap(load_grid(path, grid_size(*self.image.size)))
                self.walk_source = f"Loaded from {path.name}"
            except (OSError, ValueError) as exc:
                log.warning("Ignoring %s: %s", path, exc)


def progress_for(task: Task):
    """Progress callback for the engine that also notices a stop request."""
    def report(done: int, total: int, text: str) -> None:
        if task.should_stop:
            raise GenerationCancelled()
        task.report(done, total, text)
    return report


class Session(QObject):
    library_changed = Signal()
    system_changed = Signal()
    engine_changed = Signal()
    busy_changed = Signal(bool)
    map_changed = Signal()              # another picture was opened
    history_changed = Signal()

    def __init__(self, settings: AppSettings, config: ModelConfig,
                 history: HistoryStore):
        super().__init__()
        self.settings = settings
        self.config = config
        self.history = history
        self.system = SystemInfo()
        self.system_known = False
        self.library = Library()
        self.scanned = False
        self.engine: GenerationEngine | None = None
        self.map: OpenMap | None = None
        self.training = False
        self._busy = False

    # -- saved choices -------------------------------------------------------
    def save(self) -> None:
        save_settings(self.settings)

    def model_folders(self) -> list[Path]:
        return [self.settings.resolved_model_dir(),
                *(Path(p) for p in self.settings.extra_model_dirs)]

    @property
    def model(self) -> BaseModel | None:
        """The picked model, or the best one here when nothing was picked."""
        return self.library.find_model(self.settings.model) \
            or next(iter(self.library.models), None)

    @property
    def style(self) -> Style | None:
        if self.settings.style == "none":
            return None
        return self.library.find_style(self.settings.style) \
            or next((s for s in self.library.styles if s.fits), None)

    def variant(self, model: BaseModel | None = None) -> Variant | None:
        model = model or self.model
        return self.config.variant(model.variant) if model else None

    def choose_model(self, model: BaseModel) -> None:
        self.settings.model = model.key
        self.save()
        self.library_changed.emit()

    def choose_style(self, style: Style | None, strength: float) -> None:
        self.settings.style = style.key if style else "none"
        self.settings.style_strength = strength
        self.save()
        self.library_changed.emit()

    def recommended(self, variant: Variant):
        return recommend_quant(variant.options, self.system.gpu.vram_gb)

    # -- background look-ups -------------------------------------------------
    def rescan(self) -> None:
        folders = self.model_folders()
        run_task(lambda _t: library.scan(folders, self.config),
                 on_done=self._scanned)

    def _scanned(self, found: Library) -> None:
        self.library, self.scanned = found, True
        self.library_changed.emit()

    def probe_system(self) -> None:
        folders = self.model_folders()
        run_task(lambda _t: probe(watch_paths=folders), on_done=self._probed,
                 on_error=lambda _e: self._probed(SystemInfo()))

    def _probed(self, info: SystemInfo) -> None:
        self.system, self.system_known = info, True
        self.system_changed.emit()

    # -- the engine ----------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self._busy

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.busy_changed.emit(busy)

    def why_not(self) -> str:
        """Why pictures can't be made right now, or "" if they can."""
        if not self.scanned or not self.system_known:
            return "Checking your models and graphics card..."
        if not self.system.gpu.available:
            return ("No NVIDIA graphics card found, so pictures can't be made "
                    "on this computer. The other tabs still work.")
        if not self.library.models:
            return "There's no model yet. Get one on the Models tab."
        if not self.library.ready:
            return "Some model files are missing. Get them on the Models tab."
        if self.training:
            return "Training is using the graphics card. Wait or stop it first."
        return ""

    def run_engine(self, work, *, on_done, on_error, on_progress,
                   on_stopped, on_item=None) -> Task | None:
        """Load whatever is picked on the Models tab, then call
        ``work(engine, task)``. One job at a time."""
        problem = self.why_not()
        if problem or self._busy:
            on_error(UserFacingError(
                "Can't start yet", problem or "Another picture is still being "
                "made.", "" if problem else "Wait for it, or press Stop."))
            return None
        model, style = self.model, self.style
        strength = self.settings.style_strength
        lib, vram = self.library, self.system.gpu.vram_gb
        distilled = self.variant(model).distilled

        def job(task: Task):
            from .model import loader

            engine = self.engine
            if engine is None or engine.model != model:
                # Let go of the old model first, both won't fit.
                self.engine = engine = None
                _free_memory()
                pipeline, keep = loader.load_pipeline(
                    model, lib, distilled, vram,
                    lambda text: task.report(0, 0, text))
                engine = GenerationEngine(pipeline, model, distilled, keep)
                self.engine = engine
            engine.set_style(style, strength)
            return work(engine, task)

        def stop() -> None:
            if self.engine is not None:
                self.engine.request_cancel()

        self._set_busy(True)
        task = run_task(job, on_done=on_done, on_error=on_error,
                        on_progress=on_progress, on_stopped=on_stopped,
                        on_item=on_item, on_stop=stop,
                        on_finished=self._engine_done)
        return task

    def _engine_done(self) -> None:
        self._set_busy(False)
        self.engine_changed.emit()

    def unload(self) -> None:
        """Give the graphics memory back."""
        if self._busy:
            return
        self.engine = None
        _free_memory()
        self.engine_changed.emit()

    # -- the open map --------------------------------------------------------
    def open_map(self, opened: OpenMap) -> None:
        opened.load_walk()
        self.map = opened
        self.map_changed.emit()

    def open_picture(self, path: Path | str) -> None:
        path = Path(path)
        try:
            with Image.open(path) as im:
                image = im.convert("RGB")
        except (OSError, ValueError) as exc:
            raise UserFacingError(
                "Can't open that picture", f"{path.name}: {exc}",
                "Pick a PNG, JPG, WEBP or BMP file.") from exc
        self.open_map(OpenMap(image, path, path.name))

    def save_result(self, image: Image.Image, metadata: dict, settings: dict,
                    name: str = "", walk=None, walk_source: str = ""
                    ) -> OpenMap:
        """Save a finished picture, with its walk map if there is one."""
        entry = self.history.add(image, metadata, settings,
                                 self.settings.resolved_output_dir(), name)
        opened = OpenMap(image, Path(entry.image_path), entry.prompt,
                         WalkMap(walk) if walk is not None else None,
                         walk_source, settings)
        if opened.walk is not None:
            opened.walk.save_bmp(opened.walk_path)
        self.history_changed.emit()
        return opened


def _free_memory() -> None:
    import gc
    import sys

    gc.collect()
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
