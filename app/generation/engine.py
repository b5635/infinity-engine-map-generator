"""Makes pictures with a loaded model.

Runs in a worker thread. Progress is reported from the model's own step
callback, so the bar only moves when a step is really done.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

from PIL import Image, ImageChops, ImageFilter

from ..model.library import BaseModel, Style
from ..utils.errors import UserFacingError
from .metadata import build_metadata
from .settings import GenerationSettings

log = logging.getLogger("immg.generation.engine")

WINDOW = 1024           # largest piece repainted in one go
CONTEXT = 384           # how much finished picture each piece gets to see
FEATHER = 8             # soft edge around repainted parts, in pixels
FILLER_BLUR = 90        # for the empty part of an extended picture
NEAR = 192              # how far around the new part the model may look
SEAM = 128              # strip left to the next piece where two meet
MAX_CACHED_PROMPTS = 16


class GenerationCancelled(Exception):
    pass


@dataclass
class GeneratedImage:
    image: Image.Image
    metadata: dict
    seed_used: int


# (steps done, steps in total, what's happening). A total of 0 means the
# length of this part isn't known.
ProgressCallback = Callable[[int, int, str], None]


class GenerationEngine:
    def __init__(self, pipeline, model: BaseModel, distilled: bool,
                 keep_on_gpu: bool = True, style: Style | None = None,
                 strength: float = 1.0):
        self._pipe = pipeline
        # Kept apart from the pipeline, which otherwise takes the text
        # encoder's device as its own.
        self._encoder = pipeline.text_encoder
        pipeline.text_encoder = None
        self._keep = keep_on_gpu
        self._prompts: dict[str, object] = {}
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self.model = model
        self.distilled = distilled
        self.style = style
        self.strength = strength

    @property
    def pipeline(self):
        return self._pipe

    @property
    def supports_guidance(self) -> bool:
        """Klein Fast has guidance baked in, so guidance and the "avoid" text
        do nothing there."""
        return not self.distilled

    def request_cancel(self) -> None:
        self._cancel.set()

    def set_style(self, style: Style | None, strength: float) -> None:
        from ..model import loader

        with self._busy():
            if style != self.style:
                self.style = None      # stays off if loading the new one fails
                loader.set_style(self._pipe, style, strength)
                self.style = style
            elif style is not None:
                loader.set_strength(self._pipe, strength)
            self.strength = strength

    # -- making pictures ---------------------------------------------------
    def generate(self, settings: GenerationSettings,
                 progress_cb: ProgressCallback | None = None,
                 layout: Image.Image | None = None, layout_note: str = "",
                 on_image: Callable[[GeneratedImage], None] | None = None,
                 ) -> list[GeneratedImage]:
        """Make new pictures. ``layout`` is a flat colour plan to follow and
        ``layout_note`` tells the model what the colours mean.
        ``on_image`` gets each picture as soon as it's done, so stopping
        halfway keeps the finished ones."""
        settings = settings.normalize()
        if not settings.prompt:
            raise UserFacingError(
                "The description is empty",
                "Say what the map should show first.",
                "Pick one of the ideas if you want a quick start.")
        report = progress_cb or (lambda *_a: None)
        prompt = settings.prompt + (f". {layout_note}" if layout else "")
        results: list[GeneratedImage] = []
        with self._busy():
            kwargs = self._prompt_args(prompt, settings, report)
            if layout is not None:
                kwargs["image"] = layout.convert("RGB").resize(
                    (settings.width, settings.height), Image.Resampling.NEAREST)
            seed = settings.resolve_seed()
            total = settings.num_images * settings.steps
            for i in range(settings.num_images):
                label = "Painting" if settings.num_images == 1 else \
                    f"Painting picture {i + 1} of {settings.num_images}"
                image = self._run(
                    self._pipe, kwargs, settings, seed + i,
                    settings.width, settings.height,
                    report, i * settings.steps, total, label)
                results.append(self._result(image, settings, seed + i,
                                            layout=layout is not None))
                if on_image:
                    on_image(results[-1])
        return results

    def repaint(self, image: Image.Image, mask: Image.Image,
                settings: GenerationSettings,
                progress_cb: ProgressCallback | None = None,
                new_ground: bool = False) -> GeneratedImage:
        """Repaint the white part of ``mask`` and leave the rest alone.
        Big pictures are done in overlapping pieces. ``new_ground`` is for
        parts that were empty before, see ``_look_nearby``."""
        from diffusers import Flux2KleinInpaintPipeline

        settings = settings.normalize()
        report = progress_cb or (lambda *_a: None)
        canvas = image.convert("RGB")
        todo = mask.convert("L").point(lambda v: 255 if v > 127 else 0)
        if todo.getbbox() is None:
            raise UserFacingError(
                "Nothing marked", "Paint over the part you want to change "
                "first.")
        edges = todo.getbbox()
        windows = plan_windows(canvas.size, edges)
        seed = settings.resolve_seed()
        with self._busy():
            pipe = Flux2KleinInpaintPipeline(
                **self._pipe.components, is_distilled=self.distilled)
            pipe.set_progress_bar_config(disable=True)
            kwargs = self._prompt_args(settings.prompt, settings, report)
            total = len(windows) * settings.steps
            for i, box in enumerate(windows):
                part = todo.crop(box)
                if part.getbbox() is None:
                    continue
                grown = part.filter(ImageFilter.MaxFilter(2 * FEATHER + 1))
                piece = canvas.crop(box)
                if new_ground:
                    _look_nearby(pipe, grown)
                painted = self._run(
                    pipe, {**kwargs, "image": piece, "mask_image": grown,
                           "strength": 1.0},
                    settings, seed + i, piece.width, piece.height, report,
                    i * settings.steps, total,
                    "Repainting" if len(windows) == 1 else
                    f"Repainting piece {i + 1} of {len(windows)}")
                soft = ImageChops.lighter(
                    grown.filter(ImageFilter.GaussianBlur(FEATHER / 2)), part)
                # The strip next to an unfinished piece saw only filler, so it
                # is left for that piece. It must not show up in the canvas
                # either: the model would copy it, cut-off edge included.
                keep = (piece.width - (SEAM if box[2] < edges[2] else 0),
                        piece.height - (SEAM if box[3] < edges[3] else 0))
                inside = Image.new("L", piece.size)
                inside.paste(255, (0, 0, *keep))
                canvas.paste(painted, box[:2],
                             ImageChops.darker(soft, inside))
                todo.paste(0, (box[0], box[1], box[0] + keep[0],
                               box[1] + keep[1]))
        return self._result(canvas, settings, seed, repainted=True)

    def extend(self, image: Image.Image, side: str, amount: int,
               settings: GenerationSettings,
               progress_cb: ProgressCallback | None = None) -> GeneratedImage:
        """Make the picture larger by painting more map on one side."""
        canvas, mask = grow_canvas(image, side, amount)
        return self.repaint(canvas, mask, settings, progress_cb, True)

    # -- internals ---------------------------------------------------------
    @contextmanager
    def _busy(self):
        import torch

        if not self._lock.acquire(blocking=False):
            raise UserFacingError(
                "Still working", "The model is busy with something else.",
                "Wait for it to finish, or press Stop.")
        self._cancel.clear()
        try:
            yield
        except torch.cuda.OutOfMemoryError as exc:
            raise UserFacingError(
                "Not enough graphics memory",
                "Your graphics card ran out of memory while painting.",
                "Try a smaller size, close games and other programs that use "
                "the card, or pick a smaller model on the Models tab.") from exc
        finally:
            torch.cuda.empty_cache()
            self._lock.release()

    def _prompt_args(self, prompt: str, settings: GenerationSettings,
                     report: ProgressCallback) -> dict:
        wanted = [prompt]
        guided = self.supports_guidance and settings.guidance_scale > 1
        if guided:
            wanted.append(settings.negative_prompt)
        missing = [p for p in wanted if p not in self._prompts]
        if missing:
            report(0, 0, "Reading your description")
            self._encode(missing)
        args = {"prompt_embeds": self._prompts[prompt]}
        if guided:
            args["negative_prompt_embeds"] = \
                self._prompts[settings.negative_prompt]
        return args

    def _encode(self, prompts: list[str]) -> None:
        import torch

        pipe = self._pipe
        while len(self._prompts) > MAX_CACHED_PROMPTS:
            self._prompts.pop(next(iter(self._prompts)))
        try:
            if not self._keep:
                pipe.transformer.to("cpu")
                torch.cuda.empty_cache()
                self._encoder.to("cuda")
            pipe.text_encoder = self._encoder
            with torch.no_grad():
                for prompt in prompts:
                    self._prompts[prompt] = pipe.encode_prompt(
                        prompt, device="cuda")[0]
        finally:
            pipe.text_encoder = None
            if not self._keep:
                self._encoder.to("cpu")
                torch.cuda.empty_cache()
                pipe.transformer.to("cuda")

    def _run(self, pipe, kwargs: dict, settings: GenerationSettings, seed: int,
             width: int, height: int, report: ProgressCallback, done: int,
             total: int, label: str) -> Image.Image:
        import torch

        if self._cancel.is_set():
            raise GenerationCancelled()

        def on_step(_pipe, step, _timestep, tensors):
            if self._cancel.is_set():
                raise GenerationCancelled()
            finished = step + 1
            report(done + finished, total, label)
            if finished == settings.steps:
                report(0, 0, "Finishing the picture")
            return tensors

        report(done, total, label)
        try:
            return pipe(
                **kwargs, width=width, height=height,
                num_inference_steps=settings.steps,
                guidance_scale=settings.guidance_scale,
                generator=torch.Generator("cuda").manual_seed(seed),
                callback_on_step_end=on_step).images[0]
        except (GenerationCancelled, torch.cuda.OutOfMemoryError):
            raise
        except Exception as exc:
            log.exception("Generation failed")
            raise UserFacingError(
                "The picture could not be made", str(exc),
                "Try again. If it keeps happening, the log (Help menu) has "
                "the details.") from exc

    def _result(self, image: Image.Image, settings: GenerationSettings,
                seed: int, **extra) -> GeneratedImage:
        used = settings.to_dict() | {"width": image.width,
                                     "height": image.height}
        meta = build_metadata(used, seed, self.model.path.name, {
            "style": self.style.name if self.style else "",
            "style_strength": self.strength if self.style else 0, **extra})
        return GeneratedImage(image, meta, seed)


def _look_nearby(pipe, mask: Image.Image) -> None:
    """Let the model see only what's right around the white part of ``mask``.
    Inpainting shows it the whole picture as a reference. With that it often
    paints a copy of the old part into the new one. Not for small repaints:
    those need the whole view, or they ignore the description."""
    import numpy as np
    import torch

    cells = mask.reduce(16).point(lambda v: 255 if v else 0)
    around = np.asarray(cells.filter(
        ImageFilter.MaxFilter(2 * (NEAR // 16) + 1))) > 0
    seen = torch.from_numpy((around & (np.asarray(cells) == 0)).ravel())
    prepare = getattr(type(pipe), "prepare_image_latents", None)

    def only_near(*args, **kwargs):
        latents, ids = prepare(pipe, *args, **kwargs)
        if not seen.any() or latents.shape[1] != len(seen):
            return latents, ids
        return latents[:, seen], ids[:, seen]

    pipe.prepare_image_latents = only_near


def _starts(size: int, window: int, low: int, high: int) -> list[int]:
    """Window positions along one axis that cover low..high."""
    last = size - window
    if high - low <= window:
        return [max(0, min(last, (low + high - window) // 2))]
    starts, at = [], max(0, low - CONTEXT)
    while True:
        starts.append(min(at, last))
        if starts[-1] + window >= high:
            return starts
        at += window - CONTEXT


def plan_windows(size: tuple[int, int], bbox: tuple[int, int, int, int]
                 ) -> list[tuple[int, int, int, int]]:
    """Boxes that cover ``bbox``, each a size the model can take."""
    w, h = (min(WINDOW, s // 16 * 16) for s in size)
    return [(x, y, x + w, y + h)
            for y in _starts(size[1], h, bbox[1], bbox[3])
            for x in _starts(size[0], w, bbox[0], bbox[2])]


def grow_canvas(image: Image.Image, side: str, amount: int
                ) -> tuple[Image.Image, Image.Image]:
    """Larger canvas and a mask of the new part. The new part starts as a
    heavy blur of what's next to it, so colours carry over. Anything sharper
    gets copied by the model."""
    from PIL import ImageOps

    image = image.convert("RGB")
    w, h = image.size
    sideways = side in ("left", "right")
    amount = min(max(16, amount // 16 * 16), w if sideways else h)
    size = (w + amount, h) if sideways else (w, h + amount)
    at = {"left": (amount, 0), "top": (0, amount)}.get(side, (0, 0))
    canvas = Image.new("RGB", size)
    mask = Image.new("L", size, 255)
    flipped = ImageOps.mirror(image) if sideways else ImageOps.flip(image)
    canvas.paste(flipped, {"left": (amount - w, 0), "right": (w, 0),
                           "top": (0, amount - h), "bottom": (0, h)}[side])
    canvas = canvas.filter(ImageFilter.GaussianBlur(FILLER_BLUR))
    canvas.paste(image, at)
    mask.paste(0, (*at, at[0] + w, at[1] + h))
    return canvas, mask
