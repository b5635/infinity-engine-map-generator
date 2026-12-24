"""Settings, prompts, metadata and the engine with a stand-in pipeline."""
from __future__ import annotations

import contextlib

import numpy as np
import pytest
import torch
from diffusers import Flux2KleinInpaintPipeline  # noqa: F401  before torch is patched
from PIL import Image

from app.generation import engine as mod
from app.generation.engine import GenerationCancelled, GenerationEngine
from app.generation.metadata import read_metadata, save_image_with_metadata
from app.generation.prompts import VIEW, compose
from app.generation.settings import GenerationSettings
from app.model.library import BaseModel
from app.utils.errors import UserFacingError


class FakePipe:
    """Records its calls and paints a flat picture."""

    def __init__(self, **parts):
        self.text_encoder = "encoder"
        self.components = {}
        self.calls, self.encoded = [], []

    def encode_prompt(self, prompt, device):
        assert self.text_encoder == "encoder"
        self.encoded.append(prompt)
        return (prompt,)

    def set_progress_bar_config(self, **_k):
        pass

    def __call__(self, *, width, height, num_inference_steps,
                 callback_on_step_end, **kwargs):
        assert self.text_encoder is None
        self.calls.append(kwargs | {"size": (width, height)})
        for step in range(num_inference_steps):
            callback_on_step_end(self, step, 0, {})
        image = Image.new("RGB", (width, height), (200, 40, 40))
        return type("Out", (), {"images": [image]})


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "Generator", lambda _d: type(
        "G", (), {"manual_seed": lambda self, seed: seed})())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def make(distilled=True):
        return GenerationEngine(FakePipe(), BaseModel(
            tmp_path / "m.gguf", "fast", "Q4_K_M", 1), distilled)
    return make


# -- settings and prompts ----------------------------------------------------

def test_settings_are_pulled_into_range():
    s = GenerationSettings(width=1030, height=99999, steps=0, num_images=99,
                           guidance_scale=99, seed=-7).normalize()
    assert (s.width, s.height, s.steps) == (1024, 1536, 1)
    assert (s.num_images, s.guidance_scale, s.seed) == (4, 10, -1)


def test_compose_matches_the_training_captions():
    assert compose("  a muddy\n square. ", "pstsigil", "", "brown palette") == \
        f"pstsigil, {VIEW}, a muddy square, painted shadows, brown palette"


@pytest.mark.parametrize("old", ["pst-sigil, a well", "pstsigil, a well",
                                 f"pstsigil, {VIEW}, a well"])
def test_compose_doesnt_double_the_trigger(old):
    assert compose(old, "pstsigil") == \
        f"pstsigil, {VIEW}, a well, painted shadows"


def test_metadata_travels_with_the_picture(tmp_path):
    path, sidecar = save_image_with_metadata(
        Image.new("RGB", (8, 8)), tmp_path / "a.png",
        {"prompt": "x", "seed": 5})
    assert read_metadata(path)["seed"] == 5
    sidecar.unlink()
    assert read_metadata(path)["seed"] == "5"


# -- engine ------------------------------------------------------------------

def test_each_picture_gets_its_own_seed(engine):
    eng, events, items = engine(), [], []
    eng.generate(GenerationSettings(prompt="a", seed=7, num_images=2, steps=3),
                 lambda *e: events.append(e), on_image=items.append)
    assert [i.seed_used for i in items] == [7, 8]
    steps = [e[:2] for e in events if e[1]]
    assert steps[0] == (0, 6) and steps[-1] == (6, 6)
    assert steps == sorted(steps)


def test_prompt_is_only_read_once(engine):
    eng = engine()
    for _ in range(2):
        eng.generate(GenerationSettings(prompt="a", steps=1))
    assert eng.pipeline.encoded == ["a"]


def test_fast_model_never_gets_a_negative_prompt(engine):
    for distilled in (True, False):
        eng = engine(distilled)
        eng.generate(GenerationSettings(prompt="a", negative_prompt="b",
                                        guidance_scale=4, steps=1))
        assert ("negative_prompt_embeds" in eng.pipeline.calls[0]) != distilled


def test_layout_and_its_legend_reach_the_model(engine):
    eng = engine()
    eng.generate(GenerationSettings(prompt="a", width=512, height=512, steps=1),
                 layout=Image.new("RGB", (100, 100)), layout_note="tan is dirt")
    assert eng.pipeline.calls[0]["image"].size == (512, 512)
    assert eng.pipeline.encoded == ["a. tan is dirt"]


def test_stop_keeps_finished_pictures_and_frees_the_engine(engine):
    eng, items = engine(), []

    def got(item):
        items.append(item)
        eng.request_cancel()
    settings = GenerationSettings(prompt="a", num_images=3, steps=2)
    with pytest.raises(GenerationCancelled):
        eng.generate(settings, on_image=got)
    assert len(items) == 1
    assert len(eng.generate(settings)) == 3


def test_empty_prompt_and_errors_are_readable(engine):
    eng = engine()
    with pytest.raises(UserFacingError, match="empty"):
        eng.generate(GenerationSettings())
    eng.pipeline.encode_prompt = lambda *_a, **_k: (_ for _ in ()).throw(
        torch.cuda.OutOfMemoryError("CUDA out of memory"))
    with pytest.raises(UserFacingError, match="graphics memory"):
        eng.generate(GenerationSettings(prompt="new"))


# -- repainting --------------------------------------------------------------

@pytest.fixture
def repaint_engine(engine, monkeypatch):
    import diffusers

    pipes = []

    class Inpaint(FakePipe):
        def __init__(self, **parts):
            super().__init__()
            self.text_encoder = None
            pipes.append(self)
    monkeypatch.setattr(diffusers, "Flux2KleinInpaintPipeline", Inpaint)
    return engine(), pipes


def test_repaint_leaves_the_rest_alone(repaint_engine):
    eng, _pipes = repaint_engine
    image = Image.new("RGB", (1024, 768), (10, 20, 30))
    mask = Image.new("L", image.size)
    mask.paste(255, (400, 300, 600, 500))
    out = np.asarray(eng.repaint(image, mask, GenerationSettings(
        prompt="a", steps=1)).image)
    assert (out[400, 500] == (200, 40, 40)).all()
    assert (out[:250] == (10, 20, 30)).all()
    assert (out[:, 700:] == (10, 20, 30)).all()


@pytest.mark.parametrize("side, box", [
    ("left", (512, 0)), ("right", (0, 0)), ("top", (0, 512)),
    ("bottom", (0, 0))])
def test_extend_paints_only_the_new_part(repaint_engine, side, box):
    eng, pipes = repaint_engine
    image = Image.new("RGB", (1600, 1200), (10, 20, 30))
    out = eng.extend(image, side, 512, GenerationSettings(
        prompt="a", steps=1)).image
    grown = (2112, 1200) if side in ("left", "right") else (1600, 1712)
    assert out.size == grown
    x, y = box[0] + 800, box[1] + 600
    assert out.getpixel((x, y)) == (10, 20, 30)
    corner = {"left": (5, 5), "top": (5, 5)}.get(
        side, (grown[0] - 5, grown[1] - 5))
    assert out.getpixel(corner) == (200, 40, 40)
    assert all(c["size"][0] <= mod.WINDOW and c["size"][1] <= mod.WINDOW
               for c in pipes[0].calls)


def test_model_only_sees_what_is_near():
    """Seeing the whole picture made it paint copies of it."""
    class Pipe:
        def prepare_image_latents(self):
            cells = torch.arange(64 * 64)[None, :, None]
            return cells, cells

    pipe, mask = Pipe(), Image.new("L", (1024, 1024))
    mask.paste(255, (512, 0, 1024, 1024))
    mod._look_nearby(pipe, mask)
    latents, ids = pipe.prepare_image_latents()
    columns = latents.ravel() % 64
    assert len(columns) == 64 * mod.NEAR // 16 == ids.shape[1]
    assert (columns.min(), columns.max()) == (32 - mod.NEAR // 16, 31)


def test_next_piece_doesnt_see_the_cut_off_strip(repaint_engine):
    """The model copies what it sees, which left a hard line."""
    eng, pipes = repaint_engine
    out = eng.extend(Image.new("RGB", (1536, 768), (10, 20, 30)), "bottom",
                     512, GenerationSettings(prompt="a", steps=1)).image
    first, second = pipes[0].calls
    assert second["image"].getpixel((512 - mod.SEAM - 20, 900)) == (200, 40, 40)
    assert second["image"].getpixel((500, 900)) == (10, 20, 30)
    assert second["mask_image"].getpixel((500, 900)) == 255
    assert out.getpixel((1000, 1200)) == (200, 40, 40)


@pytest.mark.parametrize("size, bbox", [
    ((1024, 768), (0, 0, 10, 10)), ((3000, 2000), (0, 0, 3000, 2000)),
    ((2112, 1200), (1600, 0, 2112, 1200)), ((700, 530), (600, 0, 700, 530))])
def test_windows_cover_everything_marked(size, bbox):
    covered = np.zeros(size[::-1], bool)
    for x0, y0, x1, y1 in mod.plan_windows(size, bbox):
        assert 0 <= x0 and 0 <= y0 and x1 <= size[0] and y1 <= size[1]
        assert (x1 - x0) % 16 == 0 and (y1 - y0) % 16 == 0
        covered[y0:y1, x0:x1] = True
    assert covered[bbox[1]:bbox[3], bbox[0]:bbox[2]].all()


def test_nothing_marked_is_explained(repaint_engine):
    eng, _pipes = repaint_engine
    with pytest.raises(UserFacingError, match="Nothing marked"):
        eng.repaint(Image.new("RGB", (512, 512)), Image.new("L", (512, 512)),
                    GenerationSettings(prompt="a"))
