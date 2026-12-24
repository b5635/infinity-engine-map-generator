"""The real model on a real card. Run with: pytest -m gpu

Uses the models in the app's own folders and never downloads anything. Set
IMMG_TEST_MODELS to look in more folders (separated by ;).
"""
from __future__ import annotations

import os

import numpy as np
import pytest
from PIL import Image

from app.model import library, loader
from app.model.config import load_model_config
from app.utils.paths import default_model_dir

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def engine():
    import torch

    from app.generation.engine import GenerationEngine

    if not torch.cuda.is_available():
        pytest.skip("no NVIDIA card")
    config = load_model_config()
    folders = [default_model_dir()] + [
        library.Path(p) for p in os.environ.get("IMMG_TEST_MODELS", "").split(";")
        if p]
    lib = library.scan(folders, config)
    style = next((s for s in lib.styles if s.fits), None)
    if not lib.ready or style is None:
        pytest.skip("no complete model and style in " + str(folders))
    model = lib.models[0]
    distilled = config.variant(model.variant).distilled
    vram = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    pipe, keep = loader.load_pipeline(model, lib, distilled, vram,
                                      lambda _t: None)
    engine = GenerationEngine(pipe, model, distilled, keep)
    engine.test_style = style
    return engine


def settings(engine):
    from app.generation.settings import GenerationSettings

    return GenerationSettings(
        prompt="pstsigil, isometric view, a dirt square with timber houses",
        width=512, height=512, steps=4 if engine.distilled else 10,
        guidance_scale=1.0 if engine.distilled else 4.0, seed=3)


def test_style_changes_the_picture(engine):
    """The first version loaded the style but never applied it."""
    engine.set_style(None, 1.0)
    plain = np.asarray(engine.generate(settings(engine))[0].image, float)
    assert plain.std() > 10
    engine.set_style(engine.test_style, 1.0)
    styled = np.asarray(engine.generate(settings(engine))[0].image, float)
    again = np.asarray(engine.generate(settings(engine))[0].image, float)
    assert abs(styled - plain).mean() > 5
    assert abs(styled - again).mean() < 1       # same seed, same picture


def test_layout_is_followed(engine):
    """Water painted at the top ends up at the top, and the other way round."""
    from app.layout.plan import GROUND, WATER, Layout

    engine.set_style(engine.test_style, 1.0)
    wanted = settings(engine)
    wanted.prompt = "pstsigil, isometric view, a dirt shore at a teal lake"
    for water in (0, 1):
        plan = Layout(512, 512, GROUND)
        plan.rectangle((0, 256 * water), (512, 256 + 256 * water), WATER)
        picture = np.asarray(engine.generate(
            wanted, layout=plan.to_image(),
            layout_note=plan.note())[0].image, float)
        blue = picture[..., 2] - picture[..., 0]
        halves = blue[:220].mean(), blue[290:].mean()
        assert halves[water] > halves[1 - water] + 15, halves


def test_repaint_only_touches_the_spot(engine):
    image = Image.new("RGB", (640, 640), (90, 70, 50))
    mask = Image.new("L", image.size)
    mask.paste(255, (260, 260, 380, 380))
    out = np.asarray(engine.repaint(image, mask, settings(engine)).image)
    assert (out[:150] == (90, 70, 50)).all()
    assert (out[260:380, 260:380] != (90, 70, 50)).any()
