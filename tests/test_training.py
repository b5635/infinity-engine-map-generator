"""Training sets and the training process around the model."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from app.training import dataset as ds
from app.training import train
from app.utils.errors import UserFacingError


def noise(width, height, seed=0):
    small = np.random.default_rng(seed).integers(
        40, 220, (height // 16, width // 16, 3), np.uint8)
    return Image.fromarray(small).resize((width, height))


def source(image, text="a swamp"):
    return ds.Source("pic", text, lambda: image)


def test_tiles_cover_the_picture_and_skip_black():
    tiles, skipped = ds.cut(noise(2560, 1920), 1024)
    assert len(tiles) == 6 and skipped == 0
    assert {t.size for t in tiles} == {(1024, 1024)}
    half = noise(2048, 1024)
    half.paste((0, 0, 0), (0, 0, 1024, 1024))
    tiles, skipped = ds.cut(half, 1024)
    assert tiles and skipped
    assert ds.cut(noise(400, 400), 1024) == ([], 1)


def test_build_writes_pairs_and_can_be_read_back(tmp_path):
    info = ds.build(tmp_path / "set", "Swamp", "swampy", "green palette",
                    [source(noise(3400, 2600))])
    pairs = ds.read_tiles(tmp_path / "set")
    assert info.tiles == len(pairs) >= ds.MIN_TILES
    assert pairs[0][1].startswith("swampy, isometric") and \
        pairs[0][1].endswith("a swamp, painted shadows, green palette")
    pairs[0][0].unlink()                        # thrown out by hand
    assert ds.load_info(tmp_path / "set").tiles == info.tiles - 1


def test_build_explains_what_is_wrong(tmp_path):
    big = [source(noise(2560, 1920))]
    with pytest.raises(UserFacingError, match="trigger"):
        ds.build(tmp_path / "a", "x", "two words", "", big)
    with pytest.raises(UserFacingError, match="Not enough"):
        ds.build(tmp_path / "b", "x", "word", "", [source(noise(600, 600))])
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "thesis.docx").touch()
    with pytest.raises(UserFacingError, match="already in use"):
        ds.build(tmp_path / "c", "x", "word", "", big)
    assert (tmp_path / "c" / "thesis.docx").exists()


def test_unreadable_pictures_are_skipped(tmp_path):
    def broken():
        raise OSError("damaged")
    info = ds.build(tmp_path / "s", "x", "word", "", [
        ds.Source("bad", "", broken), source(noise(3400, 2600))])
    assert info.skipped == 1 and info.tiles


def job(tmp_path):
    (tmp_path / "set").mkdir(exist_ok=True)
    return train.TrainJob("x", "word", str(tmp_path / "set"),
                          str(tmp_path / "x.safetensors"), "none", "none",
                          "none", str(tmp_path / "work"))


def test_process_reports_errors_as_json(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "app.training.train", str(job(tmp_path).save())],
        capture_output=True, text=True, timeout=60)
    last = json.loads(result.stdout.splitlines()[-1])
    assert result.returncode == 1
    assert last["error"][0] == "The training set is empty"


def test_progress_and_errors_reach_the_app(tmp_path, monkeypatch):
    from app.workers import training as worker

    class FakeTask:
        class item:
            events = []
            emit = events.append

    monkeypatch.setattr(worker, "logs_dir", lambda: tmp_path)
    with pytest.raises(UserFacingError, match="empty"):
        worker.run_training(job(tmp_path), FakeTask)
    assert "error" in FakeTask.item.events[-1]


def test_steps_done(tmp_path):
    out = tmp_path / "x.safetensors"
    assert train.steps_done(out) == 0
    out.touch()
    out.with_suffix(".json").write_text('{"steps": 250}')
    assert train.steps_done(out) == 250


def test_targets_match_the_layers_sigil_was_trained_on():
    import re

    hit = [n for n in (
        "transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.to_out.0",
        "transformer_blocks.0.attn.to_out", "transformer_blocks.0.ff.linear_in",
        "single_transformer_blocks.3.attn.to_out", "x_embedder",
        "norm_out.linear") if re.fullmatch(train.TARGETS, n)]
    assert hit == ["transformer_blocks.0.attn.to_q",
                   "transformer_blocks.0.attn.to_out.0",
                   "transformer_blocks.0.ff.linear_in",
                   "single_transformer_blocks.3.attn.to_out"]
