"""Model list, library scan, download plans and the loader's checks."""
from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

from app.model import library, loader
from app.model.config import load_model_config
from app.model.downloader import RepoFile
from app.model.quant import recommend_quant
from app.utils.errors import UserFacingError

CONFIG = load_model_config()


def add_components(root, width=4096):
    for path in ("vae/model.safetensors", "scheduler/scheduler_config.json",
                 "tokenizer/tokenizer.json"):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(b"x")
    (root / "transformer").mkdir()
    (root / "transformer" / "config.json").write_text(json.dumps(
        {"num_attention_heads": 32, "attention_head_dim": width // 32}))


def add_style(path, width):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({
        "diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight":
            torch.zeros(1, width),
        "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight":
            torch.zeros(3, 1)}, str(path))


# -- config ------------------------------------------------------------------

def test_config_has_both_variants():
    assert CONFIG.variant("fast").distilled
    assert not CONFIG.variant("base").distilled
    assert CONFIG.trigger_word == "pstsigil"


@pytest.mark.parametrize("text", ["{nope", "{}", '{"MODEL_REPO_ID": ""}'])
def test_broken_config_says_which_file(tmp_path, text):
    path = tmp_path / "model.json"
    path.write_text(text)
    with pytest.raises(ValueError, match="model.json"):
        load_model_config(path)


# -- size advice -------------------------------------------------------------

@pytest.mark.parametrize("vram, expected", [
    (4, None), (5.99, "Q2_K"), (7.99, "Q3_K_M"), (9.99, "Q4_K_M"),
    (15.99, "Q6_K"), (23.99, "Q8_0")])
def test_recommended_size(vram, expected):
    best = recommend_quant(CONFIG.variant("fast").options, vram)
    assert (best.id if best else None) == expected


# -- library -----------------------------------------------------------------

def test_empty_and_missing_folders(tmp_path):
    lib = library.scan([tmp_path, tmp_path / "gone"], CONFIG)
    assert not lib.ready and lib.models == [] and lib.styles == []


def test_parts_can_be_spread_over_folders(tmp_path):
    comfy, mine = tmp_path / "comfy", tmp_path / "mine"
    (comfy / "diffusion_models").mkdir(parents=True)
    (comfy / "diffusion_models" / "flux-2-klein-9b-Q4_K_M.gguf").write_bytes(b"x")
    (comfy / "text_encoders").mkdir()
    (comfy / "text_encoders" / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"x")
    add_components(mine / "base")
    add_style(mine / "loras" / "mine.safetensors", 4096)
    lib = library.scan([mine, comfy], CONFIG)
    assert lib.ready
    assert (lib.models[0].variant, lib.models[0].quant) == ("fast", "Q4_K_M")
    assert lib.training_model() is None
    assert lib.styles[0].name == "mine" and lib.styles[0].fits


def test_unfinished_and_other_files_are_ignored(tmp_path):
    (tmp_path / "flux-2-klein-9b-Q4_K_M.gguf.part").write_bytes(b"x")
    (tmp_path / "some-other-model.gguf").write_bytes(b"x")
    (tmp_path / "broken.safetensors").write_bytes(b"not a real file")
    add_components(tmp_path / "small", width=3072)      # Klein 4B
    lib = library.scan([tmp_path], CONFIG)
    assert not lib.models and not lib.styles and lib.components is None


def test_4b_style_is_listed_but_doesnt_fit(tmp_path):
    add_style(tmp_path / "old.safetensors", 3072)
    lib = library.scan([tmp_path], CONFIG)
    assert [s.fits for s in lib.styles] == [False]
    with pytest.raises(UserFacingError, match="different model"):
        loader.set_style(FakePipe(), lib.styles[0])


def test_trained_style_brings_its_name_and_trigger(tmp_path):
    add_style(tmp_path / "swamp.safetensors", 4096)
    (tmp_path / "swamp.json").write_text(json.dumps(
        {"name": "Swamp", "trigger_word": "swampy"}))
    style = library.scan([tmp_path], CONFIG).styles[0]
    assert (style.name, style.trigger) == ("Swamp", "swampy")


def test_plan_only_has_missing_parts(tmp_path, monkeypatch):
    listing = {CONFIG.variant("fast").repo_id: ["flux-2-klein-9b-Q4_K_M.gguf"],
               CONFIG.text_encoder_repo_id: [CONFIG.text_encoder_file],
               CONFIG.base_repo_id: ["vae/a.safetensors", "README.md",
                                     "transformer/config.json",
                                     "transformer/big.safetensors"]}
    monkeypatch.setattr(library, "list_files", lambda repo, _t: {
        n: RepoFile(n, 10) for n in listing[repo]})
    fast = CONFIG.variant("fast")
    option = next(o for o in fast.options if o.id == "Q4_K_M")
    plan = library.plan_model(CONFIG, fast, option, library.Library())
    files = [f.path for job in plan.jobs for f in job.files]
    assert "README.md" not in files and "transformer/big.safetensors" not in files
    assert plan.total_bytes == 40
    have = library.Library([library.BaseModel(tmp_path, "fast", "Q4_K_M", 1)],
                           [], tmp_path, tmp_path)
    assert library.plan_model(CONFIG, fast, option, have).jobs == []


def test_plan_explains_a_file_that_is_gone(monkeypatch):
    monkeypatch.setattr(library, "list_files", lambda *_a: {})
    with pytest.raises(UserFacingError, match="File not found"):
        library.plan_style(CONFIG)


# -- loader ------------------------------------------------------------------

class FakePipe:
    def __init__(self, works=True):
        self.adapters, self.works, self.weights = {}, works, None

    def get_list_adapters(self):
        return self.adapters

    def load_lora_weights(self, path, adapter_name):
        if self.works:
            self.adapters = {"transformer": [adapter_name]}

    def unload_lora_weights(self):
        self.adapters = {}

    def set_adapters(self, _names, weights):
        self.weights = weights


def style(tmp_path, fits=True):
    return library.Style(tmp_path / "s.safetensors", "S", "", 1, fits)


def test_style_goes_on_and_off(tmp_path):
    pipe = FakePipe()
    loader.set_style(pipe, style(tmp_path), .7)
    assert pipe.adapters and pipe.weights == [.7]
    loader.set_style(pipe, None)
    assert not pipe.adapters


def test_style_that_does_nothing_is_an_error(tmp_path):
    """The old loader never put the style on and nobody noticed."""
    with pytest.raises(UserFacingError, match="no effect"):
        loader.set_style(FakePipe(works=False), style(tmp_path))


@pytest.mark.parametrize("vram, cuda, ok", [
    (16, True, True), (8, True, True), (4, True, False), (6, True, False),
    (16, False, False)])
def test_card_check(tmp_path, vram, cuda, ok):
    model = library.BaseModel(tmp_path / "m.gguf", "fast", "Q4_K_M",
                              int(5.67e9))
    if ok:
        loader.check_can_run(model, vram, cuda)
    else:
        with pytest.raises(UserFacingError):
            loader.check_can_run(model, vram, cuda)


def test_text_encoder_names():
    from app.model.text_encoder import map_name

    assert map_name("blk.3.attn_q.weight", 28) == \
        "model.layers.3.self_attn.q_proj.weight"
    assert map_name("blk.30.attn_q.weight", 28) is None
    assert map_name("output.weight", 28) is None
