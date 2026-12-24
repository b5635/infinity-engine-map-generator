"""What's on disk: models, styles and the shared parts they need.

There is no install marker. The library looks at the files themselves, so
anything copied in by hand, or already downloaded for ComfyUI, just shows up.
Unfinished downloads end in ``.part`` and are ignored.
"""
from __future__ import annotations

import json
import logging
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

from .config import ModelConfig, QuantOption, Variant
from .downloader import RepoFile, RepoJob, friendly_error, list_files

log = logging.getLogger("immg.model.library")

MAX_DEPTH = 4
MAX_ADAPTER_BYTES = 3 * 1024 ** 3
KLEIN_9B_WIDTH = 4096     # hidden size; the 4B model uses 3072
SKIP_DIRS = {".cache", ".git", ".venv", "__pycache__", "node_modules",
             "checkpoints"}


@dataclass(frozen=True)
class BaseModel:
    path: Path
    variant: str          # Variant.id
    quant: str
    size: int

    @property
    def key(self) -> str:
        return str(self.path)


@dataclass(frozen=True)
class Style:
    """A LoRA adapter: the Sigil one, or one you trained."""
    path: Path
    name: str
    trigger: str
    size: int
    fits: bool            # made for Klein 9B

    @property
    def key(self) -> str:
        return str(self.path)


@dataclass
class Library:
    models: list[BaseModel] = field(default_factory=list)
    styles: list[Style] = field(default_factory=list)
    text_encoder: Path | None = None      # the .gguf file
    components: Path | None = None        # folder with vae/, tokenizer/, ...

    @property
    def ready(self) -> bool:
        return bool(self.models and self.text_encoder and self.components)

    def find_model(self, key: str) -> BaseModel | None:
        return next((m for m in self.models if m.key == key), None)

    def find_style(self, key: str) -> Style | None:
        return next((s for s in self.styles if s.key == key), None)

    def installed(self, variant: str, quant: str) -> BaseModel | None:
        return next((m for m in self.models
                     if (m.variant, m.quant) == (variant, quant)), None)

    def training_model(self) -> BaseModel | None:
        """Training needs the Base model; the bigger file is the better one."""
        return max((m for m in self.models if m.variant == "base"),
                   key=lambda m: m.size, default=None)


def _walk(root: Path):
    """Files below root, a few folders deep, skipping caches."""
    base = len(root.parts)
    for folder, dirs, files in os.walk(root):
        here = Path(folder)
        dirs[:] = [] if len(here.parts) - base >= MAX_DEPTH else \
            sorted(d for d in dirs if d.lower() not in SKIP_DIRS)
        for name in sorted(files):
            yield here / name


def _adapter_info(path: Path) -> tuple[bool, bool, dict]:
    """(is a FLUX.2 LoRA, fits Klein 9B, metadata), from the header only."""
    try:
        with path.open("rb") as fh:
            size = struct.unpack("<Q", fh.read(8))[0]
            if size > 50_000_000:
                return False, False, {}
            header = json.loads(fh.read(size))
    except (OSError, ValueError, struct.error):
        return False, False, {}
    meta = header.pop("__metadata__", {}) or {}
    is_lora = any("lora_" in k or ".lora" in k for k in header)
    is_flux = any("double_blocks" in k or "single_transformer_blocks" in k
                  for k in header)
    # Every FLUX.2 block reads the hidden size, so it shows up as the input
    # width of the first-block attention weights.
    widths = {max(v["shape"]) for k, v in header.items()
              if ("double_blocks.0.img_attn.qkv" in k
                  or "transformer_blocks.0.attn.to_q" in k)
              and ("lora_A" in k or "lora_down" in k)}
    return is_lora and is_flux, KLEIN_9B_WIDTH in widths, meta


def _style(path: Path, config: ModelConfig) -> Style | None:
    is_lora, fits, _meta = _adapter_info(path)
    if not is_lora:
        return None
    name, trigger = path.stem.replace("_", " "), ""
    if path.name == config.adapter_file:
        name, trigger = config.display_name, config.trigger_word
    info = path.with_suffix(".json")
    if info.is_file():
        try:
            saved = json.loads(info.read_text(encoding="utf-8"))
            name = str(saved.get("name") or name)
            trigger = str(saved.get("trigger_word") or trigger)
        except (OSError, ValueError, AttributeError):
            log.warning("Could not read %s", info)
    return Style(path, name, trigger, path.stat().st_size, fits)


def scan(folders: list[Path], config: ModelConfig) -> Library:
    """Look through the model folder and any extra folders the user added.
    Earlier folders win when the same file shows up twice."""
    lib = Library()
    by_file = {o.file.lower(): (v, o) for v in config.variants
               for o in v.options}
    encoder_re = re.compile(r"^qwen3-8b-.*\.gguf$", re.IGNORECASE)
    seen_styles: set[tuple[str, int]] = set()
    encoder_file: Path | None = None
    for root in folders:
        if not root.is_dir():
            continue
        for path in _walk(root):
            suffix = path.suffix.lower()
            try:
                if suffix == ".gguf":
                    hit = by_file.get(path.name.lower())
                    if hit and not lib.installed(hit[0].id, hit[1].id):
                        lib.models.append(BaseModel(
                            path, hit[0].id, hit[1].id, path.stat().st_size))
                    elif encoder_re.match(path.name) and encoder_file is None:
                        encoder_file = path
                elif suffix == ".safetensors":
                    size = path.stat().st_size
                    if size > MAX_ADAPTER_BYTES or \
                            (path.name.lower(), size) in seen_styles:
                        continue
                    style = _style(path, config)
                    if style is not None:
                        seen_styles.add((path.name.lower(), size))
                        lib.styles.append(style)
                elif path.name == "config.json" and lib.components is None \
                        and path.parent.name == "transformer":
                    parts = path.parent.parent
                    if _components_complete(parts):
                        lib.components = parts
            except OSError as exc:
                log.warning("Skipping %s: %s", path, exc)
    lib.text_encoder = encoder_file
    order = [v.id for v in config.variants]
    lib.models.sort(key=lambda m: (order.index(m.variant), -m.size))
    lib.styles.sort(key=lambda s: (not s.fits, s.name.lower()))
    return lib


def _components_complete(folder: Path) -> bool:
    """The small shared parts, and only from a 9B model."""
    try:
        config = json.loads((folder / "transformer" / "config.json")
                            .read_text(encoding="utf-8"))
        width = config["num_attention_heads"] * config["attention_head_dim"]
    except (OSError, ValueError, KeyError):
        return False
    return (width == KLEIN_9B_WIDTH
            and any((folder / "vae").glob("*.safetensors"))
            and (folder / "scheduler" / "scheduler_config.json").is_file()
            and (folder / "tokenizer" / "tokenizer.json").is_file())


# -- downloads ---------------------------------------------------------------

@dataclass
class DownloadPlan:
    title: str
    jobs: list[RepoJob]
    parts: list[tuple[str, int]]       # (what it is, bytes) for the confirm box

    @property
    def total_bytes(self) -> int:
        return sum(size for _name, size in self.parts)


def _pick(repo_id: str, name: str, token: str | None) -> RepoFile:
    file = list_files(repo_id, token).get(name)
    if file is None:
        raise friendly_error(FileNotFoundError(name), repo_id, name)
    return file


def plan_model(config: ModelConfig, variant: Variant, option: QuantOption,
               lib: Library, token: str | None = None) -> DownloadPlan:
    """Everything needed to use a model, minus what's already here.
    Does network calls, so run it in a worker."""
    plan = DownloadPlan(f"{variant.name} ({option.quality})", [], [])

    def add(label: str, repo: str, files: list[RepoFile], subdir: str) -> None:
        plan.jobs.append(RepoJob(repo, None, files, subdir))
        plan.parts.append((label, sum(f.size for f in files)))

    if lib.installed(variant.id, option.id) is None:
        add(plan.title, variant.repo_id,
            [_pick(variant.repo_id, option.file, token)], "")
    if lib.text_encoder is None:
        add("Text encoder (reads your prompt)", config.text_encoder_repo_id,
            [_pick(config.text_encoder_repo_id, config.text_encoder_file,
                   token)], "text_encoder")
    if lib.components is None:
        files = [f for path, f in list_files(config.base_repo_id, token).items()
                 if any(path.startswith(c) for c in config.component_paths)]
        if not any(f.path.startswith("vae/") for f in files):
            raise friendly_error(FileNotFoundError("vae"), config.base_repo_id,
                                 "The VAE")
        add("Shared parts", config.base_repo_id, files, "base")
    return plan


def plan_style(config: ModelConfig, token: str | None = None) -> DownloadPlan:
    file = _pick(config.repo_id, config.adapter_file, token)
    return DownloadPlan(
        config.display_name,
        [RepoJob(config.repo_id, config.revision, [file], "loras")],
        [(f"{config.display_name} style", file.size)])
