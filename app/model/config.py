"""Reads ``config/model.json``: which models the app offers and from where.

This is the only place that reads that file, so swapping a model never needs
a code change.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..utils.paths import model_config_path


@dataclass(frozen=True)
class QuantOption:
    """One size of a model. Smaller files need less video memory."""
    id: str
    file: str
    download_gb: float
    min_vram_gb: int
    rec_vram_gb: int
    quality: str


@dataclass(frozen=True)
class Variant:
    """A base model, such as Klein 9B Fast."""
    id: str
    name: str
    repo_id: str
    summary: str
    distilled: bool
    steps: int
    guidance_scale: float
    options: tuple[QuantOption, ...]


@dataclass
class ModelConfig:
    repo_id: str
    revision: str | None
    display_name: str
    adapter_file: str
    adapter_gb: float
    trigger_word: str
    pipeline_class: str
    base_repo_id: str
    official_base_repo_id: str      # gated original, shown as a link only
    component_paths: list[str]
    text_encoder_repo_id: str
    text_encoder_file: str
    text_encoder_gb: float
    variants: list[Variant]
    license: dict = field(default_factory=dict)

    @property
    def license_name(self) -> str:
        return str(self.license.get("name", "Unknown license"))

    @property
    def license_url(self) -> str:
        return str(self.license.get("url", ""))

    def variant(self, variant_id: str) -> Variant | None:
        return next((v for v in self.variants if v.id == variant_id), None)


def load_model_config(path: Path | None = None) -> ModelConfig:
    """Raises ValueError with a readable message if the file is unusable."""
    path = path or model_config_path()
    if not path.exists():
        raise ValueError(f"The model settings file is missing: {path}\n"
                         "Restore the config folder and start the app again.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        encoder = data["text_encoder"]
        repo_id = str(data["MODEL_REPO_ID"]).strip()
        variants = [
            Variant(id=v["id"], name=v["name"], repo_id=v["repo_id"],
                    summary=v.get("summary", ""),
                    distilled=bool(v.get("distilled")),
                    steps=int(v["steps"]),
                    guidance_scale=float(v["guidance_scale"]),
                    options=tuple(QuantOption(**o) for o in v["options"]))
            for v in data["variants"]]
        if not repo_id or not variants:
            raise KeyError("MODEL_REPO_ID or variants")
        return ModelConfig(
            repo_id=repo_id, revision=data.get("MODEL_REVISION"),
            display_name=str(data.get("display_name", repo_id)),
            adapter_file=str(data["adapter_file"]),
            adapter_gb=float(data.get("adapter_gb", 0.2)),
            trigger_word=str(data.get("trigger_word") or ""),
            pipeline_class=str(data["pipeline_class"]),
            base_repo_id=str(data["base_repo_id"]),
            official_base_repo_id=str(
                data.get("official_base_repo_id", "") or ""),
            component_paths=list(data["component_paths"]),
            text_encoder_repo_id=encoder["repo_id"],
            text_encoder_file=encoder["file"],
            text_encoder_gb=float(encoder["download_gb"]),
            variants=variants, license=dict(data.get("license", {})))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path} is missing something the app needs: "
                         f"{exc}") from exc
