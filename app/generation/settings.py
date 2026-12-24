"""Everything the user can set for one generation."""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, fields

from ..utils.paths import defaults_config_path

# Means "pick a new seed every time".
RANDOM_SEED = -1
MAX_SEED = 2 ** 31 - 1


def load_generation_defaults() -> dict:
    try:
        return json.loads(defaults_config_path().read_text(
            encoding="utf-8")).get("generation", {})
    except (OSError, ValueError):
        return {}


@dataclass
class GenerationSettings:
    prompt: str = ""            # what the model gets
    description: str = ""       # what the user typed
    light: str = ""
    palette: str = ""
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    seed: int = RANDOM_SEED
    steps: int = 4
    guidance_scale: float = 1.0
    num_images: int = 1

    def normalize(self) -> "GenerationSettings":
        """Pull every value into the range the model accepts, in place."""
        limits = load_generation_defaults()

        def clamp(value, key, fallback):
            low, high = limits.get(key, fallback)
            return max(low, min(high, value))

        self.prompt = self.prompt.strip()
        self.negative_prompt = self.negative_prompt.strip()
        # The model works in blocks of 16 pixels.
        self.width = int(clamp(self.width, "size_range", [512, 1536])) // 16 * 16
        self.height = int(clamp(self.height, "size_range", [512, 1536])) // 16 * 16
        self.steps = int(clamp(self.steps, "steps_range", [1, 50]))
        self.guidance_scale = float(clamp(
            self.guidance_scale, "guidance_range", [1.0, 10.0]))
        self.num_images = int(clamp(self.num_images, "num_images_range", [1, 4]))
        self.seed = max(RANDOM_SEED, min(MAX_SEED, int(self.seed)))
        return self

    def resolve_seed(self) -> int:
        return self.seed if self.seed >= 0 else random.randint(0, MAX_SEED)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "GenerationSettings":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})
