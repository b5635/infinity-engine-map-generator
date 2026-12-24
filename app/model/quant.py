"""Pick a sensible model size for a graphics card."""
from __future__ import annotations

from collections.abc import Iterable

from .config import QuantOption


def recommend_quant(options: Iterable[QuantOption],
                    vram_gb: float) -> QuantOption | None:
    """Biggest option that fits comfortably, else the biggest that fits at
    all, else None (the card is too small)."""
    # Cards report slightly less than their label: a 16 GB card shows 15.99.
    vram = vram_gb + 0.5
    options = list(options)
    for limit in ("rec_vram_gb", "min_vram_gb"):
        fitting = [o for o in options if getattr(o, limit) <= vram]
        if fitting:
            return max(fitting, key=lambda o: o.download_gb)
    return None
