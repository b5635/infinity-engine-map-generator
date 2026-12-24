"""Guesses a walk map from a picture.

A small network that learned from the search maps of the original games (see
research/walk_guess). It gives a starting point to fix by hand, not a finished
walk map. Runs on the processor in about a second.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import nn

from ..utils.paths import project_root
from .grid import grid_size

CELL_PX = 4          # the network sees every cell as 4x4 pixels
STRIDE = 32
WEIGHTS = project_root() / "assets" / "walk_guess.safetensors"


def _block(inp: int, out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, out, 3, stride, 1, bias=False), nn.BatchNorm2d(out),
        nn.SiLU(), nn.Conv2d(out, out, 3, 1, 1, bias=False),
        nn.BatchNorm2d(out), nn.SiLU())


class WalkNet(nn.Module):
    """U-Net that stops at one value per walk map cell."""

    def __init__(self, sizes=(24, 48, 96, 128, 160, 160)):
        super().__init__()
        self.down = nn.ModuleList(
            _block(a, b, 1 if i == 0 else 2)
            for i, (a, b) in enumerate(zip((3, *sizes), sizes)))
        self.up = nn.ModuleList(
            _block(sizes[i + 1] + sizes[i], sizes[i])
            for i in range(len(sizes) - 2, 1, -1))
        self.out = nn.Conv2d(sizes[2], 1, 1)

    def forward(self, x):
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
        for block, skip in zip(self.up, skips[-2:1:-1]):
            x = block(torch.cat(
                [nn.functional.interpolate(x, scale_factor=2), skip], 1))
        return self.out(x)[:, 0]


def to_input(image: Image.Image) -> np.ndarray:
    """uint8 picture with 4x4 pixels per cell."""
    rows, cols = grid_size(*image.size)
    return np.asarray(image.convert("RGB").resize(
        (cols * CELL_PX, rows * CELL_PX), Image.Resampling.BOX))


def guess_walkable(image: Image.Image) -> np.ndarray:
    """0 for blocked and 1 for walkable, one value per cell."""
    from safetensors.torch import load_file

    net = WalkNet()
    net.load_state_dict({k: v.float() if v.is_floating_point() else v
                         for k, v in load_file(str(WEIGHTS)).items()})
    net.eval()
    small = torch.from_numpy(to_input(image).copy())
    rows, cols = small.shape[0] // CELL_PX, small.shape[1] // CELL_PX
    x = small.permute(2, 0, 1)[None].float() / 255
    pad_w, pad_h = (-x.shape[3]) % STRIDE, (-x.shape[2]) % STRIDE
    x = nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    with torch.inference_mode():
        guess = net(x) + net(x.flip(3)).flip(2)
    return (guess[0, :rows, :cols] > 0).numpy().astype(np.uint8)
