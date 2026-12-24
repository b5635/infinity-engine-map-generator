"""The walk map being edited: terrain grid, undo, original copy and clean-up.

One cell covers 16x12 pixels of art and holds a terrain value from 0 to 15,
the same numbers the game uses in ``<AREA>SR.BMP``.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

CELL_W, CELL_H = 16, 12


@dataclass(frozen=True)
class Terrain:
    value: int
    name: str
    walkable: bool
    color: tuple[int, int, int]   # palette colour used in the game's BMP
    help: str


# Values and meanings follow the BG2 search map table in IESDP. The other
# games use the same split between blocked and walkable.
TERRAINS = (
    Terrain(0, "Blocked", False, (0, 0, 0),
            "Nobody can walk, see or shoot through it. Use it for buildings."),
    Terrain(1, "Dirt / sand", True, (128, 0, 0), "Walkable, soft footsteps."),
    Terrain(2, "Wood", True, (0, 128, 0), "Walkable, wooden footsteps."),
    Terrain(3, "Creaky wood", True, (128, 128, 0), "Walkable, creaky boards."),
    Terrain(4, "Echoing stone", True, (0, 0, 128),
            "Walkable, for halls and crypts."),
    Terrain(5, "Grass", True, (128, 0, 128), "Walkable, grass footsteps."),
    Terrain(6, "Shallow water", True, (0, 128, 128),
            "Walkable, splashing footsteps."),
    Terrain(7, "Stone", True, (128, 128, 128), "Walkable, normal stone."),
    Terrain(8, "Low obstacle", False, (192, 192, 192),
            "Blocks walking, but you can see and shoot over it. "
            "Good for crates, fences and tables."),
    Terrain(9, "Creaky wood 2", True, (255, 0, 0), "Walkable, creaky boards."),
    Terrain(10, "Wall", False, (0, 255, 0), "Blocks walking and sight."),
    Terrain(11, "Water", True, (255, 255, 0), "Walkable water."),
    Terrain(12, "Deep water", False, (0, 0, 255),
            "Blocks walking, but you can see across it."),
    Terrain(13, "Roof", False, (255, 0, 255), "Blocks walking and sight."),
    Terrain(14, "Map exit", False, (0, 255, 255),
            "The edge strip that leads to the world map in BG and IWD."),
    Terrain(15, "Grass 2", True, (255, 255, 255), "Walkable, grass footsteps."),
)
WALKABLE = np.array([t.walkable for t in TERRAINS])


def grid_size(width: int, height: int) -> tuple[int, int]:
    """(rows, cols) needed to cover art of this size."""
    return -(-height // CELL_H), -(-width // CELL_W)


def label_regions(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Number each connected patch of True cells. Returns labels and sizes
    (sizes[0] belongs to patch 1). Cells touch by their sides only."""
    rows, cols = mask.shape
    labels = np.zeros((rows, cols), np.int32)
    todo = mask.tolist()
    sizes: list[int] = []
    for r0 in range(rows):
        for c0 in range(cols):
            if not todo[r0][c0]:
                continue
            current = len(sizes) + 1
            queue, count = deque([(r0, c0)]), 0
            todo[r0][c0] = False
            while queue:
                r, c = queue.popleft()
                labels[r, c] = current
                count += 1
                for y, x in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= y < rows and 0 <= x < cols and todo[y][x]:
                        todo[y][x] = False
                        queue.append((y, x))
            sizes.append(count)
    return labels, sizes


class WalkMap:
    UNDO_LIMIT = 100

    def __init__(self, grid: np.ndarray, original: np.ndarray | None = None):
        self.grid = np.array(grid, np.uint8)
        self.original = np.array(self.grid if original is None else original,
                                 np.uint8)
        self._undo: list[np.ndarray] = []
        self._redo: list[np.ndarray] = []
        self._before: np.ndarray | None = None
        self.dirty = False

    @classmethod
    def blank(cls, width: int, height: int, value: int = 1) -> "WalkMap":
        return cls(np.full(grid_size(width, height), value, np.uint8))

    @property
    def walkable(self) -> np.ndarray:
        return WALKABLE[self.grid]

    @property
    def changed(self) -> bool:
        return not np.array_equal(self.grid, self.original)

    # -- one stroke = one undo step ------------------------------------
    def begin(self) -> None:
        if self._before is None:
            self._before = self.grid.copy()

    def end(self) -> bool:
        before, self._before = self._before, None
        if before is None or np.array_equal(before, self.grid):
            return False
        self._undo.append(before)
        del self._undo[:-self.UNDO_LIMIT]
        self._redo.clear()
        self.dirty = True
        return True

    def _step(self, source: list, target: list) -> bool:
        self.end()   # a stroke still in progress counts as finished
        if not source:
            return False
        target.append(self.grid.copy())
        self.grid = source.pop()
        self.dirty = True
        return True

    def undo(self) -> bool:
        return self._step(self._undo, self._redo)

    def redo(self) -> bool:
        return self._step(self._redo, self._undo)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    # -- tools -----------------------------------------------------------
    def _stamp(self, row: int, col: int, size: int, value: int | None) -> None:
        """Round-ish brush. ``value`` None puts the original back."""
        rows, cols = self.grid.shape
        half = size // 2
        r0, r1 = max(0, row - half), min(rows, row - half + size)
        c0, c1 = max(0, col - half), min(cols, col - half + size)
        if r0 >= r1 or c0 >= c1:
            return
        ys, xs = np.ogrid[r0:r1, c0:c1]
        mid_r = row - half + (size - 1) / 2
        mid_c = col - half + (size - 1) / 2
        disc = (ys - mid_r) ** 2 + (xs - mid_c) ** 2 <= (size / 2) ** 2 + 0.25
        source = self.original[r0:r1, c0:c1] if value is None else value
        view = self.grid[r0:r1, c0:c1]
        view[:] = np.where(disc, source, view)

    def paint(self, start: tuple[int, int], stop: tuple[int, int],
              size: int, value: int | None) -> None:
        """Brush along a straight line, so fast mouse moves leave no gaps."""
        (r0, c0), (r1, c1) = start, stop
        steps = max(abs(r1 - r0), abs(c1 - c0), 1)
        for i in range(steps + 1):
            self._stamp(round(r0 + (r1 - r0) * i / steps),
                        round(c0 + (c1 - c0) * i / steps), size, value)

    def fill(self, row: int, col: int, value: int) -> bool:
        """Fill the connected patch of one terrain. One undo step."""
        rows, cols = self.grid.shape
        if not (0 <= row < rows and 0 <= col < cols) \
                or self.grid[row, col] == value:
            return False
        labels, _sizes = label_regions(self.grid == self.grid[row, col])
        self.begin()
        self.grid[labels == labels[row, col]] = value
        return self.end()

    def replace(self, grid: np.ndarray, as_original: bool = False) -> bool:
        """Swap in a whole new grid. One undo step."""
        grid = np.asarray(grid, np.uint8)
        if grid.shape != self.grid.shape:
            raise ValueError(f"walk map is {grid.shape[1]}x{grid.shape[0]} "
                             f"cells, expected {self.grid.shape[1]}x"
                             f"{self.grid.shape[0]}")
        self.begin()
        self.grid[:] = grid
        if as_original:
            self.original = grid.copy()
        return self.end()

    def revert(self) -> bool:
        return self.replace(self.original)

    # -- clean-up ----------------------------------------------------------
    def clean_up(self, min_cells: int = 12) -> int:
        """Remove specks and smooth ragged edges. Returns cells changed.

        Small blocked specks become walkable, small walkable pockets become
        blocked, and one-cell teeth on edges are flattened. One undo step.
        """
        before = self.grid.copy()
        walk = self.walkable
        padded = np.pad(walk, 1, mode="edge").astype(np.int8)
        around = sum(padded[1 + dy:padded.shape[0] - 1 + dy,
                            1 + dx:padded.shape[1] - 1 + dx]
                     for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                     if (dy, dx) != (0, 0))
        walk = np.where(around >= 6, True, np.where(around <= 2, False, walk))
        for state in (False, True):
            labels, sizes = label_regions(walk == state)
            small = [i + 1 for i, n in enumerate(sizes) if n < min_cells]
            # never flip everything: a tiny map may be one small patch
            if small and len(small) < len(sizes) + (walk != state).any():
                walk = np.where(np.isin(labels, small), not state, walk)
        self._apply_mask(walk)
        return int((before != self.grid).sum())

    def close_pockets(self) -> int:
        """Block every walkable patch except the biggest one."""
        labels, sizes = label_regions(self.walkable)
        if len(sizes) < 2:
            return 0
        keep = int(np.argmax(sizes)) + 1
        cut = (labels > 0) & (labels != keep)
        self.begin()
        self.grid[cut] = 0
        self.end()
        return int(cut.sum())

    def _apply_mask(self, walk: np.ndarray) -> None:
        """Change only cells whose walkable state flips. New walkable cells
        copy the most common terrain, so footsteps stay consistent."""
        ground = self.grid[self.walkable]
        value = int(np.bincount(ground).argmax()) if ground.size else 1
        flips = walk != self.walkable
        self.begin()
        self.grid[flips & walk] = value
        self.grid[flips & ~walk] = 0
        self.end()

    # -- checks ------------------------------------------------------------
    def problems(self) -> list[str]:
        """Plain-language notes about things that would break in the game."""
        walk = self.walkable
        if not walk.any():
            return ["Nothing is walkable yet. Paint some ground first."]
        notes = []
        _labels, sizes = label_regions(walk)
        if len(sizes) > 1:
            lost = sum(sizes) - max(sizes)
            notes.append(f"{len(sizes) - 1} walkable patch(es) are cut off "
                         f"from the main area ({lost} cells).")
        edges = {"top": walk[0], "bottom": walk[-1],
                 "left": walk[:, 0], "right": walk[:, -1]}
        open_edges = [name for name, line in edges.items() if line.sum() >= 3]
        if not open_edges:
            notes.append("No edge is open. That's fine indoors, but an "
                         "outdoor map needs a way out.")
        share = walk.mean()
        if share < 0.08:
            notes.append(f"Only {share:.0%} of the map is walkable.")
        return notes

    # -- files -------------------------------------------------------------
    def save_bmp(self, path: Path | str) -> None:
        from ..infinity.bitmap import write_bmp

        Path(path).write_bytes(
            write_bmp(self.grid, 4, [t.color for t in TERRAINS]))
        self.dirty = False


def load_grid(path: Path | str, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Load a search map BMP, or a black and white picture (white = walkable)."""
    with Image.open(path) as im:
        if im.mode == "P":
            grid = np.asarray(im).copy()
            if grid.max(initial=0) > 15:
                raise ValueError("This picture has more than 16 colours, so "
                                 "it isn't a search map.")
        else:
            grey = np.asarray(im.convert("L"))
            grid = (grey > 127).astype(np.uint8)
    if shape is not None and grid.shape != shape:
        rows, cols = shape
        # Game search maps can be padded by a cell or two. Trim those, but
        # refuse anything that clearly belongs to another map.
        if abs(grid.shape[0] - rows) > 8 or abs(grid.shape[1] - cols) > 8:
            raise ValueError(
                f"That walk map is {grid.shape[1]}x{grid.shape[0]} cells, "
                f"but this map needs {cols}x{rows}. It probably belongs to "
                "a different picture.")
        grid = fit_grid(grid, shape)
    return grid.astype(np.uint8)


def fit_grid(grid: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    rows, cols = shape
    grid = grid[:rows, :cols]
    return np.pad(grid, ((0, rows - grid.shape[0]), (0, cols - grid.shape[1])),
                  mode="edge")
