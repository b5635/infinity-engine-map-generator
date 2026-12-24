"""The layout being painted.

Every brush has a flat colour the model sees, words that tell the model what
that colour means, and a walk map terrain. So one painting gives both the
picture and a first walk map that matches it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..utils.errors import UserFacingError
from ..walkmap.grid import grid_size

SCALE = 4            # one layout pixel covers 4x4 pixels of the picture
MAX_UNDO = 60


@dataclass(frozen=True)
class Brush:
    name: str
    color: tuple[int, int, int]
    color_name: str
    words: str
    terrain: int
    help: str


BRUSHES = (
    Brush("Ground", (156, 124, 88), "tan", "open walkable ground", 1,
          "Dirt, sand, mud. This is where people walk."),
    Brush("Paved", (150, 150, 150), "light gray", "paved stone walkway", 7,
          "Streets, plazas and stone floors. Walkable."),
    Brush("Wood floor", (196, 140, 40), "yellow", "wooden plank floor", 2,
          "Docks, bridges and indoor floors. Walkable."),
    Brush("Building", (112, 58, 46), "dark red", "buildings", 0,
          "Houses and towers, roof and front included."),
    Brush("Wall", (232, 224, 200), "cream", "walls", 10,
          "Thin walls and fences between areas."),
    Brush("Water", (48, 84, 100), "teal", "water", 12,
          "Ponds, canals and rivers. Too deep to walk in."),
    Brush("Plants", (64, 104, 44), "green", "trees and dense plants", 0,
          "Trees, bushes and hedges. People walk around them."),
    Brush("Clutter", (220, 90, 30), "orange", "crates, barrels and clutter", 8,
          "Things that are in the way, but low enough to see over."),
    Brush("Rubble / dark", (36, 28, 28), "black", "dark rubble", 0,
          "Rocks, pits and darkness around the edge of a map."),
)

GROUND, PAVED, WOOD, BUILDING, WALL, WATER, PLANTS, CLUTTER, DARK = \
    range(len(BRUSHES))


@dataclass(frozen=True)
class Template:
    """A starting point. Shapes use fractions of the picture's size."""
    name: str
    help: str
    base: int
    shapes: tuple[tuple[int, tuple[tuple[float, float], ...]], ...]


def _box(x0, y0, x1, y1):
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


TEMPLATES = (
    Template("Empty ground", "Nothing but ground. Paint everything yourself.",
             GROUND, ()),
    Template("Diagonal street", "A street from bottom left to top right.",
             BUILDING, ((GROUND, ((0, .62), (0, 1), (.18, 1), (1, .42),
                                  (1, .05), (.85, .05))),)),
    Template("Open square", "Buildings along the top, open ground below.",
             BUILDING, ((GROUND, ((0, .50), (.12, .42), (.88, .42), (1, .50),
                                  (1, 1), (0, 1))),)),
    Template("Street across", "A street from left to right.",
             BUILDING, ((GROUND, ((0, .40), (.35, .36), (.65, .44), (1, .40),
                                  (1, .74), (.65, .80), (.35, .72),
                                  (0, .78))),)),
    Template("Corner street", "A street that comes in left and leaves below.",
             BUILDING, ((GROUND, ((0, .38), (.45, .40), (.70, .55), (.72, 1),
                                  (.30, 1), (.30, .78), (0, .76))),)),
    Template("Crossroads", "Two streets that cross, a building in each corner.",
             BUILDING, ((GROUND, _box(0, .38, 1, .66)),
                        (GROUND, _box(.38, 0, .62, 1)))),
    Template("Riverside", "Ground, water along the bottom and a dock.",
             GROUND, ((BUILDING, _box(0, 0, 1, .26)),
                      (WATER, ((0, .74), (.4, .68), (1, .78), (1, 1), (0, 1))),
                      (WOOD, _box(.44, .62, .56, .92)))),
    Template("Forest clearing", "Trees all around an open middle.",
             PLANTS, ((GROUND, ((.18, .34), (.42, .18), (.72, .22), (.86, .48),
                                (.74, .76), (.62, .82), (.60, 1), (.44, 1),
                                (.42, .84), (.22, .72))),)),
    Template("One room", "A single room seen from above, door at the bottom.",
             DARK, ((WALL, ((.50, .04), (.96, .42), (.52, .92), (.04, .48))),
                    (WOOD, ((.50, .20), (.90, .46), (.52, .86), (.10, .50))),
                    (WOOD, _box(.46, .82, .56, .96)))),
    Template("Dungeon rooms", "Three stone rooms joined by corridors.",
             DARK, ((PAVED, _box(.06, .10, .38, .42)),
                    (PAVED, _box(.58, .08, .94, .40)),
                    (PAVED, _box(.30, .58, .74, .92)),
                    (PAVED, _box(.36, .22, .60, .30)),
                    (PAVED, _box(.32, .40, .37, .62)),
                    (PAVED, _box(.64, .38, .69, .62)))),
)


class Layout:
    def __init__(self, width: int, height: int, base: int = GROUND):
        self.width, self.height = width, height
        self.labels = np.full((height // SCALE, width // SCALE), base, np.uint8)
        self._undo: list[np.ndarray] = []
        self._redo: list[np.ndarray] = []
        self._before: np.ndarray | None = None

    # -- editing (positions are in picture pixels) ---------------------------
    def begin(self) -> None:
        self._before = self.labels.copy()

    def end(self) -> bool:
        before, self._before = self._before, None
        if before is None or np.array_equal(before, self.labels):
            return False
        self._undo = (self._undo + [before])[-MAX_UNDO:]
        self._redo.clear()
        return True

    def _draw(self, draw_with) -> None:
        image = Image.fromarray(self.labels)
        draw_with(ImageDraw.Draw(image))
        self.labels = np.array(image)

    def paint(self, start, stop, size: int, brush: int) -> None:
        """A round brush stroke, ``size`` picture pixels wide."""
        (x0, y0), (x1, y1) = ((p[0] / SCALE, p[1] / SCALE)
                              for p in (start, stop))
        r = max(size / SCALE / 2, 0.5)

        def stroke(draw):
            draw.line((x0, y0, x1, y1), fill=brush, width=max(1, round(r * 2)))
            for x, y in ((x0, y0), (x1, y1)):
                draw.ellipse((x - r, y - r, x + r, y + r), fill=brush)
        self._draw(stroke)

    def rectangle(self, start, stop, brush: int) -> None:
        x0, x1 = sorted((start[0] / SCALE, stop[0] / SCALE))
        y0, y1 = sorted((start[1] / SCALE, stop[1] / SCALE))
        self._draw(lambda d: d.rectangle((x0, y0, x1, y1), fill=brush))

    def fill(self, at, brush: int) -> None:
        x, y = int(at[0] / SCALE), int(at[1] / SCALE)
        rows, cols = self.labels.shape
        if 0 <= x < cols and 0 <= y < rows:
            # Pillow would silently leave numpy's own memory untouched.
            image = Image.fromarray(self.labels).copy()
            ImageDraw.floodfill(image, (x, y), brush)
            self.labels = np.array(image)

    def apply_template(self, template: Template) -> None:
        self.begin()
        rows, cols = self.labels.shape
        self.labels = np.full((rows, cols), template.base, np.uint8)
        for brush, points in template.shapes:
            self._draw(lambda d, b=brush, p=points: d.polygon(
                [(x * cols, y * rows) for x, y in p], fill=b))
        self.end()

    def resize(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.labels = np.array(Image.fromarray(self.labels).resize(
            (width // SCALE, height // SCALE), Image.Resampling.NEAREST))
        self._undo.clear()
        self._redo.clear()

    def undo(self) -> bool:
        return self._step(self._undo, self._redo)

    def redo(self) -> bool:
        return self._step(self._redo, self._undo)

    def _step(self, source: list, target: list) -> bool:
        if not source:
            return False
        target.append(self.labels)
        self.labels = source.pop()
        return True

    # -- results -----------------------------------------------------------
    def to_image(self) -> Image.Image:
        """The colour plan at picture size."""
        colors = np.array([b.color for b in BRUSHES], np.uint8)
        return Image.fromarray(colors[self.labels]).resize(
            (self.width, self.height), Image.Resampling.NEAREST)

    def note(self) -> str:
        """Tells the model what each colour in the plan stands for."""
        counts = np.bincount(self.labels.ravel(), minlength=len(BRUSHES))
        used = [BRUSHES[i] for i in np.argsort(-counts) if counts[i]]
        return ("Keep the layout of the reference image: "
                + ", ".join(f"{b.color_name} is {b.words}" for b in used) + ".")

    def to_walk_grid(self) -> np.ndarray:
        rows, cols = grid_size(self.width, self.height)
        h, w = self.labels.shape
        ys = np.minimum(((np.arange(rows) + .5) * h / rows).astype(int), h - 1)
        xs = np.minimum(((np.arange(cols) + .5) * w / cols).astype(int), w - 1)
        terrain = np.array([b.terrain for b in BRUSHES], np.uint8)
        return terrain[self.labels[np.ix_(ys, xs)]]

    # -- files -------------------------------------------------------------
    def save(self, path: Path | str) -> None:
        self.to_image().save(path, "PNG")

    @classmethod
    def load(cls, path: Path | str) -> "Layout":
        """Open a saved layout. Any picture works: each pixel becomes the
        brush with the nearest colour."""
        try:
            with Image.open(path) as im:
                image = im.convert("RGB")
        except OSError as exc:
            raise UserFacingError(
                "Can't open that layout", f"{Path(path).name}: {exc}",
                "Pick a PNG, JPG or BMP picture.") from exc
        scale = min(1.0, 1536 / max(image.size))
        width, height = (max(512, int(s * scale) // 16 * 16)
                         for s in image.size)
        small = np.asarray(image.resize(
            (width // SCALE, height // SCALE), Image.Resampling.NEAREST), int)
        colors = np.array([b.color for b in BRUSHES], int)
        away = ((small[:, :, None] - colors) ** 2).sum(-1)
        layout = cls(width, height)
        layout.labels = away.argmin(-1).astype(np.uint8)
        return layout
