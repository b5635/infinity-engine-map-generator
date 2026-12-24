"""Write a finished map as Infinity Engine area files.

Produces the tileset (TIS), layout (WED), minimap (MOS), search, light and
height maps (BMP) and a bare area file (ARE) with one entrance. Palette
tilesets work in both the classic games and the Enhanced Editions.

It does not write wall polygons, doors or scripts. Without wall polygons
people are drawn in front of buildings even when they stand behind them.
"""
from __future__ import annotations

import logging
import re
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from ..utils.errors import UserFacingError
from ..walkmap.grid import (CELL_H, CELL_W, TERRAINS, WALKABLE, fit_grid,
                            grid_size)
from .bitmap import write_bmp

log = logging.getLogger("immg.infinity.export")

TILE = 64
NAME_RE = re.compile(r"^[A-Z]{2}\d{4}$")
HEIGHT_PALETTE = [(i * 17, i * 17, i * 17) for i in range(16)]


def _palette_block(tile: Image.Image) -> tuple[bytes, bytes]:
    quantized = tile.quantize(256, method=Image.Quantize.MEDIANCUT,
                              dither=Image.Dither.NONE)
    flat = (quantized.getpalette() or [])[:768]
    flat += [0] * (768 - len(flat))
    table = b"".join(struct.pack("<4B", flat[i + 2], flat[i + 1], flat[i], 0)
                     for i in range(0, 768, 3))
    return table, np.asarray(quantized).astype(np.uint8).tobytes()


def fit_to_tiles(image: Image.Image) -> Image.Image:
    """Areas are built from 64 px tiles; pad with black up to a full tile."""
    image = image.convert("RGB")
    width = -(-image.width // TILE) * TILE
    height = -(-image.height // TILE) * TILE
    if (width, height) == image.size:
        return image
    out = Image.new("RGB", (width, height))
    out.paste(image, (0, 0))
    return out


def build_tis(image: Image.Image) -> bytes:
    parts = []
    for y in range(0, image.height, TILE):
        for x in range(0, image.width, TILE):
            table, pixels = _palette_block(
                image.crop((x, y, x + TILE, y + TILE)))
            parts.append(table + pixels)
    return b"TIS V1  " + struct.pack("<IIII", len(parts), 5120, 24, TILE) \
        + b"".join(parts)


def build_mos(image: Image.Image) -> bytes:
    """Minimap. The games use 10 minimap pixels per 64 px tile."""
    small = image.resize((max(1, image.width * 10 // TILE),
                          max(1, image.height * 10 // TILE)),
                         Image.Resampling.LANCZOS)
    cols, rows = -(-small.width // TILE), -(-small.height // TILE)
    tables, offsets, data = b"", b"", b""
    for r in range(rows):
        for c in range(cols):
            box = (c * TILE, r * TILE, min(small.width, (c + 1) * TILE),
                   min(small.height, (r + 1) * TILE))
            table, pixels = _palette_block(small.crop(box))
            tables += table
            offsets += struct.pack("<I", len(data))
            data += pixels
    return b"MOS V1  " + struct.pack("<HHHHII", small.width, small.height,
                                     cols, rows, TILE, 0x18) \
        + tables + offsets + data


def build_wed(name: str, tiles_w: int, tiles_h: int) -> bytes:
    """Five overlays like the original areas, only the first one used."""
    count = tiles_w * tiles_h
    o_overlays, o_second = 0x20, 0x20 + 5 * 0x18
    o_map = o_second + 0x14
    o_lookup = o_map + count * 10
    o_groups = o_lookup + count * 2
    n_groups = -(-tiles_w // 10) * -(-tiles_h * 2 // 15)
    o_end = o_groups + n_groups * 4
    out = bytearray(b"WED V1.3" + struct.pack(
        "<6I", 5, 0, o_overlays, o_second, o_map, o_lookup))
    out += struct.pack("<HH8sHHII", tiles_w, tiles_h, name.encode(), 0, 0,
                       o_map, o_lookup)
    out += struct.pack("<HH8sHHII", 0, 0, b"", 0, 0, o_lookup, o_groups) * 4
    out += struct.pack("<5I", 0, o_end, o_end, o_groups, o_end)
    for i in range(count):
        out += struct.pack("<HHHI", i, 1, 0xFFFF, 0)
    out += struct.pack(f"<{count}H", *range(count))
    out += b"\0" * (n_groups * 4)
    return bytes(out)


def find_entrance(grid: np.ndarray) -> tuple[int, int]:
    """Pixel position of a walkable spot near the middle with some room."""
    walk = WALKABLE[grid]
    if not walk.any():
        return grid.shape[1] * CELL_W // 2, grid.shape[0] * CELL_H // 2
    roomy = walk
    for _ in range(4):
        p = np.pad(roomy, 1)
        smaller = (roomy & p[:-2, 1:-1] & p[2:, 1:-1]
                   & p[1:-1, :-2] & p[1:-1, 2:])
        if not smaller.any():
            break
        roomy = smaller
    ys, xs = np.nonzero(roomy)
    rows, cols = grid.shape
    best = int(np.argmin(((ys - rows / 2) * CELL_H) ** 2
                         + ((xs - cols / 2) * CELL_W) ** 2))
    return (int(xs[best]) * CELL_W + CELL_W // 2,
            int(ys[best]) * CELL_H + CELL_H // 2)


def build_are(name: str, entrance: tuple[int, int], outdoor: bool = True,
              game_id: str = "bg2", classic: bool = False) -> bytes:
    head = bytearray(0x11C)
    head[0:8] = b"AREAV1.0"
    head[8:16] = name.encode().ljust(8, b"\0")
    # Torment uses its own area type bits (bit 10 = outdoors).
    kind = (0x400 if game_id == "pst" else 1) if outdoor else 0
    struct.pack_into("<H", head, 0x48, kind)
    start = struct.pack("<32sHHH", b"Start", *entrance, 0) + b"\0" * 66
    o_songs = 0x11C + len(start)
    o_rest = o_songs + 0x90
    end = o_rest + 0xE4
    for field in (0x54, 0x5C, 0x60, 0x70, 0x78, 0x7C, 0x84, 0x88,
                  0xA0, 0xA8, 0xB0, 0xB8):
        struct.pack_into("<I", head, field, end)
    struct.pack_into("<II", head, 0x68, 0x11C, 1)
    struct.pack_into("<II", head, 0xBC, o_songs, o_rest)
    if game_id == "pst" and classic:
        struct.pack_into("<III", head, 0xC4, 0xFFFFFFFF, end, 0)
    else:
        struct.pack_into("<II", head, 0xC4, end, 0)
    return bytes(head) + start + b"\0" * (0x90 + 0xE4)


def build_light_map(image: Image.Image, grid: np.ndarray) -> bytes:
    """Tint for people standing in each cell, taken from the art itself."""
    rows, cols = grid.shape
    small = np.asarray(image.resize((cols, rows), Image.Resampling.BOX)
                       .convert("L")).astype(np.float32)
    walk = WALKABLE[grid]
    middle = max(float(np.median(small[walk] if walk.any() else small)), 1.0)
    shade = np.clip(small / middle, 0.55, 1.0) * 248
    return write_bmp(shade.astype(np.uint8), 8, [(i, i, i) for i in range(256)])


README = """{name}: area files made with InfinityEngineMapGenerator

To try it out
1. Copy every file except this one into the game's "override" folder.
   Make that folder next to chitin.key if it isn't there yet.
2. Start the game, load a save and open the console.
3. Enhanced Edition:  C:MoveToArea("{name}")
   Classic BG2:       CLUAConsole:MoveToArea("{name}")

To remove it, delete the same files from override again.

What's in here: tileset, layout, minimap, search map, light map, height map
and an area file with one entrance called "Start" at {x}, {y}.

What isn't: wall polygons, doors, exits, creatures and scripts. Until you add
wall polygons, people show in front of buildings when they walk behind them.
Near Infinity or DLTCEP can add all of that.
"""


def export_area(image: Image.Image, grid: np.ndarray, name: str,
                folder: Path | str, outdoor: bool = True,
                game_id: str = "bg2", classic: bool = False) -> list[Path]:
    """Write all files into ``folder/<name>`` and return their paths."""
    name = name.strip().upper()
    if not NAME_RE.match(name):
        raise UserFacingError(
            "That area name won't work",
            f"'{name}' isn't a valid area name.",
            "Use two letters and four digits, like AR9500. Pick a number the "
            "game doesn't already use.")
    folder = Path(folder)
    if any((p / "chitin.key").exists() for p in (folder, *folder.parents)):
        raise UserFacingError(
            "That's inside a game folder",
            "This app never writes into a game, so it can't break one.",
            "Export somewhere else, then copy the files to override yourself.")
    image = fit_to_tiles(image)
    rows, cols = grid_size(*image.size)
    padded = np.zeros((rows, cols), np.uint8)
    grid = fit_grid(grid, (min(rows, grid.shape[0]), min(cols, grid.shape[1])))
    padded[:grid.shape[0], :grid.shape[1]] = grid
    if not WALKABLE[padded].any():
        raise UserFacingError(
            "Nothing is walkable", "The walk map has no walkable ground.",
            "Paint some ground on the Walk map tab first.")
    entrance = find_entrance(padded)
    files = {
        f"{name}.TIS": build_tis(image),
        f"{name}.WED": build_wed(name, image.width // TILE,
                                 image.height // TILE),
        f"{name}.MOS": build_mos(image),
        f"{name}.ARE": build_are(name, entrance, outdoor, game_id, classic),
        f"{name}SR.BMP": write_bmp(padded, 4, [t.color for t in TERRAINS]),
        f"{name}HT.BMP": write_bmp(np.full_like(padded, 7), 4, HEIGHT_PALETTE),
        f"{name}LM.BMP": build_light_map(image, padded),
    }
    target = folder / name
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for filename, data in files.items():
        (target / filename).write_bytes(data)
        written.append(target / filename)
    note = target / "README.txt"
    note.write_text(README.format(name=name, x=entrance[0], y=entrance[1]),
                    encoding="utf-8")
    log.info("Exported %s to %s", name, target)
    return written + [note]
