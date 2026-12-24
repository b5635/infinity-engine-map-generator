"""Turn a game area back into a picture and a search map."""
from __future__ import annotations

import io
import struct
import zlib

import numpy as np
from PIL import Image

from ..utils.errors import UserFacingError
from .game import Game

TILE = 64
CELL_W, CELL_H = 16, 12     # one search map pixel covers this many art pixels


def _dds(width: int, height: int, fourcc: bytes, payload: bytes) -> bytes:
    """Wrap raw DXT blocks in a DDS header so Pillow can decode them."""
    pixel_format = struct.pack("<II4sIIIII", 32, 4, fourcc, 0, 0, 0, 0, 0)
    return (b"DDS " + struct.pack("<7I", 124, 0x1007, height, width,
                                  len(payload), 0, 0)
            + b"\0" * 44 + pixel_format
            + struct.pack("<5I", 0x1000, 0, 0, 0, 0) + payload)


def decode_pvrz(data: bytes) -> np.ndarray:
    raw = zlib.decompress(data[4:])
    if raw[:4] != b"PVR\x03":
        raise ValueError("not a PVR v3 texture")
    fmt = struct.unpack_from("<I", raw, 8)[0]
    height, width = struct.unpack_from("<II", raw, 24)
    meta = struct.unpack_from("<I", raw, 48)[0]
    fourcc = {7: b"DXT1", 9: b"DXT3", 11: b"DXT5"}.get(fmt)
    if fourcc is None:
        raise ValueError(f"PVR pixel format {fmt} is not supported")
    size = width * height // (2 if fmt == 7 else 1)
    payload = raw[52 + meta:52 + meta + size]
    with Image.open(io.BytesIO(_dds(width, height, fourcc, payload))) as im:
        return np.asarray(im.convert("RGB"))


def _pvrz_name(tileset: str, page: int) -> str:
    # AR0200 -> A0200NN, AR0200N (night) -> A0200NNN
    return f"{tileset[0]}{tileset[2:]}{page:02d}".upper()


class _Tiles:
    def __init__(self, game: Game, name: str):
        self._game, self._name = game, name
        self._data, self._size = game.read_tileset(name)
        self.count = len(self._data) // self._size
        self._pages: dict[int, np.ndarray] = {}

    def get(self, index: int) -> np.ndarray | None:
        if not 0 <= index < self.count:
            return None
        if self._size == 5120:
            chunk = self._data[index * 5120:(index + 1) * 5120]
            palette = np.frombuffer(chunk, np.uint8, 1024).reshape(256, 4)
            pixels = np.frombuffer(chunk, np.uint8, 4096, 1024).reshape(64, 64)
            return palette[pixels][..., 2::-1]
        page, x, y = struct.unpack_from("<iII", self._data, index * 12)
        if page < 0:
            return None
        if page not in self._pages:
            name = _pvrz_name(self._name, page)
            self._pages[page] = decode_pvrz(self._game.read(name, "PVRZ"))
        return self._pages[page][y:y + TILE, x:x + TILE]


def render_area(game: Game, name: str) -> Image.Image:
    """The area's day background, without doors, water or animations."""
    try:
        wed = game.read(name, "WED")
    except KeyError as exc:
        raise UserFacingError("Area not found",
                              f"This game has no area called {name}.",
                              "Refresh the list and pick another one.") from exc
    if wed[:8] != b"WED V1.3":
        raise UserFacingError("Can't read this area",
                              f"{name}.WED is in a format this app doesn't know.",
                              "Try another area.")
    overlay = struct.unpack_from("<I", wed, 0x10)[0]
    width, height, raw = struct.unpack_from("<HH8s", wed, overlay)
    tilemap, lookup = struct.unpack_from("<II", wed, overlay + 0x10)
    tileset = raw.split(b"\0")[0].decode("latin-1").upper()
    try:
        tiles = _Tiles(game, tileset)
    except KeyError as exc:
        raise UserFacingError(
            "Tileset missing", f"{name} uses {tileset}.TIS, which isn't there.",
            "The game install may be incomplete. Try another area.") from exc
    out = np.zeros((height * TILE, width * TILE, 3), np.uint8)
    for i in range(width * height):
        start = struct.unpack_from("<H", wed, tilemap + i * 10)[0]
        tile = tiles.get(struct.unpack_from("<H", wed, lookup + start * 2)[0])
        if tile is not None:
            y, x = i // width * TILE, i % width * TILE
            out[y:y + TILE, x:x + TILE] = tile
    return Image.fromarray(out)


def load_search_map(game: Game, name: str) -> np.ndarray:
    """Search map as terrain values 0-15, one per 16x12 cell."""
    with Image.open(io.BytesIO(game.read(name + "SR", "BMP"))) as im:
        if im.mode != "P":
            raise ValueError(f"{name}SR.BMP has no palette")
        return np.asarray(im).copy()


def area_size(game: Game, name: str) -> tuple[int, int]:
    """Size in pixels without decoding any tiles."""
    wed = game.read(name, "WED")
    overlay = struct.unpack_from("<I", wed, 0x10)[0]
    w, h = struct.unpack_from("<HH", wed, overlay)
    return w * TILE, h * TILE
