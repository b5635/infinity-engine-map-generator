"""Read files out of an Infinity Engine game (read only, never writes there).

``chitin.key`` lists every resource and the BIF archive it sits in. Files in
the ``override`` folder win over the archives, same as in the game.
"""
from __future__ import annotations

import logging
import re
import struct
import threading
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from ..utils.errors import UserFacingError

log = logging.getLogger("immg.infinity.game")

TYPES = {"BMP": 0x001, "MOS": 0x3EC, "TIS": 0x3EB, "WED": 0x3E9,
         "ARE": 0x3F2, "PVRZ": 0x404}
_TYPE_NAMES = {v: k for k, v in TYPES.items()}
AREA_RE = re.compile(r"^[A-Z]{2}\d{4}[A-Z]?$")


@dataclass(frozen=True)
class GameInstall:
    """A game folder found on this computer."""
    path: Path
    game_id: str   # pst, bg1, bg2, iwd, iwd2 or unknown
    name: str


def _find_child(folder: Path, name: str) -> Path | None:
    """Case-insensitive path lookup, so classic installs work anywhere."""
    current = folder
    for part in re.split(r"[\\/:]+", name):
        if not part:
            continue
        direct = current / part
        if direct.exists():
            current = direct
            continue
        try:
            hit = next((c for c in current.iterdir()
                        if c.name.lower() == part.lower()), None)
        except OSError:
            return None
        if hit is None:
            return None
        current = hit
    return current


class _Bif:
    """One BIF archive: plain, BIFC (BG2) or BIF V1.0 (IWD) compressed."""

    def __init__(self, path: Path):
        self._path = path
        self._blob: bytes | None = None
        with path.open("rb") as fh:
            sig = fh.read(8)
        if sig == b"BIFFV1  ":
            pass
        elif sig == b"BIFCV1.0":
            self._blob = self._inflate_blocks(path.read_bytes())
        elif sig == b"BIF V1.0":
            data = path.read_bytes()
            name_len = struct.unpack_from("<I", data, 8)[0]
            self._blob = zlib.decompress(data[12 + name_len + 8:])
        else:
            raise ValueError(f"{path.name} is not a BIF archive")
        head = self._read(0, 20)
        n_files, n_tiles, offset = struct.unpack_from("<III", head, 8)
        table = self._read(offset, n_files * 16 + n_tiles * 20)
        self._files: dict[int, tuple[int, int]] = {}
        self._tiles: dict[int, tuple[int, int, int]] = {}
        for i in range(n_files):
            loc, off, size = struct.unpack_from("<III", table, i * 16)
            self._files[loc & 0x3FFF] = (off, size)
        for i in range(n_tiles):
            loc, off, count, size = struct.unpack_from(
                "<IIII", table, n_files * 16 + i * 20)
            self._tiles[(loc >> 14) & 0x3F] = (off, count, size)

    @staticmethod
    def _inflate_blocks(data: bytes) -> bytes:
        out, pos = [], 12
        while pos + 8 <= len(data):
            _raw, packed = struct.unpack_from("<II", data, pos)
            out.append(zlib.decompress(data[pos + 8:pos + 8 + packed]))
            pos += 8 + packed
        return b"".join(out)

    def _read(self, offset: int, size: int) -> bytes:
        if self._blob is not None:
            return self._blob[offset:offset + size]
        with self._path.open("rb") as fh:
            fh.seek(offset)
            return fh.read(size)

    def file(self, locator: int) -> bytes:
        off, size = self._files[locator & 0x3FFF]
        return self._read(off, size)

    def tileset(self, locator: int) -> tuple[bytes, int]:
        off, count, size = self._tiles[(locator >> 14) & 0x3F]
        return self._read(off, count * size), size


class Game:
    """Reads resources from one installation."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        key = _find_child(self.path, "chitin.key")
        if key is None:
            raise UserFacingError(
                "Not a game folder",
                f"There is no chitin.key in {self.path}.",
                "Pick the folder that has chitin.key in it. That's usually "
                "the one with the game's .exe.")
        data = key.read_bytes()
        if data[:8] != b"KEY V1  ":
            raise UserFacingError(
                "Can't read this game",
                f"{key} isn't a chitin.key file this app understands.",
                "Reinstall or repair the game, then try again.")
        n_bif, n_res, o_bif, o_res = struct.unpack_from("<IIII", data, 8)
        self._bifs: list[str] = []
        for i in range(n_bif):
            _size, o_name, name_len, _where = struct.unpack_from(
                "<IIHH", data, o_bif + i * 12)
            raw = data[o_name:o_name + name_len].split(b"\0")[0]
            self._bifs.append(raw.decode("latin-1").lstrip("\\/"))
        self._index: dict[tuple[str, int], int] = {}
        for i in range(n_res):
            raw, kind, locator = struct.unpack_from("<8sHI", data, o_res + i * 14)
            if kind in _TYPE_NAMES:
                name = raw.split(b"\0")[0].decode("latin-1").upper()
                self._index[(name, kind)] = locator
        self._override: dict[str, Path] = {}
        folder = _find_child(self.path, "override")
        if folder is not None and folder.is_dir():
            wanted = {f".{t.lower()}" for t in TYPES}
            self._override = {p.name.upper(): p for p in folder.iterdir()
                              if p.suffix.lower() in wanted}
        self._open: OrderedDict[int, _Bif] = OrderedDict()
        self._lock = threading.Lock()     # tabs read in parallel

    def names(self, kind: str) -> list[str]:
        code = TYPES[kind]
        found = {n for n, k in self._index if k == code}
        found |= {n.rsplit(".", 1)[0] for n in self._override
                  if n.endswith("." + kind)}
        return sorted(found)

    def areas(self) -> list[str]:
        """Area names that have both a WED and a search map."""
        maps = set(self.names("BMP"))
        return [n for n in self.names("WED")
                if AREA_RE.match(n) and n + "SR" in maps]

    def has(self, name: str, kind: str) -> bool:
        name = name.upper()
        return f"{name}.{kind}" in self._override or \
            (name, TYPES[kind]) in self._index

    def _bif(self, index: int) -> _Bif:
        with self._lock:
            return self._open_bif(index)

    def _open_bif(self, index: int) -> _Bif:
        if index in self._open:
            self._open.move_to_end(index)
            return self._open[index]
        name = self._bifs[index]
        base = re.split(r"[\\/]", name)[-1]
        # Classic games leave some archives in CD folders or the cache.
        places = [name, base, f"data/{base}", f"cache/{base}"]
        places += [f"CD{i}/{n}" for i in range(1, 7) for n in (name, base)]
        path = next((p for p in (_find_child(self.path, n) for n in places)
                     if p is not None and p.is_file()), None)
        if path is None:
            raise UserFacingError(
                "Game archive missing",
                f"The game says it needs {name}, but the file isn't there.",
                "Classic CD versions keep some maps on the discs. Do a full "
                "install, or copy the CD folders next to chitin.key.")
        bif = _Bif(path)
        self._open[index] = bif
        while len(self._open) > 4:   # compressed ones live in RAM
            self._open.popitem(last=False)
        return bif

    def read(self, name: str, kind: str) -> bytes:
        name = name.upper()
        path = self._override.get(f"{name}.{kind}")
        if path is not None:
            return path.read_bytes()
        locator = self._index.get((name, TYPES[kind]))
        if locator is None:
            raise KeyError(f"{name}.{kind}")
        return self._bif(locator >> 20).file(locator)

    def read_tileset(self, name: str) -> tuple[bytes, int]:
        """Tile data without a header, and the size of one tile in bytes
        (5120 = palette tile, 12 = pointer into a PVRZ page)."""
        name = name.upper()
        path = self._override.get(f"{name}.TIS")
        if path is not None:
            data = path.read_bytes()
            if data[:4] == b"TIS ":
                _count, size, start = struct.unpack_from("<III", data, 8)
                return data[start:], size
            return data, 5120 if len(data) % 5120 == 0 else 12
        locator = self._index.get((name, TYPES["TIS"]))
        if locator is None:
            raise KeyError(f"{name}.TIS")
        return self._bif(locator >> 20).tileset(locator)
