"""Uncompressed 4 and 8 bit BMP files, the kind the game expects."""
from __future__ import annotations

import struct

import numpy as np


def write_bmp(pixels: np.ndarray, bits: int,
              palette: list[tuple[int, int, int]]) -> bytes:
    height, width = pixels.shape
    colours = 1 << bits
    palette = (list(palette) + [(0, 0, 0)] * colours)[:colours]
    stride = ((width * bits + 31) // 32) * 4
    data = pixels[::-1].astype(np.uint8)
    if bits == 4:
        if width % 2:
            data = np.pad(data, ((0, 0), (0, 1)))
        data = (data[:, 0::2] << 4) | (data[:, 1::2] & 15)
    data = np.pad(data, ((0, 0), (0, stride - data.shape[1])))
    body = data.astype(np.uint8).tobytes()
    table = b"".join(struct.pack("<4B", b, g, r, 0) for r, g, b in palette)
    start = 54 + len(table)
    return (struct.pack("<2sIHHI", b"BM", start + len(body), 0, 0, start)
            + struct.pack("<IiiHHIIiiII", 40, width, height, 1, bits, 0,
                          len(body), 2835, 2835, colours, 0)
            + table + body)
