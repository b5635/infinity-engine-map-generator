"""Qt/PIL interoperability helpers."""
from __future__ import annotations

from PySide6.QtGui import QImage


def pil_to_qimage(image) -> QImage:
    """Convert a PIL image to a QImage with its own copy of the pixels."""
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGBA" if "transparency" in image.info
                              or "A" in image.getbands() else "RGB")
    data = image.tobytes("raw", image.mode)
    fmt = QImage.Format_RGBA8888 if image.mode == "RGBA" else QImage.Format_RGB888
    qimage = QImage(data, image.width, image.height, fmt)
    return qimage.copy()