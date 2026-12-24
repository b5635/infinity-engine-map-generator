"""The picture view used by every tab: zoom, pan, brush and overlay."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QGraphicsEllipseItem, QGraphicsPixmapItem,
                               QGraphicsRectItem, QGraphicsScene,
                               QGraphicsView)

from ..utils.qtutils import pil_to_qimage

MIN_ZOOM, MAX_ZOOM = 0.05, 16.0


class MapCanvas(QGraphicsView):
    """Wheel zooms, the middle or right button moves the picture. The left
    button paints when a brush is on and moves the picture otherwise."""

    stroke_started = Signal(QPointF)        # positions are picture pixels
    stroke_moved = Signal(QPointF, QPointF)
    stroke_ended = Signal(QPointF)
    hovered = Signal(QPointF)
    file_dropped = Signal(str)

    def __init__(self, empty_text: str = ""):
        super().__init__()
        scene = QGraphicsScene(self)
        self.setScene(scene)
        self._picture = QGraphicsPixmapItem()
        self._overlay = QGraphicsPixmapItem()
        self._box = QGraphicsRectItem()
        self._cursor = QGraphicsEllipseItem()
        for z, item in enumerate((self._picture, self._overlay, self._box,
                                  self._cursor)):
            item.setZValue(z)
            scene.addItem(item)
        pen = QPen(QColor(255, 255, 255), 0)
        self._cursor.setPen(pen)
        self._box.setPen(pen)
        self._cursor.hide()
        self._box.hide()
        self._size = (0, 0)
        self._brush = 0.0
        self._drawing = False
        self._last = QPointF()
        self._pan_from = None
        self._fitted = True
        self._empty_text = empty_text
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("#131210"))
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setMinimumSize(320, 240)

    # -- contents ----------------------------------------------------------
    @property
    def has_picture(self) -> bool:
        return self._size != (0, 0)

    def set_picture(self, image, fit: bool | None = None) -> None:
        """Show a PIL image, or None to clear. Keeps the zoom when the size
        stays the same, unless ``fit`` says otherwise."""
        if image is None:
            self._size = (0, 0)
            self._picture.setPixmap(QPixmap())
            self._overlay.setPixmap(QPixmap())
            self.viewport().update()
            return
        changed = image.size != self._size
        self._size = image.size
        self._picture.setPixmap(QPixmap.fromImage(pil_to_qimage(image)))
        self.scene().setSceneRect(QRectF(0, 0, *image.size))
        if fit or (fit is None and changed):
            self.fit()

    def set_overlay(self, rgba, opacity: float = 1.0) -> None:
        """Lay a small RGBA array over the picture, stretched to its size.
        None removes it."""
        if rgba is None or not self.has_picture:
            self._overlay.setPixmap(QPixmap())
            return
        rows, cols = rgba.shape[:2]
        image = QImage(rgba.tobytes(), cols, rows, cols * 4,
                       QImage.Format_RGBA8888)
        self._overlay.setPixmap(QPixmap.fromImage(image))
        self._overlay.setTransform(self._overlay.transform().fromScale(
            self._size[0] / cols, self._size[1] / rows))
        self._overlay.setOpacity(opacity)

    def set_brush(self, size: float) -> None:
        """Brush width in picture pixels. 0 turns painting off."""
        self._brush = size
        self._cursor.setVisible(size > 1 and self.underMouse())
        self.viewport().setCursor(Qt.CrossCursor if size else Qt.OpenHandCursor)

    def show_box(self, start: QPointF | None, stop: QPointF | None = None
                 ) -> None:
        self._box.setVisible(start is not None)
        if start is not None:
            self._box.setRect(QRectF(start, stop).normalized())

    # -- zoom --------------------------------------------------------------
    def fit(self) -> None:
        if self.has_picture:
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
            self._fitted = True

    def actual_size(self) -> None:
        self.resetTransform()
        self._fitted = False

    def zoom(self, factor: float) -> None:
        if MIN_ZOOM <= self.transform().m11() * factor <= MAX_ZOOM:
            self.scale(factor, factor)
            self._fitted = False

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fitted:
            self.fit()

    def wheelEvent(self, event):
        self.zoom(1.0015 ** event.angleDelta().y())
        event.accept()

    # -- mouse -------------------------------------------------------------
    def _at(self, event) -> QPointF:
        return self.mapToScene(event.position().toPoint())

    def mousePressEvent(self, event):
        if not self.has_picture:
            return
        if event.button() == Qt.LeftButton and self._brush:
            self._drawing = True
            self._last = self._at(event)
            self.stroke_started.emit(self._last)
        else:
            self._pan_from = event.position()
            self.viewport().setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if not self.has_picture:
            return
        here = self._at(event)
        if self._pan_from is not None:
            moved = event.position() - self._pan_from
            self._pan_from = event.position()
            for bar, by in ((self.horizontalScrollBar(), moved.x()),
                            (self.verticalScrollBar(), moved.y())):
                bar.setValue(bar.value() - int(by))
            return
        if self._brush > 1:
            half = self._brush / 2
            self._cursor.setRect(here.x() - half, here.y() - half,
                                 self._brush, self._brush)
            self._cursor.show()
        self.hovered.emit(here)
        if self._drawing:
            self.stroke_moved.emit(self._last, here)
            self._last = here

    def mouseReleaseEvent(self, event):
        if self._pan_from is not None:
            self._pan_from = None
            self.set_brush(self._brush)
        elif self._drawing and event.button() == Qt.LeftButton:
            self._drawing = False
            self.stroke_ended.emit(self._at(event))

    def leaveEvent(self, event):
        self._cursor.hide()
        super().leaveEvent(event)

    # -- files dropped on the picture ----------------------------------------
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, event):
        paths = [u.toLocalFile() for u in event.mimeData().urls()]
        if paths and paths[0]:
            self.file_dropped.emit(paths[0])

    # -- empty state ---------------------------------------------------------
    def drawForeground(self, painter, rect):
        if self.has_picture or not self._empty_text:
            return
        painter.resetTransform()
        painter.setPen(QColor("#a99f92"))
        painter.drawText(self.viewport().rect().adjusted(40, 20, -40, -20),
                         int(Qt.AlignCenter | Qt.TextWordWrap),
                         self._empty_text)
