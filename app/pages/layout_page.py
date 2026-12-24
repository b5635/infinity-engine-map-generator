"""Paint layout tab: draw where things go, and the model fills it in."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QSlider, QToolButton,
                               QVBoxLayout, QWidget)

from ..generation.settings import load_generation_defaults
from ..layout.plan import BRUSHES, TEMPLATES, Layout
from ..session import Session
from ..widgets.brushes import BrushPicker
from ..widgets.canvas import MapCanvas
from ..widgets.common import (Card, button, label, row, show_error, side_panel)

TOOLS = (("Brush", "Paint freely. B"),
         ("Box", "Drag out a rectangle. R"),
         ("Fill", "Click to fill one connected patch. F"))


class LayoutPage(QWidget):
    use_layout = Signal(object)          # Layout

    def __init__(self, session: Session):
        super().__init__()
        self.setObjectName("page")
        self.session = session
        self.brushes = BrushPicker([(b.name, b.color, b.help) for b in BRUSHES])
        self.tools = QButtonGroup(self)
        tool_row = QHBoxLayout()
        for i, (name, tip) in enumerate(TOOLS):
            tool = QToolButton(text=name, checkable=True)
            tool.setToolTip(tip)
            self.tools.addButton(tool, i)
            tool_row.addWidget(tool)
            QShortcut(QKeySequence(tip[-1]), self, tool.click,
                      context=Qt.WidgetWithChildrenShortcut)
        tool_row.addStretch(1)
        self.tools.button(0).setChecked(True)
        self.tools.idClicked.connect(lambda _i: self._update_brush())
        self.size = QSlider(Qt.Horizontal, minimum=8, maximum=300, value=80)
        self.size.setToolTip("Brush size. [ and ] change it too.")
        self.size.valueChanged.connect(lambda _v: self._update_brush())
        self.picture_size = QComboBox()
        for w, h in load_generation_defaults().get("sizes", [[1024, 768]]):
            self.picture_size.addItem(f"{w} x {h}", (w, h))
        self.picture_size.activated.connect(self._resize)
        self.picture_size.setToolTip("Size of the finished picture.")
        self.template = QComboBox()
        for template in TEMPLATES:
            self.template.addItem(template.name, template)
            self.template.setItemData(self.template.count() - 1, template.help,
                                      Qt.ToolTipRole)
        self.template.setToolTip("Replaces what you painted. Undo brings it "
                                 "back.")
        self.template.activated.connect(self._apply_template)

        form = QFormLayout()
        form.addRow("Start from", self.template)
        form.addRow("Size", self.picture_size)
        paint = Card("Paint").add(tool_row, self.brushes, row(
            label("Size"), self.size, stretch=False))
        self.undo_button = button("Undo", self._undo, "Ctrl+Z")
        self.redo_button = button("Redo", self._redo, "Ctrl+Y")
        files = Card().add(row(
            self.undo_button, self.redo_button,
            button("Open...", self._open, "Open a saved layout, or any picture "
                   "with flat colors."),
            button("Save...", self._save, "Keep this layout for later.")))
        use = button("Use this layout", self._use, "Takes it to the Create "
                     "tab, where you describe the place.", primary=True)

        side = QVBoxLayout()
        side.setSpacing(0)
        side.addWidget(side_panel(
            Card("Draw the plan", "Rough shapes are enough. The model turns "
                 "them into a painting and keeps them in place. Your walk map "
                 "is made from the same shapes.").add(form), paint, files), 1)
        holder = QWidget()
        box = QVBoxLayout(holder)
        box.setContentsMargins(12, 8, 12, 12)
        box.addWidget(use)
        side.addWidget(holder)

        self.canvas = MapCanvas()
        self.canvas.stroke_started.connect(self._start)
        self.canvas.stroke_moved.connect(self._move)
        self.canvas.stroke_ended.connect(self._finish)
        self.canvas.file_dropped.connect(self._load)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addLayout(side)
        outer.addWidget(self.canvas, 1)
        for keys, slot in (("Ctrl+Z", self._undo), ("Ctrl+Y", self._redo),
                           ("[", lambda: self.size.setValue(
                               self.size.value() - 12)),
                           ("]", lambda: self.size.setValue(
                               self.size.value() + 12))):
            QShortcut(QKeySequence(keys), self, slot,
                      context=Qt.WidgetWithChildrenShortcut)

        self.plan = Layout(*self.picture_size.currentData())
        self.plan.apply_template(TEMPLATES[2])
        self.template.setCurrentIndex(2)
        self._from = None
        self._update_brush()
        self._show()

    # -- drawing -------------------------------------------------------------
    def _show(self) -> None:
        self.canvas.set_picture(self.plan.to_image())
        self.undo_button.setEnabled(bool(self.plan._undo))
        self.redo_button.setEnabled(bool(self.plan._redo))

    def _update_brush(self) -> None:
        self.canvas.set_brush(self.size.value()
                              if self.tools.checkedId() == 0 else 1)

    def _start(self, at) -> None:
        self.plan.begin()
        self._from = at
        point, brush = (at.x(), at.y()), self.brushes.current
        if self.tools.checkedId() == 0:
            self.plan.paint(point, point, self.size.value(), brush)
        elif self.tools.checkedId() == 2:
            self.plan.fill(point, brush)
        self._show()

    def _move(self, before, now) -> None:
        if self.tools.checkedId() == 0:
            self.plan.paint((before.x(), before.y()), (now.x(), now.y()),
                            self.size.value(), self.brushes.current)
            self._show()
        elif self.tools.checkedId() == 1:
            self.canvas.show_box(self._from, now)

    def _finish(self, at) -> None:
        if self.tools.checkedId() == 1:
            self.canvas.show_box(None)
            self.plan.rectangle((self._from.x(), self._from.y()),
                                (at.x(), at.y()), self.brushes.current)
        self.plan.end()
        self._show()

    def _undo(self) -> None:
        self.plan.undo()
        self._show()

    def _redo(self) -> None:
        self.plan.redo()
        self._show()

    def _apply_template(self) -> None:
        self.plan.apply_template(self.template.currentData())
        self._show()

    def _resize(self) -> None:
        self.plan.resize(*self.picture_size.currentData())
        self._show()

    # -- files ---------------------------------------------------------------
    def _open(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, "Open a layout", str(self._folder()),
            "Pictures (*.png *.jpg *.jpeg *.bmp *.webp)")
        if path:
            self._load(path)

    def _load(self, path: str) -> None:
        try:
            self.plan = Layout.load(path)
        except Exception as exc:
            show_error(self, exc)
            return
        text = f"{self.plan.width} x {self.plan.height}"
        at = self.picture_size.findText(text)
        if at < 0:
            self.picture_size.addItem(text, (self.plan.width, self.plan.height))
            at = self.picture_size.count() - 1
        self.picture_size.setCurrentIndex(at)
        self._show()

    def _save(self) -> None:
        path, _filter = QFileDialog.getSaveFileName(
            self, "Save layout", str(self._folder() / "layout.png"),
            "PNG picture (*.png)")
        if path:
            try:
                self.plan.save(path)
            except OSError as exc:
                show_error(self, exc)

    def _folder(self):
        return self.session.settings.resolved_output_dir()

    def _use(self) -> None:
        self.use_layout.emit(self.plan)
