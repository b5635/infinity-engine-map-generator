"""A column of brush buttons with a colour chip on each."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import QButtonGroup, QGridLayout, QToolButton, QWidget


class BrushPicker(QWidget):
    picked = Signal(int)

    def __init__(self, items: list[tuple[str, tuple[int, int, int], str]],
                 columns: int = 2):
        """``items`` are (name, colour, tooltip)."""
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(5)
        self.group = QButtonGroup(self)
        for i, (name, color, tip) in enumerate(items):
            chip = QPixmap(16, 16)
            chip.fill(QColor(*color))
            tool = QToolButton(text=name, checkable=True, icon=QIcon(chip))
            tool.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            tool.setToolTip(tip)
            tool.setSizePolicy(tool.sizePolicy().Policy.Expanding,
                               tool.sizePolicy().Policy.Fixed)
            self.group.addButton(tool, i)
            grid.addWidget(tool, i // columns, i % columns)
        self.group.button(0).setChecked(True)
        self.group.idClicked.connect(self.picked)

    @property
    def current(self) -> int:
        return self.group.checkedId()
