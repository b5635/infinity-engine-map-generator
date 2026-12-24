"""The strip of earlier maps below the picture."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QMenu

from ..history.history import HistoryEntry

THUMB = QSize(150, 100)


class HistoryStrip(QListWidget):
    opened = Signal(object)          # HistoryEntry
    reuse = Signal(object)
    show_in_folder = Signal(object)
    remove = Signal(object)

    def __init__(self):
        super().__init__()
        self.setViewMode(QListWidget.IconMode)
        self.setFlow(QListWidget.LeftToRight)
        self.setWrapping(False)
        self.setMovement(QListWidget.Static)
        self.setIconSize(THUMB)
        self.setGridSize(THUMB + QSize(12, 12))
        self.setFixedHeight(THUMB.height() + 36)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setToolTip("Maps you made earlier. Click one to open it, "
                        "right-click for more.")
        self.setAccessibleName("Earlier maps")
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.itemClicked.connect(self._open)
        self.itemActivated.connect(self._open)

    def fill(self, entries: list[HistoryEntry]) -> None:
        self.clear()
        for entry in entries:
            item = QListWidgetItem()
            thumb = entry.thumbnail_path
            if thumb and Path(thumb).is_file():
                item.setIcon(QIcon(thumb))
            else:
                item.setText("No preview")
            said = entry.settings.get("description") or entry.prompt
            item.setToolTip(f"<p>{said[:300]}</p><p>Seed {entry.seed}<br>"
                            f"{entry.created.replace('T', ' ')}</p>")
            item.setData(Qt.UserRole, entry)
            self.addItem(item)
        self.setVisible(bool(entries))

    def _open(self, item: QListWidgetItem) -> None:
        self.opened.emit(item.data(Qt.UserRole))

    def _menu(self, pos) -> None:
        item = self.itemAt(pos)
        if item is None:
            return
        entry = item.data(Qt.UserRole)
        menu = QMenu(self)
        for text, signal in (("Open", self.opened),
                             ("Use its description and settings", self.reuse),
                             ("Show in folder", self.show_in_folder),
                             ("Remove from this list (keeps the file)",
                              self.remove)):
            menu.addAction(text, lambda s=signal: s.emit(entry))
        menu.exec(self.mapToGlobal(pos))
