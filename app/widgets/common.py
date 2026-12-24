"""Small building blocks shared by all tabs."""
from __future__ import annotations

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel, QMessageBox,
                               QProgressBar, QPushButton, QScrollArea,
                               QSizePolicy, QVBoxLayout, QWidget)

from ..utils.errors import UserFacingError, describe_error


def show_error(parent: QWidget, exc: BaseException) -> None:
    """Say what happened and what to do next. Never shows a traceback."""
    if isinstance(exc, UserFacingError):
        title, message, hint = exc.title, exc.message, exc.hint
    else:
        title, message, hint = describe_error(exc)
    box = QMessageBox(QMessageBox.Warning, title, f"<b>{title}</b>",
                      QMessageBox.Ok, parent)
    box.setInformativeText(message + (f"\n\n{hint}" if hint else ""))
    box.exec()


def ask(parent: QWidget, title: str, text: str, yes: str, no: str = "Cancel"
        ) -> bool:
    """A question whose buttons say what they do."""
    box = QMessageBox(QMessageBox.Question, title, text, parent=parent)
    accept = box.addButton(yes, QMessageBox.AcceptRole)
    box.addButton(no, QMessageBox.RejectRole)
    box.setDefaultButton(accept)
    box.exec()
    return box.clickedButton() is accept


def open_path(path) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def label(text: str = "", name: str = "") -> QLabel:
    """A wrapping label. Names: title, help, good, warn, bad."""
    widget = QLabel(text)
    widget.setWordWrap(True)
    if name:
        widget.setObjectName(name)
    return widget


def restyle(widget: QLabel, name: str, text: str) -> None:
    widget.setObjectName(name)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.setText(text)


def button(text: str, slot=None, tip: str = "", primary: bool = False
           ) -> QPushButton:
    widget = QPushButton(text)
    widget.setToolTip(tip)
    if primary:
        widget.setObjectName("primary")
    if slot is not None:
        widget.clicked.connect(lambda _checked=False: slot())
    return widget


def row(*widgets, stretch: bool = True) -> QHBoxLayout:
    layout = QHBoxLayout()
    layout.setSpacing(6)
    for widget in widgets:
        if isinstance(widget, QWidget):
            layout.addWidget(widget)
        else:
            layout.addLayout(widget)
    if stretch:
        layout.addStretch(1)
    return layout


class Card(QFrame):
    """A titled panel."""

    def __init__(self, title: str = "", help_text: str = ""):
        super().__init__()
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(14, 12, 14, 12)
        self.body.setSpacing(8)
        if title:
            self.body.addWidget(label(title, "title"))
        if help_text:
            self.body.addWidget(label(help_text, "help"))

    def add(self, *items) -> "Card":
        for item in items:
            if isinstance(item, QWidget):
                self.body.addWidget(item)
            else:
                self.body.addLayout(item)
        return self


def side_panel(*cards, width: int = 340) -> QScrollArea:
    """A scrolling column of cards for the side of a tab."""
    inner = QWidget()
    inner.setObjectName("page")
    layout = QVBoxLayout(inner)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(10)
    for card in cards:
        layout.addWidget(card)
    layout.addStretch(1)
    for box in inner.findChildren(QComboBox):
        # Long entries would push the whole panel wider than the window has.
        box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        box.setMinimumContentsLength(12)
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setWidget(inner)
    area.setFixedWidth(width)
    return area


class ProgressRow(QWidget):
    """What's happening, a bar and a Stop button. Hidden when idle."""

    stop_clicked = Signal()

    def __init__(self):
        super().__init__()
        self.text = label("")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.stop = button("Stop", self._stop, "Stops as soon as the current "
                           "step is done.")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.text)
        layout.addLayout(row(self.bar, self.stop, stretch=False))
        self.hide()

    def _stop(self) -> None:
        self.stop.setEnabled(False)
        self.text.setText("Stopping after this step...")
        self.stop_clicked.emit()

    def start(self, text: str) -> None:
        self.stop.setEnabled(True)
        self.update_progress(0, 0, text)
        self.show()

    def update_progress(self, done, total, text: str = "") -> None:
        """A total of 0 shows a moving bar, for work that can't be measured."""
        if not self.stop.isEnabled():
            return
        if total:
            # Byte counts don't fit in Qt's 32-bit range.
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(done * 1000 / total))
        else:
            self.bar.setRange(0, 0)
        if text:
            self.text.setText(text)

    def finish(self) -> None:
        self.hide()
