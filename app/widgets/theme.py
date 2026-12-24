"""Colours and the style sheet. The only place that sets either."""
from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

BG = "#1f1d1b"
PANEL = "#292623"
FIELD = "#191715"
LINE = "#46403a"
TEXT = "#ece5da"
MUTED = "#a99f92"
ACCENT = "#c98a3d"
GOOD = "#8fb573"
WARN = "#e0b050"
BAD = "#e07a5f"

QSS = f"""
* {{ font-size: 13px; }}
QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {ACCENT};
    padding: 6px; }}
QMainWindow, QDialog, QWidget#page {{ background: {BG}; }}
QTabWidget::pane {{ border: 0; border-top: 1px solid {LINE}; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 10px 18px;
    border-bottom: 3px solid transparent; font-size: 14px; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom-color: {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:focus {{ color: {ACCENT}; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {LINE};
    border-radius: 6px; }}
QLabel#title {{ font-size: 15px; font-weight: 600; }}
QLabel#help {{ color: {MUTED}; }}
QLabel#good {{ color: {GOOD}; }}
QLabel#warn {{ color: {WARN}; }}
QLabel#bad {{ color: {BAD}; }}
QPushButton, QToolButton {{ background: #38332e; border: 1px solid {LINE};
    border-radius: 4px; padding: 6px 12px; color: {TEXT}; }}
QToolButton {{ padding: 5px 9px; }}
QPushButton:hover, QToolButton:hover {{ background: #453f38; }}
QPushButton:focus, QToolButton:focus {{ border-color: {ACCENT}; }}
QPushButton:disabled, QToolButton:disabled {{ color: #756d63;
    background: #2b2825; }}
QToolButton:checked {{ background: {ACCENT}; color: #1b1510; }}
QPushButton#primary {{ background: {ACCENT}; color: #1b1510;
    border-color: {ACCENT}; font-weight: 600; padding: 9px 16px; }}
QPushButton#primary:hover {{ background: #d99b4e; }}
QPushButton#primary:focus {{ border: 2px solid {TEXT}; }}
QPushButton#primary:disabled {{ background: #54493b; color: #978a79;
    border-color: #54493b; }}
QLineEdit, QPlainTextEdit, QTextBrowser, QComboBox, QListWidget {{ background: {FIELD}; color: {TEXT}; border: 1px solid {LINE};
    border-radius: 4px; padding: 5px; selection-background-color: {ACCENT};
    selection-color: #1b1510; }}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QListWidget:focus {{ border-color: {ACCENT}; }}
QListWidget::item {{ padding: 4px; }}
QListWidget::item:selected {{ background: #5a4526; color: {TEXT}; }}
QProgressBar {{ background: {FIELD}; border: 1px solid {LINE};
    border-radius: 4px; height: 10px; text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QScrollArea {{ border: 0; background: transparent; }}
QSpinBox, QDoubleSpinBox {{ min-height: 24px; }}
QStatusBar {{ background: {PANEL}; color: {MUTED}; }}
QStatusBar QLabel {{ padding: 2px 10px; }}
QStatusBar::item {{ border: 0; }}
QSplitter::handle {{ background: {LINE}; }}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in (
            (QPalette.Window, BG), (QPalette.WindowText, TEXT),
            (QPalette.Base, FIELD), (QPalette.AlternateBase, PANEL),
            (QPalette.Text, TEXT), (QPalette.Button, PANEL),
            (QPalette.ButtonText, TEXT), (QPalette.ToolTipBase, PANEL),
            (QPalette.ToolTipText, TEXT), (QPalette.Highlight, ACCENT),
            (QPalette.HighlightedText, "#1b1510"), (QPalette.Link, ACCENT),
            (QPalette.PlaceholderText, MUTED)):
        palette.setColor(role, QColor(color))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        palette.setColor(QPalette.Disabled, role, QColor("#756d63"))
    app.setPalette(palette)
    app.setStyleSheet(QSS)
