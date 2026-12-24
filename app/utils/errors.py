"""User-facing error types.

The application never shows a raw Python traceback to end users. Every
failure that a user can act on is converted into a ``UserFacingError`` with
a title, a plain-language explanation and a concrete suggestion.
"""
from __future__ import annotations


class UserFacingError(Exception):
    """An error with a human-readable explanation and a suggested fix."""

    def __init__(self, title: str, message: str, hint: str = ""):
        super().__init__(message)
        self.title = title
        self.message = message
        self.hint = hint

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.title}: {self.message}" + (f" ({self.hint})" if self.hint else "")


def describe_error(exc: BaseException) -> tuple[str, str, str]:
    """Return (title, message, hint) for an arbitrary exception.

    Known error classes are mapped to friendly wording; anything unexpected
    still gets the exception text so support can diagnose it.
    """
    message = str(exc) or type(exc).__name__
    text = message.lower()

    if "out of memory" in text or ("cuda" in text and "memory" in text):
        return ("Not enough graphics memory",
                "Your graphics card ran out of memory.",
                "Close games and other programs that use the card, try a "
                "smaller size, or pick a smaller model on the Models tab.")
    if isinstance(exc, ConnectionError) or "connection" in text \
            or "ssl" in text:
        return ("No connection",
                "The server could not be reached.",
                "Check your internet connection and firewall, then try again.")
    if isinstance(exc, PermissionError):
        return ("Windows won't allow that",
                f"No permission to use {exc.filename or 'that folder'}.",
                "Pick another folder, or close the program that has the file "
                "open.")
    if isinstance(exc, FileNotFoundError):
        return ("File not found",
                f"{exc.filename or message} isn't there anymore.",
                "It may have been moved, renamed or deleted.")
    if getattr(exc, "winerror", 0) == 112 or "no space left" in text:
        return ("The disk is full", "There is no room left to save this.",
                "Free up some space, or pick a folder on another drive.")
    return ("Something went wrong", message,
            "Try again. If it keeps happening, Help > Open log folder has the "
            "details.")
