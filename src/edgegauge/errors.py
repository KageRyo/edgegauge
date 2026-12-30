"""Errors that are safe to show to a user."""

from __future__ import annotations

import unicodedata
from typing import Any


class EdgeGaugeError(Exception):
    """An expected failure with a stable code, a readable message and an HTTP status."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


def readable(text: str, limit: int = 500) -> str:
    """Text from a model file or a native library: one short line without control characters.

    Such text ends up in terminals, logs and CI output, which act on escape sequences.
    """
    line = " ".join(text[: 10 * limit].split())[:limit]
    return "".join("\N{REPLACEMENT CHARACTER}" if is_control(c) else c for c in line)


def without_paths(text: str, task: dict[str, Any]) -> str:
    """Errors are stored and exported. Where the files of a task lie is nobody else's business."""
    files = {"path": "the model file", "output": "the engine file", "answers": "a temporary file"}
    for key, name in files.items():
        text = text.replace(task.get(key) or "\0", name)
    return text


def is_control(character: str) -> bool:
    """Characters that steer a terminal or change the order in which text is shown."""
    return (
        unicodedata.category(character) in {"Cc", "Cs", "Zl", "Zp"}
        or "\u202a" <= character <= "\u202e"
        or "\u2066" <= character <= "\u2069"
    )


def not_found(kind: str, ident: str) -> EdgeGaugeError:
    return EdgeGaugeError("not_found", f"No {kind} matches '{ident}'.", status=404)
