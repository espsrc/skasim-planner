"""Error messages for people: no pydantic dump and no quoted KeyError."""

from __future__ import annotations

import json

from pydantic import ValidationError

_MAX_FIELD_ERRORS = 3


def error_text(exc: BaseException) -> str:
    """One readable line for an exception that is shown to the user."""
    if isinstance(exc, ValidationError):
        parts = []
        for error in exc.errors(include_url=False, include_context=False, include_input=False):
            where = ""
            for key in error["loc"]:
                where += f"[{key}]" if isinstance(key, int) else f".{key}" if where else str(key)
            message = error["msg"].removeprefix("Value error, ").removeprefix("Assertion failed, ")
            parts.append(f"{where}: {message}" if where else message)
        shown = "; ".join(parts[:_MAX_FIELD_ERRORS])
        hidden = len(parts) - _MAX_FIELD_ERRORS
        return f"{shown}; and {hidden} more" if hidden > 0 else shown
    if isinstance(exc, json.JSONDecodeError):
        return f"Invalid JSON: {exc}"
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    return str(exc) or type(exc).__name__
