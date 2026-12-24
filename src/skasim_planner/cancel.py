"""Stop a calculation whose result nobody is waiting for any more."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_STOP: ContextVar[threading.Event | None] = ContextVar("stop", default=None)


class Cancelled(Exception):
    """The request that asked for this calculation is gone."""


@contextmanager
def cancellable(stop: threading.Event) -> Iterator[None]:
    """Let `check_cancelled` stop the code run here (and in the thread it starts) with `stop`."""
    token = _STOP.set(stop)
    try:
        yield
    finally:
        _STOP.reset(token)


def check_cancelled() -> None:
    """Call between the slow steps of a calculation, never while others wait for its result."""
    stop = _STOP.get()
    if stop is not None and stop.is_set():
        raise Cancelled
