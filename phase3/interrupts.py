from __future__ import annotations

import signal
import sys
import time
from datetime import datetime, timezone


class GracefulTermination(InterruptedError):
    """Raised at a safe boundary after SIGTERM or SIGINT is requested."""


_requested_signal: int | None = None
_started = time.monotonic()


def _handle_termination(signum: int, _frame) -> None:
    global _requested_signal
    _requested_signal = signum
    name = signal.Signals(signum).name
    elapsed = time.monotonic() - _started
    message = (
        f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] "
        f"Received {name}; stopping at the next durable checkpoint "
        f"(process elapsed={elapsed:.1f}s).\n"
    )
    sys.stderr.write(message)
    sys.stderr.flush()
    sys.stdout.flush()


def install_termination_handlers() -> None:
    signal.signal(signal.SIGTERM, _handle_termination)
    signal.signal(signal.SIGINT, _handle_termination)


def termination_requested() -> bool:
    return _requested_signal is not None


def requested_signal() -> int | None:
    return _requested_signal


def check_termination() -> None:
    if _requested_signal is not None:
        name = signal.Signals(_requested_signal).name
        raise GracefulTermination(f"termination requested by {name}")
