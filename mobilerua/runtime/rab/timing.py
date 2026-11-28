"""Local monotonic timing; these records are never policy observations."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import time


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


@contextmanager
def span(path, name, **fields):
    began = time.monotonic()
    status = 'completed'
    try:
        yield
    except BaseException:
        status = 'failed'
        raise
    finally:
        append(path, dict(phase=name, elapsed_s=time.monotonic() - began,
                         status=status, **fields))


class PhaseTimer:
    """Nonoverlapping phases of one coordinator, including its cleanup."""

    def __init__(self, path, *, started=None):
        self.path = Path(path)
        self.started = time.monotonic() if started is None else started
        self.name = 'preflight'

    def enter(self, name):
        now = time.monotonic()
        if self.name is not None:
            append(self.path, dict(phase=self.name, elapsed_s=now - self.started,
                                   finished_utc=datetime.now(timezone.utc).isoformat()))
        self.name, self.started = name, now

    def finish(self):
        self.enter(None)
