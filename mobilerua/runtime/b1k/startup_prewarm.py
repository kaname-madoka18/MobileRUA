"""Overlap isolated navigation compilation with simulator initialization."""
from contextlib import contextmanager
import os
import signal
import subprocess


_pending = None


def wait_navigation_prewarm():
    """Preserve the startup gate before the first controller observation."""
    if _pending is not None:
        returncode = _pending.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, _pending.args)


@contextmanager
def background_navigation_prewarm(command):
    global _pending
    if command is None:
        yield
        return
    if _pending is not None:
        raise RuntimeError('Navigation prewarm is already active')
    process = subprocess.Popen(command, start_new_session=True)
    _pending = process
    try:
        try:
            yield
        except SystemExit as error:
            # Isaac can terminate the entry with SystemExit(0). A failed
            # precompile must still retain subprocess.run(check=True) semantics.
            if error.code in (None, 0):
                wait_navigation_prewarm()
            raise
        wait_navigation_prewarm()
    finally:
        try:
            if process.poll() is None:
                # The helper owns a cuRobo child too. Stop its whole process
                # group when simulator initialization fails or is interrupted.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
        finally:
            _pending = None
