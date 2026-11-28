"""Read atomically replaced files across shared-filesystem clients."""
import errno
import os
from pathlib import Path
import time


def _refresh_parent(path):
    """Consume READDIR, including ancestors hiding a newly created parent."""
    directory = path.parent
    missing = []
    while True:
        try:
            with os.scandir(directory) as entries:
                for _ in entries:
                    pass
            break
        except FileNotFoundError:
            if directory.parent == directory:
                raise
            missing.append(directory)
            directory = directory.parent
    for directory in reversed(missing):
        with os.scandir(directory) as entries:
            for _ in entries:
                pass


def read_text(path, *, refresh_parent=False):
    """Reopen on transient ESTALE; preserve missing, corrupt and denied input.

    A remote atomic rename can retire an inode after a reader resolves its
    path. Retrying the read obtains the current inode without reusing partial
    data or repeating a write, model call, or physical action.

    Live control readers may refresh the parent first: NFS can cache a missing
    directory entry even after another client has created the file. Ordinary
    asset and archive reads keep their existing behavior by default.
    """
    path = Path(path)
    for attempt in range(5):
        try:
            if refresh_parent:
                _refresh_parent(path)
            return path.read_text()
        except OSError as error:
            if error.errno != errno.ESTALE or attempt == 4:
                raise
            time.sleep(.05 * (attempt + 1))
