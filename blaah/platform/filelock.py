"""Cross-platform advisory session lock using a dedicated `.active.lock` file.

Using `.active.lock` instead of locking `meeting.json` keeps `meeting.json` readable on
Windows and ensures the lock file can be released and removed before renaming the folder.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

LOCK_FILENAME = ".active.lock"


def _lock_fd(fd: int, blocking: bool = False) -> None:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
        msvcrt.locking(fd, mode, 1)
    else:
        import fcntl

        flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        fcntl.flock(fd, flags)


def _unlock_fd(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass


class SessionLock:
    """Exclusive lock held by an active meeting session."""

    def __init__(self, folder: Path):
        self.path = folder / LOCK_FILENAME
        self._fd: int | None = None
        self.acquire()

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            _lock_fd(fd, blocking=False)
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"1")
        except Exception:
            os.close(fd)
            raise
        self._fd = fd

    def close(self) -> None:
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            _unlock_fd(fd)
        finally:
            try:
                os.close(fd)
            except OSError:
                pass
        for _ in range(3):
            try:
                self.path.unlink(missing_ok=True)
                return
            except PermissionError:
                time.sleep(0.05)
            except OSError:
                return

    def __enter__(self) -> "SessionLock":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


def is_locked(folder: Path) -> bool:
    """Return True if another process currently holds `.active.lock` in `folder`."""
    lock_path = folder / LOCK_FILENAME
    if not lock_path.exists():
        return False
    try:
        fd = os.open(lock_path, os.O_RDWR)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        _lock_fd(fd, blocking=False)
        _unlock_fd(fd)
        return False
    except OSError:
        return True
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
