"""Cross-platform exclusive file locking (flock on POSIX, msvcrt on Windows)."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import BinaryIO, Iterator

from .advisor import DeclarationError

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore[assignment]


def lock_kind(label: str) -> str:
    """Return the available file lock backend ('flock' or 'msvcrt'), or raise DeclarationError."""
    if fcntl is not None:
        return "flock"
    if msvcrt is not None:
        return "msvcrt"
    raise DeclarationError(f"no file lock available for the {label}")


@contextlib.contextmanager
def locked_file(path: str | Path, label: str) -> Iterator[BinaryIO]:
    """Open path in binary read/append mode under an exclusive file lock.

    The binary file object is closed before the lock is released so buffered
    bytes can never be flushed outside the lock.
    """
    kind = lock_kind(label)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
    fd = os.open(Path(path), flags, 0o666)
    locked = False
    in_flight_exc = False
    try:
        if kind == "flock":
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
            except OSError as exc:
                raise DeclarationError(f"could not lock the {label}: {exc}") from exc
        else:
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            except OSError as exc:
                raise DeclarationError(f"could not lock the {label}: {exc}") from exc
        locked = True
        with open(fd, "a+b", closefd=False) as f:
            yield f
    except BaseException:
        in_flight_exc = True
        raise
    finally:
        try:
            if locked:
                if kind == "flock":
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError as exc:
                        if not in_flight_exc:
                            raise DeclarationError(
                                f"could not unlock the {label}: {exc}"
                            ) from exc
                else:
                    try:
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    except OSError as exc:
                        if not in_flight_exc:
                            raise DeclarationError(
                                f"could not unlock the {label}: {exc}"
                            ) from exc
        finally:
            os.close(fd)
