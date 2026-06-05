from __future__ import annotations

from contextlib import contextmanager
import ctypes
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


@contextmanager
def singleton_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if not _acquire_lock(lock_path):
        yield False
        return
    try:
        yield True
    finally:
        try:
            if _read_pid(lock_path) == os.getpid():
                lock_path.unlink(missing_ok=True)
        except Exception:
            pass


def _acquire_lock(lock_path: Path) -> bool:
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            existing_pid = _read_pid(lock_path)
            if existing_pid and existing_pid != os.getpid() and _pid_running(existing_pid):
                logger.warning("another monitor instance is already running", extra={"_pid": existing_pid})
                return False
            try:
                lock_path.unlink(missing_ok=True)
            except Exception:
                logger.warning("could not remove stale monitor lock", extra={"_path": str(lock_path)})
                return False
            continue
        with os.fdopen(fd, "w", encoding="ascii") as handle:
            handle.write(str(os.getpid()))
        return True


def _read_pid(path: Path) -> int | None:
    try:
        value = path.read_text(encoding="ascii").strip()
        return int(value) if value else None
    except Exception:
        return None


def _pid_running(pid: int) -> bool:
    if os.name == "nt":
        return _pid_running_windows(pid)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _pid_running_windows(pid: int) -> bool:
    try:
        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return False
        exit_code = ctypes.c_ulong()
        still_active = 259
        try:
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == still_active
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    except Exception:
        return False
