"""Cross-process exclusive lock for model compilation."""

from __future__ import annotations

import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from stochmod.log import get_logger

logger = get_logger("build_lock")

LOCK_DIR_NAME = ".compile.lock"
OWNER_FILE = "owner.json"
POLL_INTERVAL_S = 0.25
# Generous ceiling for a single compile; stale locks older than this are cleared.
STALE_LOCK_TIMEOUT_S = 6 * 60 * 60
# Incomplete locks (mkdir succeeded, owner.json not yet written / rmtree raced)
# become stealable after this grace window.
INCOMPLETE_LOCK_GRACE_S = 2.0


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            process_query_limited_information = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(
                process_query_limited_information, False, int(pid)
            )
            if handle:
                ctypes.windll.kernel32.CloseHandle(handle)
                return True
            return False
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists but we cannot signal it.
        return True
    return True


def _read_owner(lock_dir: Path) -> dict[str, Any] | None:
    path = lock_dir / OWNER_FILE
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    return data if isinstance(data, dict) else None


def _write_owner(lock_dir: Path) -> None:
    payload = {"pid": os.getpid(), "started_at": time.time()}
    (lock_dir / OWNER_FILE).write_text(json.dumps(payload), encoding="utf-8")


def _lock_age_s(lock_dir: Path, owner: dict[str, Any] | None) -> float:
    if owner is not None:
        started = owner.get("started_at")
        if isinstance(started, (int, float)) and started > 0:
            return max(0.0, time.time() - float(started))
    try:
        return max(0.0, time.time() - lock_dir.stat().st_mtime)
    except OSError:
        return STALE_LOCK_TIMEOUT_S + 1.0


def _is_stale(lock_dir: Path) -> bool:
    owner = _read_owner(lock_dir)
    if owner is None:
        # Winner may still be writing owner.json; only steal after a short grace.
        return _lock_age_s(lock_dir, None) > INCOMPLETE_LOCK_GRACE_S

    try:
        pid = int(owner.get("pid", -1))
    except (TypeError, ValueError):
        pid = -1

    if not _pid_alive(pid):
        return True
    return _lock_age_s(lock_dir, owner) > STALE_LOCK_TIMEOUT_S


def _remove_lock(lock_dir: Path) -> None:
    # Windows can briefly keep a just-deleted directory visible; retry briefly.
    for _ in range(20):
        if not lock_dir.exists():
            return
        try:
            shutil.rmtree(lock_dir)
            return
        except OSError:
            time.sleep(0.05)
    shutil.rmtree(lock_dir, ignore_errors=True)


def acquire_compile_lock(
    cache_dir: Path,
    *,
    timeout: float | None = None,
    poll_interval: float = POLL_INTERVAL_S,
) -> Path:
    """Acquire an exclusive compile lock for ``cache_dir``.

    Uses an atomic mkdir of ``{cache_dir}/.compile.lock``. Waiters poll until
    the lock is released or becomes stale (dead owner PID / age timeout).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    lock_dir = cache_dir / LOCK_DIR_NAME
    deadline = None if timeout is None else (time.monotonic() + timeout)
    logged_wait = False

    while True:
        try:
            lock_dir.mkdir()
        except FileExistsError:
            if _is_stale(lock_dir):
                logger.warning("Removing stale compile lock at %s", lock_dir)
                _remove_lock(lock_dir)
                continue

            if not logged_wait:
                owner = _read_owner(lock_dir)
                logger.info(
                    "Waiting for another process to finish model compilation (%s)",
                    owner or lock_dir,
                )
                logged_wait = True

            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for compile lock: {lock_dir}"
                ) from None
            time.sleep(poll_interval)
            continue

        try:
            _write_owner(lock_dir)
        except Exception:
            _remove_lock(lock_dir)
            raise
        logger.debug("Acquired compile lock: %s", lock_dir)
        return lock_dir


def release_compile_lock(lock_dir: Path) -> None:
    """Release a lock previously returned by :func:`acquire_compile_lock`."""
    lock_dir = Path(lock_dir)
    if lock_dir.exists():
        logger.debug("Releasing compile lock: %s", lock_dir)
        _remove_lock(lock_dir)


@contextmanager
def compile_lock(
    cache_dir: Path,
    *,
    timeout: float | None = None,
    poll_interval: float = POLL_INTERVAL_S,
) -> Iterator[Path]:
    """Context manager around :func:`acquire_compile_lock` / :func:`release_compile_lock`."""
    lock_dir = acquire_compile_lock(
        cache_dir, timeout=timeout, poll_interval=poll_interval
    )
    try:
        yield lock_dir
    finally:
        release_compile_lock(lock_dir)
