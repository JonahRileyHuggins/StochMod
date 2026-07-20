"""Tests for cross-process compile locking."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import pytest

from stochmod.build_lock import (
    LOCK_DIR_NAME,
    OWNER_FILE,
    acquire_compile_lock,
    compile_lock,
    release_compile_lock,
)
from stochmod.cache import is_cache_valid, library_path

DATA = Path(__file__).parent / "data"
DECAY = DATA / "decay.xml"


def test_compile_lock_exclusive_context(tmp_path):
    cache_dir = tmp_path / "model"
    with compile_lock(cache_dir) as lock_dir:
        assert lock_dir == cache_dir / LOCK_DIR_NAME
        assert lock_dir.is_dir()
        owner = json.loads((lock_dir / OWNER_FILE).read_text(encoding="utf-8"))
        assert owner["pid"] == os.getpid()
    assert not (cache_dir / LOCK_DIR_NAME).exists()


def test_incomplete_lock_without_owner_becomes_stale(tmp_path, monkeypatch):
    cache_dir = tmp_path / "incomplete"
    cache_dir.mkdir()
    lock_dir = cache_dir / LOCK_DIR_NAME
    lock_dir.mkdir()
    # No owner.json — should be stealable after the incomplete-lock grace.
    monkeypatch.setattr(
        "stochmod.build_lock.INCOMPLETE_LOCK_GRACE_S",
        0.05,
    )
    time.sleep(0.1)
    with compile_lock(cache_dir, timeout=2.0, poll_interval=0.05):
        assert (cache_dir / LOCK_DIR_NAME / OWNER_FILE).exists()
    assert not (cache_dir / LOCK_DIR_NAME).exists()


def test_stale_lock_with_dead_pid_is_cleared(tmp_path):
    cache_dir = tmp_path / "stale"
    cache_dir.mkdir()
    lock_dir = cache_dir / LOCK_DIR_NAME
    lock_dir.mkdir()
    (lock_dir / OWNER_FILE).write_text(
        json.dumps({"pid": 999_999_999, "started_at": time.time()}),
        encoding="utf-8",
    )

    with compile_lock(cache_dir, timeout=5.0, poll_interval=0.05):
        owner = json.loads(
            (cache_dir / LOCK_DIR_NAME / OWNER_FILE).read_text(encoding="utf-8")
        )
        assert owner["pid"] == os.getpid()

    assert not (cache_dir / LOCK_DIR_NAME).exists()


def test_acquire_timeout_while_held(tmp_path):
    cache_dir = tmp_path / "timeout"
    held = acquire_compile_lock(cache_dir)
    try:
        with pytest.raises(TimeoutError):
            acquire_compile_lock(cache_dir, timeout=0.3, poll_interval=0.05)
    finally:
        release_compile_lock(held)


def _lock_worker(cache_dir: str, hold_s: float, counter_path: str, queue: mp.Queue):
    """Acquire lock, bump a shared counter under exclusivity, hold briefly."""
    from stochmod.build_lock import compile_lock

    try:
        with compile_lock(Path(cache_dir), timeout=30.0, poll_interval=0.05):
            path = Path(counter_path)
            value = int(path.read_text(encoding="utf-8")) if path.exists() else 0
            # If two holders overlapped, another process could bump mid-sleep.
            time.sleep(hold_s)
            path.write_text(str(value + 1), encoding="utf-8")
        queue.put(("ok", os.getpid()))
    except Exception as exc:  # pragma: no cover - surfaced via queue
        queue.put(("err", f"{type(exc).__name__}: {exc}"))


def test_multiprocess_lock_serializes_critical_section(tmp_path):
    cache_dir = tmp_path / "mp-lock"
    counter_path = tmp_path / "counter.txt"
    n_workers = 4
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_lock_worker,
            args=(str(cache_dir), 0.15, str(counter_path), queue),
        )
        for _ in range(n_workers)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0

    results = [queue.get(timeout=1) for _ in range(n_workers)]
    assert all(status == "ok" for status, _ in results)
    assert int(counter_path.read_text(encoding="utf-8")) == n_workers
    assert not (cache_dir / LOCK_DIR_NAME).exists()


def _build_worker(sbml: str, cache_root: str, queue: mp.Queue):
    from stochmod.model_builder import build_model

    try:
        built = build_model(sbml, cache_root=Path(cache_root))
        queue.put(("ok", str(built)))
    except Exception as exc:  # pragma: no cover
        queue.put(("err", f"{type(exc).__name__}: {exc}"))


@pytest.mark.skipif(not DECAY.exists(), reason="decay.xml not available")
def test_multiprocess_build_model_single_library(tmp_path):
    """Cold-cache parallel builds should share one compiled library."""
    cache_root = tmp_path / "shared-cache"
    n_workers = 3
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_build_worker,
            args=(str(DECAY), str(cache_root), queue),
        )
        for _ in range(n_workers)
    ]
    for proc in procs:
        proc.start()
    try:
        for proc in procs:
            proc.join(timeout=120)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
                pytest.fail(f"worker {proc.pid} hung and was terminated")
            assert proc.exitcode == 0, f"worker failed with exitcode={proc.exitcode}"
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)

    results = [queue.get(timeout=5) for _ in range(n_workers)]
    errors = [msg for status, msg in results if status != "ok"]
    assert not errors, errors

    cache_dirs = {Path(msg) for status, msg in results if status == "ok"}
    assert len(cache_dirs) == 1
    cache_dir = next(iter(cache_dirs))
    assert is_cache_valid(cache_dir)
    assert library_path(cache_dir).exists()
    assert not (cache_dir / LOCK_DIR_NAME).exists()

    # Exactly one published library; no leftover process-unique temps.
    libs = list(cache_dir.glob("libmodel*"))
    published = library_path(cache_dir)
    assert published in libs
    temps = [p for p in libs if p != published and p.suffix == published.suffix]
    assert temps == []


@pytest.mark.skipif(not DECAY.exists(), reason="decay.xml not available")
def test_warm_cache_skips_lock(tmp_path):
    from stochmod.model_builder import build_model

    cache_root = tmp_path / "warm"
    first = build_model(DECAY, cache_root=cache_root)
    assert is_cache_valid(first)

    # Plant a held lock; warm-path must return without acquiring it.
    lock_dir = first / LOCK_DIR_NAME
    lock_dir.mkdir()
    (lock_dir / OWNER_FILE).write_text(
        json.dumps({"pid": os.getpid(), "started_at": time.time()}),
        encoding="utf-8",
    )
    try:
        second = build_model(DECAY, cache_root=cache_root)
        assert second == first
    finally:
        release_compile_lock(lock_dir)
