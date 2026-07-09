"""Logging helpers for StochMod build and simulation diagnostics."""

from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import contextmanager
from typing import Iterator

LOGGER_NAME = "stochmod"

_configured = False


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on", "debug"}


def verbose_enabled() -> bool:
    """Return whether verbose logging is active."""
    return logging.getLogger(LOGGER_NAME).isEnabledFor(logging.DEBUG)


def configure_logging(verbose: bool | None = None) -> None:
    """Configure the package logger.

    Verbose mode is enabled when ``verbose=True``, ``STOCHMOD_VERBOSE`` is set,
    or ``-v`` / ``--verbose`` appears in ``sys.argv``.
    """
    global _configured

    if verbose is None:
        verbose = _truthy(os.environ.get("STOCHMOD_VERBOSE")) or any(
            arg in {"-v", "--verbose"} for arg in sys.argv
        )

    logger = logging.getLogger(LOGGER_NAME)
    level = logging.DEBUG if verbose else logging.INFO
    logger.setLevel(level)
    logger.propagate = False

    if not _configured:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
        _configured = True
    else:
        for handler in logger.handlers:
            handler.setLevel(level)


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger under the StochMod namespace."""
    if not _configured:
        configure_logging()
    if name is None:
        return logging.getLogger(LOGGER_NAME)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


@contextmanager
def timed_phase(phase: str, *, logger: logging.Logger | None = None) -> Iterator[None]:
    """Log start/finish of a build phase with elapsed seconds."""
    log = logger or get_logger()
    log.info("Starting %s", phase)
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        log.info("Finished %s in %.3fs", phase, elapsed)
