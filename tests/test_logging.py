"""Tests for StochMod logging helpers."""

import logging

from stochmod.log import configure_logging, get_logger, timed_phase


def test_configure_logging_verbose_sets_debug(caplog):
    configure_logging(verbose=True)
    logger = get_logger("test")
    with caplog.at_level(logging.DEBUG, logger="stochmod.test"):
        logger.debug("debug-message")
    assert "debug-message" in caplog.text


def test_timed_phase_logs_elapsed(caplog):
    configure_logging(verbose=True)
    logger = get_logger("timed")
    with caplog.at_level(logging.INFO, logger="stochmod.timed"):
        with timed_phase("unit-test-phase", logger=logger):
            pass
    assert "Starting unit-test-phase" in caplog.text
    assert "Finished unit-test-phase" in caplog.text


def test_get_logger_uses_stochmod_namespace():
    configure_logging(verbose=False)
    logger = get_logger("child")
    assert logger.name == "stochmod.child"
    assert logging.getLogger("stochmod").level == logging.INFO
