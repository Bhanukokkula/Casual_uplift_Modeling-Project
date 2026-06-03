"""Tests for src/logging_setup.py."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from src.logging_setup import setup_logging, get_logger


def test_get_logger_returns_logger():
    """get_logger should return a logging.Logger instance."""
    logger = get_logger("test.module")
    assert isinstance(logger, logging.Logger)
    assert logger.name == "test.module"


def test_setup_logging_sets_level():
    """setup_logging should configure root logger at requested level."""
    setup_logging(level=logging.DEBUG)
    root = logging.getLogger()
    assert root.level == logging.DEBUG
    # Reset to INFO for other tests
    setup_logging(level=logging.INFO)


def test_setup_logging_no_duplicate_handlers():
    """Calling setup_logging twice should not double handlers."""
    setup_logging()
    setup_logging()
    root = logging.getLogger()
    assert len(root.handlers) == 1


def test_setup_logging_file_handler(tmp_path: Path):
    """When log_file is provided, logs should be written to file."""
    log_file = str(tmp_path / "test.log")
    setup_logging(log_file=log_file)
    logger = get_logger("test.file")
    logger.info("test message")
    content = Path(log_file).read_text()
    assert "test message" in content
    # Reset to stdout only
    setup_logging()
