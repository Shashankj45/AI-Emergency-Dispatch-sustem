"""Structured logging configuration without exposing secrets."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from configs.settings import get_settings


def get_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """Return a configured logger with console and rotating file handlers."""
    settings = get_settings()
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    target_log = log_file or (settings.logs_dir / "app.log")
    target_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        target_log, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
