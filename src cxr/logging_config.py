"""
Logging configuration for the experimental pipeline.

Provides structured, level-aware logging to both console and file.
Replaces all print() statements with proper Python logging, which:
  1. Adds timestamps for experiment tracking
  2. Supports log levels (DEBUG/INFO/WARNING/ERROR)
  3. Writes to file for reproducibility auditing
  4. Can be silenced or redirected without code changes
"""

__all__ = ["setup_logging", "get_logger"]


import logging
import os
import sys
from datetime import datetime


def setup_logging(log_dir: str = ".", level: int = logging.INFO,
                  experiment_name: str = "experiment") -> logging.Logger:
    """
    Configure root logger with console and file handlers.

    Args:
        log_dir: Directory for log files
        level: Logging level (default: INFO)
        experiment_name: Prefix for log filename

    Returns:
        Configured logger instance
    """
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"{experiment_name}_{timestamp}.log")

    # Create logger
    logger = logging.getLogger("cxr_experiment")
    logger.setLevel(level)

    # Prevent duplicate handlers on repeated calls
    if logger.handlers:
        logger.handlers.clear()

    # Console handler: clean, concise format
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_fmt = logging.Formatter("%(message)s")
    console_handler.setFormatter(console_fmt)

    # File handler: full detail with timestamps
    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(file_fmt)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.info(f"Logging initialised: {log_file}")
    return logger


def get_logger() -> logging.Logger:
    """Retrieve the experiment logger. Call setup_logging() first."""
    logger = logging.getLogger("cxr_experiment")
    if not logger.handlers:
        # Fallback: basic console logging if setup_logging wasn't called
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        logger = logging.getLogger("cxr_experiment")
    return logger
