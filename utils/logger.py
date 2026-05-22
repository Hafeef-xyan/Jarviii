# utils/logger.py
import logging
import os
from logging.handlers import RotatingFileHandler
from config import LOG_CONFIG
import sys

def setup_logger(name: str) -> logging.Logger:
    """
    Call this at the top of every module like:
        from utils.logger import setup_logger
        logger = setup_logger(__name__)
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if called multiple times
    if logger.handlers:
        return logger

    logger.setLevel(LOG_CONFIG["log_level"])

    # ── Console Handler ───────────────────────────────────────────────────────
    console = logging.StreamHandler(
    stream=open(sys.stdout.fileno(), mode='w', encoding='utf-8', buffering=1)
)
    console.setLevel(LOG_CONFIG["log_level"])
    console.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    ))

    # ── File Handler (rotating) ───────────────────────────────────────────────
    log_path = os.path.join(LOG_CONFIG["log_dir"], "jarvis.log")
    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=LOG_CONFIG["max_bytes"],
        backupCount=LOG_CONFIG["backup_count"],
        encoding="utf-8"
    )
    file_handler.setLevel(LOG_CONFIG["log_level"])
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    ))

    logger.addHandler(console)
    logger.addHandler(file_handler)

    return logger