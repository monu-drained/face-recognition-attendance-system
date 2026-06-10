"""
logger.py
Centralised logging configuration.
"""

import logging
import os

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes to both the console and a rotating file."""
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(logging.DEBUG)

        # Console handler — INFO and above
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))

        # File handler — DEBUG and above
        fh = logging.FileHandler(os.path.join(LOG_DIR, "system.log"))
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(
            logging.Formatter("%(asctime)s  %(name)s  [%(levelname)s]  %(message)s")
        )

        logger.addHandler(ch)
        logger.addHandler(fh)

    return logger
