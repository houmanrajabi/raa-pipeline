"""
raa/logging_setup.py

Single function that configures the root logger once at startup.
Call setup_logging() at the top of run.py before anything else.
"""

import logging
from raa.config import LOG_FILE


def setup_logging(verbose: bool = False) -> logging.Logger:
    """
    Console  : INFO when verbose=False, DEBUG when verbose=True
    File     : DEBUG always — full trace for post-hoc debugging
    Format   : timestamp | level | message
    """
    level = logging.DEBUG if verbose else logging.INFO

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    # Console handler respects the verbose flag; file always gets DEBUG
    logging.getLogger().handlers[1].setLevel(level)

    # Suppress noisy HTTP debug logs from HuggingFace downloads
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

    return logging.getLogger("raa")


log = setup_logging()
