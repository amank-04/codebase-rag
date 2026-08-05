import logging
import sys


def setup_logging():
    """Configures basic logging for the entire application."""
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
        level=logging.INFO,
    )


def get_logger(name: str) -> logging.Logger:
    """Returns a standard Python logger instance."""
    return logging.getLogger(name)
