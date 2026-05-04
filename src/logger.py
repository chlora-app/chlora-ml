# src/logger.py
import logging
import sys

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(message)s"
)

logger = logging.getLogger("chlora-ml")