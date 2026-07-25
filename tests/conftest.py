"""Test configuration and fixtures."""

import logging
import sys

# Silence all loggers during tests
logging.disable(logging.CRITICAL)

# Ensure the project root is on sys.path
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
