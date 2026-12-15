
"""Centralized application configuration."""

import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


def get_required_env(name: str) -> str:
    """Read a required environment variable."""
    value = os.getenv(name, "").strip()

    if not value:
        raise RuntimeError(
            f"Missing environment variable: {name}"
        )

    return value


def get_positive_int(name: str, default: int) -> int:
    """Read and validate a positive integer setting."""
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid integer configuration: {name}"
        ) from exc

    if value <= 0:
        raise RuntimeError(
            f"{name} must be strictly positive."
        )

    return value


MAX_FILE_SIZE = (
    get_positive_int("MAX_FILE_SIZE_MB", 10)
    * 1024 * 1024
)

EMBEDDING_DIMENSION = get_positive_int(
    "EMBEDDING_DIMENSION", 384
)

MONGO_TIMEOUT_MS = get_positive_int(
    "MONGO_TIMEOUT_MS", 5000
)

SUPPORTED_FORMATS = frozenset({".pdf", ".txt"})

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
