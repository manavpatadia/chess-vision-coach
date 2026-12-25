"""
config.py
---------
Central place for every setting the project reads from the environment.

Values come from (in this order of priority):
    1. real environment variables
    2. a `.env` file in the project root (see `.env.example`)
    3. the defaults written below

Keeping all of this in one module means the rest of the code never calls
os.getenv() directly, and the README can document each setting in one table.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root = the folder that contains app.py, README.md, data/, engines/ ...
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env once, when the package is first imported. override=False means a
# variable that is already set in the shell wins over the value in .env.
load_dotenv(PROJECT_ROOT / ".env", override=False)

THEMES_DIR = PROJECT_ROOT / "data" / "themes"
SAMPLES_DIR = PROJECT_ROOT / "samples"
ENGINES_DIR = PROJECT_ROOT / "engines"

# The theme that ships with the repo. It matches the images in samples/.
DEFAULT_THEME_NAME = "sample-theme"


def _read_float(name: str, default: float) -> float:
    """
    Read a float environment variable, falling back to `default`.

    Args:
        name: Name of the environment variable, e.g. "ENGINE_THINK_TIME".
        default: Value to use when the variable is missing or not a number.

    Returns:
        The parsed float, or `default`.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _read_int(name: str, default: int) -> int:
    """
    Read an integer environment variable, falling back to `default`.

    Args:
        name: Name of the environment variable, e.g. "ENGINE_THREADS".
        default: Value to use when the variable is missing or not an integer.

    Returns:
        The parsed int, or `default`.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """
    All runtime settings in one immutable object.

    Attributes:
        engine_choice: Default engine, "stockfish" or "shatranj" (our own).
        stockfish_path: Path to the Stockfish executable. Empty string means
            "search for it automatically" (see engine.find_stockfish).
        think_time: Seconds Stockfish spends on the main analysis.
        engine_threads: CPU threads Stockfish may use.
        engine_hash_mb: Size of Stockfish's hash table in MB.
        gemini_api_key: Google AI Studio key. Empty string disables Gemini and
            the app uses the built-in explanation writer instead.
        gemini_model: Gemini model id. The default "gemini-flash-latest" is an
            alias Google moves to each new Flash release, so it keeps working
            when older model ids are retired.
    """

    engine_choice: str
    stockfish_path: str
    think_time: float
    engine_threads: int
    engine_hash_mb: int
    gemini_api_key: str
    gemini_model: str


def load_settings() -> Settings:
    """
    Build a Settings object from the environment.

    Returns:
        Settings with every value filled in (defaults where needed).
    """
    engine = os.getenv("CHESS_ENGINE", "").strip().lower()
    return Settings(
        engine_choice=engine if engine in ("stockfish", "shatranj") else "stockfish",
        stockfish_path=os.getenv("STOCKFISH_PATH", "").strip(),
        think_time=max(0.1, _read_float("ENGINE_THINK_TIME", 2.0)),
        engine_threads=max(1, _read_int("ENGINE_THREADS", 2)),
        engine_hash_mb=max(16, _read_int("ENGINE_HASH_MB", 128)),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "").strip() or "gemini-flash-latest",
    )
