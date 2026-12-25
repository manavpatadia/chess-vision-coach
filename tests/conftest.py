"""
conftest.py
-----------
Shared pytest fixtures and the facts we know about the bundled samples.

The expected positions below are exactly the ones scripts/make_samples.py
draws, so every test can compare what the app reads with the truth.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chess_coach.board_detector import load_image  # noqa: E402
from chess_coach.config import SAMPLES_DIR, THEMES_DIR  # noqa: E402
from chess_coach.engine import find_stockfish  # noqa: E402
from chess_coach.piece_recognizer import load_theme  # noqa: E402

# sample file -> (board placement, side to move, White at the bottom?)
SAMPLE_POSITIONS = {
    "start_position.png": ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "w", True),
    "white_mate_in_one.png": ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR", "w", True),
    "black_defend_threat.png": ("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR", "b", False),
    "white_discovered_check.png": ("rnbqkb1r/pppp1ppp/5n2/4N3/8/8/PPPPQPPP/RNB1KB1R", "w", True),
    "phone_photo_of_screen.jpg": ("rnbqkb1r/pppp1ppp/5n2/4N3/8/8/PPPPQPPP/RNB1KB1R", "w", True),
}

# Where the board sits inside the screenshot samples: (left, top, size).
SAMPLE_BOARD_BOXES = {
    "start_position.png": (220, 160, 640),
    "white_mate_in_one.png": (220, 160, 640),
    "black_defend_threat.png": (220, 180, 600),
    "white_discovered_check.png": (220, 200, 560),
}

STOCKFISH = find_stockfish()
needs_stockfish = pytest.mark.skipif(STOCKFISH is None, reason="Stockfish is not installed")


@pytest.fixture(scope="session")
def sample_theme():
    """The bundled theme that matches the sample images."""
    return load_theme(THEMES_DIR / "sample-theme.npz")


@pytest.fixture(scope="session")
def sample_images():
    """All sample images, loaded once: {file name: BGR image}."""
    return {name: load_image(SAMPLES_DIR / name) for name in SAMPLE_POSITIONS}
