"""
calibrate.py
------------
Command-line way to teach the app your chess.com piece theme.

Take a screenshot of the STARTING position (before the first move) with the
piece set and board you normally use, then run:

    python scripts/calibrate.py --image my_start.png --name chesscom-neo

The theme is saved to data/themes/<name>.npz and is used automatically by
the app and by scripts/analyse.py.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chess_coach.board_detector import BoardNotFoundError, find_board, load_image  # noqa: E402
from chess_coach.config import THEMES_DIR  # noqa: E402
from chess_coach.piece_recognizer import CalibrationError, calibrate_theme, save_theme  # noqa: E402


def parse_args() -> argparse.Namespace:
    """
    Read the command-line options.

    Returns:
        Parsed arguments with `image` and `name`.
    """
    parser = argparse.ArgumentParser(description="Learn a piece theme from a starting-position screenshot.")
    parser.add_argument("--image", required=True, help="Screenshot of the starting position.")
    parser.add_argument("--name", required=True, help="Name for the theme, e.g. chesscom-neo.")
    return parser.parse_args()


def main() -> int:
    """
    Run calibration.

    Returns:
        Process exit code (0 = success).
    """
    args = parse_args()
    try:
        detected = find_board(load_image(args.image))
        theme = calibrate_theme(detected.image, args.name)
    except (ValueError, BoardNotFoundError, CalibrationError) as exc:
        print(f"Calibration failed: {exc}")
        return 1

    path = save_theme(theme, THEMES_DIR)
    side = "White" if theme.white_at_bottom else "Black"
    coords = "found" if theme.rank_label_bottom is not None else "not found"
    print(f"Board found ({detected.method}, score {detected.score:.2f}).")
    print(f"{side} was at the bottom. Board coordinates: {coords}.")
    print(f"Theme saved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
