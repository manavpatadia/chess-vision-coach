"""
shatranj
--------
Shatranj is this project's own chess engine, named after the Persian/Indian
ancestor of modern chess.

    search.py   iterative-deepening alpha-beta search (pure Python)
    nnue.py     small NNUE-style neural network evaluation (numpy)
    uci.py      Universal Chess Interface, so any chess GUI or python-chess
                can use it exactly like Stockfish
    weights/    trained network weights (see training/)

Run it as a UCI engine with:
    python -m chess_coach.shatranj

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import sys

NAME = "Shatranj"
VERSION = "1.0"
AUTHOR = "Manav Patadia"


def uci_command() -> list[str]:
    """
    Command that starts Shatranj as a UCI engine with the current Python.

    Returns:
        Argument list for subprocess / python-chess popen_uci().
    """
    return [sys.executable, "-m", "chess_coach.shatranj"]
