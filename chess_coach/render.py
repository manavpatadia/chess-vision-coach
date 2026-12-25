"""
render.py
---------
Draws the analysed position as an SVG image:

    green arrow  - the best move
    red arrow    - the opponent's main threat
    red squares  - your pieces that are hanging
    red glow     - your king, when it is in check

SVG keeps the board sharp at any size, Streamlit can show it directly, and
GitHub renders it inside the README.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

from collections.abc import Iterable

import chess
import chess.pgn
import chess.svg

# Same board colours as chess.com's default green theme, so the result looks
# familiar next to the original screenshot.
BOARD_COLORS = {
    "square light": "#eeeed2",
    "square dark": "#769656",
    "square light lastmove": "#f6f669",
    "square dark lastmove": "#baca2b",
}
DANGER_FILL = "#e5393566"


def board_svg(board: chess.Board, white_at_bottom: bool = True,
              best_move: chess.Move | None = None,
              threat_move: chess.Move | None = None,
              danger_squares: Iterable[chess.Square] = (),
              last_move: chess.Move | None = None,
              size: int = 440) -> str:
    """
    Render a position with arrows and highlights.

    Args:
        board: Position to draw.
        white_at_bottom: Draw from White's side (True) or Black's side (False).
        best_move: Drawn as a green arrow.
        threat_move: Drawn as a red arrow.
        danger_squares: Squares filled in red (hanging pieces).
        last_move: Squares of the previous move, highlighted in yellow.
        size: Width/height in pixels.

    Returns:
        SVG markup as a string.
    """
    arrows = []
    if threat_move is not None:
        arrows.append(chess.pgn.Arrow(threat_move.from_square, threat_move.to_square, color="red"))
    if best_move is not None:
        arrows.append(chess.pgn.Arrow(best_move.from_square, best_move.to_square, color="green"))

    king = board.king(board.turn)
    check_square = king if board.is_check() else None

    return chess.svg.board(
        board,
        orientation=chess.WHITE if white_at_bottom else chess.BLACK,
        arrows=arrows,
        fill={square: DANGER_FILL for square in danger_squares},
        lastmove=last_move,
        check=check_square,
        size=size,
        colors=BOARD_COLORS,
    )
