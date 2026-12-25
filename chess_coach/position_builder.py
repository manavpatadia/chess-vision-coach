"""
position_builder.py
-------------------
Turns the 8x8 grid read from the screenshot into a real chess position
(python-chess Board) that Stockfish can analyse.

A screenshot shows where the pieces are, but not everything a position needs.
This module fills in the missing parts:

    Orientation   Is White at the bottom or was the board flipped?
                  1. compare the coordinate in the corner of the bottom-left
                     square with the ones learned during calibration ("1" vs "8")
                  2. otherwise look at where the pawns and kings are
    Side to move  chess.com highlights the two squares of the last move. The
                  piece standing on one of them is the one that just moved, so
                  the other side is to move.
    Castling      allowed when king and rook are still on their home squares
                  (the screenshot cannot show whether they moved and came back).
    En passant    taken from the last move when it was a two-square pawn push.

It also checks the result with chess rules and explains any problem in plain
words, so the user knows which square to fix.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

from dataclasses import dataclass, field

import chess
import numpy as np

from .board_detector import PARITY, cell_background_colors
from .piece_recognizer import EMPTY, SquareReading, Theme, corner_label_mask, label_similarity

AUTO = "auto"


@dataclass
class BuiltPosition:
    """
    A position ready for analysis, plus how each missing detail was decided.

    Attributes:
        board: The position. Check `problems` before analysing it.
        white_at_bottom: True if White is at the bottom of the screenshot.
        orientation_reason: Short explanation of how orientation was decided.
        side_reason: Short explanation of how the side to move was decided.
        last_move: Last move guessed from the highlighted squares, or None.
        highlighted: Screen squares (row, col) that looked highlighted.
        notes: Automatic corrections worth telling the user about.
        problems: Rule violations that must be fixed before analysis. Empty
            list means the position is legal.
    """

    board: chess.Board
    white_at_bottom: bool
    orientation_reason: str
    side_reason: str
    last_move: chess.Move | None = None
    highlighted: list[tuple[int, int]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """True when the position has no rule violations."""
        return not self.problems


# --------------------------------------------------------------------------
# Screen <-> board coordinates
# --------------------------------------------------------------------------

def screen_to_square(row: int, col: int, white_at_bottom: bool) -> chess.Square:
    """
    Convert a square position on screen to a chess square.

    Args:
        row: Row on screen, 0 = top.
        col: Column on screen, 0 = left.
        white_at_bottom: Board orientation.

    Returns:
        python-chess square index (0 = a1 ... 63 = h8).
    """
    if white_at_bottom:
        return chess.square(col, 7 - row)
    return chess.square(7 - col, row)


def square_to_screen(square: chess.Square, white_at_bottom: bool) -> tuple[int, int]:
    """
    Convert a chess square to its (row, col) on screen.

    Args:
        square: python-chess square index.
        white_at_bottom: Board orientation.

    Returns:
        (row, col) with row 0 at the top of the screen.
    """
    file, rank = chess.square_file(square), chess.square_rank(square)
    if white_at_bottom:
        return 7 - rank, file
    return rank, 7 - file


# --------------------------------------------------------------------------
# Orientation
# --------------------------------------------------------------------------

def guess_orientation(grid: list[str], board_img: np.ndarray, theme: Theme) -> tuple[bool, str]:
    """
    Decide whether White is at the bottom of the screenshot.

    Args:
        grid: Squares as read from the screen (8 strings of 8 symbols).
        board_img: Straightened board image (used to read the coordinates).
        theme: The calibrated theme (holds the coordinate shapes it learned).

    Returns:
        (white_at_bottom, reason)
    """
    # 1) Coordinates. The bottom-left square shows "1" when White is at the
    #    bottom and "8" when the board is flipped.
    if theme.rank_label_bottom is not None and theme.rank_label_top is not None:
        bottom = corner_label_mask(board_img, 7, 0)
        top = corner_label_mask(board_img, 0, 0)
        same = label_similarity(bottom, theme.rank_label_bottom) + label_similarity(top, theme.rank_label_top)
        swapped = label_similarity(bottom, theme.rank_label_top) + label_similarity(top, theme.rank_label_bottom)
        if max(same, swapped) > 0.9 and abs(same - swapped) > 0.3:
            matches_calibration = same > swapped
            white_bottom = theme.white_at_bottom if matches_calibration else not theme.white_at_bottom
            return white_bottom, "read from the board coordinates"

    rows_of = {symbol: [r for r in range(8) for c in range(8) if grid[r][c] == symbol]
               for symbol in "PpKk"}

    # 2) Pawns. White pawns start low and move up the screen, so on average
    #    they sit below the black pawns.
    if rows_of["P"] and rows_of["p"]:
        white_avg, black_avg = np.mean(rows_of["P"]), np.mean(rows_of["p"])
        if abs(white_avg - black_avg) >= 0.5:
            return bool(white_avg > black_avg), "guessed from where the pawns are"

    # 3) Kings usually stay on their own half.
    if rows_of["K"] and rows_of["k"] and rows_of["K"][0] != rows_of["k"][0]:
        return bool(rows_of["K"][0] > rows_of["k"][0]), "guessed from where the kings are"

    return True, "could not tell, assumed White at the bottom"


# --------------------------------------------------------------------------
# Last move / side to move
# --------------------------------------------------------------------------

def find_highlighted_squares(board_img: np.ndarray) -> list[tuple[int, int]]:
    """
    Find squares whose background colour differs from the normal board colours
    (chess.com paints the last move's two squares yellow).

    Args:
        board_img: Straightened board image.

    Returns:
        List of (row, col) on screen.
    """
    rings = cell_background_colors(board_img)
    color_a = np.median(rings[~PARITY], axis=0)
    color_b = np.median(rings[PARITY], axis=0)
    contrast = float(np.linalg.norm(color_a - color_b))
    expected = np.where(PARITY[..., None], color_b, color_a)
    distance = np.linalg.norm(rings - expected, axis=2)
    threshold = max(18.0, 0.25 * contrast)
    return [(int(r), int(c)) for r, c in zip(*np.nonzero(distance > threshold), strict=True)]


def infer_last_move(grid: list[str], highlighted: list[tuple[int, int]],
                    white_at_bottom: bool) -> tuple[chess.Move | None, chess.Color | None]:
    """
    Work out the last move from the two highlighted squares.

    Args:
        grid: Squares as read from the screen.
        highlighted: Output of find_highlighted_squares().
        white_at_bottom: Board orientation.

    Returns:
        (move, colour that made it), or (None, None) when it is unclear.
    """
    if len(highlighted) != 2:
        return None, None
    occupied = [(r, c) for r, c in highlighted if grid[r][c] != EMPTY]
    if len(occupied) != 1:
        return None, None
    to_rc = occupied[0]
    from_rc = highlighted[0] if highlighted[1] == to_rc else highlighted[1]
    symbol = grid[to_rc[0]][to_rc[1]]
    mover = chess.WHITE if symbol.isupper() else chess.BLACK
    move = chess.Move(screen_to_square(*from_rc, white_at_bottom),
                      screen_to_square(*to_rc, white_at_bottom))
    return move, mover


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

_STATUS_MESSAGES = {
    chess.STATUS_EMPTY_BOARD: "The board is empty.",
    chess.STATUS_MISSING_KING: "A king is missing. Every position needs one white and one black king.",
    chess.STATUS_TOO_MANY_KINGS: "There is more than one king of the same colour.",
    chess.STATUS_TOO_MUCH_MATERIAL: "One side has more pieces or pawns than a real game allows.",
    chess.STATUS_PAWNS_ON_BACKRANK: "There is a pawn on the first or last rank.",
    chess.STATUS_OPPOSITE_CHECK: "The side that is NOT to move is in check, so the side to move is wrong.",
    chess.STATUS_IMPOSSIBLE_CHECK: "The check in this position could not happen in a real game.",
    chess.STATUS_INVALID_CASTLING_RIGHTS: "The castling rights do not match the king and rook positions.",
    chess.STATUS_INVALID_EP_SQUARE: "The en passant square is not possible here.",
    chess.STATUS_VARIANT: "This is not a standard chess position.",
}


def describe_problems(board: chess.Board) -> list[str]:
    """
    List every rule violation in a position in plain English.

    Args:
        board: Position to check.

    Returns:
        List of messages; empty when the position is legal.
    """
    status = board.status()
    return [message for flag, message in _STATUS_MESSAGES.items() if status & flag]


def finish_board(board: chess.Board) -> None:
    """
    Fill in castling rights and drop an impossible en passant square (in place).

    Castling is allowed wherever king and rook stand on their home squares.

    Args:
        board: Position to complete.
    """
    board.castling_rights = chess.BB_A1 | chess.BB_H1 | chess.BB_A8 | chess.BB_H8
    board.castling_rights = board.clean_castling_rights()
    if board.ep_square is not None and board.status() & chess.STATUS_INVALID_EP_SQUARE:
        board.ep_square = None


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------

def build_position(reading: SquareReading, board_img: np.ndarray, theme: Theme,
                   orientation: str = AUTO, side_to_move: str = AUTO) -> BuiltPosition:
    """
    Build a full, checked chess position from the squares read on screen.

    Args:
        reading: Output of piece_recognizer.read_squares().
        board_img: Straightened board image (for coordinates and highlights).
        theme: Theme used for reading (holds the learned coordinate shapes).
        orientation: "auto", "white" (White at the bottom) or "black".
        side_to_move: "auto", "white" or "black".

    Returns:
        BuiltPosition. When `problems` is not empty the board is not legal yet.
    """
    grid = reading.grid
    if orientation == AUTO:
        white_at_bottom, orientation_reason = guess_orientation(grid, board_img, theme)
    else:
        white_at_bottom, orientation_reason = orientation == "white", "set by you"

    board = chess.Board(None)
    for r in range(8):
        for c in range(8):
            if grid[r][c] != EMPTY:
                board.set_piece_at(screen_to_square(r, c, white_at_bottom),
                                   chess.Piece.from_symbol(grid[r][c]))

    highlighted = find_highlighted_squares(board_img)
    last_move, mover = infer_last_move(grid, highlighted, white_at_bottom)
    notes = list(reading.notes)

    if side_to_move != AUTO:
        board.turn = chess.WHITE if side_to_move == "white" else chess.BLACK
        side_reason = "set by you"
    elif mover is not None:
        board.turn = not mover
        side_reason = "read from the last-move highlight"
    else:
        board.turn = chess.WHITE if white_at_bottom else chess.BLACK
        side_reason = "no last-move highlight found, assumed the side at the bottom is to move"

    # En passant is only possible right after a two-square pawn push.
    if last_move is not None and mover is not None and mover != board.turn:
        moved = board.piece_at(last_move.to_square)
        same_file = chess.square_file(last_move.from_square) == chess.square_file(last_move.to_square)
        two_ranks = abs(chess.square_rank(last_move.from_square) - chess.square_rank(last_move.to_square)) == 2
        if moved is not None and moved.piece_type == chess.PAWN and same_file and two_ranks:
            board.ep_square = (last_move.from_square + last_move.to_square) // 2

    finish_board(board)

    # If the side that just moved is "in check", we picked the wrong side.
    if side_to_move == AUTO and board.status() & chess.STATUS_OPPOSITE_CHECK:
        board.turn = not board.turn
        board.ep_square = None
        side_reason = "switched, because the other side was in check"
        notes.append("Changed the side to move: the other side was in check.")

    return BuiltPosition(
        board=board,
        white_at_bottom=white_at_bottom,
        orientation_reason=orientation_reason,
        side_reason=side_reason,
        last_move=last_move,
        highlighted=highlighted,
        notes=notes,
        problems=describe_problems(board),
    )


def board_from_fen(fen: str) -> tuple[chess.Board | None, list[str]]:
    """
    Parse a FEN typed or edited by the user.

    Args:
        fen: FEN string.

    Returns:
        (board, problems). Board is None when the FEN cannot be parsed.
    """
    try:
        board = chess.Board(fen.strip())
    except ValueError as exc:
        return None, [f"That FEN could not be read: {exc}"]
    return board, describe_problems(board)
