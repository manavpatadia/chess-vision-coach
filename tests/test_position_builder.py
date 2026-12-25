"""
test_position_builder.py
------------------------
Tests for orientation, side to move, castling, en passant and validation.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import chess
import numpy as np
import pytest

from chess_coach.board_detector import find_board
from chess_coach.piece_recognizer import SquareReading, read_squares
from chess_coach.position_builder import (board_from_fen, build_position, describe_problems, finish_board,
                                          infer_last_move, screen_to_square, square_to_screen)
from conftest import SAMPLE_POSITIONS


def build(sample_images, sample_theme, name, **kwargs):
    """Recognise a sample and build its position."""
    detected = find_board(sample_images[name])
    reading = read_squares(detected.image, sample_theme)
    return build_position(reading, detected.image, sample_theme, **kwargs)


@pytest.mark.parametrize("name", sorted(SAMPLE_POSITIONS))
def test_samples_build_the_right_position(sample_images, sample_theme, name):
    placement, turn, white_bottom = SAMPLE_POSITIONS[name]
    position = build(sample_images, sample_theme, name)
    assert position.is_valid
    assert position.board.board_fen() == placement
    assert position.board.turn == (turn == "w")
    assert position.white_at_bottom == white_bottom


def test_side_to_move_comes_from_last_move_highlight(sample_images, sample_theme):
    position = build(sample_images, sample_theme, "black_defend_threat.png")
    assert position.side_reason == "read from the last-move highlight"
    assert position.last_move == chess.Move.from_uci("d1h5")


def test_manual_overrides_win(sample_images, sample_theme):
    position = build(sample_images, sample_theme, "start_position.png", side_to_move="black")
    assert position.board.turn == chess.BLACK
    assert position.side_reason == "set by you"


def test_castling_rights_follow_king_and_rook_positions(sample_images, sample_theme):
    position = build(sample_images, sample_theme, "white_discovered_check.png")
    assert position.board.castling_xfen() == "KQkq"
    board = chess.Board("4k3/8/8/8/8/8/8/R3K1R1 w - - 0 1")
    finish_board(board)
    assert board.castling_xfen() == "Q"


def test_screen_square_roundtrip():
    for white_bottom in (True, False):
        for square in chess.SQUARES:
            assert screen_to_square(*square_to_screen(square, white_bottom), white_bottom) == square
    assert screen_to_square(7, 0, True) == chess.A1
    assert screen_to_square(7, 0, False) == chess.H8


class NoCoordinatesTheme:
    """Stand-in theme without learned coordinates (forces the pawn/king heuristics)."""

    rank_label_bottom = None
    rank_label_top = None
    white_at_bottom = True


def make_reading(grid: list[str]) -> SquareReading:
    """Wrap a hand-written grid as if the recogniser had produced it."""
    return SquareReading(grid=grid, confidence=np.ones((8, 8)), rankings=[], notes=[])


def test_en_passant_from_two_square_pawn_push(monkeypatch):
    grid = ["rnbqkbnr", "pppp.ppp", "........", "...Pp...",
            "........", "........", "PPP.PPPP", "RNBQKBNR"]
    highlighted = [(1, 4), (3, 4)]                    # e7 -> e5 on screen
    move, mover = infer_last_move(grid, highlighted, white_at_bottom=True)
    assert move == chess.Move.from_uci("e7e5")
    assert mover == chess.BLACK

    monkeypatch.setattr("chess_coach.position_builder.find_highlighted_squares", lambda _img: highlighted)
    position = build_position(make_reading(grid), np.zeros((512, 512, 3), np.uint8), NoCoordinatesTheme())
    assert position.white_at_bottom is True              # decided from the pawns
    assert position.board.turn == chess.WHITE
    assert position.board.ep_square == chess.E6
    assert chess.Move.from_uci("d5e6") in position.board.legal_moves


def test_wrong_side_to_move_is_corrected_automatically():
    # The white rook on e7 checks the black king. With no highlight the
    # builder first assumes White (the side at the bottom) is to move, which
    # is impossible, so it must switch to Black.
    grid = ["....k...", "....R...", "........", "........",
            "........", "........", "........", "....K..."]
    plain = np.full((512, 512, 3), 128, np.uint8)
    position = build_position(make_reading(grid), plain, NoCoordinatesTheme(), orientation="white")
    assert position.board.turn == chess.BLACK
    assert position.is_valid
    assert any("other side was in check" in note for note in position.notes)


def test_problems_are_explained_in_plain_words():
    board, problems = board_from_fen("8/8/8/8/8/8/8/8 w - - 0 1")
    assert board is not None
    assert any("empty" in p for p in problems)
    board, problems = board_from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKKNR w - - 0 1")
    assert any("more than one king" in p for p in problems)
    board, problems = board_from_fen("hello")
    assert board is None and "could not be read" in problems[0]
    assert describe_problems(chess.Board()) == []
