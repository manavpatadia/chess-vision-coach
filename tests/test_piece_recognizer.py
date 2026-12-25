"""
test_piece_recognizer.py
------------------------
Tests for theme calibration and reading the 64 squares.

Besides the bundled samples, one test draws boards in a completely
different style (font-based pieces, brown board, other highlight colour)
to prove that calibration really adapts to whatever piece set the user has.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import random
from pathlib import Path

import chess
import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from chess_coach.board_detector import find_board
from chess_coach.piece_recognizer import (CalibrationError, calibrate_theme, load_theme, read_squares,
                                          safe_theme_name, save_theme)
from chess_coach.position_builder import screen_to_square
from conftest import SAMPLE_POSITIONS


def expected_grid(board: chess.Board, white_at_bottom: bool) -> list[str]:
    """The 8 screen rows a correct reader should return for `board`."""
    rows = []
    for r in range(8):
        row = ""
        for c in range(8):
            piece = board.piece_at(screen_to_square(r, c, white_at_bottom))
            row += piece.symbol() if piece else "."
        rows.append(row)
    return rows


@pytest.mark.parametrize("name", sorted(SAMPLE_POSITIONS))
def test_reads_every_sample_perfectly(sample_images, sample_theme, name):
    placement, _, white_bottom = SAMPLE_POSITIONS[name]
    board = chess.Board(f"{placement} w - - 0 1")
    reading = read_squares(find_board(sample_images[name]).image, sample_theme)
    assert reading.grid == expected_grid(board, white_bottom)
    assert reading.notes == []


def test_calibration_learns_orientation_and_coordinates(sample_images):
    theme = calibrate_theme(find_board(sample_images["start_position.png"]).image, "t")
    assert theme.white_at_bottom is True
    assert len(theme.templates) == 32
    assert sorted(set(theme.labels)) == sorted("KQRBNPkqrbnp")
    assert theme.rank_label_bottom is not None


def test_calibration_works_from_flipped_board(sample_images):
    flipped = cv2.rotate(find_board(sample_images["start_position.png"]).image, cv2.ROTATE_180)
    theme = calibrate_theme(flipped, "flipped")
    assert theme.white_at_bottom is False


def test_calibration_rejects_a_game_position(sample_images):
    with pytest.raises(CalibrationError):
        calibrate_theme(find_board(sample_images["white_mate_in_one.png"]).image, "bad")


def test_theme_save_and_load_roundtrip(tmp_path, sample_theme):
    path = save_theme(sample_theme, tmp_path)
    loaded = load_theme(path)
    assert loaded.labels == sample_theme.labels
    assert np.allclose(loaded.templates, sample_theme.templates)
    assert loaded.white_at_bottom == sample_theme.white_at_bottom


@pytest.mark.parametrize("raw, clean", [
    ("My chess.com theme!", "my-chess-com-theme"),
    ("  Neo / Green  ", "neo-green"),
    ("!!!", "my-theme"),
])
def test_safe_theme_name(raw, clean):
    assert safe_theme_name(raw) == clean


def test_chess_rules_fix_a_second_king(sample_images, sample_theme):
    board_img = find_board(sample_images["start_position.png"]).image.copy()
    cell = board_img.shape[0] // 8
    # Copy the white king (e1, row 7 col 4) onto the empty square e4 (row 4 col 4).
    board_img[4 * cell:5 * cell, 4 * cell:5 * cell] = board_img[7 * cell:8 * cell, 4 * cell:5 * cell]
    reading = read_squares(board_img, sample_theme)
    assert sum(row.count("K") for row in reading.grid) == 1
    assert any("kings" in note for note in reading.notes)


# --------------------------------------------------------------------------
# A second, very different piece style drawn with a Unicode chess font
# --------------------------------------------------------------------------

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Apple Symbols.ttf",
    "C:/Windows/Fonts/seguisym.ttf",
]
FONT = next((f for f in FONT_CANDIDATES if Path(f).exists()), None)
FILLED = {chess.KING: "\u265A", chess.QUEEN: "\u265B", chess.ROOK: "\u265C",
          chess.BISHOP: "\u265D", chess.KNIGHT: "\u265E", chess.PAWN: "\u265F"}
OUTLINE = {chess.KING: "\u2654", chess.QUEEN: "\u2655", chess.ROOK: "\u2656",
           chess.BISHOP: "\u2657", chess.KNIGHT: "\u2658", chess.PAWN: "\u2659"}


def draw_font_board(board: chess.Board, size: int, white_at_bottom: bool,
                    last_move: chess.Move | None = None) -> np.ndarray:
    """Brown board, font pieces, coordinates and a greenish last-move highlight."""
    light, dark, highlight = (240, 217, 181), (181, 136, 99), (205, 210, 106)
    cell = size / 8
    image = Image.new("RGB", (size, size), light)
    draw = ImageDraw.Draw(image)
    piece_font = ImageFont.truetype(FONT, int(cell * 0.85))
    label_font = ImageFont.truetype(FONT, max(8, int(cell * 0.2)))
    marked = {last_move.from_square, last_move.to_square} if last_move else set()
    for r in range(8):
        for c in range(8):
            square = screen_to_square(r, c, white_at_bottom)
            x, y = c * cell, r * cell
            color = light if (r + c) % 2 == 0 else dark
            if square in marked:
                color = tuple((a + b) // 2 for a, b in zip(color, highlight, strict=True))
            draw.rectangle([x, y, x + cell, y + cell], fill=color)
            other = dark if (r + c) % 2 == 0 else light
            if c == 0:
                draw.text((x + 3, y + 1), str(chess.square_rank(square) + 1), font=label_font, fill=other)
            piece = board.piece_at(square)
            if piece:
                center = (x + cell / 2, y + cell * 0.52)
                fill = (250, 250, 245) if piece.color == chess.WHITE else (45, 40, 40)
                draw.text(center, FILLED[piece.piece_type], font=piece_font, fill=fill, anchor="mm")
                draw.text(center, OUTLINE[piece.piece_type], font=piece_font, fill=(15, 15, 15), anchor="mm")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def on_page(board_img: np.ndarray) -> np.ndarray:
    """Place a board on a dark page, like a browser screenshot."""
    page = np.full((900, 1400, 3), (40, 44, 48), dtype=np.uint8)
    size = board_img.shape[0]
    page[120:120 + size, 160:160 + size] = board_img
    return page


@pytest.mark.skipif(FONT is None, reason="no font with chess symbols found on this system")
def test_calibration_adapts_to_a_different_piece_style():
    start = on_page(draw_font_board(chess.Board(), 600, True))
    theme = calibrate_theme(find_board(start).image, "font-style")

    rng = random.Random(3)
    for _ in range(6):
        board, last = chess.Board(), None
        for _ in range(rng.randint(6, 40)):
            moves = list(board.legal_moves)
            if not moves:
                break
            last = rng.choice(moves)
            board.push(last)
        white_bottom = rng.random() < 0.5
        image = on_page(draw_font_board(board, rng.choice([440, 520, 600]), white_bottom, last))
        reading = read_squares(find_board(image).image, theme)
        assert reading.grid == expected_grid(board, white_bottom)
