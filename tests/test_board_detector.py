"""
test_board_detector.py
----------------------
Tests for finding and straightening the board.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from chess_coach.board_detector import (BOARD_SIZE, BoardNotFoundError, checkerboard_score, find_board,
                                        load_image, order_corners)
from conftest import SAMPLE_BOARD_BOXES, SAMPLE_POSITIONS


@pytest.mark.parametrize("name", sorted(SAMPLE_BOARD_BOXES))
def test_finds_board_in_screenshot_to_the_pixel(sample_images, name):
    left, top, size = SAMPLE_BOARD_BOXES[name]
    detected = find_board(sample_images[name])
    expected = np.array([[left, top], [left + size, top], [left + size, top + size], [left, top + size]])
    assert detected.method == "grid"
    assert np.abs(detected.corners - expected).max() < 1.5
    assert detected.image.shape == (BOARD_SIZE, BOARD_SIZE, 3)


def test_finds_tilted_board_in_phone_photo(sample_images):
    detected = find_board(sample_images["phone_photo_of_screen.jpg"])
    assert detected.score > 0.9
    assert detected.method in ("photo-grid", "outline")


def test_already_cropped_board(sample_images):
    left, top, size = SAMPLE_BOARD_BOXES["white_mate_in_one.png"]
    crop = sample_images["white_mate_in_one.png"][top:top + size, left:left + size]
    small = cv2.resize(crop, (333, 333), interpolation=cv2.INTER_AREA)   # odd size on purpose
    detected = find_board(small)
    assert np.abs(detected.corners - [[0, 0], [333, 0], [333, 333], [0, 333]]).max() < 2


def test_rejects_image_without_a_board():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (600, 800, 3), dtype=np.uint8)
    with pytest.raises(BoardNotFoundError):
        find_board(noise)
    with pytest.raises(BoardNotFoundError):
        find_board(np.full((500, 500, 3), 200, dtype=np.uint8))


def test_checkerboard_score_separates_board_from_noise(sample_images):
    board = find_board(sample_images["start_position.png"]).image
    assert checkerboard_score(board) > 0.95
    shifted = np.roll(board, BOARD_SIZE // 16, axis=1)   # half a square off
    assert checkerboard_score(shifted) < 0.5


def test_load_image_rejects_garbage():
    with pytest.raises(ValueError):
        load_image(b"definitely not an image")


def test_load_image_accepts_bytes_and_paths():
    from chess_coach.config import SAMPLES_DIR
    path = SAMPLES_DIR / "start_position.png"
    from_path = load_image(path)
    from_bytes = load_image(path.read_bytes())
    assert from_path.shape == from_bytes.shape
    assert from_path.dtype == np.uint8 and from_path.shape[2] == 3


def test_order_corners_any_input_order():
    corners = np.array([[10, 90], [90, 10], [10, 10], [90, 90]])
    ordered = order_corners(corners)
    assert ordered.tolist() == [[10, 10], [90, 10], [90, 90], [10, 90]]


def test_every_sample_is_found(sample_images):
    for name in SAMPLE_POSITIONS:
        assert find_board(sample_images[name]).score >= 0.9, name
