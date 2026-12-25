"""
make_samples.py
---------------
Developer tool that (re)creates the demo images in samples/ and the default
piece theme in data/themes/.

The images imitate a chess.com browser screenshot: green/cream board,
coordinates drawn inside the squares, yellow last-move highlight, dark page
background with a fake sidebar. One extra image imitates a phone photo of a
monitor (tilted, slightly blurred, noisy, uneven light).

You only need this script if you want to regenerate the samples. It needs
the dev requirements (CairoSVG renders the SVG boards):

    pip install -r requirements-dev.txt
    python scripts/make_samples.py

Note: CairoSVG needs the Cairo library. That is preinstalled on most Linux
systems; on Windows it is easiest to run this script inside WSL.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import chess
import chess.svg
import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chess_coach.config import DEFAULT_THEME_NAME, SAMPLES_DIR, THEMES_DIR  # noqa: E402
from chess_coach.board_detector import find_board, load_image  # noqa: E402
from chess_coach.piece_recognizer import calibrate_theme, save_theme  # noqa: E402

# Colours close to chess.com's default "green" board.
CHESSCOM_COLORS = {
    "square light": "#eeeed2",
    "square dark": "#769656",
    "square light lastmove": "#f6f669",
    "square dark lastmove": "#baca2b",
    "coord": "#4d4d4d",
}
PAGE_COLOR = (43, 46, 49)          # BGR of the dark page background
PANEL_COLOR = (33, 36, 38)


def render_board(board: chess.Board, size: int, orientation: chess.Color = chess.WHITE,
                 lastmove: chess.Move | None = None) -> np.ndarray:
    """
    Render a position as a chess.com-style board image.

    Args:
        board: Position to draw.
        size: Board width/height in pixels.
        orientation: chess.WHITE for White at the bottom, chess.BLACK to flip.
        lastmove: Move to highlight, like chess.com does after every move.

    Returns:
        BGR uint8 image of size x size.
    """
    import cairosvg  # imported here so the rest of the project never needs it

    svg = chess.svg.board(board, size=size, orientation=orientation, lastmove=lastmove,
                          coordinates="inside", colors=CHESSCOM_COLORS)
    png = cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=size, output_height=size)
    rgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def compose_screenshot(board_img: np.ndarray, top_name: str, bottom_name: str,
                       canvas: tuple[int, int] = (1600, 960)) -> np.ndarray:
    """
    Paste a board onto a fake browser page with player bars and a move panel.

    Args:
        board_img: Board image from render_board().
        top_name: Name shown above the board.
        bottom_name: Name shown below the board.
        canvas: (width, height) of the fake screenshot.

    Returns:
        BGR uint8 screenshot-like image.
    """
    width, height = canvas
    page = np.zeros((height, width, 3), dtype=np.uint8)
    page[:] = PAGE_COLOR
    size = board_img.shape[0]
    x0, y0 = 220, (height - size) // 2
    page[y0:y0 + size, x0:x0 + size] = board_img

    # Side panel (move list) and an evaluation-bar-like strip.
    cv2.rectangle(page, (x0 + size + 40, y0), (width - 60, y0 + size), PANEL_COLOR, -1)
    cv2.rectangle(page, (x0 - 40, y0), (x0 - 16, y0 + size), (230, 230, 230), -1)
    cv2.rectangle(page, (x0 - 40, y0), (x0 - 16, y0 + size // 2), (64, 64, 64), -1)

    # Player avatars are squares too - a good test that the detector ignores them.
    for name, y in ((top_name, y0 - 52), (bottom_name, y0 + size + 12)):
        cv2.rectangle(page, (x0, y), (x0 + 40, y + 40), (120, 120, 120), -1)
        cv2.putText(page, name, (x0 + 52, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (235, 235, 235), 2, cv2.LINE_AA)

    rgb = Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(rgb)
    for i, text in enumerate(["1. e4   e5", "2. Nf3  Nc6", "3. Bc4  ...", "Analysis", "New game"]):
        draw.text((x0 + size + 70, y0 + 30 + i * 38), text, fill=(200, 200, 200))
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def fake_phone_photo(screenshot: np.ndarray, seed: int = 7) -> np.ndarray:
    """
    Make a screenshot look like a phone photo of a monitor.

    Adds a perspective tilt, blur, uneven lighting, a colour cast and sensor
    noise, then JPEG compression.

    Args:
        screenshot: Clean BGR screenshot.
        seed: Random seed so the output is the same every run.

    Returns:
        BGR uint8 "photo".
    """
    rng = np.random.default_rng(seed)
    height, width = screenshot.shape[:2]
    src = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    dst = np.float32([[70, 40], [width - 30, 95], [width - 110, height - 20], [20, height - 70]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(screenshot, matrix, (width, height),
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 20, 20))
    photo = cv2.GaussianBlur(photo, (3, 3), 0.9).astype(np.float32)

    gradient = np.linspace(0.85, 1.08, width, dtype=np.float32)[None, :, None]
    photo = photo * gradient * np.array([0.97, 1.0, 1.04], dtype=np.float32)
    photo += rng.normal(0, 4.0, photo.shape).astype(np.float32)
    photo = np.clip(photo, 0, 255).astype(np.uint8)

    ok, buffer = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def board_after(moves_san: list[str]) -> tuple[chess.Board, chess.Move]:
    """
    Play a list of SAN moves from the start position.

    Args:
        moves_san: Moves like ["e4", "e5", "Nf3"].

    Returns:
        (board after the moves, the last move played)
    """
    board = chess.Board()
    last = None
    for san in moves_san:
        last = board.push_san(san)
    return board, last


def main() -> None:
    """Create every sample image and the default theme."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    THEMES_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Starting position - used to calibrate the default theme.
    start = compose_screenshot(render_board(chess.Board(), 640), "Opponent", "You")
    cv2.imwrite(str(SAMPLES_DIR / "start_position.png"), start)

    # 2) Scholar's mate: White to move and mate in one.
    board, last = board_after(["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6"])
    shot = compose_screenshot(render_board(board, 640, chess.WHITE, last), "Black", "You (White)")
    cv2.imwrite(str(SAMPLES_DIR / "white_mate_in_one.png"), shot)

    # 3) Same opening one move earlier, Black to move, board flipped.
    #    White threatens Qxf7#, which the threat finder should catch.
    board, last = board_after(["e4", "e5", "Bc4", "Nc6", "Qh5"])
    shot = compose_screenshot(render_board(board, 600, chess.BLACK, last), "White", "You (Black)")
    cv2.imwrite(str(SAMPLES_DIR / "black_defend_threat.png"), shot)

    # 4) Petroff trap: 5.Nc6+ is a discovered check that wins the queen.
    board, last = board_after(["e4", "e5", "Nf3", "Nf6", "Nxe5", "Nxe4", "Qe2", "Nf6"])
    clean = compose_screenshot(render_board(board, 560, chess.WHITE, last), "Black", "You (White)")
    cv2.imwrite(str(SAMPLES_DIR / "white_discovered_check.png"), clean)

    # 5) The same position as a tilted, noisy phone photo of the monitor.
    cv2.imwrite(str(SAMPLES_DIR / "phone_photo_of_screen.jpg"), fake_phone_photo(clean))

    # Default theme, calibrated from the starting-position sample.
    detected = find_board(load_image(SAMPLES_DIR / "start_position.png"))
    theme = calibrate_theme(detected.image, DEFAULT_THEME_NAME)
    path = save_theme(theme, THEMES_DIR)
    print(f"Samples written to {SAMPLES_DIR}")
    print(f"Default theme written to {path}")


if __name__ == "__main__":
    main()
