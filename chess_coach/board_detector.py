"""
board_detector.py
-----------------
Finds the chessboard inside an image and returns a straight, square crop of it.

Supported inputs
    * chess.com / lichess screenshots, either the whole browser window or
      already cropped to the board
    * phone screenshots of the chess.com app
    * phone photos of a monitor (tilted board) - best effort

How it works
    1. Grid search. On a digital board every square is a clean, flat-coloured
       square of the same size. We pick those little squares out of the edge
       map, measure how far apart they are and rebuild the full 8x8 grid from
       them. This is very precise and ignores everything else on the screen
       (move list, chat, ads ...).
    2. Outline search. For tilted photos we look for large four-sided shapes
       (the outer edge of the board), straighten each one with a perspective
       warp and run the grid search again inside it.
    3. Every candidate region is straightened and scored by how much it looks
       like a checkerboard (alternating light and dark squares). The highest
       score wins.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageOps

# Side length (px) of the straightened board returned by find_board().
# 512 = 64 px per square, which is plenty for recognising pieces.
BOARD_SIZE = 512

# A region must score at least this much (0..1) to be accepted as a board.
MIN_BOARD_SCORE = 0.70

# Large photos are shrunk to this size before searching. Detection does not
# need full resolution, and it keeps the search fast.
WORK_MAX_SIDE = 1400

# Size used only for scoring candidates (8 squares x 32 px).
_SCORE_SIZE = 256
_SCORE_CELL = _SCORE_SIZE // 8

ImageSource = str | Path | bytes | bytearray | BinaryIO


class BoardNotFoundError(RuntimeError):
    """Raised when nothing in the image looks enough like a chessboard."""


@dataclass
class DetectedBoard:
    """
    Result of find_board().

    Attributes:
        image: Straightened board, BOARD_SIZE x BOARD_SIZE, BGR uint8.
            Row 0 is the top of the board as it appears on screen.
        corners: 4x2 float32 array with the board corners in the ORIGINAL
            image, ordered top-left, top-right, bottom-right, bottom-left.
        method: Which strategy found it: "grid" (screenshot), "photo-grid"
            (grid found inside a straightened photo), "outline" or "full-image".
        score: Checkerboard score of the chosen region (0..1).
    """

    image: np.ndarray
    corners: np.ndarray
    method: str
    score: float


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_image(source: ImageSource) -> np.ndarray:
    """
    Load an image from a path, raw bytes or a file-like object.

    Phone photos often store their rotation in EXIF instead of rotating the
    pixels, so we apply that rotation first. Transparent PNGs are flattened.

    Args:
        source: File path (str/Path), raw bytes, or any object with .read()
            such as Streamlit's UploadedFile.

    Returns:
        The image as a BGR uint8 numpy array (OpenCV's format).

    Raises:
        ValueError: If the data is not a readable image.
    """
    try:
        if isinstance(source, (str, Path)):
            pil = Image.open(source)
        elif isinstance(source, (bytes, bytearray)):
            pil = Image.open(io.BytesIO(source))
        else:
            pil = Image.open(source)
        pil = ImageOps.exif_transpose(pil)
        pil = pil.convert("RGB")
    except Exception as exc:  # PIL raises several different error types
        raise ValueError(f"Could not read the image: {exc}") from exc

    rgb = np.asarray(pil, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------

def order_corners(points: np.ndarray) -> np.ndarray:
    """
    Put four points in the order top-left, top-right, bottom-right, bottom-left.

    Args:
        points: Any array that reshapes to (4, 2) with x, y coordinates.

    Returns:
        A (4, 2) float32 array in the order above.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    sums = pts.sum(axis=1)               # x + y: smallest at TL, largest at BR
    diffs = pts[:, 1] - pts[:, 0]        # y - x: smallest at TR, largest at BL
    return np.array(
        [pts[np.argmin(sums)], pts[np.argmin(diffs)],
         pts[np.argmax(sums)], pts[np.argmax(diffs)]],
        dtype=np.float32,
    )


def _square_corners(x0: float, y0: float, side: float) -> np.ndarray:
    """
    Corners of an axis-aligned square.

    Args:
        x0: Left edge.
        y0: Top edge.
        side: Side length.

    Returns:
        (4, 2) float32 array: TL, TR, BR, BL.
    """
    return np.array(
        [[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]],
        dtype=np.float32,
    )


def warp_board(image: np.ndarray, corners: np.ndarray, size: int,
               border_value: int | None = None) -> np.ndarray:
    """
    Cut out a (possibly tilted) quadrilateral and straighten it into a square.

    When the source board is much bigger than `size`, we warp at full size
    first and then shrink with INTER_AREA. Shrinking directly inside the
    perspective warp would alias thin piece outlines.

    Args:
        image: Source BGR image.
        corners: (4, 2) corners in TL, TR, BR, BL order.
        size: Side length of the output square in pixels.
        border_value: Grey level used for any part of the quad that falls
            outside the image. None means "repeat the edge pixels".

    Returns:
        A size x size BGR image.
    """
    corners = np.asarray(corners, dtype=np.float32)
    natural = int(max(np.linalg.norm(corners[1] - corners[0]),
                      np.linalg.norm(corners[3] - corners[0])))
    target = natural if natural > int(size * 1.5) else size

    dst = np.array([[0, 0], [target, 0], [target, target], [0, target]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners, dst)

    if border_value is None:
        warped = cv2.warpPerspective(image, matrix, (target, target),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
    else:
        warped = cv2.warpPerspective(image, matrix, (target, target),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(border_value,) * 3)

    if target != size:
        warped = cv2.resize(warped, (size, size), interpolation=cv2.INTER_AREA)
    return warped


# --------------------------------------------------------------------------
# Checkerboard scoring
# --------------------------------------------------------------------------

def _ring_mask(cell: int) -> np.ndarray:
    """
    Boolean mask of a "ring" inside one square: the band between 6% and 20%
    from the square's edge.

    Pieces sit in the middle of a square, so the ring is almost always plain
    background colour. It also skips the very edge, which is blurry after
    resizing.

    Args:
        cell: Square size in pixels.

    Returns:
        (cell, cell) boolean array.
    """
    coords = (np.arange(cell) + 0.5) / cell
    dist_to_edge = np.minimum(coords, 1.0 - coords)
    edge_y, edge_x = np.meshgrid(dist_to_edge, dist_to_edge, indexing="ij")
    nearest = np.minimum(edge_y, edge_x)
    return (nearest >= 0.06) & (nearest <= 0.20)


_SCORE_RING = _ring_mask(_SCORE_CELL)

# Parity of each square as seen on screen: True for the squares that share a
# colour with the bottom-left square. On a real board the bottom-left square
# is always dark, whichever side is at the bottom.
PARITY = (np.add.outer(np.arange(8), np.arange(8)) % 2 == 1)


def cell_background_colors(board_img: np.ndarray) -> np.ndarray:
    """
    Estimate the background colour of each of the 64 squares.

    Args:
        board_img: Square BGR image of the board (any size).

    Returns:
        (8, 8, 3) float32 array of BGR colours, [row][col] as seen on screen.
    """
    small = cv2.resize(board_img, (_SCORE_SIZE, _SCORE_SIZE), interpolation=cv2.INTER_AREA)
    cells = small.astype(np.float32).reshape(8, _SCORE_CELL, 8, _SCORE_CELL, 3)
    cells = cells.transpose(0, 2, 1, 3, 4)               # -> (8, 8, cell, cell, 3)
    ring_pixels = cells[:, :, _SCORE_RING]               # -> (8, 8, K, 3)
    return np.median(ring_pixels, axis=2)


def square_colors(board_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the two square colours of a board.

    Args:
        board_img: Square BGR image of the board.

    Returns:
        (color_a, color_b): BGR colours of the "even" squares (same colour as
        the top-left square) and of the "odd" squares (same colour as the
        bottom-left square).
    """
    rings = cell_background_colors(board_img)
    return np.median(rings[~PARITY], axis=0), np.median(rings[PARITY], axis=0)


def checkerboard_score(board_img: np.ndarray) -> float:
    """
    Score how much an image looks like a top-down chessboard.

    Every square's background colour is compared with the two expected square
    colours. A square counts as correct when it is clearly closer to its own
    expected colour. Highlighted squares (last move) or a few odd squares
    only lower the score slightly.

    Args:
        board_img: Square BGR image of the candidate region.

    Returns:
        Score between 0 (not a board) and 1 (perfect checkerboard).
    """
    rings = cell_background_colors(board_img)
    color_a = np.median(rings[~PARITY], axis=0)
    color_b = np.median(rings[PARITY], axis=0)
    contrast = float(np.linalg.norm(color_a - color_b))
    if contrast < 20:
        return 0.0

    expected = np.where(PARITY[..., None], color_b, color_a)
    other = np.where(PARITY[..., None], color_a, color_b)
    dist_own = np.linalg.norm(rings - expected, axis=2)
    dist_other = np.linalg.norm(rings - other, axis=2)
    correct = (dist_own < dist_other) & (dist_own < 0.45 * contrast)
    return float(correct.mean() * min(1.0, contrast / 45.0))


# --------------------------------------------------------------------------
# Candidate search
# --------------------------------------------------------------------------

def _find_small_squares(image: np.ndarray) -> np.ndarray:
    """
    Find every small, square-shaped region outlined by edges.

    Args:
        image: BGR image to search.

    Returns:
        (N, 3) array of [center_x, center_y, side] for each square found.
    """
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 30, 90)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    min_side = 10
    max_side = min(height, width) / 6.0
    found = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < min_side or h < min_side or w > max_side or h > max_side:
            continue
        if not 0.85 <= w / h <= 1.18:
            continue
        if cv2.contourArea(contour) < 0.80 * w * h:   # must be a filled square, not a blob
            continue
        found.append((x + w / 2.0, y + h / 2.0, (w + h) / 2.0))

    if not found:
        return np.zeros((0, 3), dtype=np.float32)

    # The same square can show up twice (inner and outer edge of a line).
    found.sort(key=lambda item: item[2], reverse=True)
    unique: list[tuple[float, float, float]] = []
    for cx, cy, side in found:
        if all(abs(cx - ux) > side * 0.3 or abs(cy - uy) > side * 0.3 for ux, uy, _ in unique):
            unique.append((cx, cy, side))
    return np.array(unique, dtype=np.float32)


def _circular_offset(values: np.ndarray, pitch: float) -> float:
    """
    Find the common grid offset of many positions that should all sit on a
    grid with spacing `pitch`.

    A plain average breaks when the values wrap around the pitch, so we
    average them as angles on a circle instead.

    Args:
        values: Left (or top) edges of squares.
        pitch: Grid spacing in pixels.

    Returns:
        Offset in [0, pitch).
    """
    angles = 2.0 * np.pi * (np.mod(values, pitch) / pitch)
    mean_angle = np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())
    return float(np.mod(mean_angle, 2.0 * np.pi) * pitch / (2.0 * np.pi))


def _grid_candidates(image: np.ndarray) -> list[np.ndarray]:
    """
    Rebuild possible 8x8 board positions from the small squares in an image.

    Args:
        image: BGR image to search (a whole screenshot or a straightened
            photo region).

    Returns:
        List of (4, 2) corner arrays, one per plausible board position.
    """
    squares = _find_small_squares(image)
    if len(squares) < 4:
        return []

    # Keep the most common square size (other UI elements have other sizes).
    sides = squares[:, 2]
    support = [(np.abs(sides - side) <= 0.12 * side).sum() for side in sides]
    typical = float(sides[int(np.argmax(support))])
    squares = squares[np.abs(sides - typical) <= 0.15 * typical]
    if len(squares) < 4:
        return []

    centers_x, centers_y = squares[:, 0], squares[:, 1]

    # Pitch (centre-to-centre distance). First from direct neighbours, then
    # refined with every pair of squares in the same row or column.
    neighbour_gaps = []
    all_pairs = []
    for i in range(len(squares)):
        for j in range(i + 1, len(squares)):
            dx = abs(centers_x[i] - centers_x[j])
            dy = abs(centers_y[i] - centers_y[j])
            for along, across in ((dx, dy), (dy, dx)):
                if across < 0.3 * typical and along > 0.5 * typical:
                    all_pairs.append(along)
                    if along < 1.5 * typical:
                        neighbour_gaps.append(along)
    pitch = float(np.median(neighbour_gaps)) if neighbour_gaps else typical * 1.05
    if all_pairs:
        gaps = np.array(all_pairs)
        steps = np.maximum(1, np.round(gaps / pitch))
        pitch = float(np.median(gaps / steps))

    left_edges = centers_x - pitch / 2.0
    top_edges = centers_y - pitch / 2.0
    offset_x = _circular_offset(left_edges, pitch)
    offset_y = _circular_offset(top_edges, pitch)
    cols = np.round((left_edges - offset_x) / pitch).astype(int)
    rows = np.round((top_edges - offset_y) / pitch).astype(int)

    def start_options(indices: np.ndarray) -> list[int]:
        """Every first column/row that keeps all found squares inside 8 cells."""
        best_start, best_count = int(indices.min()), -1
        for start in range(int(indices.min()), int(indices.max()) + 1):
            count = int(((indices >= start) & (indices < start + 8)).sum())
            if count > best_count:
                best_start, best_count = start, count
        inside = indices[(indices >= best_start) & (indices < best_start + 8)]
        return list(range(int(inside.max()) - 7, int(inside.min()) + 1))

    height, width = image.shape[:2]
    tolerance = 0.25 * pitch
    candidates = []
    for col0 in start_options(cols):
        for row0 in start_options(rows):
            x0 = offset_x + col0 * pitch
            y0 = offset_y + row0 * pitch
            side = 8.0 * pitch
            if x0 < -tolerance or y0 < -tolerance:
                continue
            if x0 + side > width + tolerance or y0 + side > height + tolerance:
                continue
            candidates.append(_square_corners(x0, y0, side))
    return candidates


def _outline_candidates(image: np.ndarray, limit: int = 6) -> list[np.ndarray]:
    """
    Find large four-sided shapes that could be the outer edge of a board.

    Args:
        image: BGR image to search.
        limit: Maximum number of shapes to return (largest first).

    Returns:
        List of (4, 2) corner arrays in TL, TR, BR, BL order.
    """
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    min_area = 0.06 * height * width
    quads = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        quad = order_corners(approx)
        top = np.linalg.norm(quad[1] - quad[0])
        left = np.linalg.norm(quad[3] - quad[0])
        if min(top, left) / max(top, left) < 0.5:        # far too thin to be a board
            continue
        quads.append((area, quad))

    quads.sort(key=lambda item: item[0], reverse=True)
    unique: list[np.ndarray] = []
    for _, quad in quads:
        if all(np.abs(quad - other).max() > 8 for other in unique):
            unique.append(quad)
        if len(unique) >= limit:
            break
    return unique


def _expand_quad(quad: np.ndarray, factor: float) -> np.ndarray:
    """
    Grow a quadrilateral outwards from its centre.

    Args:
        quad: (4, 2) corners.
        factor: 1.05 grows every corner 5% further from the centre.

    Returns:
        The expanded (4, 2) corners.
    """
    center = quad.mean(axis=0)
    return (center + (quad - center) * factor).astype(np.float32)


def _map_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    Apply a 3x3 perspective matrix to a set of 2D points.

    Args:
        points: (N, 2) array.
        matrix: 3x3 perspective transform.

    Returns:
        (N, 2) float32 array of transformed points.
    """
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2).astype(np.float32), matrix).reshape(-1, 2)


def _collect_candidates(work: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """
    Gather every candidate board region from all search strategies.

    Args:
        work: The (possibly downscaled) BGR image.

    Returns:
        List of (method_name, corners) tuples in `work` coordinates.
    """
    height, width = work.shape[:2]
    candidates: list[tuple[str, np.ndarray]] = []

    # 1) Grid search on the whole image (screenshots).
    candidates += [("grid", quad) for quad in _grid_candidates(work)]

    # 2) Outline search, then a grid search inside each straightened outline
    #    (tilted photos, or boards whose squares are hard to separate).
    for quad in _outline_candidates(work):
        candidates.append(("outline", quad))
        padded = _expand_quad(quad, 1.06)
        size = 800
        dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
        to_flat = cv2.getPerspectiveTransform(padded, dst)
        flat = cv2.warpPerspective(work, to_flat, (size, size), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=(127, 127, 127))
        back = np.linalg.inv(to_flat)
        for inner in _grid_candidates(flat):
            candidates.append(("photo-grid", order_corners(_map_points(inner, back))))

    # 3) The image itself, if it is roughly square (already cropped).
    if 0.8 <= width / height <= 1.25:
        candidates.append(("full-image", _square_corners(0, 0, 1)
                           * np.array([width, height], dtype=np.float32)))
    return candidates


def find_board(image: np.ndarray, board_size: int = BOARD_SIZE) -> DetectedBoard:
    """
    Locate the chessboard in an image and return it straightened.

    Args:
        image: BGR image (screenshot or photo).
        board_size: Side length in pixels of the returned board image.

    Returns:
        DetectedBoard with the straightened image and where it was found.

    Raises:
        BoardNotFoundError: If no region scores at least MIN_BOARD_SCORE.
    """
    height, width = image.shape[:2]
    scale = min(1.0, WORK_MAX_SIDE / max(height, width))
    work = image if scale == 1.0 else cv2.resize(
        image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)

    best_method, best_quad, best_score, best_rank = "", None, 0.0, -1.0
    for method, quad in _collect_candidates(work):
        score = checkerboard_score(warp_board(work, quad, _SCORE_SIZE, border_value=127))
        # Grid results line up with the real square edges, so they win ties
        # against the rougher outline and full-image guesses.
        rank = score + (0.02 if method in ("grid", "photo-grid") else 0.0)
        if rank > best_rank:
            best_method, best_quad, best_score, best_rank = method, quad, score, rank

    if best_quad is None or best_score < MIN_BOARD_SCORE:
        raise BoardNotFoundError(
            "Could not find a chessboard in this image. Try a screenshot that "
            "shows the whole board, or crop the image closer to the board."
        )

    corners = (best_quad / scale).astype(np.float32)
    board_img = warp_board(image, corners, board_size)
    return DetectedBoard(image=board_img, corners=corners, method=best_method,
                         score=round(best_score, 3))
