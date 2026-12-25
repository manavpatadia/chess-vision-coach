"""
piece_recognizer.py
-------------------
Reads which piece (if any) stands on each of the 64 squares of a
straightened board image.

Why calibration instead of a pre-trained model?
    chess.com lets every user pick a different piece set and board colours,
    and their artwork cannot be shipped in this repo. So the app learns the
    user's own theme once, from a screenshot of the starting position, where
    we already know which piece is on which square. That gives 32 labelled
    examples (every piece type in both colours) in exactly the style that
    will be analysed later.

How a square is classified
    1. Estimate the square's background colour from a thin ring near its
       edge (this also copes with yellow last-move highlights).
    2. For every template piece, cut the piece out of its own square
       (pixels that differ from that square's background) and paste it onto
       the new square's background.
    3. Compare the square with each pasted template, allowing a shift of up
       to 2 px for small alignment errors. The closest match wins. "Empty"
       competes as just another candidate (a plain background).
    4. Fix impossible results with chess rules: exactly one king per side,
       no pawns on the first or last rank.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .board_detector import cell_background_colors

# Each square is compared at PATCH x PATCH pixels. 32 px keeps the piece
# shapes clear and the comparison fast.
PATCH = 32

# Largest shift (px, in either direction) tried when matching a square.
MAX_SHIFT = 2

EMPTY = "."

# Starting position as it appears on screen with White at the bottom.
START_WHITE_BOTTOM = [
    "rnbqkbnr", "pppppppp", "........", "........",
    "........", "........", "PPPPPPPP", "RNBQKBNR",
]
# The same position when the board is flipped (Black at the bottom).
START_BLACK_BOTTOM = [
    "RNBKQBNR", "PPPPPPPP", "........", "........",
    "........", "........", "pppppppp", "rnbkqbnr",
]


class CalibrationError(ValueError):
    """Raised when a calibration image does not show the starting position."""


@dataclass
class Theme:
    """
    Everything learned from one calibration screenshot.

    Attributes:
        name: Theme name chosen by the user (also the file name).
        templates: (N, PATCH, PATCH, 3) float32 square images, BGR, 0..1.
        masks: (N, PATCH, PATCH) float32, 1 where the template is piece,
            0 where it is background.
        labels: Piece symbol for each template ("P", "n", ...).
        light_color: BGR colour (0..255) of the light squares.
        dark_color: BGR colour (0..255) of the dark squares.
        rank_label_bottom: Binary mask of the coordinate drawn in the corner of
            the bottom-left square during calibration, or None if the board
            had no coordinates.
        rank_label_top: Same for the top-left square.
        white_at_bottom: Orientation of the calibration screenshot.
    """

    name: str
    templates: np.ndarray
    masks: np.ndarray
    labels: list[str]
    light_color: np.ndarray
    dark_color: np.ndarray
    rank_label_bottom: np.ndarray | None = None
    rank_label_top: np.ndarray | None = None
    white_at_bottom: bool = True


@dataclass
class SquareReading:
    """
    Result of reading all 64 squares.

    Attributes:
        grid: 8 strings of 8 characters, row 0 = top of the screen. Each
            character is a piece symbol (white upper case, black lower case)
            or "." for an empty square.
        confidence: (8, 8) float array, 0..1. Low values mean the best and
            second-best guesses were close.
        rankings: For each square, every candidate label sorted from best to
            worst match, as (label, error) pairs.
        notes: Human-readable notes about automatic corrections.
    """

    grid: list[str]
    confidence: np.ndarray
    rankings: list[list[list[tuple[str, float]]]]
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Low-level helpers
# --------------------------------------------------------------------------

def _make_weight_map() -> np.ndarray:
    """
    Weights used when comparing squares.

    chess.com draws coordinates in the top-left and bottom-right corners of
    the edge squares. Pieces never reach those corners, so ignoring them
    makes the comparison immune to the coordinate labels. The outer 2 px
    are ignored too: that is where a slightly misaligned photo picks up a
    sliver of the neighbouring square or the board frame.

    Returns:
        (PATCH, PATCH) float32 array of 0/1 weights.
    """
    weights = np.ones((PATCH, PATCH), dtype=np.float32)
    corner = int(round(PATCH * 0.25))
    weights[:corner, :corner] = 0.0
    weights[-corner:, -corner:] = 0.0
    margin = 2
    weights[:margin, :] = 0.0
    weights[-margin:, :] = 0.0
    weights[:, :margin] = 0.0
    weights[:, -margin:] = 0.0
    return weights


_WEIGHTS = _make_weight_map()
_WEIGHT_SUM = float(_WEIGHTS.sum())


def split_cells(board_img: np.ndarray) -> np.ndarray:
    """
    Cut the board into 64 square images.

    Args:
        board_img: Straightened BGR board image (any square size).

    Returns:
        (8, 8, PATCH, PATCH, 3) float32 array, values 0..1, [row][col] as seen
        on screen.
    """
    small = cv2.resize(board_img, (8 * PATCH, 8 * PATCH), interpolation=cv2.INTER_AREA)
    cells = small.astype(np.float32).reshape(8, PATCH, 8, PATCH, 3).transpose(0, 2, 1, 3, 4)
    return cells / 255.0


def piece_mask(cell: np.ndarray, background: np.ndarray) -> np.ndarray:
    """
    Soft mask of the pixels in a square that belong to a piece.

    A pixel counts as "piece" when its colour is far enough from the square's
    background colour. The ramp between 0.06 and 0.14 (in 0..1 colour units)
    keeps anti-aliased edges partly in the mask instead of cutting them off.

    Args:
        cell: (PATCH, PATCH, 3) square image, 0..1.
        background: (3,) background colour, 0..1.

    Returns:
        (PATCH, PATCH) float32 mask, 0..1.
    """
    distance = np.linalg.norm(cell - background, axis=-1)
    mask = np.clip((distance - 0.06) / 0.08, 0.0, 1.0).astype(np.float32)
    return mask * _WEIGHTS


def _foreground_fraction(mask: np.ndarray) -> float:
    """
    Share of the (weighted) square covered by the piece mask.

    Args:
        mask: Output of piece_mask().

    Returns:
        Fraction between 0 and 1.
    """
    return float(mask.sum() / _WEIGHT_SUM)


def _luminance(colors: np.ndarray) -> np.ndarray:
    """
    Perceived brightness of BGR colours.

    Args:
        colors: Array whose last axis is B, G, R.

    Returns:
        Array of brightness values (same scale as the input).
    """
    return colors[..., 0] * 0.114 + colors[..., 1] * 0.587 + colors[..., 2] * 0.299


def corner_label_mask(board_img: np.ndarray, row: int, col: int) -> np.ndarray:
    """
    Binary mask of whatever is drawn in the top-left corner of one square.

    On chess.com that is where the rank number (1-8) sits on the left-hand
    column. Comparing these shapes tells us whether the board is flipped.

    Args:
        board_img: Straightened BGR board image.
        row: Square row on screen (0 = top).
        col: Square column on screen (0 = left).

    Returns:
        (h, w) uint8 mask with 1 where the label is drawn.
    """
    size = board_img.shape[0]
    cell = size / 8.0
    y0 = int(row * cell + 0.02 * cell)
    x0 = int(col * cell + 0.02 * cell)
    y1 = int(row * cell + 0.27 * cell)
    x1 = int(col * cell + 0.24 * cell)
    patch = board_img[y0:y1, x0:x1].astype(np.float32)
    background = cell_background_colors(board_img)[row, col]
    distance = np.linalg.norm(patch - background, axis=-1)
    return (distance > 45).astype(np.uint8)


def label_similarity(mask_a: np.ndarray | None, mask_b: np.ndarray | None) -> float:
    """
    Intersection-over-union of two label masks (resized to the same shape).

    Args:
        mask_a: Binary mask or None.
        mask_b: Binary mask or None.

    Returns:
        Similarity between 0 and 1 (0 when either mask is missing or empty).
    """
    if mask_a is None or mask_b is None or mask_a.sum() == 0 or mask_b.sum() == 0:
        return 0.0
    shape = (24, 24)
    a = cv2.resize(mask_a.astype(np.float32), shape, interpolation=cv2.INTER_AREA) > 0.3
    b = cv2.resize(mask_b.astype(np.float32), shape, interpolation=cv2.INTER_AREA) > 0.3
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def calibrate_theme(board_img: np.ndarray, name: str) -> Theme:
    """
    Learn a piece theme from a board showing the starting position.

    Either orientation works (White or Black at the bottom).

    Args:
        board_img: Straightened BGR board image of the starting position.
        name: Name to store the theme under, e.g. "chesscom-neo-green".

    Returns:
        The learned Theme.

    Raises:
        CalibrationError: If the board does not look like the starting position.
    """
    cells = split_cells(board_img)
    backgrounds = cell_background_colors(board_img) / 255.0
    masks = np.stack([[piece_mask(cells[r, c], backgrounds[r, c]) for c in range(8)]
                      for r in range(8)])
    fractions = np.array([[_foreground_fraction(masks[r, c]) for c in range(8)] for r in range(8)])

    middle_busy = fractions[2:6].max()
    home_rows_min = min(fractions[[0, 1, 6, 7]].min(), 1.0)
    if middle_busy > 0.08 or home_rows_min < 0.06:
        raise CalibrationError(
            "This board does not look like the starting position. Please upload "
            "a screenshot taken before the first move, with all 32 pieces on "
            "their home squares and no arrows or highlights."
        )

    # White pieces are brighter than black ones in every common piece set.
    def mean_piece_brightness(rows: list[int]) -> float:
        values = []
        for r in rows:
            for c in range(8):
                weight = masks[r, c]
                if weight.sum() > 0:
                    values.append(float((_luminance(cells[r, c]) * weight).sum() / weight.sum()))
        return float(np.mean(values))

    white_at_bottom = mean_piece_brightness([6, 7]) > mean_piece_brightness([0, 1])
    layout = START_WHITE_BOTTOM if white_at_bottom else START_BLACK_BOTTOM

    templates, template_masks, labels = [], [], []
    for r in (0, 1, 6, 7):
        for c in range(8):
            templates.append(cells[r, c])
            template_masks.append(masks[r, c])
            labels.append(layout[r][c])

    # Square colours from the empty middle of the board.
    middle = backgrounds[2:6] * 255.0
    parity = (np.add.outer(np.arange(2, 6), np.arange(8)) % 2 == 1)
    color_even = np.median(middle[~parity], axis=0)
    color_odd = np.median(middle[parity], axis=0)
    if _luminance(color_even) >= _luminance(color_odd):
        light, dark = color_even, color_odd
    else:
        light, dark = color_odd, color_even

    bottom_label = corner_label_mask(board_img, 7, 0)
    top_label = corner_label_mask(board_img, 0, 0)
    min_pixels = 0.01 * bottom_label.size
    has_labels = bottom_label.sum() > min_pixels and top_label.sum() > min_pixels

    return Theme(
        name=name,
        templates=np.stack(templates).astype(np.float32),
        masks=np.stack(template_masks).astype(np.float32),
        labels=labels,
        light_color=light.astype(np.float32),
        dark_color=dark.astype(np.float32),
        rank_label_bottom=bottom_label if has_labels else None,
        rank_label_top=top_label if has_labels else None,
        white_at_bottom=white_at_bottom,
    )


# --------------------------------------------------------------------------
# Saving and loading themes
# --------------------------------------------------------------------------

def safe_theme_name(name: str) -> str:
    """
    Turn any user-typed name into a safe file name.

    Args:
        name: Raw name, e.g. "My chess.com theme!".

    Returns:
        Lower-case name with only letters, digits and dashes, e.g.
        "my-chess-com-theme".
    """
    cleaned = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return cleaned or "my-theme"


def save_theme(theme: Theme, folder: Path) -> Path:
    """
    Save a theme as a compressed .npz file.

    Args:
        theme: Theme to save.
        folder: Folder to save into (created if missing).

    Returns:
        Path of the written file.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{safe_theme_name(theme.name)}.npz"
    meta = {
        "name": theme.name,
        "labels": theme.labels,
        "white_at_bottom": theme.white_at_bottom,
        "has_labels": theme.rank_label_bottom is not None,
        "patch": PATCH,
        "format": 1,
    }
    empty = np.zeros((1, 1), dtype=np.uint8)
    np.savez_compressed(
        path,
        meta=np.array(json.dumps(meta)),
        templates=theme.templates,
        masks=theme.masks,
        light_color=theme.light_color,
        dark_color=theme.dark_color,
        rank_label_bottom=theme.rank_label_bottom if theme.rank_label_bottom is not None else empty,
        rank_label_top=theme.rank_label_top if theme.rank_label_top is not None else empty,
    )
    return path


def load_theme(path: Path) -> Theme:
    """
    Load a theme saved by save_theme().

    Args:
        path: Path to the .npz file.

    Returns:
        The Theme.

    Raises:
        ValueError: If the file is not a theme of a supported format.
    """
    with np.load(Path(path), allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        if meta.get("patch") != PATCH:
            raise ValueError(f"{path} was made with a different PATCH size; please recalibrate.")
        has_labels = bool(meta.get("has_labels"))
        return Theme(
            name=meta["name"],
            templates=data["templates"].astype(np.float32),
            masks=data["masks"].astype(np.float32),
            labels=list(meta["labels"]),
            light_color=data["light_color"].astype(np.float32),
            dark_color=data["dark_color"].astype(np.float32),
            rank_label_bottom=data["rank_label_bottom"] if has_labels else None,
            rank_label_top=data["rank_label_top"] if has_labels else None,
            white_at_bottom=bool(meta.get("white_at_bottom", True)),
        )


def list_themes(folder: Path) -> list[Path]:
    """
    Find every saved theme in a folder, newest first.

    Args:
        folder: Folder to look in.

    Returns:
        List of .npz paths (may be empty).
    """
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(folder.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)


# --------------------------------------------------------------------------
# Reading a board
# --------------------------------------------------------------------------

def _shifted_views(cell: np.ndarray) -> np.ndarray:
    """
    All copies of a square shifted by up to MAX_SHIFT pixels.

    Args:
        cell: (PATCH, PATCH, 3) square image.

    Returns:
        (S, PATCH, PATCH, 3) array, S = (2 * MAX_SHIFT + 1) ** 2.
    """
    pad = MAX_SHIFT
    padded = np.pad(cell, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    views = [padded[dy:dy + PATCH, dx:dx + PATCH]
             for dy in range(2 * pad + 1) for dx in range(2 * pad + 1)]
    return np.stack(views)


def _score_square(cell: np.ndarray, background: np.ndarray, theme: Theme) -> list[tuple[str, float]]:
    """
    Compare one square against "empty" and every template.

    Args:
        cell: (PATCH, PATCH, 3) square image, 0..1.
        background: (3,) background colour of this square, 0..1.
        theme: Calibrated theme.

    Returns:
        List of (label, error) for every distinct label, best (lowest) first.
    """
    weights = _WEIGHTS[..., None]
    empty_error = float((((cell - background) ** 2) * weights).sum() / _WEIGHT_SUM)
    foreground = _foreground_fraction(piece_mask(cell, background))

    # Clearly empty squares do not need the expensive comparison.
    if foreground < 0.01:
        return [(EMPTY, empty_error)] + [(label, 1e9) for label in sorted(set(theme.labels))]

    # A square where 15%+ of the pixels are not background has *something*
    # on it. Make "empty" a much weaker candidate there, so a blurry or
    # oddly-lit piece is never dropped from the position.
    if foreground > 0.15:
        empty_error *= 3.0

    masks = theme.masks[..., None]                                   # (N, P, P, 1)
    expected = masks * theme.templates + (1.0 - masks) * background  # (N, P, P, 3)
    views = _shifted_views(cell)                                     # (S, P, P, 3)
    diff = views[:, None] - expected[None]                           # (S, N, P, P, 3)
    errors = ((diff ** 2) * weights).sum(axis=(2, 3, 4)) / _WEIGHT_SUM
    per_template = errors.min(axis=0)                                # best shift per template

    best_per_label: dict[str, float] = {EMPTY: empty_error}
    for label, error in zip(theme.labels, per_template, strict=True):
        if error < best_per_label.get(label, np.inf):
            best_per_label[label] = float(error)
    return sorted(best_per_label.items(), key=lambda item: item[1])


def _apply_chess_rules(grid: list[list[str]], rankings: list[list[list[tuple[str, float]]]],
                       notes: list[str]) -> None:
    """
    Correct readings that break basic chess rules (in place).

    * Each side must have exactly one king: keep the most confident one and
      re-label the others with their next-best guess.
    * Pawns can never stand on the top or bottom row of the screen (that is
      the first or last rank whichever way the board is turned).

    Args:
        grid: 8x8 list of labels, modified in place.
        rankings: Candidate lists from _score_square for each square.
        notes: List that receives a short note for every correction.
    """
    def next_best(r: int, c: int, banned: set[str]) -> str:
        for label, _ in rankings[r][c]:
            if label not in banned:
                return label
        return EMPTY

    for r in (0, 7):
        for c in range(8):
            if grid[r][c] in ("P", "p"):
                grid[r][c] = next_best(r, c, {"P", "p"})
                notes.append(f"A pawn was read on an edge row (row {r + 1}, column {c + 1}); "
                             f"changed to '{grid[r][c]}'.")

    for king in ("K", "k"):
        spots = [(r, c) for r in range(8) for c in range(8) if grid[r][c] == king]
        if len(spots) > 1:
            spots.sort(key=lambda spot, symbol=king: dict(rankings[spot[0]][spot[1]])[symbol])
            for r, c in spots[1:]:
                grid[r][c] = next_best(r, c, {"K", "k"})
            notes.append(f"Found {len(spots)} {'white' if king == 'K' else 'black'} kings; kept the clearest one.")
        elif not spots:
            # Pick the occupied square that looks most like this king.
            candidates = [(dict(rankings[r][c]).get(king, np.inf), r, c)
                          for r in range(8) for c in range(8)
                          if grid[r][c] != EMPTY and grid[r][c] not in ("K", "k")]
            if candidates:
                _, r, c = min(candidates)
                notes.append(f"No {'white' if king == 'K' else 'black'} king was found; "
                             f"guessed it is the piece read as '{grid[r][c]}'.")
                grid[r][c] = king


def read_squares(board_img: np.ndarray, theme: Theme) -> SquareReading:
    """
    Read all 64 squares of a straightened board.

    Args:
        board_img: Straightened BGR board image from board_detector.find_board().
        theme: Calibrated theme that matches the board's piece set.

    Returns:
        SquareReading with the grid (as seen on screen), confidence and notes.
    """
    cells = split_cells(board_img)
    backgrounds = cell_background_colors(board_img) / 255.0

    grid: list[list[str]] = []
    rankings: list[list[list[tuple[str, float]]]] = []
    confidence = np.zeros((8, 8), dtype=np.float32)
    for r in range(8):
        grid_row, rank_row = [], []
        for c in range(8):
            ranking = _score_square(cells[r, c], backgrounds[r, c], theme)
            best, second = ranking[0][1], ranking[1][1]
            confidence[r, c] = 1.0 - best / second if second > 0 else 1.0
            grid_row.append(ranking[0][0])
            rank_row.append(ranking)
        grid.append(grid_row)
        rankings.append(rank_row)

    notes: list[str] = []
    _apply_chess_rules(grid, rankings, notes)
    return SquareReading(
        grid=["".join(row) for row in grid],
        confidence=np.clip(confidence, 0.0, 1.0),
        rankings=rankings,
        notes=notes,
    )
