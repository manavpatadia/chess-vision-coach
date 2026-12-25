"""
pipeline.py
-----------
The two high-level steps used by both the Streamlit app and the CLI:

    recognise(image, theme)  ->  Recognition
        image -> find board -> read 64 squares -> legal position

    coach(board, settings)   ->  CoachReport
        position -> engine (best moves + threat) -> facts -> explanation

Keeping the steps here means app.py only deals with the user interface and
the CLI scripts stay a few lines long.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import chess
import numpy as np

from .board_detector import DetectedBoard, find_board
from .config import DEFAULT_THEME_NAME, THEMES_DIR, Settings
from .engine import EngineReport, analyse_position, format_score
from .explainer import Explanation, explain
from .piece_recognizer import SquareReading, Theme, list_themes, read_squares, safe_theme_name
from .position_builder import AUTO, BuiltPosition, build_position, screen_to_square
from .render import board_svg
from .tactics import hanging_pieces


@dataclass
class Recognition:
    """
    Everything learned from the image.

    Attributes:
        detected: Where the board was found and the straightened crop.
        reading: The 64 squares as read on screen.
        position: The legal position built from them.
    """

    detected: DetectedBoard
    reading: SquareReading
    position: BuiltPosition

    @property
    def low_confidence_squares(self) -> list[str]:
        """Squares whose reading was a close call, e.g. ["e4", "g7"]."""
        result = []
        for r in range(8):
            for c in range(8):
                if self.reading.confidence[r, c] < 0.15:
                    square = screen_to_square(r, c, self.position.white_at_bottom)
                    result.append(chess.square_name(square))
        return sorted(result)


@dataclass
class CoachReport:
    """
    Everything the app shows after analysis.

    Attributes:
        board: The analysed position.
        engine: Raw engine results.
        explanation: Coaching text.
        facts: The facts the explanation was written from.
        svg: Board drawing with arrows.
        evaluation: Evaluation text from White's view, e.g. "+1.20".
    """

    board: chess.Board
    engine: EngineReport
    explanation: Explanation
    facts: dict = field(default_factory=dict)
    svg: str = ""
    evaluation: str = ""


def recognise(image: np.ndarray, theme: Theme, orientation: str = AUTO,
              side_to_move: str = AUTO) -> Recognition:
    """
    Turn a screenshot into a position.

    Args:
        image: BGR image (from board_detector.load_image).
        theme: Calibrated piece theme.
        orientation: "auto", "white" or "black" (which side is at the bottom).
        side_to_move: "auto", "white" or "black".

    Returns:
        Recognition.

    Raises:
        board_detector.BoardNotFoundError: No board in the image.
    """
    detected = find_board(image)
    reading = read_squares(detected.image, theme)
    position = build_position(reading, detected.image, theme, orientation, side_to_move)
    return Recognition(detected=detected, reading=reading, position=position)


def coach(board: chess.Board, settings: Settings, white_at_bottom: bool = True,
          lines: int = 3, think_time: float | None = None,
          use_gemini: bool = False, engine: str | None = None) -> CoachReport:
    """
    Analyse a position and explain it.

    Args:
        board: Legal position.
        settings: App settings (engine and Gemini).
        white_at_bottom: Orientation for the drawing.
        lines: Number of candidate moves to show.
        think_time: Engine thinking time in seconds (None = settings.think_time).
        use_gemini: Let Gemini phrase the explanation when a key is set.
        engine: "stockfish" or "shatranj" (None = settings.engine_choice).

    Returns:
        CoachReport.

    Raises:
        engine.EngineNotFoundError / engine.EngineFailedError: engine problems.
    """
    report = analyse_position(board, settings, lines=lines, think_time=think_time, engine=engine)
    explanation, facts = explain(board, report, use_gemini=use_gemini,
                                 api_key=settings.gemini_api_key, model=settings.gemini_model)

    best = report.lines[0].move if report.lines else None
    threat = report.threat.move if report.threat.level in ("serious", "minor") else None
    danger = [h.square for h in hanging_pieces(board, board.turn)]
    svg = board_svg(board, white_at_bottom, best_move=best, threat_move=threat, danger_squares=danger)
    evaluation = (format_score(report.lines[0].score_cp, report.lines[0].mate, board.turn)
                  if report.lines else "")
    return CoachReport(board=board, engine=report, explanation=explanation, facts=facts,
                       svg=svg, evaluation=evaluation)


def find_theme(name: str | None = None) -> Path:
    """
    Locate a saved theme file.

    Args:
        name: Theme name (as given during calibration) or a path to a .npz
            file. None picks the most recently created theme.

    Returns:
        Path to the theme file.

    Raises:
        FileNotFoundError: If no matching theme exists.
    """
    if name:
        as_path = Path(name)
        if as_path.suffix == ".npz" and as_path.is_file():
            return as_path
        candidate = THEMES_DIR / f"{safe_theme_name(name)}.npz"
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"No theme called '{name}' in {THEMES_DIR}. Run calibration first.")

    themes = list_themes(THEMES_DIR)
    if not themes:
        raise FileNotFoundError(f"No themes found in {THEMES_DIR}. Run calibration first.")
    # Prefer a theme the user calibrated over the bundled sample theme.
    own = [t for t in themes if t.stem != DEFAULT_THEME_NAME]
    return own[0] if own else themes[0]
