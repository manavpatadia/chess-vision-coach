"""
analyse.py
----------
Command-line version of the app: screenshot (or FEN) in, best move,
explanation and threats out.

Examples:
    python scripts/analyse.py --image samples/white_discovered_check.png
    python scripts/analyse.py --image samples/white_discovered_check.png --engine shatranj
    python scripts/analyse.py --image my_game.png --side black --time 5
    python scripts/analyse.py --fen "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3"
    python scripts/analyse.py --image my_game.png --svg result.svg --gemini

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chess_coach.board_detector import BoardNotFoundError, load_image  # noqa: E402
from chess_coach.config import load_settings  # noqa: E402
from chess_coach.engine import EngineFailedError, EngineNotFoundError, format_score  # noqa: E402
from chess_coach.piece_recognizer import load_theme  # noqa: E402
from chess_coach.pipeline import coach, find_theme, recognise  # noqa: E402
from chess_coach.position_builder import board_from_fen  # noqa: E402


def parse_args() -> argparse.Namespace:
    """
    Read the command-line options.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Find the best move in a chess screenshot.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Screenshot or photo of the board.")
    source.add_argument("--fen", help="Analyse a FEN directly instead of an image.")
    parser.add_argument("--theme", default=None,
                        help="Theme name or .npz path (default: your newest theme).")
    parser.add_argument("--orientation", choices=["auto", "white", "black"], default="auto",
                        help="Which side is at the bottom of the screenshot.")
    parser.add_argument("--side", choices=["auto", "white", "black"], default="auto",
                        help="Side to move.")
    parser.add_argument("--engine", choices=["stockfish", "shatranj"], default=None,
                        help="Engine to use (default: CHESS_ENGINE from .env, else stockfish).")
    parser.add_argument("--time", type=float, default=None, help="Engine thinking time in seconds.")
    parser.add_argument("--lines", type=int, default=3, help="Number of candidate moves (1-5).")
    parser.add_argument("--gemini", action="store_true", help="Let Gemini write the explanation.")
    parser.add_argument("--svg", default=None, help="Also save the annotated board to this SVG file.")
    return parser.parse_args()


def main() -> int:
    """
    Run the analysis and print the report.

    Returns:
        Process exit code (0 = success).
    """
    args = parse_args()
    # Never crash on a console that cannot show a character (old Windows code pages).
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    settings = load_settings()
    white_at_bottom = True

    if args.fen:
        board, problems = board_from_fen(args.fen)
        if args.orientation == "black":
            white_at_bottom = False
        elif args.orientation == "auto" and board is not None:
            white_at_bottom = board.turn == chess.WHITE    # show it from the mover's side
    else:
        try:
            theme_path = find_theme(args.theme)
            theme = load_theme(theme_path)
            result = recognise(load_image(args.image), theme, args.orientation, args.side)
        except (FileNotFoundError, ValueError, BoardNotFoundError) as exc:
            print(f"Error: {exc}")
            return 1
        position = result.position
        board, problems = position.board, position.problems
        white_at_bottom = position.white_at_bottom
        print(f"Theme      : {theme.name} ({theme_path.name})")
        print(f"Board found: {result.detected.method}, score {result.detected.score:.2f}")
        print(f"Orientation: {'White' if white_at_bottom else 'Black'} at the bottom "
              f"({position.orientation_reason})")
        print(f"To move    : {'White' if board.turn else 'Black'} ({position.side_reason})")
        for note in position.notes:
            print(f"Note       : {note}")
        if result.low_confidence_squares:
            print(f"Check these squares, the reading was unsure: {', '.join(result.low_confidence_squares)}")

    if board is None or problems:
        print("The position cannot be analysed:")
        for problem in problems:
            print(f"  - {problem}")
        if board is not None and args.image:
            print(f"FEN read: {board.fen()}")
            print("Fix it with --orientation/--side, or pass a corrected position with --fen.")
        return 1

    print(f"FEN        : {board.fen()}")
    print()
    try:
        report = coach(board, settings, white_at_bottom, lines=args.lines,
                       think_time=args.time, use_gemini=args.gemini, engine=args.engine)
    except (EngineNotFoundError, EngineFailedError) as exc:
        print(f"Engine error: {exc}")
        return 1

    if report.engine.lines:
        print(f"Engine     : {report.engine.engine_name}")
        print("Best moves :")
        for number, line in enumerate(report.engine.lines, start=1):
            score = format_score(line.score_cp, line.mate, board.turn)
            print(f"  {number}. {line.san:<8} {score:>7}   {line.pv_san}")
        print()
    print(report.explanation.text)
    if report.explanation.warning:
        print(f"\n(Note: {report.explanation.warning})")

    if args.svg:
        Path(args.svg).write_text(report.svg, encoding="utf-8")
        print(f"\nAnnotated board saved to {args.svg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
