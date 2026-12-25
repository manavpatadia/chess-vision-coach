"""
evaluate_on_games.py
--------------------
Measures how well Shatranj's evaluations agree with Stockfish on positions
taken from real games (for example the games saved by play_match.py).

Why this script exists
    The first network beat the linear baseline easily on its validation set,
    yet lost to it over the board. Scoring both on positions from Shatranj's
    own games showed why: there the network was no more accurate than the
    linear model, because it had only ever seen positions from Stockfish-
    quality games. That finding led to training on self-play positions.

For every sampled position the error is
    (sigmoid(eval / 400) - sigmoid(stockfish_score / 400)) ** 2
reported separately for quiet positions, tactical ones (Stockfish's best
move is a capture or promotion) and positions in check.

Usage:
    python training/evaluate_on_games.py training/matches/*.pgn
    python training/evaluate_on_games.py games.pgn --extra old_net.npz

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chess_coach.engine import find_stockfish  # noqa: E402
from chess_coach.shatranj.nnue import EVAL_SCALE, LinearNetwork, Network  # noqa: E402


def sigmoid(x: float) -> float:
    """Win probability for a centipawn-like score."""
    return 1.0 / (1.0 + np.exp(-x / EVAL_SCALE))


def sample_positions(paths: list[str], every: int, limit: int) -> list[chess.Board]:
    """
    Collect positions from PGN files.

    Args:
        paths: PGN files.
        every: Take one position every `every` plies.
        limit: Stop after this many positions.

    Returns:
        List of boards (games that are already over are skipped).
    """
    boards = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            while (game := chess.pgn.read_game(handle)) is not None:
                board = game.board()
                for ply, move in enumerate(game.mainline_moves()):
                    board.push(move)
                    if ply % every == 0 and not board.is_game_over():
                        boards.append(board.copy(stack=False))
                        if len(boards) >= limit:
                            return boards
    return boards


def main() -> None:
    """Label sampled positions with Stockfish and print the error table."""
    parser = argparse.ArgumentParser(description="Compare evaluations on positions from real games.")
    parser.add_argument("pgn", nargs="+", help="PGN files with games.")
    parser.add_argument("--extra", default=None, help="Another network .npz to compare.")
    parser.add_argument("--every", type=int, default=2, help="Sample one position every N plies.")
    parser.add_argument("--limit", type=int, default=3000, help="Maximum positions.")
    parser.add_argument("--nodes", type=int, default=3000, help="Stockfish nodes per label.")
    args = parser.parse_args()

    evaluators = {"network": Network(), "linear": LinearNetwork()}
    if args.extra:
        evaluators[Path(args.extra).stem] = Network(args.extra)

    boards = sample_positions(args.pgn, args.every, args.limit)
    errors = {kind: {name: [] for name in evaluators} for kind in ("quiet", "tactical", "check")}
    with chess.engine.SimpleEngine.popen_uci(find_stockfish()) as engine:
        for board in boards:
            info = engine.analyse(board, chess.engine.Limit(nodes=args.nodes))
            score = info["score"].pov(board.turn)
            if score.is_mate() or not info.get("pv"):
                continue
            target = sigmoid(max(-3000, min(3000, score.score())))
            best = info["pv"][0]
            if board.is_check():
                kind = "check"
            elif board.is_capture(best) or best.promotion:
                kind = "tactical"
            else:
                kind = "quiet"
            for name, evaluator in evaluators.items():
                errors[kind][name].append((sigmoid(evaluator.evaluate_board(board)) - target) ** 2)

    print(f"{len(boards)} positions sampled\n")
    print(f"{'positions':10s} {'count':>6s}  " + "  ".join(f"{name:>14s}" for name in evaluators))
    for kind, by_name in errors.items():
        count = len(next(iter(by_name.values())))
        if count:
            print(f"{kind:10s} {count:6d}  " + "  ".join(f"{np.mean(v):14.4f}" for v in by_name.values()))


if __name__ == "__main__":
    main()
