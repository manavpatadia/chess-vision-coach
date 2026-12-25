"""
play_match.py
-------------
Plays a match between two UCI engines and estimates their Elo difference.

Used to measure Shatranj honestly:
    * against Stockfish limited to a calibrated strength (UCI_Elo), which
      gives an approximate rating on the CCRL 40/4 scale
    * against itself with the linear evaluation, which shows how much the
      neural network is worth

Every opening from a fixed list is played twice, once with each colour, so
neither engine gets an opening advantage. Clocks are real: an engine that
runs out of time loses.

Examples:
    python training/play_match.py --engine1 shatranj --engine2 stockfish --elo2 1600 --games 40
    python training/play_match.py --engine1 shatranj --engine2 shatranj-linear --games 40 --tc 10+0.1

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chess_coach.config import PROJECT_ROOT  # noqa: E402
from chess_coach.engine import find_stockfish  # noqa: E402
from chess_coach.shatranj import uci_command  # noqa: E402

MATCH_DIR = Path(__file__).resolve().parent / "matches"

# Short, balanced openings. Each is played once with each colour.
OPENINGS = [
    "e4 e5 Nf3 Nc6 Bc4 Bc5",             # Italian
    "e4 e5 Nf3 Nc6 Bb5 a6",              # Ruy Lopez
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6",     # Sicilian
    "e4 e6 d4 d5 Nc3 Nf6",               # French
    "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5",     # Caro-Kann
    "d4 d5 c4 e6 Nc3 Nf6",               # Queen's Gambit Declined
    "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6",        # King's Indian
    "c4 e5 Nc3 Nf6 Nf3 Nc6",             # English
    "d4 d5 c4 c6 Nf3 Nf6",               # Slav
    "e4 d5 exd5 Qxd5 Nc3 Qa5",           # Scandinavian
    "d4 Nf6 c4 e6 Nc3 Bb4",              # Nimzo-Indian
    "d4 d5 Bf4 Nf6 e3 e6",               # London
    "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4",    # Petroff
    "e4 g6 d4 Bg7 Nc3 d6",               # Modern
    "d4 f5 g3 Nf6 Bg2 e6",               # Dutch
    "Nf3 d5 g3 Nf6 Bg2 c6",              # Reti
    "e4 e5 Nc3 Nf6 f4 d5",               # Vienna
    "d4 Nf6 c4 c5 d5 e6",                # Benoni
    "e4 c5 Nc3 Nc6 g3 g6",               # Closed Sicilian
    "d4 Nf6 Nf3 e6 c4 b6",               # Queen's Indian
]


def open_engine(spec: str, elo: int | None):
    """
    Start an engine from a short name.

    Args:
        spec: "shatranj", "shatranj-linear" or "stockfish".
        elo: For Stockfish: limit its strength to this UCI_Elo (None = full strength).

    Returns:
        Running python-chess SimpleEngine.
    """
    if spec.startswith("shatranj"):
        engine = chess.engine.SimpleEngine.popen_uci(uci_command(), cwd=str(PROJECT_ROOT))
        engine.configure({"Hash": 64, "Eval": "linear" if spec == "shatranj-linear" else "nnue"})
        return engine
    engine = chess.engine.SimpleEngine.popen_uci(find_stockfish())
    options = {"Threads": 1, "Hash": 16}
    if elo:
        options.update({"UCI_LimitStrength": True, "UCI_Elo": elo})
    engine.configure(options)
    return engine


def play_game(job: tuple) -> tuple[float, str]:
    """
    Play one game.

    Args:
        job: (game number, opening SAN, engine1 is White?, spec1, elo1, spec2, elo2, base,
              increment, depth). When depth is set, both engines search to that fixed
              depth instead of playing on a clock.

    Returns:
        (score for engine1: 1 / 0.5 / 0, PGN text)
    """
    number, opening, engine1_white, spec1, elo1, spec2, elo2, base, increment, depth = job
    engines = {True: open_engine(spec1, elo1), False: open_engine(spec2, elo2)}
    color_of = {chess.WHITE: engine1_white, chess.BLACK: not engine1_white}   # True = engine1
    board = chess.Board()
    for san in opening.split():
        board.push_san(san)
    clocks = {chess.WHITE: base, chess.BLACK: base}
    result = None
    try:
        while not board.is_game_over(claim_draw=True) and board.ply() < 400:
            mover = board.turn
            engine = engines[color_of[mover]]
            if depth:
                played = engine.play(board, chess.engine.Limit(depth=depth))
            else:
                limit = chess.engine.Limit(white_clock=clocks[chess.WHITE], black_clock=clocks[chess.BLACK],
                                           white_inc=increment, black_inc=increment)
                started = time.monotonic()
                played = engine.play(board, limit)
                clocks[mover] -= time.monotonic() - started
                if clocks[mover] < 0:
                    result = "0-1" if mover == chess.WHITE else "1-0"       # lost on time
                    break
                clocks[mover] += increment
            board.push(played.move)
    finally:
        for engine in engines.values():
            engine.quit()

    if result is None:
        result = board.result(claim_draw=True)
        if result == "*":
            result = "1/2-1/2"
    white_score = {"1-0": 1.0, "0-1": 0.0}.get(result, 0.5)
    score = white_score if engine1_white else 1.0 - white_score

    game = chess.pgn.Game.from_board(board)
    name1 = spec1 + (f" (Elo {elo1})" if elo1 else "")
    name2 = spec2 + (f" (Elo {elo2})" if elo2 else "")
    game.headers.update({"Event": "Shatranj test match", "Round": str(number), "Result": result,
                         "White": name1 if engine1_white else name2,
                         "Black": name2 if engine1_white else name1,
                         "TimeControl": f"depth {depth}" if depth else f"{base:g}+{increment:g}"})
    return score, str(game)


def elo_difference(scores: list[float]) -> tuple[float, float, float]:
    """
    Elo difference implied by a list of game scores, with a 95% interval.

    Args:
        scores: 1 / 0.5 / 0 per game, from engine1's point of view.

    Returns:
        (elo, low, high). Infinite values mean a 100% or 0% score.
    """
    def to_elo(p: float) -> float:
        if p <= 0:
            return -math.inf
        if p >= 1:
            return math.inf
        return -400 * math.log10(1 / p - 1)

    n = len(scores)
    mean = sum(scores) / n
    variance = sum((s - mean) ** 2 for s in scores) / max(1, n - 1)
    margin = 1.96 * math.sqrt(variance / n)
    return to_elo(mean), to_elo(mean - margin), to_elo(mean + margin)


def main() -> None:
    """Run the match and print the result."""
    parser = argparse.ArgumentParser(description="Play a match between two engines.")
    parser.add_argument("--engine1", default="shatranj", choices=["shatranj", "shatranj-linear", "stockfish"])
    parser.add_argument("--engine2", default="stockfish", choices=["shatranj", "shatranj-linear", "stockfish"])
    parser.add_argument("--elo1", type=int, default=None, help="UCI_Elo limit if engine1 is Stockfish.")
    parser.add_argument("--elo2", type=int, default=None, help="UCI_Elo limit if engine2 is Stockfish.")
    parser.add_argument("--games", type=int, default=40, help="Number of games (rounded to pairs).")
    parser.add_argument("--tc", default="30+0.3", help="Time control per game: seconds+increment.")
    parser.add_argument("--depth", type=int, default=None,
                        help="Fixed search depth for both engines instead of a clock.")
    parser.add_argument("--concurrency", type=int, default=2, help="Games played at the same time.")
    args = parser.parse_args()

    base, _, increment = args.tc.partition("+")
    base, increment = float(base), float(increment or 0)
    jobs = []
    for number in range(args.games):
        opening = OPENINGS[(number // 2) % len(OPENINGS)]
        jobs.append((number + 1, opening, number % 2 == 0, args.engine1, args.elo1,
                     args.engine2, args.elo2, base, increment, args.depth))

    MATCH_DIR.mkdir(parents=True, exist_ok=True)
    speed = f"depth{args.depth}" if args.depth else args.tc
    label = f"{args.engine1}{args.elo1 or ''}_vs_{args.engine2}{args.elo2 or ''}_{speed}"
    pgn_path = MATCH_DIR / f"{label}.pgn"
    scores = []
    with mp.Pool(args.concurrency) as pool, pgn_path.open("w", encoding="utf-8") as pgn:
        for score, game in pool.imap_unordered(play_game, jobs):
            scores.append(score)
            pgn.write(game + "\n\n")
            pgn.flush()
            wins, draws = scores.count(1.0), scores.count(0.5)
            print(f"\rgames {len(scores)}/{len(jobs)}  +{wins} ={draws} -{len(scores) - wins - draws}",
                  end="", flush=True)

    wins, draws = scores.count(1.0), scores.count(0.5)
    losses = len(scores) - wins - draws
    elo, low, high = elo_difference(scores)
    print(f"\n\n{args.engine1} vs {args.engine2}{f' (Elo {args.elo2})' if args.elo2 else ''} at {speed}")
    print(f"Result: +{wins} ={draws} -{losses}  score {sum(scores) / len(scores):.1%}")
    print(f"Elo difference: {elo:+.0f}  (95% interval {low:+.0f} .. {high:+.0f})")
    print(f"Games saved to {pgn_path}")


if __name__ == "__main__":
    main()
