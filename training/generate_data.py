"""
generate_data.py
----------------
Creates the training data for Shatranj's neural network.

Each worker process plays fast games and writes down quiet positions
together with an evaluation:

    1. Start from the initial position and play 4-12 random moves, so every
       game starts somewhere different.
    2. From there, every position is searched by Stockfish with a small node
       budget (default 3000 nodes, roughly depth 9). The score becomes the
       label; the best move is usually played next.
    3. With a small probability a random legal move is played instead, so the
       data also contains the kind of slightly worse positions a real search
       has to evaluate.
    4. Only "quiet" positions are kept: not in check, and the best move is not
       a capture or a promotion. The network is used at the end of the
       quiescence search, where positions are quiet, so that is what it
       should learn.

Self-play mode (--mover shatranj)
    The moves are chosen by Shatranj itself (a quick search), while Stockfish
    still provides the labels. This matters: a network trained only on
    Stockfish-quality games was no better than a linear evaluation on the
    positions Shatranj actually meets in its own games. Engines like
    Stockfish train on their own self-play for the same reason.

Output: one CSV file per worker in training/data/, lines of "fen,score"
where score is in centipawns from the side to move's point of view.
Self-play files are called positions_selfplay_<n>.csv. The files are
appended to, so the script can be stopped and restarted.

Why Stockfish labels?
    Training a network from game results alone (like AlphaZero) needs
    millions of self-play games and large GPU budgets. Learning from a strong
    engine's shallow evaluations ("distillation") is how most hobby engines
    bootstrap their first network. The search that uses the network is
    entirely Shatranj's own.

Usage:
    python training/generate_data.py --workers 2 --positions 300000
    python training/generate_data.py --workers 2 --positions 200000 --mover shatranj

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import chess
import chess.engine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chess_coach.engine import find_stockfish  # noqa: E402
from chess_coach.shatranj.nnue import load_network  # noqa: E402
from chess_coach.shatranj.search import Limits, Searcher  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
MAX_ABS_SCORE = 3000          # skip decided positions (mates, huge material gaps)
RANDOM_MOVE_CHANCE = 0.08     # chance to play a random move instead of the best one
MAX_PLIES = 220               # stop very long games


def play_one_game(engine: chess.engine.SimpleEngine, nodes: int, rng: random.Random,
                  mover: Searcher | None = None, mover_nodes: int = 800) -> list[str]:
    """
    Play one game and collect labelled quiet positions.

    Args:
        engine: Running Stockfish instance (labels every position).
        nodes: Stockfish node budget for each label.
        rng: Random generator of this worker.
        mover: Shatranj searcher that chooses the moves (self-play mode), or
            None to let Stockfish choose them.
        mover_nodes: Node budget for Shatranj's move choice.

    Returns:
        CSV lines "fen,score".
    """
    if mover is not None:
        mover.new_game()
    board = chess.Board()
    for _ in range(rng.randint(4, 12)):
        moves = list(board.legal_moves)
        if not moves:
            return []
        board.push(rng.choice(moves))

    lines = []
    lopsided = 0
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        info = engine.analyse(board, chess.engine.Limit(nodes=nodes))
        pv = info.get("pv") or []
        if not pv:
            break
        best = pv[0]
        score = info["score"].pov(board.turn)

        quiet = not board.is_check() and not board.is_capture(best) and best.promotion is None
        if quiet and not score.is_mate() and abs(score.score()) <= MAX_ABS_SCORE:
            lines.append(f"{board.fen()},{score.score()}")

        # Stop once one side is clearly winning for a while: those positions
        # teach little and take long to play out.
        cp = score.score(mate_score=10_000)
        lopsided = lopsided + 1 if abs(cp) > 1500 else 0
        if lopsided >= 6:
            break

        if rng.random() < RANDOM_MOVE_CHANCE:
            board.push(rng.choice(list(board.legal_moves)))
        elif mover is not None:
            lines_found = mover.search(board, Limits(nodes=mover_nodes))
            board.push(lines_found[0].move if lines_found else best)
        else:
            board.push(best)
    return lines


def worker(worker_id: int, target: int, nodes: int, seed: int, mover_name: str, mover_nodes: int) -> None:
    """
    Generate positions until `target` lines exist in this worker's file.

    Args:
        worker_id: Number of this worker (used in the file name).
        target: Number of positions this worker should produce in total.
        nodes: Stockfish node budget per position.
        seed: Base random seed.
        mover_name: "stockfish" or "shatranj" (who chooses the moves).
        mover_nodes: Node budget for Shatranj's moves in self-play mode.
    """
    selfplay = mover_name == "shatranj"
    path = DATA_DIR / (f"positions_selfplay_{worker_id}.csv" if selfplay else f"positions_{worker_id}.csv")
    mover = Searcher(load_network("nnue"), hash_mb=32) if selfplay else None
    done = sum(1 for _ in path.open()) if path.exists() else 0
    rng = random.Random(seed + worker_id * 7919 + done)
    engine = chess.engine.SimpleEngine.popen_uci(find_stockfish())
    engine.configure({"Threads": 1, "Hash": 16})
    started = time.time()
    try:
        with path.open("a", encoding="utf-8") as out:
            while done < target:
                lines = play_one_game(engine, nodes, rng, mover, mover_nodes)
                if lines:
                    out.write("\n".join(lines) + "\n")
                    out.flush()
                    done += len(lines)
                if worker_id == 0:
                    rate = done / max(1.0, time.time() - started)
                    print(f"\rworker 0: {done:,}/{target:,} positions ({rate:.0f}/s)", end="", flush=True)
    finally:
        engine.quit()


def main() -> None:
    """Parse arguments and start the worker processes."""
    parser = argparse.ArgumentParser(description="Generate labelled positions for training.")
    parser.add_argument("--workers", type=int, default=2, help="Parallel processes (one Stockfish each).")
    parser.add_argument("--positions", type=int, default=300_000, help="Total positions to produce.")
    parser.add_argument("--nodes", type=int, default=3000, help="Stockfish nodes per position.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    parser.add_argument("--mover", choices=["stockfish", "shatranj"], default="stockfish",
                        help="Who chooses the moves. 'shatranj' = self-play data.")
    parser.add_argument("--mover-nodes", type=int, default=800,
                        help="Shatranj's node budget per move in self-play mode.")
    args = parser.parse_args()

    if find_stockfish() is None:
        sys.exit("Stockfish is needed to label positions; see engines/README.md")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    per_worker = -(-args.positions // args.workers)
    processes = [mp.Process(target=worker, args=(i, per_worker, args.nodes, args.seed,
                                                 args.mover, args.mover_nodes))
                 for i in range(args.workers)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    print("\nDone.")


if __name__ == "__main__":
    main()
