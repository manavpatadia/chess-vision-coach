"""
test_shatranj.py
----------------
Tests for Shatranj, the project's own engine: the network, the search and
the UCI front end.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import io
import random
import time

import chess
import chess.engine
import numpy as np
import pytest

from chess_coach.config import PROJECT_ROOT, load_settings
from chess_coach.engine import SHATRANJ, analyse_position
from chess_coach.shatranj import uci_command
from chess_coach.shatranj.nnue import LinearNetwork, Network, move_changes, updated
from chess_coach.shatranj.search import Limits, Searcher, position_key
from chess_coach.shatranj.uci import UciEngine, format_score


@pytest.fixture(scope="module")
def network():
    return Network()


@pytest.fixture(scope="module")
def searcher(network):
    return Searcher(network, hash_mb=32)


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------

@pytest.mark.parametrize("fen", [
    chess.STARTING_FEN,
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8",
    "8/5pk1/6p1/3R4/8/6P1/5PK1/3r4 b - - 0 40",
])
def test_colour_flipped_position_gets_the_same_evaluation(network, fen):
    board = chess.Board(fen)
    assert network.evaluate_board(board) == network.evaluate_board(board.mirror())


def test_material_advantage_is_recognised(network):
    # White to move and a queen up should be clearly good for White.
    board = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert network.evaluate_board(board) > 400
    board.turn = chess.BLACK
    assert network.evaluate_board(board) < -400


def test_incremental_updates_match_full_recompute(network):
    """Play random games (castling, en passant, promotions happen) and compare
    the incrementally updated accumulator with a fresh one after every move."""
    rng = random.Random(7)
    special = {"castle": 0, "ep": 0, "promo": 0}
    for _ in range(40):
        board = chess.Board()
        accumulator = network.refresh(board)
        for _ in range(120):
            moves = list(board.legal_moves)
            if not moves:
                break
            # Prefer special moves when available, so they are really tested.
            specials = [m for m in moves if board.is_castling(m) or board.is_en_passant(m) or m.promotion]
            move = rng.choice(specials) if specials and rng.random() < 0.7 else rng.choice(moves)
            special["castle"] += board.is_castling(move)
            special["ep"] += board.is_en_passant(move)
            special["promo"] += bool(move.promotion)
            added, removed = move_changes(board, move)
            accumulator = updated(network, accumulator, added, removed)
            board.push(move)
            assert np.allclose(accumulator, network.refresh(board), atol=1e-4), board.fen()
    assert all(count > 0 for count in special.values()), special


def test_linear_baseline_loads():
    linear = LinearNetwork()
    board = chess.Board()
    assert abs(linear.evaluate_board(board) - linear.evaluate_board(board.mirror())) <= 1


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------

@pytest.mark.parametrize("fen, best", [
    ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7"),   # mate in 1
    ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8"),                                 # back-rank mate
    ("r3k3/2q5/8/1N6/8/8/8/4K3 w - - 0 1", "b5c7"),                                    # fork wins the queen
    ("rnbqkb1r/pppp1ppp/5n2/4N3/8/8/PPPPQPPP/RNB1KB1R w KQkq - 2 5", "e5c6"),          # discovered check
])
def test_finds_tactics(searcher, fen, best):
    lines = searcher.search(chess.Board(fen), Limits(movetime=2.0))
    assert lines[0].move.uci() == best


def test_finds_a_mate_in_two(searcher):
    # 1. Qd8+! Bxd8 2. Re8# - the queen sacrifice is the only way to mate.
    board = chess.Board("r1b2k1r/ppp1bppp/8/1B1Q4/5q2/2P5/PPP2PPP/R3R1K1 w - - 1 1")
    lines = searcher.search(board, Limits(movetime=3.0))
    assert lines[0].move.uci() == "d5d8"
    assert lines[0].score == 32_000 - 3                  # mate in 3 plies


def test_does_not_allow_scholars_mate(searcher):
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    lines = searcher.search(board, Limits(movetime=1.5))
    board.push(lines[0].move)
    mate = chess.Move.from_uci("h5f7")
    if mate in board.legal_moves:
        board.push(mate)
        assert not board.is_checkmate()


def test_multipv_returns_distinct_sorted_lines(searcher):
    lines = searcher.search(chess.Board(), Limits(movetime=1.5), multipv=4)
    assert len(lines) == 4
    assert len({line.move for line in lines}) == 4
    scores = [line.score for line in lines]
    assert scores == sorted(scores, reverse=True)
    for line in lines:
        assert line.pv[0] == line.move


def test_respects_time_depth_and_node_limits(searcher):
    board = chess.Board("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8")
    started = time.monotonic()
    searcher.search(board, Limits(movetime=0.5))
    assert time.monotonic() - started < 0.8
    assert searcher.search(board, Limits(depth=3))[0].depth == 3
    searcher.search(board, Limits(nodes=3000))
    assert searcher.nodes < 3000 + 1100          # checked every 1024 nodes


def test_drawn_material_scores_zero(searcher):
    board = chess.Board("8/8/4k3/8/8/3NK3/8/8 w - - 0 1")    # king and knight vs king
    assert searcher.search(board, Limits(depth=6))[0].score == 0


def test_no_moves_returns_empty(searcher):
    mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert searcher.search(mated, Limits(depth=3)) == []


def test_repetition_in_game_history_counts_as_draw(network):
    # Black has only a rook against a queen: normally clearly lost. If the
    # position after 1... Rf8 already happened earlier in the game, playing
    # it again is a draw by repetition, and the search must prefer it.
    board = chess.Board("6rk/5Qpp/8/8/8/8/6PP/6K1 b - - 10 30")
    repeat = chess.Move.from_uci("g8f8")
    after = board.copy()
    after.push(repeat)
    normal = Searcher(network).search(board, Limits(depth=4))
    assert normal[0].score < -200
    lines = Searcher(network).search(board, Limits(depth=4), history_keys=[position_key(after)])
    assert lines[0].move == repeat
    assert lines[0].score == 0


# --------------------------------------------------------------------------
# UCI
# --------------------------------------------------------------------------

def run_uci(commands: list[str], wait: float = 0.0) -> str:
    """Feed commands to an in-process UCI engine and return everything it printed."""
    out = io.StringIO()
    engine = UciEngine(out)
    for command in commands:
        if command.startswith("sleep"):
            time.sleep(float(command.split()[1]))
            continue
        engine.handle(command)
    engine.stop_search()
    return out.getvalue()


def test_uci_handshake_and_options():
    text = run_uci(["uci", "isready"])
    assert "id name Shatranj" in text and "uciok" in text and "readyok" in text
    assert "option name MultiPV" in text and "option name Eval" in text


def test_uci_go_depth_returns_legal_move():
    text = run_uci(["position startpos moves e2e4 e7e5", "go depth 4", "sleep 3"])
    best = text.strip().splitlines()[-1].split()[1]
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    assert chess.Move.from_uci(best) in board.legal_moves


def test_uci_infinite_waits_for_stop():
    out = io.StringIO()
    engine = UciEngine(out)
    engine.handle("position fen 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
    engine.handle("go infinite")
    time.sleep(1.0)
    assert "bestmove" not in out.getvalue()       # mate found quickly, but no bestmove yet
    engine.handle("stop")
    assert out.getvalue().strip().splitlines()[-1] == "bestmove d1d8"


def test_uci_multipv_and_linear_eval():
    text = run_uci(["setoption name MultiPV value 3", "setoption name Eval value linear",
                    "position startpos", "go depth 3", "sleep 3"])
    assert "multipv 3" in text
    assert text.strip().splitlines()[-1].startswith("bestmove")


@pytest.mark.parametrize("score, text", [(35, "cp 35"), (31999, "mate 1"), (31997, "mate 2"),
                                         (-31998, "mate -1"), (-31996, "mate -2")])
def test_uci_score_format(score, text):
    assert format_score(score) == text


def test_python_chess_drives_shatranj_like_stockfish():
    with chess.engine.SimpleEngine.popen_uci(uci_command(), cwd=str(PROJECT_ROOT)) as engine:
        assert engine.id["name"].startswith("Shatranj")
        board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        info = engine.analyse(board, chess.engine.Limit(time=0.5))
        assert info["score"].white() == chess.engine.Mate(1)
        assert engine.play(chess.Board(), chess.engine.Limit(time=0.3)).move in chess.Board().legal_moves


def test_app_engine_layer_with_shatranj():
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    report = analyse_position(board, load_settings(), lines=2, think_time=1.0, engine=SHATRANJ)
    assert report.engine_name.startswith("Shatranj")
    assert len(report.lines) == 2
    assert report.threat.level == "serious" and report.threat.san == "Qxf7#"
