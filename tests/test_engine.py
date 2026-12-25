"""
test_engine.py
--------------
Tests for finding Stockfish, formatting scores and the analysis itself.
Tests that need the engine are skipped when Stockfish is not installed.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import os
import stat

import chess
import pytest

from chess_coach import engine as engine_module
from chess_coach.config import load_settings
from chess_coach.engine import EngineNotFoundError, analyse_position, find_stockfish, format_score
from conftest import needs_stockfish

SETTINGS = load_settings()


@pytest.mark.parametrize("cp, mate, turn, text", [
    (135, None, chess.WHITE, "+1.35"),
    (135, None, chess.BLACK, "-1.35"),
    (-40, None, chess.WHITE, "-0.40"),
    (99_997, 3, chess.WHITE, "M3"),
    (99_998, 2, chess.BLACK, "-M2"),
    (-99_998, -2, chess.BLACK, "M2"),
])
def test_format_score_is_from_whites_point_of_view(cp, mate, turn, text):
    assert format_score(cp, mate, turn) == text


def test_finds_engine_in_project_engines_folder(tmp_path, monkeypatch):
    folder = tmp_path / "engines" / "stockfish"
    folder.mkdir(parents=True)
    name = "stockfish-windows-x86-64-avx2.exe" if os.name == "nt" else "stockfish-ubuntu-x86-64"
    fake = folder / name
    fake.write_text("not really an engine")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    (folder / "stockfish.h").write_text("source file, must be ignored")
    monkeypatch.setattr(engine_module, "ENGINES_DIR", tmp_path / "engines")
    monkeypatch.setattr(engine_module.shutil, "which", lambda _name: None)
    monkeypatch.setattr(engine_module, "COMMON_LOCATIONS", ())
    assert find_stockfish() == str(fake)


def test_explicit_path_wins(tmp_path):
    fake = tmp_path / "my-stockfish.exe"
    fake.write_text("x")
    assert find_stockfish(str(fake)) == str(fake)


def test_missing_engine_gives_a_helpful_error(monkeypatch):
    monkeypatch.setattr(engine_module, "find_stockfish", lambda _preferred="": None)
    with pytest.raises(EngineNotFoundError, match="stockfishchess.org"):
        analyse_position(chess.Board(), SETTINGS, engine="stockfish")


def test_engine_problem_reports_what_is_missing(monkeypatch):
    from chess_coach.engine import engine_problem
    assert engine_problem("shatranj", SETTINGS) == ""
    monkeypatch.setattr(engine_module, "find_stockfish", lambda _preferred="": None)
    assert "Stockfish was not found" in engine_problem("stockfish", SETTINGS)
    assert engine_problem("shatranj", SETTINGS) == ""      # our engine needs no download


def test_game_over_positions_need_no_engine(monkeypatch):
    monkeypatch.setattr(engine_module, "find_stockfish", lambda _preferred="": None)
    mate = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert "Checkmate" in analyse_position(mate, SETTINGS).game_over
    stalemate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert "Stalemate" in analyse_position(stalemate, SETTINGS).game_over


def test_illegal_position_is_refused():
    with pytest.raises(ValueError):
        analyse_position(chess.Board("8/8/8/8/8/8/8/8 w - - 0 1"), SETTINGS)


@needs_stockfish
def test_finds_mate_in_one():
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    report = analyse_position(board, SETTINGS, lines=3, think_time=0.5, engine="stockfish")
    assert report.lines[0].san == "Qxf7#"
    assert report.lines[0].mate == 1
    assert len(report.lines) == 3


@needs_stockfish
def test_threat_of_mate_is_reported():
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    report = analyse_position(board, SETTINGS, think_time=0.5, engine="stockfish")
    assert report.threat.level == "serious"
    assert report.threat.san == "Qxf7#"
    assert report.lines[0].san in ("g6", "Qe7", "Qf6", "Nh6")


@needs_stockfish
def test_big_advantage_is_not_mistaken_for_a_threat():
    # White has Nc6+ winning the queen; Black's "threat" after a pass is just
    # a quiet developing move and must not be reported as serious.
    board = chess.Board("rnbqkb1r/pppp1ppp/5n2/4N3/8/8/PPPPQPPP/RNB1KB1R w KQkq - 2 5")
    report = analyse_position(board, SETTINGS, think_time=0.5, engine="stockfish")
    assert report.lines[0].san == "Nc6+"
    assert report.threat.level == "none"


@needs_stockfish
def test_in_check_is_reported():
    board = chess.Board("rnbqkbnr/ppp2ppp/8/1B1pp3/4P3/8/PPPP1PPP/RNBQK1NR b KQkq - 1 3")
    report = analyse_position(board, SETTINGS, think_time=0.3, engine="stockfish")
    assert report.threat.level == "in_check"
    assert report.lines
