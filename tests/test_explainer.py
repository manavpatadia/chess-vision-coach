"""
test_explainer.py
-----------------
Tests for the explanation writers. The Gemini API is never called for real:
the client is replaced with small fakes so the tests run offline.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import sys
import types

import chess
import pytest

from chess_coach import explainer
from chess_coach.engine import EngineLine, EngineReport, ThreatReport
from chess_coach.explainer import collect_facts, explain, verdict, write_builtin, write_with_gemini


def petroff_report() -> tuple[chess.Board, EngineReport]:
    """A hand-made engine report for the Petroff trap (no engine needed)."""
    board = chess.Board("rnbqkb1r/pppp1ppp/5n2/4N3/8/8/PPPPQPPP/RNB1KB1R w KQkq - 2 5")
    pv = [chess.Move.from_uci(u) for u in ("e5c6", "d8e7", "c6e7", "f8e7")]
    second = [chess.Move.from_uci("e5g6")]
    report = EngineReport(
        lines=[
            EngineLine(move=pv[0], san="Nc6+", score_cp=590, mate=None, pv=pv,
                       pv_san=board.variation_san(pv), depth=20),
            EngineLine(move=second[0], san="Ng6+", score_cp=290, mate=None, pv=second,
                       pv_san=board.variation_san(second), depth=20),
        ],
        threat=ThreatReport(level="none", move=chess.Move.from_uci("f8e7"), san="Be7"),
        engine_name="Stockfish (fake)",
    )
    return board, report


def test_builtin_explanation_mentions_the_real_reasons():
    board, report = petroff_report()
    text = write_builtin(collect_facts(board, report))
    assert "Why **Nc6+** is the best move" in text
    assert "discovered check" in text
    assert "queen on d8" in text
    assert "6 points of material" in text
    assert "Ng6+" in text                         # compared with the alternative
    assert "no direct threat" in text


def test_facts_are_plain_json():
    import json
    board, report = petroff_report()
    facts = collect_facts(board, report)
    json.dumps(facts)                             # must not raise
    assert facts["best_move"]["san"] == "Nc6+"
    assert facts["side_to_move"] == "White"


@pytest.mark.parametrize("cp, mate, turn, words", [
    (20, None, chess.WHITE, "the position is about equal"),
    (120, None, chess.WHITE, "White is slightly better"),
    (200, None, chess.BLACK, "Black is clearly better"),
    (-500, None, chess.WHITE, "Black is winning"),
    (99_999, 1, chess.BLACK, "Black has a forced mate"),
])
def test_verdict_words(cp, mate, turn, words):
    assert verdict(cp, mate, turn) == words


def test_gemini_without_key_falls_back_with_a_warning():
    board, report = petroff_report()
    explanation, _ = explain(board, report, use_gemini=True, api_key="")
    assert explanation.source == "built-in"
    assert "GEMINI_API_KEY" in explanation.warning


def test_gemini_failure_falls_back(monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("Gemini request failed: quota exceeded.")
    monkeypatch.setattr(explainer, "write_with_gemini", broken)
    board, report = petroff_report()
    explanation, _ = explain(board, report, use_gemini=True, api_key="key")
    assert explanation.source == "built-in"
    assert "quota" in explanation.warning


def install_fake_genai(monkeypatch, answer: str) -> dict:
    """Replace google.genai with a fake that returns `answer` and records the call."""
    calls: dict = {}

    class FakeModels:
        def generate_content(self, model, contents, config):
            calls.update(model=model, contents=contents, config=config)
            return types.SimpleNamespace(text=answer)

    class FakeClient:
        def __init__(self, api_key):
            calls["api_key"] = api_key
            self.models = FakeModels()

    fake_types = types.SimpleNamespace(GenerateContentConfig=lambda **kw: kw)
    fake_genai = types.SimpleNamespace(Client=FakeClient, types=fake_types)
    google_pkg = types.ModuleType("google")
    google_pkg.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", google_pkg)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    return calls


def test_gemini_answer_is_used_when_it_looks_right(monkeypatch):
    calls = install_fake_genai(monkeypatch, "#### Why **Nc6+** is the best move\nIt wins the queen.")
    board, report = petroff_report()
    explanation, _ = explain(board, report, use_gemini=True, api_key="secret", model="gemini-flash-latest")
    assert explanation.source == "gemini"
    assert calls["api_key"] == "secret"
    assert calls["model"] == "gemini-flash-latest"
    assert '"san": "Nc6+"' in calls["contents"]        # the facts were sent
    assert "ONLY the facts" in calls["config"]["system_instruction"]


def test_gemini_answer_without_the_best_move_is_rejected(monkeypatch):
    install_fake_genai(monkeypatch, "Play Qh5, it is very strong.")
    board, report = petroff_report()
    with pytest.raises(RuntimeError):
        write_with_gemini(collect_facts(board, report), "secret", "gemini-flash-latest")


def test_game_over_text():
    board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    explanation, facts = explain(board, EngineReport(game_over="Checkmate - the game is already over."))
    assert explanation.text.startswith("Checkmate")
    assert facts == {}
