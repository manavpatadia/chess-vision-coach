"""
test_tactics.py
---------------
Tests for the rule-based chess facts (no engine needed).

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import chess

from chess_coach.tactics import (checks_available, defenders, hanging_pieces, material_gain, move_facts,
                                 pinned_pieces, threat_facts)


def test_knight_fork_is_detected():
    board = chess.Board("r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1")
    facts = move_facts(board, chess.Move.from_uci("b5c7"))
    assert facts.check
    assert facts.fork
    assert "the king" in facts.targets
    assert any("rook on a8" in t for t in facts.targets)


def test_discovered_check_names_the_checking_piece():
    board = chess.Board("rnbqkb1r/pppp1ppp/5n2/4N3/8/8/PPPPQPPP/RNB1KB1R w KQkq - 2 5")
    facts = move_facts(board, chess.Move.from_uci("e5c6"))
    assert facts.discovered_check_by == "queen on e2"
    assert any("queen on d8" in t for t in facts.targets)


def test_capture_promotion_and_castling_facts():
    board = chess.Board("3r3k/4P3/8/8/8/8/8/R3K2R w KQ - 0 1")
    promo = move_facts(board, chess.Move.from_uci("e7d8q"))
    assert promo.captured == "rook" and promo.promotion == "queen"
    castle = move_facts(board, chess.Move.from_uci("e1g1"))
    assert castle.castling == "kingside"


def test_checkmate_fact():
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    assert move_facts(board, chess.Move.from_uci("h5f7")).checkmate


def test_hanging_pieces_and_reasons():
    # The bishop on c4 is attacked by the d5 pawn (cheaper) and the knight on
    # g5 has no defender at all.
    board = chess.Board("4k3/8/8/3p2N1/2B5/8/8/4K3 w - - 0 1")
    found = {chess.square_name(h.square): h.reason for h in hanging_pieces(board, chess.WHITE)}
    assert found == {"c4": "not defended"}
    board = chess.Board("4k3/8/8/3p4/2B5/1P6/8/4K3 w - - 0 1")
    found = {chess.square_name(h.square): h.reason for h in hanging_pieces(board, chess.WHITE)}
    assert found == {"c4": "attacked by a cheaper piece"}


def test_king_cannot_defend_a_square_attacked_twice():
    # Scholar's mate set-up: f7 is hit by queen and bishop, only the king guards it.
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    assert defenders(board, chess.BLACK, chess.F7) == []
    reasons = [h.reason for h in hanging_pieces(board, chess.BLACK) if h.square == chess.F7]
    assert reasons and "king" in reasons[0]


def test_pins_and_available_checks():
    board = chess.Board("4k3/8/8/8/1b6/2N5/8/4K3 w - - 0 1")
    assert pinned_pieces(board, chess.WHITE) == [
        "knight on c3 is pinned to the king by the bishop on b4"]
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    assert "Qxf7#" in checks_available(board, chess.WHITE)


def test_material_gain_waits_for_the_exchange_to_finish():
    # Undefended queen: Qxd5 simply wins it.
    board = chess.Board("4k3/8/8/3q4/8/8/3Q4/3RK3 w - - 0 1")
    assert material_gain(board, [chess.Move.from_uci("d2d5")], chess.WHITE) == 9

    # Defended queen: Qxd5 cxd5 Rxd5. Counting after the first capture would
    # say +9; the finished exchange is only a pawn.
    board = chess.Board("4k3/8/2p5/3q4/8/8/3Q4/3RK3 w - - 0 1")
    line = [chess.Move.from_uci(u) for u in ("d2d5", "c6d5", "d1d5")]
    assert material_gain(board, line, chess.WHITE) == 1
    assert material_gain(board, line[:2], chess.WHITE) == 0


def test_threat_facts_describe_the_opponents_idea():
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    info = threat_facts(board, chess.Move.from_uci("h5f7"))
    assert info["checkmate"] is True
    assert info["captures"] == "pawn on f7"


def test_move_that_blocks_the_threat_is_recognised():
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    threat = chess.Move.from_uci("h5f7")
    good = move_facts(board, chess.Move.from_uci("g7g6"), threat=threat, threat_was_mate=True)
    bad = move_facts(board, chess.Move.from_uci("a7a6"), threat=threat, threat_was_mate=True)
    assert good.stops_threat is True
    assert bad.stops_threat is False


def test_sacrifice_is_flagged_only_when_material_is_given_up():
    # Greek gift: Bxh7+ Kxh7 gives up the bishop for a pawn.
    board = chess.Board("r1bq1rk1/pppn1ppp/4p3/3pP3/1b1P4/2NB1N2/PPP2PPP/R2QK2R w KQ - 0 8")
    line = [chess.Move.from_uci("d3h7"), chess.Move.from_uci("g8h7")]
    assert move_facts(board, line[0], line=line).sacrifice
    # Nc6+ in the Petroff trap only looks loose; it wins the queen.
    board = chess.Board("rnbqkb1r/pppp1ppp/5n2/4N3/8/8/PPPPQPPP/RNB1KB1R w KQkq - 2 5")
    line = [chess.Move.from_uci(u) for u in ("e5c6", "d8e7", "c6e7", "f8e7")]
    facts = move_facts(board, line[0], line=line)
    assert not facts.sacrifice
    assert facts.material_won == 6
