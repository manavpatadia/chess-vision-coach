"""
tactics.py
----------
Plain, verifiable chess facts about a position and a move.

Stockfish tells us WHICH move is best, but not WHY in words. This module
works out the "why" with simple, rule-based checks that python-chess can
prove (no guessing):

    * what a move captures, whether it gives check or mate
    * discovered checks (the check comes from a piece behind the one that moved)
    * which enemy pieces the moved piece attacks afterwards, and forks
    * which of your pieces were in danger and are now safe
    * whether the move stops the opponent's threat
    * hanging pieces (attacked and not defended, or attacked by a cheaper piece)
    * pinned pieces and checks the opponent has available

The explanation writer only ever talks about facts produced here, which is
why the explanations cannot invent tactics that are not on the board.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

from dataclasses import dataclass, field

import chess

# Usual teaching values. The king gets 0 because it can never be captured;
# checks are handled separately.
PIECE_VALUES = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
}


def color_name(color: chess.Color) -> str:
    """
    Args:
        color: chess.WHITE or chess.BLACK.

    Returns:
        "White" or "Black".
    """
    return "White" if color == chess.WHITE else "Black"


def describe_square(board: chess.Board, square: chess.Square) -> str:
    """
    Describe the piece on a square, e.g. "knight on f3".

    Args:
        board: Position.
        square: Square holding a piece.

    Returns:
        Short description. Returns "square e4" if the square is empty.
    """
    piece = board.piece_at(square)
    name = chess.square_name(square)
    return f"{chess.piece_name(piece.piece_type)} on {name}" if piece else f"square {name}"


def can_capture(board: chess.Board, from_square: chess.Square, to_square: chess.Square) -> bool:
    """
    Can the piece on `from_square` really capture on `to_square`?

    Handles the two common exceptions to "attacks = can capture":
        * a piece pinned to its own king can only move along the pin line
        * a king cannot capture a defended piece

    Args:
        board: Position (whose turn it is does not matter).
        from_square: Square of the capturing piece.
        to_square: Square being captured.

    Returns:
        True if the capture would be legal from a pin / king-safety view.
    """
    piece = board.piece_at(from_square)
    if piece is None:
        return False
    if board.is_pinned(piece.color, from_square) and to_square not in board.pin(piece.color, from_square):
        return False
    if piece.piece_type == chess.KING:
        return not board.is_attacked_by(not piece.color, to_square)
    return True


def effective_attackers(board: chess.Board, color: chess.Color, square: chess.Square) -> list[chess.Square]:
    """
    Pieces of `color` that can actually capture on `square`.

    Args:
        board: Position.
        color: Side whose attackers we want.
        square: Target square.

    Returns:
        List of squares of the attacking pieces.
    """
    return [sq for sq in board.attackers(color, square) if can_capture(board, sq, square)]


def defenders(board: chess.Board, color: chess.Color, square: chess.Square) -> list[chess.Square]:
    """
    Pieces of `color` that could recapture if the piece on `square` is taken.

    Same as effective_attackers(), except for the king: after the enemy
    captures on `square`, the king may take back as long as no SECOND enemy
    piece also controls that square.

    Args:
        board: Position.
        color: Side that is defending.
        square: Square of the defended piece.

    Returns:
        List of squares of the defending pieces.
    """
    enemy_count = len(board.attackers(not color, square))
    result = []
    for sq in board.attackers(color, square):
        piece = board.piece_at(sq)
        if piece.piece_type == chess.KING:
            if enemy_count <= 1:
                result.append(sq)
        elif can_capture(board, sq, square):
            result.append(sq)
    return result


@dataclass
class HangingPiece:
    """
    A piece that can be won.

    Attributes:
        square: Where it stands.
        description: e.g. "bishop on c4".
        reason: Why it is in danger, e.g. "not defended" or "attacked by a
            cheaper piece".
        attackers: Squares of the pieces attacking it.
    """

    square: chess.Square
    description: str
    reason: str
    attackers: list[chess.Square]


def hanging_pieces(board: chess.Board, color: chess.Color) -> list[HangingPiece]:
    """
    Find pieces of `color` that the opponent could win.

    Args:
        board: Position.
        color: Side whose pieces we check.

    Returns:
        List of HangingPiece, most valuable first.
    """
    found = []
    for square, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        attackers = effective_attackers(board, not color, square)
        if not attackers:
            continue
        guards = defenders(board, color, square)
        cheapest = min(PIECE_VALUES[board.piece_type_at(a)] or 100 for a in attackers)
        if not guards:
            king = board.king(color)
            if king is not None and king in board.attackers(color, square):
                reason = "only the king guards it, and the king cannot take back"
            else:
                reason = "not defended"
        elif cheapest < PIECE_VALUES[piece.piece_type]:
            reason = "attacked by a cheaper piece"
        else:
            continue
        found.append(HangingPiece(square, describe_square(board, square), reason, attackers))
    found.sort(key=lambda h: PIECE_VALUES[board.piece_type_at(h.square)], reverse=True)
    return found


def pinned_pieces(board: chess.Board, color: chess.Color) -> list[str]:
    """
    Describe pieces of `color` pinned to their own king.

    Args:
        board: Position.
        color: Side whose pieces we check.

    Returns:
        Sentences like "knight on c3 is pinned to the king by the bishop on b4".
    """
    king = board.king(color)
    result = []
    if king is None:
        return result
    for square, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        if not board.is_pinned(color, square):
            continue
        line = board.pin(color, square)
        pinner = next((sq for sq in line if board.color_at(sq) == (not color)
                       and board.piece_type_at(sq) in (chess.BISHOP, chess.ROOK, chess.QUEEN)), None)
        if pinner is not None:
            result.append(f"{describe_square(board, square)} is pinned to the king by the "
                          f"{describe_square(board, pinner)}")
    return result


def checks_available(board: chess.Board, color: chess.Color, limit: int = 4) -> list[str]:
    """
    Checking moves `color` could play if it were their turn.

    Args:
        board: Position.
        color: Side giving the checks.
        limit: Maximum number of moves to return.

    Returns:
        Moves in chess notation, e.g. ["Bb4+", "Qh4+"].
    """
    probe = board.copy(stack=False)
    probe.turn = color
    probe.ep_square = None
    if not probe.is_valid():
        return []
    moves = [probe.san(move) for move in probe.legal_moves if probe.gives_check(move)]
    return moves[:limit]


def material_count(board: chess.Board, color: chess.Color) -> int:
    """
    Total piece value of one side.

    Args:
        board: Position.
        color: Side to count.

    Returns:
        Sum of PIECE_VALUES (king excluded).
    """
    return sum(PIECE_VALUES[p.piece_type] for p in board.piece_map().values() if p.color == color)


def material_balance(board: chess.Board, color: chess.Color) -> int:
    """
    Material of `color` minus material of the opponent.

    Args:
        board: Position.
        color: Point of view.

    Returns:
        Balance in pawn units, e.g. +3 means a piece up.
    """
    return material_count(board, color) - material_count(board, not color)


def material_gain(board: chess.Board, moves: list[chess.Move], color: chess.Color,
                  max_plies: int = 8) -> int:
    """
    How much material `color` wins along a line of moves.

    We stop counting at a quiet moment (when the next move is not a capture),
    so a half-finished exchange is not mistaken for a win or a loss.

    Args:
        board: Starting position.
        moves: The line (e.g. Stockfish's principal variation).
        color: Point of view.
        max_plies: Look at most this many half-moves ahead.

    Returns:
        Change in material balance, in pawn units.
    """
    start = material_balance(board, color)
    probe = board.copy(stack=False)
    settled = start
    line = moves[:max_plies]
    for index, move in enumerate(line):
        if move not in probe.legal_moves:
            break
        probe.push(move)
        following = line[index + 1] if index + 1 < len(line) else None
        if following is None or following not in probe.legal_moves or not probe.is_capture(following):
            settled = material_balance(probe, color)
    return settled - start


@dataclass
class MoveFacts:
    """
    Facts about one move, all checked with python-chess.

    Attributes:
        san: Move in chess notation.
        piece: Name of the moving piece, e.g. "knight".
        from_square: Start square name, e.g. "e5".
        to_square: Target square name.
        captured: Name of the captured piece, or "" for no capture.
        check: True if it gives check.
        discovered_check_by: Description of the piece giving a discovered
            check, e.g. "queen on e2", or "".
        checkmate: True if it is checkmate.
        promotion: Name of the promotion piece, or "".
        castling: "kingside", "queenside" or "".
        targets: Enemy pieces the moved piece attacks after the move that
            matter (more valuable, undefended, or the king).
        fork: True if two or more such targets are attacked at once.
        saves: Your pieces that were in danger before and are safe after.
        material_won: Material you win along the engine's main line (pawn
            units; negative means you give material away).
        sacrifice: True if you are down material right after the opponent's
            reply, i.e. the move gives something up on purpose.
        stops_threat: True / False when we can tell whether the opponent's
            main threat is stopped, None when we cannot tell.
    """

    san: str
    piece: str
    from_square: str
    to_square: str
    captured: str = ""
    check: bool = False
    discovered_check_by: str = ""
    checkmate: bool = False
    promotion: str = ""
    castling: str = ""
    targets: list[str] = field(default_factory=list)
    fork: bool = False
    saves: list[str] = field(default_factory=list)
    material_won: int = 0
    sacrifice: bool = False
    stops_threat: bool | None = None


def _threat_is_stopped(after: chess.Board, threat: chess.Move, threat_mate_in: int | None) -> bool | None:
    """
    Check whether the opponent's threat still works after our move.

    Args:
        after: Position after our move (opponent to move).
        threat: The opponent's threatened move found by the engine.
        threat_mate_in: Mate distance if the threat was a forced mate, else None.

    Returns:
        True (stopped), False (still works) or None (cannot tell simply).
    """
    if threat not in after.legal_moves:
        return True
    captured = after.piece_at(threat.to_square)
    if after.is_en_passant(threat):
        captured = chess.Piece(chess.PAWN, not after.turn)
    capturer = after.piece_at(threat.from_square)
    test = after.copy(stack=False)
    test.push(threat)
    if test.is_checkmate():
        return False
    if threat_mate_in == 1:
        return True                     # the mate in one is gone
    if threat_mate_in:
        return None                     # longer mates cannot be judged this simply
    if captured is None or capturer is None:
        return None
    # Stopped when we can take back and the trade does not lose material.
    can_recapture = bool(effective_attackers(test, captured.color, threat.to_square))
    return can_recapture and PIECE_VALUES[capturer.piece_type] >= PIECE_VALUES[captured.piece_type]


def move_facts(board: chess.Board, move: chess.Move, line: list[chess.Move] | None = None,
               threat: chess.Move | None = None, threat_mate_in: int | None = None) -> MoveFacts:
    """
    Collect the facts about one move.

    Args:
        board: Position before the move.
        move: The move (must be legal).
        line: Engine's expected continuation starting with `move`. Used to
            measure material won and to spot sacrifices.
        threat: Opponent's main threat in the current position, if known.
        threat_mate_in: Mate distance if that threat is a forced mate.

    Returns:
        MoveFacts.
    """
    us = board.turn
    them = not us
    piece = board.piece_at(move.from_square)
    facts = MoveFacts(
        san=board.san(move),
        piece=chess.piece_name(piece.piece_type),
        from_square=chess.square_name(move.from_square),
        to_square=chess.square_name(move.to_square),
    )

    if board.is_en_passant(move):
        facts.captured = "pawn"
    elif board.is_capture(move):
        facts.captured = chess.piece_name(board.piece_type_at(move.to_square))
    if board.is_castling(move):
        facts.castling = "kingside" if board.is_kingside_castling(move) else "queenside"
    if move.promotion:
        facts.promotion = chess.piece_name(move.promotion)

    danger_before = {h.square for h in hanging_pieces(board, us)}

    after = board.copy(stack=False)
    after.push(move)
    facts.check = after.is_check()
    facts.checkmate = after.is_checkmate()

    if facts.check:
        moved_attacks_king = move.to_square in after.checkers()
        others = [sq for sq in after.checkers() if sq != move.to_square]
        if others and not moved_attacks_king:
            facts.discovered_check_by = describe_square(after, others[0])

    # What the moved piece attacks now.
    moved_type = after.piece_type_at(move.to_square)
    moved_value = PIECE_VALUES[moved_type]
    valuable = []
    for target in after.attacks(move.to_square):
        target_piece = after.piece_at(target)
        if target_piece is None or target_piece.color != them:
            continue
        if not can_capture(after, move.to_square, target):
            continue
        if target_piece.piece_type == chess.KING:
            valuable.append("the king")
            continue
        value = PIECE_VALUES[target_piece.piece_type]
        defended = bool(defenders(after, them, target))
        if value > moved_value or (not defended and value >= 1):
            valuable.append("the " + describe_square(after, target) + ("" if defended else " (undefended)"))
    facts.targets = valuable
    facts.fork = len(valuable) >= 2

    danger_after = {h.square for h in hanging_pieces(after, us)}
    for square in danger_before:
        if square == move.from_square and move.to_square not in danger_after:
            facts.saves.append(f"{facts.piece} (it was in danger on {facts.from_square})")
        elif square != move.from_square and square not in danger_after and after.piece_at(square):
            facts.saves.append(describe_square(after, square))

    if line and line[0] == move:
        facts.material_won = material_gain(board, line, us)
        # Down material right after the opponent's reply = a deliberate sacrifice.
        if len(line) >= 2 and not facts.checkmate:
            facts.sacrifice = material_gain(board, line[:2], us, max_plies=2) <= -2

    if threat is not None:
        facts.stops_threat = _threat_is_stopped(after, threat, threat_mate_in)
    return facts


def threat_facts(board: chess.Board, threat: chess.Move) -> dict:
    """
    Describe the opponent's threatened move in the position after a "pass".

    Args:
        board: Current position (it is OUR turn here).
        threat: The opponent's move found by the engine after the pass.

    Returns:
        Dict with keys "captures", "check", "checkmate", "piece".
    """
    passed = board.copy(stack=False)
    passed.turn = not board.turn
    passed.ep_square = None
    info = {"captures": "", "check": False, "checkmate": False, "piece": ""}
    if threat not in passed.legal_moves:
        return info
    mover = passed.piece_at(threat.from_square)
    info["piece"] = chess.piece_name(mover.piece_type) if mover else ""
    if passed.is_capture(threat) and passed.piece_at(threat.to_square):
        info["captures"] = describe_square(passed, threat.to_square)
    passed.push(threat)
    info["check"] = passed.is_check()
    info["checkmate"] = passed.is_checkmate()
    return info
