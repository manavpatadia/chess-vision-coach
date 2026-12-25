"""
search.py
---------
Shatranj's search: how the engine looks ahead.

The rules of chess (legal moves, check, repetition) come from python-chess.
Everything that decides which moves to look at and how deeply is written
here:

    Iterative deepening   search 1 ply, then 2, then 3 ... until time runs
                          out; each finished depth is a usable answer and
                          seeds the move ordering of the next one.
    Negamax alpha-beta    with principal variation search (PVS): the first
                          move gets a full window, the rest a zero-width
                          window that is re-searched only if it surprises.
    Aspiration windows    the next depth starts with a narrow window around
                          the last score and widens only on a fail.
    Quiescence search     at the horizon, keep playing captures (and all
                          moves when in check) until the position is quiet,
                          so the evaluation never sees a hanging queen.
    Transposition table   remembers positions already searched (same
                          position reached by a different move order).
    Move ordering         TT move, captures by MVV-LVA (most valuable victim,
                          least valuable attacker), promotions, killer moves,
                          history heuristic.
    Pruning               null-move pruning, reverse futility pruning,
                          futility pruning, late move pruning and late move
                          reductions (LMR). Check extensions.
    MultiPV               the best N root moves, each with its own score and
                          line, by re-searching the root without the moves
                          already found.

Scores are centipawns from the side to move's point of view. Mates are
encoded as MATE - plies, so a faster mate scores higher.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import chess
import chess.polyglot

from .nnue import Network, move_changes, updated

INFINITY = 100_000
MATE = 32_000
MATE_BOUND = MATE - 1_000      # anything above this is a forced mate
MAX_PLY = 96

EXACT, LOWER, UPPER = 0, 1, 2  # transposition table bound types

# Rough piece values, only used for move ordering and delta pruning.
ORDER_VALUES = (0, 100, 320, 330, 500, 900, 20_000)

# Pruning margins (centipawns) and limits, by remaining depth.
REVERSE_FUTILITY_MARGIN = 85
FUTILITY_MARGINS = (0, 140, 280)
LATE_MOVE_LIMITS = (0, 6, 10, 16)
DELTA_MARGIN = 200
ASPIRATION_WINDOW = 40

# Late move reduction table: deeper and later moves are reduced more.
LMR = [[0] * 64 for _ in range(64)]
for _depth in range(1, 64):
    for _count in range(1, 64):
        LMR[_depth][_count] = int(0.8 + math.log(_depth) * math.log(_count) / 2.4)


class SearchStopped(Exception):
    """Raised inside the search when time is up or a stop was requested."""


def _zobrist_key(board: chess.Board) -> int:
    """
    Hashable key of a position (pieces, side to move, castling, en passant).

    Args:
        board: Position.

    Returns:
        Polyglot Zobrist hash.
    """
    return chess.polyglot.zobrist_hash(board)


# python-chess has a much faster internal key (about 1 us instead of 13 us).
# It is private API, so fall back to the public Zobrist hash if it disappears.
position_key = getattr(chess.Board, "_transposition_key", _zobrist_key)


@dataclass
class Limits:
    """
    When the search should stop. All times are in seconds.

    Attributes:
        movetime: Think exactly this long (minus a small safety margin).
        depth: Stop after this depth is finished.
        nodes: Stop after this many nodes.
        wtime, btime: Remaining clock time for White / Black.
        winc, binc: Increment per move for White / Black.
        movestogo: Moves until the next time control, if any.
        infinite: Search until stop() is called.
    """

    movetime: float | None = None
    depth: int | None = None
    nodes: int | None = None
    wtime: float | None = None
    btime: float | None = None
    winc: float = 0.0
    binc: float = 0.0
    movestogo: int | None = None
    infinite: bool = False


@dataclass
class RootLine:
    """
    One candidate move found at the root.

    Attributes:
        move: The move.
        score: Score in centipawns for the side to move (mates near +/-MATE).
        pv: Expected continuation, starting with `move`.
        depth: Depth this line was searched to.
    """

    move: chess.Move
    score: int
    pv: list[chess.Move] = field(default_factory=list)
    depth: int = 0


class Searcher:
    """
    The search engine. One instance can analyse many positions; it keeps its
    transposition table and history between searches of the same game.
    """

    def __init__(self, network: Network, hash_mb: int = 64):
        """
        Args:
            network: Evaluation network.
            hash_mb: Approximate memory for the transposition table, in MB.
        """
        self.network = network
        self.stop_event = threading.Event()
        self.set_hash(hash_mb)
        self.new_game()

    # ------------------------------------------------------------------ setup

    def set_hash(self, hash_mb: int) -> None:
        """
        Change the transposition table size (clears it).

        Args:
            hash_mb: Approximate memory in MB. A Python dict entry (key tuple,
                value tuple and move object) takes roughly 300 bytes.
        """
        self.max_entries = max(10_000, int(hash_mb) * 1024 * 1024 // 300)
        self.tt: dict = {}

    def new_game(self) -> None:
        """Forget everything learned about the previous game."""
        self.tt = {}
        self.history = [[0] * 64 for _ in range(64)]
        self.killers = [[None, None] for _ in range(MAX_PLY + 1)]

    def stop(self) -> None:
        """Ask a running search to stop as soon as possible."""
        self.stop_event.set()

    # ------------------------------------------------------------------ public

    def search(self, board: chess.Board, limits: Limits, multipv: int = 1,
               on_info: Callable[[int, list[RootLine], int, float], None] | None = None,
               history_keys: list | None = None,
               stop_event: threading.Event | None = None) -> list[RootLine]:
        """
        Search a position.

        Args:
            board: Position to search (not modified).
            limits: When to stop.
            multipv: Number of best moves to return.
            on_info: Called after every finished depth with
                (depth, lines, nodes, seconds) - used for UCI "info" output.
            history_keys: position_key() of earlier positions in the game,
                so repetitions of the game history are seen as draws.
            stop_event: Event that interrupts the search when set. A fresh
                one is used if none is given.

        Returns:
            Best lines, best first. Empty if there is no legal move.
        """
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.root_board = board.copy(stack=False)
        self.root_accumulator = self.network.refresh(self.root_board)
        self.base_keys = list(history_keys or [])
        self.nodes = 0
        self.max_nodes = limits.nodes
        self.started = time.monotonic()
        self.soft_deadline, self.hard_deadline = self._deadlines(limits, board.turn)
        self._reset_state()

        legal = list(self.root_board.legal_moves)
        if not legal:
            return []
        multipv = max(1, min(multipv, len(legal)))
        max_depth = min(limits.depth or MAX_PLY - 4, MAX_PLY - 4)

        # Age the history scores and keep the table within its size limit.
        for row in self.history:
            for i in range(64):
                row[i] //= 8
        if len(self.tt) > self.max_entries:
            self.tt.clear()

        best_lines: list[RootLine] = []
        self.root_order = legal
        for depth in range(1, max_depth + 1):
            found: list[RootLine] = []
            try:
                for index in range(multipv):
                    excluded = [line.move for line in found]
                    previous = best_lines[index].score if index < len(best_lines) else None
                    score, move = self._root_with_aspiration(depth, excluded, previous)
                    if move is None:
                        break
                    found.append(RootLine(move, score, self._principal_variation(move), depth))
            except SearchStopped:
                self._reset_state()
                if found and depth > 1:
                    # Keep the newly finished lines, fill the rest from the last depth.
                    known = {line.move for line in found}
                    older = [line for line in best_lines if line.move not in known]
                    best_lines = found + older[:multipv - len(found)]
                break

            # A later line can come out better than an earlier one (the
            # earlier search used a different window), so sort by score.
            found.sort(key=lambda line: line.score, reverse=True)
            best_lines = found
            ordered = [line.move for line in found]
            self.root_order = ordered + [m for m in self.root_order if m not in ordered]
            if on_info:
                on_info(depth, best_lines, self.nodes, time.monotonic() - self.started)

            best = best_lines[0].score
            if abs(best) > MATE_BOUND and depth >= (MATE - abs(best)) + 2:
                break                          # exact mate found, deeper search changes nothing
            if self.soft_deadline is not None and time.monotonic() >= self.soft_deadline:
                break
            if len(legal) == 1 and depth >= 4:
                break                          # only one move: no need to think long
        return best_lines

    # ------------------------------------------------------------------ helpers

    def _deadlines(self, limits: Limits, turn: chess.Color) -> tuple[float | None, float | None]:
        """
        Work out when to stop.

        Returns:
            (soft, hard) monotonic times. Past the soft deadline no new depth
            is started; at the hard deadline the search is interrupted.
            (None, None) means no time limit.
        """
        if limits.infinite:
            return None, None
        if limits.movetime is not None:
            hard = max(0.02, limits.movetime - 0.03)
            return self.started + hard * 0.6, self.started + hard
        remaining = limits.wtime if turn == chess.WHITE else limits.btime
        if remaining is not None:
            increment = limits.winc if turn == chess.WHITE else limits.binc
            moves_left = limits.movestogo or 30
            budget = remaining / moves_left + increment * 0.8
            hard = min(remaining * 0.4, budget * 2.5)
            return self.started + budget * 0.6, self.started + max(0.02, hard)
        return None, None

    def _reset_state(self) -> None:
        """Put the working board and stacks back to the root position."""
        self.board = self.root_board.copy(stack=False)
        self.accumulators = [self.root_accumulator]
        self.keys = list(self.base_keys)

    def _check_limits(self) -> None:
        """Raise SearchStopped when the search has to end."""
        if self.stop_event.is_set():
            raise SearchStopped
        if self.hard_deadline is not None and time.monotonic() >= self.hard_deadline:
            raise SearchStopped
        if self.max_nodes is not None and self.nodes >= self.max_nodes:
            raise SearchStopped

    def _evaluate(self) -> int:
        """Network evaluation of the current position, kept away from mate scores."""
        score = self.network.evaluate(self.accumulators[-1], self.board.turn)
        return max(-MATE_BOUND + 1, min(MATE_BOUND - 1, score))

    def _make(self, move: chess.Move) -> None:
        """Play a move on the working board and update the accumulator."""
        added, removed = move_changes(self.board, move)
        self.accumulators.append(updated(self.network, self.accumulators[-1], added, removed))
        self.board.push(move)

    def _unmake(self) -> None:
        """Take back the last move."""
        self.board.pop()
        self.accumulators.pop()

    def _make_null(self) -> None:
        """Pass the turn (null move). The pieces do not change, so neither does the accumulator."""
        self.accumulators.append(self.accumulators[-1])
        self.board.push(chess.Move.null())

    def _has_pieces(self, color: chess.Color) -> bool:
        """
        True if `color` has a piece other than pawns and king. Null-move
        pruning is unsafe without one (zugzwang is common in pawn endings).
        """
        board = self.board
        return bool(board.occupied_co[color] & ~(board.pawns | board.kings))

    @staticmethod
    def _to_tt(score: int, ply: int) -> int:
        """Store mate scores relative to the node, not the root."""
        if score > MATE_BOUND:
            return score + ply
        if score < -MATE_BOUND:
            return score - ply
        return score

    @staticmethod
    def _from_tt(score: int, ply: int) -> int:
        """Inverse of _to_tt."""
        if score > MATE_BOUND:
            return score - ply
        if score < -MATE_BOUND:
            return score + ply
        return score

    def _store(self, key, depth: int, flag: int, score: int, move: chess.Move | None, ply: int) -> None:
        """Save a search result, keeping the deeper of two results for the same position."""
        old = self.tt.get(key)
        if old is None or depth >= old[0] or flag == EXACT:
            if old is None and len(self.tt) >= self.max_entries * 3 // 2:
                return                        # table full: keep what we have until the next search
            self.tt[key] = (depth, flag, self._to_tt(score, ply), move)

    def _ordered(self, moves: list[chess.Move], tt_move: chess.Move | None, ply: int) -> list[chess.Move]:
        """
        Sort moves so the most promising come first (better cut-offs).

        Order: TT move, captures (MVV-LVA), promotions, killers, then quiet
        moves by history score.
        """
        board = self.board
        piece_at = board.piece_type_at
        ep_square = board.ep_square
        first_killer, second_killer = self.killers[ply]
        history = self.history

        def score(move: chess.Move) -> int:
            if move == tt_move:
                return 100_000_000
            victim = piece_at(move.to_square)
            if victim is None and move.to_square == ep_square and piece_at(move.from_square) == chess.PAWN:
                victim = chess.PAWN
            if victim:
                return 10_000_000 + ORDER_VALUES[victim] * 16 - ORDER_VALUES[piece_at(move.from_square)] // 16
            if move.promotion:
                return 9_000_000 + move.promotion
            if move == first_killer:
                return 8_000_000
            if move == second_killer:
                return 7_000_000
            return history[move.from_square][move.to_square]

        return sorted(moves, key=score, reverse=True)

    def _principal_variation(self, first: chess.Move, max_length: int = 12) -> list[chess.Move]:
        """
        Expected line after a root move, read back from the transposition table.

        Args:
            first: The root move.
            max_length: Maximum line length in plies.

        Returns:
            The line, starting with `first`.
        """
        board = self.root_board.copy(stack=False)
        board.push(first)
        line = [first]
        seen = set()
        while len(line) < max_length:
            key = position_key(board)
            entry = self.tt.get(key)
            if entry is None or entry[3] is None or key in seen:
                break
            move = entry[3]
            if not board.is_legal(move):
                break
            seen.add(key)
            line.append(move)
            board.push(move)
        return line

    # ------------------------------------------------------------------ root

    def _root_with_aspiration(self, depth: int, excluded: list[chess.Move],
                              previous: int | None) -> tuple[int, chess.Move | None]:
        """
        Root search with an aspiration window around the previous score.

        Returns:
            (score, best move), move is None when no move is left.
        """
        if previous is None or depth < 4 or abs(previous) > MATE_BOUND:
            return self._root(depth, excluded, -INFINITY, INFINITY)
        window = ASPIRATION_WINDOW
        alpha, beta = previous - window, previous + window
        while True:
            score, move = self._root(depth, excluded, alpha, beta)
            if move is None or alpha < score < beta:
                return score, move
            window *= 4
            if window > 1_000:
                return self._root(depth, excluded, -INFINITY, INFINITY)
            alpha, beta = (score - window, beta) if score <= alpha else (alpha, score + window)

    def _root(self, depth: int, excluded: list[chess.Move], alpha: int,
              beta: int) -> tuple[int, chess.Move | None]:
        """
        Search every root move (except `excluded`) to `depth`.

        Returns:
            (best score, best move).
        """
        moves = [m for m in self.root_order if m not in excluded]
        if not moves:
            return -INFINITY, None
        self.keys.append(position_key(self.board))
        best_score, best_move = -INFINITY, None
        original_alpha = alpha
        for index, move in enumerate(moves):
            self._make(move)
            if index == 0:
                score = -self._negamax(depth - 1, -beta, -alpha, 1, True)
            else:
                score = -self._negamax(depth - 1, -alpha - 1, -alpha, 1, True)
                if alpha < score < beta:
                    score = -self._negamax(depth - 1, -beta, -alpha, 1, True)
            self._unmake()
            if score > best_score:
                best_score, best_move = score, move
            if score > alpha:
                alpha = score
                if score >= beta:
                    break
        self.keys.pop()
        if not excluded:
            flag = EXACT if original_alpha < best_score < beta else (LOWER if best_score >= beta else UPPER)
            self._store(position_key(self.board), depth, flag, best_score, best_move, 0)
        return best_score, best_move

    # ------------------------------------------------------------------ main search

    def _negamax(self, depth: int, alpha: int, beta: int, ply: int, allow_null: bool) -> int:
        """
        Alpha-beta search of the current position.

        Args:
            depth: Remaining depth in plies.
            alpha: Lower bound of the window.
            beta: Upper bound of the window.
            ply: Distance from the root.
            allow_null: False right after a null move (no two passes in a row).

        Returns:
            Score for the side to move.
        """
        self.nodes += 1
        if not self.nodes & 1023:
            self._check_limits()

        board = self.board
        key = position_key(board)
        halfmove = board.halfmove_clock
        if halfmove >= 100:
            return 0
        if halfmove >= 4 and key in self.keys[-halfmove:]:
            return 0                                   # repetition
        if chess.popcount(board.occupied) <= 4 and board.is_insufficient_material():
            return 0
        if ply >= MAX_PLY:
            return self._evaluate()

        # Mate distance pruning: no line can be better than mating right now.
        alpha = max(alpha, -MATE + ply)
        beta = min(beta, MATE - ply - 1)
        if alpha >= beta:
            return alpha

        in_check = board.is_check()
        if in_check:
            depth += 1                                 # check extension
        if depth <= 0:
            return self._quiesce(alpha, beta, ply)

        pv_node = beta - alpha > 1
        entry = self.tt.get(key)
        tt_move = None
        if entry is not None:
            entry_depth, entry_flag, entry_score, tt_move = entry
            if entry_depth >= depth and not pv_node:
                score = self._from_tt(entry_score, ply)
                if (entry_flag == EXACT or (entry_flag == LOWER and score >= beta)
                        or (entry_flag == UPPER and score <= alpha)):
                    return score

        static_eval = -INFINITY if in_check else self._evaluate()

        # Reverse futility: far above beta even after a safety margin.
        if (not pv_node and not in_check and abs(beta) < MATE_BOUND and depth <= 6
                and static_eval - REVERSE_FUTILITY_MARGIN * depth >= beta):
            return static_eval

        self.keys.append(key)
        try:
            # Null move: if passing still beats beta, a real move surely will.
            if (allow_null and not pv_node and not in_check and depth >= 3
                    and static_eval >= beta and self._has_pieces(board.turn)):
                reduction = 3 + depth // 4
                self._make_null()
                score = -self._negamax(depth - 1 - reduction, -beta, -beta + 1, ply + 1, False)
                self._unmake()
                if score >= beta:
                    return beta if score >= MATE_BOUND else score

            moves = list(board.legal_moves)
            if not moves:
                return -MATE + ply if in_check else 0
            if tt_move is not None and tt_move not in moves:
                tt_move = None

            best_score, best_move = -INFINITY, None
            original_alpha = alpha
            searched = 0
            for move in self._ordered(moves, tt_move, ply):
                capture = board.is_capture(move)
                quiet = not capture and move.promotion is None

                # Prune quiet moves that cannot matter at low depth, but only
                # once we already have a move that does not lose.
                if quiet and not pv_node and not in_check and searched and best_score > -MATE_BOUND:
                    if depth <= 3 and searched >= LATE_MOVE_LIMITS[depth]:
                        continue
                    if depth <= 2 and static_eval + FUTILITY_MARGINS[depth] <= alpha \
                            and not board.gives_check(move):
                        continue

                self._make(move)
                gives_check = board.is_check()
                if searched == 0:
                    score = -self._negamax(depth - 1, -beta, -alpha, ply + 1, True)
                else:
                    reduction = 0
                    if depth >= 3 and searched >= 3 and quiet and not in_check and not gives_check:
                        reduction = LMR[min(depth, 63)][min(searched, 63)] - (1 if pv_node else 0)
                        reduction = max(0, min(reduction, depth - 2))
                    score = -self._negamax(depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, True)
                    if score > alpha and reduction:
                        score = -self._negamax(depth - 1, -alpha - 1, -alpha, ply + 1, True)
                    if alpha < score < beta:
                        score = -self._negamax(depth - 1, -beta, -alpha, ply + 1, True)
                self._unmake()
                searched += 1

                if score > best_score:
                    best_score, best_move = score, move
                    if score > alpha:
                        alpha = score
                        if score >= beta:
                            if quiet:
                                killers = self.killers[ply]
                                if killers[0] != move:
                                    killers[1], killers[0] = killers[0], move
                                self.history[move.from_square][move.to_square] += depth * depth
                            break
        finally:
            self.keys.pop()

        flag = LOWER if best_score >= beta else (EXACT if best_score > original_alpha else UPPER)
        self._store(key, depth, flag, best_score, best_move, ply)
        return best_score

    def _quiesce(self, alpha: int, beta: int, ply: int) -> int:
        """
        Search only captures (all moves when in check) until the position is quiet.

        Args:
            alpha: Lower bound.
            beta: Upper bound.
            ply: Distance from the root.

        Returns:
            Score for the side to move.
        """
        self.nodes += 1
        if not self.nodes & 1023:
            self._check_limits()

        board = self.board
        if ply >= MAX_PLY:
            return self._evaluate()

        in_check = board.is_check()
        if in_check:
            moves = list(board.legal_moves)
            if not moves:
                return -MATE + ply
            best = -INFINITY
            stand_pat = -INFINITY
        else:
            stand_pat = self._evaluate()
            if stand_pat >= beta:
                return stand_pat
            alpha = max(alpha, stand_pat)
            best = stand_pat
            moves = list(board.generate_legal_captures())
            # Quiet queen promotions are as forcing as captures.
            promoting = board.pawns & board.occupied_co[board.turn] & (
                chess.BB_RANK_7 if board.turn == chess.WHITE else chess.BB_RANK_2)
            if promoting:
                moves += [m for m in board.generate_legal_moves(from_mask=promoting)
                          if m.promotion == chess.QUEEN and not board.is_capture(m)]

        piece_at = board.piece_type_at
        if in_check:
            ordered = self._ordered(moves, None, min(ply, MAX_PLY))
        else:
            # Captures only: MVV-LVA ordering, and drop captures that cannot
            # reach alpha even if they win the piece for free (delta pruning).
            scored = []
            for move in moves:
                victim = piece_at(move.to_square) or chess.PAWN
                if not move.promotion and stand_pat + ORDER_VALUES[victim] + DELTA_MARGIN < alpha:
                    continue
                scored.append((ORDER_VALUES[victim] * 16 - piece_at(move.from_square)
                               + (8000 if move.promotion else 0), move))
            scored.sort(key=lambda item: item[0], reverse=True)
            ordered = [move for _, move in scored]

        for move in ordered:
            self._make(move)
            score = -self._quiesce(-beta, -alpha, ply + 1)
            self._unmake()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if score >= beta:
                        break
        return best
