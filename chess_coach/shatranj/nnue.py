"""
nnue.py
-------
Shatranj's evaluation: a small neural network in the style of NNUE
("efficiently updatable neural network", the idea Stockfish switched to in
2020), written in plain numpy.

Network
    input   768 features = 2 colours x 6 piece types x 64 squares (one-hot)
    hidden  two accumulators of HIDDEN neurons, one seen from White's side and
            one seen from Black's side (the board flipped), sharing weights
    output  1 number, the evaluation for the side to move

    eval = w_out . [screlu(acc_side_to_move), screlu(acc_other_side)] + b_out
    screlu(x) = clip(x, 0, 1) ** 2

Why it is fast
    A chess move changes only 2-4 of the 768 inputs (piece leaves a square,
    lands on another, maybe a capture). So instead of recomputing the hidden
    layer, we keep it in an "accumulator" and add/subtract the weight rows of
    the inputs that changed. That is the "efficiently updatable" part.

    Both perspectives are stored together as one (2, HIDDEN) array, so one
    numpy operation updates both at once.

Symmetry
    Features are defined relative to each side ("my pawn on my 2nd rank"), so
    a position and its colour-flipped mirror get exactly the same evaluation.
    The tests check this.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_WEIGHTS = WEIGHTS_DIR / "shatranj-nnue.npz"
LINEAR_WEIGHTS = WEIGHTS_DIR / "shatranj-linear.npz"

# The network's raw output is turned into centipawns with this factor. It
# matches the scale used in training (win probability = sigmoid(cp / 400)).
EVAL_SCALE = 400.0


def feature_index(perspective: chess.Color, color: chess.Color, piece_type: chess.PieceType,
                  square: chess.Square) -> int:
    """
    Input index (0-767) of one piece, seen from one side of the board.

    Pieces of the perspective's own colour use indices 0-383, the opponent's
    pieces 384-767. Black's perspective flips the board vertically, so "my
    pawn on my second rank" has the same index for both sides.

    Args:
        perspective: Side whose view we use.
        color: Colour of the piece.
        piece_type: chess.PAWN ... chess.KING.
        square: Square of the piece (0 = a1).

    Returns:
        Feature index.
    """
    relative_square = square if perspective == chess.WHITE else square ^ 56
    side = 0 if color == perspective else 1
    return (side * 6 + piece_type - 1) * 64 + relative_square


def piece_key(color: chess.Color, piece_type: chess.PieceType, square: chess.Square) -> int:
    """
    Absolute key (0-767) of a piece on a square, independent of perspective.

    Args:
        color: Colour of the piece.
        piece_type: chess.PAWN ... chess.KING.
        square: Square of the piece.

    Returns:
        Key used to look up the combined (2, HIDDEN) weight rows.
    """
    return ((0 if color == chess.WHITE else 6) + piece_type - 1) * 64 + square


def board_features(board: chess.Board, perspective: chess.Color) -> list[int]:
    """
    Active input indices of a position from one side's view (used by training).

    Args:
        board: Position.
        perspective: Side whose view we use.

    Returns:
        List of feature indices, one per piece.
    """
    return [feature_index(perspective, piece.color, piece.piece_type, square)
            for square, piece in board.piece_map().items()]


class Network:
    """
    The trained network, ready for fast evaluation.

    Attributes:
        hidden: Number of hidden neurons per perspective.
        name: Name stored in the weights file.
    """

    def __init__(self, path: Path | str = DEFAULT_WEIGHTS):
        """
        Load weights from an .npz file written by training/train_nnue.py.

        Args:
            path: Weights file.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Network weights not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            w_in = data["w_in"].astype(np.float32)        # (768, HIDDEN)
            b_in = data["b_in"].astype(np.float32)        # (HIDDEN,)
            w_out = data["w_out"].astype(np.float32)      # (2 * HIDDEN,)
            b_out = float(data["b_out"])
            self.name = str(data["name"]) if "name" in data else path.stem

        self.hidden = w_in.shape[1]
        # rows[key] = weight rows for (White's view, Black's view) of that piece.
        rows = np.zeros((768, 2, self.hidden), dtype=np.float32)
        for color in chess.COLORS:
            for piece_type in chess.PIECE_TYPES:
                for square in chess.SQUARES:
                    key = piece_key(color, piece_type, square)
                    rows[key, 0] = w_in[feature_index(chess.WHITE, color, piece_type, square)]
                    rows[key, 1] = w_in[feature_index(chess.BLACK, color, piece_type, square)]
        self.rows = rows
        self.bias = np.stack([b_in, b_in])
        own, other = w_out[:self.hidden], w_out[self.hidden:]
        # Output weights arranged for "White to move" and "Black to move".
        self.out_white_flat = np.concatenate([own, other])
        self.out_black_flat = np.concatenate([other, own])
        self.out_bias = b_out

    def refresh(self, board: chess.Board) -> np.ndarray:
        """
        Build the accumulator for a position from scratch.

        Args:
            board: Position.

        Returns:
            (2, HIDDEN) float32 accumulator (row 0 = White's view).
        """
        keys = [piece_key(p.color, p.piece_type, sq) for sq, p in board.piece_map().items()]
        return self.bias + self.rows[keys].sum(axis=0)

    def evaluate(self, accumulator: np.ndarray, turn: chess.Color) -> int:
        """
        Evaluate a position from its accumulator.

        Args:
            accumulator: (2, HIDDEN) accumulator of the position.
            turn: Side to move.

        Returns:
            Evaluation in centipawns for the side to move.
        """
        activated = np.clip(accumulator, 0.0, 1.0).ravel()
        activated *= activated
        weights = self.out_white_flat if turn == chess.WHITE else self.out_black_flat
        return int((float(activated @ weights) + self.out_bias) * EVAL_SCALE)

    def evaluate_board(self, board: chess.Board) -> int:
        """
        Convenience wrapper: evaluate a board without keeping an accumulator.

        Args:
            board: Position.

        Returns:
            Evaluation in centipawns for the side to move.
        """
        return self.evaluate(self.refresh(board), board.turn)


def move_changes(board: chess.Board, move: chess.Move) -> tuple[list[int], list[int]]:
    """
    Which piece keys appear and disappear when `move` is played.

    Must be called BEFORE the move is pushed on the board.

    Args:
        board: Position before the move.
        move: A legal move.

    Returns:
        (added keys, removed keys).
    """
    us = board.turn
    them = not us
    piece_type = board.piece_type_at(move.from_square)
    removed = [piece_key(us, piece_type, move.from_square)]

    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if board.is_kingside_castling(move):
            king_to, rook_from, rook_to = chess.square(6, rank), chess.square(7, rank), chess.square(5, rank)
        else:
            king_to, rook_from, rook_to = chess.square(2, rank), chess.square(0, rank), chess.square(3, rank)
        removed.append(piece_key(us, chess.ROOK, rook_from))
        return [piece_key(us, chess.KING, king_to), piece_key(us, chess.ROOK, rook_to)], removed

    if board.is_en_passant(move):
        captured_square = move.to_square - 8 if us == chess.WHITE else move.to_square + 8
        removed.append(piece_key(them, chess.PAWN, captured_square))
    else:
        captured = board.piece_type_at(move.to_square)
        if captured:
            removed.append(piece_key(them, captured, move.to_square))

    return [piece_key(us, move.promotion or piece_type, move.to_square)], removed


def updated(network: Network, accumulator: np.ndarray, added: list[int], removed: list[int]) -> np.ndarray:
    """
    New accumulator after some pieces appeared and disappeared.

    Args:
        network: The network (holds the weight rows).
        accumulator: Accumulator before the change (not modified).
        added: Piece keys that appeared.
        removed: Piece keys that disappeared.

    Returns:
        A new (2, HIDDEN) accumulator.
    """
    result = accumulator.copy()
    rows = network.rows
    for key in added:
        result += rows[key]
    for key in removed:
        result -= rows[key]
    return result


class LinearNetwork:
    """
    The linear baseline: one learned weight per piece on each square (a
    "piece-square table"), no hidden layer. It has the same interface as
    Network so the search can use either, which is how the README's
    network-vs-linear comparison was played.
    """

    def __init__(self, path: Path | str = LINEAR_WEIGHTS):
        """
        Args:
            path: Weights file written by training/train_nnue.py.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Linear weights not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            weights = data["w"].astype(np.float32)
            self.out_bias = float(data["b"])
        self.name = "shatranj-linear"
        self.hidden = 1
        rows = np.zeros((768, 2, 1), dtype=np.float32)
        for color in chess.COLORS:
            for piece_type in chess.PIECE_TYPES:
                for square in chess.SQUARES:
                    key = piece_key(color, piece_type, square)
                    rows[key, 0, 0] = weights[feature_index(chess.WHITE, color, piece_type, square)]
                    rows[key, 1, 0] = weights[feature_index(chess.BLACK, color, piece_type, square)]
        self.rows = rows
        self.bias = np.zeros((2, 1), dtype=np.float32)

    def refresh(self, board: chess.Board) -> np.ndarray:
        """Accumulator from scratch: sum of the piece-square weights, per side."""
        keys = [piece_key(p.color, p.piece_type, sq) for sq, p in board.piece_map().items()]
        return self.bias + self.rows[keys].sum(axis=0)

    def evaluate(self, accumulator: np.ndarray, turn: chess.Color) -> int:
        """Evaluation in centipawns for the side to move."""
        row = 0 if turn == chess.WHITE else 1
        return int((float(accumulator[row, 0]) + self.out_bias) * EVAL_SCALE)

    def evaluate_board(self, board: chess.Board) -> int:
        """Evaluate a board without keeping an accumulator."""
        return self.evaluate(self.refresh(board), board.turn)


def load_network(kind: str = "nnue"):
    """
    Load one of the shipped evaluators.

    Args:
        kind: "nnue" (default, the neural network) or "linear" (baseline).

    Returns:
        Network or LinearNetwork.
    """
    return LinearNetwork() if kind == "linear" else Network()
