"""
train_nnue.py
-------------
Trains Shatranj's neural network on the positions from generate_data.py.

Written in plain numpy + scipy (no PyTorch/TensorFlow), so it runs on any
laptop CPU and every step of the maths is visible:

    forward   acc_us   = X_us   @ W_in + b_in        (X = sparse one-hot inputs)
              acc_them = X_them @ W_in + b_in        (same weights, flipped view)
              h        = [screlu(acc_us), screlu(acc_them)]
              out      = h @ w_out + b_out           (evaluation / 400)
    loss      mean( (sigmoid(out) - sigmoid(score / 400)) ** 2 )

Comparing win probabilities instead of raw centipawns stops a few huge
scores from dominating training: being +9 or +12 is "winning" either way.

Optimiser: Adam with mini-batches, learning-rate decay, and a held-out
validation set to keep the best epoch.

Self-play data (positions_selfplay_*.csv) gets special treatment, because
those are the positions Shatranj really meets in its games:
    * the validation set is taken from self-play positions, so the epoch
      kept is the one that evaluates Shatranj's own positions best
    * self-play positions are repeated --selfplay-weight times in training

The script also fits a LINEAR model on the same data (768 weights, one per
piece-square, no hidden layer). That is basically a learned piece-square
table, and it is what the network has to beat to be worth its cost.

Outputs (in chess_coach/shatranj/weights/):
    shatranj-nnue.npz     the network used by the engine
    shatranj-linear.npz   the linear baseline (for comparison)

Usage:
    python training/train_nnue.py --epochs 30 --hidden 128

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import chess
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chess_coach.shatranj.nnue import EVAL_SCALE, WEIGHTS_DIR, board_features  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE = DATA_DIR / "features_cache.npz"


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function, written to avoid overflow warnings."""
    return 0.5 * (1.0 + np.tanh(0.5 * x))


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_positions() -> tuple[list[str], np.ndarray, np.ndarray]:
    """
    Read every CSV in training/data and drop duplicate positions.

    Returns:
        (list of FENs, scores in centipawns for the side to move,
         boolean array: True for positions from self-play files)
    """
    seen: dict[str, int] = {}
    selfplay: set[str] = set()
    for path in sorted(DATA_DIR.glob("positions_*.csv")):
        from_selfplay = "selfplay" in path.name
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                fen, _, score = line.strip().rpartition(",")
                if not fen or len(fen.split()) < 4:
                    continue                             # e.g. a half-written last line
                try:
                    value = int(score)
                except ValueError:
                    continue
                key = " ".join(fen.split()[:4])          # ignore move counters
                seen[key] = value
                if from_selfplay:
                    selfplay.add(key)
    fens = list(seen)
    return (fens, np.array([seen[f] for f in fens], dtype=np.float32),
            np.array([f in selfplay for f in fens], dtype=bool))


def featurize(fens: list[str]) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """
    Turn positions into sparse input matrices.

    Args:
        fens: Positions (side to move included).

    Returns:
        (X_us, X_them): (N, 768) CSR matrices of 0/1, from the side to move's
        view and from the opponent's view.
    """
    rows_us, cols_us, rows_them, cols_them = [], [], [], []
    for row, fen in enumerate(fens):
        board = chess.Board(fen + " 0 1")
        us = board_features(board, board.turn)
        them = board_features(board, not board.turn)
        rows_us += [row] * len(us)
        cols_us += us
        rows_them += [row] * len(them)
        cols_them += them
        if row and row % 100_000 == 0:
            print(f"  featurized {row:,} positions")
    shape = (len(fens), 768)

    def build(r: list[int], c: list[int]) -> sp.csr_matrix:
        return sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=shape)

    return build(rows_us, cols_us), build(rows_them, cols_them)


def load_dataset() -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray, np.ndarray]:
    """
    Load positions and features, using a cache when the data has not changed.

    Returns:
        (X_us, X_them, scores, is_selfplay)
    """
    fens, scores, is_selfplay = load_positions()
    if not fens:
        sys.exit("No training data found. Run training/generate_data.py first.")
    if CACHE.exists():
        cached = np.load(CACHE, allow_pickle=False)
        if int(cached["count"]) == len(fens):
            print(f"Using cached features for {len(fens):,} positions")
            x_us = sp.csr_matrix((cached["us_data"], cached["us_indices"], cached["us_indptr"]),
                                 shape=(len(fens), 768))
            x_them = sp.csr_matrix((cached["them_data"], cached["them_indices"], cached["them_indptr"]),
                                   shape=(len(fens), 768))
            return x_us, x_them, cached["scores"], is_selfplay
    print(f"Featurizing {len(fens):,} positions ...")
    x_us, x_them = featurize(fens)
    np.savez(CACHE, count=len(fens), scores=scores,
             us_data=x_us.data, us_indices=x_us.indices, us_indptr=x_us.indptr,
             them_data=x_them.data, them_indices=x_them.indices, them_indptr=x_them.indptr)
    return x_us, x_them, scores, is_selfplay


# --------------------------------------------------------------------------
# Optimiser
# --------------------------------------------------------------------------

class Adam:
    """
    Adam optimiser for a dict of numpy parameters.

    Args:
        params: Name -> array (updated in place).
        lr: Learning rate.
    """

    def __init__(self, params: dict[str, np.ndarray], lr: float):
        self.params = params
        self.lr = lr
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads: dict[str, np.ndarray]) -> None:
        """Apply one update with the given gradients."""
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for name, grad in grads.items():
            self.m[name] = b1 * self.m[name] + (1 - b1) * grad
            self.v[name] = b2 * self.v[name] + (1 - b2) * grad * grad
            m_hat = self.m[name] / (1 - b1 ** self.t)
            v_hat = self.v[name] / (1 - b2 ** self.t)
            self.params[name] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def nnue_forward(params: dict, x_us: sp.csr_matrix, x_them: sp.csr_matrix):
    """
    Forward pass of the network.

    Returns:
        (output, cache for backward)
    """
    acc_us = x_us @ params["w_in"] + params["b_in"]
    acc_them = x_them @ params["w_in"] + params["b_in"]
    clip_us, clip_them = np.clip(acc_us, 0, 1), np.clip(acc_them, 0, 1)
    hidden = params["w_in"].shape[1]
    out = (clip_us ** 2) @ params["w_out"][:hidden] + (clip_them ** 2) @ params["w_out"][hidden:] + params["b_out"]
    return out, (acc_us, acc_them, clip_us, clip_them)


def nnue_backward(params: dict, x_us, x_them, cache, d_out: np.ndarray) -> dict:
    """
    Gradients of the loss with respect to every parameter.

    Args:
        params: Current parameters.
        x_us, x_them: Inputs of the batch.
        cache: From nnue_forward.
        d_out: dLoss/dOutput for each sample.

    Returns:
        Name -> gradient.
    """
    acc_us, acc_them, clip_us, clip_them = cache
    hidden = params["w_in"].shape[1]
    w_us, w_them = params["w_out"][:hidden], params["w_out"][hidden:]
    grads = {
        "w_out": np.concatenate([(clip_us ** 2).T @ d_out, (clip_them ** 2).T @ d_out]),
        "b_out": np.array(d_out.sum(), dtype=np.float32),
    }
    # d screlu(x) / dx = 2x inside (0, 1), 0 outside.
    d_acc_us = np.outer(d_out, w_us) * (2 * clip_us) * ((acc_us > 0) & (acc_us < 1))
    d_acc_them = np.outer(d_out, w_them) * (2 * clip_them) * ((acc_them > 0) & (acc_them < 1))
    grads["w_in"] = np.asarray(x_us.T @ d_acc_us + x_them.T @ d_acc_them, dtype=np.float32)
    grads["b_in"] = (d_acc_us.sum(axis=0) + d_acc_them.sum(axis=0)).astype(np.float32)
    return grads


def linear_forward(params: dict, x_us: sp.csr_matrix, _x_them=None):
    """Linear baseline: one weight per piece-square (a learned piece-square table)."""
    return x_us @ params["w"] + params["b"], None


def linear_backward(params: dict, x_us, _x_them, _cache, d_out: np.ndarray) -> dict:
    """Gradients of the linear baseline."""
    return {"w": np.asarray(x_us.T @ d_out, dtype=np.float32), "b": np.array(d_out.sum(), dtype=np.float32)}


def evaluate_loss(forward, params, x_us, x_them, target) -> float:
    """Mean squared error in win-probability space over a dataset."""
    total, count = 0.0, x_us.shape[0]
    for start in range(0, count, 65_536):
        end = start + 65_536
        out, _ = forward(params, x_us[start:end], x_them[start:end])
        total += float(((sigmoid(out) - target[start:end]) ** 2).sum())
    return total / count


def train(name: str, params: dict, forward, backward, data, epochs: int, batch: int, lr: float) -> dict:
    """
    Generic training loop with validation-based model selection.

    Args:
        name: Label for the log.
        params: Initial parameters (updated in place).
        forward, backward: Model functions.
        data: (x_us_train, x_them_train, t_train, x_us_val, x_them_val, t_val).
        epochs: Passes over the data.
        batch: Mini-batch size.
        lr: Starting learning rate (reduced 3x at 50% and 80% of training).

    Returns:
        The parameters of the best epoch (lowest validation loss).
    """
    x_us, x_them, target, vx_us, vx_them, v_target = data
    optimiser = Adam(params, lr)
    rng = np.random.default_rng(0)
    best_loss, best = float("inf"), {k: v.copy() for k, v in params.items()}
    count = x_us.shape[0]
    for epoch in range(1, epochs + 1):
        if epoch in (int(epochs * 0.5) + 1, int(epochs * 0.8) + 1):
            optimiser.lr /= 3
        started = time.time()
        order = rng.permutation(count)
        for start in range(0, count, batch):
            idx = order[start:start + batch]
            b_us, b_them, b_t = x_us[idx], x_them[idx], target[idx]
            out, cache = forward(params, b_us, b_them)
            prob = sigmoid(out)
            d_out = (2.0 * (prob - b_t) * prob * (1 - prob) / len(idx)).astype(np.float32)
            optimiser.step(backward(params, b_us, b_them, cache, d_out))
        val = evaluate_loss(forward, params, vx_us, vx_them, v_target)
        marker = ""
        if val < best_loss:
            best_loss, best = val, {k: v.copy() for k, v in params.items()}
            marker = "  *"
        print(f"[{name}] epoch {epoch:2d}  val loss {val:.5f}  lr {optimiser.lr:.1e}  "
              f"{time.time() - started:.0f}s{marker}")
    return best


def main() -> None:
    """Load data, train both models, save the weights."""
    parser = argparse.ArgumentParser(description="Train Shatranj's evaluation network.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden", type=int, default=128, help="Neurons per perspective.")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--selfplay-weight", type=int, default=3,
                        help="How many times each self-play position is used per epoch.")
    parser.add_argument("--skip-linear", action="store_true",
                        help="Reuse the saved linear baseline instead of training it again.")
    args = parser.parse_args()

    x_us, x_them, scores, is_selfplay = load_dataset()
    target = sigmoid(scores / EVAL_SCALE).astype(np.float32)
    count = x_us.shape[0]
    rng = np.random.default_rng(42)

    # Validate on self-play positions when there are enough of them.
    pool = np.flatnonzero(is_selfplay) if is_selfplay.sum() >= 5_000 else np.arange(count)
    n_val = max(500, len(pool) // 10) if pool.size < count else max(2_000, count // 30)
    n_val = min(n_val, max(1, len(pool) // 5))          # small datasets: keep 80% for training
    val_idx = rng.choice(pool, size=n_val, replace=False)
    train_mask = np.ones(count, dtype=bool)
    train_mask[val_idx] = False
    train_idx = np.flatnonzero(train_mask)
    extra = np.flatnonzero(train_mask & is_selfplay)
    train_idx = np.concatenate([train_idx] + [extra] * max(0, args.selfplay_weight - 1))
    data = (x_us[train_idx], x_them[train_idx], target[train_idx],
            x_us[val_idx], x_them[val_idx], target[val_idx])
    source = "self-play" if pool.size < count else "all"
    print(f"{count:,} positions ({int(is_selfplay.sum()):,} from self-play). Training rows: "
          f"{len(train_idx):,}; validating on {n_val:,} {source} positions")

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    linear_path = WEIGHTS_DIR / "shatranj-linear.npz"
    if args.skip_linear and linear_path.is_file():
        with np.load(linear_path) as saved:
            linear = {"w": saved["w"].astype(np.float32), "b": np.array(saved["b"], dtype=np.float32)}
    else:
        linear = {"w": np.zeros(768, dtype=np.float32), "b": np.zeros((), dtype=np.float32)}
        linear = train("linear", linear, linear_forward, linear_backward, data,
                       max(10, args.epochs // 2), args.batch, args.lr * 5)
        np.savez(linear_path, w=linear["w"], b=linear["b"], name=np.array("shatranj-linear"))

    hidden = args.hidden
    init = np.random.default_rng(1)
    params = {
        "w_in": init.normal(0, 0.05, (768, hidden)).astype(np.float32),
        "b_in": np.full(hidden, 0.5, dtype=np.float32),
        "w_out": init.normal(0, 0.1, 2 * hidden).astype(np.float32),
        "b_out": np.zeros((), dtype=np.float32),
    }
    params = train("nnue", params, nnue_forward, nnue_backward, data, args.epochs, args.batch, args.lr)
    np.savez(WEIGHTS_DIR / "shatranj-nnue.npz", w_in=params["w_in"], b_in=params["b_in"],
             w_out=params["w_out"], b_out=params["b_out"],
             name=np.array(f"shatranj-nnue-768x{hidden}x2"), positions=np.array(count))
    print(f"Saved weights to {WEIGHTS_DIR}")


if __name__ == "__main__":
    main()
