"""
uci.py
------
Universal Chess Interface (UCI) front end for Shatranj.

UCI is the text protocol every chess GUI (Arena, Cute Chess, BanksiaGUI,
lichess-bot ...) and python-chess use to talk to engines. Speaking it means
the Streamlit app drives Shatranj with the very same code it uses for
Stockfish, and you can load Shatranj into any chess program.

Supported commands
    uci, isready, ucinewgame, setoption, position, go, stop, quit
    plus two debugging helpers: "d" (show the board) and "eval".

Supported "go" options
    movetime, wtime/btime/winc/binc/movestogo, depth, nodes, infinite

Engine options
    Hash (MB), MultiPV (number of lines), Eval ("nnue" or "linear")

The search runs in a background thread so that "stop" and "isready" are
answered while the engine is thinking, as the protocol requires.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import sys
import threading
import traceback

import chess

from . import AUTHOR, NAME, VERSION
from .nnue import load_network
from .search import MATE, MATE_BOUND, Limits, RootLine, Searcher, position_key


def format_score(score: int) -> str:
    """
    UCI score text.

    Args:
        score: Centipawns, or a mate score near +/-MATE.

    Returns:
        "cp 35", "mate 3" or "mate -2".
    """
    if score > MATE_BOUND:
        return f"mate {(MATE - score + 1) // 2}"
    if score < -MATE_BOUND:
        return f"mate {-((MATE + score) // 2)}"
    return f"cp {score}"


class UciEngine:
    """
    State of one UCI session.

    Args:
        output: Stream to write responses to (stdout by default).
    """

    def __init__(self, output=None):
        self.output = output or sys.stdout
        self.output_lock = threading.Lock()
        self.hash_mb = 64
        self.multipv = 1
        self.eval_kind = "nnue"
        self.searcher = Searcher(load_network(self.eval_kind), self.hash_mb)
        self.board = chess.Board()
        self.history_keys: list = []
        self.thread: threading.Thread | None = None
        self.stop_flag = threading.Event()

    # ------------------------------------------------------------------ output

    def send(self, text: str) -> None:
        """Write one line to the GUI and flush immediately."""
        with self.output_lock:
            self.output.write(text + "\n")
            self.output.flush()

    def report(self, depth: int, lines: list[RootLine], nodes: int, seconds: float) -> None:
        """Send UCI "info" lines after a finished depth (called by the search)."""
        nps = int(nodes / seconds) if seconds > 0 else 0
        for index, line in enumerate(lines, start=1):
            pv = " ".join(move.uci() for move in line.pv)
            self.send(f"info depth {depth} multipv {index} score {format_score(line.score)} "
                      f"nodes {nodes} nps {nps} time {int(seconds * 1000)} pv {pv}")

    # ------------------------------------------------------------------ commands

    def handle(self, line: str) -> bool:
        """
        Process one command from the GUI.

        Args:
            line: Raw input line.

        Returns:
            False when the engine should exit ("quit"), True otherwise.
        """
        tokens = line.strip().split()
        if not tokens:
            return True
        command, args = tokens[0], tokens[1:]

        if command == "uci":
            self.send(f"id name {NAME} {VERSION}")
            self.send(f"id author {AUTHOR}")
            self.send("option name Hash type spin default 64 min 1 max 2048")
            self.send("option name MultiPV type spin default 1 min 1 max 10")
            self.send("option name Eval type combo default nnue var nnue var linear")
            self.send("uciok")
        elif command == "isready":
            self.send("readyok")
        elif command == "ucinewgame":
            self.stop_search()
            self.searcher.new_game()
        elif command == "setoption":
            self.stop_search()
            self.set_option(args)
        elif command == "position":
            self.stop_search()
            self.set_position(args)
        elif command == "go":
            self.stop_search()
            self.start_search(self.parse_go(args))
        elif command == "stop":
            self.stop_search()
        elif command == "quit":
            self.stop_search()
            return False
        elif command == "d":
            self.send(str(self.board))
            self.send(f"Fen: {self.board.fen()}")
        elif command == "eval":
            self.send(f"Evaluation: {self.searcher.network.evaluate_board(self.board)} cp (side to move)")
        else:
            self.send(f"info string unknown command: {command}")
        return True

    def set_option(self, args: list[str]) -> None:
        """Handle "setoption name <name> value <value>"."""
        text = " ".join(args)
        if not text.startswith("name "):
            return
        name, _, value = text[5:].partition(" value ")
        name, value = name.strip().lower(), value.strip()
        try:
            if name == "hash":
                self.hash_mb = max(1, int(value))
                self.searcher.set_hash(self.hash_mb)
            elif name == "multipv":
                self.multipv = max(1, min(10, int(value)))
            elif name == "eval" and value in ("nnue", "linear") and value != self.eval_kind:
                self.eval_kind = value
                self.searcher = Searcher(load_network(value), self.hash_mb)
        except ValueError:
            self.send(f"info string bad value for {name}: {value}")

    def set_position(self, args: list[str]) -> None:
        """Handle "position startpos|fen <fen> [moves ...]"."""
        if not args:
            return
        if args[0] == "startpos":
            board, rest = chess.Board(), args[1:]
        elif args[0] == "fen":
            fen_parts = []
            rest = args[1:]
            while rest and rest[0] != "moves":
                fen_parts.append(rest.pop(0))
            try:
                board = chess.Board(" ".join(fen_parts))
            except ValueError:
                self.send("info string invalid fen")
                return
        else:
            return

        history = []
        if rest and rest[0] == "moves":
            for text in rest[1:]:
                try:
                    move = chess.Move.from_uci(text)
                except ValueError:
                    break
                if move not in board.legal_moves:
                    self.send(f"info string illegal move {text}")
                    break
                history.append(position_key(board))
                board.push(move)
        self.board = board
        self.history_keys = history

    @staticmethod
    def parse_go(args: list[str]) -> Limits:
        """
        Turn "go" arguments into search limits.

        Args:
            args: Tokens after "go".

        Returns:
            Limits (times converted from milliseconds to seconds).
        """
        limits = Limits()
        numbers = {}
        index = 0
        while index < len(args):
            token = args[index]
            if token in ("infinite", "ponder"):
                limits.infinite = True
            elif index + 1 < len(args):
                try:
                    numbers[token] = int(args[index + 1])
                    index += 1
                except ValueError:
                    pass
            index += 1

        if "movetime" in numbers:
            limits.movetime = numbers["movetime"] / 1000
        if "wtime" in numbers:
            limits.wtime = numbers["wtime"] / 1000
        if "btime" in numbers:
            limits.btime = numbers["btime"] / 1000
        limits.winc = numbers.get("winc", 0) / 1000
        limits.binc = numbers.get("binc", 0) / 1000
        limits.movestogo = numbers.get("movestogo")
        limits.depth = numbers.get("depth")
        limits.nodes = numbers.get("nodes")
        if (limits.movetime is None and limits.wtime is None and limits.btime is None
                and limits.depth is None and limits.nodes is None):
            limits.infinite = True                 # plain "go" means think until "stop"
        return limits

    # ------------------------------------------------------------------ search thread

    def start_search(self, limits: Limits) -> None:
        """Start thinking in a background thread."""
        board = self.board.copy()
        history = list(self.history_keys)
        stop_flag = threading.Event()           # a new flag per search avoids stale "stop"s
        self.stop_flag = stop_flag

        def run() -> None:
            best = None
            try:
                lines = self.searcher.search(board, limits, self.multipv, self.report, history, stop_flag)
                best = lines[0].move if lines else None
            except Exception:                      # never leave a GUI waiting for "bestmove"
                self.send("info string search error: " + traceback.format_exc().replace("\n", " | "))
                best = next(iter(board.legal_moves), None)
            if limits.infinite:
                stop_flag.wait()                   # UCI: no bestmove before "stop" in infinite mode
            self.send(f"bestmove {best.uci() if best else '0000'}")

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def stop_search(self) -> None:
        """Stop a running search and wait for its "bestmove"."""
        if self.thread is not None and self.thread.is_alive():
            self.stop_flag.set()
            self.thread.join()
        self.thread = None


def main() -> None:
    """Read UCI commands from standard input until "quit" or end of input."""
    engine = UciEngine()
    for line in sys.stdin:
        if not engine.handle(line):
            break
    engine.stop_search()


if __name__ == "__main__":
    main()
