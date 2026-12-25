"""
engine.py
---------
Talks to the Stockfish chess engine through python-chess.

Two engines can be used, and both are driven through the same UCI code:

    stockfish  the world's strongest open-source engine (downloaded separately)
    shatranj   this project's own engine (chess_coach/shatranj), started as
               "python -m chess_coach.shatranj"

Two questions are asked for every position:

    1. "What are the best moves here?"
       A normal multi-line search (MultiPV). The top line is the move we
       recommend; the gap to the second line tells us how critical it is.

    2. "What is my opponent threatening?"
       The classic coaching trick is to ask: if it were the opponent's turn
       right now, what would they play? We hand the move to the opponent
       (a "null move", like passing your turn) and search again. Their best
       move in that position is their main threat. It only counts as a real
       threat if it mates, wins material along the engine's line, or checks.

Stockfish is NOT shipped with this repo. find_stockfish() looks for it in
the usual places, including the project's engines/ folder (see README).

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.engine

from .config import ENGINES_DIR, PROJECT_ROOT, Settings
from .tactics import material_gain

STOCKFISH = "stockfish"
SHATRANJ = "shatranj"
ENGINE_LABELS = {STOCKFISH: "Stockfish", SHATRANJ: "Shatranj (our own engine)"}

# Scores are kept in centipawns (100 = one pawn) from the point of view of
# the side to move. Mates are turned into a very large number so they can be
# compared with normal scores.
MATE_VALUE = 100_000


# Where package managers usually put Stockfish (apt, Homebrew, manual installs).
COMMON_LOCATIONS = ("/usr/games/stockfish", "/usr/local/bin/stockfish",
                    "/opt/homebrew/bin/stockfish", "/usr/bin/stockfish")

_NOT_ENGINE_SUFFIXES = {".h", ".cpp", ".c", ".txt", ".md", ".zip", ".tar", ".gz",
                        ".nnue", ".py", ".sh", ".bat", ".html", ".pdf"}


class EngineNotFoundError(RuntimeError):
    """Raised when the chosen engine cannot be found."""


class EngineFailedError(RuntimeError):
    """Raised when the engine starts but crashes or refuses the position."""


@dataclass
class EngineLine:
    """
    One candidate move with its evaluation.

    Attributes:
        move: The move.
        san: The move in normal chess notation, e.g. "Nf3".
        score_cp: Evaluation in centipawns for the side to move (mates are
            converted to +/- MATE_VALUE minus the distance).
        mate: Moves until mate (positive: side to move mates, negative: gets
            mated), or None when there is no forced mate.
        pv: The expected continuation, starting with `move`.
        pv_san: The continuation written out, e.g. "1. Nf3 Nc6 2. Bb5".
        depth: Search depth Stockfish reached.
    """

    move: chess.Move
    san: str
    score_cp: int
    mate: int | None
    pv: list[chess.Move]
    pv_san: str
    depth: int


@dataclass
class ThreatReport:
    """
    What the opponent would play if it were their turn now.

    Attributes:
        level: "in_check", "serious" (mate or wins 2+ points of material),
            "minor" (wins a pawn or gives check) or "none".
        move: Opponent's best move after a pass (None when in check or when
            the check could not be run).
        san: That move in chess notation.
        pv: Their expected continuation as moves.
        pv_san: The same continuation written out.
        mate: Moves until they mate, if the threat is a forced mate.
        material_won: Material the opponent wins along that line (pawn units).
        swing_cp: How much the opponent's evaluation improves when you pass,
            in centipawns (shown for information only).
    """

    level: str
    move: chess.Move | None = None
    san: str = ""
    pv: list[chess.Move] = field(default_factory=list)
    pv_san: str = ""
    mate: int | None = None
    material_won: int = 0
    swing_cp: int = 0


@dataclass
class EngineReport:
    """
    Everything Stockfish said about a position.

    Attributes:
        lines: Best moves, best first. Empty when the game is already over.
        threat: Opponent's threat analysis.
        engine_name: Name reported by the engine, e.g. "Stockfish 17".
        game_over: Text such as "Checkmate" when there are no legal moves.
    """

    lines: list[EngineLine] = field(default_factory=list)
    threat: ThreatReport = field(default_factory=lambda: ThreatReport(level="none"))
    engine_name: str = ""
    game_over: str = ""


# --------------------------------------------------------------------------
# Finding the engine
# --------------------------------------------------------------------------

def _looks_like_engine(path: Path) -> bool:
    """
    Decide whether a file is a Stockfish executable we can run.

    Args:
        path: Candidate file.

    Returns:
        True for an executable file whose name starts with "stockfish".
    """
    if not path.is_file() or not path.name.lower().startswith("stockfish"):
        return False
    if os.name == "nt":
        return path.suffix.lower() == ".exe"
    return path.suffix.lower() not in _NOT_ENGINE_SUFFIXES and os.access(path, os.X_OK)


def find_stockfish(preferred: str = "") -> str | None:
    """
    Look for a Stockfish executable.

    Search order:
        1. `preferred` (usually STOCKFISH_PATH from .env)
        2. "stockfish" on the system PATH
        3. common install folders (Linux apt, Homebrew)
        4. anything named stockfish* inside the project's engines/ folder,
           which is where the README tells Windows users to unzip it

    Args:
        preferred: Path to try first. Empty string skips this step.

    Returns:
        Path to the executable as a string, or None if nothing was found.
    """
    if preferred:
        path = Path(preferred).expanduser()
        if path.is_file():
            return str(path)
        if path.is_dir():                      # a folder was given instead of the file
            for found in sorted(path.rglob("stockfish*")):
                if _looks_like_engine(found):
                    return str(found)

    on_path = shutil.which("stockfish")
    if on_path:
        return on_path

    for common in COMMON_LOCATIONS:
        if Path(common).is_file() and os.access(common, os.X_OK):
            return common

    if ENGINES_DIR.exists():
        for found in sorted(ENGINES_DIR.rglob("stockfish*")):
            if _looks_like_engine(found):
                return str(found)
    return None


# --------------------------------------------------------------------------
# Score helpers
# --------------------------------------------------------------------------

def score_to_cp(score: chess.engine.PovScore, color: chess.Color) -> tuple[int, int | None]:
    """
    Convert a python-chess score into plain numbers.

    Args:
        score: Score object returned by the engine.
        color: Point of view (usually the side to move).

    Returns:
        (centipawns, mate). Mates become +/- (MATE_VALUE - distance) so that
        a faster mate is a bigger number.
    """
    pov = score.pov(color)
    mate = pov.mate()
    return pov.score(mate_score=MATE_VALUE), mate


def format_score(score_cp: int, mate: int | None, turn: chess.Color) -> str:
    """
    Format an evaluation the way chess sites show it (from White's view).

    Args:
        score_cp: Centipawns for the side to move.
        mate: Mate distance for the side to move, or None.
        turn: The side to move.

    Returns:
        Text like "+1.35", "-0.40" or "M3" / "-M2".
    """
    sign = 1 if turn == chess.WHITE else -1
    if mate is not None:
        white_mate = mate * sign
        return f"M{white_mate}" if white_mate > 0 else f"-M{abs(white_mate)}"
    return f"{sign * score_cp / 100:+.2f}"


def _line_from_info(board: chess.Board, info: dict) -> EngineLine | None:
    """
    Turn one analysis result from python-chess into an EngineLine.

    Args:
        board: Position that was analysed.
        info: One InfoDict from engine.analyse().

    Returns:
        EngineLine, or None when the engine gave no move.
    """
    pv = list(info.get("pv") or [])
    if not pv or "score" not in info:
        return None
    score_cp, mate = score_to_cp(info["score"], board.turn)
    return EngineLine(
        move=pv[0],
        san=board.san(pv[0]),
        score_cp=score_cp,
        mate=mate,
        pv=pv,
        pv_san=board.variation_san(pv[:8]),
        depth=int(info.get("depth", 0)),
    )


def _passed_turn(board: chess.Board) -> chess.Board | None:
    """
    The same position with the opponent to move (we "pass").

    Built as a fresh board instead of pushing a null move, so the engine gets
    a clean FEN with no move history.

    Args:
        board: Current position (side to move must not be in check).

    Returns:
        The new board, or None if that position would be illegal.
    """
    passed = board.copy(stack=False)
    passed.turn = not board.turn
    passed.ep_square = None
    return passed if passed.is_valid() else None


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------

def engine_problem(choice: str, settings: Settings) -> str:
    """
    Check whether an engine can be started, without starting it.

    Args:
        choice: "stockfish" or "shatranj".
        settings: App settings.

    Returns:
        A message describing what is missing, or "" if the engine is ready.
    """
    if choice == SHATRANJ:
        from .shatranj.nnue import DEFAULT_WEIGHTS
        return "" if DEFAULT_WEIGHTS.is_file() else f"Shatranj's network weights are missing ({DEFAULT_WEIGHTS})."
    if find_stockfish(settings.stockfish_path) is None:
        return ("Stockfish was not found. Download it from https://stockfishchess.org/download/ "
                "and unzip it into the engines/ folder, or set STOCKFISH_PATH in your .env file.")
    return ""


def open_engine(choice: str, settings: Settings) -> chess.engine.SimpleEngine:
    """
    Start the chosen engine as a UCI process.

    Args:
        choice: "stockfish" or "shatranj".
        settings: App settings (Stockfish path).

    Returns:
        A running python-chess SimpleEngine. The caller must close it.

    Raises:
        EngineNotFoundError: The engine is not available.
    """
    problem = engine_problem(choice, settings)
    if problem:
        raise EngineNotFoundError(problem)
    if choice == SHATRANJ:
        from .shatranj import uci_command
        return chess.engine.SimpleEngine.popen_uci(uci_command(), cwd=str(PROJECT_ROOT))
    return chess.engine.SimpleEngine.popen_uci(find_stockfish(settings.stockfish_path))


def analyse_position(board: chess.Board, settings: Settings, lines: int = 3,
                     think_time: float | None = None, engine: str | None = None) -> EngineReport:
    """
    Run an engine on a position: best moves plus the opponent's threat.

    Args:
        board: A legal position (check position_builder.describe_problems first).
        settings: Engine path, threads, hash size and default engine.
        lines: How many candidate moves to return (1-5).
        think_time: Seconds for the main search. None uses settings.think_time.
            The threat search gets half of it.
        engine: "stockfish" or "shatranj". None uses settings.engine_choice.

    Returns:
        EngineReport.

    Raises:
        EngineNotFoundError: The engine could not be found.
        EngineFailedError: The engine crashed or could not be started.
    """
    if not board.is_valid():
        raise ValueError("The position is not legal; fix it before analysing.")

    report = EngineReport()
    if board.is_checkmate():
        report.game_over = "Checkmate - the game is already over."
        return report
    if board.is_stalemate():
        report.game_over = "Stalemate - the game is a draw."
        return report
    if board.is_insufficient_material():
        report.game_over = "Draw - neither side has enough material to checkmate."
        return report

    choice = engine or settings.engine_choice
    seconds = think_time if think_time is not None else settings.think_time
    lines = max(1, min(5, int(lines)))

    try:
        with open_engine(choice, settings) as process:
            options = {}
            if "Threads" in process.options:
                options["Threads"] = settings.engine_threads
            if "Hash" in process.options:
                options["Hash"] = settings.engine_hash_mb
            if options:
                process.configure(options)
            report.engine_name = process.id.get("name", ENGINE_LABELS.get(choice, choice))

            infos = process.analyse(board, chess.engine.Limit(time=seconds), multipv=lines)
            if isinstance(infos, dict):
                infos = [infos]
            for info in infos:
                line = _line_from_info(board, info)
                if line is not None:
                    report.lines.append(line)

            report.threat = _find_threat(process, board, report.lines, seconds / 2)
    except chess.engine.EngineTerminatedError as exc:
        if choice == SHATRANJ:
            raise EngineFailedError("Shatranj stopped unexpectedly. Run "
                                    "'python -m chess_coach.shatranj' to see the error.") from exc
        raise EngineFailedError(
            "Stockfish stopped unexpectedly. If you downloaded an 'avx2' or 'bmi2' "
            "build, your CPU may not support it - try the plain 'x86-64' build."
        ) from exc
    except (OSError, chess.engine.EngineError) as exc:
        raise EngineFailedError(f"Could not run {ENGINE_LABELS.get(choice, choice)}: {exc}") from exc

    return report


def _find_threat(process: chess.engine.SimpleEngine, board: chess.Board,
                 lines: list[EngineLine], seconds: float) -> ThreatReport:
    """
    Ask the engine what the opponent would do if it were their move.

    Args:
        process: Running engine.
        board: Current position.
        lines: Results of the main search (the best line is the baseline).
        seconds: Time for this search.

    Returns:
        ThreatReport.
    """
    if board.is_check():
        return ThreatReport(level="in_check")
    passed = _passed_turn(board)
    if passed is None or not lines:
        return ThreatReport(level="none")

    info = process.analyse(passed, chess.engine.Limit(time=max(0.1, seconds)))
    threat_line = _line_from_info(passed, info)
    if threat_line is None:
        return ThreatReport(level="none")

    # Opponent's evaluation if we play our best move vs. if we pass.
    swing = int(threat_line.score_cp - (-lines[0].score_cp))
    won = material_gain(passed, threat_line.pv, passed.turn)

    # A big evaluation swing alone is not a threat: it may only mean that WE
    # have a strong move. A threat has to do something concrete.
    if (threat_line.mate is not None and threat_line.mate > 0) or won >= 2:
        level = "serious"
    elif won >= 1 or passed.gives_check(threat_line.move):
        level = "minor"
    else:
        level = "none"

    return ThreatReport(
        level=level,
        move=threat_line.move,
        san=threat_line.san,
        pv=threat_line.pv,
        pv_san=threat_line.pv_san,
        mate=threat_line.mate,
        material_won=won,
        swing_cp=max(0, min(swing, 9_999)),
    )
