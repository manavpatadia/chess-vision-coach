"""
app.py
------
Streamlit web app for Chess Vision Coach.

Upload a chess.com screenshot (or a photo of your screen) and the app will:
    1. find the board and read every piece
    2. let you check and fix the position
    3. ask a chess engine for the best move and the opponent's threats
       (Stockfish, or Shatranj - this project's own engine)
    4. explain the result in plain English

Run it with:
    streamlit run app.py

The page is split into a sidebar (theme, engine and explanation settings)
and the main area (upload -> check position -> analyse -> results). All the
chess and image logic lives in the chess_coach package; this file only
builds the user interface.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import chess
import streamlit as st

from chess_coach.board_detector import BoardNotFoundError, find_board, load_image
from chess_coach.config import DEFAULT_THEME_NAME, SAMPLES_DIR, THEMES_DIR, load_settings
from chess_coach.engine import (ENGINE_LABELS, SHATRANJ, STOCKFISH, EngineFailedError, EngineNotFoundError,
                                engine_problem, find_stockfish, format_score)
from chess_coach.piece_recognizer import (CalibrationError, calibrate_theme, list_themes, load_theme,
                                          save_theme)
from chess_coach.pipeline import Recognition, coach, find_theme, recognise
from chess_coach.position_builder import board_from_fen
from chess_coach.render import board_svg

st.set_page_config(page_title="Chess Vision Coach", page_icon="\u265E", layout="wide")

SETTINGS = load_settings()
ORIENTATION_OPTIONS = {"auto": "Detect automatically", "white": "White at the bottom",
                       "black": "Black at the bottom"}
SIDE_OPTIONS = {"auto": "Detect automatically", "white": "White to move", "black": "Black to move"}
PIECE_OPTIONS = {
    ".": "Empty", "K": "White king", "Q": "White queen", "R": "White rook", "B": "White bishop",
    "N": "White knight", "P": "White pawn", "k": "Black king", "q": "Black queen", "r": "Black rook",
    "b": "Black bishop", "n": "Black knight", "p": "Black pawn",
}
SQUARE_NAMES = [chess.square_name(sq) for sq in chess.SQUARES]


# --------------------------------------------------------------------------
# Cached helpers (Streamlit re-runs the whole script on every click)
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def cached_theme(path: str, modified: float):
    """
    Load a theme once and keep it in memory.

    Args:
        path: Theme file path.
        modified: File modification time; part of the cache key so a
            re-calibrated theme is reloaded.

    Returns:
        The loaded Theme.
    """
    return load_theme(Path(path))


@st.cache_data(show_spinner=False, max_entries=20)
def cached_recognition(image_bytes: bytes, theme_path: str, modified: float,
                       orientation: str, side: str) -> Recognition:
    """
    Recognise a screenshot, cached per image + settings.

    Args:
        image_bytes: Raw bytes of the uploaded image.
        theme_path: Theme file used for reading the pieces.
        modified: Theme file modification time (cache key only).
        orientation: "auto", "white" or "black".
        side: "auto", "white" or "black".

    Returns:
        Recognition result.
    """
    theme = cached_theme(theme_path, modified)
    return recognise(load_image(image_bytes), theme, orientation, side)


# --------------------------------------------------------------------------
# Callbacks
# --------------------------------------------------------------------------

def apply_square_fix() -> None:
    """Put the chosen piece on the chosen square of the FEN in the editor."""
    board, _ = board_from_fen(st.session_state.get("fen_box", ""))
    if board is None:
        st.session_state["fix_message"] = "Fix the FEN text first - it cannot be read."
        return
    square = chess.parse_square(st.session_state["fix_square"])
    symbol = st.session_state["fix_piece"]
    if symbol == ".":
        board.remove_piece_at(square)
    else:
        board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    board.castling_rights = board.clean_castling_rights()
    st.session_state["fen_box"] = board.fen()
    st.session_state["fix_message"] = f"{PIECE_OPTIONS[symbol]} placed on {st.session_state['fix_square']}."


def set_side_to_move(color: chess.Color) -> None:
    """
    Change whose turn it is in the FEN editor.

    Args:
        color: chess.WHITE or chess.BLACK.
    """
    board, _ = board_from_fen(st.session_state.get("fen_box", ""))
    if board is not None:
        board.turn = color
        board.ep_square = None
        st.session_state["fen_box"] = board.fen()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

def sidebar() -> dict:
    """
    Draw the sidebar and return the chosen options.

    Returns:
        Dict with keys theme_path, think_time, lines, use_gemini, engine, engine_ready.
    """
    st.sidebar.header("Settings")

    # A theme saved during the previous run is selected here, before the
    # selectbox exists (Streamlit does not allow changing it afterwards).
    if "pending_theme" in st.session_state:
        st.session_state["theme_choice"] = st.session_state.pop("pending_theme")

    themes = list_themes(THEMES_DIR)
    names = [t.stem for t in themes]
    if "theme_choice" not in st.session_state or st.session_state["theme_choice"] not in names:
        try:
            st.session_state["theme_choice"] = find_theme().stem
        except FileNotFoundError:
            st.session_state.pop("theme_choice", None)

    theme_path = None
    if names:
        choice = st.sidebar.selectbox("Piece theme", names, key="theme_choice",
                                      help="The piece set the app compares squares against.")
        theme_path = THEMES_DIR / f"{choice}.npz"
        if choice == DEFAULT_THEME_NAME:
            st.sidebar.caption("The sample theme matches the demo images. Add your own theme below "
                               "before using your chess.com screenshots.")
    else:
        st.sidebar.warning("No theme yet - add one below.")

    with st.sidebar.expander("Add your chess.com theme", expanded=not names or names == [DEFAULT_THEME_NAME]):
        st.markdown(
            "1. On chess.com open **Play > Computer** (or the analysis board) with your usual "
            "piece set and board.\n"
            "2. Before any move is played, take a screenshot that shows the whole board.\n"
            "3. Upload it here and give the theme a name."
        )
        calib_file = st.file_uploader("Starting position screenshot", type=["png", "jpg", "jpeg", "webp"],
                                      key="calib_file")
        calib_name = st.text_input("Theme name", value="chesscom", key="calib_name")
        if st.button("Save theme", disabled=calib_file is None):
            try:
                detected = find_board(load_image(calib_file.getvalue()))
                theme = calibrate_theme(detected.image, calib_name)
                path = save_theme(theme, THEMES_DIR)
            except (ValueError, BoardNotFoundError, CalibrationError) as exc:
                st.error(str(exc))
            else:
                st.session_state["pending_theme"] = path.stem
                st.success(f"Saved theme '{path.stem}'.")
                st.rerun()

    st.sidebar.subheader("Engine")
    choices = [STOCKFISH, SHATRANJ]
    engine = st.sidebar.radio("Analyse with", choices, format_func=ENGINE_LABELS.get,
                              index=choices.index(SETTINGS.engine_choice), key="engine_choice")
    problem = engine_problem(engine, SETTINGS)
    if problem:
        st.sidebar.error(problem)
    elif engine == STOCKFISH:
        st.sidebar.caption(f"Stockfish: `{find_stockfish(SETTINGS.stockfish_path)}`")
    else:
        st.sidebar.caption("Shatranj is this project's own engine: a Python alpha-beta search with a "
                           "small neural network. It is much weaker than Stockfish, so give it more "
                           "thinking time for better moves.")
    think_time = st.sidebar.slider("Thinking time (seconds)", 0.5, 10.0,
                                   float(min(10.0, max(0.5, SETTINGS.think_time))), 0.5)
    lines = st.sidebar.slider("Candidate moves to show", 1, 5, 3)

    st.sidebar.subheader("Explanation")
    has_key = bool(SETTINGS.gemini_api_key)
    use_gemini = st.sidebar.toggle("Let Gemini write it", value=has_key, disabled=not has_key,
                                   help="Needs GEMINI_API_KEY in your .env file. Without it the "
                                        "built-in writer is used, which works offline.")
    if not has_key:
        st.sidebar.caption("Add GEMINI_API_KEY to `.env` to enable Gemini.")

    return {"theme_path": theme_path, "think_time": think_time, "lines": lines,
            "use_gemini": use_gemini, "engine": engine, "engine_ready": not problem}


# --------------------------------------------------------------------------
# Main page sections
# --------------------------------------------------------------------------

def choose_image() -> tuple[bytes | None, bool]:
    """
    Let the user upload a screenshot or pick a sample.

    Returns:
        (image bytes or None, True if the image is one of the bundled samples)
    """
    upload_col, sample_col = st.columns([3, 2])
    uploaded = upload_col.file_uploader("Upload a screenshot or photo of the board",
                                        type=["png", "jpg", "jpeg", "webp"], key="game_file")
    samples = sorted(p.name for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    sample = sample_col.selectbox("...or try a sample", ["(none)"] + samples, key="sample_choice")

    if uploaded is not None:
        return uploaded.getvalue(), False
    if sample != "(none)":
        return (SAMPLES_DIR / sample).read_bytes(), True
    return None, False


def show_recognition(result: Recognition) -> None:
    """
    Show what the app read from the image and any warnings.

    Args:
        result: Recognition result.
    """
    position = result.position
    left, right = st.columns(2)
    left.markdown("**What the app saw**")
    left.image(result.detected.image, channels="BGR", width=400)
    left.caption(f"Board found by {result.detected.method} search (score {result.detected.score:.2f}).")

    right.markdown("**Position it read**")
    right.image(board_svg(position.board, position.white_at_bottom, last_move=position.last_move,
                          size=400), width=400)
    side = "White" if position.board.turn == chess.WHITE else "Black"
    right.caption(f"{'White' if position.white_at_bottom else 'Black'} at the bottom "
                  f"({position.orientation_reason}). {side} to move ({position.side_reason}).")

    for note in position.notes:
        st.info(note)
    if result.low_confidence_squares:
        st.warning("The reading was unsure on: " + ", ".join(result.low_confidence_squares)
                   + ". Please check those squares.")


def position_editor(white_at_bottom: bool) -> chess.Board | None:
    """
    FEN box plus tools to fix single squares and the side to move.

    Args:
        white_at_bottom: Orientation used when drawing the edited board.

    Returns:
        The edited board if it is legal, otherwise None.
    """
    st.markdown("#### Check the position")
    st.caption("If a square was read wrongly, fix it here before analysing.")

    with st.expander("Fix a square or the side to move"):
        c1, c2, c3 = st.columns([1, 2, 1])
        c1.selectbox("Square", SQUARE_NAMES, index=SQUARE_NAMES.index("e4"), key="fix_square")
        c2.selectbox("Piece", list(PIECE_OPTIONS), format_func=PIECE_OPTIONS.get, key="fix_piece")
        c3.write("")
        c3.button("Apply", on_click=apply_square_fix)
        if st.session_state.get("fix_message"):
            st.caption(st.session_state.pop("fix_message"))
        w_col, b_col = st.columns(2)
        w_col.button("White to move", on_click=set_side_to_move, args=(chess.WHITE,))
        b_col.button("Black to move", on_click=set_side_to_move, args=(chess.BLACK,))

    st.text_input("Position (FEN)", key="fen_box",
                  help="Forsyth-Edwards Notation. You can paste any position here as well.")
    board, problems = board_from_fen(st.session_state.get("fen_box", ""))
    if problems:
        st.error("This position cannot be analysed yet:\n\n" + "\n".join(f"- {p}" for p in problems))
        return None
    if board is not None and board.fen() != st.session_state.get("recognised_fen"):
        st.image(board_svg(board, white_at_bottom, size=320), width=320,
                 caption="Edited position")
    return board


def show_report(report, white_at_bottom: bool) -> None:
    """
    Show the analysis: annotated board, candidate moves, explanation.

    Args:
        report: pipeline.CoachReport.
        white_at_bottom: Orientation for the drawing.
    """
    engine = report.engine
    if engine.game_over:
        st.info(engine.game_over)
        return

    left, right = st.columns([5, 6])
    left.image(report.svg, width=440)
    left.caption("Green arrow: best move. Red arrow: opponent's main threat. "
                 "Red squares: your pieces in danger.")

    best = engine.lines[0]
    m1, m2 = right.columns(2)
    m1.metric("Best move", best.san)
    m2.metric("Evaluation (White's view)", report.evaluation)

    right.markdown(report.explanation.text)
    if report.explanation.warning:
        right.caption(report.explanation.warning)
    right.caption(f"Written by: {'Gemini' if report.explanation.source == 'gemini' else 'built-in writer'}"
                  f" - engine: {engine.engine_name}")

    st.markdown("#### Candidate moves")
    rows = [{"#": i, "Move": line.san, "Evaluation": format_score(line.score_cp, line.mate, report.board.turn),
             "Depth": line.depth, "Expected line": line.pv_san}
            for i, line in enumerate(engine.lines, start=1)]
    st.dataframe(rows, hide_index=True)

    with st.expander("Facts the explanation was written from"):
        st.json(report.facts)


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

def main() -> None:
    """Build the whole page."""
    options = sidebar()

    st.title("Chess Vision Coach")
    st.write("Upload a screenshot of a chess position. The app reads the board, finds the best "
             "move with a chess engine (Stockfish or our own Shatranj), explains why it is best and "
             "shows what your opponent is threatening.")
    st.caption("For reviewing finished games only. Using an engine during a live game breaks "
               "chess.com's Fair Play rules.")

    image_bytes, is_sample = choose_image()
    if image_bytes is None:
        st.info("Start by uploading a screenshot, or pick a sample on the right. "
                "Using your own chess.com pieces? Add your theme in the sidebar first.")
        return
    if options["theme_path"] is None:
        st.warning("Add a piece theme in the sidebar first.")
        return

    o_col, s_col = st.columns(2)
    orientation = o_col.radio("Board orientation", list(ORIENTATION_OPTIONS),
                              format_func=ORIENTATION_OPTIONS.get, horizontal=True, key="orientation")
    side = s_col.radio("Side to move", list(SIDE_OPTIONS), format_func=SIDE_OPTIONS.get,
                       horizontal=True, key="side")

    theme_path = options["theme_path"]
    modified = theme_path.stat().st_mtime
    with st.spinner("Reading the board..."):
        try:
            result = cached_recognition(image_bytes, str(theme_path), modified, orientation, side)
        except BoardNotFoundError as exc:
            st.error(str(exc))
            return
        except ValueError as exc:
            st.error(f"Could not read that file: {exc}")
            return

    if theme_path.stem == DEFAULT_THEME_NAME and not is_sample:
        st.info("You are using the sample theme. For your own screenshots, add your chess.com theme "
                "in the sidebar - recognition will be much more accurate.")

    # New image or new settings -> put the freshly read position in the editor.
    recognition_key = hashlib.sha1(image_bytes + f"{theme_path}{modified}{orientation}{side}".encode()).hexdigest()
    if st.session_state.get("recognition_key") != recognition_key:
        st.session_state["recognition_key"] = recognition_key
        st.session_state["fen_box"] = result.position.board.fen()
        st.session_state["recognised_fen"] = result.position.board.fen()
        st.session_state.pop("analysis", None)

    show_recognition(result)
    white_at_bottom = result.position.white_at_bottom
    board = position_editor(white_at_bottom)

    can_analyse = board is not None and options["engine_ready"]
    if st.button("Analyse position", type="primary", disabled=not can_analyse):
        name = ENGINE_LABELS[options["engine"]].split(" (")[0]
        with st.spinner(f"{name} is thinking for {options['think_time']:.1f} s..."):
            try:
                report = coach(board, SETTINGS, white_at_bottom, lines=options["lines"],
                               think_time=options["think_time"], use_gemini=options["use_gemini"],
                               engine=options["engine"])
            except (EngineNotFoundError, EngineFailedError) as exc:
                st.error(str(exc))
                return
        st.session_state["analysis"] = {"fen": board.fen(), "engine": options["engine"], "report": report}

    analysis = st.session_state.get("analysis")
    if analysis:
        if board is not None and analysis["fen"] == board.fen() and analysis["engine"] == options["engine"]:
            st.divider()
            show_report(analysis["report"], white_at_bottom)
        else:
            st.caption("The position or the engine changed since the last analysis - press "
                       "**Analyse position** again.")


main()
