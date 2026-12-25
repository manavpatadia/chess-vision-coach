"""
test_app_and_cli.py
-------------------
End-to-end checks: the command-line scripts and the Streamlit app, run the
same way a user would run them.

Author : Manav Patadia
Project: chess-vision-coach
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from conftest import ROOT, needs_stockfish


def run_script(*args: str) -> subprocess.CompletedProcess:
    """Run one of the scripts/ files with the current Python."""
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=180)


@needs_stockfish
def test_cli_analyses_a_screenshot(tmp_path):
    svg = tmp_path / "result.svg"
    result = run_script("scripts/analyse.py", "--image", "samples/white_discovered_check.png",
                        "--engine", "stockfish", "--time", "0.5", "--svg", str(svg))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Why **Nc6+** is the best move" in result.stdout
    assert svg.read_text(encoding="utf-8").startswith("<svg")


@needs_stockfish
def test_cli_accepts_a_fen():
    result = run_script("scripts/analyse.py", "--fen",
                        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
                        "--engine", "stockfish", "--time", "0.3")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Qxf7#" in result.stdout


def test_cli_reports_bad_input_without_a_traceback():
    result = run_script("scripts/analyse.py", "--fen", "not a fen")
    assert result.returncode == 1
    assert "could not be read" in result.stdout
    assert "Traceback" not in result.stderr


def test_calibration_script(tmp_path):
    result = run_script("scripts/calibrate.py", "--image", "samples/white_mate_in_one.png", "--name", "x")
    assert result.returncode == 1
    assert "starting position" in result.stdout


@needs_stockfish
def test_streamlit_app_end_to_end():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    app.run()
    assert not app.exception

    app.selectbox(key="sample_choice").set_value("black_defend_threat.png").run()
    app.radio(key="engine_choice").set_value("stockfish").run()
    assert not app.exception
    assert app.text_input(key="fen_box").value.startswith("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b")

    analyse = next(b for b in app.button if b.label == "Analyse position")
    analyse.click().run()
    assert not app.exception
    labels = {m.label: m.value for m in app.metric}
    assert labels["Best move"] in ("g6", "Qe7", "Qf6", "Nh6")
    assert any("Qxf7#" in m.value for m in app.markdown)


def test_streamlit_app_rejects_a_non_board_image():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import cv2
    import numpy as np

    ok, png = cv2.imencode(".png", np.full((400, 600, 3), 90, np.uint8))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.run()
    app.file_uploader(key="game_file").upload("blank.png", png.tobytes(), "image/png").run()
    assert not app.exception
    assert any("Could not find a chessboard" in e.value for e in app.error)


def test_cli_with_our_own_engine():
    result = run_script("scripts/analyse.py", "--image", "samples/white_mate_in_one.png",
                        "--engine", "shatranj", "--time", "0.5")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Engine     : Shatranj" in result.stdout
    assert "Qxf7#" in result.stdout


def test_streamlit_app_with_our_own_engine():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    app.run()
    app.selectbox(key="sample_choice").set_value("white_discovered_check.png").run()
    app.radio(key="engine_choice").set_value("shatranj").run()
    next(b for b in app.button if b.label == "Analyse position").click().run()
    assert not app.exception
    assert {m.label: m.value for m in app.metric}["Best move"] == "Nc6+"
    assert any("Shatranj" in c.value for c in app.caption)
