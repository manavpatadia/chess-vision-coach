"""
chess_coach
-----------
Turns a screenshot of a chess position into the best move, an explanation
of why it is best, and the threats your opponent has.

Modules
    config            settings read from the environment / .env
    board_detector    finds and straightens the board in an image
    piece_recognizer  calibrates a piece theme and reads the 64 squares
    position_builder  turns the squares into a legal chess position
    engine            runs Stockfish (best moves + threat check)
    tactics           plain chess facts: hanging pieces, forks, pins ...
    explainer         writes the explanation (built-in or Gemini)
    render            draws the board with arrows as SVG
    pipeline          ties everything together for the app and the CLI

Author : Manav Patadia
Project: chess-vision-coach
"""

__version__ = "1.0.0"
