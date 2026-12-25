# Chess Vision Coach

Upload a screenshot of a chess position (from chess.com, or even a phone photo of your monitor) and get:

- **the best move**, found by Stockfish or by **Shatranj, this project's own chess engine** (Python search + a small neural network trained from scratch)
- **a plain-English explanation of why it is best** (checks, captures, forks, discovered attacks, material won)
- **your opponent's threats**: what they would play if it were their move, loose pieces, pins and checks

The board is read with classic computer vision (OpenCV), the position is checked with real chess rules, and the explanation is written only from facts that the code has verified. An LLM (Gemini) can optionally polish the wording, but it is never allowed to invent the chess.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![Engines](https://img.shields.io/badge/engines-Stockfish%20%7C%20Shatranj-769656)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![OpenCV](https://img.shields.io/badge/vision-OpenCV-5C3EE8)
![Tests](https://img.shields.io/badge/tests-113%20passing-2ea44f)
![License](https://img.shields.io/badge/license-GPL--3.0-blue)

| Input: a screenshot | Output: best move (green) and explanation |
|---|---|
| <img src="docs/example-input.png" width="420"> | <img src="docs/example-best-move.svg" width="300"> |

> **Example output** for the screenshot above (Petroff trap):
>
> **Why Nc6+ is the best move.** Your knight uncovers a check from your queen on e2 (a discovered check) and attacks the queen on d8 at the same time. Your opponent has to answer the check first, so the attacked piece is very likely lost. Following the main line you end up about 6 points of material ahead. It is clearly the strongest choice: the next best move, Ng6+, only scores +3.03 compared with +5.97.

---

## Table of contents

1. [Features](#features)
2. [How it works](#how-it-works)
3. [Shatranj: our own engine](#shatranj-our-own-engine)
4. [Project structure](#project-structure)
5. [Setup](#setup)
6. [Using the app](#using-the-app)
7. [Command-line usage](#command-line-usage)
8. [Configuration](#configuration)
9. [Running the tests](#running-the-tests)
10. [Design decisions](#design-decisions)
11. [Limitations](#limitations)
12. [Fair play](#fair-play)
13. [License and credits](#license-and-credits)

---

## Features

| Area | What it does |
|---|---|
| Board detection | Finds the board in a full browser screenshot, a mobile screenshot, a cropped board or a tilted phone photo of a screen (perspective correction). |
| Piece recognition | Learns **your** chess.com piece set from one screenshot of the starting position, then reads all 64 squares. Copes with last-move highlights, coordinates and JPEG noise. |
| Position building | Works out board orientation (from the coordinates, or from pawn structure), the side to move (from the last-move highlight), castling rights and en passant. Fixes impossible readings with chess rules. |
| Analysis | The top 1-5 moves with evaluations and expected lines, from Stockfish or from our own engine. |
| Own engine | **Shatranj**: iterative-deepening alpha-beta search in Python and an NNUE-style neural network (768 -> 2x128 -> 1) trained with numpy. Speaks UCI, so it also works in any chess GUI. |
| Threats | Null-move search ("what if I passed?") plus checks for hanging pieces, pins and available checks. |
| Explanation | Rule-based writer that always works offline; optional Gemini writer that only rephrases verified facts. |
| Interfaces | Streamlit web app, command-line scripts, and a UCI engine. |
| Quality | 113 automated tests, including a different piece style to prove calibration works on any theme. |

---

## How it works

### Architecture

```mermaid
flowchart LR
    IMG["Screenshot or photo"] --> DET["board_detector<br/>find and straighten the board"]
    DET --> REC["piece_recognizer<br/>read the 64 squares"]
    THEME[("Piece theme<br/>data/themes/*.npz")] --> REC
    REC --> POS["position_builder<br/>orientation, side to move,<br/>castling, en passant"]
    POS --> OK{"Legal position?"}
    OK -- "no" --> FIX["You fix a square<br/>or the FEN"]
    FIX --> OK
    OK -- "yes" --> ENG["engine<br/>Stockfish or Shatranj (UCI):<br/>top moves"]
    ENG --> THR["engine<br/>null-move threat search"]
    ENG --> FACTS["tactics<br/>verified chess facts"]
    THR --> FACTS
    FACTS --> EXP["explainer<br/>built-in writer or Gemini"]
    EXP --> UI["Streamlit app / CLI<br/>arrows + explanation"]
```

Every box is one module in `chess_coach/`. `pipeline.py` connects them, so `app.py` and the scripts only deal with input and output.

### Step 1 - Finding the board

```mermaid
flowchart TD
    A["Input image"] --> B["Shrink to max 1400 px<br/>(speed only)"]
    B --> C["Grid search<br/>edge map, find small equal squares,<br/>measure spacing, rebuild 8x8 grid"]
    B --> D["Outline search<br/>large 4-sided shapes<br/>(tilted photos)"]
    D --> E["Straighten each shape,<br/>run grid search inside it"]
    B --> F["Whole image<br/>(already cropped)"]
    C --> G["Score every candidate:<br/>do squares alternate light/dark?"]
    E --> G
    F --> G
    G --> H{"Best score >= 0.70?"}
    H -- "yes" --> I["Warp to a 512 x 512 board"]
    H -- "no" --> J["BoardNotFoundError<br/>(ask for a closer crop)"]
```

On a screenshot the board corners are found to within half a pixel.

### Step 2 - Reading the pieces

chess.com lets every player choose a different piece set, and those images cannot be shipped with the project. So the app **calibrates** once: you upload a screenshot of the starting position, where the position is already known. That gives 32 labelled examples of every piece in both colours, in exactly your style.

```mermaid
flowchart TD
    S["One square (32 x 32 px)"] --> BG["Estimate its background colour<br/>from a thin ring near the edge<br/>(handles yellow highlights)"]
    BG --> CMP["For each learned piece:<br/>cut it out of its own square,<br/>paste it onto this background"]
    CMP --> SHIFT["Compare, allowing a 2 px shift;<br/>ignore corners where coordinates sit"]
    SHIFT --> BEST["Closest match wins<br/>('empty' competes too)"]
    BEST --> RULES["Chess-rule fixes:<br/>one king per side,<br/>no pawns on the back ranks"]
```

### Step 3 - Building a legal position

- **Orientation:** the bottom-left square shows "1" when White is at the bottom and "8" when the board is flipped. The app compares that corner with the coordinate shapes it learned during calibration. If the board has no coordinates, it falls back to where the pawns and kings are.
- **Side to move:** chess.com highlights the two squares of the last move. The piece standing on one of them has just moved, so the other side is to move.
- **Castling and en passant:** castling is allowed when king and rook are on their home squares. En passant comes from a two-square pawn move in the last-move highlight.
- **Validation:** python-chess checks the position. If the side that is *not* to move is in check, the side to move is switched automatically. Any other problem is explained in plain words so you know what to fix.

### Step 4 - Analysis and threats

```mermaid
flowchart TD
    P["Legal position"] --> MP["Stockfish MultiPV search<br/>(top N moves)"]
    P --> INCHECK{"Side to move<br/>in check?"}
    INCHECK -- "yes" --> T0["Threat = the check itself"]
    INCHECK -- "no" --> NULL["Same position,<br/>opponent to move ('pass')"]
    NULL --> TS["Stockfish search"]
    TS --> CLS{"Mate, or wins material<br/>along the engine line?"}
    CLS -- "mate or +2" --> SER["Serious threat"]
    CLS -- "+1 or check" --> MIN["Minor threat"]
    CLS -- "nothing concrete" --> NONE["No direct threat"]
    MP --> F["Facts: capture, check, discovered check,<br/>fork, pieces saved, material won,<br/>sacrifice, threat stopped"]
    SER --> F
    MIN --> F
    NONE --> F
    F --> W["Explanation"]
```

---

## Shatranj: our own engine

Besides Stockfish, the app can analyse with **Shatranj**, a chess engine written for this project and named after the Persian/Indian ancestor of modern chess. The search is pure Python, the evaluation is a small neural network trained from scratch with numpy, and it speaks the standard UCI protocol, so it plugs into the app exactly like Stockfish does (and into any chess GUI).

Choose it with the **Analyse with** switch in the sidebar, `--engine shatranj` on the command line, or `CHESS_ENGINE=shatranj` in `.env`. It needs no download.

### How strong is it?

Measured in 40 games against Stockfish with its strength limited to **1800 Elo** (`UCI_LimitStrength`), at 30 seconds + 0.3 seconds per game:

| Result | Score | Estimated rating |
|---|---|---|
| +18 =12 -10 | 60% | **about 1870** (95% range roughly 1780-1970) |

That puts it roughly on a par with Stockfish's 1800 level: strong enough to punish blunders and find short tactics (the tests check mates in one and two, forks and discovered checks), but nowhere near full Stockfish, which is rated around 3600 on the same kind of list.

A few notes on reading that number:

- Stockfish's levels are calibrated at a time control of 60s+0.6s on the CCRL 40/4 computer rating list. These games used 30s+0.3s, and computer-list ratings are not the same as chess.com, Lichess or FIDE ratings.
- 40 games is a small sample, so the 95% range is about ±100 Elo.
- Every opening was played twice with colours swapped, clocks were real, and Shatranj never lost on time. All the games are in [`docs/matches/`](docs/matches).

### Does the neural network actually help?

To find out, the same data was also used to fit a **linear** evaluation: one learned weight per piece on each square (a learned piece-square table), with no hidden layer. Shatranj can use either (`Eval` option), so the two can be compared fairly.

| Test | Neural network | Linear | What it shows |
|---|---|---|---|
| Error on held-out self-play positions (lower is better) | **0.00328** | 0.00756 | On positions like its training data, the network is far more accurate |
| Error on positions from real Shatranj games (quiet positions) | 0.0123 | **0.0103** | On positions from real games, it is not |
| Match at equal fixed depth 4, 40 games | +16 =6 -18 | | About equal (-17 Elo, ±100) |
| Match on the clock, 10s+0.1s, 80 games | +24 =11 -45 | | The network is **weaker** in play (-93 Elo, range -172 to -23) |

So the honest answer today is **no**. The network fits positions like its training data far better than the linear model, but that advantage does not carry over to the positions that come up in real games, and the linear version wins more games. It is not about speed (both reach depth 6 in about the same time). It is overfitting: about half a million training positions are enough for 768 linear weights, but not for a network with almost 100,000 parameters. Strong NNUE networks are trained on tens of millions of positions or more. The network is the default because building and training one was the point of the project; set `Eval` to `linear` for the strongest version.

How the problem was found and narrowed down:

1. **Version 1** was trained only on positions from Stockfish-played games. It scored 51% against Stockfish 1800 but lost to the linear version (+12 =5 -23).
2. `evaluate_on_games.py` showed why: on positions from Shatranj's *own* games, version 1 was no more accurate than linear (0.0079 vs 0.0081). It had never seen the kinds of positions its own play creates.
3. **A linear "skip" connection** (the PSQT idea from Stockfish's NNUE) was tried next. It made things worse (+8 =2 -30) and was dropped.
4. **Version 2 (current)** adds about 96,000 positions from Shatranj's own self-play, weights them three times, and selects the best epoch on self-play positions. It scored better against Stockfish 1800 (60% against 51%, within the margin of error), but on positions from its own timed games it is still not more accurate than linear, and it still loses to linear over the board.

The fix is more, and more varied, data: several million self-play positions from games at realistic thinking times. That takes many CPU-hours, and the scripts in `training/` already do everything needed.

### How it searches

```mermaid
flowchart TD
    GO["go (time / depth / nodes)"] --> ID["Iterative deepening<br/>depth 1, 2, 3 ... until time is up"]
    ID --> ROOT["Root search<br/>MultiPV: re-search without the moves already found"]
    ROOT --> ASP["Aspiration window<br/>around the previous score"]
    ASP --> NM["Negamax alpha-beta (PVS)"]
    NM --> TT{"Position in the<br/>transposition table?"}
    TT -- "deep enough" --> CUT["Return stored score"]
    TT -- "no" --> PRUNE["Reverse futility and<br/>null-move pruning"]
    PRUNE --> ORDER["Move ordering:<br/>TT move, captures (MVV-LVA),<br/>promotions, killers, history"]
    ORDER --> LOOP["Search each move<br/>late moves reduced (LMR),<br/>hopeless quiet moves pruned"]
    LOOP --> NM
    LOOP --> HORIZON{"Depth 0?"}
    HORIZON -- "yes" --> QS["Quiescence search<br/>captures until quiet"]
    QS --> EVAL["Neural network evaluation"]
```

The chess rules (legal moves, check, repetition) come from python-chess, which is fast and thoroughly tested. Everything that decides *what to look at and how deeply* is Shatranj's own code in `chess_coach/shatranj/search.py`. It searches about 28,000 positions per second on one CPU core.

### The neural network

```mermaid
flowchart LR
    B["Position"] --> W["768 inputs<br/>seen from White's side"]
    B --> K["768 inputs<br/>seen from Black's side"]
    W --> A1["Accumulator<br/>128 neurons"]
    K --> A2["Accumulator<br/>128 neurons"]
    A1 --> S["SCReLU<br/>clip(x, 0, 1) squared"]
    A2 --> S
    S --> O["1 output<br/>side to move first"]
    O --> E["Evaluation<br/>in centipawns"]
```

- **Inputs:** one per (colour, piece type, square) = 768, seen from each side's point of view with the board flipped for Black. Both views share the same weights.
- **NNUE trick:** a move changes only 2-4 inputs, so the hidden layer ("accumulator") is updated by adding and subtracting a few weight rows instead of being recomputed. That makes an evaluation cost about 6 microseconds in numpy.
- **Symmetric by design:** a position and its colour-flipped mirror always get exactly the same score (checked by the tests).
- **Size:** 98,689 parameters, about 390 KB of weights.

### How it was trained

```mermaid
flowchart LR
    G["generate_data.py<br/>Stockfish games from random openings"] --> L["Each quiet position labelled<br/>by a shallow Stockfish search<br/>(3,000 nodes, about depth 9)"]
    S["generate_data.py --mover shatranj<br/>Shatranj's own self-play"] --> L
    L --> D[("535,202 positions<br/>96,418 from self-play")]
    D --> T["train_nnue.py<br/>numpy + scipy, Adam optimiser,<br/>loss in win-probability space"]
    T --> N["shatranj-nnue.npz"]
    T --> LIN["shatranj-linear.npz<br/>(baseline: piece-square table)"]
    N --> M["play_match.py<br/>strength tests"]
```

The network learns from a strong engine's shallow evaluations ("distillation"). That is how most hobby engines bootstrap their first network, because learning purely from game results, as AlphaZero did, needs millions of self-play games on large GPU clusters. The search that uses the network is entirely Shatranj's own. Training the final network took about 2 seconds per epoch on a laptop CPU.

### Use it in any chess program

```bash
python -m chess_coach.shatranj
```

That starts Shatranj as a UCI engine. In Arena, Cute Chess, BanksiaGUI or similar, add a new engine with your Python executable as the command and `-m chess_coach.shatranj` as the arguments, with the project folder as the working directory. Supported options: `Hash`, `MultiPV`, and `Eval` (`nnue` or `linear`).

### Retrain it yourself

```bash
python training/generate_data.py --workers 4 --positions 1000000   # needs Stockfish
python training/train_nnue.py --epochs 30 --hidden 128
python training/play_match.py --engine1 shatranj --engine2 stockfish --elo2 1600 --games 40
```

More data and a bigger hidden layer (`--hidden 256`) make it stronger. So would a faster language: the same design in C++ or Rust would search far more positions per second.

---

## Project structure

```
chess-vision-coach/
├── app.py                     Streamlit web app (UI only)
├── chess_coach/               All the logic, one module per step
│   ├── config.py              Settings from .env / environment
│   ├── board_detector.py      Find and straighten the board
│   ├── piece_recognizer.py    Theme calibration + reading 64 squares
│   ├── position_builder.py    Orientation, side to move, castling, validation
│   ├── engine.py              Stockfish: top moves + null-move threats
│   ├── tactics.py             Verified facts: forks, pins, hanging pieces ...
│   ├── explainer.py           Built-in writer and optional Gemini writer
│   ├── render.py              SVG board with arrows
│   ├── pipeline.py            recognise() and coach() used by app and CLI
│   └── shatranj/              Our own chess engine
│       ├── search.py          Alpha-beta search, quiescence, TT, pruning, MultiPV
│       ├── nnue.py            Neural network evaluation (numpy)
│       ├── uci.py             UCI protocol (python -m chess_coach.shatranj)
│       └── weights/           Trained network + linear baseline
├── scripts/
│   ├── analyse.py             CLI: screenshot or FEN -> best move + explanation
│   ├── calibrate.py           CLI: learn your piece theme
│   └── make_samples.py        Dev tool: regenerate the sample images
├── training/
│   ├── generate_data.py       Self-play positions labelled for training
│   ├── train_nnue.py          numpy training of the network (and linear baseline)
│   └── play_match.py          Engine-vs-engine matches with Elo estimate
├── data/themes/               Saved piece themes (sample-theme.npz is bundled)
├── samples/                   Demo screenshots and a phone photo
├── engines/                   Put the Stockfish executable here (not in git)
├── docs/                      Images used in this README, match games (PGN)
├── tests/                     113 pytest tests
├── .env.example               All settings, documented
├── requirements.txt           Runtime dependencies
└── requirements-dev.txt       Test and dev dependencies
```

---

## Setup

### 1. Prerequisites

- **Python 3.11 or newer** (3.12 recommended). Check with `python --version`.
- **Git**, to clone the repository.
- **Stockfish**, the chess engine (free). Step 4 below shows how to install it.

### 2. Get the code

```bash
git clone https://github.com/manavpatadia/chess-vision-coach.git
cd chess-vision-coach
```

### 3. Create a virtual environment and install the packages

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell refuses to run the activate script, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Install Stockfish

**Windows**

1. Download Stockfish from <https://stockfishchess.org/download/>. The **AVX2** build suits most PCs from the last ten years.
2. Unzip it into the project's `engines/` folder. Any sub-folder is fine, for example `engines/stockfish/stockfish-windows-x86-64-avx2.exe`.

The app finds it automatically. If you would rather keep it somewhere else, set `STOCKFISH_PATH` in `.env` (step 5).

**macOS:** `brew install stockfish`

**Ubuntu / Debian:** `sudo apt install stockfish`

### 5. (Optional) Settings and Gemini

```bash
cp .env.example .env          # Windows: copy .env.example .env
```

Everything works without a `.env` file. To let Gemini write the explanations, create a free key at <https://aistudio.google.com/apikey> and put it in `.env`:

```
GEMINI_API_KEY=your-key-here
```

### 6. Run the app

```bash
streamlit run app.py
```

The app opens in your browser at <http://localhost:8501>. If Streamlit asks for your email the very first time, just press Enter.

### 7. Teach it your chess.com pieces (one time)

The bundled theme only matches the sample images. For your own games:

1. On chess.com open **Play → Computer** (or the Analysis board) with the piece set and board you normally use.
2. **Before any move is played**, take a screenshot that shows the whole board (Windows: `Win + Shift + S`).
3. In the app's sidebar, open **Add your chess.com theme**, upload the screenshot, give it a name and click **Save theme**.

Either orientation works. If you change your piece set on chess.com later, just add another theme.

---

## Using the app

1. **Upload** a screenshot of the position you want to review (or pick a sample).
2. **Check the position.** The app shows the straightened board next to the position it read, says how it decided the orientation and the side to move, and warns about any square it was unsure about.
3. **Fix anything wrong** with *Fix a square or the side to move*, the orientation / side-to-move buttons, or by editing the FEN directly.
4. Pick the engine in the sidebar (**Stockfish** or **Shatranj**, our own) and click **Analyse position**.
5. Read the result:
   - green arrow = best move, red arrow = the opponent's main threat, red squares = your pieces in danger
   - evaluation from White's point of view (`+1.50` = White is 1.5 pawns better, `M3` = mate in 3)
   - the explanation, the candidate-moves table, and the exact facts the explanation was written from

**Tips for good screenshots**

- Show the whole board. Browser zoom and window size do not matter.
- Keep chess.com's last-move highlight switched on (it is on by default). The app uses it to see whose move it is.
- Remove arrows and circles you drew on the board before taking the screenshot.
- Phone photos of a screen work, but a screenshot is always more reliable.

---

## Command-line usage

```bash
# Analyse a screenshot
python scripts/analyse.py --image samples/white_discovered_check.png

# Same, with our own engine instead of Stockfish
python scripts/analyse.py --image samples/white_discovered_check.png --engine shatranj

# Your own screenshot, with more thinking time, saving the annotated board
python scripts/analyse.py --image my_game.png --time 5 --svg result.svg

# Override what the app detects
python scripts/analyse.py --image my_game.png --orientation black --side black

# Skip the image entirely and analyse a FEN
python scripts/analyse.py --fen "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3"

# Learn a theme from the command line instead of the app
python scripts/calibrate.py --image my_start_position.png --name chesscom-neo

# Run Shatranj as a UCI engine (for chess GUIs)
python -m chess_coach.shatranj
```

Run any script with `--help` to see every option.

Example output for `samples/black_defend_threat.png` (Black to move, board flipped):

<img src="docs/example-threat.svg" width="300">

```
Orientation: Black at the bottom (read from the board coordinates)
To move    : Black (read from the last-move highlight)

#### Why **g6** is the best move
Your pawn attacks the queen on h5 (undefended). It also gets your pawn on f7 out of
trouble. It stops your opponent's main threat as well.

#### Threats from White
- **Main threat:** if it were White's move, they would play **Qxf7#**, which would be checkmate.
- Your pawn on f7 is pinned to the king by the queen on h5, so it cannot move freely.
```

---

## Configuration

All settings are optional. Put them in `.env` (see `.env.example`) or set them as environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `CHESS_ENGINE` | `stockfish` | Default engine: `stockfish` or `shatranj`. The app's sidebar switch overrides it. |
| `STOCKFISH_PATH` | *(empty: search automatically)* | Path to the Stockfish executable (or the folder containing it). |
| `ENGINE_THINK_TIME` | `2.0` | Seconds the engine thinks per position. The app also has a slider. |
| `ENGINE_THREADS` | `2` | CPU threads for Stockfish (Shatranj always uses one). |
| `ENGINE_HASH_MB` | `128` | Hash table size in MB. |
| `GEMINI_API_KEY` | *(empty: built-in writer)* | Google AI Studio key for Gemini explanations. |
| `GEMINI_MODEL` | `gemini-flash-latest` | Gemini model id. The default alias always points to the newest Flash model. |

Stockfish is searched in this order: `STOCKFISH_PATH`, the system `PATH`, common install folders (apt, Homebrew), then any `stockfish*` file inside `engines/`.

---

## Running the tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The suite covers board detection (screenshots, cropped boards, tilted photos, non-board images), piece recognition (all samples, a second piece style drawn with a Unicode chess font, calibration from either side), position building (orientation, side to move, en passant, automatic side correction), the tactical facts, the engine wrapper, both explanation writers (Gemini is faked, so no key or internet is needed), the CLI scripts and the Streamlit app itself (via Streamlit's `AppTest`). Shatranj has its own tests: the incrementally updated network must equal a full recompute after every move (including castling, en passant and promotions), colour-flipped positions must get identical scores, it must find known mates and tactics, respect time/depth/node limits, treat repetitions as draws, and speak UCI correctly, both directly and through python-chess. Stockfish tests are skipped automatically if Stockfish is not installed.

To regenerate the sample images and the bundled theme (needs CairoSVG, easiest on Linux or WSL):

```bash
python scripts/make_samples.py
```

---

## Design decisions

**Template matching with calibration instead of a trained CNN.**
A CNN would need thousands of labelled images for every piece set, and the chess.com artwork cannot be redistributed anyway. One screenshot of the starting position gives 32 perfectly labelled examples in the user's exact style. The matcher pastes each learned piece onto the new square's own background before comparing, which is what makes it robust to the yellow last-move highlight. In the tests it reads 100% of squares on screenshots and on a simulated phone photo, in two completely different piece styles.

**Rebuilding the grid from small squares.**
Looking for the board's outer edge fails on screenshots full of other UI. Looking for many equally sized squares, measuring their spacing and averaging their offsets (as angles on a circle, so wrap-around does not break the average) gives sub-pixel corner accuracy. Tilted photos are handled by straightening a rough outline first and then running the same grid search inside it.

**Every guess is scored the same way.**
All candidate board regions are scored by one simple question: do the squares alternate between two colours? That single score lets three very different strategies compete fairly.

**Null-move threat detection, judged by material.**
Passing the turn and asking Stockfish for the opponent's best move is a classic coaching technique. The first version labelled threats by how much the evaluation jumped, but that also flagged positions where *you* simply had a strong move. Now a threat must be concrete: a forced mate, material won along the engine line (counted only once exchanges finish), or a check.

**The LLM only rephrases verified facts.**
LLMs are bad at calculating chess and will happily invent tactics. So all chess reasoning is done by Stockfish and python-chess, collected into a JSON "facts" object, and Gemini is only asked to phrase it. The prompt forbids adding moves, and answers that do not mention the recommended move are thrown away. If Gemini is unavailable for any reason, the built-in writer takes over, so the app never depends on the network.

**Shatranj: python-chess for the rules, our own code for the thinking.**
Writing a move generator is a classic source of subtle bugs (castling through check, en passant pins). python-chess's is fast and battle-tested, so Shatranj uses it and spends its own code on what decides playing strength: search, pruning, move ordering and evaluation. The engine speaks UCI, so the app drives it with exactly the same code as Stockfish, and a test checks that it works through python-chess like any real engine.

**A neural network that is cheap enough for Python.**
The NNUE design means a move only adds or subtracts a few weight rows, so an evaluation costs microseconds even in numpy. The network was trained in win-probability space (sigmoid of the score), so a +9 or +15 position does not dominate the loss.

**Testing whether the network earns its place.**
A linear piece-square model was trained on the same data as a baseline, and the two were compared on prediction error and in games. The network wins easily on its own validation data but not on positions from real games, and it does not win more games yet. Finding that, and tracking it down to overfitting on too little data (see the Shatranj section), mattered more than a flattering number would have.

**Measuring strength honestly.**
A rating is only claimed from games: every opening is played with both colours, clocks are real, and the 95% confidence interval is reported alongside the estimate. The opponent is Stockfish with its built-in strength limit, which is calibrated against a public rating list.

**Fail loudly, fix easily.**
Low-confidence squares, automatic corrections and rule violations are always shown to the user with a reason, and the position can be fixed square by square before analysis. Analysis is blocked for illegal positions instead of sending something unpredictable to the engine.

---

## Limitations

- A screenshot cannot show castling history, so castling is assumed possible whenever king and rook are on their home squares. Edit the FEN if that is wrong.
- Without a last-move highlight, the app assumes the side at the bottom is to move. Check the side-to-move setting.
- Drawn arrows, circles or premove highlights on the board can confuse the reader. Fix those squares or retake the screenshot.
- Very small boards (under about 250 px) and blurry or angled photos reduce accuracy.
- If you switch piece sets on chess.com, calibrate a new theme.
- Shatranj is far weaker than Stockfish (see its section above). Use Stockfish when you want the truth about a position, and Shatranj to see how a much smaller engine thinks.

---

## Fair play

This tool is meant for **reviewing finished games** and studying positions. Using an engine during a live game breaks chess.com's Fair Play policy and can get your account closed.

---

## License and credits

Released under the **GNU General Public License v3.0** (see `LICENSE`), the same license as python-chess and Stockfish.

- [python-chess](https://github.com/niklasf/python-chess) by Niklas Fiekas: move generation, engine communication and SVG boards.
- [Stockfish](https://stockfishchess.org/): the chess engine (downloaded separately). Shatranj's network was trained on positions labelled by Stockfish.
- [OpenCV](https://opencv.org/), [Streamlit](https://streamlit.io/), [Google Gemini](https://ai.google.dev/).
- The sample images use python-chess's built-in piece set (by Colin M.L. Burnett).

**Author:** Manav Patadia · [LinkedIn](https://www.linkedin.com/in/manavpatadia)
