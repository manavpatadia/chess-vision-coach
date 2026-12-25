# engines/

Put the Stockfish engine here. It is not included in the repository because
every operating system needs a different build.

1. Download Stockfish from https://stockfishchess.org/download/
   (Windows users: the "AVX2" build suits most PCs from the last 10 years;
   if the app reports that Stockfish crashed, use the plain "x86-64" build.)
2. Unzip it into this folder. Any sub-folder is fine, for example
   `engines/stockfish/stockfish-windows-x86-64-avx2.exe`.

The app finds any file whose name starts with `stockfish` in here.
macOS and Linux users can also install it system-wide instead
(`brew install stockfish` or `sudo apt install stockfish`).
