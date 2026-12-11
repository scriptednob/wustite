"""Build balanced opening FENs for engine match testing.

Usage:
    python3 tools/make_openings.py <engine_binary> <output_path> <count>

Requires python-chess (`pip install chess`). A fixed seed makes opening
selection repeatable for a given engine build.
"""

import argparse
import random
import subprocess
from pathlib import Path

import chess

RANDOM_SEED = 4242
SEARCH_DEPTH = 7
BALANCED_SCORE_LIMIT = 100
OPENING_PLIES = (6, 8)


class UciEngine:
    def __init__(self, binary: Path) -> None:
        self.process = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

    def send(self, command: str) -> None:
        if self.process.stdin is None:
            raise RuntimeError("engine stdin is unavailable")
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def read_until(self, prefix: str) -> str:
        if self.process.stdout is None:
            raise RuntimeError("engine stdout is unavailable")
        while line := self.process.stdout.readline():
            line = line.strip()
            if line.startswith(prefix):
                return line
        raise RuntimeError(f"engine exited before sending {prefix!r}")

    def evaluate(self, fen: str, depth: int) -> int:
        self.send(f"position fen {fen}")
        self.send(f"go depth {depth}")
        score = 0
        while True:
            line = self.read_line()
            if line.startswith("info") and " score cp " in line:
                tokens = line.split()
                score = int(tokens[tokens.index("cp") + 1])
            if line.startswith("bestmove"):
                return score

    def read_line(self) -> str:
        if self.process.stdout is None:
            raise RuntimeError("engine stdout is unavailable")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("engine exited during search")
        return line.strip()

    def close(self) -> None:
        if self.process.poll() is None:
            self.send("quit")
            self.process.wait()


def generate_openings(engine: UciEngine, count: int) -> list[str]:
    """Keep unique nonterminal positions whose depth-limited score is balanced."""
    randomizer = random.Random(RANDOM_SEED)
    seen_positions = set()
    openings = []

    while len(openings) < count:
        board = chess.Board()
        for _ in range(randomizer.choice(OPENING_PLIES)):
            board.push(randomizer.choice(list(board.legal_moves)))
            if board.is_game_over():
                break
        if board.is_game_over():
            continue

        fen = board.fen()
        # Excluding move clocks lets transpositions share one deduplication key.
        position_key = " ".join(fen.split()[:4])
        if position_key in seen_positions:
            continue
        if abs(engine.evaluate(fen, SEARCH_DEPTH)) <= BALANCED_SCORE_LIMIT:
            seen_positions.add(position_key)
            openings.append(fen)

    return openings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("engine", type=Path, help="Wustite executable")
    parser.add_argument("output", type=Path, help="path for generated FENs")
    parser.add_argument("count", type=int, help="number of openings to generate")
    arguments = parser.parse_args()

    engine = UciEngine(arguments.engine)
    try:
        engine.send("uci")
        engine.read_until("uciok")
        openings = generate_openings(engine, arguments.count)
    finally:
        engine.close()

    arguments.output.write_text("\n".join(openings) + "\n", encoding="utf-8")
    print(len(openings))


if __name__ == "__main__":
    main()
