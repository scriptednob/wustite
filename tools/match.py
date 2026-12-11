"""Play paired UCI engine matches with live Elo estimates and SPRT stopping.

Each opening in the book is played twice with colors swapped so any opening
bias cancels out. Supports either a fixed time per move (`--movetime`) or a
standard base + increment clock (`--base`, `--inc`).

Examples:
    # Test two NNUE files with the same binary
    python3 tools/match.py --bin target/release/wustite --openings tools/openings.txt \
        --movetime 60 --a "evalfile=new.nnue" --b "evalfile=nets/wustite.nnue"

    # Compare two different builds
    python3 tools/match.py --bin ./wustite_new --bin-b ./wustite_base \
        --openings tools/openings.txt --base 5 --inc 0.05 --concurrency 4

Requires python-chess (`pip install chess`).
"""

import argparse
import math
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import chess


class Engine:
    """Small UCI client wrapping a single engine process."""

    def __init__(
        self, binary: Path, options: list[tuple[str, str]], overhead_ms: int
    ) -> None:
        self.process = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.send("uci")
        self.read_until("uciok")
        self.send(f"setoption name Move Overhead value {overhead_ms}")
        for option_name, option_value in options:
            self.send(f"setoption name {option_name} value {option_value}")
        self.send("isready")
        self.read_until("readyok")

    def send(self, command: str) -> None:
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def read_until(self, prefix: str) -> list[str]:
        lines = []
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("engine died, last lines: " + repr(lines[-5:]))
            line = line.strip()
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def newgame(self) -> None:
        self.send("ucinewgame")
        self.send("isready")
        self.read_until("readyok")

    def go(
        self, start_fen: str, played_moves: list[str], search_command: str
    ) -> tuple[str, int, float, int]:
        """Search a position and return its move, score, elapsed time, and depth.

        Args:
            start_fen: Position from which the supplied move list starts.
            played_moves: UCI moves to replay before searching.
            search_command: UCI `go` command controlling the search.

        Returns:
            Best move, centipawn score, elapsed search seconds, and last reported depth.

        Mate scores map to +/-10000 cp so game adjudication treats them as decisive.
        """
        position_command = f"position fen {start_fen}"
        if played_moves:
            position_command += f" moves {' '.join(played_moves)}"
        self.send(position_command)
        started_at = time.perf_counter()
        self.send(search_command)
        lines = self.read_until("bestmove")
        elapsed_seconds = time.perf_counter() - started_at
        score = 0
        depth = 0
        for line in lines:
            if line.startswith("info") and " score " in line:
                tokens = line.split()
                score_index = tokens.index("score")
                if tokens[score_index + 1] == "cp":
                    score = int(tokens[score_index + 2])
                elif tokens[score_index + 1] == "mate":
                    mate_distance = int(tokens[score_index + 2])
                    score = 10000 if mate_distance > 0 else -10000
                if "depth" in tokens:
                    depth = int(tokens[tokens.index("depth") + 1])
        best_move = lines[-1].split()[1]
        return best_move, score, elapsed_seconds, depth

    def close(self) -> None:
        try:
            self.send("quit")
            self.process.wait(timeout=5)
        except Exception:
            self.process.kill()


def play_game(
    white_binary: Path,
    black_binary: Path,
    white_options: list[tuple[str, str]],
    black_options: list[tuple[str, str]],
    opening_fen: str,
    arguments: argparse.Namespace,
) -> tuple[str, str, list[int]]:
    """Play one game, returning the winner, ending reason, and search depths.

    Args:
        white_binary: Engine executable assigned to White.
        black_binary: Engine executable assigned to Black.
        white_options: UCI options for the White engine.
        black_options: UCI options for the Black engine.
        opening_fen: Starting position for the game.
        arguments: Match clock, adjudication, and overhead settings.

    Returns:
        Winner (`white`, `black`, or `draw`), ending reason, and search depths.

    Score adjudication requires both engines to agree for six consecutive plies
    that one side leads by at least 1500 cp.
    """
    white_engine = Engine(white_binary, white_options, arguments.overhead)
    black_engine = Engine(black_binary, black_options, arguments.overhead)
    try:
        white_engine.newgame()
        black_engine.newgame()
        board = chess.Board(opening_fen)
        played_moves = []
        score_history = []
        clocks_ms = [arguments.base * 1000.0, arguments.base * 1000.0]
        increment_ms = arguments.inc * 1000.0
        depths = []
        while True:
            if board.is_checkmate():
                return ("black" if board.turn == chess.WHITE else "white"), "mate", depths
            if (board.is_stalemate() or board.is_insufficient_material()
                    or board.can_claim_threefold_repetition() or board.halfmove_clock >= 100
                    or board.is_fivefold_repetition()):
                return "draw", "rule", depths
            if len(played_moves) >= arguments.max_plies:
                return "draw", "maxplies", depths
            side_index = 0 if board.turn == chess.WHITE else 1
            current_engine = white_engine if side_index == 0 else black_engine
            if arguments.movetime:
                search_command = f"go movetime {arguments.movetime}"
            else:
                search_command = (
                    f"go wtime {int(clocks_ms[0])} btime {int(clocks_ms[1])} "
                    f"winc {int(increment_ms)} binc {int(increment_ms)}"
                )
            best_move, score, elapsed_seconds, depth = current_engine.go(
                opening_fen, played_moves, search_command
            )
            depths.append(depth)
            if not arguments.movetime:
                clocks_ms[side_index] -= elapsed_seconds * 1000.0
                if clocks_ms[side_index] < 0:
                    return ("black" if side_index == 0 else "white"), "time", depths
                clocks_ms[side_index] += increment_ms
            try:
                chess_move = chess.Move.from_uci(best_move)
            except ValueError:
                return ("black" if side_index == 0 else "white"), "badmove", depths
            if chess_move not in board.legal_moves:
                return ("black" if side_index == 0 else "white"), "illegal:" + best_move, depths
            board.push(chess_move)
            played_moves.append(best_move)
            score_history.append((side_index, score))
            if len(score_history) >= 6:
                recent_scores = score_history[-6:]
                latest_side = recent_scores[-1][0]
                current_side_scores = [
                    score for side, score in recent_scores if side == latest_side
                ]
                opposing_side_scores = [
                    score for side, score in recent_scores if side != latest_side
                ]
                winning_side = None
                if all(score >= 1500 for score in current_side_scores) and all(
                    score <= -1500 for score in opposing_side_scores
                ):
                    winning_side = latest_side
                elif all(score <= -1500 for score in current_side_scores) and all(
                    score >= 1500 for score in opposing_side_scores
                ):
                    winning_side = 1 - latest_side
                if winning_side is not None:
                    winner = "white" if winning_side == 0 else "black"
                    return winner, "adjudicated", depths
    finally:
        white_engine.close()
        black_engine.close()


def llr(wins: int, draws: int, losses: int, elo0: float, elo1: float) -> float:
    """Calculate the normal-approximation log-likelihood ratio for SPRT bounds.

    The returned sign indicates which Elo hypothesis fits the accumulated score
    better; the caller compares it with the Wald thresholds for stopping.
    """
    games = wins + draws + losses
    if games == 0:
        return 0.0
    score_rate = (wins + 0.5 * draws) / games
    score_variance = (
        wins * (1 - score_rate) ** 2
        + draws * (0.5 - score_rate) ** 2
        + losses * score_rate**2
    ) / games
    if score_variance <= 0:
        return 0.0
    null_score_rate = 1 / (1 + 10 ** (-elo0 / 400))
    alternative_score_rate = 1 / (1 + 10 ** (-elo1 / 400))
    return (
        games
        * (alternative_score_rate - null_score_rate)
        * (2 * score_rate - null_score_rate - alternative_score_rate)
        / (2 * score_variance)
    )


def elo_estimate(
    wins: int, draws: int, losses: int
) -> tuple[float, float]:
    """Estimate Elo difference and the 95% confidence interval half-width."""
    games = wins + draws + losses
    if games == 0:
        return 0.0, 0.0
    score_rate = (wins + 0.5 * draws) / games
    score_variance = (
        wins * (1 - score_rate) ** 2
        + draws * (0.5 - score_rate) ** 2
        + losses * score_rate**2
    ) / games
    score_standard_error = math.sqrt(score_variance / games)

    def score_rate_to_elo(score_rate: float) -> float:
        bounded_rate = min(max(score_rate, 1e-6), 1 - 1e-6)
        return -400 * math.log10(1 / bounded_rate - 1)

    return score_rate_to_elo(score_rate), (
        score_rate_to_elo(score_rate + 1.96 * score_standard_error)
        - score_rate_to_elo(score_rate - 1.96 * score_standard_error)
    ) / 2


def parse_options(option_text: str) -> list[tuple[str, str]]:
    options = []
    for option in (part for part in option_text.split(",") if part):
        option_name, option_value = option.split("=", maxsplit=1)
        options.append((option_name.strip(), option_value.strip()))
    return options


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run paired UCI engine matches with Elo estimation and SPRT."
    )
    parser.add_argument(
        "--bin", dest="binary_a", type=Path, required=True, help="Engine A binary."
    )
    parser.add_argument(
        "--bin-b", dest="binary_b", type=Path, help="Separate engine B binary; defaults to A."
    )
    parser.add_argument(
        "--a", dest="options_a", default="", help="Comma-separated UCI options for A."
    )
    parser.add_argument(
        "--b", dest="options_b", default="", help="Comma-separated UCI options for B."
    )
    parser.add_argument(
        "--openings", type=Path, required=True, help="Text file with one opening FEN per line."
    )
    parser.add_argument(
        "--movetime",
        type=int,
        default=0,
        help="Fixed time per move in ms; overrides the clock.",
    )
    parser.add_argument("--base", type=float, default=5.0, help="Base clock time in seconds.")
    parser.add_argument("--inc", type=float, default=0.05, help="Increment per move in seconds.")
    parser.add_argument(
        "--overhead", type=int, default=5, help="Move Overhead sent to both engines in ms."
    )
    parser.add_argument("--games", type=int, default=600, help="Maximum number of games.")
    parser.add_argument(
        "--concurrency", type=int, default=2, help="Number of games to run in parallel."
    )
    parser.add_argument("--elo0", type=float, default=0.0, help="SPRT null-hypothesis Elo bound.")
    parser.add_argument(
        "--elo1", type=float, default=10.0, help="SPRT alternative-hypothesis Elo bound."
    )
    parser.add_argument("--max-plies", type=int, default=300, help="Draw after this many plies.")
    parser.add_argument(
        "--no-sprt", action="store_true", help="Play every game without SPRT stopping."
    )
    parser.add_argument("--label", default="", help="Tag printed in status lines.")
    arguments = parser.parse_args()

    with arguments.openings.open(encoding="utf-8") as openings_file:
        openings = [line.strip() for line in openings_file if line.strip()]
    options_a = parse_options(arguments.options_a)
    options_b = parse_options(arguments.options_b)
    # Wald bounds for alpha = beta = 0.05 (~ -2.94, +2.94).
    lower_bound, upper_bound = math.log(0.05 / 0.95), math.log(0.95 / 0.05)

    wins = draws = losses = 0
    losses_on_time = 0
    other_failures = []
    completed_games = 0
    result_lock = threading.Lock()
    stop_requested = threading.Event()
    ending_counts = {}
    crossed_bounds = []

    def play_paired_game(
        game_index: int,
    ) -> tuple[int, bool, str, str] | None:
        if stop_requested.is_set():
            return None
        # Play each opening twice, flipping colors on odd game indices.
        opening_fen = openings[(game_index // 2) % len(openings)]
        engine_a_plays_white = game_index % 2 == 0
        white_options, black_options = (
            (options_a, options_b) if engine_a_plays_white else (options_b, options_a)
        )
        binary_b = arguments.binary_b or arguments.binary_a
        white_binary, black_binary = (
            (arguments.binary_a, binary_b)
            if engine_a_plays_white
            else (binary_b, arguments.binary_a)
        )
        result, reason, _depths = play_game(
            white_binary,
            black_binary,
            white_options,
            black_options,
            opening_fen,
            arguments,
        )
        return game_index, engine_a_plays_white, result, reason

    started_at = time.time()
    with ThreadPoolExecutor(max_workers=arguments.concurrency) as pool:
        futures = [
            pool.submit(play_paired_game, game_index)
            for game_index in range(arguments.games)
        ]
        for future in as_completed(futures):
            game_result = future.result()
            if game_result is None:
                continue
            game_index, engine_a_plays_white, result, reason = game_result
            with result_lock:
                completed_games += 1
                ending = reason.split(":")[0]
                ending_counts[ending] = ending_counts.get(ending, 0) + 1
                if reason.startswith("illegal") or reason == "badmove":
                    other_failures.append((game_index, reason))
                if result == "draw":
                    draws += 1
                elif (result == "white") == engine_a_plays_white:
                    wins += 1
                else:
                    losses += 1
                if reason == "time":
                    losses_on_time += 1
                likelihood_ratio = llr(
                    wins, draws, losses, arguments.elo0, arguments.elo1
                )
                if completed_games % 20 == 0 or completed_games == arguments.games:
                    elo_difference, confidence_half_width = elo_estimate(
                        wins, draws, losses
                    )
                    elapsed_seconds = time.time() - started_at
                    print(
                        f"[{arguments.label}] games {completed_games} W{wins} D{draws} "
                        f"L{losses} elo {elo_difference:+.1f} "
                        f"+-{confidence_half_width:.1f} llr {likelihood_ratio:+.2f} "
                        f"({elapsed_seconds:.0f}s)",
                        flush=True,
                    )
                if (
                    not arguments.no_sprt
                    and (likelihood_ratio >= upper_bound or likelihood_ratio <= lower_bound)
                    and not crossed_bounds
                ):
                    crossed_bounds.append("H1" if likelihood_ratio >= upper_bound else "H0")
                    stop_requested.set()
    elo_difference, confidence_half_width = elo_estimate(wins, draws, losses)
    likelihood_ratio = llr(wins, draws, losses, arguments.elo0, arguments.elo1)
    verdict = "inconclusive"
    if crossed_bounds and crossed_bounds[0] == "H1":
        verdict = "H1 accepted (gain)"
    elif crossed_bounds and crossed_bounds[0] == "H0":
        verdict = "H0 accepted (no gain)"
    print(
        f"[{arguments.label}] FINAL games {wins + draws + losses} W{wins} D{draws} "
        f"L{losses} elo {elo_difference:+.1f} +-{confidence_half_width:.1f} "
        f"llr {likelihood_ratio:+.2f} verdict: {verdict} "
        f"timeouts {losses_on_time} failures {other_failures} ends {ending_counts}",
        flush=True,
    )


if __name__ == "__main__":
    main()
