"""Compare network evaluations with sampled datagen scores.

Usage:
    python3 tools/compare_evals.py <wustite_bin> <net_a.nnue> <net_b.nnue> <data.txt> <n>
"""

import argparse
import statistics
import subprocess
from pathlib import Path


def load_samples(data_path: Path, sample_count: int) -> list[tuple[str, int]]:
    """Read FEN and centipawn scores from the first datagen records.

    Args:
        data_path: UTF-8 file with semicolon-delimited FEN, score, and WDL fields.
        sample_count: Maximum number of records to read.

    Returns:
        FEN and integer centipawn score pairs.
    """
    samples = []
    with data_path.open(encoding="utf-8") as data_file:
        for line_number, line in enumerate(data_file):
            if line_number >= sample_count:
                break
            fen, score, _wdl = line.rstrip("\r\n").split(";", maxsplit=2)
            samples.append((fen, int(float(score))))
    return samples


def evaluate_positions(
    engine_path: Path,
    network_path: Path,
    samples: list[tuple[str, int]],
) -> list[int]:
    commands = ["uci", f"setoption name EvalFile value {network_path}"]
    for fen, _score in samples:
        commands.extend((f"position fen {fen}", "eval"))
    commands.append("quit")

    result = subprocess.run(
        [str(engine_path)],
        input="\n".join(commands) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    return [
        int(line.split()[-1])
        for line in result.stdout.splitlines()
        if line.startswith("static eval")
    ]


def report_comparison(
    network_path: Path,
    evaluated_scores: list[int],
    expected_scores: list[int],
) -> None:
    print(
        network_path,
        "correlation",
        round(statistics.correlation(evaluated_scores, expected_scores), 3),
        "mean abs diff",
        round(
            statistics.mean(
                abs(evaluated - expected)
                for evaluated, expected in zip(evaluated_scores, expected_scores)
            )
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("engine", type=Path, help="Wustite executable")
    parser.add_argument("network_a", type=Path, help="first NNUE network")
    parser.add_argument("network_b", type=Path, help="second NNUE network")
    parser.add_argument("data", type=Path, help="datagen FEN;score;wdl file")
    parser.add_argument("sample_count", type=int, help="number of records to compare")
    arguments = parser.parse_args()

    samples = load_samples(arguments.data, arguments.sample_count)
    expected_scores = [score for _fen, score in samples]
    for network_path in (arguments.network_a, arguments.network_b):
        evaluated_scores = evaluate_positions(arguments.engine, network_path, samples)
        report_comparison(network_path, evaluated_scores, expected_scores)


if __name__ == "__main__":
    main()
