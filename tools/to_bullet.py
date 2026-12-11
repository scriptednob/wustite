"""Convert Wustite datagen files into Bullet's text training format.

Wustite writes `fen;score;result` with scores from the side-to-move perspective
and results encoded as 0, 1, or 2. Bullet expects `fen | score | result` from
White's perspective, with results mapped to 0.0, 0.5, or 1.0. Records without
three semicolon-delimited fields are skipped.

Usage:
    python3 tools/to_bullet.py <input.txt> <output.txt>
"""

import argparse
from pathlib import Path


def convert_datagen(source_path: Path, destination_path: Path) -> None:
    with source_path.open(encoding="utf-8") as source_file:
        with destination_path.open("w", encoding="utf-8") as destination_file:
            for line in source_file:
                fields = line.strip().split(";")
                if len(fields) != 3:
                    continue

                fen, score_text, result_text = fields
                score = int(float(score_text))
                result = int(result_text)
                if fen.split()[1] == "b":
                    # Convert side-to-move labels into White's perspective.
                    score = -score
                    result = 2 - result
                destination_file.write(f"{fen} | {score} | {result / 2:.1f}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="Wustite datagen input")
    parser.add_argument("destination", type=Path, help="Bullet training output")
    arguments = parser.parse_args()
    convert_datagen(arguments.source, arguments.destination)


if __name__ == "__main__":
    main()
