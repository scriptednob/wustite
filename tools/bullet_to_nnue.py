"""Convert a Bullet quantised network to Wustite's WNNU v1 format.

Usage:
    python3 tools/bullet_to_nnue.py <quantised.bin> <output.nnue>
"""

import argparse
import struct
from pathlib import Path

INPUT_SIZE = 768
HIDDEN_SIZE = 128


def convert_network(source: Path, destination: Path) -> None:
    data = source.read_bytes()
    parameter_count = INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + 2 * HIDDEN_SIZE + 1

    # unpack_from reads the packed little-endian parameters and ignores trailing padding.
    parameters = struct.unpack_from(f"<{parameter_count}h", data)
    feature_weight_end = INPUT_SIZE * HIDDEN_SIZE
    feature_bias_end = feature_weight_end + HIDDEN_SIZE
    output_weight_end = feature_bias_end + 2 * HIDDEN_SIZE

    feature_weights = parameters[:feature_weight_end]
    feature_biases = parameters[feature_weight_end:feature_bias_end]
    output_weights = parameters[feature_bias_end:output_weight_end]
    output_bias = parameters[-1]

    packed_parameters = struct.pack(
        f"<{len(feature_weights) + len(feature_biases) + len(output_weights)}h",
        *feature_weights,
        *feature_biases,
        *output_weights,
    )
    header = b"WNNU" + struct.pack("<III", 1, INPUT_SIZE, HIDDEN_SIZE)
    # WNNU stores the output bias as i32, while Bullet stores it as i16.
    destination.write_bytes(header + packed_parameters + struct.pack("<i", output_bias))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="Bullet quantised network")
    parser.add_argument("destination", type=Path, help="Wustite WNNU output")
    arguments = parser.parse_args()
    convert_network(arguments.source, arguments.destination)


if __name__ == "__main__":
    main()
