"""Build two Wustite versions and run a fastchess SPRT comparison.

Usage:
    python3 tools/sprt.py --base HEAD --tc 8+0.08 --rounds 20000
"""

import argparse
import hashlib
import io
import os
import platform
import random
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "testing"
EXE_SUFFIX = ".exe" if os.name == "nt" else ""
BOOK_NAME = "UHO_Lichess_4852_v1.epd"
BOOK_URL = f"https://github.com/official-stockfish/books/raw/37751b08db745aa02babfa74056dd1168b9da803/{BOOK_NAME}.zip"
BOOK_SHA256 = "4e298f11e8acfa106babe02968f2e61582145e7874c59284690b20b9650e0e07"
PUBLIC_OPTIONS = {"usennue", "evalfile"}


def parse_options(option_text: str) -> dict[str, str]:
    """Reject malformed assignments because fastchess requires `name=value` pairs."""
    options = {}
    for assignment in filter(None, option_text.split(",")):
        option_name, separator, option_value = assignment.partition("=")
        if not separator:
            sys.exit(f"bad option '{assignment}', expected name=value")
        options[option_name.strip()] = option_value.strip()
    return options


def find_fastchess(given_path: Path | None) -> str:
    for candidate in (
        given_path,
        WORK / f"fastchess{EXE_SUFFIX}",
        shutil.which("fastchess"),
    ):
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    sys.exit(
        "fastchess not found. Download it from https://github.com/Disservin/fastchess/releases "
        f"and put fastchess{EXE_SUFFIX} in {WORK}, or pass --fastchess PATH."
    )


def find_book(given_path: Path | None) -> Path:
    if given_path:
        path = given_path.resolve()
        if not path.is_file():
            sys.exit(f"book not found: {path}")
        return path
    path = WORK / BOOK_NAME
    if path.is_file():
        return path
    print(f"downloading {BOOK_NAME} ...", flush=True)
    with urllib.request.urlopen(BOOK_URL) as response:
        data = response.read()
    # Pin the archive bytes so a changed upstream book cannot silently alter matches.
    if hashlib.sha256(data).hexdigest() != BOOK_SHA256:
        sys.exit("opening book download failed its checksum")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extract(BOOK_NAME, WORK)
    return path


def default_rustflags() -> str:
    processor_name = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        cpu_details = cpuinfo.read_text(errors="ignore")
        zen_with_slow_pext = (
            "AuthenticAMD" in cpu_details and "cpu family\t: 23\n" in cpu_details
        )
    else:
        zen_with_slow_pext = "AuthenticAMD" in processor_name and "Family 23 " in processor_name
    flags = "-C target-cpu=native"
    if zen_with_slow_pext:
        # Zen family 23 CPUs run the engine's BMI2 PEXT path slowly.
        flags += " -C target-feature=-bmi2"
    return flags


def build(source: Path, variant_name: str, enable_tuning: bool) -> Path:
    target_directory = WORK / f"target-{variant_name}"
    command = [
        "cargo",
        "build",
        "--release",
        "--bin",
        "wustite",
        "--target-dir",
        str(target_directory),
    ]
    if enable_tuning:
        command += ["--features", "tune"]
    environment = dict(os.environ)
    environment.setdefault("RUSTFLAGS", default_rustflags())
    print(
        f"building {variant_name} (RUSTFLAGS={environment['RUSTFLAGS']}) ...",
        flush=True,
    )
    subprocess.run(command, cwd=source, env=environment, check=True)
    binary_path = WORK / "bin" / f"{variant_name}{EXE_SUFFIX}"
    binary_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        target_directory / "release" / f"wustite{EXE_SUFFIX}", binary_path
    )
    return binary_path


def export_ref(git_ref: str) -> Path:
    destination = WORK / "base-src"
    # Clear an earlier export so files removed from the selected ref cannot leak into its build.
    shutil.rmtree(destination, ignore_errors=True)
    destination.mkdir(parents=True)
    archive = subprocess.run(
        ["git", "archive", "--format=tar", git_ref],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(destination, filter="data")
        else:
            tar.extractall(destination)
    return destination


def resolve_options(binary: Path, options: dict[str, str]) -> dict[str, str]:
    uci_output = subprocess.run(
        [str(binary)],
        input="uci\nquit\n",
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    listed_options = {}
    for line in uci_output.splitlines():
        if line.startswith("option name "):
            option_name = line[len("option name ") :].split(" type ")[0]
            listed_options[option_name.lower()] = option_name
    missing_options = [
        option_name
        for option_name in options
        if option_name.lower() not in listed_options
    ]
    if missing_options:
        sys.exit(
            f"{binary.name} does not list these options, so fastchess would ignore "
            f"them: {', '.join(missing_options)}"
        )
    return {
        listed_options[option_name.lower()]: value
        for option_name, value in options.items()
    }


def bench(binary: Path) -> str:
    output = subprocess.run(
        [str(binary), "bench", "10"], capture_output=True, text=True, check=True
    ).stdout
    return next(line for line in output.splitlines() if line.startswith("nodes "))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SPRT the working tree against a git ref using fastchess."
    )
    parser.add_argument(
        "--base", default="HEAD", help="git ref to test against (default: HEAD)"
    )
    parser.add_argument(
        "--new-options", default="", help="UCI options for the new side, e.g. histlmr=1"
    )
    parser.add_argument("--base-options", default="", help="UCI options for the base side")
    parser.add_argument("--tc", default="8+0.08", help="time control in seconds+increment")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="parallel games (default: cores minus one)",
    )
    parser.add_argument("--hash", type=int, default=16, help="hash per engine in MiB")
    parser.add_argument("--overhead", type=int, default=10, help="Move Overhead in ms")
    parser.add_argument("--elo0", type=float, default=0.0)
    parser.add_argument("--elo1", type=float, default=10.0)
    parser.add_argument("--rounds", type=int, default=20000, help="maximum game pairs")
    parser.add_argument(
        "--fastchess", type=Path, help="path to the fastchess executable"
    )
    parser.add_argument("--book", type=Path, help="path to an EPD opening book")
    parser.add_argument(
        "--build-only", action="store_true", help="build and check both sides, then stop"
    )
    arguments = parser.parse_args()

    WORK.mkdir(exist_ok=True)
    new_options = parse_options(arguments.new_options)
    base_options = parse_options(arguments.base_options)

    def needs_tuning(options: dict[str, str]) -> bool:
        return any(option_name.lower() not in PUBLIC_OPTIONS for option_name in options)

    new_binary = build(ROOT, "new", needs_tuning(new_options))
    base_source = export_ref(arguments.base)
    base_binary = build(base_source, "base", needs_tuning(base_options))
    new_options = resolve_options(new_binary, new_options)
    base_options = resolve_options(base_binary, base_options)
    print(f"new  bench: {bench(new_binary)}")
    print(f"base bench: {bench(base_binary)} ({arguments.base})")
    if arguments.build_only:
        return

    fastchess_path = find_fastchess(arguments.fastchess)
    opening_book = find_book(arguments.book)
    games_directory = WORK / "games"
    games_directory.mkdir(exist_ok=True)

    def fastchess_engine_args(
        binary: Path, engine_name: str, options: dict[str, str]
    ) -> list[str]:
        option_args = [
            f"option.{option_name}={option_value}"
            for option_name, option_value in options.items()
        ]
        return ["-engine", f"cmd={binary}", f"name={engine_name}", *option_args]

    pgn_path = games_directory / time.strftime("%Y%m%d-%H%M%S.pgn")
    command = [
        fastchess_path,
        *fastchess_engine_args(new_binary, "new", new_options),
        *fastchess_engine_args(base_binary, "base", base_options),
        "-each",
        "proto=uci",
        f"tc={arguments.tc}",
        f"option.Hash={arguments.hash}",
        "option.Threads=1",
        f"option.Move Overhead={arguments.overhead}",
        "-openings",
        f"file={opening_book}",
        "format=epd",
        "order=random",
        "-srand",
        str(random.randrange(1, 2**31)),
        "-rounds",
        str(arguments.rounds),
        "-repeat",
        "-concurrency",
        str(arguments.concurrency),
        "-sprt",
        f"elo0={arguments.elo0}",
        f"elo1={arguments.elo1}",
        "alpha=0.05",
        "beta=0.05",
        "-resign",
        "movecount=3",
        "score=600",
        "-draw",
        "movenumber=34",
        "movecount=8",
        "score=20",
        "-ratinginterval",
        "10",
        "-recover",
        "-pgnout",
        f"file={pgn_path}",
    ]
    try:
        sys.exit(subprocess.run(command, cwd=WORK).returncode)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
