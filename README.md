
<div align="center">

<p align="center">
  <img src="assets/logo.png" alt="wustite logo" width="200">
</p>

# Wustite

[![License: GPL v3](https://shieldcn.dev/github/license/scriptednob/wustite.svg)](LICENSE)
[![CI](https://shieldcn.dev/github/ci/scriptednob/wustite.svg)](https://github.com/scriptednob/wustite/actions/workflows/ci.yml)
[![Release](https://shieldcn.dev/github/release/scriptednob/wustite.svg)](https://github.com/scriptednob/wustite/releases/latest)
[![crates.io](https://shieldcn.dev/crates/wustite.svg?variant=branded&logo=docsdotrs&brand=crates)](https://crates.io/crates/wustite)
[![docs.rs](https://shieldcn.dev/badge/docs.rs-wustite-4f46e5.svg?logo=docsdotrs)](https://docs.rs/wustite)
![Rust 1.85.1+](https://shieldcn.dev/badge/rust-1.85.1+.svg?logo=docsdotrs&brand=rust)

</div>

Wustite is a UCI chess engine written in Rust. Its built-in NNUE network was trained with a pure-Rust trainer on self-play data from the tools in this repository.

The `syzygy` feature is on by default. It adds two crates for reading Syzygy endgame tables. To build an engine with no dependencies at all, use `--no-default-features`.

Library documentation is on [docs.rs](https://docs.rs/wustite).

## Installing

Prebuilt binaries for Windows, macOS and Linux are on the [releases page](https://github.com/scriptednob/wustite/releases). The installers below fetch the latest one.

Linux and macOS:

```sh
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/scriptednob/wustite/releases/latest/download/wustite-installer.sh | sh
```

Windows, in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://github.com/scriptednob/wustite/releases/latest/download/wustite-installer.ps1 | iex"
```

With Cargo:

```sh
cargo install wustite
```

For the version without tablebase support:

```sh
cargo install wustite --no-default-features
```

Prebuilt binaries are generic. On x86-64 they choose AVX2 at runtime. A build for your own CPU can use BMI2 `pext` and AVX-512BW, which are faster.

## Building from source

You need Rust 1.85.1 or newer. The AVX-512BW path needs Rust 1.89 or newer.

Default build, with tablebase loading:

```sh
cargo build --release
```

Build with no dependencies:

```sh
cargo build --release --no-default-features
```

For your own CPU:

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

AMD Zen 1 and Zen 2 run hardware `pext` slowly, so turn BMI2 off on those chips:

```sh
RUSTFLAGS="-C target-cpu=native -C target-feature=-bmi2" cargo build --release
```

Non-x86-64 targets, ARM included, use magic bitboards and scalar NNUE code. There is no NEON path yet.

## Usage

Wustite has no GUI. Load it into a UCI front end such as [Cute Chess](https://github.com/cutechess/cutechess), [En Croissant](https://encroissant.org), [Arena](http://www.playwitharena.de/) or [lichess-bot](https://lichess.org/@/wustite). You can also run it from a terminal:

```text
wustite
uci
position startpos moves e2e4 e7e5
go movetime 1000
```

### UCI options

| Name          | Default      | Description                                                                                  |
| ------------- | ------------ | -------------------------------------------------------------------------------------------- |
| Hash          | 16           | Transposition table size in MiB (1 to 65536)                                                 |
| Threads       | 1            | Number of Lazy SMP search threads (1 to 256)                                                 |
| Move Overhead | 30           | Milliseconds kept back on each move for GUI and pipe lag (0 to 5000)                         |
| Ponder        | false        | Lets the GUI send `go ponder` (false or true)                                                |
| UseNNUE       | true         | Use the NNUE network. When false, the PeSTO evaluation is used                               |
| EvalFile      | `<internal>` | Path to a `.nnue` file, or `<internal>` for the embedded network                             |
| SyzygyPath    | empty        | Folder of Syzygy `.rtbw` and `.rtbz` files. Only in builds with the `syzygy` feature (see below) |
| Clear Hash    |              | Clear the transposition table                                                                |

Search switches and margins can be changed with `setoption`. Integer values work as on and off, with 0 turning a switch off and any other value turning it on. For example, `setoption name NMP value 0` disables null-move pruning. The [`Params`](https://docs.rs/wustite/latest/wustite/search/struct.Params.html) and [`uci`](https://docs.rs/wustite/latest/wustite/uci/index.html) pages list them all.

### Command-line commands

| Command                        | Description                                                     |
| ------------------------------ | --------------------------------------------------------------- |
| `wustite bench [depth]`        | Run the fixed-depth [benchmark][bench] (default depth 12)       |
| `wustite perft <depth> [fen]`  | Count leaf nodes from `startpos` or a FEN, using [perft][perft] |
| `wustite divide <depth> [fen]` | Same as `perft`, with a count for each root move                |
| `wustite suite [max-depth]`    | Check the built-in perft positions (default max depth 5)        |

Inside a UCI session:

| Command            | Description                                 |
| ------------------ | ------------------------------------------- |
| `d`                | Print the board, FEN and Zobrist hash       |
| `eval`             | Print the static evaluation of the position |
| `bench [depth]`    | Run the search benchmark (default depth 10) |
| `go perft <depth>` | Print perft counts for each root move       |

[perft]: https://www.chessprogramming.org/Perft
[bench]: src/bench.rs

## Syzygy tablebases

The `syzygy` feature reads Syzygy tables from a folder. Set the folder with:

```text
setoption name SyzygyPath value C:\path\to\syzygy
```

The folder needs both file types for each material set. The `.rtbw` files give win, draw or loss, and the `.rtbz` files give distance-to-zero information. Draws can be answered from `.rtbw` files alone, while wins, losses and root move selection need `.rtbz` files as well and fall back to the search if they are missing.

The tables are on the Lichess tablebase mirror, in the `3-4-5-wdl` and `3-4-5-dtz` folders. Start with the 3-piece and 4-piece files. The 5-piece set is very large.

When tables are loaded, the search probes [`root_probe`][root_probe] at the root for winning positions and [`tb_score`][tb_score] at interior nodes (`ply > 0`) to cut off with exact tablebase scores.

[root_probe]: src/syzygy.rs
[tb_score]: src/syzygy.rs

## Architecture

The board is a 64-byte aligned copy-make `Position` with incremental Zobrist hashing. Move generation is fully legal and writes into a stack-allocated `MoveList`. Sliding-piece attacks come from magic bitboards, or from BMI2 `pext` when it is enabled. All the tables are built at compile time.

Search is fail-soft PVS with iterative deepening, aspiration windows, quiescence search and Lazy SMP. It uses check and singular extensions, null-move pruning (verified at higher depths), reverse futility, futility, late move pruning, late move reductions, SEE pruning and internal iterative reduction. When a mate is found on the main thread, iterative deepening stops.

Move ordering tries the transposition table move first, then captures split by SEE and sorted with MVV-LVA. After that come two killers, the counter move, butterfly history with gravity, and 1- and 2-ply continuation history.

The evaluation is an incrementally updated `(768 -> 128) x 2 -> 1` network with SCReLU activation, with AVX-512BW, AVX2 and scalar code paths. PeSTO is the fallback. When one side has only a king, a mop-up term takes over if the other side can force mate with what it has. A rook or queen qualifies with any pawns. Two bishops on opposite colours, or a bishop and a knight, qualify only without pawns.

The transposition table is lockless and XOR-verified. It is shared across threads, in 64-byte buckets with four slots each.

## How a move is chosen

The GUI or lichess-bot sends commands over UCI. Wustite parses the position and the clock, then searches in steps of increasing depth until its time budget runs out. Each step probes the transposition table and, when tables are loaded, the Syzygy files. It then orders the moves, prunes the ones it can skip, and ends each line with a quiescence search and an evaluation. The best move found so far is sent back as `bestmove`.

```mermaid
flowchart TD
    A["GUI or lichess-bot sends UCI commands"] --> B["Parse position and go command"]
    B --> C["Set soft and hard time limits"]
    C --> D["Iterative deepening with aspiration windows"]
    D --> E["Search node: PVS with Lazy SMP threads sharing one table"]
    E --> F{"Tablebase hit?"}
    F -->|"exact score"| K["Return score"]
    F -->|"no"| G["Transposition table lookup"]
    G --> H["Order moves: table move, SEE captures, killers, history"]
    H --> I["Prune and reduce: null move, reverse futility, LMR, singular extensions"]
    I --> J["Quiescence search at the leaves"]
    J --> L["Evaluate: NNUE, PeSTO fallback, mop-up for bare kings"]
    L --> K
    K --> M{"Time left for another depth?"}
    M -->|"yes"| D
    M -->|"no"| N["Send bestmove to the GUI"]
```

## Training and tools

Self-play data comes from `examples/datagen.rs`, which writes `fen;score;wdl` lines:

```sh
cargo run --release --example datagen -- --out data.txt --threads 4 --positions 2000000 --nodes 8000
```

`--net FILE` labels positions with an existing network instead of PeSTO. The built-in network was trained on about 14 million positions generated this way, using `examples/train.rs`, a pure-Rust trainer. The repo also includes a magic multiplier finder in `examples/find_magics.rs`.

Strength tests run through `tools/sprt.py`, which needs Python 3 and [fastchess](https://github.com/Disservin/fastchess/releases). Put the fastchess executable in `testing/` or on your `PATH`. The script downloads the [`UHO_Lichess_4852_v1`](https://github.com/official-stockfish/books) opening book on its first run.

```sh
python tools/sprt.py
python tools/sprt.py --base v0.4.2
python tools/sprt.py --new-options probcut=1 --elo1 5
```

The first command tests your working tree against the last commit. The second tests it against a tag, branch or commit. The third turns on a search option for the new side only.

The older Python match runner and opening generator are also in `tools/`. They need [python-chess](https://github.com/niklasf/python-chess):

```sh
python3 tools/make_openings.py target/release/wustite tools/openings.txt 200
python3 tools/match.py --bin target/release/wustite --openings tools/openings.txt --movetime 60 \
    --a "evalfile=net.nnue" --b "evalfile=nets/wustite.nnue" --games 400
```

Run the tests and build the API docs with:

```sh
cargo test --release
cargo doc --no-deps --open
```

## Acknowledgements

- The [Chess Programming Wiki](https://www.chessprogramming.org/Main_Page)
- Ronald Friederich's [PeSTO](https://www.chessprogramming.org/PeSTO%27s_Evaluation_Function) tables, used for the classical evaluation
- [Stockfish](https://github.com/official-stockfish/Stockfish), whose open source work this project learned from
- [python-chess](https://github.com/niklasf/python-chess), for cross-checking move generation and running matches
- [shieldcn](https://shieldcn.dev) for the badges, and [cargo-dist](https://github.com/axodotdev/cargo-dist) for the release builds

## License

Wustite is licensed under the [GNU General Public License v3.0](LICENSE).