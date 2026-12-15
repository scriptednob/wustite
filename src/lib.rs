//! # Wustite
//!
//! A UCI chess engine written in Rust, using an NNUE network trained with the
//! tools in this repository. Default builds include Syzygy tablebase probing
//! via the `syzygy` feature; build with `--no-default-features` for zero
//! external crates.
//!
//! It builds both the `wustite` UCI executable and a library for move generation,
//! position handling, perft, evaluation, and search.
//!
//! Squares use `rank * 8 + file` indexing (`a1 = 0`, `h8 = 63`). Search and
//! evaluation scores are centipawns from the side-to-move perspective.
//!
//! # Running
//!
//! Point a UCI GUI like Cute Chess, Arena, or En Croissant at the executable:
//!
//! ```text
//! cargo install wustite
//! wustite
//! ```
//!
//! See [`uci`] for supported commands. The binary also provides `bench`,
//! `perft`, `divide`, and `suite` subcommands.
//!
//! # Examples
//!
//! [`Position`] uses copy-make, so playing moves never mutates the parent and
//! there's no unmake state to manage:
//!
//! ```
//! use wustite::Position;
//! use wustite::movegen::{legal_moves, parse_move};
//! use wustite::perft::perft;
//! use wustite::search::search_depth;
//!
//! let pos = Position::startpos();
//! assert_eq!(legal_moves(&pos).len(), 20);
//! assert_eq!(perft(&pos, 3), 8_902);
//!
//! let after_e4 = pos.make_move(parse_move(&pos, "e2e4").unwrap());
//! assert_eq!(
//!     after_e4.to_fen(),
//!     "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
//! );
//!
//! let result = search_depth(&after_e4, 4, 8);
//! println!("best reply: {}", result.best_move);
//! ```
//!
//! # Build flags
//!
//! * `cargo build --release` gives a portable build (magic bitboards, runtime AVX2 on x86-64, scalar elsewhere).
//! * `RUSTFLAGS="-C target-cpu=native"` turns on BMI2 `pext` and AVX-512BW (needs Rust 1.89+) where supported.
//! * On AMD Zen 1 and Zen 2, `pext` is microcoded and slower than magic multiplication, so add `-C target-feature=-bmi2`.
//!
//! The crate is pre-1.0, so public APIs may still change between minor versions.

#![doc(
    html_logo_url = "https://raw.githubusercontent.com/wustite-chess/wustite/main/assets/logo.png",
    html_favicon_url = "https://raw.githubusercontent.com/wustite-chess/wustite/main/assets/logo.png"
)]
#![warn(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]

pub mod attacks;
pub mod bench;
pub mod bitboard;
pub mod board;
pub mod eval;
pub mod magic_numbers;
pub mod movegen;
pub mod nnue;
pub mod perft;
pub mod search;
pub mod see;

#[cfg(feature = "syzygy")]
pub mod syzygy;
pub mod time;
pub mod tt;
pub mod types;
pub mod uci;
pub mod zobrist;

pub use bitboard::Bitboard;
pub use board::Position;
pub use movegen::MoveList;
pub use types::{Color, Move, Piece, PieceType, Square};
