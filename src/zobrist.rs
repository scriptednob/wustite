//! Compile-time Zobrist hashing keys.
//!
//! A position hash XORs together a 64-bit random key for every piece on its
//! square, the castling rights mask, the en passant file when an enemy pawn can
//! capture the target pseudo-legally, and a side-to-move key when black is to
//! move. Since XOR cancels itself out,
//! [`crate::board::Position::make_move`] updates the hash incrementally instead
//! of rescanning the board, and [`crate::board::Position::compute_hash`] stays
//! around to cross-check it in tests.
//!
//! Keys are built at compile time with SplitMix64 from a fixed seed, so hashes
//! are identical across builds and platforms with zero startup cost.
//!
//! # Examples
//!
//! ```
//! use wustite::Position;
//!
//! let start = Position::startpos();
//! assert_eq!(start.hash(), start.compute_hash());
//! ```

const fn splitmix64(current_state: u64) -> (u64, u64) {
    let next_state = current_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut mixed = next_state;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (next_state, mixed ^ (mixed >> 31))
}

/// Complete set of Zobrist keys, built at compile time in [`ZOBRIST`].
pub struct Zobrist {
    /// Keys for each [`crate::types::Piece`] on each square, indexed `[piece][square]`.
    pub piece_square: [[u64; 64]; 12],
    /// One key per 4-bit castling rights mask (`0..16`, see [`crate::board::ALL_CASTLING`]).
    pub castling: [u64; 16],
    /// One key per file, mixed in when an enemy pawn can pseudo-legally capture the target.
    pub ep_file: [u64; 8],
    /// Mixed in whenever black is to move.
    pub side: u64,
}

impl Zobrist {
    const fn build() -> Zobrist {
        let mut prng_state = 0x5755_5354_4954_4521u64;
        let mut key_table = Zobrist {
            piece_square: [[0; 64]; 12],
            castling: [0; 16],
            ep_file: [0; 8],
            side: 0,
        };

        let mut piece_index = 0;
        while piece_index < 12 {
            let mut square_index = 0;
            while square_index < 64 {
                let (next_state, key) = splitmix64(prng_state);
                prng_state = next_state;
                key_table.piece_square[piece_index][square_index] = key;
                square_index += 1;
            }
            piece_index += 1;
        }

        let mut castling_index = 0;
        while castling_index < 16 {
            let (next_state, key) = splitmix64(prng_state);
            prng_state = next_state;
            key_table.castling[castling_index] = key;
            castling_index += 1;
        }

        let mut file_index = 0;
        while file_index < 8 {
            let (next_state, key) = splitmix64(prng_state);
            prng_state = next_state;
            key_table.ep_file[file_index] = key;
            file_index += 1;
        }

        let (_, side_to_move_key) = splitmix64(prng_state);
        key_table.side = side_to_move_key;
        key_table
    }
}

/// Global compile-time Zobrist key table.
pub static ZOBRIST: Zobrist = Zobrist::build();
