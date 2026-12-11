//! Compile-time attack tables and ray geometry.
//!
//! Every table in this module is built by `const fn` evaluation and lives in
//! read-only memory, so there's no runtime initialization step.
//!
//! * **Leapers** ([`knight_attacks`], [`king_attacks`], [`pawn_attacks`]):
//!   plain 64-entry tables.
//! * **Sliders** ([`rook_attacks`], [`bishop_attacks`], [`queen_attacks`]):
//!   compact fancy tables (102,400 rook entries and 5,248 bishop entries),
//!   populated at compile time via hyperbola quintessence. By default lookups
//!   use the magic multipliers in [`crate::magic_numbers`]; when compiled on
//!   x86-64 with `+bmi2`, they use hardware `pext` instead (check [`USE_PEXT`]).
//!   A bad magic multiplier panics at compile time rather than producing wrong
//!   moves. Note that `pext` is microcoded on AMD Zen 1/2, where magic
//!   bitboards are faster.
//! * **Geometry** ([`between`], [`line`](fn@line)): 64x64 tables for pins and
//!   check evasions.
//!
//! Squares use `rank * 8 + file` indexing (`a1 = 0`, `h8 = 63`), matching the
//! bit positions in [`Bitboard`].
//!
//! ```
//! use wustite::attacks::{knight_attacks, rook_attacks, between};
//! use wustite::{Bitboard, Square};
//!
//! assert_eq!(knight_attacks(Square::G1).count(), 3);
//!
//! let blocker = Square::A4.bb();
//! let attacks = rook_attacks(Square::A1, blocker);
//! assert!(attacks.contains(Square::A4));
//! assert!(!attacks.contains(Square::A5));
//!
//! assert_eq!(between(Square::A1, Square::A4), Square::A2.bb() | Square::A3.bb());
//! assert!(rook_attacks(Square::A1, Bitboard::EMPTY).contains(Square::H1));
//! ```

use crate::bitboard::Bitboard;
use crate::magic_numbers::{BISHOP_MAGICS, ROOK_MAGICS};
use crate::types::{Color, PieceType, Square};

/// `true` when compiled for x86-64 with BMI2, enabling `pext` slider lookups.
pub const USE_PEXT: bool = cfg!(all(target_arch = "x86_64", target_feature = "bmi2"));

/// Knight `(file, rank)` jump offsets.
const KNIGHT_DELTAS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];
/// King `(file, rank)` step offsets.
const KING_DELTAS: [(i8, i8); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];
const WHITE_PAWN_DELTAS: [(i8, i8); 2] = [(-1, 1), (1, 1)];
const BLACK_PAWN_DELTAS: [(i8, i8); 2] = [(-1, -1), (1, -1)];
const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const ALL_DIRS: [(i8, i8); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

const ROOK_TABLE_SIZE: usize = 102_400;
const BISHOP_TABLE_SIZE: usize = 5_248;

const fn on_board(file_index: i8, rank_index: i8) -> bool {
    file_index >= 0 && file_index < 8 && rank_index >= 0 && rank_index < 8
}

const fn leaper_attacks(square_index: usize, deltas: &[(i8, i8)]) -> u64 {
    let file = (square_index % 8) as i8;
    let rank = (square_index / 8) as i8;
    let mut attacks = 0u64;
    let mut delta_index = 0;
    while delta_index < deltas.len() {
        let target_file = file + deltas[delta_index].0;
        let target_rank = rank + deltas[delta_index].1;
        if on_board(target_file, target_rank) {
            attacks |= 1u64 << (target_rank * 8 + target_file);
        }
        delta_index += 1;
    }
    attacks
}

// Keep this reference independent of the slider lookup used by move generation.
const fn ray_attacks(square_index: usize, occupancy: u64, directions: &[(i8, i8)]) -> u64 {
    let mut attacks = 0u64;
    let mut direction_index = 0;
    while direction_index < directions.len() {
        let mut file = (square_index % 8) as i8 + directions[direction_index].0;
        let mut rank = (square_index / 8) as i8 + directions[direction_index].1;
        while on_board(file, rank) {
            let bit = 1u64 << (rank * 8 + file);
            attacks |= bit;
            if occupancy & bit != 0 {
                break;
            }
            file += directions[direction_index].0;
            rank += directions[direction_index].1;
        }
        direction_index += 1;
    }
    attacks
}

const fn slider_mask(square_index: usize, directions: &[(i8, i8)]) -> u64 {
    let mut mask = 0u64;
    let mut direction_index = 0;
    while direction_index < directions.len() {
        let (file_delta, rank_delta) = directions[direction_index];
        let mut file = (square_index % 8) as i8 + file_delta;
        let mut rank = (square_index / 8) as i8 + rank_delta;
        // Edge squares are omitted because occupancy there cannot block a ray beyond the edge.
        while on_board(file, rank) && on_board(file + file_delta, rank + rank_delta) {
            mask |= 1u64 << (rank * 8 + file);
            file += file_delta;
            rank += rank_delta;
        }
        direction_index += 1;
    }
    mask
}

// Wrapping subtraction exposes one ray; reversing the bits applies the same trick to the other.
// XOR combines both attack masks, and `line_mask` discards bits outside this line.
const fn hyperbola(occupancy: u64, line_mask: u64, slider_bit: u64) -> u64 {
    let forward = occupancy & line_mask;
    let reverse = forward.reverse_bits();
    let forward = forward.wrapping_sub(slider_bit);
    let reverse = reverse.wrapping_sub(slider_bit.reverse_bits());
    (forward ^ reverse.reverse_bits()) & line_mask
}

const fn slider_lines(square_index: usize, is_rook: bool) -> (u64, u64) {
    if is_rook {
        (
            ray_attacks(square_index, 0, &[(0, 1), (0, -1)]),
            ray_attacks(square_index, 0, &[(1, 0), (-1, 0)]),
        )
    } else {
        (
            ray_attacks(square_index, 0, &[(1, 1), (-1, -1)]),
            ray_attacks(square_index, 0, &[(1, -1), (-1, 1)]),
        )
    }
}

const fn build_leaper_table(deltas: &[(i8, i8)]) -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut square_index = 0;
    while square_index < 64 {
        table[square_index] = leaper_attacks(square_index, deltas);
        square_index += 1;
    }
    table
}

/// Precomputed knight attacks by square.
static KNIGHT_TABLE: [u64; 64] = build_leaper_table(&KNIGHT_DELTAS);
/// Precomputed king attacks by square.
static KING_TABLE: [u64; 64] = build_leaper_table(&KING_DELTAS);
/// Precomputed pawn capture masks indexed `[color][square]`.
static PAWN_TABLE: [[u64; 64]; 2] = [
    build_leaper_table(&WHITE_PAWN_DELTAS),
    build_leaper_table(&BLACK_PAWN_DELTAS),
];

#[derive(Clone, Copy)]
#[cfg_attr(all(target_arch = "x86_64", target_feature = "bmi2"), allow(dead_code))]
struct MagicEntry {
    mask: u64,
    magic: u64,
    offset: u32,
    shift: u32,
}

struct SliderTable<const N: usize> {
    entries: [MagicEntry; 64],
    attacks: [u64; N],
}

impl<const N: usize> SliderTable<N> {
    const fn build(is_rook: bool, directions: &[(i8, i8)], magic_numbers: &[u64; 64]) -> Self {
        let empty = MagicEntry {
            mask: 0,
            magic: 0,
            offset: 0,
            shift: 0,
        };
        let mut entries = [empty; 64];
        let mut attacks = [0u64; N];
        let mut table_offset = 0usize;
        let mut square_index = 0;
        while square_index < 64 {
            let mask = slider_mask(square_index, directions);
            let blocker_bits = mask.count_ones();
            let occupancy_count = 1usize << blocker_bits;
            entries[square_index] = MagicEntry {
                mask,
                magic: magic_numbers[square_index],
                offset: table_offset as u32,
                shift: 64 - blocker_bits,
            };
            let (line_a, line_b) = slider_lines(square_index, is_rook);
            let slider_bit = 1u64 << square_index;
            let magic = magic_numbers[square_index];
            let shift = 64 - blocker_bits;
            let mut occupancy = 0u64;
            let mut subset_index = 0;
            while subset_index < occupancy_count {
                let index = if USE_PEXT {
                    subset_index
                } else {
                    (occupancy.wrapping_mul(magic) >> shift) as usize
                };
                let reference_attacks = hyperbola(occupancy, line_a, slider_bit)
                    | hyperbola(occupancy, line_b, slider_bit);
                let slot = attacks[table_offset + index];
                assert!(
                    slot == 0 || slot == reference_attacks,
                    "magic number collision"
                );
                attacks[table_offset + index] = reference_attacks;
                // Carry-rippler update visits each subset of the blocker mask once.
                occupancy = occupancy.wrapping_sub(mask) & mask;
                subset_index += 1;
            }
            table_offset += occupancy_count;
            square_index += 1;
        }
        assert!(table_offset == N, "slider table size mismatch");
        Self { entries, attacks }
    }

    #[inline(always)]
    fn lookup(&self, square: Square, occupancy: u64) -> u64 {
        let entry = &self.entries[square.idx()];
        #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
        // The intrinsic is available because this branch is compiled with BMI2 enabled.
        let index = unsafe { core::arch::x86_64::_pext_u64(occupancy, entry.mask) as usize };
        #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
        let index = ((occupancy & entry.mask).wrapping_mul(entry.magic) >> entry.shift) as usize;
        self.attacks[entry.offset as usize + index]
    }
}

#[allow(long_running_const_eval)]
static ROOK_SLIDERS: SliderTable<ROOK_TABLE_SIZE> =
    SliderTable::build(true, &ROOK_DIRS, &ROOK_MAGICS);
#[allow(long_running_const_eval)]
static BISHOP_SLIDERS: SliderTable<BISHOP_TABLE_SIZE> =
    SliderTable::build(false, &BISHOP_DIRS, &BISHOP_MAGICS);

struct Geometry {
    between: [[u64; 64]; 64],
    line: [[u64; 64]; 64],
}

impl Geometry {
    const fn build() -> Self {
        let mut geometry = Self {
            between: [[0; 64]; 64],
            line: [[0; 64]; 64],
        };
        let mut origin_index = 0usize;
        while origin_index < 64 {
            let mut direction_index = 0;
            while direction_index < ALL_DIRS.len() {
                let (file_delta, rank_delta) = ALL_DIRS[direction_index];
                let directions = [(file_delta, rank_delta), (-file_delta, -rank_delta)];
                let full_line = ray_attacks(origin_index, 0, &directions) | (1u64 << origin_index);
                let mut file = (origin_index % 8) as i8 + file_delta;
                let mut rank = (origin_index / 8) as i8 + rank_delta;
                let mut between_mask = 0u64;
                while on_board(file, rank) {
                    let target_index = (rank * 8 + file) as usize;
                    geometry.between[origin_index][target_index] = between_mask;
                    geometry.line[origin_index][target_index] = full_line;
                    between_mask |= 1u64 << target_index;
                    file += file_delta;
                    rank += rank_delta;
                }
                direction_index += 1;
            }
            origin_index += 1;
        }
        geometry
    }
}

static GEOMETRY: Geometry = Geometry::build();

/// Squares attacked by a knight on `sq`.
///
/// # Panics
/// Panics if `sq` is not a valid board square.
#[inline(always)]
pub fn knight_attacks(sq: Square) -> Bitboard {
    Bitboard(KNIGHT_TABLE[sq.idx()])
}

/// Squares attacked by a king on `sq`.
///
/// # Panics
/// Panics if `sq` is not a valid board square.
#[inline(always)]
pub fn king_attacks(sq: Square) -> Bitboard {
    Bitboard(KING_TABLE[sq.idx()])
}

/// Diagonal capture targets of a `color` pawn on `sq` (excludes pushes).
///
/// Works in reverse too: enemy pawns that attack `sq` sit on
/// `pawn_attacks(!color, sq)`.
///
/// # Panics
/// Panics if `sq` is not a valid board square.
///
/// # Examples
///
/// ```
/// use wustite::attacks::pawn_attacks;
/// use wustite::{Color, Square};
///
/// let white = pawn_attacks(Color::White, Square::E4);
/// assert_eq!(white, Square::D5.bb() | Square::F5.bb());
/// assert_eq!(pawn_attacks(Color::White, Square::A2).count(), 1);
/// ```
#[inline(always)]
pub fn pawn_attacks(color: Color, sq: Square) -> Bitboard {
    Bitboard(PAWN_TABLE[color.idx()][sq.idx()])
}

/// Squares a rook on `sq` attacks for occupancy `occ`.
///
/// Includes the first blocker in each direction (friendly or enemy), so callers
/// mask out their own pieces. Whether `sq` itself is set in `occ` doesn't matter.
///
/// # Panics
/// Panics if `sq` is not a valid board square.
#[inline(always)]
pub fn rook_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    Bitboard(ROOK_SLIDERS.lookup(sq, occ.0))
}

/// Squares a bishop on `sq` attacks for occupancy `occ`. Same conventions as [`rook_attacks`].
///
/// # Panics
/// Panics if `sq` is not a valid board square.
#[inline(always)]
pub fn bishop_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    Bitboard(BISHOP_SLIDERS.lookup(sq, occ.0))
}

/// Squares a queen on `sq` attacks (`rook_attacks | bishop_attacks`).
///
/// # Panics
/// Panics if `sq` is not a valid board square.
#[inline(always)]
pub fn queen_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

/// Dispatch attack lookup for any non-pawn piece type. Returns empty for pawns (use [`pawn_attacks`]).
///
/// # Panics
/// Panics if `sq` is not a valid board square.
#[inline(always)]
pub fn attacks_bb(piece_type: PieceType, sq: Square, occ: Bitboard) -> Bitboard {
    match piece_type {
        PieceType::Knight => knight_attacks(sq),
        PieceType::Bishop => bishop_attacks(sq, occ),
        PieceType::Rook => rook_attacks(sq, occ),
        PieceType::Queen => queen_attacks(sq, occ),
        PieceType::King => king_attacks(sq),
        PieceType::Pawn => Bitboard::EMPTY,
    }
}

/// Squares strictly between `a` and `b` if they share a rank, file, or diagonal; otherwise empty.
///
/// # Panics
/// Panics if either square is invalid.
#[inline(always)]
pub fn between(a: Square, b: Square) -> Bitboard {
    Bitboard(GEOMETRY.between[a.idx()][b.idx()])
}

/// Full rank, file, or diagonal passing through `a` and `b` (inclusive), or empty if unaligned.
///
/// # Panics
/// Panics if either square is invalid.
#[inline(always)]
pub fn line(a: Square, b: Square) -> Bitboard {
    Bitboard(GEOMETRY.line[a.idx()][b.idx()])
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn sliders_match_reference_rays() {
        let mut rng = XorShift(0x1234_5678_9ABC_DEF1);
        for _ in 0..20_000 {
            let occupancy = match rng.next() % 3 {
                0 => rng.next(),
                1 => rng.next() & rng.next(),
                _ => rng.next() & rng.next() & rng.next(),
            };
            for square_index in 0..64 {
                let square = Square::from_idx(square_index);
                assert_eq!(
                    rook_attacks(square, Bitboard(occupancy)).0,
                    ray_attacks(square_index, occupancy, &ROOK_DIRS)
                );
                assert_eq!(
                    bishop_attacks(square, Bitboard(occupancy)).0,
                    ray_attacks(square_index, occupancy, &BISHOP_DIRS)
                );
            }
        }
    }

    #[test]
    fn leaper_counts() {
        assert_eq!(knight_attacks(Square::A1).count(), 2);
        assert_eq!(knight_attacks(Square::D4).count(), 8);
        assert_eq!(king_attacks(Square::A1).count(), 3);
        assert_eq!(king_attacks(Square::E4).count(), 8);
        assert_eq!(pawn_attacks(Color::White, Square::E2).count(), 2);
        assert_eq!(pawn_attacks(Color::White, Square::A2).count(), 1);
        assert_eq!(pawn_attacks(Color::Black, Square::H7).count(), 1);
    }

    #[test]
    fn between_and_line() {
        assert_eq!(
            between(Square::A1, Square::A4),
            Square::A2.bb() | Square::A3.bb()
        );
        assert_eq!(between(Square::A1, Square::H8).count(), 6);
        assert!(between(Square::A1, Square::B3).is_empty());
        assert!(between(Square::A1, Square::A2).is_empty());
        assert_eq!(line(Square::C3, Square::E5), line(Square::A1, Square::H8));
        assert!(line(Square::A1, Square::B3).is_empty());
    }
}
