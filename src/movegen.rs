//! Fully legal, allocation-free move generation.
//!
//! [`generate`] only writes legal moves into a stack-allocated [`MoveList`], so
//! the search never has to make-and-reject illegal pseudo-legal moves.
//! Squares follow the crate's `a1 = 0` through `h8 = 63` indexing convention.
//!
//! # How legality is checked up front
//!
//! 1. King moves go first, testing each target against enemy attacks with the
//!    king removed from occupancy (so sliding checks don't get blocked by the
//!    king's own square).
//! 2. In double check, return right away—only king moves can get out of it.
//! 3. Detect pinned pieces by finding enemy sliders aligned with our king that
//!    have a single friendly blocker in between, and restrict those pieces to
//!    [`crate::attacks::line`].
//! 4. In single check, restrict non-king moves to capturing the checker or
//!    blocking on [`crate::attacks::between`].
//! 5. En passant verifies king safety on the post-capture occupancy directly,
//!    catching the rare horizontal discovered pin when both pawns vanish from
//!    the same rank.
//! 6. Castling checks rights, empty squares, and non-attacked king transit
//!    squares (skipped completely while in check).
//!
//! `const MODE: u8` lets the compiler emit three specialized variants:
//! [`GEN_ALL`], [`GEN_TACTICAL`] (captures, en passant, and all promotions),
//! and [`GEN_QUIET`].
//!
//! # Examples
//!
//! ```
//! use wustite::Position;
//! use wustite::movegen::{generate, legal_moves, GEN_QUIET, GEN_TACTICAL};
//! use wustite::MoveList;
//!
//! let pos: Position =
//!     "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1".parse().unwrap();
//!
//! let all = legal_moves(&pos);
//! assert_eq!(all.len(), 48);
//!
//! let mut tactical = MoveList::new();
//! generate::<GEN_TACTICAL>(&pos, &mut tactical);
//! let mut quiet = MoveList::new();
//! generate::<GEN_QUIET>(&pos, &mut quiet);
//! assert_eq!(tactical.len() + quiet.len(), all.len());
//! ```

use core::ops::{Deref, DerefMut};

use crate::attacks::{
    attacks_bb, between, bishop_attacks, king_attacks, line, pawn_attacks, rook_attacks,
};
use crate::bitboard::Bitboard;
use crate::board::{
    BLACK_KING_SIDE, BLACK_QUEEN_SIDE, Position, WHITE_KING_SIDE, WHITE_QUEEN_SIDE,
};
use crate::types::{Color, Move, PieceType, Square, flag};

/// Fixed capacity of [`MoveList`]. Chess positions have at most 218 legal moves.
pub const MAX_MOVES: usize = 256;

/// Generate every legal move.
pub const GEN_ALL: u8 = 0;
/// Generate captures, en passant, and all promotions (including quiet promotions).
pub const GEN_TACTICAL: u8 = 1;
/// Generate non-capturing, non-promoting moves (including castling and pawn pushes).
pub const GEN_QUIET: u8 = 2;

/// Stack-allocated move buffer (capacity [`MAX_MOVES`], ~512 bytes).
///
/// Derefs to `[Move]`, so indexing, slicing, `iter`, `swap`, and `contains` all
/// work out of the box.
///
/// ```
/// use wustite::{Move, MoveList, Square};
/// use wustite::types::flag;
///
/// let mut list = MoveList::new();
/// assert!(list.is_empty());
/// list.push(Move::new(Square::E2, Square::E4, flag::DOUBLE_PUSH));
/// assert_eq!(list.len(), 1);
/// assert_eq!(list[0].to_string(), "e2e4");
/// list.clear();
/// assert!(list.is_empty());
/// ```
#[derive(Clone)]
pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl MoveList {
    /// Creates an empty list with capacity [`MAX_MOVES`].
    #[inline(always)]
    pub const fn new() -> MoveList {
        MoveList {
            moves: [Move::NONE; MAX_MOVES],
            len: 0,
        }
    }

    /// Append a move.
    ///
    /// # Panics
    ///
    /// Panics if the list already contains [`MAX_MOVES`] moves.
    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        self.moves[self.len] = mv;
        self.len += 1;
    }

    /// Resets the logical length without zeroing the backing array.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

impl Default for MoveList {
    fn default() -> MoveList {
        MoveList::new()
    }
}

impl Deref for MoveList {
    type Target = [Move];

    #[inline(always)]
    fn deref(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

impl DerefMut for MoveList {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
    }
}

/// Generate and return all legal moves in `pos`.
///
/// An empty list means checkmate (if `pos.in_check()`) or stalemate.
///
/// ```
/// use wustite::Position;
/// use wustite::movegen::legal_moves;
///
/// assert_eq!(legal_moves(&Position::startpos()).len(), 20);
///
/// let mated: Position = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
/// assert!(legal_moves(&mated).is_empty() && mated.in_check());
/// ```
pub fn legal_moves(pos: &Position) -> MoveList {
    let mut list = MoveList::new();
    generate::<GEN_ALL>(pos, &mut list);
    list
}

/// Match a UCI move string (like `"e2e4"` or `"a7a8q"`) against the legal moves in `pos`.
///
/// Returns `None` if the move is malformed or illegal, so UCI input can use
/// this directly for validation.
///
/// ```
/// use wustite::Position;
/// use wustite::movegen::parse_move;
///
/// let pos = Position::startpos();
/// assert!(parse_move(&pos, "g1f3").is_some());
/// assert!(parse_move(&pos, "e2e5").is_none());
/// ```
pub fn parse_move(pos: &Position, uci_move: &str) -> Option<Move> {
    let uci_move = uci_move.trim();
    legal_moves(pos)
        .iter()
        .copied()
        .find(|mv| mv.to_string() == uci_move)
}

#[inline(always)]
fn emit(list: &mut MoveList, from: Square, targets: Bitboard, flags: u16) {
    for to in targets {
        list.push(Move::new(from, to, flags));
    }
}

#[inline(always)]
fn emit_pawn_moves(list: &mut MoveList, targets: Bitboard, step: i8, flags: u16) {
    for to in targets {
        list.push(Move::new(to.offset(-step), to, flags));
    }
}

#[inline(always)]
fn emit_promotions(list: &mut MoveList, targets: Bitboard, step: i8, capture: bool) {
    let extra = if capture { flag::PROMO_CAPTURE_BIT } else { 0 };
    for to in targets {
        let from = to.offset(-step);
        list.push(Move::new(from, to, flag::PROMO_QUEEN | extra));
        list.push(Move::new(from, to, flag::PROMO_ROOK | extra));
        list.push(Move::new(from, to, flag::PROMO_BISHOP | extra));
        list.push(Move::new(from, to, flag::PROMO_KNIGHT | extra));
    }
}

/// Append legal moves matching `MODE` (`GEN_ALL`, `GEN_TACTICAL`, or `GEN_QUIET`) to `list`.
///
/// Does not clear `list` first so callers can combine stages if needed.
///
/// # Panics
///
/// Panics if appending the generated moves would exceed [`MAX_MOVES`] entries.
///
/// ```
/// use wustite::{MoveList, Position};
/// use wustite::movegen::{generate, GEN_ALL};
///
/// let pos = Position::startpos();
/// let mut list = MoveList::new();
/// generate::<GEN_ALL>(&pos, &mut list);
/// assert_eq!(list.len(), 20);
/// ```
pub fn generate<const MODE: u8>(pos: &Position, list: &mut MoveList) {
    let side_to_move = pos.side_to_move();
    let opponent = side_to_move.flip();
    let king_square = pos.king_square(side_to_move);
    let occupancy = pos.occupied();
    let friendly_pieces = pos.color_bb(side_to_move);
    let enemy_pieces = pos.color_bb(opponent);
    let include_tactical = MODE != GEN_QUIET;
    let include_quiet = MODE != GEN_TACTICAL;
    let checking_pieces = pos.checkers();

    let occupancy_without_king = occupancy ^ king_square.bb();
    let mut king_targets = king_attacks(king_square) & !friendly_pieces;
    if !include_tactical {
        king_targets &= !enemy_pieces;
    }
    if !include_quiet {
        king_targets &= enemy_pieces;
    }
    for target_square in king_targets {
        if !pos.attacked_by(target_square, opponent, occupancy_without_king) {
            let flags = if enemy_pieces.contains(target_square) {
                flag::CAPTURE
            } else {
                flag::QUIET
            };
            list.push(Move::new(king_square, target_square, flags));
        }
    }

    if checking_pieces.more_than_one() {
        return;
    }

    let diagonal_attackers = (pos.pieces(opponent, PieceType::Bishop)
        | pos.pieces(opponent, PieceType::Queen))
        & bishop_attacks(king_square, Bitboard::EMPTY);
    let straight_attackers = (pos.pieces(opponent, PieceType::Rook)
        | pos.pieces(opponent, PieceType::Queen))
        & rook_attacks(king_square, Bitboard::EMPTY);
    let mut pinned_pieces = Bitboard::EMPTY;
    for attacker in diagonal_attackers | straight_attackers {
        let blockers = between(king_square, attacker) & occupancy;
        if blockers.any() && !blockers.more_than_one() {
            pinned_pieces |= blockers & friendly_pieces;
        }
    }

    let evasion_targets = if checking_pieces.any() {
        between(king_square, checking_pieces.lsb()) | checking_pieces
    } else {
        Bitboard::FULL
    };
    let capture_targets = if include_tactical {
        enemy_pieces & evasion_targets
    } else {
        Bitboard::EMPTY
    };
    let quiet_targets = if include_quiet {
        !occupancy & evasion_targets
    } else {
        Bitboard::EMPTY
    };

    for piece_type in [
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
    ] {
        for from in pos.pieces(side_to_move, piece_type) {
            let mut destinations = attacks_bb(piece_type, from, occupancy);
            if pinned_pieces.contains(from) {
                destinations &= line(king_square, from);
            }
            emit(list, from, destinations & capture_targets, flag::CAPTURE);
            emit(list, from, destinations & quiet_targets, flag::QUIET);
        }
    }

    let pawns = pos.pieces(side_to_move, PieceType::Pawn);
    generate_pawns::<MODE>(
        side_to_move,
        pawns & !pinned_pieces,
        evasion_targets,
        occupancy,
        enemy_pieces,
        list,
    );
    for pawn in pawns & pinned_pieces {
        generate_pawns::<MODE>(
            side_to_move,
            pawn.bb(),
            evasion_targets & line(king_square, pawn),
            occupancy,
            enemy_pieces,
            list,
        );
    }

    if include_tactical {
        generate_en_passant(pos, side_to_move, king_square, occupancy, list);
    }
    if include_quiet && checking_pieces.is_empty() {
        generate_castling(pos, side_to_move, occupancy, list);
    }
}

#[inline(always)]
fn generate_pawns<const MODE: u8>(
    side_to_move: Color,
    pawns: Bitboard,
    target_squares: Bitboard,
    occupancy: Bitboard,
    enemy_pieces: Bitboard,
    list: &mut MoveList,
) {
    if pawns.is_empty() {
        return;
    }
    let include_tactical = MODE != GEN_QUIET;
    let include_quiet = MODE != GEN_TACTICAL;
    let empty_squares = !occupancy;

    let (
        forward_step,
        left_capture_step,
        right_capture_step,
        double_push_rank,
        promotion_rank,
        forward_squares,
        left_capture_squares,
        right_capture_squares,
    ) = if side_to_move == Color::White {
        (
            8i8,
            7i8,
            9i8,
            Bitboard::RANK_3,
            Bitboard::RANK_8,
            pawns.north(),
            pawns.north_west(),
            pawns.north_east(),
        )
    } else {
        (
            -8i8,
            -9i8,
            -7i8,
            Bitboard::RANK_6,
            Bitboard::RANK_1,
            pawns.south(),
            pawns.south_west(),
            pawns.south_east(),
        )
    };

    let single_pushes = forward_squares & empty_squares;
    let double_pushes = if side_to_move == Color::White {
        (single_pushes & double_push_rank).north() & empty_squares
    } else {
        (single_pushes & double_push_rank).south() & empty_squares
    };

    if include_quiet {
        emit_pawn_moves(
            list,
            single_pushes & target_squares & !promotion_rank,
            forward_step,
            flag::QUIET,
        );
        emit_pawn_moves(
            list,
            double_pushes & target_squares,
            2 * forward_step,
            flag::DOUBLE_PUSH,
        );
    }

    if include_tactical {
        emit_promotions(
            list,
            single_pushes & target_squares & promotion_rank,
            forward_step,
            false,
        );

        let left_captures = left_capture_squares & enemy_pieces & target_squares;
        let right_captures = right_capture_squares & enemy_pieces & target_squares;
        emit_pawn_moves(
            list,
            left_captures & !promotion_rank,
            left_capture_step,
            flag::CAPTURE,
        );
        emit_pawn_moves(
            list,
            right_captures & !promotion_rank,
            right_capture_step,
            flag::CAPTURE,
        );
        emit_promotions(
            list,
            left_captures & promotion_rank,
            left_capture_step,
            true,
        );
        emit_promotions(
            list,
            right_captures & promotion_rank,
            right_capture_step,
            true,
        );
    }
}

fn generate_en_passant(
    pos: &Position,
    side_to_move: Color,
    king_square: Square,
    occupancy: Bitboard,
    list: &mut MoveList,
) {
    let Some(ep_target) = pos.ep_square() else {
        return;
    };
    let opponent = side_to_move.flip();
    let captured_pawn = ep_target.offset(if side_to_move == Color::White { -8 } else { 8 });
    let opponent_pieces = pos.color_bb(opponent);
    for from in pawn_attacks(opponent, ep_target) & pos.pieces(side_to_move, PieceType::Pawn) {
        let occupancy_after_capture = (occupancy ^ from.bb() ^ captured_pawn.bb()) | ep_target.bb();
        let attackers = pos.attackers_to(king_square, occupancy_after_capture)
            & opponent_pieces
            & !captured_pawn.bb();
        if attackers.is_empty() {
            list.push(Move::new(from, ep_target, flag::EN_PASSANT));
        }
    }
}

fn generate_castling(
    pos: &Position,
    side_to_move: Color,
    occupancy: Bitboard,
    list: &mut MoveList,
) {
    let opponent = side_to_move.flip();
    let rights = pos.castling();
    let (king_side, queen_side, home_rank) = if side_to_move == Color::White {
        (WHITE_KING_SIDE, WHITE_QUEEN_SIDE, 0)
    } else {
        (BLACK_KING_SIDE, BLACK_QUEEN_SIDE, 7)
    };
    let king_origin = Square::new(4, home_rank);

    if rights & king_side != 0 {
        let f_square = Square::new(5, home_rank);
        let g_square = Square::new(6, home_rank);
        if (occupancy & (f_square.bb() | g_square.bb())).is_empty()
            && !pos.attacked_by(f_square, opponent, occupancy)
            && !pos.attacked_by(g_square, opponent, occupancy)
        {
            list.push(Move::new(king_origin, g_square, flag::KING_CASTLE));
        }
    }

    if rights & queen_side != 0 {
        let b_square = Square::new(1, home_rank);
        let c_square = Square::new(2, home_rank);
        let d_square = Square::new(3, home_rank);
        if (occupancy & (b_square.bb() | c_square.bb() | d_square.bb())).is_empty()
            && !pos.attacked_by(d_square, opponent, occupancy)
            && !pos.attacked_by(c_square, opponent, occupancy)
        {
            list.push(Move::new(king_origin, c_square, flag::QUEEN_CASTLE));
        }
    }
}
