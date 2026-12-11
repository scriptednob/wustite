//! Static Exchange Evaluation (SEE).
//!
//! Simulates a chain of recaptures on a single square without running a search,
//! always picking each side's cheapest attacker and stopping if recapturing
//! would lose material.
//!
//! Instead of computing an exact centipawn value, [`see_ge`] only answers
//! whether the exchange meets or beats `threshold`. That's all move ordering,
//! quiescence, and pruning ever ask, and it lets us bail out early as soon as
//! the result is decided.
//!
//! # How it works
//!
//! Uses the standard swap loop:
//!
//! 1. Start with `swap = captured - threshold`. If that's already negative, we
//!    can't reach the threshold even for free.
//! 2. Update `swap = attacker - swap`. If that's `<= 0`, we already clear the
//!    threshold even if the attacker is lost right away.
//! 3. Remove the moving piece from occupancy and alternate recaptures from
//!    cheapest piece to most expensive, revealing any x-ray sliders behind each
//!    removed piece as we go.
//!
//! Pinned pieces and their pinners are computed once up front for both sides.
//! As long as a side's pinner is still on the board, its pinned pieces are
//! masked out of the candidate attackers so SEE doesn't count illegal defenders.
//!
//! Castling, en passant, and promotions aren't simulated here and just return
//! `0 >= threshold`.
//!
//! # Examples
//!
//! ```
//! use wustite::Position;
//! use wustite::movegen::parse_move;
//! use wustite::see::see_ge;
//!
//! let position: Position = "1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1".parse().unwrap();
//! let rook_takes_pawn = parse_move(&position, "e1e5").unwrap();
//! assert!(see_ge(&position, rook_takes_pawn, 0));
//! assert!(!see_ge(&position, rook_takes_pawn, 200));
//!
//! let pawn_defended: Position = "4k3/8/3p4/4p3/8/8/4R3/4K3 w - - 0 1".parse().unwrap();
//! let rook_takes = parse_move(&pawn_defended, "e2e5").unwrap();
//! assert!(!see_ge(&pawn_defended, rook_takes, 0));
//! ```

use crate::attacks::{between, bishop_attacks, rook_attacks};
use crate::bitboard::Bitboard;
use crate::board::Position;
use crate::types::{Color, Move, PieceType};

/// Piece values in centipawns used by SEE (pawn through king), indexed by [`PieceType::idx`].
///
/// The king gets 20,000 so it's only used to recapture when no opponent attacker
/// is left on the square.
pub const SEE_VALUE: [i32; 6] = [100, 320, 330, 500, 900, 20_000];

fn find_pins(position: &Position, side_to_move: Color) -> (Bitboard, Bitboard) {
    let king_square = position.king_square(side_to_move);
    let opponent = !side_to_move;
    let occupancy = position.occupied();
    let diagonal_pinners = (position.pieces(opponent, PieceType::Bishop)
        | position.pieces(opponent, PieceType::Queen))
        & bishop_attacks(king_square, Bitboard::EMPTY);
    let straight_pinners = (position.pieces(opponent, PieceType::Rook)
        | position.pieces(opponent, PieceType::Queen))
        & rook_attacks(king_square, Bitboard::EMPTY);
    let potential_pinners = diagonal_pinners | straight_pinners;
    let mut pinned_pieces = Bitboard::EMPTY;
    let mut pinner_squares = Bitboard::EMPTY;
    for potential_pinner in potential_pinners {
        let blockers = between(king_square, potential_pinner) & occupancy;
        if blockers.any()
            && !blockers.more_than_one()
            && (blockers & position.color_bb(side_to_move)).any()
        {
            pinned_pieces |= blockers;
            pinner_squares |= potential_pinner.bb();
        }
    }
    (pinned_pieces, pinner_squares)
}

/// Return whether the exchange after `chess_move` reaches `threshold` centipawns.
///
/// Quiet moves are supported with a captured value of zero. Castling, en
/// passant, and promotions skip simulation and return `0 >= threshold`.
/// `chess_move` must be legal in `position`.
///
/// # Panics
///
/// May panic in debug builds if an extreme threshold overflows the internal
/// centipawn arithmetic.
pub fn see_ge(position: &Position, chess_move: Move, threshold: i32) -> bool {
    if chess_move.is_castle() || chess_move.is_en_passant() || chess_move.is_promotion() {
        return 0 >= threshold;
    }

    let from_square = chess_move.from_sq();
    let target_square = chess_move.to_sq();
    let Some(moving_piece) = position.piece_on(from_square) else {
        return true;
    };

    let captured_piece_value = position
        .piece_on(target_square)
        .map_or(0, |p| SEE_VALUE[p.piece_type().idx()]);
    let mut swap_score = captured_piece_value - threshold;
    if swap_score < 0 {
        return false;
    }
    swap_score = SEE_VALUE[moving_piece.piece_type().idx()] - swap_score;
    if swap_score <= 0 {
        return true;
    }

    let mut exchange_occupancy = position.occupied() ^ from_square.bb() ^ target_square.bb();
    let mut side_to_move = position.side_to_move();
    let mut target_attackers = position.attackers_to(target_square, exchange_occupancy);
    let diagonal_sliders =
        position.piece_bb(PieceType::Bishop) | position.piece_bb(PieceType::Queen);
    let straight_sliders = position.piece_bb(PieceType::Rook) | position.piece_bb(PieceType::Queen);
    let mut exchange_parity = 1i32;
    let pins_by_color = [
        find_pins(position, Color::White),
        find_pins(position, Color::Black),
    ];

    loop {
        side_to_move = !side_to_move;
        target_attackers &= exchange_occupancy;
        let mut side_attackers = target_attackers & position.color_bb(side_to_move);
        let (pinned_pieces, pinner_squares) = pins_by_color[side_to_move.idx()];
        if (pinner_squares & exchange_occupancy).any() {
            side_attackers &= !pinned_pieces;
        }
        if side_attackers.is_empty() {
            break;
        }
        // Each recapture flips which side benefits from the final exchange.
        exchange_parity ^= 1;

        let pawn_attackers = side_attackers & position.piece_bb(PieceType::Pawn);
        let knight_attackers = side_attackers & position.piece_bb(PieceType::Knight);
        let bishop_attackers = side_attackers & position.piece_bb(PieceType::Bishop);
        let rook_attackers = side_attackers & position.piece_bb(PieceType::Rook);
        let queen_attackers = side_attackers & position.piece_bb(PieceType::Queen);

        if pawn_attackers.any() {
            swap_score = SEE_VALUE[PieceType::Pawn.idx()] - swap_score;
            if swap_score < exchange_parity {
                break;
            }
            exchange_occupancy ^= pawn_attackers.lsb().bb();
            target_attackers |=
                bishop_attacks(target_square, exchange_occupancy) & diagonal_sliders;
        } else if knight_attackers.any() {
            swap_score = SEE_VALUE[PieceType::Knight.idx()] - swap_score;
            if swap_score < exchange_parity {
                break;
            }
            exchange_occupancy ^= knight_attackers.lsb().bb();
        } else if bishop_attackers.any() {
            swap_score = SEE_VALUE[PieceType::Bishop.idx()] - swap_score;
            if swap_score < exchange_parity {
                break;
            }
            exchange_occupancy ^= bishop_attackers.lsb().bb();
            target_attackers |=
                bishop_attacks(target_square, exchange_occupancy) & diagonal_sliders;
        } else if rook_attackers.any() {
            swap_score = SEE_VALUE[PieceType::Rook.idx()] - swap_score;
            if swap_score < exchange_parity {
                break;
            }
            exchange_occupancy ^= rook_attackers.lsb().bb();
            target_attackers |= rook_attacks(target_square, exchange_occupancy) & straight_sliders;
        } else if queen_attackers.any() {
            swap_score = SEE_VALUE[PieceType::Queen.idx()] - swap_score;
            if swap_score < exchange_parity {
                break;
            }
            exchange_occupancy ^= queen_attackers.lsb().bb();
            target_attackers |= (bishop_attacks(target_square, exchange_occupancy)
                & diagonal_sliders)
                | (rook_attacks(target_square, exchange_occupancy) & straight_sliders);
        } else {
            let opponent_attackers_remain =
                (target_attackers & !position.color_bb(side_to_move)).any();
            return if opponent_attackers_remain {
                (exchange_parity ^ 1) != 0
            } else {
                exchange_parity != 0
            };
        }
    }

    exchange_parity != 0
}
