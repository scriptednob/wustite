//! Board consistency, staged movegen parity, hashing, and FEN validation tests.
//!
//! Walks 3-ply move trees across the perft suite and random positions, verifying
//! `Position::is_consistent`, king safety, and `GEN_TACTICAL + GEN_QUIET == GEN_ALL`.
//! Run with `cargo test --test invariants`.

use wustite::movegen::{GEN_ALL, GEN_QUIET, GEN_TACTICAL, MoveList, generate, parse_move};
use wustite::perft::SUITE;
use wustite::{Move, Position};

const RANDOM_POSITIONS: &str = include_str!("data/random_positions.txt");

fn test_fens() -> Vec<&'static str> {
    let mut positions: Vec<&'static str> = SUITE.iter().map(|case| case.fen).collect();
    positions.extend(
        RANDOM_POSITIONS
            .lines()
            .take(120)
            .filter_map(|line| line.split(';').next()),
    );
    positions
}

fn check_move_tree(position: &Position, remaining_plies: u32) {
    assert!(
        position.is_consistent(),
        "inconsistent position {}",
        position.to_fen()
    );

    let mut all = MoveList::new();
    let mut tactical = MoveList::new();
    let mut quiet = MoveList::new();
    generate::<GEN_ALL>(position, &mut all);
    generate::<GEN_TACTICAL>(position, &mut tactical);
    generate::<GEN_QUIET>(position, &mut quiet);

    let mut staged_moves: Vec<Move> = tactical.iter().chain(quiet.iter()).copied().collect();
    let mut all_moves: Vec<Move> = all.iter().copied().collect();
    staged_moves.sort_by_key(|chess_move| chess_move.raw());
    all_moves.sort_by_key(|chess_move| chess_move.raw());
    assert_eq!(
        staged_moves,
        all_moves,
        "staged generation differs from full generation in {}",
        position.to_fen()
    );

    for &chess_move in all.iter() {
        let child_position = position.make_move(chess_move);
        let side_to_move = position.side_to_move();
        assert!(
            !child_position.attacked_by(
                child_position.king_square(side_to_move),
                !side_to_move,
                child_position.occupied()
            ),
            "{chess_move} leaves the king in check in {}",
            position.to_fen()
        );
        if remaining_plies > 1 {
            check_move_tree(&child_position, remaining_plies - 1);
        } else {
            assert!(
                child_position.is_consistent(),
                "{chess_move} corrupts the position {}",
                position.to_fen()
            );
        }
    }
}

#[test]
fn move_trees_stay_consistent() {
    for fen in test_fens() {
        let position = Position::from_fen(fen).expect("fen");
        check_move_tree(&position, 3);
    }
}

#[test]
fn fen_round_trip_preserves_position() {
    for fen in test_fens() {
        let position = Position::from_fen(fen).expect("fen");
        let round_trip = Position::from_fen(&position.to_fen()).expect("regenerated fen");
        assert_eq!(position, round_trip, "{fen}");
        assert_eq!(position.hash(), round_trip.hash());
    }
    assert_eq!(
        Position::startpos().to_fen(),
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    );
}

#[test]
fn transpositions_share_a_hash() {
    let start_position = Position::startpos();
    let play_line = |position: &Position, moves: &[&str]| {
        let mut current_position = *position;
        for uci_move in moves {
            let chess_move = parse_move(&current_position, uci_move)
                .unwrap_or_else(|| panic!("illegal {uci_move}"));
            current_position = current_position.make_move(chess_move);
        }
        current_position
    };
    let first_order = play_line(&start_position, &["g1f3", "g8f6", "b1c3", "b8c6"]);
    let second_order = play_line(&start_position, &["b1c3", "b8c6", "g1f3", "g8f6"]);
    assert_eq!(first_order.hash(), second_order.hash());
    assert_eq!(first_order.hash(), first_order.compute_hash());
    assert_ne!(first_order.hash(), start_position.hash());
}

#[test]
fn null_move_updates_hash_and_side() {
    let position = Position::startpos();
    let after_null = position.make_null_move();
    assert_eq!(after_null.side_to_move(), !position.side_to_move());
    assert_eq!(after_null.hash(), after_null.compute_hash());
    assert_eq!(after_null.make_null_move().hash(), position.hash());
}

#[test]
fn rejects_malformed_fens() {
    let bad = [
        "",
        "8/8/8/8/8/8/8/8 w - - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
        "rnbqkbnr/pppppppp/9/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "p3k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - e5 0 1",
        "4k3/8/8/8/8/8/4q3/4K3 b - - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - x 1",
    ];
    for fen in bad {
        assert!(Position::from_fen(fen).is_err(), "accepted {fen:?}");
    }
}

#[test]
fn accepts_lenient_but_sound_fens() {
    let good = [
        "4k3/8/8/8/8/8/8/4K2R b K - 0 1",
        "4k2r/8/8/8/8/8/8/4K3 w k",
        "4k3/8/8/8/8/8/8/4K3 w",
    ];
    for fen in good {
        assert!(Position::from_fen(fen).is_ok(), "rejected {fen:?}");
    }
}
