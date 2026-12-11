//! Perft integration tests against the standard suite and python-chess fixtures.
//!
//! Debug builds cap node counts at 1M so `cargo test` stays snappy; release
//! builds run the full 200M-node suite.
//!
//! Random fixture lines contain a FEN followed by semicolon-separated perft
//! counts for successive depths. Run with `cargo test --test perft`.

use wustite::Position;
use wustite::perft::{SUITE, perft};

const RANDOM_POSITIONS: &str = include_str!("data/random_positions.txt");

fn suite_node_limit() -> u64 {
    if cfg!(debug_assertions) {
        1_000_000
    } else {
        200_000_000
    }
}

#[test]
fn standard_suite() {
    for case in SUITE {
        let position = Position::from_fen(case.fen).expect("suite FEN must parse");
        for &(depth_in_plies, expected_nodes) in case.results {
            if expected_nodes > suite_node_limit() {
                continue;
            }
            assert_eq!(
                perft(&position, depth_in_plies),
                expected_nodes,
                "{} at depth {depth_in_plies}",
                case.name
            );
        }
    }
}

#[test]
fn random_positions_match_python_chess() {
    let mut position_count = 0;
    for fixture_line in RANDOM_POSITIONS.lines() {
        let mut columns = fixture_line.split(';');
        let fen = columns.next().expect("fen column");
        let expected_counts: Vec<u64> = columns
            .map(|node_count| node_count.parse().expect("node count"))
            .collect();
        let position = Position::from_fen(fen).unwrap_or_else(|error| panic!("{fen}: {error}"));
        for (depth_index, &expected_nodes) in expected_counts.iter().enumerate() {
            let depth_in_plies = depth_index as u32 + 1;
            assert_eq!(
                perft(&position, depth_in_plies),
                expected_nodes,
                "{fen} at depth {depth_in_plies}"
            );
        }
        position_count += 1;
    }
    assert!(
        position_count >= 400,
        "fixture shrank to {position_count} positions"
    );
}
