//! NNUE correctness tests: incremental vs. full refresh, SIMD vs. scalar parity,
//! perspective symmetry, feature bijection, and `WNNU` file validation.
//!
//! Random-position fixtures put the FEN before the first semicolon.
//!
//! Run with `cargo test --test nnue`.

use wustite::Position;
use wustite::movegen::legal_moves;
use wustite::nnue::{
    Accumulator, FILE_BYTES, HEADER_BYTES, HIDDEN, INPUTS, LoadError, MAGIC, Network, VERSION,
    evaluate, feature_index, refresh, scalar_evaluate, scalar_refresh, serialize, update,
};
use wustite::perft::SUITE;
use wustite::types::{Color, Piece};

const RANDOM_POSITIONS: &str = include_str!("data/random_positions.txt");

struct DeterministicRng(u64);

impl DeterministicRng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn range_inclusive(&mut self, low: i32, high: i32) -> i32 {
        low + (self.next_u64() % (high - low + 1) as u64) as i32
    }
}

fn network_from_seed(seed: u64) -> Network {
    let mut rng = DeterministicRng(seed | 1);
    let ft_weights: Vec<i16> = (0..INPUTS * HIDDEN)
        .map(|_| rng.range_inclusive(-45, 45) as i16)
        .collect();
    let ft_bias: Vec<i16> = (0..HIDDEN)
        .map(|_| rng.range_inclusive(-30, 60) as i16)
        .collect();
    let out_weights: Vec<i16> = (0..2 * HIDDEN)
        .map(|_| rng.range_inclusive(-127, 127) as i16)
        .collect();
    let bytes = serialize(
        &ft_weights,
        &ft_bias,
        &out_weights,
        rng.range_inclusive(-5000, 5000),
    );
    Network::from_bytes(&bytes).expect("valid network")
}

fn assert_accumulators_equal(actual: &Accumulator, expected: &Accumulator, context: &str) {
    assert_eq!(
        actual.v[0], expected.v[0],
        "white perspective differs: {context}"
    );
    assert_eq!(
        actual.v[1], expected.v[1],
        "black perspective differs: {context}"
    );
}

#[test]
fn every_move_updates_incrementally_like_a_refresh() {
    let net = network_from_seed(7);
    let mut test_fens: Vec<String> = SUITE.iter().map(|case| case.fen.to_string()).collect();
    test_fens.extend(
        RANDOM_POSITIONS
            .lines()
            .take(150)
            .filter_map(|line| line.split(';').next())
            .map(str::to_string),
    );
    test_fens.push("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1".to_string());
    test_fens.push("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1".to_string());
    test_fens.push("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3".to_string());
    test_fens.push("1n2k3/P7/8/8/8/8/p7/1N2K3 w - - 0 1".to_string());
    test_fens.push("1n2k3/P7/8/8/8/8/p7/1N2K3 b - - 0 1".to_string());

    let mut checked_moves = 0;
    for fen in &test_fens {
        let position = Position::from_fen(fen).expect("fen");
        let mut refreshed = Accumulator::default();
        refresh(&net, &mut refreshed, &position);
        let mut scalar_reference = Accumulator::default();
        scalar_refresh(&net, &mut scalar_reference, &position);
        assert_accumulators_equal(&refreshed, &scalar_reference, fen);

        for &chess_move in legal_moves(&position).iter() {
            let child_position = position.make_move(chess_move);
            let mut incremental = Accumulator::default();
            update(&net, &refreshed, &mut incremental, &position, chess_move);
            let mut full_refresh = Accumulator::default();
            scalar_refresh(&net, &mut full_refresh, &child_position);
            assert_accumulators_equal(
                &incremental,
                &full_refresh,
                &format!("{fen} move {chess_move}"),
            );
            checked_moves += 1;
        }
    }
    assert!(checked_moves > 2000, "only {checked_moves} moves checked");
}

#[test]
fn long_random_games_stay_in_sync() {
    let net = network_from_seed(11);
    let mut rng = DeterministicRng(0xABCDEF);
    for fen in RANDOM_POSITIONS
        .lines()
        .take(40)
        .filter_map(|line| line.split(';').next())
    {
        let mut position = Position::from_fen(fen).expect("fen");
        let mut accumulator = Accumulator::default();
        refresh(&net, &mut accumulator, &position);
        for _ in 0..60 {
            let available_moves = legal_moves(&position);
            if available_moves.is_empty() {
                break;
            }
            let chess_move =
                available_moves[(rng.next_u64() % available_moves.len() as u64) as usize];
            let mut child_accumulator = Accumulator::default();
            update(
                &net,
                &accumulator,
                &mut child_accumulator,
                &position,
                chess_move,
            );
            position = position.make_move(chess_move);
            accumulator = child_accumulator;
            let mut full_refresh = Accumulator::default();
            scalar_refresh(&net, &mut full_refresh, &position);
            assert_accumulators_equal(&accumulator, &full_refresh, fen);
        }
    }
}

#[test]
fn simd_and_scalar_evaluations_agree() {
    for seed in [3u64, 5, 9] {
        let net = network_from_seed(seed);
        for fen in RANDOM_POSITIONS
            .lines()
            .take(150)
            .filter_map(|line| line.split(';').next())
        {
            let position = Position::from_fen(fen).expect("fen");
            let mut accumulator = Accumulator::default();
            refresh(&net, &mut accumulator, &position);
            for side_to_move in Color::ALL {
                assert_eq!(
                    evaluate(&net, &accumulator, side_to_move),
                    scalar_evaluate(&net, &accumulator, side_to_move),
                    "{fen}"
                );
            }
        }
    }
}

#[test]
fn feature_indices_are_a_bijection_per_perspective() {
    for perspective in Color::ALL {
        let mut seen = vec![false; INPUTS];
        for piece in Piece::ALL {
            for square_index in 0..64 {
                let index =
                    feature_index(perspective, piece, wustite::Square::from_idx(square_index));
                assert!(index < INPUTS);
                assert!(!seen[index], "duplicate index {index}");
                seen[index] = true;
            }
        }
        assert!(seen.iter().all(|&was_seen| was_seen));
    }
}

#[test]
fn the_two_perspectives_mirror_each_other() {
    let net = network_from_seed(21);
    let fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
    let mirrored = "rnbqk2r/pppp1ppp/5n2/2b1p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R b KQkq - 4 4";
    let white_position = Position::from_fen(fen).expect("fen");
    let black_position = Position::from_fen(mirrored).expect("fen");
    let mut white_accumulator = Accumulator::default();
    let mut black_accumulator = Accumulator::default();
    refresh(&net, &mut white_accumulator, &white_position);
    refresh(&net, &mut black_accumulator, &black_position);
    assert_eq!(white_accumulator.v[0], black_accumulator.v[1]);
    assert_eq!(white_accumulator.v[1], black_accumulator.v[0]);
    assert_eq!(
        evaluate(&net, &white_accumulator, Color::White),
        evaluate(&net, &black_accumulator, Color::Black)
    );
}

#[test]
fn network_files_round_trip_and_reject_bad_input() {
    let net = network_from_seed(13);
    let bytes = net.to_bytes();
    assert_eq!(bytes.len(), FILE_BYTES);
    let round_trip = Network::from_bytes(&bytes).expect("round trip");
    assert_eq!(round_trip.to_bytes(), bytes);

    let mut invalid_magic = bytes.clone();
    invalid_magic[0] = b'X';
    assert!(matches!(
        Network::from_bytes(&invalid_magic),
        Err(LoadError::Magic)
    ));

    let mut invalid_version = bytes.clone();
    invalid_version[4] = 99;
    assert!(matches!(
        Network::from_bytes(&invalid_version),
        Err(LoadError::Version(99))
    ));

    let mut invalid_shape = bytes.clone();
    invalid_shape[12] = 7;
    assert!(matches!(
        Network::from_bytes(&invalid_shape),
        Err(LoadError::Shape { .. })
    ));

    assert!(matches!(
        Network::from_bytes(&bytes[..bytes.len() - 2]),
        Err(LoadError::Size { .. })
    ));
    assert!(matches!(
        Network::from_bytes(&bytes[..HEADER_BYTES - 1]),
        Err(LoadError::Size { .. })
    ));

    let mut out_of_range_weight = bytes.clone();
    let offset = FILE_BYTES - 4 - 2;
    out_of_range_weight[offset..offset + 2].copy_from_slice(&200i16.to_le_bytes());
    assert!(matches!(
        Network::from_bytes(&out_of_range_weight),
        Err(LoadError::OutputRange)
    ));
    assert_eq!(&bytes[0..4], &MAGIC);
    assert_eq!(
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        VERSION
    );
}
