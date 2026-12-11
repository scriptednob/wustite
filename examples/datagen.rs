//! Self-play training data generator for Wustite's NNUE network.
//!
//! Generates self-play games with fixed-node searches after 8 or 9 random
//! opening plies. Openings with a search score above 450 centipawns in
//! magnitude are skipped. Games are adjudicated when one side holds at least
//! 1500 centipawns for 4 consecutive plies. Only quiet, non-check positions
//! with scores below 3000 centipawns in magnitude are saved.
//!
//! Output is appended as `fen;score;wdl` lines, where `score` is the search
//! score from the side to move's perspective and `wdl` is `0` (loss), `1`
//! (draw), or `2` (win) from that same perspective.
//!
//! Example:
//! ```text
//! cargo run --release --example datagen -- \
//!     --out data.txt --threads 4 --positions 2000000 --nodes 8000 --net nets/wustite.nnue
//! ```
//!
//! Without `--net`, games are played and labeled using the classical PeSTO eval.

use std::env;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use wustite::movegen::legal_moves;
use wustite::search::{Heuristics, Params, SearchLimits, SharedState, think};
use wustite::tt::TranspositionTable;
use wustite::{Color, Position};

const RANDOM_PLIES: [usize; 2] = [8, 9];
const OPENING_LIMIT: i32 = 450;
const SCORE_LIMIT: i32 = 3000;
const ADJUDICATE_SCORE: i32 = 1500;
const ADJUDICATE_PLIES: u32 = 4;
const MAX_GAME_PLIES: usize = 300;
const WDL_LOSS: u8 = 0;
const WDL_DRAW: u8 = 1;
const WDL_WIN: u8 = 2;

/// Deterministic XorShift64* stream for varying opening moves by worker seed.
struct OpeningRng(u64);

impl OpeningRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn index_below(&mut self, upper_bound: usize) -> usize {
        (self.next_u64() % upper_bound as u64) as usize
    }
}

struct Settings {
    output_path: String,
    threads: usize,
    target_positions: u64,
    nodes_per_search: u64,
    seed: u64,
    params: Params,
}

/// Keeps a position's score perspective until the game's result is known.
struct TrainingRecord {
    fen: String,
    score: i32,
    side_to_move: Color,
}

/// Per-thread self-play state (private TT and heuristics).
struct Worker {
    tt: TranspositionTable,
    heuristics: Vec<Box<Heuristics>>,
    nodes_per_search: u64,
    params: Params,
}

impl Worker {
    /// Search the position and return a score from the side-to-move perspective.
    fn search_position(&mut self, pos: &Position, position_hashes: &[u64]) -> (wustite::Move, i32) {
        self.tt.new_search();
        let shared = SharedState::new();
        let mut limits = SearchLimits::depth_only(64);
        limits.nodes = self.nodes_per_search;
        let result = think(
            pos,
            position_hashes,
            &limits,
            &self.tt,
            &shared,
            self.params,
            &mut self.heuristics,
            false,
        );
        (result.best_move, result.score)
    }

    /// Returns `None` for a terminal or overly lopsided random opening.
    /// Saved labels use each position's side-to-move perspective.
    fn play_game(&mut self, rng: &mut OpeningRng) -> Option<Vec<(TrainingRecord, u8)>> {
        self.tt.clear();
        for heur in &mut self.heuristics {
            heur.clear();
        }

        let mut pos = Position::startpos();
        let mut position_hashes = vec![pos.hash()];
        let plies = RANDOM_PLIES[rng.index_below(RANDOM_PLIES.len())];
        for _ in 0..plies {
            let moves = legal_moves(&pos);
            if moves.is_empty() {
                return None;
            }
            pos = pos.make_move(moves[rng.index_below(moves.len())]);
            position_hashes.push(pos.hash());
        }
        if legal_moves(&pos).is_empty() {
            return None;
        }
        let (_, opening_score) = self.search_position(&pos, &position_hashes);
        if opening_score.abs() > OPENING_LIMIT {
            return None;
        }

        let mut records: Vec<TrainingRecord> = Vec::new();
        let mut winning_streak = 0u32;
        let mut streak_side = Color::White;
        let outcome: u8;

        loop {
            let ply = position_hashes.len() - 1;
            let repetition_count = position_hashes
                .iter()
                .filter(|&&hash| hash == pos.hash())
                .count();
            if pos.halfmove_clock() >= 100
                || repetition_count >= 3
                || pos.insufficient_material()
                || ply >= MAX_GAME_PLIES
            {
                outcome = WDL_DRAW;
                break;
            }

            let (best, score) = self.search_position(&pos, &position_hashes);
            if best.is_none() {
                outcome = if pos.in_check() {
                    if pos.side_to_move() == Color::White {
                        WDL_LOSS
                    } else {
                        WDL_WIN
                    }
                } else {
                    WDL_DRAW
                };
                break;
            }

            let side_to_move = pos.side_to_move();
            let white_score = if side_to_move == Color::White {
                score
            } else {
                -score
            };
            if white_score.abs() >= ADJUDICATE_SCORE {
                let leader = if white_score > 0 {
                    Color::White
                } else {
                    Color::Black
                };
                if winning_streak > 0 && leader == streak_side {
                    winning_streak += 1;
                } else {
                    winning_streak = 1;
                    streak_side = leader;
                }
                if winning_streak >= ADJUDICATE_PLIES {
                    outcome = if leader == Color::White {
                        WDL_WIN
                    } else {
                        WDL_LOSS
                    };
                    break;
                }
            } else {
                winning_streak = 0;
            }

            if !pos.in_check()
                && !best.is_capture()
                && !best.is_promotion()
                && score.abs() < SCORE_LIMIT
            {
                records.push(TrainingRecord {
                    fen: pos.to_fen(),
                    score,
                    side_to_move,
                });
            }

            pos = pos.make_move(best);
            position_hashes.push(pos.hash());
        }

        Some(
            records
                .into_iter()
                .map(|record| {
                    let wdl = match (outcome, record.side_to_move) {
                        (WDL_DRAW, _) => WDL_DRAW,
                        (WDL_WIN, Color::White) | (WDL_LOSS, Color::Black) => WDL_WIN,
                        _ => WDL_LOSS,
                    };
                    (record, wdl)
                })
                .collect(),
        )
    }
}

fn parse_settings() -> Result<Settings, String> {
    let mut settings = Settings {
        output_path: String::from("data.txt"),
        threads: 1,
        target_positions: 1_000_000,
        nodes_per_search: 6000,
        seed: 1,
        params: Params {
            nnue: false,
            ..Params::default()
        },
    };
    let mut args = env::args().skip(1);
    while let Some(option) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {option}"))?;
        match option.as_str() {
            "--out" => settings.output_path = value,
            "--threads" => settings.threads = value.parse().map_err(|_| "bad --threads")?,
            "--positions" => {
                settings.target_positions = value.parse().map_err(|_| "bad --positions")?
            }
            "--nodes" => settings.nodes_per_search = value.parse().map_err(|_| "bad --nodes")?,
            "--seed" => settings.seed = value.parse().map_err(|_| "bad --seed")?,
            "--net" => {
                wustite::nnue::load_file(&value).map_err(|error| format!("bad --net: {error}"))?;
                settings.params.nnue = true;
            }
            _ => return Err(format!("unknown option {option}")),
        }
    }
    settings.threads = settings.threads.max(1);
    Ok(settings)
}

fn count_existing_positions(path: &str) -> std::io::Result<u64> {
    let file = File::open(path)?;
    BufReader::new(file)
        .lines()
        .try_fold(0_u64, |count, line| line.map(|_| count + 1))
}

fn main() -> ExitCode {
    let settings = match parse_settings() {
        Ok(settings) => settings,
        Err(message) => {
            eprintln!("{message}");
            eprintln!(
                "usage: datagen [--out FILE] [--threads N] [--positions N] [--nodes N] [--seed N] [--net FILE]"
            );
            return ExitCode::from(2);
        }
    };

    let file = match OpenOptions::new()
        .create(true)
        .append(true)
        .open(&settings.output_path)
    {
        Ok(file) => file,
        Err(error) => {
            eprintln!("cannot open {}: {error}", settings.output_path);
            return ExitCode::from(2);
        }
    };
    let writer = Arc::new(Mutex::new(BufWriter::new(file)));
    let existing_count = match count_existing_positions(&settings.output_path) {
        Ok(count) => count,
        Err(error) => {
            eprintln!("cannot read {}: {error}", settings.output_path);
            return ExitCode::from(2);
        }
    };
    eprintln!("resuming from {existing_count} positions");
    let position_count = Arc::new(AtomicU64::new(existing_count));
    let games_played = Arc::new(AtomicU64::new(0));
    let write_failed = Arc::new(AtomicBool::new(false));
    let start = Instant::now();

    std::thread::scope(|scope| {
        for worker_index in 0..settings.threads {
            let writer = Arc::clone(&writer);
            let position_count = Arc::clone(&position_count);
            let games_played = Arc::clone(&games_played);
            let write_failed = Arc::clone(&write_failed);
            let settings = &settings;
            scope.spawn(move || {
                let mut rng =
                    OpeningRng::new(settings.seed.wrapping_add(worker_index as u64 * 7919 + 1));
                let mut worker = Worker {
                    tt: TranspositionTable::new(16),
                    heuristics: vec![Heuristics::new()],
                    nodes_per_search: settings.nodes_per_search,
                    params: settings.params,
                };
                while !write_failed.load(Ordering::Relaxed)
                    && position_count.load(Ordering::Relaxed) < settings.target_positions
                {
                    let Some(records) = worker.play_game(&mut rng) else {
                        continue;
                    };
                    if records.is_empty() {
                        continue;
                    }
                    let mut text = String::new();
                    for (record, wdl) in &records {
                        text.push_str(&format!("{};{};{}\n", record.fen, record.score, wdl));
                    }
                    match writer.lock() {
                        Ok(mut out) => {
                            if let Err(error) =
                                out.write_all(text.as_bytes()).and_then(|()| out.flush())
                            {
                                eprintln!("write error: {error}");
                                write_failed.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                        Err(_) => {
                            eprintln!("output lock poisoned");
                            write_failed.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                    position_count.fetch_add(records.len() as u64, Ordering::Relaxed);
                    games_played.fetch_add(1, Ordering::Relaxed);
                }
            });
        }

        let position_count = Arc::clone(&position_count);
        let games_played = Arc::clone(&games_played);
        let write_failed = Arc::clone(&write_failed);
        let target = settings.target_positions;
        scope.spawn(move || {
            let mut ticks = 0u32;
            while !write_failed.load(Ordering::Relaxed)
                && position_count.load(Ordering::Relaxed) < target
            {
                std::thread::sleep(Duration::from_secs(1));
                ticks += 1;
                if ticks % 60 != 0 {
                    continue;
                }
                let positions = position_count.load(Ordering::Relaxed);
                let elapsed_seconds = start.elapsed().as_secs_f64().max(1.0);
                eprintln!(
                    "{} positions, {} games, {:.0} positions/s",
                    positions,
                    games_played.load(Ordering::Relaxed),
                    positions as f64 / elapsed_seconds
                );
            }
        });
    });

    match writer.lock() {
        Ok(mut out) => {
            if let Err(error) = out.flush() {
                eprintln!("flush error: {error}");
                write_failed.store(true, Ordering::Relaxed);
            }
        }
        Err(_) => {
            eprintln!("output lock poisoned");
            write_failed.store(true, Ordering::Relaxed);
        }
    }
    eprintln!(
        "done: {} positions in {:.0}s",
        position_count.load(Ordering::Relaxed),
        start.elapsed().as_secs_f64()
    );
    if write_failed.load(Ordering::Relaxed) {
        ExitCode::from(2)
    } else {
        ExitCode::SUCCESS
    }
}
