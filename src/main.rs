//! Entry point for the `wustite` executable.
//!
//! Starts the UCI loop when launched with no arguments, or dispatches to one of
//! the CLI subcommands (`bench`, `perft`, `divide`, `suite`).
//!
//! # Examples
//!
//! ```text
//! cargo run --release -- perft 5
//! cargo run --release -- suite 3
//! ```

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use wustite::Position;
use wustite::bench;
use wustite::perft::{SUITE, divide, perft};
use wustite::search::Params;
use wustite::uci;

fn usage() -> ExitCode {
    eprintln!("usage:");
    eprintln!("  wustite                       start the UCI engine");
    eprintln!("  wustite bench [depth]         fixed-depth search benchmark");
    eprintln!("  wustite perft <depth> [fen]");
    eprintln!("  wustite divide <depth> [fen]");
    eprintln!("  wustite suite [max-depth]");
    ExitCode::from(2)
}

fn run_bench(args: &[String]) -> ExitCode {
    let requested_depth = args
        .first()
        .and_then(|value| value.parse().ok())
        .unwrap_or(12);
    let benchmark = bench::run(requested_depth, Params::default(), true);
    println!();
    println!("nodes {}", benchmark.nodes);
    println!("time {:.3}s", benchmark.seconds);
    println!(
        "nps {}",
        nodes_per_second(benchmark.nodes, benchmark.seconds)
    );
    ExitCode::SUCCESS
}

fn position_from_args(args: &[String]) -> Result<Position, String> {
    if args.is_empty() {
        Ok(Position::startpos())
    } else {
        Position::from_fen(&args.join(" ")).map_err(|e| e.to_string())
    }
}

fn nodes_per_second(node_count: u64, elapsed_seconds: f64) -> u64 {
    if elapsed_seconds > 0.0 {
        (node_count as f64 / elapsed_seconds) as u64
    } else {
        0
    }
}

fn run_perft(args: &[String], show_move_counts: bool) -> ExitCode {
    let Some(perft_depth) = args.first().and_then(|value| value.parse::<u32>().ok()) else {
        return usage();
    };
    let position = match position_from_args(&args[1..]) {
        Ok(position) => position,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };

    let started_at = Instant::now();
    let total_nodes = if show_move_counts {
        let rows = divide(&position, perft_depth);
        for (chess_move, node_count) in &rows {
            println!("{chess_move}: {node_count}");
        }
        rows.iter().map(|(_, node_count)| node_count).sum()
    } else {
        perft(&position, perft_depth)
    };
    let elapsed_seconds = started_at.elapsed().as_secs_f64();

    println!();
    println!("nodes {total_nodes}");
    println!("time {:.3}s", elapsed_seconds);
    println!("nps {}", nodes_per_second(total_nodes, elapsed_seconds));
    ExitCode::SUCCESS
}

fn run_suite(args: &[String]) -> ExitCode {
    let maximum_depth = args
        .first()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(5);
    let mut failure_count = 0;
    let mut total_nodes = 0u64;
    let started_at = Instant::now();

    for case in SUITE {
        let position = match Position::from_fen(case.fen) {
            Ok(position) => position,
            Err(error) => {
                eprintln!("{}: {error}", case.name);
                failure_count += 1;
                continue;
            }
        };
        for &(depth_in_plies, expected_nodes) in case.results {
            if depth_in_plies > maximum_depth {
                continue;
            }
            let actual_nodes = perft(&position, depth_in_plies);
            total_nodes += actual_nodes;
            let verdict = if actual_nodes == expected_nodes {
                "ok"
            } else {
                "FAIL"
            };
            if actual_nodes != expected_nodes {
                failure_count += 1;
            }
            println!(
                "{:<22} depth {} {:>12} (expected {:>12}) {}",
                case.name, depth_in_plies, actual_nodes, expected_nodes, verdict
            );
        }
    }

    let elapsed_seconds = started_at.elapsed().as_secs_f64();
    println!();
    println!(
        "{total_nodes} nodes in {elapsed_seconds:.2}s, {} nps",
        nodes_per_second(total_nodes, elapsed_seconds)
    );
    if failure_count == 0 {
        println!("all perft checks passed");
        ExitCode::SUCCESS
    } else {
        println!("{failure_count} perft checks failed");
        ExitCode::FAILURE
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("perft") => run_perft(&args[1..], false),
        Some("divide") => run_perft(&args[1..], true),
        Some("suite") => run_suite(&args[1..]),
        Some("bench") => run_bench(&args[1..]),
        None => {
            uci::run();
            ExitCode::SUCCESS
        }
        _ => usage(),
    }
}
