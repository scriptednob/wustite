//! Universal Chess Interface (UCI) front end.
//!
//! [`run`] reads commands from stdin and writes protocol responses to stdout.
//! The `wustite` binary calls it when started without a subcommand.
//!
//! Search runs on a worker thread so the input loop can process `stop` and
//! `ponderhit` while a search is active. Move-ordering history returns to the
//! input loop when the worker finishes, preserving useful ordering across moves.
//!
//! # Examples
//!
//! ```text
//! > uci
//! < id name Wustite <version>
//! < id author Taheem
//! < uciok
//! > isready
//! < readyok
//! > position startpos moves e2e4 e7e5
//! > go movetime 1000
//! < info depth 1 seldepth 1 score cp 25 nodes 30 nps ... pv g1f3
//! < ...
//! < bestmove g1f3 ponder b8c6
//! > quit
//! ```

use std::io::{self, BufRead};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::JoinHandle;
use std::time::Instant;

use crate::bench;
use crate::board::Position;
use crate::eval::{bare_king_eval, evaluate};
use crate::movegen::parse_move;
use crate::nnue;
use crate::perft::divide;
use crate::search::{Heuristics, Params, SharedState, think};
use crate::time::{GoParams, build_limits};
use crate::tt::TranspositionTable;

/// Search worker stack size (needed for the searcher's large fixed-size ply arrays).
const WORKER_STACK_BYTES: usize = 64 * 1024 * 1024;
/// Default transposition table size in MiB.
const DEFAULT_HASH_MB: usize = 16;
/// Upper bound for the `Hash` option in MiB.
const MAX_HASH_MB: usize = 65_536;
/// Upper bound for the `Threads` option.
const MAX_THREADS: usize = 256;

struct Engine {
    position: Position,
    game_history: Vec<u64>,
    transposition_table: Arc<TranspositionTable>,
    shared_state: Arc<SharedState>,
    heuristics: Vec<Box<Heuristics>>,
    thread_count: usize,
    move_overhead_ms: u64,
    params: Params,
    search_worker: Option<JoinHandle<Vec<Box<Heuristics>>>>,
    infinite_search: bool,
    search_started_at: Instant,
}

impl Engine {
    fn new() -> Engine {
        let position = Position::startpos();
        Engine {
            game_history: vec![position.hash()],
            position,
            transposition_table: Arc::new(TranspositionTable::new(DEFAULT_HASH_MB)),
            shared_state: Arc::new(SharedState::new()),
            heuristics: vec![Heuristics::new()],
            thread_count: 1,
            move_overhead_ms: 30,
            params: Params::default(),
            search_worker: None,
            infinite_search: false,
            search_started_at: Instant::now(),
        }
    }

    /// Wait for the search worker to exit and reclaim its heuristics (recreating them if it panicked).
    fn join_worker(&mut self) {
        if let Some(handle) = self.search_worker.take() {
            match handle.join() {
                Ok(heuristics) => self.heuristics = heuristics,
                Err(_) => self.heuristics = vec![Heuristics::new()],
            }
        }
    }

    /// Signal the active search to stop, clear pondering, and join the worker.
    fn stop_search(&mut self) {
        self.shared_state.stop.store(true, Ordering::Relaxed);
        self.shared_state.pondering.store(false, Ordering::Relaxed);
        self.join_worker();
    }

    /// Credit elapsed ponder time into `ponder_offset_ms` and hand control to the normal clock.
    fn ponder_hit(&mut self) {
        if self.shared_state.pondering.load(Ordering::Relaxed) {
            let offset = self.search_started_at.elapsed().as_millis() as u64;
            self.shared_state
                .ponder_offset_ms
                .store(offset, Ordering::Relaxed);
            self.shared_state.pondering.store(false, Ordering::Relaxed);
        }
    }

    /// Dispatch one UCI input line; returns `false` on `quit`.
    fn handle(&mut self, line: &str) -> bool {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some((&command, rest)) = tokens.split_first() else {
            return true;
        };
        match command {
            "uci" => self.uci(),
            "isready" => println!("readyok"),
            "ucinewgame" => {
                self.stop_search();
                self.transposition_table.clear();
                for heur in &mut self.heuristics {
                    heur.clear();
                }
                self.position = Position::startpos();
                self.game_history = vec![self.position.hash()];
            }
            "position" => {
                self.join_worker();
                self.position(rest);
            }
            "go" => self.go(rest),
            "stop" => {
                self.shared_state.stop.store(true, Ordering::Relaxed);
                self.shared_state.pondering.store(false, Ordering::Relaxed);
            }
            "ponderhit" => self.ponder_hit(),
            "setoption" => self.setoption(rest),
            "d" => println!("{}", self.position),
            "eval" => println!("static eval {}", self.static_eval()),
            "bench" => {
                let depth = rest.first().and_then(|d| d.parse().ok()).unwrap_or(10);
                let report = bench::run(depth, self.params, true);
                println!(
                    "{} nodes {} nps",
                    report.nodes,
                    (report.nodes as f64 / report.seconds.max(1e-9)) as u64
                );
            }
            "quit" => {
                self.stop_search();
                return false;
            }
            _ => {}
        }
        true
    }

    fn static_eval(&self) -> i32 {
        if let Some(score) = bare_king_eval(&self.position) {
            return score;
        }
        if self.params.nnue {
            if let Some(net) = nnue::current() {
                let mut acc = nnue::Accumulator::default();
                nnue::refresh(&net, &mut acc, &self.position);
                return nnue::evaluate(&net, &acc, self.position.side_to_move());
            }
        }
        evaluate(&self.position)
    }

    fn uci(&self) {
        println!("id name Wustite {}", env!("CARGO_PKG_VERSION"));
        println!("id author Taheem");
        println!("option name Hash type spin default {DEFAULT_HASH_MB} min 1 max {MAX_HASH_MB}");
        println!("option name Threads type spin default 1 min 1 max {MAX_THREADS}");
        println!("option name Move Overhead type spin default 30 min 0 max 5000");
        println!("option name Ponder type check default false");
        println!(
            "option name UseNNUE type check default {}",
            self.params.nnue
        );
        println!("option name EvalFile type string default <internal>");
        println!("option name Clear Hash type button");
        #[cfg(feature = "syzygy")]
        {
            println!("option name SyzygyPath type string default <empty>");
        }
        if cfg!(feature = "tune") {
            for line in tune_options(&self.params) {
                println!("{line}");
            }
        }
        println!("uciok");
    }

    /// Parse `position startpos|fen ... [moves ...]` and record position hashes for repetition checks.
    fn position(&mut self, tokens: &[&str]) {
        let (mut position, moves_start_index) = match tokens.first() {
            Some(&"startpos") => (Position::startpos(), 1),
            Some(&"fen") => {
                let end = tokens
                    .iter()
                    .position(|&t| t == "moves")
                    .unwrap_or(tokens.len());
                match Position::from_fen(&tokens[1..end].join(" ")) {
                    Ok(position) => (position, end),
                    Err(error) => {
                        println!("info string {error}");
                        return;
                    }
                }
            }
            _ => return,
        };

        let mut move_history = vec![position.hash()];
        if tokens.get(moves_start_index) == Some(&"moves") {
            for uci_move in &tokens[moves_start_index + 1..] {
                match parse_move(&position, uci_move) {
                    Some(chess_move) => {
                        position = position.make_move(chess_move);
                        move_history.push(position.hash());
                    }
                    None => {
                        println!("info string illegal move {uci_move}");
                        break;
                    }
                }
            }
        }
        self.position = position;
        self.game_history = move_history;
    }

    fn go(&mut self, tokens: &[&str]) {
        self.join_worker();
        let go_params = GoParams::parse(tokens);

        if let Some(perft_depth) = go_params.perft {
            let started_at = Instant::now();
            let rows = divide(&self.position, perft_depth);
            let mut total_nodes = 0u64;
            for (chess_move, node_count) in &rows {
                println!("{chess_move}: {node_count}");
                total_nodes += node_count;
            }
            let elapsed_ms = started_at.elapsed().as_millis().max(1) as u64;
            println!("\nNodes searched: {total_nodes}");
            println!("info string perft {perft_depth} time {elapsed_ms} ms");
            return;
        }

        self.shared_state.stop.store(false, Ordering::Relaxed);
        self.shared_state.nodes.store(0, Ordering::Relaxed);
        self.shared_state
            .ponder_offset_ms
            .store(0, Ordering::Relaxed);
        self.shared_state
            .pondering
            .store(go_params.ponder, Ordering::Relaxed);
        self.transposition_table.new_search();

        self.search_started_at = Instant::now();
        let limits = build_limits(
            &go_params,
            self.position.side_to_move(),
            self.move_overhead_ms,
            self.search_started_at,
        );
        self.infinite_search = limits.infinite || go_params.ponder;

        let mut thread_heuristics = std::mem::take(&mut self.heuristics);
        thread_heuristics.resize_with(self.thread_count, Heuristics::new);
        thread_heuristics.truncate(self.thread_count);

        let root_position = self.position;
        let game_history = self.game_history.clone();
        let transposition_table = Arc::clone(&self.transposition_table);
        let shared_state = Arc::clone(&self.shared_state);
        let params = self.params;

        let spawned = std::thread::Builder::new()
            .stack_size(WORKER_STACK_BYTES)
            .spawn(move || {
                let mut thread_heuristics = thread_heuristics;
                let result = think(
                    &root_position,
                    &game_history,
                    &limits,
                    &transposition_table,
                    &shared_state,
                    params,
                    &mut thread_heuristics,
                    true,
                );
                if result.best_move.is_none() {
                    println!("bestmove 0000");
                } else if result.ponder_move.is_none() {
                    println!("bestmove {}", result.best_move);
                } else {
                    println!(
                        "bestmove {} ponder {}",
                        result.best_move, result.ponder_move
                    );
                }
                thread_heuristics
            });

        match spawned {
            Ok(handle) => self.search_worker = Some(handle),
            Err(error) => {
                println!("info string could not start search thread: {error}");
                self.heuristics = vec![Heuristics::new()];
            }
        }
    }

    /// Apply standard UCI options directly, forwarding unknown integer options to [`Params::set`].
    fn setoption(&mut self, tokens: &[&str]) {
        let value_index = tokens
            .iter()
            .position(|&token| token.eq_ignore_ascii_case("value"));
        let name_end_index = value_index.unwrap_or(tokens.len());
        let name_start_index = usize::from(
            tokens
                .first()
                .is_some_and(|token| token.eq_ignore_ascii_case("name")),
        );
        let option_name = tokens[name_start_index.min(name_end_index)..name_end_index]
            .join(" ")
            .to_ascii_lowercase();
        let option_value = value_index
            .map(|index| tokens[index + 1..].join(" "))
            .unwrap_or_default();

        match option_name.as_str() {
            "hash" => {
                if let Ok(megabytes) = option_value.parse::<usize>() {
                    self.stop_search();
                    self.transposition_table =
                        Arc::new(TranspositionTable::new(megabytes.clamp(1, MAX_HASH_MB)));
                }
            }
            "threads" => {
                if let Ok(thread_count) = option_value.parse::<usize>() {
                    self.thread_count = thread_count.clamp(1, MAX_THREADS);
                }
            }
            "move overhead" => {
                if let Ok(overhead_ms) = option_value.parse::<u64>() {
                    self.move_overhead_ms = overhead_ms.min(5000);
                }
            }
            "ponder" => {}
            "usennue" => {
                let enabled = matches!(option_value.to_ascii_lowercase().as_str(), "true" | "1");
                self.stop_search();
                self.params.nnue = enabled;
                self.transposition_table.clear();
            }
            "evalfile" => {
                self.stop_search();
                let result = if option_value.is_empty() || option_value == "<internal>" {
                    nnue::load_embedded()
                } else {
                    nnue::load_file(&option_value)
                };
                match result {
                    Ok(()) => self.transposition_table.clear(),
                    Err(error) => println!("info string could not load network: {error}"),
                }
            }
            "syzygypath" => {
                self.stop_search();
                #[cfg(feature = "syzygy")]
                {
                    if !crate::syzygy::set_path(&option_value) {
                        println!("info string could not read Syzygy path {option_value}");
                    }
                }
                #[cfg(not(feature = "syzygy"))]
                {
                    println!("info string built without syzygy");
                }
            }
            "clear hash" => {
                self.stop_search();
                self.transposition_table.clear();
            }
            option_name => {
                let compact: String = option_name
                    .chars()
                    .filter(|character| !character.is_whitespace())
                    .collect();
                if let Ok(number) = option_value.parse::<i32>() {
                    self.params.set(&compact, number);
                }
            }
        }
    }
}

/// Run the UCI stdin/stdout loop until `quit` or EOF.
///
/// ```no_run
/// wustite::uci::run();
/// ```
pub fn run() {
    let mut engine = Engine::new();
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else {
            break;
        };
        if !engine.handle(&line) {
            return;
        }
    }
    if engine.infinite_search {
        engine.shared_state.stop.store(true, Ordering::Relaxed);
        engine
            .shared_state
            .pondering
            .store(false, Ordering::Relaxed);
    }
    engine.join_worker();
}

fn tune_options(p: &Params) -> Vec<String> {
    let flags = [
        ("aspiration", p.aspiration),
        ("lmr", p.lmr),
        ("nmp", p.nmp),
        ("rfp", p.rfp),
        ("razoring", p.razoring),
        ("futility", p.futility),
        ("lmp", p.lmp),
        ("seepruning", p.see_pruning),
        ("iir", p.iir),
        ("capturehistory", p.capture_history),
        ("conthistory", p.cont_history),
        ("singular", p.singular),
        ("probcut", p.probcut),
        ("tteval", p.tt_eval),
        ("correctionhistory", p.correction_history),
        ("histlmr", p.hist_lmr),
        ("histpruning", p.hist_pruning),
    ];
    let numbers = [
        ("histprunemargin", p.hist_prune_margin),
        ("rfpmargin", p.rfp_margin),
        ("razormargin", p.razor_margin),
        ("futilitybase", p.futility_base),
        ("futilityslope", p.futility_slope),
        ("nmpbase", p.nmp_base),
        ("nmpverifydepth", p.nmp_verify_depth),
        ("seecapturemargin", p.see_capture_margin),
        ("seequietmargin", p.see_quiet_margin),
        ("aspirationdelta", p.aspiration_delta),
        ("probcutmargin", p.probcut_margin),
        ("singulardepth", p.singular_depth),
    ];
    let spin = |name: &str, value: i32, max: i32| {
        format!("option name {name} type spin default {value} min 0 max {max}")
    };
    flags
        .iter()
        .map(|&(name, on)| spin(name, i32::from(on), 1))
        .chain(
            numbers
                .iter()
                .map(|&(name, value)| spin(name, value, 100_000)),
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tune_option_is_accepted() {
        let lines = tune_options(&Params::default());
        assert_eq!(lines.len(), 29);
        for line in lines {
            let name = line.split_whitespace().nth(2).unwrap();
            assert!(Params::default().set(name, 1), "{name}");
        }
    }
}
