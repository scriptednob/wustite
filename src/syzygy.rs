//! Syzygy endgame tablebase probing (WDL and DTZ), enabled by the `syzygy` feature.
//!
//! Tables are loaded from `.rtbw` (WDL) and `.rtbz` (DTZ) files and shared by all
//! search threads. Probes use side-to-move results; search scores apply DTZ in
//! plies and remain below mate scores. Castling rights, en passant, unsupported
//! material, or ambiguous WDL prevent a WDL answer. Search scoring also needs
//! DTZ data, so missing distance data falls back to the normal evaluator.
//!
//! The loaded tables live in a process-wide slot, so `setoption name SyzygyPath`
//! replaces them for every search thread at once. Call [`set_path`] to configure
//! the folder, [`root_probe`] at the search root, and [`tb_score`] inside search.
//!
//! # Examples
//!
//! ```
//! use wustite::{Position, syzygy};
//!
//! assert!(syzygy::set_path(""));
//! assert_eq!(syzygy::tb_score(&Position::startpos()), None);
//! ```

use std::path::Path;
use std::sync::{Arc, RwLock};

use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess};
use shakmaty_syzygy::Tablebase;

use crate::Position;

/// The active tablebases, or `None` when no path has been set.
///
/// Stored behind an [`RwLock`] so every search thread can read it while
/// `setoption` replaces it.
static TABLES: RwLock<Option<Arc<Syzygy>>> = RwLock::new(None);

/// A set of loaded Syzygy win/draw/loss tables.
///
/// Built with [`Syzygy::load`] and queried with [`Syzygy::probe`]. Most callers
/// should use the module-level [`set_path`] and [`probe_active`] instead, which
/// manage the shared slot for them.
pub struct Syzygy {
    /// The syzygy table collection, indexed by material signature.
    tables: Tablebase<Chess>,
}

impl Syzygy {
    /// Load `.rtbw` and `.rtbz` tablebase files from `path`.
    ///
    /// Returns `None` if the directory cannot be read. An empty directory loads
    /// successfully but covers no positions.
    pub fn load(path: &Path) -> Option<Syzygy> {
        let mut tables = Tablebase::new();
        tables.add_directory(path).ok()?;
        Some(Syzygy { tables })
    }

    fn to_chess(&self, pos: &Position) -> Option<Chess> {
        if pos.castling() != 0 || pos.ep_square().is_some() {
            return None;
        }
        if pos.occupied().count() as usize > self.tables.max_pieces() {
            return None;
        }
        let fen = pos.to_fen();
        Fen::from_ascii(fen.as_bytes())
            .ok()?
            .into_position(CastlingMode::Standard)
            .ok()
    }

    fn probe_wdl_chess(&self, chess: &Chess) -> Option<i32> {
        let wdl_result = self.tables.probe_wdl(chess).ok()?.unambiguous()?;
        Some(wdl_result.signum())
    }

    /// Probe the win/draw/loss result for `pos`.
    ///
    /// Returns `Some(1)` for a win, `Some(0)` for a draw and `Some(-1)` for a loss,
    /// all from the side to move's point of view. Returns `None` when the tables
    /// can't give a certain answer for this position.
    ///
    /// The probe is skipped when the position has castling rights or an en passant
    /// square, because the tables don't encode either. It is also skipped when the
    /// position has more pieces than the loaded tables cover, and when the result is
    /// ambiguous.
    pub fn probe(&self, pos: &Position) -> Option<i32> {
        let chess_position = self.to_chess(pos)?;
        self.probe_wdl_chess(&chess_position)
    }
}

/// Replace the active tablebases, or disable them when `path` is empty.
///
/// Returns `false` when the directory can't be read (or the shared slot lock is
/// poisoned), leaving any previously loaded tables in place. A readable empty
/// directory succeeds but provides no coverage.
pub fn set_path(path: &str) -> bool {
    let new_tables = if path.is_empty() {
        None
    } else {
        match Syzygy::load(Path::new(path)) {
            Some(syzygy) => Some(Arc::new(syzygy)),
            None => return false,
        }
    };
    TABLES.write().map(|mut slot| *slot = new_tables).is_ok()
}

/// Probe the currently loaded tables for `pos`.
///
/// Returns `None` if no tables are loaded, the lock is poisoned, or the position
/// is not covered with an unambiguous result.
#[allow(dead_code)]
pub fn probe_active(pos: &Position) -> Option<i32> {
    let active_tables = TABLES.read().ok()?;
    active_tables.as_ref()?.probe(pos)
}

/// Score for the tablebase result of `pos`, in centipawns from the side to move's
/// point of view. Returns `None` when the tables can't answer.
///
/// A draw scores `0`. A win or loss scores `TB_WIN` minus the distance to zero in
/// plies, so a faster win scores higher and the search prefers it. The distance
/// comes from the `.rtbz` files, so if they are missing the probe returns `None`
/// and the search falls back to the network.
///
/// The piece count is checked before the probe, so positions with too many pieces
/// return straight away.
pub fn tb_score(pos: &Position) -> Option<i32> {
    let active_tables = TABLES.read().ok()?;
    let tablebase = active_tables.as_ref()?;
    let chess_position = tablebase.to_chess(pos)?;
    let wdl_result = tablebase.probe_wdl_chess(&chess_position)?;
    if wdl_result == 0 {
        return Some(0);
    }
    let distance_plies = tablebase
        .tables
        .probe_dtz(&chess_position)
        .ok()?
        .ignore_rounding()
        .0
        .abs()
        .min(1000);
    Some(wdl_result * (TB_WIN - distance_plies))
}

/// Find a winning tablebase move and return it with score [`TB_WIN`].
///
/// Returns `None` for draws and losses, unsupported positions, or unavailable
/// WDL or best-move data.
pub fn root_probe(pos: &Position) -> Option<(crate::Move, i32)> {
    let active_tables = TABLES.read().ok()?;
    let tablebase = active_tables.as_ref()?;
    let chess_position = tablebase.to_chess(pos)?;
    if tablebase.probe_wdl_chess(&chess_position)? <= 0 {
        return None;
    }
    let (best_tablebase_move, _) = tablebase.tables.best_move(&chess_position).ok()??;
    let uci_move = best_tablebase_move
        .to_uci(CastlingMode::Standard)
        .to_string();
    let chess_move = crate::movegen::parse_move(pos, &uci_move)?;
    Some((chess_move, TB_WIN))
}

/// Centipawn score for a tablebase win. Chosen below `MATE_IN_MAX` so a tablebase
/// result is never reported as a mate in N.
pub const TB_WIN: i32 = 20_000;
