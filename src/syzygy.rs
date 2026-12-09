//! Syzygy endgame tablebase probing (WDL and DTZ), enabled by the `syzygy` feature.
//!
//! Tables are read from a directory of `.rtbw` (WDL) and `.rtbz` (DTZ) files and
//! shared by every search thread. Probing is skipped when the position has castling
//! rights, an en passant square, or more pieces than the loaded tables cover, and
//! when the WDL result is ambiguous because the 50-move rule could change the
//! outcome. In each of those cases the search falls back to the network.
//!
//! The loaded tables live in a process-wide slot, so `setoption name SyzygyPath`
//! replaces them for every search thread at once. Call [`set_path`] to configure
//! the folder, [`root_probe`] at the search root, and [`tb_score`] inside search.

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
    /// Load all `.rtbw` and `.rtbz` tablebase files in `path`.
    ///
    /// Returns `None` if the directory can't be read. An empty directory is not
    /// an error: the result simply covers no positions.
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
        let wdl = self.tables.probe_wdl(chess).ok()?.unambiguous()?;
        Some(wdl.signum())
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
        let chess = self.to_chess(pos)?;
        self.probe_wdl_chess(&chess)
    }
}

/// Load the tables in `path` for every search, or turn tablebases off when `path` is empty.
///
/// Returns `false` when the directory can't be read (or the shared slot lock is
/// poisoned), leaving any previously loaded tables in place.
pub fn set_path(path: &str) -> bool {
    let replacement = if path.is_empty() {
        None
    } else {
        match Syzygy::load(Path::new(path)) {
            Some(syzygy) => Some(Arc::new(syzygy)),
            None => return false,
        }
    };
    TABLES.write().map(|mut slot| *slot = replacement).is_ok()
}

/// Probe the currently loaded tables for `pos`.
///
/// Returns `None` when no tables are loaded, and otherwise forwards to
/// [`Syzygy::probe`].
#[allow(dead_code)]
pub fn probe_active(pos: &Position) -> Option<i32> {
    let slot = TABLES.read().ok()?;
    slot.as_ref()?.probe(pos)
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
    let slot = TABLES.read().ok()?;
    let syzygy = slot.as_ref()?;
    let parsed = syzygy.to_chess(pos)?;
    let wdl = syzygy.probe_wdl_chess(&parsed)?;
    if wdl == 0 {
        return Some(0);
    }
    let plies = syzygy
        .tables
        .probe_dtz(&parsed)
        .ok()?
        .ignore_rounding()
        .0
        .abs()
        .min(1000);
    Some(wdl * (TB_WIN - plies))
}

/// Pick the tablebase's best move for `pos`, if the tables cover it and the result is
/// a win. Returns the move and `TB_WIN`.
pub fn root_probe(pos: &Position) -> Option<(crate::Move, i32)> {
    let slot = TABLES.read().ok()?;
    let syzygy = slot.as_ref()?;
    let parsed = syzygy.to_chess(pos)?;
    if syzygy.probe_wdl_chess(&parsed)? <= 0 {
        return None;
    }
    let (best, _) = syzygy.tables.best_move(&parsed).ok()??;
    let mv = crate::movegen::parse_move(pos, &best.to_uci(CastlingMode::Standard).to_string())?;
    Some((mv, TB_WIN))
}

/// Centipawn score for a tablebase win. Chosen below `MATE_IN_MAX` so a tablebase
/// result is never reported as a mate in N.
pub const TB_WIN: i32 = 20_000;
