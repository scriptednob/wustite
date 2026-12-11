//! Incrementally updated NNUE evaluation (`(768 -> 128) x 2 -> 1`, SCReLU).
//!
//! Uses a compact two-perspective architecture trained with `examples/datagen.rs`
//! and `examples/train.rs`.
//!
//! # Architecture and incremental updates
//!
//! Each perspective has 768 binary inputs: `(enemy * 6 + piece_type) * 64 + sq`,
//! with squares flipped vertically (`sq ^ 56`) for black so both views share
//! one feature-transformer matrix. At inference time the side-to-move's
//! accumulator multiplies the first 128 output weights ("us") and the opponent's
//! multiplies the second 128 ("them"), using squared clipped ReLU
//! (`clamp(x, 0, QA)^2`).
//!
//! Because the first layer is just a sum of active feature columns plus bias,
//! [`update`] doesn't recompute it from scratch on every move—it copies the
//! parent [`Accumulator`] and adds/subtracts the 2 to 5 features that changed.
//!
//! # Quantization and SIMD
//!
//! All inference runs in integer arithmetic (`QA = 255`, `QB = 64`,
//! `SCALE = 400`). Output weights are capped at `+-127` ([`OUTPUT_LIMIT`]) so
//! `255 * 127 = 32385` fits in an `i16` without overflowing 16-bit SIMD lanes;
//! [`Network::from_bytes`] rejects files that exceed this bound.
//!
//! Kernels dispatch to AVX-512BW (compile-time on Rust 1.89+), AVX2 (runtime
//! check on x86-64), or portable scalar code. Check [`simd_description`] to see
//! which path is active.
//!
//! # File format (`WNNU` v1, little-endian, 197,396 bytes)
//!
//! | Offset | Size | Content |
//! | --- | --- | --- |
//! | 0 | 4 | magic `"WNNU"` ([`MAGIC`]) |
//! | 4 | 4 | version `u32` ([`VERSION`]) |
//! | 8 | 4 | inputs `u32` (768) |
//! | 12 | 4 | hidden size `u32` (128) |
//! | 16 | `2 * 768 * 128` | feature-transformer weights (`i16`, column-major by feature) |
//! | next | `2 * 128` | feature-transformer bias (`i16`) |
//! | next | `2 * 256` | output weights (`i16`, "us" then "them") |
//! | last | 4 | output bias (`i32`) |
//!
//! The default net (`nets/wustite.nnue`) is compiled into the binary and loaded
//! lazily into a process-wide slot replaceable with [`load_file`].
//!
//! # Examples
//!
//! ```
//! use wustite::{nnue, Position};
//!
//! let net = nnue::current().expect("the embedded network is valid");
//! let pos = Position::startpos();
//! let mut acc = nnue::Accumulator::default();
//! nnue::refresh(&net, &mut acc, &pos);
//! let score = nnue::evaluate(&net, &acc, pos.side_to_move());
//! assert!(score.abs() < 300);
//! ```
//!
//! Incremental updates match a full refresh bit-for-bit:
//!
//! ```
//! use wustite::{nnue, Position};
//! use wustite::movegen::parse_move;
//!
//! let net = nnue::current().unwrap();
//! let pos = Position::startpos();
//! let mut parent = nnue::Accumulator::default();
//! nnue::refresh(&net, &mut parent, &pos);
//!
//! let mv = parse_move(&pos, "e2e4").unwrap();
//! let child = pos.make_move(mv);
//!
//! let mut incremental = nnue::Accumulator::default();
//! nnue::update(&net, &parent, &mut incremental, &pos, mv);
//!
//! let mut fresh = nnue::Accumulator::default();
//! nnue::refresh(&net, &mut fresh, &child);
//! assert_eq!(incremental.v, fresh.v);
//! ```

use std::fmt;
use std::sync::{Arc, OnceLock, RwLock};

use crate::board::Position;
use crate::types::{Color, Move, Piece, PieceType, Square, flag};

/// Binary input features per perspective (`2 * 6 * 64`).
pub const INPUTS: usize = 768;
/// Hidden units per perspective.
pub const HIDDEN: usize = 128;
/// Quantization scale for feature-transformer activations (`0..=QA`).
pub const QA: i32 = 255;
/// Quantization scale for output layer weights.
pub const QB: i32 = 64;
/// Centipawn scale factor applied at the output.
pub const SCALE: i32 = 400;
/// Max allowed `|output_weight|` so 16-bit SIMD `clamp(a, 0, 255) * w` never overflows.
pub const OUTPUT_LIMIT: i16 = 127;
/// Four-byte file header magic (`WNNU`).
pub const MAGIC: [u8; 4] = *b"WNNU";
/// Supported `WNNU` format version.
pub const VERSION: u32 = 1;
/// Header size in bytes (magic, version, inputs, hidden).
pub const HEADER_BYTES: usize = 16;
/// Exact byte length of a valid v1 network file (197,396 bytes).
pub const FILE_BYTES: usize = HEADER_BYTES + 2 * (INPUTS * HIDDEN + HIDDEN + 2 * HIDDEN) + 4;

/// Built-in network embedded from `nets/wustite.nnue`.
static DEFAULT_NET: &[u8] = include_bytes!("../nets/wustite.nnue");

/// Error returned when loading or validating a `.nnue` network fails.
///
/// ```
/// use wustite::nnue::{LoadError, Network};
///
/// assert!(matches!(Network::from_bytes(&[0u8; 4]), Err(LoadError::Size { .. })));
/// assert!(matches!(Network::from_bytes(&[0u8; 16]), Err(LoadError::Magic)));
/// ```
#[derive(Debug)]
pub enum LoadError {
    /// Input length didn't match [`FILE_BYTES`].
    Size {
        /// Expected byte length ([`FILE_BYTES`]).
        expected: usize,
        /// Actual byte length read.
        found: usize,
    },
    /// Missing `WNNU` magic bytes.
    Magic,
    /// Unsupported format version.
    Version(u32),
    /// Network dimensions don't match `768x128`.
    Shape {
        /// Input count from the file header.
        inputs: u32,
        /// Hidden layer width from the file header.
        hidden: u32,
    },
    /// An output weight exceeded `+-OUTPUT_LIMIT`.
    OutputRange,
    /// Filesystem read error (message includes the path).
    Io(String),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Size { expected, found } => {
                write!(f, "network file has {found} bytes, expected {expected}")
            }
            LoadError::Magic => write!(f, "not a Wustite network file"),
            LoadError::Version(v) => write!(f, "unsupported network version {v}"),
            LoadError::Shape { inputs, hidden } => write!(
                f,
                "network shape {inputs}x{hidden} does not match this build ({INPUTS}x{HIDDEN})"
            ),
            LoadError::OutputRange => write!(f, "output weight outside the supported range"),
            LoadError::Io(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for LoadError {}

/// Immutable, quantized NNUE weights shared between search threads via `Arc`.
pub struct Network {
    ft_weights: Box<[i16]>,
    ft_bias: [i16; HIDDEN],
    out_weights: [i16; 2 * HIDDEN],
    out_bias: i32,
}

/// 64-byte aligned hidden-layer accumulators for both perspectives (`0` = white, `1` = black).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Accumulator {
    /// Hidden unit sums indexed as `v[perspective.idx()][unit]`.
    pub v: [[i16; HIDDEN]; 2],
}

impl Default for Accumulator {
    fn default() -> Accumulator {
        Accumulator {
            v: [[0; HIDDEN]; 2],
        }
    }
}

fn read_i16(bytes: &[u8], offset: usize) -> i16 {
    i16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

/// Pack quantized weights into the little-endian `WNNU` v1 format.
///
/// The slices must contain `INPUTS * HIDDEN`, `HIDDEN`, and `2 * HIDDEN`
/// values, respectively. This function writes the supplied values as-is;
/// [`Network::from_bytes`] performs format and output-weight validation.
pub fn serialize(
    ft_weights: &[i16],
    ft_bias: &[i16],
    out_weights: &[i16],
    out_bias: i32,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(FILE_BYTES);
    bytes.extend_from_slice(&MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(&(INPUTS as u32).to_le_bytes());
    bytes.extend_from_slice(&(HIDDEN as u32).to_le_bytes());
    for &w in ft_weights.iter().chain(ft_bias).chain(out_weights) {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes.extend_from_slice(&out_bias.to_le_bytes());
    bytes
}

impl Network {
    /// Parse and validate a `WNNU` v1 byte buffer into a [`Network`].
    ///
    /// # Errors
    ///
    /// Returns [`LoadError`] if the byte length, magic, version, dimensions, or
    /// output-weight range does not match this build's format.
    pub fn from_bytes(bytes: &[u8]) -> Result<Network, LoadError> {
        if bytes.len() < HEADER_BYTES {
            return Err(LoadError::Size {
                expected: FILE_BYTES,
                found: bytes.len(),
            });
        }
        if bytes[0..4] != MAGIC {
            return Err(LoadError::Magic);
        }
        let version = read_u32(bytes, 4);
        if version != VERSION {
            return Err(LoadError::Version(version));
        }
        let inputs = read_u32(bytes, 8);
        let hidden = read_u32(bytes, 12);
        if inputs as usize != INPUTS || hidden as usize != HIDDEN {
            return Err(LoadError::Shape { inputs, hidden });
        }
        if bytes.len() != FILE_BYTES {
            return Err(LoadError::Size {
                expected: FILE_BYTES,
                found: bytes.len(),
            });
        }

        let mut offset = HEADER_BYTES;
        let mut ft_weights = vec![0i16; INPUTS * HIDDEN].into_boxed_slice();
        for w in ft_weights.iter_mut() {
            *w = read_i16(bytes, offset);
            offset += 2;
        }
        let mut ft_bias = [0i16; HIDDEN];
        for b in ft_bias.iter_mut() {
            *b = read_i16(bytes, offset);
            offset += 2;
        }
        let mut out_weights = [0i16; 2 * HIDDEN];
        for w in out_weights.iter_mut() {
            *w = read_i16(bytes, offset);
            offset += 2;
            if w.abs() > OUTPUT_LIMIT {
                return Err(LoadError::OutputRange);
            }
        }
        let out_bias = read_u32(bytes, offset) as i32;

        Ok(Network {
            ft_weights,
            ft_bias,
            out_weights,
            out_bias,
        })
    }

    /// Serialize this network back into `WNNU` v1 bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        serialize(
            &self.ft_weights,
            &self.ft_bias,
            &self.out_weights,
            self.out_bias,
        )
    }

    #[inline(always)]
    fn column(&self, feature: usize) -> &[i16] {
        &self.ft_weights[feature * HIDDEN..(feature + 1) * HIDDEN]
    }
}

/// Map `(perspective, piece, square)` to an input index in `0..768`.
///
/// Mirrors ranks (`sq ^ 56`) and swaps own/enemy when `perspective == Black` so
/// one set of weights covers both sides.
///
/// ```
/// use wustite::nnue::{feature_index, INPUTS};
/// use wustite::{Color, Piece, Square};
///
/// let white_view = feature_index(Color::White, Piece::WhitePawn, Square::E2);
/// let black_view = feature_index(Color::Black, Piece::BlackPawn, Square::E7);
/// assert_eq!(white_view, black_view);
/// assert!(white_view < INPUTS);
/// ```
#[inline(always)]
pub fn feature_index(perspective: Color, piece: Piece, square: Square) -> usize {
    let is_opponent_piece = usize::from(piece.color() != perspective);
    let perspective_square = square.idx() ^ (56 * perspective.idx());
    (is_opponent_piece * 6 + piece.piece_type().idx()) * 64 + perspective_square
}

/// Recompute both perspective accumulators from `pos`.
///
/// Use this when starting a search or when no matching parent accumulator is
/// available; [`update`] is cheaper when extending a known legal move.
pub fn refresh(net: &Network, acc: &mut Accumulator, pos: &Position) {
    for perspective in Color::ALL {
        let perspective_accumulator = &mut acc.v[perspective.idx()];
        *perspective_accumulator = net.ft_bias;
        for square in pos.occupied() {
            if let Some(piece) = pos.piece_on(square) {
                simd::add_assign(
                    perspective_accumulator,
                    net.column(feature_index(perspective, piece, square)),
                );
            }
        }
    }
}

/// Scalar implementation of [`refresh`], useful for checking SIMD parity.
pub fn scalar_refresh(net: &Network, acc: &mut Accumulator, pos: &Position) {
    for perspective in Color::ALL {
        let perspective_accumulator = &mut acc.v[perspective.idx()];
        *perspective_accumulator = net.ft_bias;
        for square in pos.occupied() {
            if let Some(piece) = pos.piece_on(square) {
                simd::scalar::add_assign(
                    perspective_accumulator,
                    net.column(feature_index(perspective, piece, square)),
                );
            }
        }
    }
}

/// Derive the child accumulator for legal move `chess_move` played on `pos`.
///
/// `parent_accumulator` must be the accumulator produced for `pos` by [`refresh`] or a prior
/// [`update`] using the same network. The move must be legal in `pos`.
pub fn update(
    net: &Network,
    parent_accumulator: &Accumulator,
    child_accumulator: &mut Accumulator,
    pos: &Position,
    chess_move: Move,
) {
    let side_to_move = pos.side_to_move();
    let from_square = chess_move.from_sq();
    let to_square = chess_move.to_sq();
    let Some(moving_piece) = pos.piece_on(from_square) else {
        *child_accumulator = *parent_accumulator;
        return;
    };

    // Fixed buffers cover the moved piece, an optional capture, and a castling rook without heap work.
    let mut removed_features = [(moving_piece, from_square); 3];
    let mut removed_count = 1;
    let mut added_features = [(moving_piece, to_square); 2];
    let mut added_count = 1;

    if let Some(promoted_type) = chess_move.promotion_piece() {
        added_features[0] = (Piece::new(side_to_move, promoted_type), to_square);
    }
    if chess_move.is_capture() {
        let captured_square = if chess_move.is_en_passant() {
            to_square.offset(if side_to_move == Color::White { -8 } else { 8 })
        } else {
            to_square
        };
        if let Some(captured_piece) = pos.piece_on(captured_square) {
            removed_features[removed_count] = (captured_piece, captured_square);
            removed_count += 1;
        }
    }
    if chess_move.flags() == flag::KING_CASTLE {
        let rook = Piece::new(side_to_move, PieceType::Rook);
        removed_features[removed_count] = (rook, to_square.offset(1));
        removed_count += 1;
        added_features[added_count] = (rook, to_square.offset(-1));
        added_count += 1;
    } else if chess_move.flags() == flag::QUEEN_CASTLE {
        let rook = Piece::new(side_to_move, PieceType::Rook);
        removed_features[removed_count] = (rook, to_square.offset(-2));
        removed_count += 1;
        added_features[added_count] = (rook, to_square.offset(1));
        added_count += 1;
    }

    for perspective in Color::ALL {
        let index = perspective.idx();
        let accumulator = &mut child_accumulator.v[index];
        *accumulator = parent_accumulator.v[index];
        for &(piece, square) in &added_features[..added_count] {
            simd::add_assign(
                accumulator,
                net.column(feature_index(perspective, piece, square)),
            );
        }
        for &(piece, square) in &removed_features[..removed_count] {
            simd::sub_assign(
                accumulator,
                net.column(feature_index(perspective, piece, square)),
            );
        }
    }
}

#[inline(always)]
fn finish(net: &Network, sum: i64) -> i32 {
    let hidden = sum / QA as i64 + net.out_bias as i64;
    (hidden * SCALE as i64 / (QA * QB) as i64) as i32
}

/// Score from `side_to_move`'s perspective in centipawns.
///
/// `acc` must contain current accumulators for the position being evaluated,
/// produced by [`refresh`] or [`update`] with `net`.
pub fn evaluate(net: &Network, acc: &Accumulator, side_to_move: Color) -> i32 {
    let side_to_move_accumulator = &acc.v[side_to_move.idx()];
    let opponent_accumulator = &acc.v[side_to_move.flip().idx()];
    let sum = simd::screlu_dot(side_to_move_accumulator, &net.out_weights[..HIDDEN]) as i64
        + simd::screlu_dot(opponent_accumulator, &net.out_weights[HIDDEN..]) as i64;
    finish(net, sum)
}

/// Scalar implementation of [`evaluate`], useful for checking SIMD parity.
pub fn scalar_evaluate(net: &Network, acc: &Accumulator, side_to_move: Color) -> i32 {
    let side_to_move_accumulator = &acc.v[side_to_move.idx()];
    let opponent_accumulator = &acc.v[side_to_move.flip().idx()];
    let sum = simd::scalar::screlu_dot(side_to_move_accumulator, &net.out_weights[..HIDDEN]) as i64
        + simd::scalar::screlu_dot(opponent_accumulator, &net.out_weights[HIDDEN..]) as i64;
    finish(net, sum)
}

fn slot() -> &'static RwLock<Option<Arc<Network>>> {
    static SLOT: OnceLock<RwLock<Option<Arc<Network>>>> = OnceLock::new();
    SLOT.get_or_init(|| RwLock::new(Network::from_bytes(DEFAULT_NET).ok().map(Arc::new)))
}

/// Clone a handle to the active network, if available.
///
/// The built-in network is initialized lazily on the first call. Returns
/// `None` if loading it failed or the global lock was poisoned.
pub fn current() -> Option<Arc<Network>> {
    slot().read().ok().and_then(|guard| guard.clone())
}

/// Replace the active network for future searches.
///
/// Searches that already cloned the previous `Arc` continue using that network.
/// Pass `None` to disable NNUE. If the global lock is poisoned, the replacement
/// is skipped.
pub fn set_current(net: Option<Arc<Network>>) {
    if let Ok(mut guard) = slot().write() {
        *guard = net;
    }
}

/// Restore the built-in network embedded in the binary.
///
/// # Errors
///
/// Returns [`LoadError`] if the embedded bytes fail network validation.
pub fn load_embedded() -> Result<(), LoadError> {
    let net = Network::from_bytes(DEFAULT_NET)?;
    set_current(Some(Arc::new(net)));
    Ok(())
}

/// Load a `.nnue` file and make it active only after validation succeeds.
///
/// # Errors
///
/// Returns [`LoadError::Io`] if reading `path` fails, or another [`LoadError`]
/// if the file is not a supported network. The active network is unchanged on
/// failure.
pub fn load_file(path: &str) -> Result<(), LoadError> {
    let bytes = std::fs::read(path).map_err(|e| LoadError::Io(format!("{path}: {e}")))?;
    let net = Network::from_bytes(&bytes)?;
    set_current(Some(Arc::new(net)));
    Ok(())
}

/// Active kernel name: `"avx512"`, `"avx2"`, or `"scalar"`.
pub fn simd_description() -> &'static str {
    simd::description()
}

mod simd {
    //! Scalar reference and x86 kernels for accumulator updates and SCReLU scoring.
    //! The public wrappers select only implementations supported by the current CPU.

    use super::{HIDDEN, QA};

    pub mod scalar {
        use super::{HIDDEN, QA};

        pub fn add_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
            for (d, c) in dst.iter_mut().zip(col) {
                // Match SIMD's wrapping arithmetic in each 16-bit lane.
                *d = d.wrapping_add(*c);
            }
        }

        #[cfg_attr(target_feature = "avx512bw", allow(dead_code))]
        pub fn sub_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
            for (d, c) in dst.iter_mut().zip(col) {
                // Keep scalar and SIMD accumulator updates bit-identical.
                *d = d.wrapping_sub(*c);
            }
        }

        pub fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16]) -> i32 {
            let mut sum = 0i32;
            for (a, w) in acc.iter().zip(weights) {
                let x = (*a).clamp(0, QA as i16) as i32;
                sum += x * *w as i32 * x;
            }
            sum
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
    mod avx2 {
        use super::{HIDDEN, QA};
        use std::arch::x86_64::*;

        /// # Safety
        ///
        /// The CPU must support AVX2, and `col` must contain `HIDDEN` elements.
        #[target_feature(enable = "avx2")]
        pub unsafe fn add_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
            debug_assert_eq!(col.len(), HIDDEN);
            unsafe {
                let mut i = 0;
                while i < HIDDEN {
                    let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
                    let c = _mm256_loadu_si256(col.as_ptr().add(i) as *const __m256i);
                    _mm256_storeu_si256(
                        dst.as_mut_ptr().add(i) as *mut __m256i,
                        _mm256_add_epi16(d, c),
                    );
                    i += 16;
                }
            }
        }

        /// # Safety
        ///
        /// The CPU must support AVX2, and `col` must contain `HIDDEN` elements.
        #[target_feature(enable = "avx2")]
        pub unsafe fn sub_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
            debug_assert_eq!(col.len(), HIDDEN);
            unsafe {
                let mut i = 0;
                while i < HIDDEN {
                    let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
                    let c = _mm256_loadu_si256(col.as_ptr().add(i) as *const __m256i);
                    _mm256_storeu_si256(
                        dst.as_mut_ptr().add(i) as *mut __m256i,
                        _mm256_sub_epi16(d, c),
                    );
                    i += 16;
                }
            }
        }

        /// # Safety
        ///
        /// The CPU must support AVX2, and `weights` must contain `HIDDEN` elements.
        #[target_feature(enable = "avx2")]
        pub unsafe fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16]) -> i32 {
            debug_assert_eq!(weights.len(), HIDDEN);
            unsafe {
                let zero = _mm256_setzero_si256();
                let limit = _mm256_set1_epi16(QA as i16);
                let mut sum = _mm256_setzero_si256();
                let mut i = 0;
                while i < HIDDEN {
                    let x = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
                    let x = _mm256_min_epi16(_mm256_max_epi16(x, zero), limit);
                    let w = _mm256_loadu_si256(weights.as_ptr().add(i) as *const __m256i);
                    let t = _mm256_mullo_epi16(x, w);
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(t, x));
                    i += 16;
                }
                let mut lanes = [0i32; 8];
                _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, sum);
                lanes.iter().sum()
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[allow(clippy::incompatible_msrv)]
    mod avx512 {
        use super::{HIDDEN, QA};
        use std::arch::x86_64::*;

        /// # Safety
        ///
        /// The CPU must support AVX-512F and AVX-512BW, and `col` must contain
        /// `HIDDEN` elements.
        #[target_feature(enable = "avx512f,avx512bw")]
        pub unsafe fn add_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
            debug_assert_eq!(col.len(), HIDDEN);
            unsafe {
                let mut i = 0;
                while i < HIDDEN {
                    let d = _mm512_loadu_si512(dst.as_ptr().add(i) as *const _);
                    let c = _mm512_loadu_si512(col.as_ptr().add(i) as *const _);
                    _mm512_storeu_si512(dst.as_mut_ptr().add(i) as *mut _, _mm512_add_epi16(d, c));
                    i += 32;
                }
            }
        }

        /// # Safety
        ///
        /// The CPU must support AVX-512F and AVX-512BW, and `col` must contain
        /// `HIDDEN` elements.
        #[target_feature(enable = "avx512f,avx512bw")]
        pub unsafe fn sub_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
            debug_assert_eq!(col.len(), HIDDEN);
            unsafe {
                let mut i = 0;
                while i < HIDDEN {
                    let d = _mm512_loadu_si512(dst.as_ptr().add(i) as *const _);
                    let c = _mm512_loadu_si512(col.as_ptr().add(i) as *const _);
                    _mm512_storeu_si512(dst.as_mut_ptr().add(i) as *mut _, _mm512_sub_epi16(d, c));
                    i += 32;
                }
            }
        }

        /// # Safety
        ///
        /// The CPU must support AVX-512F and AVX-512BW, and `weights` must
        /// contain `HIDDEN` elements.
        #[target_feature(enable = "avx512f,avx512bw")]
        pub unsafe fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16]) -> i32 {
            debug_assert_eq!(weights.len(), HIDDEN);
            unsafe {
                let zero = _mm512_setzero_si512();
                let limit = _mm512_set1_epi16(QA as i16);
                let mut sum = _mm512_setzero_si512();
                let mut i = 0;
                while i < HIDDEN {
                    let x = _mm512_loadu_si512(acc.as_ptr().add(i) as *const _);
                    let x = _mm512_min_epi16(_mm512_max_epi16(x, zero), limit);
                    let w = _mm512_loadu_si512(weights.as_ptr().add(i) as *const _);
                    let t = _mm512_mullo_epi16(x, w);
                    sum = _mm512_add_epi32(sum, _mm512_madd_epi16(t, x));
                    i += 32;
                }
                _mm512_reduce_add_epi32(sum)
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    pub fn description() -> &'static str {
        "avx512"
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
    pub fn description() -> &'static str {
        if std::arch::is_x86_feature_detected!("avx2") {
            "avx2"
        } else {
            "scalar"
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub fn description() -> &'static str {
        "scalar"
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub fn add_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
        unsafe { avx512::add_assign(dst, col) }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub fn sub_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
        unsafe { avx512::sub_assign(dst, col) }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16]) -> i32 {
        unsafe { avx512::screlu_dot(acc, weights) }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
    #[inline(always)]
    pub fn add_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::add_assign(dst, col) }
        } else {
            scalar::add_assign(dst, col)
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
    #[inline(always)]
    pub fn sub_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::sub_assign(dst, col) }
        } else {
            scalar::sub_assign(dst, col)
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
    #[inline(always)]
    pub fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16]) -> i32 {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::screlu_dot(acc, weights) }
        } else {
            scalar::screlu_dot(acc, weights)
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub use self::scalar::{add_assign, screlu_dot, sub_assign};
}
