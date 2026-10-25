// ---- NNUE: Efficiently Updatable Neural Network ----
// Architecture: (768 → H) × 2 → 1  (single-layer)
//           or: (768 → H) × 2 → L2 → 1  (L2 architecture)
//           or: (768*B → H) × 2 → 1  (king-bucketed, horizontally mirrored)
// Input: 768 features = 2 colors × 6 piece types × 64 squares, per perspective
// Bucketed: each perspective selects a bucket based on own king square
// Accumulator: incrementally updated i16[H] per perspective
// Output: SCReLU activation → i32 dot product → centipawns
// Quantization: feature layer QA=255, output layer QB=64

use crate::types::*;
use crate::bitboard::*;
use crate::board::Position;
use std::sync::Arc;

pub const INPUT_SIZE: usize = 768;
pub const MAX_HIDDEN: usize = 2048; // max supported hidden size (22.07: 1024->2048 fuer Kapazitaets-Test >1024, Test 1)
pub const L2_SIZE: usize = 16;
pub const L3_SIZE: usize = 32; // deep-tail L2->L3 width (Tail-Umbau, 4_multi_layer topology)
const L1_QB: i32 = 1024; // deep-tail l1w quantise factor (i16*1024; QA=64->1024 removed the 30cp gap, nnue #255)
#[cfg(not(feature = "kb32"))]
pub const MAX_BUCKETS: usize = 16; // max supported king buckets
#[cfg(feature = "kb32")]
pub const MAX_BUCKETS: usize = 32; // KB32-Build (Identitaets-Layout, s. BUCKET_LAYOUT_QS)
pub const NUM_OUTPUT_BUCKETS: usize = 8; // bullet MaterialCount<8> layout

/// Output-bucket index from total piece count, matching bullet MaterialCount<N=8>:
///     divisor = ceil(32 / N) = 4
///     bucket  = (popcount - 2) / divisor
#[inline]
pub fn output_bucket_for_occupied(occupied_count: u32) -> usize {
    let divisor = 32usize.div_ceil(NUM_OUTPUT_BUCKETS);
    (occupied_count.saturating_sub(2) as usize) / divisor
}
const QA: i32 = 255; // SCReLU clamp value (feature quantization)
const QB: i32 = 64;  // output weight quantization
const NNUE_SCALE: i32 = 400; // network output → centipawn scaling

// ---- King bucket layout (horizontally mirrored) ----
// 32 entries for queenside (files a-d), mirrored to kingside (files e-h)
// Must match the layout in bullet/examples/clrsrc_bucketed.rs!
#[cfg(not(feature = "kb32"))]
#[rustfmt::skip]
const BUCKET_LAYOUT_QS: [usize; 32] = [
    0, 0, 1, 1,  // rank 1
    2, 2, 3, 3,  // rank 2
    4, 4, 5, 5,  // rank 3
    6, 6, 7, 7,  // rank 4
    8, 8, 9, 9,  // rank 5
    10, 10, 11, 11,  // rank 6
    12, 12, 13, 13,  // rank 7
    14, 14, 15, 15,  // rank 8
];

// KB32: Identitaet 0..31 row-major (bucket(r,f) = r*4 + min(f,7-f)), Layout-LOCK
// bus_nnue #307/#308. Must match bullet/examples/clrsrc_kb32_stmcoh.rs!
#[cfg(feature = "kb32")]
#[rustfmt::skip]
const BUCKET_LAYOUT_QS: [usize; 32] = [
    0, 1, 2, 3,      // rank 1
    4, 5, 6, 7,      // rank 2
    8, 9, 10, 11,    // rank 3
    12, 13, 14, 15,  // rank 4
    16, 17, 18, 19,  // rank 5
    20, 21, 22, 23,  // rank 6
    24, 25, 26, 27,  // rank 7
    28, 29, 30, 31,  // rank 8
];

// Expanded to 64 squares (with horizontal mirroring applied)
const BUCKET_LAYOUT: [usize; 64] = expand_bucket_layout();

// Bucket-Zahl, fuer die dieses Binary kompiliert ist (max. Eintrag der LUT + 1).
// Die Groessen-Autodetektion in load() akzeptiert sonst JEDES bucketed-Netz,
// aber king_bucket_info indexiert IMMER mit dieser einkompilierten LUT — ein
// Netz mit anderer Bucket-Zahl liefert Feature-Indizes ausserhalb des
// feature_weights-Arrays (Panic Index-OOB) oder stillen Unsinn. Live gesehen
// 08.07 (Coverage-R2-Datagen) + 09.07 (VServer-Bench): KB16-Binary + KB4-Netz
// -> panic nnue.rs refresh. Siehe memory bug-Referenz "Loader-Footgun".
const COMPILED_BUCKETS: usize = compiled_buckets();

const fn compiled_buckets() -> usize {
    let mut mx = 0;
    let mut i = 0;
    while i < 32 {
        if BUCKET_LAYOUT_QS[i] > mx { mx = BUCKET_LAYOUT_QS[i]; }
        i += 1;
    }
    mx + 1
}

/// Guard: bucketed-Netze sind nur mit der einkompilierten Bucket-Zahl ladbar.
fn check_bucket_compat(b: usize, path: &str) -> Result<(), String> {
    if b > 1 && b != COMPILED_BUCKETS {
        return Err(format!(
            "{}: net has {} king buckets, but this binary is compiled for {} (BUCKET_LAYOUT) — refusing to load (feature indices would go out of bounds)",
            path, b, COMPILED_BUCKETS
        ));
    }
    Ok(())
}

const fn expand_bucket_layout() -> [usize; 64] {
    let mirror_file: [usize; 8] = [0, 1, 2, 3, 3, 2, 1, 0];
    let mut out = [0usize; 64];
    let mut i = 0;
    while i < 64 {
        let rank = i / 8;
        let file = i % 8;
        out[i] = BUCKET_LAYOUT_QS[rank * 4 + mirror_file[file]];
        i += 1;
    }
    out
}

// ---- Feature indexing ----
// Unbucketed: features in [0..768), index = relative_color * 384 + piece_type * 64 + rel_sq
// Bucketed: features in [0..768*B), index = bucket_offset + (base_index ^ h_flip)

#[inline]
pub fn feature_index(piece_color: Color, pt: PieceType, sq: Square, perspective: Color) -> usize {
    let rel_color = if piece_color == perspective { 0 } else { 1 };
    let rel_sq = if perspective == WHITE { sq } else { mirror_sq(sq) };
    rel_color * 384 + pt.index() * 64 + rel_sq as usize
}

/// Compute bucket offset and horizontal flip for a perspective's king square.
/// Uses the RAW (absolute) king square for the bucket lookup — this is the convention
/// the single-layer champion and all pre-tail nets were trained/exported under, and it
/// is empirically correct for them (convention SPRT 25.07: the "bk^56 + stm-first"
/// bullet-canonical convention LOST 0-169 vs this one on the champion cf576f64).
/// Only horizontal mirroring (h_flip) is applied to features within the bucket.
///
/// NOTE: ALL arches (single-layer AND the deep-tail L2OutBucket) use the raw bk — the
/// corpus stores opp_ksq raw (nnue #259/#260), so the nets were trained on the raw bucket.
/// The earlier "deep-tail needs bk^56" hypothesis was calibrated to bulletformat's buggy
/// FEN-parser (^56) and was reverted after the tail's stm-first/bk^56 variant lost (0-61 /
/// 0-169 SPRT 25.07). There is no arch-gated ^56 anywhere; white and black both raw.
#[inline]
pub fn king_bucket_info(ksq: Square, _perspective: Color) -> (usize, usize) {
    let file = ksq as usize % 8;
    let h_flip = if file > 3 { 7 } else { 0 }; // XOR with 7 flips file bits
    let bucket_offset = INPUT_SIZE * BUCKET_LAYOUT[ksq as usize];
    (bucket_offset, h_flip)
}

/// Bucketed feature index: bucket_offset + (base_feature ^ h_flip)
#[inline]
pub fn feature_index_bucketed(
    piece_color: Color, pt: PieceType, sq: Square,
    perspective: Color, bucket_offset: usize, h_flip: usize,
) -> usize {
    let base = feature_index(piece_color, pt, sq, perspective);
    bucket_offset + (base ^ h_flip)
}

/// king_bucket_info with explicit stride (uses 896 for threats layout, 768 for plain).
/// Uses the RAW king square (see king_bucket_info). Callers that need the vertically-
/// mirrored black bucket for L2OutBucket nets pass `mirror_sq(bk)` themselves (arch-gated).
#[inline]
pub fn king_bucket_info_with_stride(ksq: Square, stride: usize) -> (usize, usize) {
    let file = ksq as usize % 8;
    let h_flip = if file > 3 { 7 } else { 0 };
    let bucket_offset = stride * BUCKET_LAYOUT[ksq as usize];
    (bucket_offset, h_flip)
}

/// Threat feature index in the 896-feature-per-bucket layout (V0 threats).
/// "attacker_color attacks square sq" → index 768 + own/opp_offset(0/64) + sq_relative
#[inline]
pub fn threat_feature_index_bucketed(
    attacker_color: Color, sq: Square,
    perspective: Color, bucket_offset: usize, h_flip: usize,
) -> usize {
    let rel_color = if attacker_color == perspective { 0 } else { 1 };
    let rel_sq = if perspective == WHITE { sq } else { mirror_sq(sq) };
    let base = 768 + rel_color * 64 + rel_sq as usize;
    bucket_offset + (base ^ h_flip)
}

/// Env-Override fuer den breiten l1-Pfad (Mess-/Debug-Schalter, s. Nnue::wide_l1).
fn wide_l1_env() -> bool {
    std::env::var("CLRSRC_WIDE_L1").map(|v| v == "1").unwrap_or(false)
}

/// SCReLU (Squared Clipped ReLU): clamp(x, 0, QA)²
#[inline]
fn screlu(x: i16) -> i32 {
    let y = (x as i32).clamp(0, QA);
    y * y
}

/// Float SCReLU used by the deep-tail (L2OutBucket) forward: clamp(x,0,1) then square.
/// Matches bullet's `.screlu()` node on the float tail activations.
#[inline]
fn screlu_f(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    c * c
}


// ---- Accumulator ----
// align(64) so white[..] and black[..] start on 64-byte boundaries.
// black is at offset MAX_HIDDEN * 2 bytes = 2048, also a multiple of 64.
// This lets AVX-512 use aligned 512-bit loads (`_mm512_load_si512`).

#[derive(Clone)]
#[repr(C, align(64))]
pub struct Accumulator {
    pub white: [i16; MAX_HIDDEN],
    pub black: [i16; MAX_HIDDEN],
    pub computed: bool,
    /// King bucket info per perspective (bucket_offset, h_flip) — only used for bucketed nets
    pub white_kb: (usize, usize),
    pub black_kb: (usize, usize),
}

impl Accumulator {
    pub fn new() -> Self {
        Accumulator {
            white: [0; MAX_HIDDEN],
            black: [0; MAX_HIDDEN],
            computed: false,
            white_kb: (0, 0),
            black_kb: (0, 0),
        }
    }
}

// ---- Feature delta for incremental updates ----

pub struct FeatureDelta {
    added: [(usize, usize); 4],   // (white_perspective_idx, black_perspective_idx)
    removed: [(usize, usize); 4],
    n_added: usize,
    n_removed: usize,
    /// True iff a king move actually crossed a king-bucket boundary (or the
    /// horizontal-mirror line). Only then does a bucketed net need a full
    /// refresh; ~70% of king moves stay in the same bucket and can use
    /// incremental update.
    pub king_bucket_changed: bool,
}

impl FeatureDelta {
    fn new() -> Self {
        FeatureDelta {
            added: [(0, 0); 4],
            removed: [(0, 0); 4],
            n_added: 0,
            n_removed: 0,
            king_bucket_changed: false,
        }
    }

    #[inline]
    fn add_feature(&mut self, color: Color, pt: PieceType, sq: Square) {
        let w = feature_index(color, pt, sq, WHITE);
        let b = feature_index(color, pt, sq, BLACK);
        self.added[self.n_added] = (w, b);
        self.n_added += 1;
    }

    #[inline]
    fn remove_feature(&mut self, color: Color, pt: PieceType, sq: Square) {
        let w = feature_index(color, pt, sq, WHITE);
        let b = feature_index(color, pt, sq, BLACK);
        self.removed[self.n_removed] = (w, b);
        self.n_removed += 1;
    }
}

/// Compute the feature delta for a move. Call BEFORE make_move.
///
/// `stm_coherent`: unter der STM-kohaerenten Kodierung liegt der Schwarz-Bucket bei
/// `mirror_sq(bk)` (^56, s. refresh). Da `^56` den RANG spiegelt und BUCKET_LAYOUT
/// rang-abhaengig ist, kann ein Schwarz-Koenigszug im ^56-Raum eine Bucket-Grenze
/// kreuzen, die er roh NICHT kreuzt (und umgekehrt) → die Change-Erkennung muss fuer
/// den Schwarz-Koenig ueber `^56` laufen, sonst wird ein noetiger Refresh uebersprungen
/// (stiller stale-Bucket im Suchbaum, SPRT-vergiftend). Der h_flip ist unkritisch:
/// `^56` laesst die Datei-Bits unberuehrt. Champion (stm_coherent=false) unveraendert.
pub fn compute_delta(pos: &Position, mv: Move, stm_coherent: bool) -> FeatureDelta {
    let mut d = FeatureDelta::new();
    let us = pos.side;
    let them = us.flip();
    let from = mv.from();
    let to = mv.to();
    let moving_pt = piece_type(pos.mailbox[from as usize]);

    // For bucketed nets: a refresh is only needed when the moving king crosses
    // a bucket boundary (BUCKET_LAYOUT) or the horizontal-mirror line (h_flip).
    // ~70% of king moves stay in the same bucket → save a full refresh.
    // For non-bucketed nets the caller's is_bucketed() guard makes this moot.
    if moving_pt == KING {
        let (kf, kt) = if stm_coherent && us == BLACK {
            (mirror_sq(from), mirror_sq(to))
        } else {
            (from, to)
        };
        let info_from = king_bucket_info(kf, us);
        let info_to = king_bucket_info(kt, us);
        d.king_bucket_changed = info_from != info_to;
    }

    match mv.flags() {
        Move::FLAG_QUIET | Move::FLAG_DOUBLE_PAWN => {
            d.remove_feature(us, moving_pt, from);
            d.add_feature(us, moving_pt, to);
        }
        Move::FLAG_CAPTURE => {
            let cap_pt = piece_type(pos.mailbox[to as usize]);
            d.remove_feature(us, moving_pt, from);
            d.remove_feature(them, cap_pt, to);
            d.add_feature(us, moving_pt, to);
        }
        Move::FLAG_EP => {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            d.remove_feature(us, PAWN, from);
            d.remove_feature(them, PAWN, cap_sq);
            d.add_feature(us, PAWN, to);
        }
        Move::FLAG_KING_CASTLE => {
            d.remove_feature(us, KING, from);
            d.add_feature(us, KING, to);
            let (rf, rt) = if us == WHITE { (H1, F1) } else { (H8, F8) };
            d.remove_feature(us, ROOK, rf);
            d.add_feature(us, ROOK, rt);
        }
        Move::FLAG_QUEEN_CASTLE => {
            d.remove_feature(us, KING, from);
            d.add_feature(us, KING, to);
            let (rf, rt) = if us == WHITE { (A1, D1) } else { (A8, D8) };
            d.remove_feature(us, ROOK, rf);
            d.add_feature(us, ROOK, rt);
        }
        _ if mv.is_promotion() => {
            d.remove_feature(us, PAWN, from);
            d.add_feature(us, mv.promo_piece_type(), to);
            if mv.is_capture() {
                let cap_pt = piece_type(pos.mailbox[to as usize]);
                d.remove_feature(them, cap_pt, to);
            }
        }
        _ => {
            // Fallback (shouldn't happen with valid moves)
            d.remove_feature(us, moving_pt, from);
            d.add_feature(us, moving_pt, to);
        }
    }

    d
}

// ---- Finny table: king-bucket accumulator refresh cache ----
// Caches one accumulator per (perspective, king-bucket, mirror) slot. On a
// revisit, diffs the board's current piece bitboards against the bitboards
// snapshotted at the slot's last write and applies only the delta via
// `finny_batch_apply`, instead of a full refresh() rebuild.
// Lives on SearchInfo (per search thread), reset once per search in
// clear_for_search() (see search.rs). Gated on is_bucketed() &&
// !needs_full_refresh_per_move() by callers — that already excludes
// train_faithful (bucket key follows side-to-move, changes every ply),
// has_threats (features derived from full attack bitboards, not diffable
// from piece bitboards alone) and L2OutBucket. The remaining two conventions
// (champion default / stm_coherent) are handled explicitly in
// Nnue::refresh_via_finny — see its stm_coherent branch, which must mirror
// refresh()'s black_key derivation (nnue.rs black_key selection above) or
// the cache silently returns wrong eval on the live stm_coherent net.

const FINNY_STRIDE_PER_PERSPECTIVE: usize = MAX_BUCKETS * 2; // *2 for h_flip mirror
const FINNY_SIZE: usize = 2 * FINNY_STRIDE_PER_PERSPECTIVE;  // *2 for perspective

struct FinnyEntry {
    acc: [i16; MAX_HIDDEN],
    piece_bbs: ([u64; 6], [u64; 2]),
    valid: bool,
}

impl FinnyEntry {
    fn new() -> Self {
        FinnyEntry { acc: [0; MAX_HIDDEN], piece_bbs: ([0; 6], [0; 2]), valid: false }
    }
}

pub struct FinnyTable {
    entries: Vec<FinnyEntry>,
}

impl FinnyTable {
    pub fn new() -> Self {
        FinnyTable { entries: (0..FINNY_SIZE).map(|_| FinnyEntry::new()).collect() }
    }

    /// Invalidate all slots. Called once at the start of every search (see
    /// SearchInfo::clear_for_search) — this also transitively covers
    /// ucinewgame, mid-session EvalFile reloads, AND stm_coherent/
    /// train_faithful UCI-option flips: those setters are plain field writes
    /// with no invalidation of their own (see Nnue::set_stm_coherent), but
    /// setoption is only legal while idle (no search running), so any flip
    /// happens strictly between two `go`s — and clear_for_search() always
    /// runs unconditionally at the top of the NEXT search(), before any
    /// Finny lookup is possible.
    pub fn reset(&mut self) {
        for e in &mut self.entries {
            e.valid = false;
        }
    }

    #[inline]
    fn slot_index(perspective: Color, raw_bucket: usize, mirror_idx: usize) -> usize {
        perspective.index() * FINNY_STRIDE_PER_PERSPECTIVE + raw_bucket * 2 + mirror_idx
    }
}

/// Refresh (miss) or incrementally diff-update (hit) a single Finny slot for
/// one perspective, leaving the fresh accumulator values in `entry.acc[..h]`.
#[allow(clippy::too_many_arguments)]
fn finny_refresh_slot(
    entry: &mut FinnyEntry,
    pos: &Position,
    perspective: Color,
    bucket_offset: usize,
    h_flip: usize,
    h: usize,
    simd: SimdImpl,
    weights: &[[i16; MAX_HIDDEN]],
    biases: &[i16; MAX_HIDDEN],
) {
    // A legal board has at most 32 pieces, so both the miss path's full
    // add-list and the hit path's per-diff add/sub lists are safely bounded.
    const MAX_DIFF: usize = 32;
    let mut adds = [0usize; MAX_DIFF];
    let mut subs = [0usize; MAX_DIFF];
    let mut n_add = 0;
    let mut n_sub = 0;

    if !entry.valid {
        entry.acc[..h].copy_from_slice(&biases[..h]);
        for pt_idx in 0..6 {
            let pt = [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING][pt_idx];
            for color_idx in 0..2 {
                let color = if color_idx == 0 { WHITE } else { BLACK };
                let mut pieces = pos.pieces[pt_idx] & pos.colors[color_idx];
                while pieces != 0 {
                    let sq = pop_lsb(&mut pieces);
                    adds[n_add] = feature_index_bucketed(color, pt, sq, perspective, bucket_offset, h_flip);
                    n_add += 1;
                }
            }
        }
    } else {
        for pt_idx in 0..6 {
            let pt = [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING][pt_idx];
            for color_idx in 0..2 {
                let prev = entry.piece_bbs.0[pt_idx] & entry.piece_bbs.1[color_idx];
                let curr = pos.pieces[pt_idx] & pos.colors[color_idx];
                if prev == curr {
                    continue;
                }
                let color = if color_idx == 0 { WHITE } else { BLACK };
                let mut removed = prev & !curr;
                while removed != 0 {
                    let sq = pop_lsb(&mut removed);
                    subs[n_sub] = feature_index_bucketed(color, pt, sq, perspective, bucket_offset, h_flip);
                    n_sub += 1;
                }
                let mut added = curr & !prev;
                while added != 0 {
                    let sq = pop_lsb(&mut added);
                    adds[n_add] = feature_index_bucketed(color, pt, sq, perspective, bucket_offset, h_flip);
                    n_add += 1;
                }
            }
        }
    }

    finny_batch_apply(&mut entry.acc[..h], weights, &adds[..n_add], &subs[..n_sub], h, simd);
    entry.piece_bbs = (pos.pieces, pos.colors);
    entry.valid = true;
}

// ---- Network architecture variants ----

enum NnueArch {
    /// (768→H)×2→1 — single output layer
    SingleLayer {
        output_weights: Box<[i16]>,  // [hidden_size * 2]
        output_bias: i16,
    },
    /// (768*B→H)×2→NUM_OUTPUT_BUCKETS — output-bucketed single layer (bullet transposed save)
    SingleLayerOutBucket {
        output_weights: Box<[i16]>,  // [NUM_OUTPUT_BUCKETS][hidden_size * 2], bucket-contiguous
        output_biases: [i16; NUM_OUTPUT_BUCKETS],
    },
    /// (768→512)×2→L2→1 — two output layers
    L2Layer {
        l1_weights: Vec<[i16; L2_SIZE]>,   // [2*HIDDEN_SIZE][L2_SIZE]
        l1_biases: [i16; L2_SIZE],
        l2_weights: [i16; L2_SIZE],
        l2_bias: i16,
    },
    /// (768*B→H)×2 →crelu.pairwise_mul→ H → l1(H→8*16) select → screlu → l2(16→8*32) select
    /// → screlu → l3(32→8) select — deep tail with output-bucket selection, FLOAT tail
    /// (Tail-Umbau, bullet 4_multi_layer topology). l1w i8*QB, rest f32; input pairwise = QA² scale.
    L2OutBucket {
        l1_weights: Box<[i16]>,  // [out=NUM_OUTPUT_BUCKETS*L2_SIZE][in=H] output-major, i16*L1_QB
        l1_biases: Box<[f32]>,   // [NUM_OUTPUT_BUCKETS*L2_SIZE] f32
        l2_weights: Box<[f32]>,  // [L2_SIZE][NUM_OUTPUT_BUCKETS*L3_SIZE] transposed [in][out] f32
        l2_biases: Box<[f32]>,   // [NUM_OUTPUT_BUCKETS*L3_SIZE] f32
        l3_weights: Box<[f32]>,  // [L3_SIZE][NUM_OUTPUT_BUCKETS] transposed [in][out] f32
        l3_biases: [f32; NUM_OUTPUT_BUCKETS],
    },
}

// ---- Network parameters ----

pub struct NnueParams {
    feature_weights: Vec<[i16; MAX_HIDDEN]>, // (features_per_bucket * num_buckets) × MAX_HIDDEN
    feature_biases: [i16; MAX_HIDDEN],       // only first hidden_size used
    hidden_size: usize,
    num_buckets: usize,                      // 1 = unbucketed, >1 = king-bucketed
    features_per_bucket: usize,              // 768 (plain) or 896 (with threats)
    has_threats: bool,                       // if true: extra 128 features/bucket for threats
    arch: NnueArch,
}

// ---- Runtime SIMD dispatch ----
// Detected once at construction; cached so hot paths just match on an enum.
#[derive(Copy, Clone, PartialEq, Eq)]
enum SimdImpl {
    Scalar,
    Avx2,
    Avx512,
}

#[inline]
fn detect_simd() -> SimdImpl {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512f") {
            return SimdImpl::Avx512;
        }
        if std::is_x86_feature_detected!("avx2") {
            return SimdImpl::Avx2;
        }
    }
    SimdImpl::Scalar
}

// ---- NNUE engine ----

/// Standard-CRC32 (IEEE, wie zlib/binascii) — Korruptions-Guard des CLRU1-Formats.
/// Laeuft einmal beim Laden ueber ~25 MB; Tabellen-Variante reicht.
fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for i in 0..256u32 {
        let mut c = i;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        table[i as usize] = c;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

// ---- CLRU1: u-Kopf (Unsicherheits-Zweig, Root-only) ----
// Format + Semantik: docs/spec_clru1_reader.md; Trainings-Op-Kette: ukopf/clru1_export_doc.md (F1).
// f32 statt i16: u wird nur an der Root ausgewertet (TM-Stufe A), kein NPS-Pfad —
// exakter Crosscheck gegen das bullet-Training moeglich.
pub struct UHead {
    w1: Vec<f32>,        // (2*hidden)*32, row-major [input][hidden] (native bullet-Ordnung); hidden-agnostisch seit 25.09
    b1: [f32; 32],
    w2: [f32; 32],
    b2: f32,
    lut_u: [f32; 101],    // Held-out-Quantile P0..P100 der u_pred-Verteilung
    lut_absv: [f32; 101], // dito |v| in Engine-cp (v_out*400, F2)
    lut_risk: [f32; 101], // dito and_lin-risk
}

pub struct Nnue {
    params: Option<Arc<NnueParams>>,
    u_head: Option<Arc<UHead>>,
    simd: SimdImpl,
    /// STM-kohaerente Kodierung (arch-gate, Default AUS). Netz und Champion haben dasselbe
    /// Binaerformat (KB16x1024 flat) — die Autodetektion beim Laden kann sie NICHT
    /// unterscheiden, deshalb schaltet die UCI-Option `StmCoherent` diesen Pfad explizit.
    /// AUS = Champion-Pfad bit-identisch (roher bk, weiss-zuerst, negieren).
    /// AN  = Schwarz-Bucket ueber `^56`, Stroeme nach Zugrecht, KEINE Ausgabe-Negation.
    /// Siehe Handoff _handoff_stmcoh + memory nnue_stmcoh_bet_track.
    stm_coherent: bool,
    /// TRAININGS-TREUE Champion-Fuetterung (arch-gate, Default AUS). Champion cf576f64 wurde
    /// mit bullet ChessBucketsMirrored trainiert, das slot1 nach `our_ksq` (Koenig der ZUGPARTEI)
    /// bucketet, NICHT nach der Figurenfarbe — und NICHT negiert (nnue #277/#279). Die Live-Engine
    /// fuettert stattdessen farb-gekoppelt (weisser Strom = weisser Koenig) + negate-for-black
    /// → Mismatch auf ~49% (Schwarz am Zug, Δ~63cp Tempo). AN = trainings-treu: slot1-Bucket = stm_k,
    /// slot2-Bucket = nstm_k, kein negate. Testet, ob die trainings-treue Fuetterung staerker SPIELT
    /// (GPU-frei, nnue #277). Der Bucket-Schluessel folgt dem Zugrecht → wechselt jeden Halbzug →
    /// erzwingt Voll-Refresh pro Zug (needs_full_refresh_per_move). Champion-Pfad (Default) unveraendert.
    train_faithful: bool,
    /// urisk-Risk-Formel-Fix (arch-gate, Default AUS = aktuelle Live-Formel bit-unveraendert).
    /// AUS: risk = rank(u) * (1 - rank(|v|))  — die ausgelieferte Formel (clru1_export_doc F3),
    ///      die NICHT rankt (Spearman ~-0,08): (1-rank(|v|)) daempft genau dort, wo die Fehler
    ///      sitzen (Fehler steigt mit |v|). Erklaert die Live-Neutralitaet von urisk (+2,4, nnue #292).
    /// AN:  risk = rank(u) * rank(|v|)  — der Fix, rankt e (Spearman +0,4745). Braucht ein Netz mit
    ///      lut_risk NEU aus DIESER Formel (sonst pct-Perzentil miskalibriert). Gate zu LIVE: SPRT.
    urisk_fixed_formula: bool,
    /// Breiter l1-Pfad (i32-Multiplikation statt i16-madd) fuer QB>64-Netze (arch-gate,
    /// Default AUS). Der i16-madd-Trick in screlu_dot verlangt QA*max|w| <= 32767
    /// (255*127=32385 beim QB=64-Netz — knapp drunter). Feineres QB (nnue #304: QA=255/QB=256,
    /// max|w|~507) sprengt das → Produkte muessen i32-breit gerechnet werden.
    /// AUS = Live-Pfad bit-identisch. AN = bit-gleiches Ergebnis (fuer Netze, die in BEIDE
    /// Pfade passen), nur langsamer — Messschalter via CLRSRC_WIDE_L1=1; der CLRU1-fmt=2-
    /// Loader setzt das Flag automatisch, sobald QA*max|w| den i16-madd-Bereich sprengt.
    wide_l1: bool,
    /// Output-Gewichts-Quantisierung des GELADENEN Netzes (Divisor im cp-Scaling).
    /// fmt=1/Legacy: QB=64 (bit-unveraenderter Live-Pfad). CLRU1-fmt=2 traegt qb im
    /// Header (Requant-Hebel nnue #304, Ziel 255/256). Wird bei jedem Load auf den
    /// Default zurueckgesetzt und nur vom fmt=2-Pfad ueberschrieben.
    qb: i32,
}

impl Clone for Nnue {
    fn clone(&self) -> Self {
        Nnue { params: self.params.clone(), u_head: self.u_head.clone(), simd: self.simd,
               stm_coherent: self.stm_coherent, train_faithful: self.train_faithful,
               urisk_fixed_formula: self.urisk_fixed_formula, wide_l1: self.wide_l1,
               qb: self.qb }
    }
}

impl Nnue {
    pub fn new() -> Self {
        Nnue { params: None, u_head: None, simd: detect_simd(), stm_coherent: false,
               train_faithful: false, urisk_fixed_formula: false,
               // Messschalter (NPS-A/B fuer den QB>64-Umbau, nnue #304). Produktiv setzt
               // der CLRU1-fmt=2-Loader das Flag aus dem Datei-Header (load_clru1).
               wide_l1: wide_l1_env(), qb: QB }
    }

    /// UCI-Option `URiskFixedFormula`: risk = rank(u)*rank(|v|) statt rank(u)*(1-rank(|v|)) (s. Feld-Doku).
    pub fn set_urisk_fixed_formula(&mut self, on: bool) {
        self.urisk_fixed_formula = on;
    }

    /// UCI-Option `StmCoherent`: schaltet die STM-kohaerente Kodierung (s. Feld-Doku).
    pub fn set_stm_coherent(&mut self, on: bool) {
        self.stm_coherent = on;
    }

    /// Wird vom Loader (compute_delta) gebraucht, um die Bucket-Change-Erkennung des
    /// Schwarz-Koenigs auf `^56` umzustellen (sonst stiller stale-Bucket im Suchbaum).
    pub fn is_stm_coherent(&self) -> bool {
        self.stm_coherent
    }

    /// UCI-Option `TrainFaithful`: trainings-treue Champion-Fuetterung (s. Feld-Doku).
    pub fn set_train_faithful(&mut self, on: bool) {
        self.train_faithful = on;
    }

    pub fn is_train_faithful(&self) -> bool {
        self.train_faithful
    }

    pub fn has_u_head(&self) -> bool {
        self.u_head.is_some()
    }

    pub fn is_loaded(&self) -> bool {
        self.params.is_some()
    }

    /// Provenienz fuer das `eval`-Kommando: welches Netz antwortet hier eigentlich?
    /// Ohne diese Angaben sah man einer Eval-Zahl nicht an, ob sie vom geladenen
    /// Netz stammt — genau die Luecke, durch die der `eval`-Bug (21.07) monatelang
    /// unbemerkt blieb.
    pub fn hidden_size(&self) -> usize {
        self.params.as_ref().map_or(0, |p| p.hidden_size)
    }

    pub fn num_king_buckets(&self) -> usize {
        self.params.as_ref().map_or(0, |p| p.num_buckets)
    }

    /// Load network — auto-detects format and hidden size by file size:
    /// Single-layer: size = H * (768*2 + 2 + 4) + 2 = H * 1542 + 2
    /// L2: size = H * (768*2 + 2 + 2*L2*2 + 2*L2/H + 2/H) ... (complex)
    pub fn load(&mut self, path: &str) -> Result<(), String> {
        let data = std::fs::read(path).map_err(|e| format!("Failed to read {}: {}", path, e))?;
        self.load_bytes(&data, path)
    }

    /// Load the embedded default network so the release binary is self-contained
    /// (no external `EvalFile` needed; `EvalFile` still overrides). The embedded net is a
    /// CLRU1 container (stm-coherent KB16 base + uncertainty head), so the two architecture
    /// gates it requires (`StmCoherent`, `URiskFixedFormula`) are switched on here as well.
    /// Loading a *different* net with the classic (non-stm-coherent) encoding afterwards
    /// requires setting both options back to `false`.
    pub fn load_embedded(&mut self) -> Result<(), String> {
        static EMBEDDED_NNUE: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/clrsrc_d1_stmcoh_u1.clru1"));
        self.load_bytes(EMBEDDED_NNUE, "<embedded clrsrc_d1_stmcoh_u1>")?;
        self.set_stm_coherent(true);
        self.set_urisk_fixed_formula(true);
        Ok(())
    }

    fn load_bytes(&mut self, data: &[u8], path: &str) -> Result<(), String> {
        // Quantisierungs-Zustand auf Legacy-Default zuruecksetzen — nur der CLRU1-fmt=2-Pfad
        // ueberschreibt ihn (nach diesem Aufruf). Verhindert stale qb/wide_l1 bei Netz-Reload.
        self.qb = QB;
        self.wide_l1 = wide_l1_env();

        // CLRU1: Champion + u-Kopf (docs/spec_clru1_reader.md). Unbekannte Versionen sind
        // ein HARTER Fehler, kein Silent-Fallback (Loader-Guard-Lektion d4d5206).
        if data.len() >= 6 && &data[0..6] == b"CLRU1\0" {
            return self.load_clru1(data, path);
        }

        // Try CLNN header first
        if data.len() >= 4 && &data[0..4] == b"CLNN" {
            return self.load_clnn(&data, path);
        }

        // Auto-detect hidden size for single-layer: size = H * 1542 + 2 (+ padding)
        // Formula: INPUT_SIZE * H * 2 + H * 2 + H * 2 * 2 + 2 = H * (768*2 + 2 + 4) + 2
        let per_hidden = INPUT_SIZE * 2 + 2 + 4; // 1542
        for &h in &[256usize, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048] {
            let expected = h * per_hidden + 2;
            let padded = (expected + 63) & !63;
            if data.len() == expected || data.len() == padded {
                if h > MAX_HIDDEN {
                    return Err(format!("Hidden size {} exceeds MAX_HIDDEN {}", h, MAX_HIDDEN));
                }
                return self.load_bullet_single_dynamic(&data, path, h);
            }
        }

        // Try bucketed single-layer: size = H * (768*B*2 + 2 + 4) + 2
        for &h in &[256usize, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048] {
            for &b in &[2usize, 4, 8, 10, 16, 32] {
                let per_hidden_b = INPUT_SIZE * b * 2 + 2 + 4;
                let expected = h * per_hidden_b + 2;
                let padded = (expected + 63) & !63;
                if data.len() == expected || data.len() == padded {
                    if h > MAX_HIDDEN || b > MAX_BUCKETS {
                        return Err(format!("H={} or B={} exceeds limits", h, b));
                    }
                    check_bucket_compat(b, path)?;
                    return self.load_bullet_bucketed(&data, path, h, b);
                }
            }
        }

        // Try bucketed single-layer with NUM_OUTPUT_BUCKETS output buckets:
        //   features: INPUT_SIZE*B*H*i16 + H*i16
        //   l1:       NUM_OUTPUT_BUCKETS * 2*H * i16 + NUM_OUTPUT_BUCKETS * i16
        //   total = H*(2*INPUT_SIZE*B + 2 + 4*NUM_OUTPUT_BUCKETS) + 2*NUM_OUTPUT_BUCKETS
        for &h in &[256usize, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048] {
            for &b in &[1usize, 2, 4, 8, 10, 16, 32] {
                let expected = h * (2 * INPUT_SIZE * b + 2 + 4 * NUM_OUTPUT_BUCKETS) + 2 * NUM_OUTPUT_BUCKETS;
                let padded = (expected + 63) & !63;
                if data.len() == expected || data.len() == padded {
                    if h > MAX_HIDDEN || b > MAX_BUCKETS {
                        return Err(format!("H={} or B={} exceeds limits", h, b));
                    }
                    check_bucket_compat(b, path)?;
                    return self.load_bullet_outbucket(&data, path, h, b);
                }
            }
        }

        // Try bucketed single-layer WITH THREATS (V0): 896 features per bucket (768 piece + 128 threat)
        //   total = H*(2*896*B + 2 + 4) + 2 = H*(1792*B + 6) + 2
        for &h in &[256usize, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048] {
            for &b in &[1usize, 2, 4, 8, 10, 16, 32] {
                let expected = h * (1792 * b + 6) + 2;
                let padded = (expected + 63) & !63;
                if data.len() == expected || data.len() == padded {
                    if h > MAX_HIDDEN || b > MAX_BUCKETS {
                        return Err(format!("H={} or B={} exceeds limits", h, b));
                    }
                    check_bucket_compat(b, path)?;
                    return self.load_bullet_threats_bucketed(&data, path, h, b);
                }
            }
        }

        // Try deep-tail output-bucketed (Tail-Umbau, 4_multi_layer topology):
        //   l0w(768*B*H*2) + l0b(H*2) + l1w(H*8*16*2 i16) + l1b(8*16*4)
        //   + l2w(16*8*32*4) + l2b(8*32*4) + l3w(32*8*4) + l3b(8*4)
        for &h in &[256usize, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048] {
            for &b in &[1usize, 2, 4, 8, 10, 16, 32] {
                let expected = INPUT_SIZE * b * h * 2 + h * 2
                    + h * (NUM_OUTPUT_BUCKETS * L2_SIZE) * 2
                    + (NUM_OUTPUT_BUCKETS * L2_SIZE) * 4
                    + L2_SIZE * (NUM_OUTPUT_BUCKETS * L3_SIZE) * 4
                    + (NUM_OUTPUT_BUCKETS * L3_SIZE) * 4
                    + L3_SIZE * NUM_OUTPUT_BUCKETS * 4
                    + NUM_OUTPUT_BUCKETS * 4;
                let padded = (expected + 63) & !63;
                if data.len() == expected || data.len() == padded {
                    if h > MAX_HIDDEN || b > MAX_BUCKETS {
                        return Err(format!("H={} or B={} exceeds limits", h, b));
                    }
                    check_bucket_compat(b, path)?;
                    return self.load_bullet_l2outbucket(&data, path, h, b);
                }
            }
        }

        // Try L2 with various hidden sizes
        for &h in &[256usize, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048] {
            // L2 file size: feature_weights(768*H*2) + feature_biases(H*2)
            //             + l1_weights(2H*L2*2) + l1_biases(L2*2) + l2_weights(L2*2) + l2_bias(2)
            let l2_file_size = INPUT_SIZE * h * 2 + h * 2 + h * 2 * L2_SIZE * 2 + L2_SIZE * 2 + L2_SIZE * 2 + 2;
            let l2_padded = (l2_file_size + 63) & !63;
            if data.len() == l2_file_size || data.len() == l2_padded {
                if h > MAX_HIDDEN {
                    return Err(format!("Hidden size {} exceeds MAX_HIDDEN {}", h, MAX_HIDDEN));
                }
                return self.load_bullet_l2(&data, path, h);
            }
        }

        Err(format!("Unknown NNUE format (size: {} bytes)", data.len()))
    }

    /// Load Bullet single-layer with auto-detected hidden size
    fn load_bullet_single_dynamic(&mut self, data: &[u8], path: &str, h: usize) -> Result<(), String> {
        let mut off = 0;

        let mut feature_weights = vec![[0i16; MAX_HIDDEN]; INPUT_SIZE];
        for i in 0..INPUT_SIZE {
            for j in 0..h {
                feature_weights[i][j] = i16::from_le_bytes([data[off], data[off + 1]]);
                off += 2;
            }
        }

        let mut feature_biases = [0i16; MAX_HIDDEN];
        for j in 0..h {
            feature_biases[j] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        let mut output_weights = vec![0i16; h * 2];
        for j in 0..h * 2 {
            output_weights[j] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        let output_bias = i16::from_le_bytes([data[off], data[off + 1]]);

        self.params = Some(Arc::new(NnueParams {
            feature_weights,
            feature_biases,
            hidden_size: h,
            num_buckets: 1,
            features_per_bucket: 768,
            has_threats: false,
            arch: NnueArch::SingleLayer { output_weights: output_weights.into_boxed_slice(), output_bias },
        }));

        eprintln!("info string NNUE loaded (single-layer): {} ({}x{}→1)", path, INPUT_SIZE, h);
        Ok(())
    }

    /// Load Bullet bucketed single-layer: (768*B→H)×2→1
    fn load_bullet_bucketed(&mut self, data: &[u8], path: &str, h: usize, b: usize) -> Result<(), String> {
        let mut off = 0;
        let input_size = INPUT_SIZE * b;

        let mut feature_weights = vec![[0i16; MAX_HIDDEN]; input_size];
        for i in 0..input_size {
            for j in 0..h {
                feature_weights[i][j] = i16::from_le_bytes([data[off], data[off + 1]]);
                off += 2;
            }
        }

        let mut feature_biases = [0i16; MAX_HIDDEN];
        for j in 0..h {
            feature_biases[j] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        let mut output_weights = vec![0i16; h * 2];
        for j in 0..h * 2 {
            output_weights[j] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        let output_bias = i16::from_le_bytes([data[off], data[off + 1]]);

        self.params = Some(Arc::new(NnueParams {
            feature_weights,
            feature_biases,
            hidden_size: h,
            num_buckets: b,
            features_per_bucket: 768,
            has_threats: false,
            arch: NnueArch::SingleLayer { output_weights: output_weights.into_boxed_slice(), output_bias },
        }));

        eprintln!("info string NNUE loaded (bucketed {}): {} ({}x{}x{}→1)", b, path, INPUT_SIZE, b, h);
        Ok(())
    }

    /// Load Bullet output-bucketed: (768*B→H)×2→NUM_OUTPUT_BUCKETS, bullet `.transpose()` save (per-bucket contiguous).
    fn load_bullet_outbucket(&mut self, data: &[u8], path: &str, h: usize, b: usize) -> Result<(), String> {
        let mut off = 0;
        let input_size = INPUT_SIZE * b;

        let mut feature_weights = vec![[0i16; MAX_HIDDEN]; input_size];
        for i in 0..input_size {
            for j in 0..h {
                feature_weights[i][j] = i16::from_le_bytes([data[off], data[off + 1]]);
                off += 2;
            }
        }

        let mut feature_biases = [0i16; MAX_HIDDEN];
        for j in 0..h {
            feature_biases[j] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        // Output weights: bullet transpose() saves as [NUM_OUTPUT_BUCKETS][2*h] (per-bucket contiguous).
        let mut output_weights = vec![0i16; NUM_OUTPUT_BUCKETS * 2 * h];
        for i in 0..NUM_OUTPUT_BUCKETS * 2 * h {
            output_weights[i] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        let mut output_biases = [0i16; NUM_OUTPUT_BUCKETS];
        for i in 0..NUM_OUTPUT_BUCKETS {
            output_biases[i] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        self.params = Some(Arc::new(NnueParams {
            feature_weights,
            feature_biases,
            hidden_size: h,
            num_buckets: b,
            features_per_bucket: 768,
            has_threats: false,
            arch: NnueArch::SingleLayerOutBucket {
                output_weights: output_weights.into_boxed_slice(),
                output_biases,
            },
        }));

        eprintln!("info string NNUE loaded (bucketed {}, out-buckets {}): {} ({}x{}x{}→{})",
                  b, NUM_OUTPUT_BUCKETS, path, INPUT_SIZE, b, h, NUM_OUTPUT_BUCKETS);
        Ok(())
    }

    /// Load Bullet bucketed-with-threats V0: (768+128)*B → H × 2 → 1.
    /// 896 features per bucket = 768 piece-square + 128 threat (2 colors × 64 squares).
    fn load_bullet_threats_bucketed(&mut self, data: &[u8], path: &str, h: usize, b: usize) -> Result<(), String> {
        let mut off = 0;
        let features_per_bucket = 896;
        let total_features = features_per_bucket * b;

        let mut feature_weights = vec![[0i16; MAX_HIDDEN]; total_features];
        for i in 0..total_features {
            for j in 0..h {
                feature_weights[i][j] = i16::from_le_bytes([data[off], data[off + 1]]);
                off += 2;
            }
        }

        let mut feature_biases = [0i16; MAX_HIDDEN];
        for j in 0..h {
            feature_biases[j] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        let mut output_weights = vec![0i16; h * 2];
        for j in 0..h * 2 {
            output_weights[j] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        let output_bias = i16::from_le_bytes([data[off], data[off + 1]]);

        self.params = Some(Arc::new(NnueParams {
            feature_weights,
            feature_biases,
            hidden_size: h,
            num_buckets: b,
            features_per_bucket,
            has_threats: true,
            arch: NnueArch::SingleLayer { output_weights: output_weights.into_boxed_slice(), output_bias },
        }));

        eprintln!("info string NNUE loaded (bucketed {}, threats V0): {} (({}+128)x{}x{}→1)",
                  b, path, INPUT_SIZE, b, h);
        Ok(())
    }

    /// Load Bullet L2: (768→H)×2→L2_SIZE→1
    fn load_bullet_l2(&mut self, data: &[u8], path: &str, h: usize) -> Result<(), String> {
        let mut off = 0;

        let mut feature_weights = vec![[0i16; MAX_HIDDEN]; INPUT_SIZE];
        for i in 0..INPUT_SIZE {
            for j in 0..h {
                feature_weights[i][j] = i16::from_le_bytes([data[off], data[off + 1]]);
                off += 2;
            }
        }

        let mut feature_biases = [0i16; MAX_HIDDEN];
        for j in 0..h {
            feature_biases[j] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        let n_l1_inputs = h * 2;
        let mut l1_weights = vec![[0i16; L2_SIZE]; n_l1_inputs];
        for i in 0..n_l1_inputs {
            for j in 0..L2_SIZE {
                l1_weights[i][j] = i16::from_le_bytes([data[off], data[off + 1]]);
                off += 2;
            }
        }

        let mut l1_biases = [0i16; L2_SIZE];
        for j in 0..L2_SIZE {
            l1_biases[j] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        let mut l2_weights = [0i16; L2_SIZE];
        for j in 0..L2_SIZE {
            l2_weights[j] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        let l2_bias = i16::from_le_bytes([data[off], data[off + 1]]);

        self.params = Some(Arc::new(NnueParams {
            feature_weights,
            feature_biases,
            hidden_size: h,
            num_buckets: 1,
            features_per_bucket: 768,
            has_threats: false,
            arch: NnueArch::L2Layer { l1_weights, l1_biases, l2_weights, l2_bias },
        }));

        eprintln!("info string NNUE loaded (L2): {} ({}x{}→{}→1)", path, INPUT_SIZE, h, L2_SIZE);
        Ok(())
    }

    /// Load Bullet deep-tail with output buckets (Tail-Umbau, 4_multi_layer topology).
    /// (768*B→H)×2 →crelu.pairwise_mul→ H → l1(H→8*16) → l2(16→8*32) → l3(32→8), per-bucket select.
    /// Byte layout (all LE, bullet save_format order):
    ///   l0w [768*B][H] i16 · l0b [H] i16 (input-major, same as outbucket loader)
    ///   l1w [H][8*16] i8 (transposed [in][out], *QB) · l1b [8*16] f32
    ///   l2w [16][8*32] f32 (transposed) · l2b [8*32] f32
    ///   l3w [32][8] f32 (transposed) · l3b [8] f32
    fn load_bullet_l2outbucket(&mut self, data: &[u8], path: &str, h: usize, b: usize) -> Result<(), String> {
        let mut off = 0;
        let input_size = INPUT_SIZE * b;

        // l0w [768*B][H] i16, input-major (identical to load_bullet_outbucket)
        let mut feature_weights = vec![[0i16; MAX_HIDDEN]; input_size];
        for i in 0..input_size {
            for j in 0..h {
                feature_weights[i][j] = i16::from_le_bytes([data[off], data[off + 1]]);
                off += 2;
            }
        }

        // l0b [H] i16
        let mut feature_biases = [0i16; MAX_HIDDEN];
        for j in 0..h {
            feature_biases[j] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        // l1w [out=8*16][in=H] i16, output-major (transpose of native), *L1_QB
        let n_l1 = h * (NUM_OUTPUT_BUCKETS * L2_SIZE);
        let mut l1_weights = vec![0i16; n_l1];
        for i in 0..n_l1 {
            l1_weights[i] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        // l1b [8*16] f32
        let n_l1b = NUM_OUTPUT_BUCKETS * L2_SIZE;
        let mut l1_biases = vec![0f32; n_l1b];
        for i in 0..n_l1b {
            l1_biases[i] = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            off += 4;
        }

        // l2w [16][8*32] f32, transposed [in][out]
        let n_l2 = L2_SIZE * (NUM_OUTPUT_BUCKETS * L3_SIZE);
        let mut l2_weights = vec![0f32; n_l2];
        for i in 0..n_l2 {
            l2_weights[i] = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            off += 4;
        }

        // l2b [8*32] f32
        let n_l2b = NUM_OUTPUT_BUCKETS * L3_SIZE;
        let mut l2_biases = vec![0f32; n_l2b];
        for i in 0..n_l2b {
            l2_biases[i] = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            off += 4;
        }

        // l3w [32][8] f32, transposed [in][out]
        let n_l3 = L3_SIZE * NUM_OUTPUT_BUCKETS;
        let mut l3_weights = vec![0f32; n_l3];
        for i in 0..n_l3 {
            l3_weights[i] = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            off += 4;
        }

        // l3b [8] f32
        let mut l3_biases = [0f32; NUM_OUTPUT_BUCKETS];
        for i in 0..NUM_OUTPUT_BUCKETS {
            l3_biases[i] = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            off += 4;
        }

        self.params = Some(Arc::new(NnueParams {
            feature_weights,
            feature_biases,
            hidden_size: h,
            num_buckets: b,
            features_per_bucket: 768,
            has_threats: false,
            arch: NnueArch::L2OutBucket {
                l1_weights: l1_weights.into_boxed_slice(),
                l1_biases: l1_biases.into_boxed_slice(),
                l2_weights: l2_weights.into_boxed_slice(),
                l2_biases: l2_biases.into_boxed_slice(),
                l3_weights: l3_weights.into_boxed_slice(),
                l3_biases,
            },
        }));

        eprintln!("info string NNUE loaded (deep-tail out-buckets {}): {} ({}x{}x{}→{}→{}→{}→{})",
                  b, path, INPUT_SIZE, b, h, NUM_OUTPUT_BUCKETS * L2_SIZE, NUM_OUTPUT_BUCKETS * L3_SIZE, NUM_OUTPUT_BUCKETS, "1/bucket");
        Ok(())
    }

    /// Load CLNN format (legacy, header + data)
    fn load_clnn(&mut self, data: &[u8], path: &str) -> Result<(), String> {
        if data.len() < 12 {
            return Err("CLNN file too small".to_string());
        }

        let version = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        let hidden = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;

        if version != 1 || hidden > MAX_HIDDEN {
            return Err(format!("Unsupported version {} or hidden size {}", version, hidden));
        }

        let mut off = 12;

        let mut feature_weights = vec![[0i16; MAX_HIDDEN]; INPUT_SIZE];
        for i in 0..INPUT_SIZE {
            for j in 0..hidden {
                feature_weights[i][j] = i16::from_le_bytes([data[off], data[off + 1]]);
                off += 2;
            }
        }

        let mut feature_biases = [0i16; MAX_HIDDEN];
        for j in 0..hidden {
            feature_biases[j] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        let mut output_weights = vec![0i16; hidden * 2];
        for j in 0..hidden * 2 {
            output_weights[j] = i16::from_le_bytes([data[off], data[off + 1]]);
            off += 2;
        }

        // CLNN stores output_bias as i32, truncate to i16
        let bias_i32 = i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
        let output_bias = bias_i32.clamp(-32768, 32767) as i16;

        self.params = Some(Arc::new(NnueParams {
            feature_weights,
            feature_biases,
            hidden_size: hidden,
            num_buckets: 1,
            features_per_bucket: 768,
            has_threats: false,
            arch: NnueArch::SingleLayer { output_weights: output_weights.into_boxed_slice(), output_bias },
        }));

        eprintln!("info string NNUE loaded (CLNN format): {} ({}x{})", path, INPUT_SIZE, hidden);
        Ok(())
    }

    /// Compute accumulator from scratch for a position
    fn load_clru1(&mut self, data: &[u8], path: &str) -> Result<(), String> {
        if data.len() < 16 {
            return Err(format!("{}: CLRU1 header truncated", path));
        }
        let (fmt, uarch) = (data[6], data[7]);
        if !(fmt == 1 || fmt == 2) || uarch != 1 {
            return Err(format!(
                "{}: CLRU1 fmt={} uarch={} not supported by this binary (expects fmt 1|2, uarch 1) — refusing to load",
                path, fmt, uarch));
        }
        // fmt=2 = wie fmt=1, plus qa(u16LE)@8 + qb(u16LE)@10 VOR base_len (Feldreihenfolge
        // wie im CLQ1-Layout, bus_nnue Abstimmung; Requant-Hebel nnue #304).
        let (qa_file, qb_file, header_len) = if fmt == 2 {
            let qa = u16::from_le_bytes(data[8..10].try_into().unwrap()) as i32;
            let qb = u16::from_le_bytes(data[10..12].try_into().unwrap()) as i32;
            (qa, qb, 16usize)
        } else {
            (QA, QB, 12usize)
        };
        // qa ist in Clamp/Kerneln/u-Kopf konstant verbaut — dieses Binary traegt NUR qa=255.
        // Hart ablehnen statt still falsch rechnen (Loader-Guard-Lektion d4d5206).
        if qa_file != QA {
            return Err(format!("{}: CLRU1 fmt=2 qa={} not supported by this binary (expects qa={})",
                               path, qa_file, QA));
        }
        if !(1..=1024).contains(&qb_file) {
            return Err(format!("{}: CLRU1 fmt=2 qb={} out of sane range 1..=1024", path, qb_file));
        }
        let base_len = u32::from_le_bytes(data[header_len - 4..header_len].try_into().unwrap()) as usize;
        // u-Sektion = u_W1 f32[2*hidden*32] + b1[32] + w2[32] + b2 + 3 LUTs[101]. Bis 25.09 war hier
        // 2048*32 (= hidden 1024) hart verdrahtet -> ein h1536-Export wurde abgelehnt (nnue_train #350).
        // Jetzt: hidden der u-Sektion aus der Dateigroesse ableiten und NACH dem Basis-Load gegen die
        // Basis-hidden gegenpruefen (Loader-Guard-Lektion d4d5206: hart ablehnen, nie still falsch).
        const U_FIXED: usize = 32 * 4 + 32 * 4 + 4 + 3 * 101 * 4; // 1476
        const U_PER_HIDDEN: usize = 2 * 32 * 4; // 256 B je hidden-Einheit (2 Perspektiven x 32 f32)
        let u_len = match data.len().checked_sub(header_len + base_len + 4) {
            Some(n) if n >= U_FIXED => n,
            _ => return Err(format!("{}: CLRU1 size {} too small for base_len={} + u-head", path, data.len(), base_len)),
        };
        if (u_len - U_FIXED) % U_PER_HIDDEN != 0 {
            return Err(format!("{}: CLRU1 u-section {} B is not 1476 + 256*hidden (base_len={})",
                               path, u_len, base_len));
        }
        let u_hidden = (u_len - U_FIXED) / U_PER_HIDDEN;
        if u_hidden == 0 || u_hidden > MAX_HIDDEN {
            return Err(format!("{}: CLRU1 u-head hidden {} out of range 1..={}", path, u_hidden, MAX_HIDDEN));
        }
        let stored_crc = u32::from_le_bytes(data[data.len() - 4..].try_into().unwrap());
        let actual_crc = crc32(&data[..data.len() - 4]);
        if stored_crc != actual_crc {
            return Err(format!("{}: CLRU1 crc32 mismatch (file {:08x}, computed {:08x}) — corrupt",
                               path, stored_crc, actual_crc));
        }

        // Basis (byte-identischer Champion) ueber die bestehende Format-Erkennung laden.
        // ACHTUNG: load_bytes resettet qb/wide_l1 — deshalb werden sie ERST DANACH gesetzt.
        self.load_bytes(&data[header_len..header_len + base_len], path)?;

        // Quantisierungs-Zustand aus dem Header uebernehmen + wide_l1-Autoschaltung:
        // der i16-madd-Pfad verlangt QA*max|w| <= 32767; darueber MUSS der i32-Pfad ran.
        self.qb = qb_file;
        if let Some(p) = self.params.as_ref() {
            // L2-Archs (eval_l2/eval_l2outbucket) rechnen mit der hartkodierten QB-Konstante,
            // nicht mit self.qb — ein fmt=2-File mit qb!=QB wuerde hier still falsch rechnen.
            // Hart ablehnen statt still falsch rechnen (Loader-Guard-Lektion d4d5206).
            if matches!(p.arch, NnueArch::L2Layer { .. } | NnueArch::L2OutBucket { .. }) && qb_file != QB {
                return Err(format!(
                    "{}: CLRU1 fmt=2 qb={} not supported for L2 arches (eval_l2* hardcodes QB={}) — refusing to load",
                    path, qb_file, QB));
            }
            let maxw = match &p.arch {
                NnueArch::SingleLayer { output_weights, .. } => {
                    output_weights.iter().map(|w| (*w as i32).abs()).max().unwrap_or(0)
                }
                NnueArch::SingleLayerOutBucket { output_weights, .. } => {
                    output_weights.iter().map(|w| (*w as i32).abs()).max().unwrap_or(0)
                }
                _ => 0, // L2-Archs nutzen screlu_dot nicht auf dem fmt=2-Pfad; qb bereits oben verifiziert
            };
            // Schranke des i32-Wide-Pfads (AVX-512, 4 Akkus): chunks*QA^2*max|w| < 2^31.
            let h = p.hidden_size as i64;
            let wide_bound = (i32::MAX as i64) / ((QA as i64 * QA as i64) * (h / 32).max(1));
            if maxw as i64 > wide_bound {
                return Err(format!(
                    "{}: CLRU1 fmt=2 max|output_w|={} exceeds wide-l1 accumulator bound {} (h={}) — refusing to load",
                    path, maxw, wide_bound, h));
            }
            if QA as i64 * maxw as i64 > 32767 {
                self.wide_l1 = true;
            }
        }

        let mut off = header_len + base_len;
        let mut f32s = |n: usize| -> Vec<f32> {
            let out = data[off..off + n * 4]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            off += n * 4;
            out
        };
        let w1 = f32s(2 * u_hidden * 32);
        let b1: [f32; 32] = f32s(32).try_into().unwrap();
        let w2: [f32; 32] = f32s(32).try_into().unwrap();
        let b2 = f32s(1)[0];
        let lut_u: [f32; 101] = f32s(101).try_into().unwrap();
        let lut_absv: [f32; 101] = f32s(101).try_into().unwrap();
        let lut_risk: [f32; 101] = f32s(101).try_into().unwrap();
        let hidden = self.params.as_ref().map(|p| p.hidden_size).unwrap_or(0);
        if hidden != u_hidden {
            return Err(format!("{}: CLRU1 u-head hidden {} != base hidden {} — refusing to load", path, u_hidden, hidden));
        }
        self.u_head = Some(Arc::new(UHead { w1, b1, w2, b2, lut_u, lut_absv, lut_risk }));
        Ok(())
    }

    /// u-Kopf-Forward (f32, Root-only): u = W2 . SCReLU(W1 . concat(scr(stm), scr(ntm)) + b1) + b2.
    /// Input = POST-SCReLU-Akku beider Perspektiven, STM-FIRST (clru1_export_doc F1) —
    /// anders als der v-Pfad (immer white-first + negate): u ist nicht antisymmetrisch.
    /// Engine-Akku ist i16 auf QA-Skala; Training war f32 mit clamp(x,0,1)^2 -> hier /QA.
    pub fn u_eval(&self, acc: &Accumulator, side: Color) -> Option<f32> {
        let uh = self.u_head.as_ref()?;
        let h = self.params.as_ref()?.hidden_size;
        let (stm, ntm) = if side == WHITE {
            (&acc.white[..h], &acc.black[..h])
        } else {
            (&acc.black[..h], &acc.white[..h])
        };
        let mut pre = uh.b1;
        let mut idx = 0usize;
        for half in [stm, ntm] {
            for &x in half.iter() {
                let c = (x.clamp(0, QA as i16) as f32) / QA as f32;
                let f = c * c;
                if f != 0.0 {
                    let row = &uh.w1[idx * 32..idx * 32 + 32];
                    for k in 0..32 {
                        pre[k] += row[k] * f;
                    }
                }
                idx += 1;
            }
        }
        let mut out = uh.b2;
        for k in 0..32 {
            let c = pre[k].clamp(0.0, 1.0);
            out += uh.w2[k] * c * c;
        }
        Some(out)
    }

    /// Perzentil-Rang [0,1] via 101-Punkt-Quantil-LUT (np.interp-aequivalent: an den
    /// Raendern geclampt, dazwischen linear).
    fn lut_rank(lut: &[f32; 101], x: f32) -> f32 {
        if x <= lut[0] {
            return 0.0;
        }
        if x >= lut[100] {
            return 1.0;
        }
        let (mut lo, mut hi) = (0usize, 100usize);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if lut[mid] <= x { lo = mid; } else { hi = mid; }
        }
        let span = lut[hi] - lut[lo];
        let frac = if span > 0.0 { (x - lut[lo]) / span } else { 0.0 };
        (lo as f32 + frac) / 100.0
    }

    /// and_lin-Risk (Phase-2-Final, bus_nnue #273): risk = rank(u) * (1 - rank(|v|)).
    /// absv_cp = |Root-Eval| in ROHEN Engine-cp (nnue.evaluate, STM) — LUT_absv ist in
    /// genau dieser Einheit gebaut (F2), KEINE Skalenkorrektur anwenden.
    /// Rueckgabe (risk, risk_pct); risk_pct in [0,100] ist das operative Flag (P75-Default).
    pub fn u_risk(&self, u: f32, absv_cp: f32) -> Option<(f32, f32)> {
        let uh = self.u_head.as_ref()?;
        // Default (aktuell/Live): (1 - rank(|v|)) — die ausgelieferte Formel, rankt NICHT (nnue #292).
        // URiskFixedFormula: rank(|v|) — der Fix, rankt e (+0,4745). Braucht lut_risk aus DIESER Formel.
        let rv = Self::lut_rank(&uh.lut_absv, absv_cp);
        let risk = Self::lut_rank(&uh.lut_u, u) * if self.urisk_fixed_formula { rv } else { 1.0 - rv };
        let pct = Self::lut_rank(&uh.lut_risk, risk) * 100.0;
        Some((risk, pct))
    }

    /// Zweistufen-Variante (01.08, bus_nnue #297-#299): statt eines globalen Produkts aus
    /// rank(u)*rank(|v|) getrennte Perzentile fuer |v|-Pool und u-Sieb — u traegt Signal nur
    /// KONDITIONAL, kein globaler Rankbeitrag (Cross-Track-Konvergenz mit nnue_train). Nutzt
    /// dieselben LUTs wie u_risk (kein neues Netz/Export noetig). Rueckgabe (pct_v, pct_u) je [0,100].
    pub fn u_risk_twostage(&self, u: f32, absv_cp: f32) -> Option<(f32, f32)> {
        let uh = self.u_head.as_ref()?;
        let pct_v = Self::lut_rank(&uh.lut_absv, absv_cp) * 100.0;
        let pct_u = Self::lut_rank(&uh.lut_u, u) * 100.0;
        Some((pct_v, pct_u))
    }

    /// Diagnose-Dump fuer den bullet-vs-Engine-Akku-Vergleich (bus_nnue #189):
    /// Koenige, Bucket/Flip je Perspektive, sortierte Feature-Index-Sets, Akku-Digest,
    /// erste Akku-Werte, u/v. Read-only, kein Play-Pfad.
    pub fn u_debug_dump(&self, pos: &Position) -> String {
        let params = self.params.as_ref().unwrap();
        let h = params.hidden_size;
        let stride = params.features_per_bucket;
        let wk = pos.king_sq(WHITE);
        let bk = pos.king_sq(BLACK);
        let (w_boff, w_flip) = king_bucket_info_with_stride(wk, stride);
        let (b_boff, b_flip) = king_bucket_info_with_stride(bk, stride);
        let mut w_idx: Vec<usize> = Vec::new();
        let mut b_idx: Vec<usize> = Vec::new();
        for color_idx in 0..2 {
            let color = if color_idx == 0 { WHITE } else { BLACK };
            for pt_idx in 0..6 {
                let pt = [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING][pt_idx];
                let mut pieces = pos.pieces[pt_idx] & pos.colors[color_idx];
                while pieces != 0 {
                    let sq = pop_lsb(&mut pieces);
                    w_idx.push(feature_index_bucketed(color, pt, sq, WHITE, w_boff, w_flip));
                    b_idx.push(feature_index_bucketed(color, pt, sq, BLACK, b_boff, b_flip));
                }
            }
        }
        w_idx.sort_unstable();
        b_idx.sort_unstable();
        let mut acc = Accumulator::new();
        self.refresh(pos, &mut acc);
        let digest = |half: &[i16]| -> (i64, i64) {
            let sum: i64 = half.iter().map(|&x| x as i64).sum();
            let mut fnv: i64 = 0xcbf2_9ce4_8422_2325u64 as i64;
            for &x in half {
                fnv = fnv.wrapping_mul(0x100_0000_01b3).wrapping_add(x as i64);
            }
            (sum, fnv)
        };
        let (ws, wh) = digest(&acc.white[..h]);
        let (bs, bh) = digest(&acc.black[..h]);
        let bucket = crate::nnue::output_bucket_for_occupied(
            crate::bitboard::popcount(pos.occupancy()));
        let v = self.evaluate(&acc, pos.side, bucket);
        let u = self.u_eval(&acc, pos.side);
        let mut s = String::new();
        s.push_str(&format!("stm={}\n", if pos.side == WHITE { "w" } else { "b" }));
        s.push_str(&format!("wk={} bk={} | white_persp: bucket_off={} flip={} | black_persp: bucket_off={} flip={}\n",
                            wk, bk, w_boff, w_flip, b_boff, b_flip));
        s.push_str(&format!("BUCKET_LAYOUT[wk]={} BUCKET_LAYOUT[bk^56 nach persp-map]: siehe flip\n",
                            BUCKET_LAYOUT[wk as usize]));
        s.push_str(&format!("features_per_bucket(stride)={} n_features={}\n", stride, w_idx.len()));
        s.push_str(&format!("white_persp_feature_indices_sorted={:?}\n", w_idx));
        s.push_str(&format!("black_persp_feature_indices_sorted={:?}\n", b_idx));
        s.push_str(&format!("acc_white[0..16]={:?}\n", &acc.white[..16]));
        s.push_str(&format!("acc_black[0..16]={:?}\n", &acc.black[..16]));
        s.push_str(&format!("acc_white sum={} fnv={:x} | acc_black sum={} fnv={:x}\n", ws, wh, bs, bh));
        s.push_str(&format!("v_engine_cp(stm)={} | u_engine={:?}\n", v, u));
        s
    }

    /// DEBUG: liefert die sortierten Feature-Index-Listen (slot1=Weiss-Sicht, slot2=Schwarz-Sicht)
    /// UNTER DER AKTUELLEN KONVENTION (train_faithful/stm_coherent/champion) — spiegelt exakt die
    /// Bucket-Schluessel- und Flip-Logik von refresh(). Fuer die Referenz-Gegenprobe (nnue #280).
    pub fn debug_feature_indices(&self, pos: &Position) -> (Vec<usize>, Vec<usize>) {
        let params = self.params.as_ref().unwrap();
        let stride = params.features_per_bucket;
        let wk = pos.king_sq(WHITE);
        let bk = pos.king_sq(BLACK);
        let (white_key, black_key) = if self.train_faithful {
            if pos.side == WHITE { (wk, bk) } else { (bk, wk) }
        } else if self.stm_coherent {
            (wk, mirror_sq(bk))
        } else {
            (wk, bk)
        };
        let (w_boff, w_flip) = king_bucket_info_with_stride(white_key, stride);
        let (b_boff, b_flip) = king_bucket_info_with_stride(black_key, stride);
        let (mut w, mut b) = (Vec::new(), Vec::new());
        for color_idx in 0..2 {
            let color = if color_idx == 0 { WHITE } else { BLACK };
            for pt_idx in 0..6 {
                let pt = [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING][pt_idx];
                let mut pieces = pos.pieces[pt_idx] & pos.colors[color_idx];
                while pieces != 0 {
                    let sq = pop_lsb(&mut pieces);
                    w.push(feature_index_bucketed(color, pt, sq, WHITE, w_boff, w_flip));
                    b.push(feature_index_bucketed(color, pt, sq, BLACK, b_boff, b_flip));
                }
            }
        }
        w.sort_unstable();
        b.sort_unstable();
        (w, b)
    }

    pub fn refresh(&self, pos: &Position, acc: &mut Accumulator) {
        let params = self.params.as_ref().unwrap();
        let h = params.hidden_size;
        let simd = self.simd;

        if params.num_buckets > 1 {
            // Bucketed: compute king bucket info for each perspective (stride depends on layout)
            let stride = params.features_per_bucket;
            let wk = pos.king_sq(WHITE);
            let bk = pos.king_sq(BLACK);
            // RAW black king bucket for ALL arches. The corpus stores opp_ksq raw (nnue #259:
            // record vs FEN-parse byte-diff proved the nets were trained on the raw bucket; the
            // bulletformat FEN-parser's ^56 was the source of eval_raw_output's material-blindness).
            // The morning "bk^56 fix" was calibrated to that buggy FEN reference — reverted.
            //
            // STM-COHERENT (arch-gate, Default aus): der Schwarz-Strom sieht seinen eigenen
            // Koenig im eigenen Frame → Bucket ueber mirror_sq(bk) (^56). Der Weiss-Strom
            // bleibt roh. Muss zum geteilten Modul bullet/examples/clrsrc_stmcoh_input.rs
            // passen (b_key = black_k ^ 56). Champion-Pfad (stm_coherent=false) unveraendert.
            // TRAIN-FAITHFUL (arch-gate, Default aus): Bucket folgt dem ZUGRECHT — slot1(Weiss-Strom)
            // = stm_k, slot2(Schwarz-Strom) = nstm_k. Bei Schwarz am Zug bekommt der WEISSE Strom den
            // Bucket des SCHWARZEN Koenigs — sieht schraeg aus, ist aber exakt die Trainings-Konvention
            // (bullet ChessBucketsMirrored: get(our_ksq), nnue #279). NICHT geradeziehen.
            let (white_key, black_key) = if self.train_faithful {
                if pos.side == WHITE { (wk, bk) } else { (bk, wk) }
            } else if self.stm_coherent {
                (wk, mirror_sq(bk))
            } else {
                (wk, bk)
            };
            let (w_boff, w_flip) = king_bucket_info_with_stride(white_key, stride);
            let (b_boff, b_flip) = king_bucket_info_with_stride(black_key, stride);
            acc.white_kb = (w_boff, w_flip);
            acc.black_kb = (b_boff, b_flip);

            // Collect feature indices for both perspectives, then apply
            // chunk-major fan-in (bias→register→add N→store once per H-chunk).
            // Bound: 32 pieces + up to 128 threat squares per perspective = 160.
            const MAX_FEATURES: usize = 192;
            let mut w_indices = [0usize; MAX_FEATURES];
            let mut b_indices = [0usize; MAX_FEATURES];
            let mut n = 0;

            for color_idx in 0..2 {
                let color = if color_idx == 0 { WHITE } else { BLACK };
                for pt_idx in 0..6 {
                    let pt = [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING][pt_idx];
                    let mut pieces = pos.pieces[pt_idx] & pos.colors[color_idx];
                    while pieces != 0 {
                        let sq = pop_lsb(&mut pieces);
                        w_indices[n] = feature_index_bucketed(color, pt, sq, WHITE, w_boff, w_flip);
                        b_indices[n] = feature_index_bucketed(color, pt, sq, BLACK, b_boff, b_flip);
                        n += 1;
                    }
                }
            }

            // V0 Threats: per-color attack bitboards → up to 128 threat features per perspective.
            if params.has_threats {
                let w_atk = crate::attacks::attacks_by_color(&pos.pieces, &pos.colors, WHITE);
                let b_atk = crate::attacks::attacks_by_color(&pos.pieces, &pos.colors, BLACK);
                for (atk_bb, atk_color) in [(w_atk, WHITE), (b_atk, BLACK)] {
                    let mut a = atk_bb;
                    while a != 0 {
                        let sq = pop_lsb(&mut a);
                        w_indices[n] = threat_feature_index_bucketed(atk_color, sq, WHITE, w_boff, w_flip);
                        b_indices[n] = threat_feature_index_bucketed(atk_color, sq, BLACK, b_boff, b_flip);
                        n += 1;
                    }
                }
            }

            refresh_fanin(&mut acc.white, &params.feature_biases, &params.feature_weights, &w_indices[..n], h, simd);
            refresh_fanin(&mut acc.black, &params.feature_biases, &params.feature_weights, &b_indices[..n], h, simd);
        } else {
            acc.white[..h].copy_from_slice(&params.feature_biases[..h]);
            acc.black[..h].copy_from_slice(&params.feature_biases[..h]);
            // Unbucketed: original path
            for color_idx in 0..2 {
                let color = if color_idx == 0 { WHITE } else { BLACK };
                for pt_idx in 0..6 {
                    let pt = [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING][pt_idx];
                    let mut pieces = pos.pieces[pt_idx] & pos.colors[color_idx];
                    while pieces != 0 {
                        let sq = pop_lsb(&mut pieces);
                        let w_idx = feature_index(color, pt, sq, WHITE);
                        let b_idx = feature_index(color, pt, sq, BLACK);
                        let fw = &params.feature_weights[w_idx];
                        let fb = &params.feature_weights[b_idx];
                        vec_add_i16(&mut acc.white, fw, h, simd);
                        vec_add_i16(&mut acc.black, fb, h, simd);
                    }
                }
            }
        }

        acc.computed = true;
    }

    /// Compute accumulator via the Finny table: on a cache hit for this
    /// (perspective, king-bucket, mirror) slot, diff the board's current piece
    /// bitboards against the bitboards snapshotted at the slot's last write and
    /// apply only the delta; on a miss, rebuild from scratch (as an adds-only
    /// batch apply) and populate the slot. Bit-identical to `refresh()`.
    ///
    /// Caller must gate on `is_bucketed() && !needs_full_refresh_per_move()` —
    /// that excludes train_faithful, has_threats, and L2OutBucket, so this
    /// function only ever needs to replicate refresh()'s champion-default vs.
    /// stm_coherent key derivation (never the train_faithful branch, which
    /// swaps keys with side-to-move and is unreachable here).
    pub fn refresh_via_finny(&self, pos: &Position, table: &mut FinnyTable, acc: &mut Accumulator) {
        let params = self.params.as_ref().unwrap();
        let h = params.hidden_size;
        let simd = self.simd;
        let stride = params.features_per_bucket;

        let wk = pos.king_sq(WHITE);
        let bk = pos.king_sq(BLACK);
        // Mirrors refresh()'s key derivation (nnue.rs, `if self.train_faithful {...}
        // else if self.stm_coherent {...} else {...}`) minus the train_faithful arm,
        // which the caller's gate already excludes.
        let black_key = if self.stm_coherent { mirror_sq(bk) } else { bk };

        let (w_boff, w_flip) = king_bucket_info_with_stride(wk, stride);
        let (b_boff, b_flip) = king_bucket_info_with_stride(black_key, stride);
        acc.white_kb = (w_boff, w_flip);
        acc.black_kb = (b_boff, b_flip);

        let w_raw_bucket = BUCKET_LAYOUT[wk as usize];
        let b_raw_bucket = BUCKET_LAYOUT[black_key as usize];
        let w_mirror = if w_flip != 0 { 1 } else { 0 };
        let b_mirror = if b_flip != 0 { 1 } else { 0 };
        let w_idx = FinnyTable::slot_index(WHITE, w_raw_bucket, w_mirror);
        let b_idx = FinnyTable::slot_index(BLACK, b_raw_bucket, b_mirror);

        finny_refresh_slot(&mut table.entries[w_idx], pos, WHITE, w_boff, w_flip, h, simd, &params.feature_weights, &params.feature_biases);
        acc.white[..h].copy_from_slice(&table.entries[w_idx].acc[..h]);

        finny_refresh_slot(&mut table.entries[b_idx], pos, BLACK, b_boff, b_flip, h, simd, &params.feature_weights, &params.feature_biases);
        acc.black[..h].copy_from_slice(&table.entries[b_idx].acc[..h]);

        acc.computed = true;
    }

    /// Returns true if this is a bucketed network
    #[inline]
    pub fn is_bucketed(&self) -> bool {
        self.params.as_ref().map_or(false, |p| p.num_buckets > 1)
    }

    /// V0 Threats: any move can change attack bitboards (discovered/blocked sliders, moved-piece attacks).
    /// For correctness we full-refresh every position; incremental update is a V1+ task.
    #[inline]
    pub fn needs_full_refresh_per_move(&self) -> bool {
        // train_faithful: der Bucket-Schluessel folgt dem Zugrecht (slot1=stm_k) und wechselt damit
        // JEDEN Halbzug → die inkrementellen Akkus (stabil pro Farbe) sind ungueltig → Voll-Refresh
        // pro Zug erzwingen. Korrekt, aber NPS-Kosten (Test-relevant, s. Feld-Doku train_faithful).
        if self.train_faithful {
            return true;
        }
        self.params.as_ref().map_or(false, |p| {
            // L2OutBucket now uses the raw black bucket (consistent with the incremental king-move
            // trigger), so incremental would be correct — but the deep tail is an experimental arch
            // and full-refresh-per-move is a cheap safety guarantee (fixed-nodes tests are speed-neutral).
            p.has_threats || matches!(p.arch, NnueArch::L2OutBucket { .. })
        })
    }

    /// Incrementally update accumulator from parent using a delta.
    /// For bucketed nets with king moves, caller must use refresh() instead.
    pub fn update_inc(&self, parent: &Accumulator, child: &mut Accumulator, delta: &FeatureDelta) {
        let params = self.params.as_ref().unwrap();
        let h = params.hidden_size;
        let simd = self.simd;

        // Fast path: a simple quiet move (1 feature removed, 1 added) fuses the
        // copy + sub + add 3-pass sequence into a single pass per half. Bit-identical
        // (same per-lane op order). Quiet moves dominate the tree, so this is the hot case.
        if delta.n_removed == 1 && delta.n_added == 1 {
            let (w_rm, b_rm, w_add, b_add) = if params.num_buckets > 1 {
                let (w_boff, w_flip) = parent.white_kb;
                let (b_boff, b_flip) = parent.black_kb;
                let (rw, rb) = delta.removed[0];
                let (aw, ab) = delta.added[0];
                (w_boff + (rw ^ w_flip), b_boff + (rb ^ b_flip),
                 w_boff + (aw ^ w_flip), b_boff + (ab ^ b_flip))
            } else {
                let (rw, rb) = delta.removed[0];
                let (aw, ab) = delta.added[0];
                (rw, rb, aw, ab)
            };
            child.white_kb = parent.white_kb;
            child.black_kb = parent.black_kb;
            vec_add_sub_i16(&mut child.white, &parent.white, &params.feature_weights[w_add], &params.feature_weights[w_rm], h, simd);
            vec_add_sub_i16(&mut child.black, &parent.black, &params.feature_weights[b_add], &params.feature_weights[b_rm], h, simd);
            child.computed = true;
            return;
        }

        // Fast path: a capture (2 removed, 1 added — moving piece's from-square and the
        // captured piece both leave, the moving piece arrives). Covers plain, en-passant,
        // and promotion captures. Fuses copy+sub+sub+add into one pass. Bit-identical.
        if delta.n_removed == 2 && delta.n_added == 1 {
            let (w_rm0, b_rm0, w_rm1, b_rm1, w_add, b_add) = if params.num_buckets > 1 {
                let (w_boff, w_flip) = parent.white_kb;
                let (b_boff, b_flip) = parent.black_kb;
                let (rw0, rb0) = delta.removed[0];
                let (rw1, rb1) = delta.removed[1];
                let (aw, ab) = delta.added[0];
                (w_boff + (rw0 ^ w_flip), b_boff + (rb0 ^ b_flip),
                 w_boff + (rw1 ^ w_flip), b_boff + (rb1 ^ b_flip),
                 w_boff + (aw ^ w_flip), b_boff + (ab ^ b_flip))
            } else {
                let (rw0, rb0) = delta.removed[0];
                let (rw1, rb1) = delta.removed[1];
                let (aw, ab) = delta.added[0];
                (rw0, rb0, rw1, rb1, aw, ab)
            };
            child.white_kb = parent.white_kb;
            child.black_kb = parent.black_kb;
            vec_add_sub_sub_i16(&mut child.white, &parent.white, &params.feature_weights[w_add], &params.feature_weights[w_rm0], &params.feature_weights[w_rm1], h, simd);
            vec_add_sub_sub_i16(&mut child.black, &parent.black, &params.feature_weights[b_add], &params.feature_weights[b_rm0], &params.feature_weights[b_rm1], h, simd);
            child.computed = true;
            return;
        }

        // General path (castling, double-add cases): copy then apply each feature.
        child.white[..h].copy_from_slice(&parent.white[..h]);
        child.black[..h].copy_from_slice(&parent.black[..h]);

        if params.num_buckets > 1 {
            // Bucketed incremental update: use parent's king bucket info
            let (w_boff, w_flip) = parent.white_kb;
            let (b_boff, b_flip) = parent.black_kb;
            child.white_kb = parent.white_kb;
            child.black_kb = parent.black_kb;

            for k in 0..delta.n_removed {
                let (base_w, base_b) = delta.removed[k];
                let w_idx = w_boff + (base_w ^ w_flip);
                let b_idx = b_boff + (base_b ^ b_flip);
                let fw = &params.feature_weights[w_idx];
                let fb = &params.feature_weights[b_idx];
                vec_sub_i16(&mut child.white, fw, h, simd);
                vec_sub_i16(&mut child.black, fb, h, simd);
            }

            for k in 0..delta.n_added {
                let (base_w, base_b) = delta.added[k];
                let w_idx = w_boff + (base_w ^ w_flip);
                let b_idx = b_boff + (base_b ^ b_flip);
                let fw = &params.feature_weights[w_idx];
                let fb = &params.feature_weights[b_idx];
                vec_add_i16(&mut child.white, fw, h, simd);
                vec_add_i16(&mut child.black, fb, h, simd);
            }
        } else {
            // Unbucketed: original path
            for k in 0..delta.n_removed {
                let (w_idx, b_idx) = delta.removed[k];
                let fw = &params.feature_weights[w_idx];
                let fb = &params.feature_weights[b_idx];
                vec_sub_i16(&mut child.white, fw, h, simd);
                vec_sub_i16(&mut child.black, fb, h, simd);
            }

            for k in 0..delta.n_added {
                let (w_idx, b_idx) = delta.added[k];
                let fw = &params.feature_weights[w_idx];
                let fb = &params.feature_weights[b_idx];
                vec_add_i16(&mut child.white, fw, h, simd);
                vec_add_i16(&mut child.black, fb, h, simd);
            }
        }

        child.computed = true;
    }

    /// Copy parent accumulator (for null moves). Only copies the active hidden
    /// range (`hidden_size`), leaving the unused tail of MAX_HIDDEN untouched —
    /// 33% less memory traffic for H=768 nets.
    pub fn copy_acc(&self, parent: &Accumulator, child: &mut Accumulator) {
        let h = self.params.as_ref().unwrap().hidden_size;
        child.white[..h].copy_from_slice(&parent.white[..h]);
        child.black[..h].copy_from_slice(&parent.black[..h]);
        child.white_kb = parent.white_kb;
        child.black_kb = parent.black_kb;
        child.computed = parent.computed;
    }

    /// Forward pass — dispatches to single-layer or L2 architecture.
    /// Bullet convention: l1 "STM" weights trained with white=[0,384) features (= acc.white),
    /// l1 "NTM" weights trained with black=[0,384) mirrored features (= acc.black).
    /// Always pass (acc.white, acc.black) to match training order; negate for black STM.
    pub fn evaluate(&self, acc: &Accumulator, side: Color, output_bucket: usize) -> i32 {
        let params = self.params.as_ref().unwrap();
        let h = params.hidden_size;

        let white_half = &acc.white[..h];
        let black_half = &acc.black[..h];

        // Deep-tail L2OutBucket: the SAME convention as the champion — RAW black bucket + white-
        // first + negate-for-black. EMPIRICALLY established (stm-first feeding BREAKS the tail 0-61,
        // white-negate plays -201; raw-bk material-sane, bk^56 blind) AND now mechanically SOLVED
        // (Gate closed, nnue #263): the corpus board is ABSOLUTE — occ/pcs white-relative,
        // colour-0 = white, never mirrored; ksq/opp_ksq store the STM/NSTM king RAW (bytes 27/28,
        // STM-bit byte 29). Chess768's stm-stream takes colour-0=white as own side, so the net
        // output is white-relative → the engine negates for black-to-move. The earlier "~37% match
        // neither / not white-relative" (nnue #260) was a MISMEASUREMENT (ksq compared vs colour-0
        // king instead of the STM king); the corpus is 100% uniform (12 files + 4 shards, 0 outliers).
        if let NnueArch::L2OutBucket { l1_weights, l1_biases, l2_weights, l2_biases, l3_weights, l3_biases } = &params.arch {
            let bucket = output_bucket.min(NUM_OUTPUT_BUCKETS - 1);
            let raw = self.eval_l2outbucket(white_half, black_half, l1_weights, l1_biases,
                                            l2_weights, l2_biases, l3_weights, l3_biases, bucket, h);
            return if side == WHITE { raw } else { -raw };
        }

        // Single-layer / outbucket / L2 champion path: always white-first, negate for black.
        // This is the convention these nets were trained/exported under and is empirically
        // correct for them — the bullet-canonical "stm-first + bk^56" convention LOST 0-169
        // vs this one on the champion cf576f64 (convention SPRT 25.07). Do NOT "fix" it.
        //
        // STM-COHERENT (arch-gate, Default aus): der stm-Strom ist die Perspektive der
        // ZUGPARTEI (Standard-NNUE). Bei Schwarz am Zug werden die Haelften getauscht und
        // die Ausgabe NICHT negiert (das Label ist STM-relativ, das Vorzeichen steckt schon
        // in der Stromordnung). Muss zu clrsrc_stmcoh_input.rs (f(black,white) bei stm_black)
        // passen. Champion (first=white,second=black,negieren) bleibt bit-identisch.
        let (first_half, second_half) = if self.stm_coherent && side == BLACK {
            (black_half, white_half)
        } else {
            (white_half, black_half)
        };
        let raw = match &params.arch {
            NnueArch::SingleLayer { output_weights, output_bias } => {
                self.eval_single(first_half, second_half, output_weights, *output_bias, h)
            }
            NnueArch::SingleLayerOutBucket { output_weights, output_biases } => {
                let bucket = output_bucket.min(NUM_OUTPUT_BUCKETS - 1);
                let off = bucket * 2 * h;
                let w = &output_weights[off..off + 2 * h];
                self.eval_single(first_half, second_half, w, output_biases[bucket], h)
            }
            NnueArch::L2Layer { l1_weights, l1_biases, l2_weights, l2_bias } => {
                self.eval_l2(first_half, second_half, l1_weights, l1_biases, l2_weights, *l2_bias)
            }
            NnueArch::L2OutBucket { .. } => unreachable!("handled above"),
        };
        // stmcoh + train_faithful: KEIN negate (Label bzw. Trainings-Konvention liefern das
        // Vorzeichen direkt). Champion (Default): white-relativ → negieren bei Schwarz.
        if self.stm_coherent || self.train_faithful {
            raw
        } else if side == WHITE {
            raw
        } else {
            -raw
        }
    }

    /// Single-layer: SCReLU(acc) → dot product → centipawns
    #[inline]
    fn eval_single(&self, stm: &[i16], nstm: &[i16],
                   output_weights: &[i16], output_bias: i16, h: usize) -> i32 {
        let mut output = screlu_dot(stm, nstm, output_weights, h, self.simd, self.wide_l1);

        // SCReLU output is QA² scale, weights are qb scale → product at QA²*qb
        // Divide by QA → QA*qb scale. qb kommt vom geladenen Netz (fmt=2-Header,
        // Legacy = QB-Konstante) — Live-Pfad bit-unveraendert.
        output /= QA as i64;
        output += output_bias as i64;

        ((output * NNUE_SCALE as i64) / (QA as i64 * self.qb as i64)) as i32
    }

    /// L2 architecture: SCReLU(acc) → L1(1024→32) → SCReLU → L2(32→1) → centipawns
    ///
    /// Quantization flow:
    ///   L0 acc:       i16 at QA scale
    ///   SCReLU(L0):   i32 at QA² scale
    ///   L1 dot:       i64 at QA²*QB scale → /QA → QA*QB scale → +bias(QA*QB)
    ///   Rescale:      /QB → QA scale (i16 range)
    ///   SCReLU(L1):   i32 at QA² scale (same pattern as L0!)
    ///   L2 dot:       i64 at QA²*QB scale → /QA → QA*QB scale → +bias(QA*QB)
    ///   Final:        * SCALE / (QA*QB) → centipawns
    #[inline]
    fn eval_l2(&self, stm: &[i16], nstm: &[i16],
               l1_weights: &[[i16; L2_SIZE]], l1_biases: &[i16; L2_SIZE],
               l2_weights: &[i16; L2_SIZE], l2_bias: i16) -> i32 {
        let _ = self; // L2 path stays scalar for now (not used by current bucketed nets)

        // ---- L1: (1024 → L2_SIZE) ----
        // Input-major loop: compute SCReLU ONCE per input, accumulate across all outputs.
        // This is 32x fewer SCReLU calls and cache-friendly for l1_weights[i][0..L2_SIZE].
        let mut l1_sums = [0i64; L2_SIZE];

        // STM half
        let h = stm.len();
        for i in 0..h {
            let s = screlu(stm[i]) as i64;
            let w = &l1_weights[i];
            for j in 0..L2_SIZE {
                l1_sums[j] += s * w[j] as i64;
            }
        }
        // NSTM half
        for i in 0..h {
            let s = screlu(nstm[i]) as i64;
            let w = &l1_weights[h + i];
            for j in 0..L2_SIZE {
                l1_sums[j] += s * w[j] as i64;
            }
        }

        // ---- L2: (L2_SIZE → 1) ----
        // Normalize L1, apply SCReLU, and dot with L2 weights in one pass
        let mut output: i64 = 0;
        for j in 0..L2_SIZE {
            // QA²*QB → /QA → QA*QB, + bias(QA*QB), /QB → QA scale
            let sum = l1_sums[j] / QA as i64 + l1_biases[j] as i64;
            let rescaled = (sum / QB as i64).clamp(-32768, 32767) as i16;
            output += screlu(rescaled) as i64 * l2_weights[j] as i64;
        }

        // QA²*QB → /QA → QA*QB, + bias at QA*QB, scale to centipawns
        output /= QA as i64;
        output += l2_bias as i64;

        ((output * NNUE_SCALE as i64) / (QA as i64 * QB as i64)) as i32
    }

    /// Deep-tail forward (Tail-Umbau, 4_multi_layer topology), white-relative raw*SCALE.
    ///
    /// 1. crelu(acc) then pairwise_mul (first half × second half) per perspective:
    ///    h → h/2 each side, concat → hl1[h] at QA² scale (int).
    /// 2. l1(h→8*16), select bucket → 16 outputs; dequant by QA²·QB (l1w is i8*QB, hl1 is QA²)
    ///    + l1b(f32); screlu_f.
    /// 3. l2(16→8*32), select bucket → 32; + l2b; screlu_f.
    /// 4. l3(32→8), select bucket → 1; + l3b; * SCALE → centipawns (white-relative).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_l2outbucket(&self, stm: &[i16], nstm: &[i16],
                        l1w: &[i16], l1b: &[f32], l2w: &[f32], l2b: &[f32],
                        l3w: &[f32], l3b: &[f32], bkt: usize, h: usize) -> i32 {
        let _ = self;
        let half = h / 2;
        // bullet's `.transpose()` in save_format turns the native affine ([in][out]) into a flat
        // OUTPUT-major [out][in] layout: element (out, in) = w[out*n_in + in]. Verified byte-exact
        // — quantised.bin l{1,2,3}w == transpose(raw.bin native) to mean|err|=0 (25.07). So each
        // output row is contiguous; the bucket-slice picks rows out ∈ [bkt*w .. bkt*w+w].
        // Dequant: hl1 is QA² scale, l1w is L1_QB scale → divide by QA²·L1_QB.
        let denom = (QA as f32) * (QA as f32) * (L1_QB as f32);

        // ---- 1. crelu + pairwise_mul → hl1[h] (QA² scale, i64) ----
        let mut hl1 = [0i64; MAX_HIDDEN];
        for j in 0..half {
            let a = (stm[j] as i32).clamp(0, QA) as i64;
            let c = (stm[j + half] as i32).clamp(0, QA) as i64;
            hl1[j] = a * c;
        }
        for j in 0..half {
            let a = (nstm[j] as i32).clamp(0, QA) as i64;
            let c = (nstm[j + half] as i32).clamp(0, QA) as i64;
            hl1[half + j] = a * c;
        }

        // ---- 2. l1: h → L2_SIZE (bucket slice), dequant + bias + screlu_f ----
        // l1w output-major [out=128][in=h] i16*L1_QB: row wcol = l1w[wcol*h .. wcol*h+h]
        let mut hl2 = [0f32; L2_SIZE];
        for o in 0..L2_SIZE {
            let wcol = bkt * L2_SIZE + o;
            let base = wcol * h;
            let mut acc = 0i64;
            for (in_idx, &hv) in hl1[..h].iter().enumerate() {
                acc += hv * l1w[base + in_idx] as i64;
            }
            hl2[o] = screlu_f(acc as f32 / denom + l1b[wcol]);
        }

        // ---- 3. l2: L2_SIZE → L3_SIZE (bucket slice) + bias + screlu_f ----
        // l2w output-major [out=256][in=16]: row wcol = l2w[wcol*L2_SIZE .. +L2_SIZE]
        let mut hl3 = [0f32; L3_SIZE];
        for o in 0..L3_SIZE {
            let wcol = bkt * L3_SIZE + o;
            let base = wcol * L2_SIZE;
            let mut acc = 0f32;
            for k in 0..L2_SIZE {
                acc += hl2[k] * l2w[base + k];
            }
            hl3[o] = screlu_f(acc + l2b[wcol]);
        }

        // ---- 4. l3: L3_SIZE → 1 (bucket) + bias, scale to centipawns ----
        // l3w output-major [out=8][in=32]: row bkt = l3w[bkt*L3_SIZE .. +L3_SIZE]
        let mut out = 0f32;
        let l3_base = bkt * L3_SIZE;
        for k in 0..L3_SIZE {
            out += hl3[k] * l3w[l3_base + k];
        }
        out += l3b[bkt];

        (out * NNUE_SCALE as f32).round() as i32
    }
}

// =============================================================================
// SIMD: AVX-512 / AVX2 fast paths for the NNUE hot loops.
//
// Bit-identical to the scalar implementation: integer arithmetic, same
// operation order per output lane. The horizontal sum at the end of
// `screlu_dot` is the only place reduction order matters, and since
// integer addition is associative no value diverges from the scalar path.
// =============================================================================

#[inline(always)]
fn vec_add_i16(dst: &mut [i16], src: &[i16], h: usize, simd: SimdImpl) {
    debug_assert!(dst.len() >= h && src.len() >= h);
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx512 => unsafe { vec_add_i16_avx512(dst, src, h) },
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx2 => unsafe { vec_add_i16_avx2(dst, src, h) },
        _ => {
            for j in 0..h { dst[j] = dst[j].wrapping_add(src[j]); }
        }
    }
}

#[inline(always)]
fn vec_sub_i16(dst: &mut [i16], src: &[i16], h: usize, simd: SimdImpl) {
    debug_assert!(dst.len() >= h && src.len() >= h);
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx512 => unsafe { vec_sub_i16_avx512(dst, src, h) },
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx2 => unsafe { vec_sub_i16_avx2(dst, src, h) },
        _ => {
            for j in 0..h { dst[j] = dst[j].wrapping_sub(src[j]); }
        }
    }
}

/// Fused `dst = parent - rm + add` in a single pass (no copy, no child reload).
/// Replaces the copy+sub+add 3-pass sequence for a simple quiet move. The op order
/// (sub then add) mirrors the unfused path's intermediate exactly, so the result —
/// and any i16 wrapping — is bit-identical.
#[inline(always)]
fn vec_add_sub_i16(dst: &mut [i16], parent: &[i16], add: &[i16], rm: &[i16], h: usize, simd: SimdImpl) {
    debug_assert!(dst.len() >= h && parent.len() >= h && add.len() >= h && rm.len() >= h);
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx512 => unsafe { vec_add_sub_i16_avx512(dst, parent, add, rm, h) },
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx2 => unsafe { vec_add_sub_i16_avx2(dst, parent, add, rm, h) },
        _ => {
            for j in 0..h { dst[j] = parent[j] - rm[j] + add[j]; }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn vec_add_sub_i16_avx512(dst: &mut [i16], parent: &[i16], add: &[i16], rm: &[i16], h: usize) {
    use std::arch::x86_64::*;
    let chunks = h / 32;
    for c in 0..chunks {
        let off = c * 32;
        let p = _mm512_loadu_si512(parent.as_ptr().add(off) as *const _);
        let r = _mm512_loadu_si512(rm.as_ptr().add(off) as *const _);
        let a = _mm512_loadu_si512(add.as_ptr().add(off) as *const _);
        let res = _mm512_add_epi16(_mm512_sub_epi16(p, r), a);
        _mm512_storeu_si512(dst.as_mut_ptr().add(off) as *mut _, res);
    }
    for j in (chunks * 32)..h { dst[j] = parent[j] - rm[j] + add[j]; }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_add_sub_i16_avx2(dst: &mut [i16], parent: &[i16], add: &[i16], rm: &[i16], h: usize) {
    use std::arch::x86_64::*;
    let chunks = h / 16;
    for c in 0..chunks {
        let off = c * 16;
        let p = _mm256_loadu_si256(parent.as_ptr().add(off) as *const _);
        let r = _mm256_loadu_si256(rm.as_ptr().add(off) as *const _);
        let a = _mm256_loadu_si256(add.as_ptr().add(off) as *const _);
        let res = _mm256_add_epi16(_mm256_sub_epi16(p, r), a);
        _mm256_storeu_si256(dst.as_mut_ptr().add(off) as *mut _, res);
    }
    for j in (chunks * 16)..h { dst[j] = parent[j] - rm[j] + add[j]; }
}

/// Fused `dst = parent - rm0 - rm1 + add` in a single pass (capture: moving piece's
/// from-square + the captured piece both removed, moving piece's to-square added).
/// Same op order as the unfused copy+sub+sub+add path, so bit-identical.
#[inline(always)]
fn vec_add_sub_sub_i16(dst: &mut [i16], parent: &[i16], add: &[i16], rm0: &[i16], rm1: &[i16], h: usize, simd: SimdImpl) {
    debug_assert!(dst.len() >= h && parent.len() >= h && add.len() >= h && rm0.len() >= h && rm1.len() >= h);
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx512 => unsafe { vec_add_sub_sub_i16_avx512(dst, parent, add, rm0, rm1, h) },
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx2 => unsafe { vec_add_sub_sub_i16_avx2(dst, parent, add, rm0, rm1, h) },
        _ => {
            for j in 0..h { dst[j] = parent[j] - rm0[j] - rm1[j] + add[j]; }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn vec_add_sub_sub_i16_avx512(dst: &mut [i16], parent: &[i16], add: &[i16], rm0: &[i16], rm1: &[i16], h: usize) {
    use std::arch::x86_64::*;
    let chunks = h / 32;
    for c in 0..chunks {
        let off = c * 32;
        let p = _mm512_loadu_si512(parent.as_ptr().add(off) as *const _);
        let r0 = _mm512_loadu_si512(rm0.as_ptr().add(off) as *const _);
        let r1 = _mm512_loadu_si512(rm1.as_ptr().add(off) as *const _);
        let a = _mm512_loadu_si512(add.as_ptr().add(off) as *const _);
        let res = _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(p, r0), r1), a);
        _mm512_storeu_si512(dst.as_mut_ptr().add(off) as *mut _, res);
    }
    for j in (chunks * 32)..h { dst[j] = parent[j] - rm0[j] - rm1[j] + add[j]; }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_add_sub_sub_i16_avx2(dst: &mut [i16], parent: &[i16], add: &[i16], rm0: &[i16], rm1: &[i16], h: usize) {
    use std::arch::x86_64::*;
    let chunks = h / 16;
    for c in 0..chunks {
        let off = c * 16;
        let p = _mm256_loadu_si256(parent.as_ptr().add(off) as *const _);
        let r0 = _mm256_loadu_si256(rm0.as_ptr().add(off) as *const _);
        let r1 = _mm256_loadu_si256(rm1.as_ptr().add(off) as *const _);
        let a = _mm256_loadu_si256(add.as_ptr().add(off) as *const _);
        let res = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(p, r0), r1), a);
        _mm256_storeu_si256(dst.as_mut_ptr().add(off) as *mut _, res);
    }
    for j in (chunks * 16)..h { dst[j] = parent[j] - rm0[j] - rm1[j] + add[j]; }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn vec_add_i16_avx512(dst: &mut [i16], src: &[i16], h: usize) {
    use std::arch::x86_64::*;
    let chunks = h / 32;
    for c in 0..chunks {
        let off = c * 32;
        let a = _mm512_loadu_si512(dst.as_ptr().add(off) as *const _);
        let b = _mm512_loadu_si512(src.as_ptr().add(off) as *const _);
        let r = _mm512_add_epi16(a, b);
        _mm512_storeu_si512(dst.as_mut_ptr().add(off) as *mut _, r);
    }
    for j in (chunks * 32)..h { dst[j] = dst[j].wrapping_add(src[j]); }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn vec_sub_i16_avx512(dst: &mut [i16], src: &[i16], h: usize) {
    use std::arch::x86_64::*;
    let chunks = h / 32;
    for c in 0..chunks {
        let off = c * 32;
        let a = _mm512_loadu_si512(dst.as_ptr().add(off) as *const _);
        let b = _mm512_loadu_si512(src.as_ptr().add(off) as *const _);
        let r = _mm512_sub_epi16(a, b);
        _mm512_storeu_si512(dst.as_mut_ptr().add(off) as *mut _, r);
    }
    for j in (chunks * 32)..h { dst[j] = dst[j].wrapping_sub(src[j]); }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_add_i16_avx2(dst: &mut [i16], src: &[i16], h: usize) {
    use std::arch::x86_64::*;
    let chunks = h / 16;
    for c in 0..chunks {
        let off = c * 16;
        let a = _mm256_loadu_si256(dst.as_ptr().add(off) as *const _);
        let b = _mm256_loadu_si256(src.as_ptr().add(off) as *const _);
        let r = _mm256_add_epi16(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr().add(off) as *mut _, r);
    }
    for j in (chunks * 16)..h { dst[j] = dst[j].wrapping_add(src[j]); }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_sub_i16_avx2(dst: &mut [i16], src: &[i16], h: usize) {
    use std::arch::x86_64::*;
    let chunks = h / 16;
    for c in 0..chunks {
        let off = c * 16;
        let a = _mm256_loadu_si256(dst.as_ptr().add(off) as *const _);
        let b = _mm256_loadu_si256(src.as_ptr().add(off) as *const _);
        let r = _mm256_sub_epi16(a, b);
        _mm256_storeu_si256(dst.as_mut_ptr().add(off) as *mut _, r);
    }
    for j in (chunks * 16)..h { dst[j] = dst[j].wrapping_sub(src[j]); }
}

// Refresh fan-in (chunk-major): load biases into a register, accumulate N
// features for that chunk, store dst once per chunk. Saves N-1 dst loads and
// stores compared to the per-feature `vec_add` pattern. Function-preserving:
// integer add is associative, order does not matter.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn refresh_fanin_avx512(
    dst: &mut [i16],
    biases: &[i16],
    weights: &[[i16; MAX_HIDDEN]],
    indices: &[usize],
    h: usize,
) {
    use std::arch::x86_64::*;
    let chunks = h / 32;
    for c in 0..chunks {
        let off = c * 32;
        let mut acc = _mm512_loadu_si512(biases.as_ptr().add(off) as *const _);
        for &i in indices {
            let v = _mm512_loadu_si512(weights[i].as_ptr().add(off) as *const _);
            acc = _mm512_add_epi16(acc, v);
        }
        _mm512_storeu_si512(dst.as_mut_ptr().add(off) as *mut _, acc);
    }
    // Tail (h not divisible by 32) — scalar.
    let tail_start = chunks * 32;
    if tail_start < h {
        dst[tail_start..h].copy_from_slice(&biases[tail_start..h]);
        for &i in indices {
            for j in tail_start..h { dst[j] = dst[j].wrapping_add(weights[i][j]); }
        }
    }
}

#[inline]
fn refresh_fanin(
    dst: &mut [i16],
    biases: &[i16],
    weights: &[[i16; MAX_HIDDEN]],
    indices: &[usize],
    h: usize,
    simd: SimdImpl,
) {
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx512 => unsafe {
            refresh_fanin_avx512(dst, biases, weights, indices, h)
        },
        _ => {
            // Generic fallback: bias, then add each feature. Matches the
            // existing scalar / AVX-2 refresh path bit-for-bit (assoc. add).
            dst[..h].copy_from_slice(&biases[..h]);
            for &i in indices {
                vec_add_i16(dst, &weights[i], h, simd);
            }
        }
    }
}

// Finny-table batch apply: `dst = dst + Σ weights[adds] − Σ weights[subs]`.
// Used both for a Finny cache miss (adds = every current feature, subs =
// empty — the full rebuild is just "adds-only", no separate SIMD path) and a
// cache hit (adds/subs = the diffed delta since the slot's last write).
// Bit-identical regardless of add/sub order (i16 wrapping is modular/assoc.).
#[inline]
fn finny_batch_apply(
    dst: &mut [i16],
    weights: &[[i16; MAX_HIDDEN]],
    adds: &[usize],
    subs: &[usize],
    h: usize,
    simd: SimdImpl,
) {
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx512 => unsafe { finny_batch_apply_avx512(dst, weights, adds, subs, h) },
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx2 => unsafe { finny_batch_apply_avx2(dst, weights, adds, subs, h) },
        _ => {
            for &i in adds {
                vec_add_i16(dst, &weights[i], h, simd);
            }
            for &i in subs {
                vec_sub_i16(dst, &weights[i], h, simd);
            }
        }
    }
}

// Chunk-major: load dst once, accumulate all adds/subs for that chunk in a
// register, store once. Same idiom as `refresh_fanin_avx512`, extended to
// also subtract (register-tiling à la coda's REGS/CHUNK scheme is a possible
// follow-up if SPRT/NPS evidence shows the per-chunk load/store here matters —
// hit-path adds/subs lists are typically 1-4 entries, so it's not expected to).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn finny_batch_apply_avx512(
    dst: &mut [i16],
    weights: &[[i16; MAX_HIDDEN]],
    adds: &[usize],
    subs: &[usize],
    h: usize,
) {
    use std::arch::x86_64::*;
    let chunks = h / 32;
    for c in 0..chunks {
        let off = c * 32;
        let mut acc = _mm512_loadu_si512(dst.as_ptr().add(off) as *const _);
        for &i in adds {
            let v = _mm512_loadu_si512(weights[i].as_ptr().add(off) as *const _);
            acc = _mm512_add_epi16(acc, v);
        }
        for &i in subs {
            let v = _mm512_loadu_si512(weights[i].as_ptr().add(off) as *const _);
            acc = _mm512_sub_epi16(acc, v);
        }
        _mm512_storeu_si512(dst.as_mut_ptr().add(off) as *mut _, acc);
    }
    let tail_start = chunks * 32;
    if tail_start < h {
        for &i in adds {
            for j in tail_start..h { dst[j] = dst[j].wrapping_add(weights[i][j]); }
        }
        for &i in subs {
            for j in tail_start..h { dst[j] = dst[j].wrapping_sub(weights[i][j]); }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn finny_batch_apply_avx2(
    dst: &mut [i16],
    weights: &[[i16; MAX_HIDDEN]],
    adds: &[usize],
    subs: &[usize],
    h: usize,
) {
    use std::arch::x86_64::*;
    let chunks = h / 16;
    for c in 0..chunks {
        let off = c * 16;
        let mut acc = _mm256_loadu_si256(dst.as_ptr().add(off) as *const _);
        for &i in adds {
            let v = _mm256_loadu_si256(weights[i].as_ptr().add(off) as *const _);
            acc = _mm256_add_epi16(acc, v);
        }
        for &i in subs {
            let v = _mm256_loadu_si256(weights[i].as_ptr().add(off) as *const _);
            acc = _mm256_sub_epi16(acc, v);
        }
        _mm256_storeu_si256(dst.as_mut_ptr().add(off) as *mut _, acc);
    }
    let tail_start = chunks * 16;
    if tail_start < h {
        for &i in adds {
            for j in tail_start..h { dst[j] = dst[j].wrapping_add(weights[i][j]); }
        }
        for &i in subs {
            for j in tail_start..h { dst[j] = dst[j].wrapping_sub(weights[i][j]); }
        }
    }
}

// ---- SCReLU dot product ----
//
// Computes sum_i (clamp(stm[i], 0, QA))^2 * w[i] + sum_i (clamp(nstm[i], 0, QA))^2 * w[h+i]
// as one i64. Used by `eval_single` / `eval_l2`.
//
// Range analysis (matches scalar `screlu` + `output_weights` i16):
//   clip in [0, QA=255]                       → fits i16
//   clip^2 in [0, 65025]                      → needs i32
//   clip^2 * w in ~[-2.13e9, 2.13e9]           → fits i32 (just under 2^31)
//   sum of 2*MAX_HIDDEN such terms in i64
//
// We expand to i32, multiply with mullo_epi32, then widen to i64 to accumulate
// — this is the safest path given clrsrc's QA=255 / QB=64 quantization.

#[inline]
fn screlu_dot(stm: &[i16], nstm: &[i16], weights: &[i16], h: usize, simd: SimdImpl,
              wide: bool) -> i64 {
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx512 if wide => unsafe { screlu_dot_avx512_wide(stm, nstm, weights, h) },
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx2 if wide => unsafe { screlu_dot_avx2_wide(stm, nstm, weights, h) },
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx512 => unsafe { screlu_dot_avx512(stm, nstm, weights, h) },
        #[cfg(target_arch = "x86_64")]
        SimdImpl::Avx2 => unsafe { screlu_dot_avx2(stm, nstm, weights, h) },
        _ => {
            let mut output: i64 = 0;
            for i in 0..h {
                output += screlu(stm[i]) as i64 * weights[i] as i64;
                output += screlu(nstm[i]) as i64 * weights[h + i] as i64;
            }
            output
        }
    }
}

// Stockfish-style "madd" SCReLU dot product, valid when clip*weight fits in i16.
// For this network the analysis (max(|w|)=127, clip<=255 -> clip*w<=32385) is well
// inside i16 range, so the result is bit-identical to the i32-expansion path.
//
// Pattern per pair (i, i+1):
//   prod_16 = mullo_epi16(clip, w)          // i16 (no overflow)
//   pair_i32 = madd_epi16(clip, prod_16)    // i32: clip[i]*prod[i] + clip[i+1]*prod[i+1]
//                                            //      = clip[i]²·w[i] + clip[i+1]²·w[i+1]
//
// We use two i32 accumulators (one per half) to break the dependency chain,
// then widen to i64 at the end.

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn screlu_dot_avx512(stm: &[i16], nstm: &[i16], weights: &[i16], h: usize) -> i64 {
    use std::arch::x86_64::*;

    let zero = _mm512_setzero_si512();
    let qa = _mm512_set1_epi16(QA as i16);

    let chunks = h / 32;

    // Two i32 accumulators (16 lanes each) — break dependency between STM/NSTM
    // and between odd/even chunks. Each i32 lane accumulates up to ~chunks*4.26M
    // pair sums; for h<=1024 chunks<=32 and the max sum stays well below 2^31.
    let mut acc_stm = _mm512_setzero_si512();
    let mut acc_nstm = _mm512_setzero_si512();

    for c in 0..chunks {
        let off = c * 32;
        // STM
        let v = _mm512_loadu_si512(stm.as_ptr().add(off) as *const _);
        let w = _mm512_loadu_si512(weights.as_ptr().add(off) as *const _);
        let clip = _mm512_min_epi16(_mm512_max_epi16(v, zero), qa);
        let prod16 = _mm512_mullo_epi16(clip, w);
        let pair = _mm512_madd_epi16(clip, prod16);
        acc_stm = _mm512_add_epi32(acc_stm, pair);

        // NSTM
        let v = _mm512_loadu_si512(nstm.as_ptr().add(off) as *const _);
        let w = _mm512_loadu_si512(weights.as_ptr().add(h + off) as *const _);
        let clip = _mm512_min_epi16(_mm512_max_epi16(v, zero), qa);
        let prod16 = _mm512_mullo_epi16(clip, w);
        let pair = _mm512_madd_epi16(clip, prod16);
        acc_nstm = _mm512_add_epi32(acc_nstm, pair);
    }

    // Widen i32 -> i64 and reduce. Must widen first: 16 i32 lanes each up to
    // ~2^31 could sum to ~2^35, overflowing i32 reduce. Single i64 reduce
    // intrinsic stays in registers (no stack spill / iter().sum()).
    let acc_total_lo = _mm512_add_epi32(acc_stm, acc_nstm);
    let total_lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(acc_total_lo));
    let total_hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(acc_total_lo));
    let total = _mm512_add_epi64(total_lo, total_hi);
    let mut out: i64 = _mm512_reduce_add_epi64(total);

    // Scalar tail
    for j in (chunks * 32)..h {
        out += screlu(stm[j]) as i64 * weights[j] as i64;
        out += screlu(nstm[j]) as i64 * weights[h + j] as i64;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn screlu_dot_avx2(stm: &[i16], nstm: &[i16], weights: &[i16], h: usize) -> i64 {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    let qa = _mm256_set1_epi16(QA as i16);
    let mut acc_stm = _mm256_setzero_si256();  // 8 i32 lanes
    let mut acc_nstm = _mm256_setzero_si256();

    let chunks = h / 16;

    for c in 0..chunks {
        let off = c * 16;
        // STM
        let v = _mm256_loadu_si256(stm.as_ptr().add(off) as *const _);
        let w = _mm256_loadu_si256(weights.as_ptr().add(off) as *const _);
        let clip = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
        let prod16 = _mm256_mullo_epi16(clip, w);
        let pair = _mm256_madd_epi16(clip, prod16);
        acc_stm = _mm256_add_epi32(acc_stm, pair);

        // NSTM
        let v = _mm256_loadu_si256(nstm.as_ptr().add(off) as *const _);
        let w = _mm256_loadu_si256(weights.as_ptr().add(h + off) as *const _);
        let clip = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
        let prod16 = _mm256_mullo_epi16(clip, w);
        let pair = _mm256_madd_epi16(clip, prod16);
        acc_nstm = _mm256_add_epi32(acc_nstm, pair);
    }

    // Widen and sum
    let acc_total = _mm256_add_epi32(acc_stm, acc_nstm);
    let total_lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc_total));
    let total_hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(acc_total));
    let total = _mm256_add_epi64(total_lo, total_hi);

    let mut tmp = [0i64; 4];
    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut _, total);
    let mut out: i64 = tmp.iter().sum();

    for j in (chunks * 16)..h {
        out += screlu(stm[j]) as i64 * weights[j] as i64;
        out += screlu(nstm[j]) as i64 * weights[h + j] as i64;
    }
    out
}

// ---- Breiter SCReLU-Dot (i32-Produkte) fuer QB>64-Netze ----
//
// Der madd-Pfad oben verlangt clip*w <= 32767 (i16-mullo). Bei QA=255/QB=256 ist
// max|w| ~507 → clip*w bis ~129k → i16-Overflow. Hier stattdessen:
//   clip, w  → i32 aufweiten (cvtepi16_epi32)
//   sq   = mullo_epi32(clip, clip)      // <= 65025
//   term = mullo_epi32(sq, w)           // |term| <= 65025*max|w|, i32-sicher bis max|w| ~33k
// i32-Akkumulation per Lane, 4 Akkumulatoren (stm/nstm × lo/hi):
//   pro Lane chunks Terme → Schranke chunks*65025*max|w| < 2^31
//   → fuer h=1024 (chunks=32): max|w| <= 1032. Deckt QB=256 (~507) und QB=512 (~1014).
// Ergebnis bit-identisch zum madd-Pfad fuer Netze, die in beide passen (QB=64-Check).

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn screlu_dot_avx512_wide(stm: &[i16], nstm: &[i16], weights: &[i16], h: usize) -> i64 {
    use std::arch::x86_64::*;

    let zero = _mm512_setzero_si512();
    let qa = _mm512_set1_epi16(QA as i16);
    let chunks = h / 32;

    let mut acc_stm_lo = _mm512_setzero_si512();
    let mut acc_stm_hi = _mm512_setzero_si512();
    let mut acc_nstm_lo = _mm512_setzero_si512();
    let mut acc_nstm_hi = _mm512_setzero_si512();

    for c in 0..chunks {
        let off = c * 32;
        // STM
        let v = _mm512_loadu_si512(stm.as_ptr().add(off) as *const _);
        let w = _mm512_loadu_si512(weights.as_ptr().add(off) as *const _);
        let clip = _mm512_min_epi16(_mm512_max_epi16(v, zero), qa);
        let clip_lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(clip));
        let clip_hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(clip));
        let w_lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(w));
        let w_hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(w));
        let sq_lo = _mm512_mullo_epi32(clip_lo, clip_lo);
        let sq_hi = _mm512_mullo_epi32(clip_hi, clip_hi);
        acc_stm_lo = _mm512_add_epi32(acc_stm_lo, _mm512_mullo_epi32(sq_lo, w_lo));
        acc_stm_hi = _mm512_add_epi32(acc_stm_hi, _mm512_mullo_epi32(sq_hi, w_hi));

        // NSTM
        let v = _mm512_loadu_si512(nstm.as_ptr().add(off) as *const _);
        let w = _mm512_loadu_si512(weights.as_ptr().add(h + off) as *const _);
        let clip = _mm512_min_epi16(_mm512_max_epi16(v, zero), qa);
        let clip_lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(clip));
        let clip_hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(clip));
        let w_lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(w));
        let w_hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(w));
        let sq_lo = _mm512_mullo_epi32(clip_lo, clip_lo);
        let sq_hi = _mm512_mullo_epi32(clip_hi, clip_hi);
        acc_nstm_lo = _mm512_add_epi32(acc_nstm_lo, _mm512_mullo_epi32(sq_lo, w_lo));
        acc_nstm_hi = _mm512_add_epi32(acc_nstm_hi, _mm512_mullo_epi32(sq_hi, w_hi));
    }

    // Jeden i32-Akku EINZELN nach i64 aufweiten, dann summieren (die Akkus duerfen
    // in i32 nicht mehr addiert werden — jeder ist schon nahe an der Schranke).
    #[inline(always)]
    unsafe fn widen_i64(acc: std::arch::x86_64::__m512i) -> std::arch::x86_64::__m512i {
        use std::arch::x86_64::*;
        let lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(acc));
        let hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(acc));
        _mm512_add_epi64(lo, hi)
    }
    let total = _mm512_add_epi64(
        _mm512_add_epi64(widen_i64(acc_stm_lo), widen_i64(acc_stm_hi)),
        _mm512_add_epi64(widen_i64(acc_nstm_lo), widen_i64(acc_nstm_hi)),
    );
    let mut out: i64 = _mm512_reduce_add_epi64(total);

    // Scalar tail
    for j in (chunks * 32)..h {
        out += screlu(stm[j]) as i64 * weights[j] as i64;
        out += screlu(nstm[j]) as i64 * weights[h + j] as i64;
    }
    out
}

// AVX2-Fallback des breiten Pfads: Terme i32, Akkumulation direkt in i64-Lanes
// (sicher fuer jedes i16-Gewicht; AVX2 ist nicht der Perf-Pfad der Zielmaschinen).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn screlu_dot_avx2_wide(stm: &[i16], nstm: &[i16], weights: &[i16], h: usize) -> i64 {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    let qa = _mm256_set1_epi16(QA as i16);
    let chunks = h / 16;

    let mut acc = _mm256_setzero_si256(); // 4 i64-Lanes

    #[inline(always)]
    unsafe fn accum_i64(acc: std::arch::x86_64::__m256i, term: std::arch::x86_64::__m256i)
        -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(term));
        let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(term));
        _mm256_add_epi64(acc, _mm256_add_epi64(lo, hi))
    }

    for c in 0..chunks {
        let off = c * 16;
        for (src, woff) in [(stm, 0usize), (nstm, h)] {
            let v = _mm256_loadu_si256(src.as_ptr().add(off) as *const _);
            let w = _mm256_loadu_si256(weights.as_ptr().add(woff + off) as *const _);
            let clip = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
            let clip_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(clip));
            let clip_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(clip));
            let w_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w));
            let w_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(w));
            let term_lo = _mm256_mullo_epi32(_mm256_mullo_epi32(clip_lo, clip_lo), w_lo);
            let term_hi = _mm256_mullo_epi32(_mm256_mullo_epi32(clip_hi, clip_hi), w_hi);
            acc = accum_i64(acc, term_lo);
            acc = accum_i64(acc, term_hi);
        }
    }

    let mut tmp = [0i64; 4];
    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut _, acc);
    let mut out: i64 = tmp.iter().sum();

    for j in (chunks * 16)..h {
        out += screlu(stm[j]) as i64 * weights[j] as i64;
        out += screlu(nstm[j]) as i64 * weights[h + j] as i64;
    }
    out
}

// ============================================================================
// STATISCHE INKOHAERENZ-TRENNUNG (26.07, reine Analyse — KEIN Engine-Verhalten,
// #[cfg(test)], nur bei gesetztem PROBE_PAIRS aktiv).
//
// Zerlegt die vom Champion gemessene Mirror-Inkohaerenz (nnue #264: ~35 cp auf
// farb-gespiegelten, strategisch identischen Stellungen) EXAKT in zwei Quellen:
//   Quelle A (l1/OUT-Asymmetrie):  OUT(a_w,a_b) + OUT(a_b,a_w)
//   Quelle B (Bucket-Frame):       OUT(a_w',a_b') - OUT(a_b,a_w)
//   A + B = OUT(a_w,a_b) + OUT(a_w',a_b') = incoh   (algebraisch exakt)
// wobei a_w' = acc.white(M(P)) = acc.black(P) mit King-Bucket bk^56 (gleicher
// h_flip, da Datei unveraendert) und a_b' analog mit wk^56. evaluate(M(P)) baut
// intern GENAU a_w'/a_b' → total_direct = eval(P)-eval(M(P)) = s_P*incoh dient
// als unabhaengiger Instrument-Check (muss exakt aufgehen).
#[cfg(test)]
mod incoherence_probe {
    use super::*;
    use std::io::Write as _;

    // Baut eine Perspektiven-Haelfte GENAU wie refresh (bucketed, kein Threats),
    // aber mit frei waehlbarem Bucket-Offset/Flip.
    fn build_half(nn: &Nnue, pos: &Position, perspective: Color, boff: usize, flip: usize) -> [i16; MAX_HIDDEN] {
        let params = nn.params.as_ref().unwrap();
        let h = params.hidden_size;
        let mut indices = [0usize; 192];
        let mut n = 0;
        for color_idx in 0..2 {
            let color = if color_idx == 0 { WHITE } else { BLACK };
            for pt_idx in 0..6 {
                let pt = [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING][pt_idx];
                let mut pieces = pos.pieces[pt_idx] & pos.colors[color_idx];
                while pieces != 0 {
                    let sq = pop_lsb(&mut pieces);
                    indices[n] = feature_index_bucketed(color, pt, sq, perspective, boff, flip);
                    n += 1;
                }
            }
        }
        let mut buf = [0i16; MAX_HIDDEN];
        refresh_fanin(&mut buf, &params.feature_biases, &params.feature_weights, &indices[..n], h, nn.simd);
        buf
    }

    #[test]
    fn decompose_mirror_incoherence() {
        let pairs_path = match std::env::var("PROBE_PAIRS") {
            Ok(p) => p,
            Err(_) => { eprintln!("PROBE_PAIRS nicht gesetzt — Inkohaerenz-Probe uebersprungen."); return; }
        };
        let out_path = std::env::var("PROBE_OUT").unwrap_or_else(|_| "probe_results.tsv".into());
        let net = std::env::var("PROBE_NET").unwrap_or_else(|_| "clrsrc_kb16_seed_c.nnue".into());

        crate::init_tables();
        let mut nn = Nnue::new();
        nn.load(&net).expect("Champion-Netz laden");

        let (h, stride, num_buckets) = {
            let p = nn.params.as_ref().unwrap();
            (p.hidden_size, p.features_per_bucket, p.num_buckets)
        };
        assert!(num_buckets > 1, "Probe erwartet ein bucketed Netz");
        let (ow, ob): (Vec<i16>, i16) = {
            let p = nn.params.as_ref().unwrap();
            match &p.arch {
                NnueArch::SingleLayer { output_weights, output_bias } => (output_weights.to_vec(), *output_bias),
                _ => panic!("Champion muss SingleLayer sein"),
            }
        };
        // Post-hoc antisymmetrisiertes OUT (nnue #265): w_own' = (w_own - w_opp)/2, w_opp' = -w_own'.
        // Reines Gewichts-Transform, 0 GPU. Testet, ob Symmetrisierung ein free lunch ist
        // (Delta zum Original klein) oder einen Retrain braucht (Delta gross).
        let mut ow_sym = vec![0i16; 2 * h];
        for i in 0..h {
            let own = ((ow[i] as i32 - ow[h + i] as i32) / 2) as i16;
            ow_sym[i] = own;
            ow_sym[h + i] = -own;
        }
        let mut dsum = 0.0f64;                       // Sigma |eval_sym - eval_orig|
        let mut incoh_sym_abs: Vec<f64> = Vec::new(); // Inkohaerenz nach Symmetrisierung
        let (mut sx, mut sy, mut sxy, mut sxx, mut syy) = (0.0f64, 0.0, 0.0, 0.0, 0.0);

        let data = std::fs::read_to_string(&pairs_path).expect("mirror_pairs.tsv lesen");
        let mut out_file = std::fs::File::create(&out_path).expect("Ergebnis-TSV");
        writeln!(out_file, "incoh\tsrcA\tsrcB\ttotal_direct\tside\tfen").unwrap();

        let mut incoh_abs: Vec<f64> = Vec::new();
        let mut a_abs_sum = 0.0f64;
        let mut b_abs_sum = 0.0f64;
        let mut a_dom = 0usize;
        let mut recon_err_max = 0i32;
        let mut buildhalf_err = 0usize;
        let (mut cnt10, mut cnt100, mut n_pairs) = (0usize, 0usize, 0usize);

        for line in data.lines() {
            let mut it = line.split('\t');
            let fen = match it.next() { Some(s) if !s.is_empty() => s, _ => continue };
            let mfen = match it.next() { Some(s) if !s.is_empty() => s, _ => continue };
            let pos = match Position::from_fen(fen) { Ok(p) => p, Err(_) => continue };
            let mpos = match Position::from_fen(mfen) { Ok(p) => p, Err(_) => continue };

            let mut acc = Accumulator::new();
            nn.refresh(&pos, &mut acc);
            let a_w = &acc.white[..h];
            let a_b = &acc.black[..h];

            let wk = pos.king_sq(WHITE);
            let bk = pos.king_sq(BLACK);
            let (w_boff, w_flip) = king_bucket_info_with_stride(wk, stride);
            let (b_boff, b_flip) = king_bucket_info_with_stride(bk, stride);
            let (w_boff56, _) = king_bucket_info_with_stride(wk ^ 56, stride);
            let (b_boff56, _) = king_bucket_info_with_stride(bk ^ 56, stride);

            // Instrument: build_half reproduziert echtes refresh (erste 50 Paare)?
            if n_pairs < 50 {
                let chk_w = build_half(&nn, &pos, WHITE, w_boff, w_flip);
                let chk_b = build_half(&nn, &pos, BLACK, b_boff, b_flip);
                if chk_w[..h] != acc.white[..h] || chk_b[..h] != acc.black[..h] { buildhalf_err += 1; }
            }

            let awp = build_half(&nn, &pos, BLACK, b_boff56, b_flip); // a_w' = acc.white(M(P))
            let abp = build_half(&nn, &pos, WHITE, w_boff56, w_flip); // a_b' = acc.black(M(P))

            let out_normal = nn.eval_single(a_w, a_b, &ow, ob, h);
            let out_swap   = nn.eval_single(a_b, a_w, &ow, ob, h);
            let out_prime  = nn.eval_single(&awp[..h], &abp[..h], &ow, ob, h);

            let src_a = out_normal + out_swap;
            let src_b = out_prime - out_swap;
            let incoh = out_normal + out_prime; // == src_a + src_b

            // Post-hoc-Symmetrisierung: wie stark aendert sich der Eval, wie klein wird incoh?
            let e_sym = nn.eval_single(a_w, a_b, &ow_sym, ob, h);
            let out_prime_sym = nn.eval_single(&awp[..h], &abp[..h], &ow_sym, ob, h);
            dsum += (e_sym - out_normal).abs() as f64;
            incoh_sym_abs.push((e_sym + out_prime_sym).abs() as f64);
            let (x, y) = (out_normal as f64, e_sym as f64);
            sx += x; sy += y; sxy += x * y; sxx += x * x; syy += y * y;

            let s_p: i32 = if pos.side == WHITE { 1 } else { -1 };
            let ev_p = nn.evaluate(&acc, pos.side, 0);
            let mut macc = Accumulator::new();
            nn.refresh(&mpos, &mut macc);
            let ev_m = nn.evaluate(&macc, mpos.side, 0);
            let total_direct = ev_p - ev_m;
            recon_err_max = recon_err_max.max((total_direct - s_p * incoh).abs());

            incoh_abs.push(incoh.abs() as f64);
            a_abs_sum += src_a.abs() as f64;
            b_abs_sum += src_b.abs() as f64;
            if src_a.abs() >= src_b.abs() { a_dom += 1; }
            if incoh.abs() > 10 { cnt10 += 1; }
            if incoh.abs() > 100 { cnt100 += 1; }
            n_pairs += 1;

            writeln!(out_file, "{}\t{}\t{}\t{}\t{}\t{}", incoh, src_a, src_b, total_direct,
                     if pos.side == WHITE { "w" } else { "b" }, fen).unwrap();
        }

        assert!(n_pairs > 0, "keine Paare gelesen");
        incoh_abs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = incoh_abs.len();
        let mean = incoh_abs.iter().sum::<f64>() / n as f64;
        let median = incoh_abs[n / 2];
        let p90 = incoh_abs[((n as f64 * 0.90) as usize).min(n - 1)];
        let p99 = incoh_abs[((n as f64 * 0.99) as usize).min(n - 1)];
        let mx = *incoh_abs.last().unwrap();

        eprintln!("\n===== STATISCHE INKOHAERENZ-TRENNUNG (Champion {}) =====", net);
        eprintln!("Paare: {}", n_pairs);
        eprintln!("--- INSTRUMENT-CHECKS (beide muessen 0 sein) ---");
        eprintln!("  build_half vs refresh Fehler (erste 50): {}", buildhalf_err);
        eprintln!("  max|total_direct - s_P*(A+B)|: {} cp", recon_err_max);
        eprintln!("--- INKOHAERENZ (Vergleich zu nnues 35cp) ---");
        eprintln!("  mean|incoh| {:.2} | median {:.2} | p90 {:.2} | p99 {:.2} | max {:.2}", mean, median, p90, p99, mx);
        eprintln!("  Anteil >10cp: {:.1}% | >100cp: {:.1}%", 100.0 * cnt10 as f64 / n as f64, 100.0 * cnt100 as f64 / n as f64);
        eprintln!("--- ZERLEGUNG ---");
        eprintln!("  mean|Quelle A (l1/OUT-Asymmetrie)| : {:.2} cp", a_abs_sum / n as f64);
        eprintln!("  mean|Quelle B (Bucket-Frame)|      : {:.2} cp", b_abs_sum / n as f64);
        eprintln!("  A dominiert (|A|>=|B|) in {:.1}% der Paare", 100.0 * a_dom as f64 / n as f64);
        let nf = n as f64;
        let mean_incoh_sym = incoh_sym_abs.iter().sum::<f64>() / nf;
        let cov = sxy / nf - (sx / nf) * (sy / nf);
        let sdx = (sxx / nf - (sx / nf).powi(2)).sqrt();
        let sdy = (syy / nf - (sy / nf).powi(2)).sqrt();
        let corr = cov / (sdx * sdy);
        eprintln!("--- POST-HOC OUT-SYMMETRISIERUNG (0 GPU, nnue #265) ---");
        eprintln!("  mean|eval_sym - eval_orig|: {:.2} cp  (klein=free lunch, gross=Retrain noetig)", dsum / nf);
        eprintln!("  corr(eval_orig, eval_sym) : {:.4}", corr);
        eprintln!("  mean|incoh| nach Symmetr. : {:.2} cp   (vorher {:.2})", mean_incoh_sym, mean);
        eprintln!("  Ergebnis-TSV: {}", out_path);
        eprintln!("========================================================\n");

        assert_eq!(buildhalf_err, 0, "build_half weicht von refresh ab — Probe ungueltig");
        assert_eq!(recon_err_max, 0, "Zerlegung nicht exakt — Herleitung falsch");
    }
}

#[cfg(test)]
mod finny_tests {
    use super::*;

    // Deterministic xorshift64* PRNG — no external crate, reproducible across runs.
    struct TestRng(u64);
    impl TestRng {
        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn next_i16(&mut self) -> i16 {
            (self.next_u64() >> 48) as i16
        }
    }

    /// Scalar reference for finny_batch_apply, written independently of the
    /// dispatcher's own `_` (scalar) arm so it's a real cross-check, not a
    /// tautology.
    fn scalar_ref(dst: &mut [i16], weights: &[[i16; MAX_HIDDEN]], adds: &[usize], subs: &[usize], h: usize) {
        for &i in adds {
            for j in 0..h {
                dst[j] = dst[j].wrapping_add(weights[i][j]);
            }
        }
        for &i in subs {
            for j in 0..h {
                dst[j] = dst[j].wrapping_sub(weights[i][j]);
            }
        }
    }

    fn random_weights(rng: &mut TestRng, n_features: usize) -> Vec<[i16; MAX_HIDDEN]> {
        (0..n_features)
            .map(|_| {
                let mut row = [0i16; MAX_HIDDEN];
                for x in row.iter_mut() {
                    *x = rng.next_i16();
                }
                row
            })
            .collect()
    }

    fn random_acc(rng: &mut TestRng) -> [i16; MAX_HIDDEN] {
        let mut a = [0i16; MAX_HIDDEN];
        for x in a.iter_mut() {
            *x = rng.next_i16();
        }
        a
    }

    /// Run one (h, adds, subs) case under `simd` and assert it matches the
    /// scalar reference exactly (no epsilon — i16 wrapping add/sub is modular
    /// and order-independent, so any divergence is a real kernel bug).
    fn check_case(simd: SimdImpl, h: usize, adds: &[usize], subs: &[usize], seed: u64) {
        let mut rng = TestRng(seed);
        let weights = random_weights(&mut rng, 40);
        let init = random_acc(&mut rng);

        let mut got = init;
        finny_batch_apply(&mut got[..h], &weights, adds, subs, h, simd);

        let mut want = init;
        scalar_ref(&mut want[..h], &weights, adds, subs, h);

        assert_eq!(&got[..h], &want[..h], "h={h} adds={adds:?} subs={subs:?} simd mismatch vs scalar_ref");
        assert_eq!(&got[h..], &init[h..], "h={h}: bytes past h were touched");
    }

    fn run_tier(simd: SimdImpl) {
        let sizes: [usize; 7] = [16, 32, 64, 320, 768, 1024, MAX_HIDDEN];
        let adds = [2usize, 5, 11, 17, 23, 35];
        let subs = [1usize, 7, 13, 19, 29, 31, 37];
        for &h in &sizes {
            check_case(simd, h, &adds, &[], h as u64 * 7 + 1); // adds-only == miss-path shape
            check_case(simd, h, &adds, &subs, h as u64 * 7 + 2); // full add+sub == hit-path shape
            check_case(simd, h, &[], &[], h as u64 * 7 + 3); // empty == no-op
        }
    }

    #[test]
    fn scalar_matches_ref() {
        run_tier(SimdImpl::Scalar);
    }

    #[test]
    fn avx2_matches_ref() {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                run_tier(SimdImpl::Avx2);
            }
        }
    }

    #[test]
    fn avx512_matches_ref() {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
                run_tier(SimdImpl::Avx512);
            }
        }
    }

    // Referenztabellen fuer BUCKET_LAYOUT (a1=0..h8=63). KB32: von nnue_train
    // gelieferte Tabelle (bus_nnue #308, PRINT_BUCKET_TABLE=1 am Harness
    // clrsrc_kb32_stmcoh.rs). KB16: Champion-Layout, pinnt den Default-Build.
    #[cfg(feature = "kb32")]
    #[test]
    fn bucket_layout_matches_kb32_reference_table() {
        #[rustfmt::skip]
        let expected: [usize; 64] = [
             0,  1,  2,  3,  3,  2,  1,  0,
             4,  5,  6,  7,  7,  6,  5,  4,
             8,  9, 10, 11, 11, 10,  9,  8,
            12, 13, 14, 15, 15, 14, 13, 12,
            16, 17, 18, 19, 19, 18, 17, 16,
            20, 21, 22, 23, 23, 22, 21, 20,
            24, 25, 26, 27, 27, 26, 25, 24,
            28, 29, 30, 31, 31, 30, 29, 28,
        ];
        assert_eq!(BUCKET_LAYOUT, expected);
        assert_eq!(COMPILED_BUCKETS, 32);
        assert_eq!(MAX_BUCKETS, 32);
    }

    #[cfg(not(feature = "kb32"))]
    #[test]
    fn bucket_layout_matches_kb16_reference_table() {
        #[rustfmt::skip]
        let expected: [usize; 64] = [
             0,  0,  1,  1,  1,  1,  0,  0,
             2,  2,  3,  3,  3,  3,  2,  2,
             4,  4,  5,  5,  5,  5,  4,  4,
             6,  6,  7,  7,  7,  7,  6,  6,
             8,  8,  9,  9,  9,  9,  8,  8,
            10, 10, 11, 11, 11, 11, 10, 10,
            12, 12, 13, 13, 13, 13, 12, 12,
            14, 14, 15, 15, 15, 15, 14, 14,
        ];
        assert_eq!(BUCKET_LAYOUT, expected);
        assert_eq!(COMPILED_BUCKETS, 16);
        assert_eq!(MAX_BUCKETS, 16);
    }

    #[test]
    fn finny_table_reset_invalidates_all_slots() {
        let mut table = FinnyTable::new();
        for e in &mut table.entries {
            e.valid = true;
        }
        table.reset();
        assert!(table.entries.iter().all(|e| !e.valid));
    }

    #[test]
    fn finny_table_slot_index_bounds_and_distinctness() {
        let mut seen = std::collections::HashSet::new();
        for &p in &[WHITE, BLACK] {
            for b in 0..MAX_BUCKETS {
                for m in 0..2 {
                    let idx = FinnyTable::slot_index(p, b, m);
                    assert!(idx < FINNY_SIZE);
                    assert!(seen.insert(idx), "duplicate slot index for ({p:?}, {b}, {m})");
                }
            }
        }
        assert_eq!(seen.len(), FINNY_SIZE);
    }
}
