// ---- Syzygy Tablebase Probing ----
// Uses shakmaty-syzygy (pure Rust) for endgame tablebase lookups.
// Converts clrsrc Position to shakmaty Chess directly from the bitboards.

use crate::board::Position;
use crate::types::*;

use shakmaty::{Bitboard, Board, ByColor, ByRole, Chess, CastlingMode, Setup};
use shakmaty_syzygy::{AmbiguousWdl, Tablebase, Wdl};

use std::num::NonZeroU32;
use std::sync::RwLock;
use std::sync::atomic::{AtomicUsize, AtomicBool, Ordering};

// RwLock statt Mutex: Probes sind `&self` + `Sync`, SMP-Threads duerfen parallel
// proben (bot #449: der globale Mutex serialisierte alle 7 Threads).
static TB: RwLock<Option<Tablebase<Chess>>> = RwLock::new(None);
static TB_MAX_PIECES: AtomicUsize = AtomicUsize::new(0);
static TB_PROBE_LIMIT: AtomicUsize = AtomicUsize::new(6);
static TB_PROBE_DEPTH: AtomicUsize = AtomicUsize::new(1);
static TB_50MOVE_RULE: AtomicBool = AtomicBool::new(true);

/// Initialize tablebases from a path (semicolon-separated directories)
pub fn init(path: &str) {
    // SAFETY: mmap-Filesystem verlangt, dass die Tabellen-Dateien nach dem Oeffnen nicht
    // veraendert werden und keine I/O-Fehler auftreten (sonst SIGBUS/Access Violation).
    // Die Syzygy-Dateien sind statisch und werden nur von der Engine gelesen.
    let mut tb = unsafe { Tablebase::with_mmap_filesystem() };

    for dir in path.split(';') {
        let dir = dir.trim();
        if dir.is_empty() { continue; }
        let dir_path = std::path::Path::new(dir);
        if dir_path.is_dir() {
            match tb.add_directory(dir_path) {
                Ok(count) => {
                    eprintln!("info string Syzygy: loaded {} files from {}", count, dir);
                }
                Err(e) => {
                    eprintln!("info string Syzygy error for {}: {}", dir, e);
                }
            }
        } else {
            eprintln!("info string Syzygy: directory not found: {}", dir);
        }
    }

    let max = tb.max_pieces();
    eprintln!("info string Syzygy: max {} pieces", max);

    TB_MAX_PIECES.store(max, Ordering::Relaxed);
    // Default probe limit to max available
    if TB_PROBE_LIMIT.load(Ordering::Relaxed) > max {
        TB_PROBE_LIMIT.store(max, Ordering::Relaxed);
    }
    *TB.write().unwrap() = Some(tb);
}

/// Set probe limit (max pieces to probe)
pub fn set_probe_limit(limit: usize) {
    TB_PROBE_LIMIT.store(limit, Ordering::Relaxed);
}

/// Set probe depth (min search depth to probe)
pub fn set_probe_depth(depth: usize) {
    TB_PROBE_DEPTH.store(depth, Ordering::Relaxed);
}

/// Set whether to respect 50-move rule
pub fn set_50move_rule(val: bool) {
    TB_50MOVE_RULE.store(val, Ordering::Relaxed);
}

pub fn probe_depth() -> usize {
    TB_PROBE_DEPTH.load(Ordering::Relaxed)
}

/// clrsrc Position -> shakmaty Chess, direkt aus den Bitboards (gleiche
/// Feldnummerierung a1=0..h8=63). Ersetzt den FEN-Roundtrip je Probe
/// (String bauen -> parsen -> Setup), s. bot #449.
fn to_shakmaty(pos: &Position) -> Option<Chess> {
    let mut castling_rights = Bitboard::EMPTY;
    if pos.castling.has(CastlingRights::WK) { castling_rights |= Bitboard::from(shakmaty::Square::H1); }
    if pos.castling.has(CastlingRights::WQ) { castling_rights |= Bitboard::from(shakmaty::Square::A1); }
    if pos.castling.has(CastlingRights::BK) { castling_rights |= Bitboard::from(shakmaty::Square::H8); }
    if pos.castling.has(CastlingRights::BQ) { castling_rights |= Bitboard::from(shakmaty::Square::A8); }

    let setup = Setup {
        board: Board::from_bitboards(
            ByRole {
                pawn: Bitboard(pos.pieces[PAWN as usize]),
                knight: Bitboard(pos.pieces[KNIGHT as usize]),
                bishop: Bitboard(pos.pieces[BISHOP as usize]),
                rook: Bitboard(pos.pieces[ROOK as usize]),
                queen: Bitboard(pos.pieces[QUEEN as usize]),
                king: Bitboard(pos.pieces[KING as usize]),
            },
            ByColor {
                black: Bitboard(pos.colors[BLACK as usize]),
                white: Bitboard(pos.colors[WHITE as usize]),
            },
        ),
        promoted: Bitboard::EMPTY,
        pockets: None,
        turn: if pos.side == WHITE { shakmaty::Color::White } else { shakmaty::Color::Black },
        castling_rights,
        ep_square: if pos.ep_square != NO_SQ {
            Some(shakmaty::Square::new(pos.ep_square as u32))
        } else {
            None
        },
        remaining_checks: None,
        halfmoves: pos.halfmove_clock as u32,
        fullmoves: NonZeroU32::new(pos.fullmove.max(1) as u32)?,
    };
    setup.position(CastlingMode::Standard).ok()
}

// WDL classes of the in-tree probe (`probe_wdl`). With the 50-move rule respected, a win
// or loss that the rule turns into a draw is its own class, not a win/loss.
pub const WDL_WIN: i32 = 2;
pub const WDL_CURSED_WIN: i32 = 1;
pub const WDL_DRAW: i32 = 0;
pub const WDL_BLESSED_LOSS: i32 = -1;
pub const WDL_LOSS: i32 = -2;

/// WDL class of `chess` under the given 50-move setting.
///  - rule ignored: the plain table value, the clock does not matter, cursed win = win.
///  - rule respected, clock 0: the WDL table is exact (`probe_wdl_after_zeroing` is only
///    valid right after a capture or pawn move); cursed/blessed stay separate classes.
///  - rule respected, clock running: the WDL table alone is NOT valid — combine DTZ with
///    the clock. `None` if DTZ rounding leaves the outcome open (or DTZ tables are
///    missing): the search then simply continues below this node.
fn classify(tb: &Tablebase<Chess>, chess: &Chess, halfmove_clock: u16, use_50move: bool) -> Option<i32> {
    if !use_50move {
        return Some(WDL_WIN * tb.probe_wdl_after_zeroing(chess).ok()?.signum());
    }
    if halfmove_clock == 0 {
        return Some(match tb.probe_wdl_after_zeroing(chess).ok()? {
            Wdl::Win => WDL_WIN,
            Wdl::CursedWin => WDL_CURSED_WIN,
            Wdl::Draw => WDL_DRAW,
            Wdl::BlessedLoss => WDL_BLESSED_LOSS,
            Wdl::Loss => WDL_LOSS,
        });
    }
    match tb.probe_wdl(chess).ok()? {
        AmbiguousWdl::Win => Some(WDL_WIN),
        AmbiguousWdl::CursedWin => Some(WDL_CURSED_WIN),
        AmbiguousWdl::Draw => Some(WDL_DRAW),
        AmbiguousWdl::BlessedLoss => Some(WDL_BLESSED_LOSS),
        AmbiguousWdl::Loss => Some(WDL_LOSS),
        AmbiguousWdl::MaybeWin | AmbiguousWdl::MaybeLoss => None,
    }
}

/// Probe WDL for a position. Returns Some(class), one of the `WDL_*` constants.
/// Only probes if piece count <= probe_limit.
pub fn probe_wdl(pos: &Position) -> Option<i32> {
    let max = TB_MAX_PIECES.load(Ordering::Relaxed);
    if max == 0 { return None; }

    let limit = TB_PROBE_LIMIT.load(Ordering::Relaxed);

    // Count pieces (including kings)
    let piece_count = (pos.colors[0] | pos.colors[1]).count_ones() as usize;
    if piece_count > limit { return None; }

    let chess = to_shakmaty(pos)?;

    // Probe WDL
    let guard = TB.read().unwrap();
    let tb = guard.as_ref()?;

    classify(tb, &chess, pos.halfmove_clock, TB_50MOVE_RULE.load(Ordering::Relaxed))
}

/// Root TB probe: return the DTZ-optimal move (UCI-encoded) plus WDL signum.
/// Used to short-circuit search in TB positions instead of letting alpha-beta
/// pick a winning-but-suboptimal move that risks 50-move-rule conversion failure.
pub fn probe_root(pos: &Position) -> Option<(String, i32)> {
    let max = TB_MAX_PIECES.load(Ordering::Relaxed);
    if max == 0 { return None; }

    let limit = TB_PROBE_LIMIT.load(Ordering::Relaxed);
    let piece_count = (pos.colors[0] | pos.colors[1]).count_ones() as usize;
    if piece_count > limit { return None; }

    let chess = to_shakmaty(pos)?;

    let guard = TB.read().unwrap();
    let tb = guard.as_ref()?;

    let use_50move = TB_50MOVE_RULE.load(Ordering::Relaxed);
    let wdl = if use_50move {
        tb.probe_wdl_after_zeroing(&chess).ok()?.signum()
    } else {
        tb.probe_wdl(&chess).ok()?.signum()
    };

    let (best, _dtz) = tb.best_move(&chess).ok()??;
    let uci = best.to_uci(CastlingMode::Standard).to_string();
    Some((uci, wdl))
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::fen::Fen;
    use shakmaty::{EnPassantMode, Position as _};

    /// Der direkte Bitboard-Aufbau muss exakt dieselbe shakmaty-Stellung liefern
    /// wie der fruehere FEN-Roundtrip (inkl. ep, Rochaderechte, Zaehler).
    #[test]
    fn to_shakmaty_matches_fen_roundtrip() {
        crate::init_tables();
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 3 40",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "8/8/8/8/1k1Pp3/8/8/4K3 b - d3 0 61",
            "4K3/8/P5p1/3Q1qk1/8/8/7p/8 w - - 2 102",
            "8/8/8/4k3/8/8/4P3/4K3 w - - 17 80",
            "8/5k2/8/8/2q5/8/1R6/K7 b - - 99 140",
        ];
        for f in fens {
            let pos = Position::from_fen(f).expect("valid test FEN");
            let via_fen: Option<Chess> = f.parse::<Fen>().ok()
                .and_then(|x| x.into_setup().position(CastlingMode::Standard).ok());
            let direct = to_shakmaty(&pos);
            assert_eq!(direct.is_some(), via_fen.is_some(), "validity differs: {}", f);
            if let (Some(d), Some(v)) = (direct, via_fen) {
                assert_eq!(d.into_setup(EnPassantMode::Always), v.into_setup(EnPassantMode::Always), "setup differs: {}", f);
            }
        }
    }

    /// 50-Zuege-Regel im Baum-Probe: cursed win / blessed loss sind kein Gewinn/Verlust, und
    /// bei laufender Uhr entscheidet DTZ + Uhr, nicht die WDL-Tabelle allein. Braucht lokale
    /// 3-4-5-Tabellen (WDL + DTZ); ohne sie wird der Test uebersprungen.
    #[test]
    fn classify_respects_the_50_move_rule() {
        let path = std::env::var("CLRSRC_SYZYGY_TEST_PATH").unwrap_or_else(|_|
            "C:/Games/chess/Endspieldatenbanken/3-4-5-WDL;C:/Games/chess/Endspieldatenbanken/3-4-5-DTZ".to_string());
        let mut tb = unsafe { Tablebase::<Chess>::with_mmap_filesystem() };
        for dir in path.split(';') {
            if !std::path::Path::new(dir).is_dir() {
                eprintln!("skipped: no Syzygy tables at {}", dir);
                return;
            }
            tb.add_directory(dir).expect("syzygy dir");
        }
        crate::init_tables();
        let class = |fen: &str, use_50move: bool| -> Option<i32> {
            let pos = Position::from_fen(fen).expect("valid test FEN");
            classify(&tb, &to_shakmaty(&pos).expect("legal"), pos.halfmove_clock, use_50move)
        };
        // (fen, rule respected, rule ignored)
        let cases = [
            // KBBKN, DTZ 107: win only without the rule
            ("1K1B4/7B/8/8/8/5nk1/8/8 w - - 0 1", WDL_CURSED_WIN, WDL_WIN),
            // KNNKP, DTZ -103: loss only without the rule
            ("5k2/8/7K/4p3/2N3N1/8/8/8 b - - 0 1", WDL_BLESSED_LOSS, WDL_LOSS),
            // KRK: plain win, also with a moderately advanced clock ...
            ("8/8/8/4k3/8/8/8/R3K3 w - - 0 1", WDL_WIN, WDL_WIN),
            ("8/8/8/4k3/8/8/8/R3K3 w - - 20 60", WDL_WIN, WDL_WIN),
            ("8/8/8/4k3/8/8/8/R3K3 b - - 20 60", WDL_LOSS, WDL_LOSS),
            // ... but not when the clock runs out before the mate
            ("8/8/8/4k3/8/8/8/R3K3 w - - 98 90", WDL_CURSED_WIN, WDL_WIN),
            ("8/8/8/4k3/8/8/8/R3K3 b - - 98 90", WDL_BLESSED_LOSS, WDL_LOSS),
            // KNK: draw
            ("4k3/8/8/8/8/8/8/4K2N w - - 0 1", WDL_DRAW, WDL_DRAW),
            ("4k3/8/8/8/8/8/8/4K2N w - - 40 70", WDL_DRAW, WDL_DRAW),
        ];
        for (fen, with_rule, without_rule) in cases {
            assert_eq!(class(fen, true), Some(with_rule), "rule respected: {}", fen);
            assert_eq!(class(fen, false), Some(without_rule), "rule ignored: {}", fen);
        }
    }
}
