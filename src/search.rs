// ---- Search: PVS with Iterative Deepening ----
// Phase 4: IIR, Singular Extensions, Futility, LMP, SEE pruning, ProbCut,
//          Improving heuristic, Counter moves, Continuation history

use std::mem::MaybeUninit;

use crate::types::*;
use crate::board::Position;
use crate::movegen;
use crate::eval;
use crate::tt::{SharedTT, FLAG_EXACT, FLAG_LOWER, FLAG_UPPER, FLAG_NONE};
use crate::ordering::{self, Killers, History, CounterMoves, ContHistory, CaptureHistory, CorrectionHistory, MAX_PLY};
use crate::time::{self, TimeManager};
use crate::attacks;
use crate::nnue::{self, Nnue, Accumulator, FinnyTable};
use crate::tune;
use crate::tablebase;

pub const INFINITY: i32 = 30000;
pub const MATE_SCORE: i32 = 29000;
// Band-Geometrie (Viridithas-analog, chess_engines #50/#56, maintainer GO 29.06):
// Matt-Scores in [MATE_SCORE-MAX_PLY, MATE_SCORE], klassifiziert ab MINIMUM_MATE_SCORE;
// TB-Wins um TB_WIN_SCORE±MAX_PLY, "decisive" ab MINIMUM_TB_WIN_SCORE. Der Gap zwischen
// MINIMUM_MATE_SCORE (28700) und der TB-Band-Oberkante (28128) ist >> MAX_PLY, damit
// ply-Drift einen Matt-Score strukturell NIE ins TB-Band schieben kann (der 18.06er
// Gap=0-Design-Flaw). Bandbreite 300 = 2·MAX_PLY+44 wie Viridithas.
pub const MINIMUM_MATE_SCORE: i32 = MATE_SCORE - 300; // 28700: is_mate-Klassifikation
pub const TB_WIN_SCORE: i32 = MATE_SCORE - 1000; // 28000: TB-Win-Basis (emittiert ∓ply)
pub const MINIMUM_TB_WIN_SCORE: i32 = TB_WIN_SCORE - 300; // 27700: is_decisive-Schwelle
/// TB cursed win / blessed loss (Gewinn bzw. Verlust nur ohne 50-Zuege-Regel): Remis mit Tendenz.
const TB_CURSED_SCORE: i32 = 2;
/// Singular Extension: Margen fuer Doppel-/Dreifach-Extension (Viridithas 13 / 201).
const SE_DEXT_MARGIN: i32 = 13;
const SE_TEXT_MARGIN: i32 = 201;
// Node budget for the mate-aware TB-root guard: in a TB-WIN position, search up to this
// many nodes for a forced mate before falling back to the DTZ move (which may sacrifice
// material to zero the 50-move clock). A NODE cap (not depth) is the right measure: the
// material-rich sacrifice cases have SHORT mates found in few nodes (KQRRvK mate-2 = 401
// nodes, 2R-vs-K mate-10 ≈ 0.6M), while minimal positions (KRvK) have LONG mates that cost
// millions — there DTZ sacrifices nothing, so capping out to DTZ early is free and avoids a
// multi-second mate computation. Only active in TB positions → bench-neutral.
pub const TB_MATE_PROBE_NODES: u64 = 2_000_000;
// TB-Win-Band-Tiebreak (11.10, Cy6AKjvx 49...Qd5?? Kxd5): der reine ply-Tiebreak belohnt den
// SCHNELLSTEN Eintritt in irgendeine TB-Gewinnstellung -- also den Materialabwurf ins 5-Steiner-
// Band statt des Matts/der materialerhaltenden Linie. Der Material-Vorsprung des Gewinners
// (cp / TB_MAT_DIV, max TB_MAT_MAX) wird in das Band eingerechnet: 1 Bauer = 2 ply, Dame = 18 ply.
// Bandgeometrie: TB_WIN_SCORE + MAX_PLY + TB_MAT_MAX = 28192 < MINIMUM_MATE_SCORE (28700).
const TB_MAT_DIV: i32 = 50;
const TB_MAT_MAX: i32 = 64;
/// Rating-Contempt (UCI `Contempt`, cp, Default 0 = inert): explizite Remis (Wiederholung,
/// 50 Zuege, Patt, TB-Remis) zaehlen fuer die Root-Seite -Contempt, fuer den Gegner +Contempt.
static CONTEMPT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
pub fn set_contempt(v: i32) { CONTEMPT.store(v, std::sync::atomic::Ordering::Relaxed); }
pub fn contempt() -> i32 { CONTEMPT.load(std::sync::atomic::Ordering::Relaxed) }
/// Eigene Partiefarbe fuer den Rating-Contempt (-1 = unbekannt -> Seite am Zug an der Wurzel,
/// 0 = Weiss, 1 = Schwarz). Der Embedded-Bot setzt sie je Partie: sein Prefill sucht die
/// GEGNERSTELLUNG (Gegner an der Wurzel), die reguläre Suche unsere -- an `root_side`
/// gebunden kippte das Contempt-Vorzeichen zwischen beiden Suchen, und Remis-nahe
/// TT-Eintraege des Prefills lagen um 2c gegen die Hauptsuche verschoben (Review 23.10.2026).
/// UCI-Pfad setzt nichts -> Verhalten wie bisher (bit-identisch).
static CONTEMPT_COLOR: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
pub fn set_contempt_color(c: Option<Color>) {
    let v = match c { None => -1, Some(WHITE) => 0, Some(_) => 1 };
    CONTEMPT_COLOR.store(v, std::sync::atomic::Ordering::Relaxed);
}
pub fn contempt_color() -> Option<Color> {
    match CONTEMPT_COLOR.load(std::sync::atomic::Ordering::Relaxed) {
        0 => Some(WHITE),
        1 => Some(BLACK),
        _ => None,
    }
}

/// Is this a decisive score (mate OR TB-win, beide Bänder)?
fn is_decisive(score: i32) -> bool {
    score.abs() >= MINIMUM_TB_WIN_SCORE
}

/// Is this a TRUE mate score (nicht TB-Win)? UCI/Consumer melden nur hierfür "mate N".
fn is_mate_score(score: i32) -> bool {
    score.abs() >= MINIMUM_MATE_SCORE
}

/// Adjust mate/TB-win score for TT storage (convert ply-relative to position-relative)
fn score_to_tt(score: i32, ply: i32) -> i16 {
    if score >= MINIMUM_TB_WIN_SCORE {
        (score + ply) as i16
    } else if score <= -MINIMUM_TB_WIN_SCORE {
        (score - ply) as i16
    } else {
        score as i16
    }
}

// ---- Kani formal-verification harnesses (cfg(kani) → build-neutral, Live-Engine unberührt) ----
#[cfg(kani)]
mod kani_proofs {
    use super::*;
    /// Beweist für ALLE gültigen (score, ply): score_to_tt/score_from_tt sind exakt invers
    /// (Roundtrip) UND der TT-Store erzeugt keinen i16-Overflow (Truncation). Das ist die
    /// P1-Eigenschaft (TB-Win-Range + ply-Korrektur), die heute nur manuell gegen DefenChess/
    /// Viri geprüft wurde — Kani macht es exhaustiv über den gesamten Score×Ply-Raum.
    #[kani::proof]
    fn score_tt_roundtrip_and_no_overflow() {
        let score: i32 = kani::any();
        let ply: i32 = kani::any();
        let clock: i32 = kani::any();
        kani::assume(score >= -MATE_SCORE && score <= MATE_SCORE); // Engine-Score-Range [-29000,29000]
        kani::assume(ply >= 0 && ply < MAX_PLY as i32);            // gültige Suchtiefe [0,128)
        kani::assume(clock >= 0 && clock <= 100);                  // halfmove clock
        let stored: i16 = score_to_tt(score, ply);                // i16-Store; Kani prüft Overflow
        let s = stored as i32;
        // Roundtrip gilt exakt auf der Nicht-Downgrade-Domäne (Fix 2 demoted absichtlich
        // rule50-tote Matts — dort ist Verlust der Zweck, kein Bug).
        kani::assume(!(s >= MINIMUM_MATE_SCORE && MATE_SCORE - s > 100 - clock));
        kani::assume(!(s <= -MINIMUM_MATE_SCORE && MATE_SCORE + s > 100 - clock));
        let recovered: i32 = score_from_tt(stored, ply, clock);
        assert_eq!(recovered, score, "TT-Score-Roundtrip muss verlustfrei sein");
    }

    /// MOVE-ENCODING: beweist für ALLE gültigen (from, to, flags), dass das u16-Packing
    /// (from[0:6] | to[6:12] | flags[12:16] in Move::new) verlustfrei durch from()/to()/
    /// flags() zurückgelesen wird. Fängt jede Off-by-one/Maskenverschiebung im Move-Layout
    /// (die Klasse, die clrsrc beim polyglot-hash-Encoding teuer getroffen hat).
    #[kani::proof]
    fn move_pack_roundtrip() {
        let from: Square = kani::any();
        let to: Square = kani::any();
        let flags: u16 = kani::any();
        kani::assume(from < 64 && to < 64 && flags < 16); // 6-bit Squares + 4-bit Flags
        let mv = Move::new(from, to, flags);
        assert_eq!(mv.from(), from,   "Move::from() muss das from-Feld exakt zurückgeben");
        assert_eq!(mv.to(),   to,     "Move::to() muss das to-Feld exakt zurückgeben");
        assert_eq!(mv.flags(), flags, "Move::flags() muss das flags-Feld exakt zurückgeben");
    }

    /// BITBOARD/ARRAY-BOUNDS: beweist, dass die Index-Clamp aus lmr_reduction (search.rs)
    /// `LMR_TABLE.get_unchecked(d).get_unchecked(m)` für JEDES (depth: i32, moves: u32) —
    /// auch negatives depth (usize-Wraparound) — in-bounds hält. Verifiziert die SAFETY-
    /// Annahme des unsafe-Blocks statisch über den gesamten Eingaberaum.
    #[kani::proof]
    fn lmr_index_clamp_in_bounds() {
        let depth: i32 = kani::any();
        let moves_searched: u32 = kani::any();
        let d = (depth as usize).min(MAX_PLY - 1);          // exakt search.rs:1382
        let m = (moves_searched as usize).min(MAX_PLY - 1); // exakt search.rs:1383
        assert!(d < MAX_PLY, "LMR_TABLE Zeilen-Index out of bounds");
        assert!(m < MAX_PLY, "LMR_TABLE Spalten-Index out of bounds");
    }

    /// ZOBRIST: XOR-Involution (h ^ key ^ key == h) = die Hash-Symmetrie, auf der make_move/
    /// unmake_move beruhen — gilt UNABHÄNGIG von den init()-gefüllten Key-Werten. Plus
    /// Index-Bound-Sicherheit der Key-Tabellen-Zugriffe (ep_key file<8, piece_key über den
    /// GÜLTIGEN Vertrag pt<6; NB: PieceType::None=6 wäre OOB → implizite Vorbedingung).
    #[kani::proof]
    fn zobrist_xor_involution_and_bounds() {
        let hash: u64 = kani::any();
        // ep_key: file in [0,8) (EP_KEYS hat 8 Einträge)
        let file: u8 = kani::any();
        kani::assume(file < 8);
        let ek = crate::zobrist::ep_key(file);
        assert_eq!(hash ^ ek ^ ek, hash, "ep-Hash: make/unmake muss sich aufheben");
        // piece_key: echte Figur (pt<6), color<2, sq<64
        let ci: u8 = kani::any();  kani::assume(ci < 2);
        let pti: u8 = kani::any(); kani::assume(pti < 6);
        let sq: Square = kani::any(); kani::assume(sq < 64);
        let color = if ci == 0 { Color::White } else { Color::Black };
        let pt = match pti {
            0 => PieceType::Pawn, 1 => PieceType::Knight, 2 => PieceType::Bishop,
            3 => PieceType::Rook, 4 => PieceType::Queen, _ => PieceType::King,
        };
        let pk = crate::zobrist::piece_key(color, pt, sq);
        assert_eq!(hash ^ pk ^ pk, hash, "piece-Hash: make/unmake muss sich aufheben");
    }
}

/// Adjust mate/TB-win score from TT (convert position-relative to ply-relative).
/// Fix 2 (SF/Viri-Muster, chess_engines #56): rule50-Downgrade VOR der ±ply-Korrektur —
/// ein "Matt", dessen Distanz die 50-Zug-Regel nicht mehr zulässt (MATE_SCORE−s > 100−clock),
/// wird auf MINIMUM_TB_WIN_SCORE−1 demoted (= knapp unter decisive). Killt Falsch-Matts,
/// die die 50-Zug-Regel längst erledigt hat (GHI-Schutz). TB-Win-Ast bleibt bewusst ohne
/// Downgrade (flat Encoding, Viri-Ast B feuert nie — #56 Punkt 2).
fn score_from_tt(score: i16, ply: i32, clock: i32) -> i32 {
    let s = score as i32;
    if s >= MINIMUM_TB_WIN_SCORE {
        if s >= MINIMUM_MATE_SCORE && MATE_SCORE - s > 100 - clock {
            return MINIMUM_TB_WIN_SCORE - 1; // 27699
        }
        s - ply
    } else if s <= -MINIMUM_TB_WIN_SCORE {
        if s <= -MINIMUM_MATE_SCORE && MATE_SCORE + s > 100 - clock {
            return -(MINIMUM_TB_WIN_SCORE - 1);
        }
        s + ply
    } else {
        s
    }
}

pub struct SearchInfo {
    pub nodes: u64,
    // Shared across all SMP threads: sum of helper-thread nodes.
    // Helpers periodically add their delta; main thread reads for UCI nps.
    pub helper_nodes: std::sync::Arc<std::sync::atomic::AtomicU64>,
    // Shared TB-probe-hit counter across SMP threads (UCI tbhits).
    pub tb_hits: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub synced_nodes: u64,
    pub tt: SharedTT,
    pub killers: Killers,
    pub history: History,
    // Root-History (Alexandria PR#470): eigene [color][from][to]-Tabelle nur fuer Root-Zuege,
    // Reset je Suche, Update nur an Root-Fail-Highs (Aspiration), Gewicht 4x in der Quiet-Ordnung am Root.
    pub root_history: History,
    pub counter_moves: CounterMoves,
    pub cont_history: ContHistory,
    pub cont_history_2: ContHistory,
    pub capture_history: CaptureHistory,
    pub correction_history: CorrectionHistory,
    pub pv: [[Move; MAX_PLY]; MAX_PLY],
    pub pv_len: [usize; MAX_PLY],
    pub seldepth: i32,
    // Per-ply tracking
    pub eval_stack: [i32; MAX_PLY],
    pub move_stack: [Move; MAX_PLY],
    pub piece_stack: [PieceType; MAX_PLY],
    pub reduction_stack: [i32; MAX_PLY],
    // Singular-Extension-Rebuild (08.09.2026, Viridithas-Referenzform): Tiefe der laufenden
    // ID-Iteration (Extension-Kappe ply < 2*root_depth) + Zaehler der Doppel-Extensions
    // auf dem aktuellen Pfad (Kappe <= 12, wie Referenz).
    pub root_depth: i32,
    pub dext_stack: [i32; MAX_PLY],
    // NNUE
    pub nnue: Nnue,
    pub acc_stack: Vec<Accumulator>,
    pub finny: FinnyTable,
    // Repetition detection: hashes from game start + search
    pub hash_history: Vec<u64>,
    pub game_history_len: usize, // length of game history (before search starts)
    // Datagen support
    pub silent: bool,
    // Output gate (embedded lib): when false, suppress the stdout UCI info lines
    // WITHOUT changing search behaviour. Distinct from `silent`, which also skips
    // the root TB probe and routes node counts through the SMP helper counter.
    // UCI default true (prints as before); the embedded engine sets it false.
    pub print_info: bool,
    pub root_score: i32,
    // Deepest fully-completed iterative-deepening depth this search (0 if none).
    // Used by the experience-learning write path (uci.rs) as the save-depth gate.
    pub completed_depth: i32,
    // Node-based time management
    pub best_move_nodes: u64,
    // Forced-move detection (Patch B Phase 2): tracked per root pvs() call.
    // root_second_best is the highest non-best root score seen this call (i32::MIN if only one move).
    // root_moves_count is the number of root moves searched (1 => forced).
    pub root_second_best: i32,
    pub root_moves_count: u32,
    // Per-search stop flag (avoids global STOP race in multi-threaded datagen)
    pub stopped: bool,
    // Mate-aware TB-root guard: when true, non-root Syzygy probes are suppressed so the
    // search computes a true mate distance (not a flat TB-win score) while looking for a
    // forced mate before falling back to the DTZ move. Set only during that root search.
    pub suppress_tb: bool,
    /// Seite am Zug an der Wurzel der laufenden Suche (fuer Rating-Contempt).
    pub root_side: Color,
    /// Wiederholungs-Untergrenze unter einem Nullzug: Index der Kind-Stellung des innersten
    /// Nullzugs auf dem Pfad in `hash_history` (0 = kein Nullzug). Stellungen VOR dem Nullzug
    /// gelten im Null-Teilbaum nicht als Wiederholung (SF `pliesFromNull`).
    pub null_floor: usize,
    // UCI `go searchmoves <m1> <m2> ...`: when non-empty, the root searches ONLY these moves
    // (root TB probe and book are bypassed by the caller). Empty = all legal moves (default).
    pub root_moves: Vec<Move>,
}

impl SearchInfo {
    pub fn new(tt: SharedTT) -> Self {
        let mut acc_stack = Vec::with_capacity(MAX_PLY);
        for _ in 0..MAX_PLY {
            acc_stack.push(Accumulator::new());
        }
        SearchInfo {
            nodes: 0,
            helper_nodes: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            tb_hits: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            synced_nodes: 0,
            tt,
            killers: Killers::new(),
            history: History::new(),
            root_history: History::new(),
            counter_moves: CounterMoves::new(),
            cont_history: ContHistory::new(),
            cont_history_2: ContHistory::new(),
            capture_history: CaptureHistory::new(),
            correction_history: CorrectionHistory::new(),
            pv: [[Move::NULL; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            seldepth: 0,
            eval_stack: [0; MAX_PLY],
            move_stack: [Move::NULL; MAX_PLY],
            piece_stack: [PieceType::None; MAX_PLY],
            reduction_stack: [0; MAX_PLY],
            root_depth: 0,
            dext_stack: [0; MAX_PLY],
            nnue: Nnue::new(),
            acc_stack,
            finny: FinnyTable::new(),
            hash_history: Vec::with_capacity(512),
            game_history_len: 0,
            silent: false,
            print_info: true,
            root_score: 0,
            completed_depth: 0,
            best_move_nodes: 0,
            root_second_best: i32::MIN,
            root_moves_count: 0,
            stopped: false,
            suppress_tb: false,
            root_side: Color::White,
            null_floor: 0,
            root_moves: Vec::new(),
        }
    }

    pub fn clear_for_search(&mut self) {
        self.nodes = 0;
        self.synced_nodes = 0;
        // Main thread resets the shared helper counter (helpers will re-fill it).
        if !self.silent {
            self.helper_nodes.store(0, std::sync::atomic::Ordering::Relaxed);
            self.tb_hits.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        self.killers.clear();
        self.seldepth = 0;
        self.history.age();
        self.root_history.clear();
        self.cont_history.age();
        self.cont_history_2.age();
        self.capture_history.age();
        self.best_move_nodes = 0;
        self.completed_depth = 0;
        self.tt.new_generation();
        // Reset before any Finny lookup can occur this search — also covers
        // stm_coherent/train_faithful setoption flips, which happen strictly
        // between go's (see FinnyTable::reset doc).
        self.finny.reset();
        // Truncate any hashes added during previous search, keep game history
        self.hash_history.truncate(self.game_history_len);
        self.null_floor = 0;
        for i in 0..MAX_PLY {
            self.pv_len[i] = 0;
            self.eval_stack[i] = 0;
            self.move_stack[i] = Move::NULL;
            self.piece_stack[i] = PieceType::None;
            self.reduction_stack[i] = 0;
            self.dext_stack[i] = 0;
        }
        self.root_depth = 0;
    }
}

/// Material-based contempt for explicit-draw positions (50mvc, repetition).
/// When the side-to-move has a clear material advantage, treat a draw as
/// slightly negative — this nudges the engine to find any non-drawing move
/// (worth more than -CONTEMPT_VALUE cp) instead of shuffling into repetition.
/// Conversely, when losing, accept the draw eagerly.
/// Pure material — does not include positional factors so it stays cheap and
/// can be called from the early draw-detection block.
/// Material-Differenz (Seite am Zug minus Gegner) in cp, reine Stueckzaehlung.
#[inline]
fn material_diff_stm(pos: &Position) -> i32 {
    const PIECE_VAL: [i32; 6] = [100, 320, 330, 500, 900, 0]; // P N B R Q K
    let stm = pos.side.index();
    let nstm = pos.side.flip().index();
    let mut mat: i32 = 0;
    for pt in 0..6 {
        let our = (pos.pieces[pt] & pos.colors[stm]).count_ones() as i32;
        let their = (pos.pieces[pt] & pos.colors[nstm]).count_ones() as i32;
        mat += (our - their) * PIECE_VAL[pt];
    }
    mat
}

/// Rating-Contempt-Anteil eines Remis aus Sicht der Seite am Zug (0 wenn `Contempt` = 0).
/// Bezugsfarbe = eigene Partiefarbe (`set_contempt_color`), sonst Seite am Zug an der Wurzel.
#[inline]
fn rating_contempt(pos: &Position, info: &SearchInfo) -> i32 {
    let c = contempt();
    if c == 0 { return 0; }
    let ours = contempt_color().unwrap_or(info.root_side);
    if pos.side == ours { -c } else { c }
}

/// TB-Win-Band-Tiebreak: Material-Vorsprung des Gewinners (>= 0) in Band-Punkten.
#[inline]
fn tb_material_bonus(pos: &Position, winner_is_stm: bool) -> i32 {
    let mat = material_diff_stm(pos);
    let lead = if winner_is_stm { mat } else { -mat };
    (lead / TB_MAT_DIV).clamp(0, TB_MAT_MAX)
}

#[inline]
fn contempt_draw_score(pos: &Position, info: &SearchInfo) -> i32 {
    const CONTEMPT_THRESHOLD: i32 = 200;
    const CONTEMPT_VALUE: i32 = 10;
    let mat = material_diff_stm(pos);
    let material_term = if mat > CONTEMPT_THRESHOLD {
        -CONTEMPT_VALUE
    } else if mat < -CONTEMPT_THRESHOLD {
        CONTEMPT_VALUE
    } else {
        0
    };
    material_term + rating_contempt(pos, info)
}

/// Does the side to move have at least one legal move?
///
/// SF-Muster (position.cpp::is_draw, `rule50 > 99 && (!checkers() || MoveList<LEGAL>.size())`):
/// der 50-Zug-Draw darf NICHT feuern, wenn die Seite am Zug schachmatt ist — ein Matt,
/// dessen Schlusszug den Zaehler exakt auf 100 bringt, ist ein Matt, kein Remis (FIDE).
/// Ethereal/Viri haben den Bug (Ethereal source-kommentiert); nur SF prueft Checkmate zuerst.
/// Kosten: voller Movegen NUR im seltenen hmc>=100-&&-in_check-Fall (early-exit beim ersten
/// legalen Zug). Siehe bug_rule50_mate_priority / chess_engines #60/#61.
fn has_legal_move(pos: &mut Position) -> bool {
    let mut list = MoveList::new();
    movegen::generate_all(pos, &mut list);
    for i in 0..list.len {
        let mv = list.moves[i];
        let undo = pos.make_move(mv);
        let ksq = pos.king_sq(pos.side.flip());
        let legal = ksq < 64
            && !attacks::is_attacked(&pos.pieces, &pos.colors, ksq, pos.side)
            && pos.king_sq(pos.side) < 64;
        pos.unmake_move(mv, undo);
        if legal {
            return true;
        }
    }
    false
}

/// Teil-Workaround fuer das Graph-History-Interaction-Problem (SF search.cpp, "Check that the
/// ttValue after the tt move would also trigger a cutoff"): ein TT-Cutoff ab Tiefe 7 gilt nur,
/// wenn der Eintrag der Stellung NACH dem TT-Zug denselben Cutoff tragen wuerde. Pfadabhaengige
/// Remis-Scores (Stellungswiederholung) landen sonst als Schranke in der TT und schneiden auf
/// einem anderen Pfad den Gewinnzug weg (QoGKASHI ply 122, bot #455: Bc1+ per Eintrag
/// "Schwarz >= +10 / Tiefe 19" verworfen, obwohl alle Nachfolger >= +645 fuer Weiss trugen).
#[inline]
fn tt_cutoff_consistent(pos: &mut Position, info: &SearchInfo, tt_move: Move, s: i32, beta: i32, depth: i32, ply: i32) -> bool {
    // Variante B: nur Remis-nahe Scores pruefen (|s| <= Contempt-Remiswert 10) -- genau die Klasse
    // pfadabhaengiger Wiederholungs-Remis; alle anderen Cutoffs bleiben unveraendert.
    if depth < 7 || tt_move == Move::NULL || s.abs() > 10 {
        return true;
    }
    if !movegen::is_pseudo_legal(pos, tt_move) {
        return true;
    }
    let undo = pos.make_move(tt_move);
    let ksq = pos.king_sq(pos.side.flip());
    let legal = ksq < 64
        && !attacks::is_attacked(&pos.pieces, &pos.colors, ksq, pos.side)
        && pos.king_sq(pos.side) < 64;
    let next = if legal { info.tt.probe(pos.hash) } else { None };
    let next_clock = pos.halfmove_clock as i32;
    pos.unmake_move(tt_move, undo);
    if !legal {
        return true;
    }
    match next {
        None => true,
        Some(ne) => {
            let ns = score_from_tt(ne.score, ply + 1, next_clock);
            (s >= beta) == (-ns >= beta)
        }
    }
}

/// Check if the current position is a repetition.
/// Only checks positions since last irreversible move (capture, pawn move).
/// Returns true on 2-fold repetition (single repeat = draw during search).
#[inline]
fn is_repetition(info: &SearchInfo, hash: u64, halfmove_clock: u16) -> bool {
    let len = info.hash_history.len();
    if len < 3 { return false; }
    // Current position is at hash_history[len-1] (pushed before recursive pvs call).
    // Die Stellung unmittelbar NACH dem letzten irreversiblen Zug (hmc = 0) liegt bei
    // len-1-hmc und gehoert INKLUSIV ins Fenster (SF/Obsidian `i <= rule50`). Bis 23.10.2026
    // war die Untergrenze len-hmc: genau diese Stellung wurde nie verglichen. Unter einem
    // Nullzug zusaetzlich nicht hinter dessen Kind-Stellung zurueck (SF pliesFromNull).
    // v3 (Isolationstest): ALTES Fenster len-hmc (exklusiv), nur SF-Zweifach-Regel + Nullzug-Schranke.
    let start = len.saturating_sub(halfmove_clock as usize).max(info.null_floor);
    // SF-Regel (position.cpp is_draw / repetition): eine ZWEIFACH-Wiederholung zaehlt nur, wenn
    // das fruehere Auftreten INNERHALB des Suchbaums liegt (Index > Wurzel). Liegt es in der
    // Partiehistorie (vor der Wurzel, Index <= game_history_len-1), braucht es ein zweites
    // Auftreten (= echte Dreifach-Wiederholung, die der Gegner reklamieren kann). Sonst
    // "sichert" sich die schlechtere Seite im Baum ein Phantom-Remis durch einmaliges
    // Wiederholen einer Partiestellung, das der Gegner einfach vermeiden kann.
    let root_idx = info.game_history_len.saturating_sub(1);
    let mut seen_before_root = false;
    // Same side to move is at len-3, len-5, len-7, ... (step by 2 from len-1).
    let mut i = len - 3;
    loop {
        if i < start { return false; }
        if info.hash_history[i] == hash {
            if i > root_idx { return true; }
            if seen_before_root { return true; }
            seen_before_root = true;
        }
        if i < 2 { return false; }
        i -= 2;
    }
}

/// Gated mop-up / king-herding gradient (Mop-up-Hebel 2, chess_engines #42).
/// Active ONLY in a pawnless, decisively-winning, bare-ish-king regime (exact material gate
/// → null normal-play risk). ≤6 Steine deckt Syzygy-DTZ ab; dies füllt die >TB-Lücke, in der
/// die saturierte NNUE keinen Treib-Gradienten hat. Liefert einen STM-relativen Bonus (0 wenn
/// Gate nicht erfüllt): treibt den einsamen König an den Rand (Center-Manhattan-Dist) + bringt
/// den eigenen König nah (K-K-Manhattan). Winzig vs. der Gewinn-Basis → kippt nie das Vorzeichen.
#[inline]
fn mopup_term(pos: &Position) -> i32 {
    if pos.pieces[PAWN.index()] != 0 { return 0; }            // Gate 1: bauernlos
    const VAL: [i32; 6] = [0, 320, 330, 500, 900, 0];          // P(unused) N B R Q K
    let mat = |c: Color| -> (i32, u32) {
        let mut v = 0i32; let mut n = 0u32;
        for pt in [KNIGHT, BISHOP, ROOK, QUEEN] {
            let cnt = crate::bitboard::popcount(pos.pieces[pt.index()] & pos.colors[c.index()]);
            v += cnt as i32 * VAL[pt.index()]; n += cnt;
        }
        (v, n)
    };
    let stm = pos.side;
    let (sv, sn) = mat(stm);
    let (nv, nn) = mat(stm.flip());
    let winner_is_stm = sv >= nv;
    let (winv, losv, losn) = if winner_is_stm { (sv, nv, nn) } else { (nv, sv, sn) };
    // Gate 2: entscheidend gewinnend (Winner ≥ Turm UND ≥ Turm Vorsprung). Gate 3: Verlierer (fast) blank.
    if winv < 500 || winv - losv < 500 || losn > 1 { return 0; }
    let winner = if winner_is_stm { stm } else { stm.flip() };
    let lk = pos.king_sq(winner.flip());                       // Verlierer-König
    let wk = pos.king_sq(winner);
    let (lf, lr) = (file_of(lk) as i32, rank_of(lk) as i32);
    let cmd = (3 - lf).max(lf - 4).max(0) + (3 - lr).max(lr - 4).max(0);   // 0 Zentrum .. 6 Ecke
    let md = (file_of(wk) as i32 - lf).abs() + (rank_of(wk) as i32 - lr).abs();  // K-K-Manhattan (max 14)
    let bonus = 5 * cmd + 2 * (14 - md);                       // ≈ CPW 4.7*CMD + 1.6*(14-MD)
    if winner_is_stm { bonus } else { -bonus }
}

/// Evaluate position using NNUE if loaded, otherwise HCE
#[inline]
fn evaluate_pos(pos: &Position, info: &SearchInfo, ply: usize) -> i32 {
    let e = if info.nnue.is_loaded() {
        let bucket = crate::nnue::output_bucket_for_occupied(crate::bitboard::popcount(pos.occupancy()));
        info.nnue.evaluate(&info.acc_stack[ply], pos.side, bucket)
    } else {
        eval::evaluate(pos)
    };
    rule50_scale(e, pos.halfmove_clock) + mopup_term(pos)
}

/// rule50 Eval-Skalierung (7/9-NNUE-Standard; SF skaliert global das Netz-Output).
/// Die saturierte NNUE sieht den halfmove_clock NICHT → ohne dies überschätzt sie
/// Stellungen, die in Wahrheit ins 50-Zug-Remis laufen. Linear: hmc=0→×1.0, hmc=100→×0.5.
/// Greift NUR am Netz-Output, NICHT am Mop-up-Treib-Gradient (der soll bei hohem hmc
/// voll bleiben, um VOR dem 50-Zug-Remis zu konvertieren).
///
/// Herausgezogen (21.07), damit das `eval`-Kommando dieselbe Formel ausweisen kann,
/// statt sie zu duplizieren — eine zweite Kopie wäre genau die Sorte stiller
/// Auseinanderentwicklung, die den `eval`-Bug überhaupt erst unsichtbar gemacht hat.
#[inline]
pub fn rule50_scale(e: i32, halfmove_clock: u16) -> i32 {
    let hmc = (halfmove_clock.min(100)) as i32;
    e * (200 - hmc) / 200
}

/// Iterative deepening entry point
pub fn search(pos: &mut Position, info: &mut SearchInfo, tm: &mut TimeManager) -> Move {
    init_lmr();
    info.clear_for_search();
    info.stopped = false;

    // Initialize NNUE accumulator for root position
    if info.nnue.is_loaded() {
        info.nnue.refresh(pos, &mut info.acc_stack[0]);
    }

    // TM-Stufe A (u-Kopf-Trouble-Extension, docs/spec_clru1_reader.md §6) + TM-Trigger 2
    // (Konvertierungs-Floor, docs/spec_tm_conversion_floor.md): einmal je Suche an der
    // Root. Kostet max. eine statische Eval + ein f32-Dot (2048x32) pro `go` — kein
    // Suchbaum-/NPS-Pfad. Beide Default AUS (UCI). Die v-Gates laufen gegenlaeufig
    // (urisk braucht niedriges |v|, conv hohes v) — feuern nie gemeinsam.
    let urisk_on = crate::time::urisk_enabled() && info.nnue.has_u_head();
    let conv_on = crate::time::conv_enabled() && info.nnue.is_loaded();
    if (urisk_on || conv_on) && !info.silent {
        let occ = crate::bitboard::popcount(pos.occupancy());
        let bucket = crate::nnue::output_bucket_for_occupied(occ);
        let v_root = info.nnue.evaluate(&info.acc_stack[0], pos.side, bucket);
        if urisk_on {
            let root_ply = 2 * (pos.fullmove.max(1) as u32 - 1) + u32::from(pos.side != WHITE);
            if root_ply >= crate::time::urisk_minply() {
                if let Some(u) = info.nnue.u_eval(&info.acc_stack[0], pos.side) {
                    let absv = (v_root as f32).abs();
                    let fire = if crate::time::urisk_mode_twostage() {
                        // Zweistufen: |v|-Pool zuerst, u nur als Sieb DARIN (bus_nnue #297-#299).
                        info.nnue.u_risk_twostage(u, absv).filter(|&(pct_v, pct_u)| {
                            pct_v >= crate::time::urisk_vthreshold() as f32
                                && pct_u >= crate::time::urisk_threshold() as f32
                        })
                    } else {
                        info.nnue.u_risk(u, absv).filter(|&(_risk, pct)| {
                            pct >= crate::time::urisk_threshold() as f32
                        }).map(|(_risk, pct)| (pct, pct))
                    };
                    if let Some((pct_v, pct_u)) = fire {
                        let f = 1.0 + crate::time::urisk_extend() as f64 / 100.0;
                        tm.set_urisk_factor(f);
                        if crate::time::urisk_log() {
                            println!("info string urisk twostage={} pct_v={:.1} pct_u={:.1} u={:.2} absv={} soft*{:.2}",
                                     crate::time::urisk_mode_twostage(), pct_v, pct_u, u, v_root.abs(), f);
                        }
                    }
                }
            }
        }
        // Konvertierungs-Floor: v_root ist statische NNUE-Eval (strukturell nie im
        // Matt-Band). Uhr-Gesundheits-Gate (ConvMinRemaining) prueft set_conv_active.
        if conv_on
            && v_root >= crate::time::conv_threshold() as i32
            && occ <= crate::time::conv_maxpieces()
            && tm.set_conv_active()
            && crate::time::conv_log()
        {
            println!("info string conv v={} pieces={} floor+soft*{:.2}",
                     v_root, occ, 1.0 + crate::time::conv_extend() as f64 / 100.0);
        }
    }

    info.root_side = pos.side;
    let mut best_move = Move::NULL;
    let mut best_score = -INFINITY;

    if !info.silent && info.print_info {
        let tt_entries = info.tt.entry_count();
        let tt_mb = tt_entries * 16 / (1024 * 1024);
        println!("info string TT: {} entries ({}MB), hashfull at start: {}", tt_entries, tt_mb, info.tt.hashfull());
    }

    // Root TB probe: in a TB position the DTZ move is usually best, BUT DTZ only minimises
    // distance-to-zero, so in piece-only WINs it can sacrifice material to zero the 50-move
    // clock instead of delivering a present mate (vMB6ei9s: K+Q+R+R vs k — DTZ throws Q then
    // R; search finds Rb7+ #+2 directly). Mate-aware guard: for WINs, defer — keep the DTZ
    // move as a fallback and let a depth-capped search look for a forced mate first; only use
    // DTZ if no winning mate is found. LOSS/DRAW keep the immediate return (search can't improve).
    // Skipped during datagen (silent) so iterative deepening still produces samples, and
    // under `go searchmoves` (the DTZ move may not be in the requested subset).
    let mut tb_dtz_fallback: Option<(Move, i32)> = None;
    if !info.silent && info.root_moves.is_empty() {
        if let Some((mv_uci, wdl)) = tablebase::probe_root(pos) {
            let wdl_str = match wdl { 1 => "WIN", -1 => "LOSS", _ => "DRAW" };
            eprintln!("info string TB root probe: {} (move {})", wdl_str, mv_uci);
            if let Some(parsed) = pos.parse_uci_move(&mv_uci) {
                let tb_score = match wdl {
                    1  =>  TB_WIN_SCORE,
                    -1 => -TB_WIN_SCORE,
                    _  =>  0,
                };
                if wdl == 1 {
                    // Defer to a mate-seeking search; DTZ move is the fallback (handled below).
                    tb_dtz_fallback = Some((parsed, tb_score));
                } else {
                    info.tb_hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    info.pv[0][0] = parsed;
                    info.pv_len[0] = 1;
                    info.root_score = tb_score;

                    if info.print_info {
                        let elapsed = tm.elapsed_ms().max(1);
                        print!("info depth 1 seldepth 1 score ");
                        // TB-Scores liegen jetzt im eigenen Band → nie "mate N" (#56 Punkt 3),
                        // decisive TB-LOSS/DRAW als grosses/0 cp melden.
                        print!("cp {} ", tb_score);
                        println!("nodes 1 nps 0 hashfull 0 tbhits 1 time {} pv {}", elapsed, mv_uci);
                    }
                    return parsed;
                }
            }
        }
    }

    // Suppress non-root TB probes during the TB-win mate search so it sees a true mate
    // distance (a forced mate), not a flat TB-win score from the in-tree Syzygy probe.
    info.suppress_tb = tb_dtz_fallback.is_some();

    // Iterative deepening
    for depth in 1..=tm.max_depth() {
        if depth > 1 && (!tm.can_start_iteration() || tm.should_stop_soft(info.nodes)) {
            break;
        }

        info.root_depth = depth;
        let score = aspiration_search(pos, info, tm, depth, best_score);

        if (info.stopped || time::should_stop()) && depth > 1 {
            break;
        }

        best_score = score;
        // This iteration completed without an abort (the stopped/should_stop break above
        // returns before this point for depth>1), so `depth` is a fully-searched depth.
        info.completed_depth = depth;
        if info.pv_len[0] > 0 {
            best_move = info.pv[0][0];
        }

        // Print UCI info (unless silent mode for datagen, or print_info off for embedded)
        if !info.silent && info.print_info {
            let elapsed = tm.elapsed_ms().max(1);
            // Include helper-thread nodes for honest UCI nps under SMP.
            let total_nodes = info.nodes
                + info.helper_nodes.load(std::sync::atomic::Ordering::Relaxed);
            let nps = total_nodes * 1000 / elapsed as u64;
            let hashfull = info.tt.hashfull();

            print!("info depth {} seldepth {} score ", depth, info.seldepth);
            if is_mate_score(best_score) {
                let mate_in = if best_score > 0 {
                    (MATE_SCORE - best_score + 1) / 2
                } else {
                    -(MATE_SCORE + best_score + 1) / 2
                };
                print!("mate {} ", mate_in);
            } else {
                print!("cp {} ", best_score);
            }
            let tb_hits = info.tb_hits.load(std::sync::atomic::Ordering::Relaxed);
            print!("nodes {} nps {} hashfull {} tbhits {} time {} pv",
                total_nodes, nps, hashfull, tb_hits, elapsed);
            for i in 0..info.pv_len[0] {
                print!(" {}", info.pv[0][i]);
            }
            println!();
        }

        tm.update_score(best_score, depth);
        tm.update_best_move(best_move.0);

        // Node-based time management
        if info.best_move_nodes > 0 && info.nodes > 0 {
            tm.update_node_fraction(info.best_move_nodes, info.nodes);
        }

        // Patch B Phase 2: forced-move detection (1 legal => 0.01x; eval-diff>400 => 0.39x; >170 => 0.63x).
        // Skip on mate-score iterations: forced-detection vs mate-PV is misleading and the iteration
        // will break out anyway.
        if !is_decisive(best_score) {
            let eval_diff = if info.root_second_best == i32::MIN {
                i32::MAX // only one root move tracked => effectively infinite gap
            } else {
                best_score - info.root_second_best
            };
            tm.update_forced(info.root_moves_count, eval_diff);
        }

        // Stop if we found mate — but only once a WINNING mate has been verified.
        // A mate score appearing at shallow depth from a warm TT entry is unverified and
        // may encode a non-progressing / repeating move → instant depth-1 shuffle into a
        // draw (uEn2qBri R+N+4P vs K). TB-wins and losing mates exit immediately as before;
        // the time manager bounds the extra search for long winning mates.
        if is_decisive(best_score) {
            if best_score < 0 {
                break; // losing decisive score → exit immediately (TB-win band must verify)
            }
            if is_mate_score(best_score) {
                let mate_plies = MATE_SCORE - best_score; // halfmoves until we deliver mate
                if depth >= mate_plies {
                    break; // winning mate fully verified at this nominal depth
                }
                // else: keep deepening to verify the mate and pick a progressing move
            }
            // positive TB-win band: keep deepening (mate-probe guard below caps via nodes)
        }

        // Mate-aware TB-root guard: in a TB-WIN position, once the capped search has spent
        // its node budget without a forced mate, stop and use the DTZ fallback below
        // (a winning mate would already have broken out via the mate block above).
        if tb_dtz_fallback.is_some()
            && info.nodes >= TB_MATE_PROBE_NODES
            && !(is_mate_score(best_score) && best_score > 0)
        {
            break;
        }
    }

    info.suppress_tb = false;

    // If a TB-WIN position yielded no forced mate from the search, fall back to the DTZ move
    // for clean 50-move-rule conversion (the search's cp-best line ignores the zeroing
    // constraint). A found winning mate keeps the search move (guard skipped).
    if let Some((dtz_move, dtz_score)) = tb_dtz_fallback {
        if !(is_mate_score(best_score) && best_score > 0) {
            info.tb_hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            info.pv[0][0] = dtz_move;
            info.pv_len[0] = 1;
            info.root_score = dtz_score;
            return dtz_move;
        }
    }

    info.root_score = best_score;
    best_move
}

/// Aspiration window search
fn aspiration_search(
    pos: &mut Position,
    info: &mut SearchInfo,
    tm: &mut TimeManager,
    depth: i32,
    prev_score: i32,
) -> i32 {
    if depth <= 4 {
        return pvs(pos, info, tm, -INFINITY, INFINITY, depth, 0, false, Move::NULL, false);
    }

    let mut delta = tune::get(&tune::ASP_DELTA);
    let mut alpha = (prev_score - delta).max(-INFINITY);
    let mut beta = (prev_score + delta).min(INFINITY);

    loop {
        let score = pvs(pos, info, tm, alpha, beta, depth, 0, false, Move::NULL, false);

        if info.stopped || time::should_stop() {
            return score;
        }

        if score <= alpha {
            alpha = (score - delta).max(-INFINITY);
            beta = (score + delta).min(INFINITY);
        } else if score >= beta {
            beta = (score + delta).min(INFINITY);
        } else {
            return score;
        }

        delta += delta / 2;
        if delta > 500 {
            alpha = -INFINITY;
            beta = INFINITY;
        }
    }
}

/// Principal Variation Search (negamax)
fn pvs(
    pos: &mut Position,
    info: &mut SearchInfo,
    tm: &mut TimeManager,
    mut alpha: i32,
    mut beta: i32,
    mut depth: i32,
    ply: i32,
    is_null: bool,
    excluded: Move,
    cut_node: bool,
) -> i32 {
    let ply_u = ply as usize;
    info.pv_len[ply_u] = 0;
    let is_pv = beta - alpha > 1;
    let in_check = pos.is_in_check();
    let is_root = ply == 0;

    // Check extension (limit relative to nominal depth to avoid search explosion)
    if in_check && ply < depth as i32 + 16 { depth += 1; }

    // Quiescence at leaf — but draw-detect FIRST. A depth<=0 node dropping straight into
    // quiescence lets a warm-TT mate entry return without a repetition/50-move check,
    // producing an instant depth-1 mate-bound shuffle into a 3-fold draw from a won
    // position (lPG7cqDO: Q+5P vs K — long mate where the depth>=mate_plies guard is
    // unreachable, so matefix's ID-break never fires). Mirrors the depth>=1 draw
    // detection below. See [[bug_tt_matt_shuffle_depth0]].
    if depth <= 0 {
        if !is_root && pos.halfmove_clock >= 100 && (!in_check || has_legal_move(pos)) {
            return contempt_draw_score(pos, info);
        }
        if !is_root && is_repetition(info, pos.hash, pos.halfmove_clock) {
            return contempt_draw_score(pos, info);
        }
        return quiescence(pos, info, tm, alpha, beta, ply);
    }

    // Node count + stop check
    info.nodes += 1;
    if info.nodes & 2047 == 0 {
        // Helper threads flush their node delta to the shared counter
        // so main thread's UCI nps reflects the whole cluster.
        if info.silent {
            let delta = info.nodes - info.synced_nodes;
            info.helper_nodes.fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
            info.synced_nodes = info.nodes;
        }
        if tm.should_stop_hard(info.nodes) {
            info.stopped = true;
            return 0;
        }
    }

    if ply >= MAX_PLY as i32 - 1 {
        return evaluate_pos(pos, info, ply_u);
    }

    // Seldepth tracking
    if ply > info.seldepth {
        info.seldepth = ply;
    }

    // Draw detection: fifty-move rule and repetition. Material-aware contempt
    // so the side with a material advantage avoids drawing into a repetition.
    // See [[rep_in_winning_endgame]] for the motivating Lichess incidents.
    if !is_root && pos.halfmove_clock >= 100 && (!in_check || has_legal_move(pos)) {
        return contempt_draw_score(pos, info);
    }
    if !is_root && is_repetition(info, pos.hash, pos.halfmove_clock) {
        return contempt_draw_score(pos, info);
    }

    // Syzygy tablebase probe (non-root, non-excluded, sufficient depth)
    if !is_root && excluded == Move::NULL && !in_check && !info.suppress_tb
        && depth >= tablebase::probe_depth() as i32
    {
        if let Some(wdl) = tablebase::probe_wdl(pos) {
            info.tb_hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            info.nodes += 1; // count TB probes as nodes
            let tb_score = match wdl {
                // TB win/loss: eigenes Band, klar unter MINIMUM_MATE_SCORE; ply-Tiebreak + Material-Vorsprung
                // des Gewinners (s. TB_MAT_DIV) -- materialerhaltende Linie schlaegt den schnellsten Abwurf.
                tablebase::WDL_WIN => TB_WIN_SCORE - ply + tb_material_bonus(pos, true),
                tablebase::WDL_LOSS => -(TB_WIN_SCORE - ply + tb_material_bonus(pos, false)),
                // TB draw = 0; Gewinn/Verlust, den die 50-Zuege-Regel zum Remis macht (cursed
                // win / blessed loss) = Remis mit Tendenz (SF-Muster: VALUE_DRAW +-2).
                w => w * TB_CURSED_SCORE + rating_contempt(pos, info),
            };
            // Always trust tablebases: exact score
            info.tt.store(pos.hash, 127, FLAG_EXACT, is_pv, score_to_tt(tb_score, ply), 0, Move::NULL);
            return tb_score;
        }
    }

    // Mate distance pruning: if we already found a shorter mate, prune
    if !is_root {
        let mating = MATE_SCORE - ply;
        if mating < beta {
            beta = mating;
            if alpha >= mating {
                return mating;
            }
        }
        let mated = -MATE_SCORE + ply;
        if mated > alpha {
            alpha = mated;
            if beta <= mated {
                return mated;
            }
        }
    }

    // ---- TT Probe ----
    let tt_move;
    let mut tt_score = None;
    let mut tt_eval = None;
    let mut tt_depth: i8 = -1;
    let mut tt_flag: u8 = FLAG_NONE;
    let mut tt_pv = false;

    if let Some(entry) = info.tt.probe(pos.hash) {
        tt_move = entry.best_move;
        let s = score_from_tt(entry.score, ply, pos.halfmove_clock as i32);
        tt_eval = Some(entry.eval as i32);
        tt_depth = entry.depth;
        tt_flag = entry.flag;

        // TT cutoff: not at PV, not excluded (singular verification), sufficient depth
        if !is_pv && excluded == Move::NULL && entry.depth as i32 >= depth {
            let cutoff = match entry.flag & crate::tt::FLAG_TYPE_MASK {
                FLAG_EXACT => true,
                FLAG_LOWER => s >= beta,
                FLAG_UPPER => s <= alpha,
                _ => false,
            };
            // GHI-Teil-Workaround (SF): Cutoff nur, wenn der Eintrag nach dem TT-Zug ihn mittraegt.
            if cutoff && tt_cutoff_consistent(pos, info, entry.best_move, s, beta, depth, ply) {
                return s;
            }
        }
        tt_score = Some(s);
        tt_pv = (entry.flag & crate::tt::FLAG_WAS_PV) != 0 || (entry.flag & crate::tt::FLAG_TYPE_MASK) == FLAG_EXACT;
    } else {
        tt_move = Move::NULL;
    }

    // ---- Ensure NNUE accumulator is computed ----
    if info.nnue.is_loaded() && !info.acc_stack[ply_u].computed {
        if info.nnue.is_bucketed() && !info.nnue.needs_full_refresh_per_move() {
            info.nnue.refresh_via_finny(pos, &mut info.finny, &mut info.acc_stack[ply_u]);
        } else {
            info.nnue.refresh(pos, &mut info.acc_stack[ply_u]);
        }
    }

    // ---- Static Eval with Correction History ----
    let raw_eval = if in_check {
        -INFINITY
    } else if let Some(e) = tt_eval {
        e
    } else {
        evaluate_pos(pos, info, ply_u)
    };

    let static_eval = if in_check || !ordering::CORR_HIST_ENABLED {
        raw_eval
    } else {
        (raw_eval + info.correction_history.get(pos.side, pos.pawn_hash, pos.nonpawn_hash))
            .clamp(-MINIMUM_TB_WIN_SCORE + 1, MINIMUM_TB_WIN_SCORE - 1)
    };

    info.eval_stack[ply_u] = static_eval;

    // Improving: is our static eval better than 2 plies ago? Bei Schach steht -INFINITY im
    // eval_stack (kein Eval) -- dann 4 Plies zurueck, sonst false (Obsidian-Muster). Vorher machte
    // der -INFINITY-Sentinel `improving` nach jedem Schach zwei Plies spaeter systematisch true.
    let improving = !in_check && ply >= 2 && {
        let e2 = info.eval_stack[ply_u - 2];
        if e2 != -INFINITY {
            static_eval > e2
        } else if ply >= 4 {
            let e4 = info.eval_stack[ply_u - 4];
            e4 != -INFINITY && static_eval > e4
        } else {
            false
        }
    };

    // Doppel-Extension-Zaehler vom Elternknoten erben (Root: 0).
    info.dext_stack[ply_u] = if is_root { 0 } else { info.dext_stack[ply_u - 1] };

    // ---- Pre-move Pruning (non-PV, not in check, not excluded for SE) ----
    // IIR moved AFTER this block (late-IIR, +55.9 Elo SPRT 09.06): the pruning
    // gates below (RFP/NMP/Razoring/ProbCut) now see the FULL depth.
    if !is_pv && !in_check && excluded == Move::NULL {
        // Reverse Futility Pruning (margin adjusts with improving)
        let rfp_margin = if improving { tune::get(&tune::RFP_MARGIN_IMP) } else { tune::get(&tune::RFP_MARGIN_NIMP) };
        if depth <= tune::get(&tune::RFP_DEPTH) && static_eval - rfp_margin * depth >= beta && !is_decisive(beta) {
            return static_eval;
        }

        // Null Move Pruning
        // TT gate (starzix search.hpp:531-549): skip NMP when the TT already knows the node
        // fails low (UPPER bound below beta) -- the null move can hardly beat beta then.
        let tt_says_fail_low = (tt_flag & crate::tt::FLAG_TYPE_MASK) == FLAG_UPPER
            && tt_score.map_or(false, |s| s < beta);
        if !is_null && depth >= 3 && static_eval >= beta
            && pos.non_pawn_material(pos.side) > 0
            && !tt_says_fail_low
        {
            let r = tune::get(&tune::NMP_BASE) + depth / tune::get(&tune::NMP_DEPTH_DIV) + ((static_eval - beta) / tune::get(&tune::NMP_EVAL_DIV)).min(tune::get(&tune::NMP_EVAL_MAX)) + (!improving as i32);
            // Make null move
            let old_ep = pos.ep_square;
            let old_hash = pos.hash;
            if pos.ep_square != NO_SQ {
                pos.hash ^= crate::zobrist::ep_key(crate::types::file_of(pos.ep_square));
            }
            pos.ep_square = NO_SQ;
            pos.side = pos.side.flip();
            pos.hash ^= crate::zobrist::side_key();

            // Store null move info in stacks
            info.move_stack[ply_u] = Move::NULL;
            info.piece_stack[ply_u] = PieceType::None;

            // NNUE: copy accumulator (position unchanged, just side flips).
            // Borrow parent and child via split_at_mut to avoid cloning a ~4 KB accumulator.
            // AUSNAHME needs_full_refresh_per_move (TrainFaithful): der Bucket-Schluessel haengt
            // am Zugrecht, der Seitenwechsel tauscht die Bucket-Zuordnung → Kopie waere STALE
            // (falsche Buckets → Muell-Eval → kaputtes Null-Move-Pruning). Dann voll refreshen
            // (pos.side ist oben bereits gekippt → refresh nutzt die korrekten Buckets).
            if info.nnue.is_loaded() {
                if info.nnue.needs_full_refresh_per_move() {
                    info.nnue.refresh(pos, &mut info.acc_stack[ply_u + 1]);
                } else {
                    let (left, right) = info.acc_stack.split_at_mut(ply_u + 1);
                    info.nnue.copy_acc(&left[ply_u], &mut right[0]);
                }
            }

            info.hash_history.push(pos.hash);
            let old_floor = info.null_floor;
            info.null_floor = info.hash_history.len() - 1;
            let score = -pvs(pos, info, tm, -beta, -beta + 1, depth - r - 1, ply + 1, true, Move::NULL, !cut_node);

            // Unmake null move
            pos.side = pos.side.flip();
            pos.ep_square = old_ep;
            pos.hash = old_hash;
            info.hash_history.pop();
            info.null_floor = old_floor;

            if info.stopped || time::should_stop() { return 0; }
            if score >= beta {
                return if is_decisive(score) { beta } else { score };
            }
        }

        // Razoring
        if depth <= tune::get(&tune::RAZOR_DEPTH) && static_eval + tune::get(&tune::RAZOR_MARGIN) * depth < alpha {
            let score = quiescence(pos, info, tm, alpha, beta, ply);
            if score <= alpha {
                return score;
            }
        }

        // ProbCut: at high depths, do a shallow search to verify if position is much above beta.
        // Referenzmuster (Obsidian): TT-Gate (TT kennt schon einen Score < pb_beta bei ausreichender
        // Tiefe -> ueberspringen), QSearch-Vorfilter vor der vollen depth-4-Suche, TT-Store des Cutoffs.
        let pb_beta = beta + tune::get(&tune::PROBCUT_MARGIN);
        let pb_tt_refutes = tt_score.map_or(false, |s| tt_depth as i32 >= depth - 3 && s < pb_beta);
        if depth >= tune::get(&tune::PROBCUT_DEPTH) && !is_decisive(beta) && !pb_tt_refutes {
            let pb_depth = depth - 4;

            let mut pb_list = MoveList::new();
            movegen::generate_captures(pos, &mut pb_list);

            let mut pb_scores = [MaybeUninit::<i32>::uninit(); MAX_MOVES];
            for i in 0..pb_list.len {
                let mv = pb_list.moves[i];
                let victim_pt = if mv.is_ep() { PAWN } else { piece_type(pos.mailbox[mv.to() as usize]) };
                let attacker_pt = piece_type(pos.mailbox[mv.from() as usize]);
                pb_scores[i] = MaybeUninit::new((victim_pt as i32) * 10 - (attacker_pt as i32));
            }

            for i in 0..pb_list.len {
                let mv = ordering::pick_move(&mut pb_list, &mut pb_scores, i);

                if !ordering::see_ge(pos, mv, pb_beta - static_eval) {
                    continue;
                }

                // NNUE: compute delta before make_move
                let pb_delta = if info.nnue.is_loaded() {
                    Some(nnue::compute_delta(pos, mv, info.nnue.is_stm_coherent()))
                } else {
                    None
                };

                let undo = pos.make_move(mv);
                info.tt.prefetch(pos.hash);
                let ksq = pos.king_sq(pos.side.flip());
                if ksq >= 64 || attacks::is_attacked(&pos.pieces, &pos.colors, ksq, pos.side)
                    || pos.king_sq(pos.side) >= 64
                {
                    pos.unmake_move(mv, undo);
                    continue;
                }

                // NNUE: incrementally update accumulator
                if let Some(ref delta) = pb_delta {
                    if delta.king_bucket_changed && info.nnue.is_bucketed() && !info.nnue.needs_full_refresh_per_move() {
                        info.nnue.refresh_via_finny(pos, &mut info.finny, &mut info.acc_stack[ply_u + 1]);
                    } else if (delta.king_bucket_changed && info.nnue.is_bucketed()) || info.nnue.needs_full_refresh_per_move() {
                        info.nnue.refresh(pos, &mut info.acc_stack[ply_u + 1]);
                    } else {
                        let (parent, child) = if ply_u + 1 < info.acc_stack.len() {
                            let (left, right) = info.acc_stack.split_at_mut(ply_u + 1);
                            (&left[ply_u], &mut right[0])
                        } else {
                            unreachable!()
                        };
                        info.nnue.update_inc(parent, child, delta);
                    }
                }

                info.hash_history.push(pos.hash);
                // Stufe 1: QSearch-Vorfilter; nur wenn der schon pb_beta haelt, Stufe 2 volle Suche
                let mut score = -quiescence(pos, info, tm, -pb_beta, -pb_beta + 1, ply + 1);
                if score >= pb_beta {
                    score = -pvs(pos, info, tm, -pb_beta, -pb_beta + 1, pb_depth, ply + 1, false, Move::NULL, !cut_node);
                }
                pos.unmake_move(mv, undo);
                info.hash_history.pop();

                if info.stopped || time::should_stop() { return 0; }
                if score >= pb_beta {
                    info.tt.store(pos.hash, (depth - 3) as i8, FLAG_LOWER, tt_pv, score_to_tt(score, ply), raw_eval as i16, mv);
                    return score;
                }
            }
        }
    }

    // ---- IIR: Internal Iterative Reduction (late: applied AFTER pruning gates) ----
    // +55.9 Elo SPRT 09.06 vs early-IIR. Reduces only the move-loop search depth
    // (LMP/futility/LMR); the pruning gates above used the full depth.
    if tt_move == Move::NULL && depth >= 4 && !in_check {
        depth -= 1;
    }

    // ---- Move Ordering (staged picker, Gap-Runde-2 #4) ----
    // TT-Zug ohne Generierung, dann Noisy, dann (falls kein Cutoff) Quiets, zuletzt
    // schlechte Captures. `picker.skip_quiets` wird unten gesetzt, sobald LMP/Futility
    // jeden weiteren Quiet ohnehin prunen wuerden.
    let (prev_pt, prev_to) = if ply > 0 {
        (info.piece_stack[ply_u - 1], info.move_stack[ply_u - 1].to())
    } else {
        (PieceType::None, 0)
    };

    let (pp_pt, pp_to) = if ply >= 2 {
        (info.piece_stack[ply_u - 2], info.move_stack[ply_u - 2].to())
    } else {
        (PieceType::None, 0)
    };

    let counter_move = if prev_pt != PieceType::None {
        info.counter_moves.get(pos.side.flip(), prev_pt, prev_to)
    } else {
        Move::NULL
    };

    let mut picker = ordering::StagedPicker::new(tt_move);

    let mut best_score = -INFINITY;
    let mut best_move = Move::NULL;
    let mut moves_searched = 0u32;
    let old_alpha = alpha;

    // Patch B Phase 2 (Forced-Move Detection): reset per-call root tracking.
    // The LAST aspiration_search pvs() to return successfully overwrites this,
    // so post-aspiration info reflects the final root iteration.
    if is_root {
        info.root_second_best = i32::MIN;
        info.root_moves_count = 0;
    }

    // Track quiet moves for history penalty
    let mut quiet_moves = [Move::NULL; MAX_MOVES];
    let mut quiet_count = 0usize;

    // LMP threshold
    let lmp_base = tune::get(&tune::LMP_BASE);
    let lmp_threshold = if improving { lmp_base + depth * depth } else { (lmp_base + depth * depth) / 2 };

    // Futility flag
    let can_futility = !is_pv && !in_check && depth <= tune::get(&tune::FP_DEPTH)
        && static_eval + depth * tune::get(&tune::FP_MARGIN_MUL) + tune::get(&tune::FP_MARGIN_ADD) <= alpha;

    loop {
        // Der ScoreCtx borgt `info` nur fuer die Dauer des next()-Aufrufs (Schleifenrumpf
        // braucht `info` mutabel), deshalb im eigenen Block.
        let picked = {
            let ctx = ordering::ScoreCtx {
                killers: &info.killers,
                history: &info.history,
                root_history: &info.root_history,
                counter_move,
                cont_history: &info.cont_history,
                cont_history_2: &info.cont_history_2,
                capture_history: &info.capture_history,
                prev_pt, prev_to, pp_pt, pp_to,
                ply: ply_u,
            };
            picker.next(pos, &ctx)
        };
        let Some((mv, hist_score)) = picked else { break };
        // Skip excluded move (for singular extension verification)
        if mv == excluded && excluded != Move::NULL {
            continue;
        }
        // UCI searchmoves: restrict the root to the requested subset.
        if is_root && !info.root_moves.is_empty() && !info.root_moves.contains(&mv) {
            continue;
        }

        let is_quiet_move = !mv.is_capture() && !mv.is_promotion() && !mv.is_ep();

        // ---- Pre-move pruning (non-root, non-PV, not in check) ----
        if !is_root && !is_pv && !in_check && best_score > -MINIMUM_MATE_SCORE && moves_searched > 0 {
            // Late Move Pruning -- gilt ab hier fuer jeden weiteren Quiet: Picker ueberspringt
            // die Quiet-Generierung (bad captures folgen trotzdem).
            if is_quiet_move && moves_searched >= lmp_threshold as u32 {
                picker.skip_quiets = true;
                continue;
            }

            // History Pruning: skip quiet moves with very negative history
            if is_quiet_move && depth <= tune::get(&tune::HIST_PRUNE_DEPTH) && hist_score < -tune::get(&tune::HIST_PRUNE_MARGIN) * depth {
                continue;
            }

            // Futility Pruning for quiet moves (ebenfalls uniform fuer alle weiteren Quiets)
            if is_quiet_move && can_futility {
                picker.skip_quiets = true;
                continue;
            }

            // SEE-based pruning
            if depth <= tune::get(&tune::SEE_DEPTH) {
                let see_thresh = if mv.is_capture() || mv.is_ep() {
                    -depth * tune::get(&tune::SEE_CAP_MUL)
                } else {
                    -depth * tune::get(&tune::SEE_QUIET_MUL)
                };
                if !ordering::see_ge(pos, mv, see_thresh) {
                    continue;
                }
            }
        }

        // ---- Singular Extension (REBUILD 08.09.2026, Viridithas-Referenzform) ----
        // Die Alt-Form (SE-AUS 03.07: volle SE -56,7 Elo) feuerte auch an der ROOT (Multi-Cut-
        // Return ohne PV/Best-Move, Root-Tracking verschmutzt), ohne Pfad-Kappe und mit
        // Marge depth*3. Referenz: nicht an der Root, Tiefe >= 6 (+1 bei TT-PV), TT-Bound
        // Lower/Exact (Typ-Maske!), Kappe ply < 2*root_depth, Marge depth*48/64,
        // Doppel-/Dreifach-Extension (nicht-PV, Pfad-Zaehler <= 12), Multi-Cut nur nicht-PV,
        // negative Extensions (tt_score >= beta: -3+PV, Cut-Node: -2).
        let mut extension = 0;
        if !is_root && mv == tt_move && excluded == Move::NULL
            && depth >= tune::get(&tune::SE_DEPTH) + (tt_pv as i32)
            && tt_score.is_some() && !is_decisive(tt_score.unwrap())
            && tt_depth as i32 >= depth - 3
            && matches!(tt_flag & crate::tt::FLAG_TYPE_MASK, FLAG_LOWER | FLAG_EXACT)
            && ply < info.root_depth * 2
        {
            let tt_s = tt_score.unwrap();
            let se_beta = tt_s - depth * tune::get(&tune::SE_MARGIN_NUM) / 64;
            let se_depth = (depth - 1) / 2;
            let se_score = pvs(pos, info, tm, se_beta - 1, se_beta, se_depth, ply, false, mv, cut_node);
            // Die Verifikationssuche laeuft auf DIESEM Ply: ihre PV-Reste verwerfen (sonst Muell-PV-Schwanz).
            info.pv_len[ply_u] = 0;

            if info.stopped || time::should_stop() { return 0; }

            if se_score < se_beta {
                if !is_pv && info.dext_stack[ply_u] <= 12 && se_score < se_beta - SE_DEXT_MARGIN {
                    // Deutlich singulaer: doppelt (ruhiger Zug + sehr deutlich: dreifach)
                    extension = 2 + ((is_quiet_move && se_score < se_beta - SE_TEXT_MARGIN) as i32);
                } else {
                    extension = 1;
                }
            } else if !is_pv && se_score >= beta {
                // Multi-Cut: auch ohne den TT-Zug >= beta (untere Schranke des wahren Werts)
                return se_score;
            } else if tt_s >= beta {
                extension = -3 + (is_pv as i32); // leichter Multi-Cut
            } else if cut_node {
                extension = -2; // erwarteter Cut-Node, TT-Zug nicht singulaer
            }
        }

        // Passed-Pawn-Extension (unbedingt +1 bei Bauernzug auf 6./7. Reihe, kein Referenz-Muster)
        // ENTFERNT 08.09.2026 (Kandidat nopawnext): Stacking mit Check-/Singular-Extension,
        // Bench-Verdacht 3,2x nach SE-Rebuild. SPRT entscheidet.

        // NNUE: compute delta before make_move
        let mv_delta = if info.nnue.is_loaded() {
            Some(nnue::compute_delta(pos, mv, info.nnue.is_stm_coherent()))
        } else {
            None
        };

        let undo = pos.make_move(mv);
        info.tt.prefetch(pos.hash);

        // Legality check (guard against invalid king sq from hash collisions)
        let ksq = pos.king_sq(pos.side.flip());
        if ksq >= 64 || attacks::is_attacked(&pos.pieces, &pos.colors, ksq, pos.side) {
            pos.unmake_move(mv, undo);
            continue;
        }
        if pos.king_sq(pos.side) >= 64 {
            pos.unmake_move(mv, undo);
            continue;
        }

        if extension >= 2 { info.dext_stack[ply_u] += 1; }

        // Push hash for repetition detection
        info.hash_history.push(pos.hash);

        // NNUE: incrementally update accumulator (bucketed: refresh on king moves)
        if let Some(ref delta) = mv_delta {
            if delta.king_bucket_changed && info.nnue.is_bucketed() && !info.nnue.needs_full_refresh_per_move() {
                info.nnue.refresh_via_finny(pos, &mut info.finny, &mut info.acc_stack[ply_u + 1]);
            } else if (delta.king_bucket_changed && info.nnue.is_bucketed()) || info.nnue.needs_full_refresh_per_move() {
                info.nnue.refresh(pos, &mut info.acc_stack[ply_u + 1]);
            } else {
                let (parent, child) = {
                    let (left, right) = info.acc_stack.split_at_mut(ply_u + 1);
                    (&left[ply_u], &mut right[0])
                };
                info.nnue.update_inc(parent, child, delta);
            }
        }

        moves_searched += 1;

        // Track quiet moves for history penalty on cutoff
        if is_quiet_move {
            if quiet_count < MAX_MOVES {
                quiet_moves[quiet_count] = mv;
                quiet_count += 1;
            }
        }

        // Store move info in stacks
        let moved_piece = pos.mailbox[mv.to() as usize];
        let moved_pt = if mv.is_promotion() {
            mv.promo_piece_type()
        } else if moved_piece != EMPTY {
            piece_type(moved_piece)
        } else {
            PieceType::None
        };
        info.move_stack[ply_u] = mv;
        info.piece_stack[ply_u] = moved_pt;

        let new_depth = depth - 1 + extension;
        let mut score;

        // Node counting for root time management
        let nodes_before = if is_root { info.nodes } else { 0 };

        // LMR: Late Move Reductions (quiets only)
        if moves_searched > 3 && depth >= 3 && is_quiet_move && !in_check {
            // gives_check is only consumed here, so the king-attack scan is deferred
            // into the LMR gate — skipped for first moves, captures, and depth < 3.
            let gives_check = pos.is_in_check();
            let r = lmr_reduction(depth, moves_searched, is_pv, tt_pv, improving, hist_score, cut_node, static_eval, alpha, gives_check);
            let reduced_depth = (new_depth - r).max(1);
            score = -pvs(pos, info, tm, -alpha - 1, -alpha, reduced_depth, ply + 1, false, Move::NULL, !cut_node);

            // Re-search at full depth if it improved alpha
            if score > alpha && reduced_depth < new_depth {
                score = -pvs(pos, info, tm, -alpha - 1, -alpha, new_depth, ply + 1, false, Move::NULL, !cut_node);
            }
        } else if !is_pv || moves_searched > 1 {
            // Non-PV: null window search
            score = -pvs(pos, info, tm, -alpha - 1, -alpha, new_depth, ply + 1, false, Move::NULL, !cut_node);
        } else {
            // First move in PV: full window
            score = alpha + 1; // Force re-search below
        }

        // PV re-search at full window
        if is_pv && (moves_searched == 1 || score > alpha) {
            score = -pvs(pos, info, tm, -beta, -alpha, new_depth, ply + 1, false, Move::NULL, false);
        }

        pos.unmake_move(mv, undo);
        info.hash_history.pop();
        if extension >= 2 { info.dext_stack[ply_u] -= 1; }

        if info.stopped || time::should_stop() { return 0; }

        // Root: track node fraction for best move (v02 form — first-move heuristic).
        if is_root && moves_searched == 1 {
            info.best_move_nodes = info.nodes - nodes_before;
        }

        // Patch B Phase 2: root tracking for forced-move detection.
        // Track moves seen + the highest non-best score (2nd-best).
        if is_root {
            info.root_moves_count += 1;
            if score > best_score {
                if best_score != -INFINITY && best_score > info.root_second_best {
                    info.root_second_best = best_score;
                }
            } else if score > info.root_second_best {
                info.root_second_best = score;
            }
        }

        if score > best_score {
            best_score = score;
            best_move = mv;

            if score > alpha {
                alpha = score;

                // Update PV
                info.pv[ply_u][0] = mv;
                let next_len = info.pv_len[ply_u + 1];
                for j in 0..next_len {
                    info.pv[ply_u][j + 1] = info.pv[ply_u + 1][j];
                }
                info.pv_len[ply_u] = next_len + 1;

                if score >= beta {
                    // Beta cutoff: update move ordering heuristics
                    if is_quiet_move {
                        info.killers.store(ply_u, mv);
                        info.history.update(pos.side, mv, depth, true);
                        if is_root { info.root_history.update(pos.side, mv, depth, true); }

                        // Counter move
                        if prev_pt != PieceType::None {
                            info.counter_moves.store(pos.side.flip(), prev_pt, prev_to, mv);
                        }

                        // 1-ply continuation history: bonus for cutoff move
                        if prev_pt != PieceType::None {
                            let cur_pt = piece_type(pos.mailbox[mv.from() as usize]);
                            info.cont_history.update(prev_pt, prev_to, cur_pt, mv.to(), tune::stat_bonus(depth));
                        }

                        // 2-ply follow-up history: bonus for cutoff move
                        if pp_pt != PieceType::None {
                            let cur_pt = piece_type(pos.mailbox[mv.from() as usize]);
                            info.cont_history_2.update(pp_pt, pp_to, cur_pt, mv.to(), tune::stat_bonus(depth));
                        }

                        // History penalty for all quiet moves that didn't cause cutoff
                        for q in 0..quiet_count {
                            let qm = quiet_moves[q];
                            if qm != mv {
                                info.history.update(pos.side, qm, depth, false);
                                if is_root { info.root_history.update(pos.side, qm, depth, false); }
                                if prev_pt != PieceType::None || pp_pt != PieceType::None {
                                    let qpt = piece_type(pos.mailbox[qm.from() as usize]);
                                    if prev_pt != PieceType::None {
                                        info.cont_history.update(prev_pt, prev_to, qpt, qm.to(), tune::stat_malus(depth));
                                    }
                                    if pp_pt != PieceType::None {
                                        info.cont_history_2.update(pp_pt, pp_to, qpt, qm.to(), tune::stat_malus(depth));
                                    }
                                }
                            }
                        }
                    } else if mv.is_capture() || mv.is_ep() {
                        // Capture history: bonus for capture that caused cutoff
                        let cap_victim = if mv.is_ep() { PAWN } else { piece_type(pos.mailbox[mv.to() as usize]) };
                        let cap_attacker = piece_type(pos.mailbox[mv.from() as usize]);
                        info.capture_history.update(cap_attacker, mv.to(), cap_victim, depth, true);
                    }

                    break;
                }
            }
        }
    }

    // Checkmate or stalemate
    if moves_searched == 0 {
        if excluded != Move::NULL {
            // In singular extension verification, don't return mate/stalemate
            return alpha;
        }
        if in_check {
            return -MATE_SCORE + ply; // checkmate
        } else {
            return rating_contempt(pos, info); // stalemate = Remis (Contempt-Wert, Default 0)
        }
    }

    // Store in TT (don't store if excluded move search)
    if excluded == Move::NULL {
        let flag = if best_score >= beta {
            FLAG_LOWER
        } else if alpha != old_alpha {
            FLAG_EXACT
        } else {
            FLAG_UPPER
        };

        info.tt.store(
            pos.hash,
            depth as i8,
            flag,
            is_pv || tt_pv,
            score_to_tt(best_score, ply),
            raw_eval as i16,
            best_move,
        );

        // Correction history (reference pattern, 04.09.2026): learn the RESIDUAL
        // (search result - corrected static eval), only where the TT bound is
        // informative for the diff sign and the best move is not tactical.
        if ordering::CORR_HIST_ENABLED
            && !in_check
            && raw_eval != -INFINITY
            && !is_decisive(best_score)
            && !(best_move != Move::NULL
                && (best_move.is_capture() || best_move.is_ep() || best_move.is_promotion()))
            && !(flag == FLAG_LOWER && best_score <= static_eval)
            && !(flag == FLAG_UPPER && best_score >= static_eval)
        {
            let diff = best_score - static_eval;
            info.correction_history.update(pos.side, pos.pawn_hash, pos.nonpawn_hash, diff, depth);
        }
    }

    best_score
}

/// Quiescence search — only captures
fn quiescence(
    pos: &mut Position,
    info: &mut SearchInfo,
    tm: &mut TimeManager,
    mut alpha: i32,
    beta: i32,
    ply: i32,
) -> i32 {
    info.nodes += 1;

    if info.nodes & 2047 == 0 {
        // Helper threads flush their node delta to the shared counter
        // so main thread's UCI nps reflects the whole cluster.
        if info.silent {
            let delta = info.nodes - info.synced_nodes;
            info.helper_nodes.fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
            info.synced_nodes = info.nodes;
        }
        if tm.should_stop_hard(info.nodes) {
            info.stopped = true;
            return 0;
        }
    }

    if ply > info.seldepth {
        info.seldepth = ply;
    }

    let ply_u = ply as usize;

    if ply >= MAX_PLY as i32 - 1 {
        return evaluate_pos(pos, info, ply_u);
    }

    // Ensure NNUE accumulator is computed
    if info.nnue.is_loaded() && !info.acc_stack[ply_u].computed {
        if info.nnue.is_bucketed() && !info.nnue.needs_full_refresh_per_move() {
            info.nnue.refresh_via_finny(pos, &mut info.finny, &mut info.acc_stack[ply_u]);
        } else {
            info.nnue.refresh(pos, &mut info.acc_stack[ply_u]);
        }
    }

    // Only handle check evasions if not too deep (prevent search explosion)
    let in_check = pos.is_in_check() && ply < 80;

    // TT probe in qsearch
    let mut qs_tt_move = Move::NULL;
    if let Some(entry) = info.tt.probe(pos.hash) {
        let tt_s = score_from_tt(entry.score, ply, pos.halfmove_clock as i32);
        qs_tt_move = entry.best_move;
        // TT cutoff in qsearch (not when in check — need to verify we have evasions)
        if !in_check {
            match entry.flag & crate::tt::FLAG_TYPE_MASK {
                FLAG_EXACT => return tt_s,
                FLAG_LOWER if tt_s >= beta => return tt_s,
                FLAG_UPPER if tt_s <= alpha => return tt_s,
                _ => {}
            }
        }
    }

    // Standing pat (not allowed when in check — must find an evasion)
    // raw_stand_pat = UNKORRIGIERTE Bewertung: NUR dieser Wert geht als TT-eval in den Store.
    // Bis 23.10.2026 speicherte die QS den korrigierten stand_pat; die Hauptsuche liest
    // entry.eval als raw_eval und addiert die Korrektur erneut -> Doppelkorrektur an jedem
    // Knoten, der zuerst in der QS lag (Horizont jeder Iteration), und correction_history
    // lernte das Residuum gegen den doppelt korrigierten Wert (Obsidian: rawStaticEval).
    let raw_stand_pat = if in_check { -INFINITY } else { evaluate_pos(pos, info, ply_u) };
    let stand_pat = if in_check {
        -INFINITY
    } else if ordering::CORR_HIST_ENABLED {
        // Same corrected eval as the main search (reference engines correct in qsearch too).
        (raw_stand_pat + info.correction_history.get(pos.side, pos.pawn_hash, pos.nonpawn_hash))
            .clamp(-MINIMUM_TB_WIN_SCORE + 1, MINIMUM_TB_WIN_SCORE - 1)
    } else {
        raw_stand_pat
    };

    if !in_check {
        if stand_pat >= beta {
            return stand_pat;
        }
    }
    let mut best_score = stand_pat;
    let old_alpha = alpha;
    if stand_pat > alpha {
        alpha = stand_pat;
    }

    // Generate moves: all evasions when in check, captures only otherwise
    let mut list = MoveList::new();
    if in_check {
        movegen::generate_all(pos, &mut list);
    } else {
        movegen::generate_captures(pos, &mut list);
    }

    // Move scoring: TT move first, then MVV-LVA for captures, 0 for quiet evasions.
    // Every position 0..list.len is written below — quiet evasions get an explicit 0.
    let mut scores = [MaybeUninit::<i32>::uninit(); MAX_MOVES];
    for i in 0..list.len {
        let mv = list.moves[i];
        let s = if mv == qs_tt_move {
            10_000_000
        } else if mv.is_capture() || mv.is_ep() {
            let victim_pt = if mv.is_ep() {
                PAWN
            } else {
                piece_type(pos.mailbox[mv.to() as usize])
            };
            let attacker_pt = piece_type(pos.mailbox[mv.from() as usize]);
            (victim_pt as i32) * 10 - (attacker_pt as i32)
        } else {
            // Quiet evasion — searched after captures
            0
        };
        scores[i] = MaybeUninit::new(s);
    }

    let mut best_qs_move = Move::NULL;
    let mut legal_moves = 0u32;

    for i in 0..list.len {
        let mv = ordering::pick_move(&mut list, &mut scores, i);

        // Pruning only for captures when not in check
        if !in_check {
            // QS futility (reference form, Obsidian 584-588): if even a flat margin above the
            // stand-pat cannot reach alpha, skip the capture unless it wins material (SEE >= 1),
            // and back the futility value up into best_score (the node is not worse than that).
            let futility = stand_pat + tune::get(&tune::QS_FP_MARGIN);
            if futility <= alpha && !mv.is_promotion() && !ordering::see_ge(pos, mv, 1) {
                if futility > best_score { best_score = futility; }
                continue;
            }

            // SEE pruning in qsearch (reference form, Obsidian 590): skip any move whose SEE falls
            // below a small negative margin, regardless of attacker/victim piece types.
            if !ordering::see_ge(pos, mv, tune::get(&tune::QS_SEE_MARGIN)) {
                continue;
            }
        }

        // NNUE: compute delta before make_move
        let qs_delta = if info.nnue.is_loaded() {
            Some(nnue::compute_delta(pos, mv, info.nnue.is_stm_coherent()))
        } else {
            None
        };

        let undo = pos.make_move(mv);
        info.tt.prefetch(pos.hash);

        // Legality check (guard against invalid king sq from hash collisions)
        let ksq = pos.king_sq(pos.side.flip());
        if ksq >= 64 || attacks::is_attacked(&pos.pieces, &pos.colors, ksq, pos.side)
            || pos.king_sq(pos.side) >= 64
        {
            pos.unmake_move(mv, undo);
            continue;
        }

        legal_moves += 1;

        // NNUE: incrementally update accumulator (bucketed: refresh on king moves)
        if let Some(ref delta) = qs_delta {
            if delta.king_bucket_changed && info.nnue.is_bucketed() && !info.nnue.needs_full_refresh_per_move() {
                info.nnue.refresh_via_finny(pos, &mut info.finny, &mut info.acc_stack[ply_u + 1]);
            } else if (delta.king_bucket_changed && info.nnue.is_bucketed()) || info.nnue.needs_full_refresh_per_move() {
                info.nnue.refresh(pos, &mut info.acc_stack[ply_u + 1]);
            } else {
                let (parent, child) = {
                    let (left, right) = info.acc_stack.split_at_mut(ply_u + 1);
                    (&left[ply_u], &mut right[0])
                };
                info.nnue.update_inc(parent, child, delta);
            }
        }

        let score = -quiescence(pos, info, tm, -beta, -alpha, ply + 1);

        pos.unmake_move(mv, undo);

        if info.stopped || time::should_stop() { return 0; }

        if score >= beta {
            // Store TT entry for beta cutoff
            info.tt.store(pos.hash, 0, FLAG_LOWER, beta - old_alpha > 1, score_to_tt(score, ply), raw_stand_pat as i16, mv);
            return score;
        }
        if score > best_score {
            best_score = score;
            best_qs_move = mv;
            if score > alpha {
                alpha = score;
            }
        }
    }

    // Checkmate detection in qsearch (in check, no legal moves)
    if in_check && legal_moves == 0 {
        return -MATE_SCORE + ply;
    }

    // Store TT entry
    let qs_flag = if best_score > old_alpha { FLAG_EXACT } else { FLAG_UPPER };
    let eval_store = if in_check { 0i16 } else { raw_stand_pat as i16 };
    info.tt.store(pos.hash, 0, qs_flag, beta - old_alpha > 1, score_to_tt(best_score, ply), eval_store, best_qs_move);

    best_score
}

/// Pre-computed LMR reduction table: LMR_TABLE[depth][moves_searched]
/// Avoids ln() calls in the hot path.
static mut LMR_TABLE: [[i32; MAX_PLY]; MAX_PLY] = [[0i32; MAX_PLY]; MAX_PLY];

/// Initialize LMR table at startup (called from main.rs) and at the start of each
/// search to pick up SPSA-tuned LMR_DIVISOR changes via setoption.
pub fn init_lmr() {
    let divisor = tune::get(&tune::LMR_DIVISOR) as f64 / 100.0;
    unsafe {
        for d in 1..MAX_PLY {
            for m in 1..MAX_PLY {
                LMR_TABLE[d][m] = ((d as f64).ln() * (m as f64).ln() / divisor) as i32;
            }
        }
    }
}

/// LMR reduction with history, improving, cut-node, eval-gap, and gives-check adjustments
// LMR_TABLE is filled once in init_lmr() at startup, then only read.
#[allow(static_mut_refs)]
#[inline]
fn lmr_reduction(depth: i32, moves_searched: u32, is_pv: bool, tt_pv: bool, improving: bool, hist_score: i32, cut_node: bool, static_eval: i32, alpha: i32, gives_check: bool) -> i32 {
    let d = (depth as usize).min(MAX_PLY - 1);
    let m = (moves_searched as usize).min(MAX_PLY - 1);
    // SAFETY: d, m are clamped to MAX_PLY-1; LMR_TABLE is [[i32; MAX_PLY]; MAX_PLY].
    let mut r = unsafe { *LMR_TABLE.get_unchecked(d).get_unchecked(m) };

    // PV / TT-PV nodes: reduce less (PV now or was PV in previous search)
    if is_pv || tt_pv { r -= 1; }

    // Not improving: reduce more
    if !improving { r += 1; }

    // Cut nodes: reduce more (expected to fail high, so less effort on alternatives)
    if cut_node { r += 1; }

    // Good history: reduce less; bad history: reduce more
    r -= (hist_score / tune::get(&tune::LMR_HIST_DIV)).max(-2).min(2);

    // Eval gap: when static eval is well above alpha, reduce more aggressively
    // Position is likely winning, so less effort on late quiet moves
    if static_eval - alpha >= 150 {
        r += 1;
    }

    // Gives check: tactically important, reduce less
    if gives_check {
        r -= 1;
    }

    r.max(0).min(depth - 2)
}

#[cfg(test)]
mod contempt_color_tests {
    use super::*;
    use crate::tt::TTable;

    fn info_root(side: Color) -> SearchInfo {
        let mut info = SearchInfo::new(TTable::new_shared(1));
        info.root_side = side;
        info
    }

    /// Prefill (Wurzel = Gegner) und Hauptsuche (Wurzel = wir) muessen an demselben Knoten
    /// denselben Remis-Contempt liefern, sobald die Partiefarbe gesetzt ist.
    #[test]
    fn prefill_and_main_search_agree_once_color_is_set() {
        crate::init_tables();
        set_contempt(30);
        let pos_white_to_move = Position::from_fen(crate::board::STARTPOS_FEN).unwrap();
        let pos_black_to_move = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1").unwrap();

        // Ohne Farbe (UCI-Verhalten): Vorzeichen haengt an root_side -> Prefill/Hauptsuche widersprechen sich
        set_contempt_color(None);
        let main = rating_contempt(&pos_white_to_move, &info_root(WHITE));
        let prefill = rating_contempt(&pos_white_to_move, &info_root(BLACK));
        assert_eq!(main, -30);
        assert_eq!(prefill, 30);

        // Mit Farbe (wir = Weiss): beide Suchen identisch, an beiden Knotentypen
        set_contempt_color(Some(WHITE));
        for root in [WHITE, BLACK] {
            assert_eq!(rating_contempt(&pos_white_to_move, &info_root(root)), -30);
            assert_eq!(rating_contempt(&pos_black_to_move, &info_root(root)), 30);
        }
        set_contempt_color(None);
        set_contempt(0);
    }
}

#[cfg(test)]
mod repetition_tests {
    use super::*;
    use crate::tt::TTable;

    /// hashes = Partiehistorie (game_len Eintraege, letzter = Wurzel) + Suchpfad.
    fn info_with(hashes: &[u64], game_len: usize, null_floor: usize) -> SearchInfo {
        let mut info = SearchInfo::new(TTable::new_shared(1));
        info.hash_history = hashes.to_vec();
        info.game_history_len = game_len;
        info.null_floor = null_floor;
        info
    }

    /// Im Suchbaum: Schlagzug -> P (hmc 0), 4 reversible Plies zurueck nach P -> Zweifach = Remis.
    #[test]
    fn post_capture_position_in_tree_is_seen_after_four_plies() {
        let p = 0xAAAA_u64;
        // Wurzel = Index 0 (irgendeine Stellung), danach alles im Baum
        let info = info_with(&[7, p, 1, 2, 3, p], 1, 0);
        assert!(!is_repetition(&info, p, 4)); // v3: altes Fenster, Index len-1-hmc nicht sichtbar
        assert!(is_repetition(&info, p, 5));
        assert!(!is_repetition(&info, p, 2)); // Fenster zu kurz
        assert!(!is_repetition(&info, p, 0));
        assert!(!is_repetition(&info, p, 1));
    }

    /// Gegen die Partiehistorie: einmaliges Auftreten vor der Wurzel ist KEIN Remis (SF-Regel),
    /// zweimaliges (Dreifach insgesamt) schon.
    #[test]
    fn repetition_against_game_history_needs_threefold() {
        let p = 0xBBBB_u64;
        // Historie [P, a, b, c, R] (Wurzel R), Baum [d, P]: P einmal vor der Wurzel -> kein Remis
        let info = info_with(&[p, 1, 2, 3, 9, 4, p], 5, 0);
        assert!(!is_repetition(&info, p, 50));
        // Historie [P, a, P, c, R], Baum [d, P]: P zweimal vor der Wurzel -> Dreifach -> Remis
        let info = info_with(&[p, 1, p, 3, 9, 4, p], 5, 0);
        assert!(is_repetition(&info, p, 50));
        // Wurzel selbst = P, Baum kehrt nach 4 Plies zurueck: Wurzel zaehlt als "vor der Wurzel"
        // (SF: repetition < ply) -> einmal = kein Remis
        let info = info_with(&[p, 1, 2, 3, p], 1, 0);
        assert!(!is_repetition(&info, p, 50));
        // ... ausser P stand schon in der Historie vor der Wurzel
        let info = info_with(&[p, 1, p, 1, 2, 3, p], 3, 0);
        assert!(is_repetition(&info, p, 50));
    }

    #[test]
    fn odd_distance_ignored_and_six_plies_back() {
        let p = 0xCCCC_u64;
        let info = info_with(&[0, p, 1, 2, p, 4, 5, p], 1, 0);
        assert!(is_repetition(&info, p, 7)); // v3-Fenster // Index 4 (Distanz 3? nein: len 8, len-3=5, len-5=3, len-7=1) -> Index 1 trifft
        let info2 = info_with(&[0, 9, 1, 2, p, 4, 5, p], 1, 0);
        assert!(!is_repetition(&info2, p, 7)); // Index 4 = ungerade Distanz -> nie verglichen
    }

    #[test]
    fn null_floor_blocks_positions_before_null_move() {
        let p = 0xDDDD_u64;
        // [R, P, a, N(ullkind), c, P]: P im Baum (Index 1) vor dem Nullzug (Nullkind Index 3)
        let info = info_with(&[0, p, 1, 2, 3, p], 1, 3);
        assert!(!is_repetition(&info, p, 10));
        let info = info_with(&[0, p, 1, 2, 3, p], 1, 0);
        assert!(is_repetition(&info, p, 10));
    }

    #[test]
    fn hmc_larger_than_history_is_safe() {
        let p = 0xEEEE_u64;
        let info = info_with(&[0, p, 1, p], 1, 0);
        assert!(is_repetition(&info, p, 50));
        let info = info_with(&[1, 2], 1, 0);
        assert!(!is_repetition(&info, p, 50));
    }
}
