// ---- Move Ordering ----
// Priority: TT move > Good captures (MVV-LVA + SEE) > Killers > Counter move > Quiet (history + cont) > Bad captures

use std::mem::MaybeUninit;

use crate::types::*;
use crate::board::Position;
use crate::attacks;
use crate::magic;
use crate::bitboard::*;
use crate::tune;

const TT_SCORE: i32 = 10_000_000;
const GOOD_CAPTURE_BASE: i32 = 5_000_000;
const KILLER1_SCORE: i32 = 900_000;
const KILLER2_SCORE: i32 = 800_000;
const COUNTER_MOVE_SCORE: i32 = 700_000;
const ROOT_HISTORY_MUL: i32 = 4; // Alexandria: rootNode * 4 * rootHistory in der Quiet-Ordnung
const BAD_CAPTURE: i32 = -1_000_000;

// MVV-LVA values: victim * 10 - attacker (higher = search first)
const MVV_LVA: [[i32; 6]; 6] = [
    // Attacker: P   N   B   R   Q   K    Victim: Pawn
    [15, 14, 13, 12, 11, 10],
    // Victim: Knight
    [25, 24, 23, 22, 21, 20],
    // Victim: Bishop
    [35, 34, 33, 32, 31, 30],
    // Victim: Rook
    [45, 44, 43, 42, 41, 40],
    // Victim: Queen
    [55, 54, 53, 52, 51, 50],
    // Victim: King (shouldn't happen)
    [0, 0, 0, 0, 0, 0],
];

pub const MAX_PLY: usize = 128;

// ---- Full SEE (Static Exchange Evaluation) ----

const SEE_VAL: [i32; 7] = [100, 320, 330, 500, 1000, 20000, 0]; // P N B R Q K None

/// All pieces attacking a square given an occupancy
#[inline]
fn attackers_to_sq(pos: &Position, sq: Square, occ: u64) -> u64 {
    // Pawn attacks: white pawns that attack sq = squares a black pawn on sq would attack
    (attacks::pawn_attacks(BLACK, sq) & pos.pieces[PAWN.index()] & pos.colors[WHITE.index()])
    | (attacks::pawn_attacks(WHITE, sq) & pos.pieces[PAWN.index()] & pos.colors[BLACK.index()])
    | (attacks::knight_attacks(sq) & pos.pieces[KNIGHT.index()])
    | (magic::bishop_attacks(sq, occ) & (pos.pieces[BISHOP.index()] | pos.pieces[QUEEN.index()]))
    | (magic::rook_attacks(sq, occ) & (pos.pieces[ROOK.index()] | pos.pieces[QUEEN.index()]))
    | (attacks::king_attacks(sq) & pos.pieces[KING.index()])
}

/// Static Exchange Evaluation: returns true if SEE of move >= threshold
#[inline]
pub fn see_ge(pos: &Position, mv: Move, threshold: i32) -> bool {
    if mv.is_castle() { return threshold <= 0; }

    let from = mv.from();
    let to = mv.to();

    // Safety guard against invalid squares
    if from >= 64 || to >= 64 { return false; }

    // Compute initial balance after our capture
    let mut balance = if mv.is_ep() { SEE_VAL[0] }
                      else if mv.is_capture() { SEE_VAL[piece_type(pos.mailbox[to as usize]).index()] }
                      else { 0 };
    if mv.is_promotion() {
        balance += SEE_VAL[mv.promo_piece_type().index()] - SEE_VAL[0];
    }
    balance -= threshold;
    if balance < 0 { return false; }

    // Cost of losing our piece
    let our_val = if mv.is_promotion() { SEE_VAL[mv.promo_piece_type().index()] }
                  else { SEE_VAL[piece_type(pos.mailbox[from as usize]).index()] };
    balance -= our_val;
    if balance >= 0 { return true; }

    // Iterative exchange: occupancy with from and to removed (X-ray through both)
    let mut occ = pos.occupancy() ^ bit(from) ^ bit(to);
    if mv.is_ep() {
        occ ^= bit(if pos.side == WHITE { to - 8 } else { to + 8 });
    }

    let diag = pos.pieces[BISHOP.index()] | pos.pieces[QUEEN.index()];
    let orth = pos.pieces[ROOK.index()] | pos.pieces[QUEEN.index()];

    let mut attackers = attackers_to_sq(pos, to, occ) & occ;
    let mut stm = pos.side; // will be flipped at loop start
    let mut result = true;

    loop {
        stm = stm.flip();
        let stm_attackers = attackers & pos.colors[stm.index()];
        if stm_attackers == 0 { break; }

        result = !result;

        // Find least valuable attacker
        let (pt, piece_bb);
        if stm_attackers & pos.pieces[PAWN.index()] != 0 {
            pt = PAWN; piece_bb = stm_attackers & pos.pieces[PAWN.index()];
        } else if stm_attackers & pos.pieces[KNIGHT.index()] != 0 {
            pt = KNIGHT; piece_bb = stm_attackers & pos.pieces[KNIGHT.index()];
        } else if stm_attackers & pos.pieces[BISHOP.index()] != 0 {
            pt = BISHOP; piece_bb = stm_attackers & pos.pieces[BISHOP.index()];
        } else if stm_attackers & pos.pieces[ROOK.index()] != 0 {
            pt = ROOK; piece_bb = stm_attackers & pos.pieces[ROOK.index()];
        } else if stm_attackers & pos.pieces[QUEEN.index()] != 0 {
            pt = QUEEN; piece_bb = stm_attackers & pos.pieces[QUEEN.index()];
        } else {
            // King: if opponent still has attackers, king can't hold
            if attackers & pos.colors[stm.flip().index()] != 0 {
                result = !result;
            }
            break;
        }

        // Negamax balance
        balance = -balance - 1 - SEE_VAL[pt.index()];
        if balance >= 0 { break; }

        // Remove piece from occupancy, update X-ray
        occ ^= bit(lsb(piece_bb));
        if pt == PAWN || pt == BISHOP || pt == QUEEN {
            attackers |= magic::bishop_attacks(to, occ) & diag;
        }
        if pt == ROOK || pt == QUEEN {
            attackers |= magic::rook_attacks(to, occ) & orth;
        }
        attackers &= occ;
    }

    result
}

// ---- Killer moves (2 per ply) ----

pub struct Killers {
    pub moves: [[Move; 2]; MAX_PLY],
}

impl Killers {
    pub fn new() -> Self {
        Killers {
            moves: [[Move::NULL; 2]; MAX_PLY],
        }
    }

    pub fn store(&mut self, ply: usize, mv: Move) {
        if ply >= MAX_PLY { return; }
        if self.moves[ply][0] != mv {
            self.moves[ply][1] = self.moves[ply][0];
            self.moves[ply][0] = mv;
        }
    }

    #[inline]
    pub fn is_killer(&self, ply: usize, mv: Move) -> Option<i32> {
        if ply >= MAX_PLY { return None; }
        if self.moves[ply][0] == mv {
            Some(KILLER1_SCORE)
        } else if self.moves[ply][1] == mv {
            Some(KILLER2_SCORE)
        } else {
            None
        }
    }

    pub fn clear(&mut self) {
        for k in self.moves.iter_mut() {
            *k = [Move::NULL; 2];
        }
    }
}

// ---- History heuristic [color][from][to] ----

pub struct History {
    pub table: [[[i32; 64]; 64]; 2],
}

impl History {
    pub fn new() -> Self {
        History {
            table: [[[0; 64]; 64]; 2],
        }
    }

    #[inline]
    pub fn get(&self, color: Color, mv: Move) -> i32 {
        self.table[color.index()][mv.from() as usize][mv.to() as usize]
    }

    #[inline]
    pub fn update(&mut self, color: Color, mv: Move, depth: i32, is_good: bool) {
        let bonus = if is_good { tune::stat_bonus(depth) } else { tune::stat_malus(depth) };
        let entry = &mut self.table[color.index()][mv.from() as usize][mv.to() as usize];
        // Gravity: dampen old values
        *entry += bonus - *entry * bonus.abs() / 16384;
    }

    /// Age all entries by halving (call at start of each search)
    pub fn age(&mut self) {
        for color in self.table.iter_mut() {
            for from in color.iter_mut() {
                for to in from.iter_mut() {
                    *to /= 2;
                }
            }
        }
    }

    pub fn clear(&mut self) {
        self.table = [[[0; 64]; 64]; 2];
    }
}

// ---- Counter Move heuristic [color][piece_type][to] ----

pub struct CounterMoves {
    table: [[[Move; 64]; 6]; 2],
}

impl CounterMoves {
    pub fn new() -> Self {
        CounterMoves { table: [[[Move::NULL; 64]; 6]; 2] }
    }

    #[inline]
    pub fn get(&self, color: Color, pt: PieceType, to: Square) -> Move {
        self.table[color.index()][pt.index()][to as usize]
    }

    #[inline]
    pub fn store(&mut self, color: Color, pt: PieceType, to: Square, mv: Move) {
        self.table[color.index()][pt.index()][to as usize] = mv;
    }

    pub fn clear(&mut self) {
        self.table = [[[Move::NULL; 64]; 6]; 2];
    }
}

// ---- Continuation History [prev_pt][prev_to][cur_pt][cur_to] ----

pub struct ContHistory {
    table: Box<[[[[i16; 64]; 6]; 64]; 6]>,
}

impl ContHistory {
    pub fn new() -> Self {
        ContHistory { table: Box::new([[[[0i16; 64]; 6]; 64]; 6]) }
    }

    #[inline]
    pub fn get(&self, prev_pt: PieceType, prev_to: Square, cur_pt: PieceType, cur_to: Square) -> i32 {
        self.table[prev_pt.index()][prev_to as usize][cur_pt.index()][cur_to as usize] as i32
    }

    #[inline]
    pub fn update(&mut self, prev_pt: PieceType, prev_to: Square, cur_pt: PieceType, cur_to: Square, bonus: i32) {
        let entry = &mut self.table[prev_pt.index()][prev_to as usize][cur_pt.index()][cur_to as usize];
        // bonus kommt bereits ueber tune::stat_bonus/stat_malus gekappt/skaliert vom Aufrufer (search.rs),
        // keine eigene ad-hoc-Klemme mehr (Obsidian teilt dieselbe statBonus/statMalus-Skala, search.cpp:405-413).
        let b = bonus as i16;
        *entry += b - (*entry as i32 * b.abs() as i32 / 16384) as i16;
    }

    pub fn age(&mut self) {
        for a in self.table.iter_mut() {
            for b in a.iter_mut() {
                for c in b.iter_mut() {
                    for d in c.iter_mut() {
                        *d /= 2;
                    }
                }
            }
        }
    }

    pub fn clear(&mut self) {
        for a in self.table.iter_mut() {
            for b in a.iter_mut() {
                for c in b.iter_mut() {
                    for d in c.iter_mut() {
                        *d = 0;
                    }
                }
            }
        }
    }
}

// ---- Capture History [attacker_piece_type][to_sq][victim_piece_type] ----

pub struct CaptureHistory {
    table: [[[i32; 6]; 64]; 6],
}

impl CaptureHistory {
    pub fn new() -> Self {
        CaptureHistory { table: [[[0; 6]; 64]; 6] }
    }

    #[inline]
    pub fn get(&self, attacker: PieceType, to: Square, victim: PieceType) -> i32 {
        self.table[attacker.index()][to as usize][victim.index()]
    }

    #[inline]
    pub fn update(&mut self, attacker: PieceType, to: Square, victim: PieceType, depth: i32, is_good: bool) {
        let bonus = if is_good { tune::stat_bonus(depth) } else { tune::stat_malus(depth) };
        let entry = &mut self.table[attacker.index()][to as usize][victim.index()];
        *entry += bonus - *entry * bonus.abs() / 16384;
    }

    pub fn age(&mut self) {
        for a in self.table.iter_mut() {
            for t in a.iter_mut() {
                for v in t.iter_mut() {
                    *v /= 2;
                }
            }
        }
    }

    pub fn clear(&mut self) {
        self.table = [[[0; 6]; 64]; 6];
    }
}

// ---- Move scoring (staged picker) ----
// Gap-Runde-2 #4 (Alexandria movepicker.cpp): Zuege werden NICHT mehr komplett erzeugt und
// gescored, bevor der erste probiert wird. Reihenfolge ist dieselbe wie zuvor
// (TT > gute Captures/Promos > Killer/Counter/History-Quiets > schlechte Captures), aber
// (1) der TT-Zug wird ohne jede Generierung gespielt (`movegen::is_pseudo_legal`),
// (2) Quiets werden erst erzeugt+gescored, wenn Noisy keinen Cutoff brachte,
// (3) `skip_quiets` (LMP/Futility greifen fuer ALLE weiteren Quiets) laesst die
//     Quiet-Generierung ganz aus; die schlechten Captures kommen trotzdem noch dran.

/// Immutable ordering inputs; rebuilt per `next()`-call (borrows of `SearchInfo` must not
/// outlive the call, the search loop needs `info` mutably).
pub struct ScoreCtx<'a> {
    pub killers: &'a Killers,
    pub history: &'a History,
    pub root_history: &'a History,
    pub counter_move: Move,
    pub cont_history: &'a ContHistory,
    pub cont_history_2: &'a ContHistory,
    pub capture_history: &'a CaptureHistory,
    pub prev_pt: PieceType,
    pub prev_to: Square,
    pub pp_pt: PieceType,
    pub pp_to: Square,
    pub ply: usize,
}

#[inline]
fn score_noisy(pos: &Position, mv: Move, capture_history: &CaptureHistory) -> i32 {
    if mv.is_capture() || mv.is_ep() {
        // MVV-LVA + SEE classification + capture history tie-breaker
        let victim_pt = if mv.is_ep() {
            PAWN
        } else {
            piece_type(pos.mailbox[mv.to() as usize])
        };
        let attacker_pt = piece_type(pos.mailbox[mv.from() as usize]);
        let mvv_lva = MVV_LVA[victim_pt.index()][attacker_pt.index()];
        let cap_hist = capture_history.get(attacker_pt, mv.to(), victim_pt) / 32;

        // Quick check: attacker <= victim is always good (skip expensive SEE)
        if (attacker_pt as u8) <= (victim_pt as u8) || victim_pt == QUEEN || see_ge(pos, mv, 0) {
            GOOD_CAPTURE_BASE + mvv_lva + cap_hist
        } else {
            BAD_CAPTURE + mvv_lva + cap_hist
        }
    } else {
        // quiet promotion
        GOOD_CAPTURE_BASE + 60
    }
}

#[inline]
fn score_quiet(pos: &Position, mv: Move, c: &ScoreCtx) -> i32 {
    if let Some(killer_score) = c.killers.is_killer(c.ply, mv) {
        killer_score
    } else if mv == c.counter_move && c.counter_move != Move::NULL {
        COUNTER_MOVE_SCORE
    } else {
        // Quiet move: history + continuation history (+ root history at ply 0)
        let us = pos.side;
        let h = c.history.get(us, mv);
        let cur_pt = piece_type(pos.mailbox[mv.from() as usize]);
        let ch = if c.prev_pt != PieceType::None {
            c.cont_history.get(c.prev_pt, c.prev_to, cur_pt, mv.to())
        } else { 0 };
        let ch2 = if c.pp_pt != PieceType::None {
            c.cont_history_2.get(c.pp_pt, c.pp_to, cur_pt, mv.to())
        } else { 0 };
        let rh = if c.ply == 0 { ROOT_HISTORY_MUL * c.root_history.get(us, mv) } else { 0 };
        h + ch + ch2 + rh
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage { Tt, GenNoisy, GoodNoisy, GenQuiet, Quiet, BadNoisy, Done }

pub struct StagedPicker {
    list: MoveList,
    scores: [MaybeUninit<i32>; MAX_MOVES],
    /// noisy moves live in `list[0..noisy_end]`, quiets in `list[noisy_end..list.len]`
    noisy_end: usize,
    noisy_idx: usize,
    quiet_idx: usize,
    stage: Stage,
    tt_move: Move,
    /// Set by the search once LMP/Futility prune every further quiet: the quiet stage is
    /// skipped entirely (no generation, no scoring); bad captures still follow.
    pub skip_quiets: bool,
}

impl StagedPicker {
    pub fn new(tt_move: Move) -> Self {
        StagedPicker {
            list: MoveList::new(),
            scores: [MaybeUninit::uninit(); MAX_MOVES],
            noisy_end: 0,
            noisy_idx: 0,
            quiet_idx: 0,
            stage: Stage::Tt,
            tt_move,
            skip_quiets: false,
        }
    }

    /// Selection step over `[lo, hi)`: swap the best-scored move to `lo`, return it.
    /// SAFETY: every slot in `[lo, hi)` was written by the Gen* stage that filled it.
    #[inline]
    fn pick_best(&mut self, lo: usize, hi: usize) -> (Move, i32) {
        let mut best_idx = lo;
        let mut best_score = unsafe { self.scores[lo].assume_init() };
        for i in (lo + 1)..hi {
            let s = unsafe { self.scores[i].assume_init() };
            if s > best_score {
                best_score = s;
                best_idx = i;
            }
        }
        if best_idx != lo {
            self.list.moves.swap(lo, best_idx);
            self.scores.swap(lo, best_idx);
        }
        (self.list.moves[lo], best_score)
    }

    /// Next move in ordering, with its ordering score (history score for quiets, as the
    /// search's LMR/history-pruning gates expect). `None` when exhausted.
    pub fn next(&mut self, pos: &Position, c: &ScoreCtx) -> Option<(Move, i32)> {
        loop {
            match self.stage {
                Stage::Tt => {
                    self.stage = Stage::GenNoisy;
                    if self.tt_move != Move::NULL && crate::movegen::is_pseudo_legal(pos, self.tt_move) {
                        return Some((self.tt_move, TT_SCORE));
                    }
                }
                Stage::GenNoisy => {
                    crate::movegen::generate_noisy(pos, &mut self.list);
                    // Score, dropping the TT move (already played) by compaction.
                    let mut w = 0;
                    for i in 0..self.list.len {
                        let mv = self.list.moves[i];
                        if mv == self.tt_move { continue; }
                        self.list.moves[w] = mv;
                        self.scores[w] = MaybeUninit::new(score_noisy(pos, mv, c.capture_history));
                        w += 1;
                    }
                    self.list.len = w;
                    self.noisy_end = w;
                    self.noisy_idx = 0;
                    self.stage = Stage::GoodNoisy;
                }
                Stage::GoodNoisy => {
                    if self.noisy_idx < self.noisy_end {
                        let (mv, s) = self.pick_best(self.noisy_idx, self.noisy_end);
                        if s >= 0 {
                            self.noisy_idx += 1;
                            return Some((mv, s));
                        }
                        // best remaining noisy is a losing capture: defer behind the quiets
                    }
                    self.stage = Stage::GenQuiet;
                }
                Stage::GenQuiet => {
                    if self.skip_quiets {
                        self.stage = Stage::BadNoisy;
                        continue;
                    }
                    let start = self.list.len; // == noisy_end
                    crate::movegen::generate_quiets(pos, &mut self.list);
                    let mut w = start;
                    for i in start..self.list.len {
                        let mv = self.list.moves[i];
                        if mv == self.tt_move { continue; }
                        self.list.moves[w] = mv;
                        self.scores[w] = MaybeUninit::new(score_quiet(pos, mv, c));
                        w += 1;
                    }
                    self.list.len = w;
                    self.quiet_idx = start;
                    self.stage = Stage::Quiet;
                }
                Stage::Quiet => {
                    if !self.skip_quiets && self.quiet_idx < self.list.len {
                        let (mv, s) = self.pick_best(self.quiet_idx, self.list.len);
                        self.quiet_idx += 1;
                        return Some((mv, s));
                    }
                    self.stage = Stage::BadNoisy;
                }
                Stage::BadNoisy => {
                    if self.noisy_idx < self.noisy_end {
                        let (mv, s) = self.pick_best(self.noisy_idx, self.noisy_end);
                        self.noisy_idx += 1;
                        return Some((mv, s));
                    }
                    self.stage = Stage::Done;
                }
                Stage::Done => return None,
            }
        }
    }
}

// ---- Correction History ----
// Tracks the average error between static eval and search score and corrects the
// static eval used for pruning decisions. REBUILT 04.09.2026 after the reference
// pattern (Stockfish / Alexandria / Obsidian; chess_engines #80), all four axes:
//   1. update gating: TT-bound direction must agree with the diff sign, no tactical
//      best move (gating lives at the call site in search.rs)
//   2. residual learning target: diff = search_score - CORRECTED static eval
//      (makes multi-table summation self-limiting; raw target + sum blew bench 60x)
//   3. gravity update (`e += bonus - e*|bonus|/LIMIT`), bonus clamp ±LIMIT/4, entry
//      clamp ±LIMIT, small final cp scale (max ±60/±70/±70 cp per table)
//   4. keys: pawn[stm][pawn_hash] + nonpawn[stm][piece_colour][nonpawn_hash[colour]]
// The previous implementation (pawn-only key, unconditional update at every node incl.
// fail-high/-low bounds, raw learning target, running average with ±8192 cp clamp,
// applied 1:1) measured -164 Elo [137,193] vs. OFF in self-play (03.09, 900-game RR).
//
// ⛔ CORR_HIST_ENABLED=false is the LIVE state (bot #411, 03.09.2026). The rebuild is
// measured against OFF with a separate candidate build; flip only after an SPRT verdict.
pub const CORR_HIST_ENABLED: bool = true;

const CORR_HIST_SIZE: usize = 16384;
const CORR_HIST_MASK: usize = CORR_HIST_SIZE - 1;
/// Internal entry range (CORRHIST_LIMIT in Alexandria/Obsidian).
const CORR_HIST_LIMIT: i32 = 1024;
/// Blend weights + final scale (Obsidian: 30 / 35 over 512).
const CORR_W_PAWN: i32 = 30;
const CORR_W_NONPAWN: i32 = 35;
const CORR_SCALE: i32 = 512;

#[inline(always)]
fn corr_update(e: &mut i32, bonus: i32) {
    // Gravity: pull toward the bonus, self-limiting at ±LIMIT.
    *e += bonus - *e * bonus.abs() / CORR_HIST_LIMIT;
    *e = (*e).clamp(-CORR_HIST_LIMIT, CORR_HIST_LIMIT);
}

pub struct CorrectionHistory {
    pawn: Box<[[i32; CORR_HIST_SIZE]; 2]>,
    nonpawn: Box<[[[i32; CORR_HIST_SIZE]; 2]; 2]>,
}

impl CorrectionHistory {
    pub fn new() -> Self {
        CorrectionHistory {
            pawn: Box::new([[0i32; CORR_HIST_SIZE]; 2]),
            nonpawn: Box::new([[[0i32; CORR_HIST_SIZE]; 2]; 2]),
        }
    }

    /// Correction in centipawns to ADD to the raw static eval.
    pub fn get(&self, color: Color, pawn_hash: u64, nonpawn_hash: [u64; 2]) -> i32 {
        let c = color.index();
        let p = self.pawn[c][pawn_hash as usize & CORR_HIST_MASK];
        let npw = self.nonpawn[c][0][nonpawn_hash[0] as usize & CORR_HIST_MASK];
        let npb = self.nonpawn[c][1][nonpawn_hash[1] as usize & CORR_HIST_MASK];
        (CORR_W_PAWN * p + CORR_W_NONPAWN * (npw + npb)) / CORR_SCALE
    }

    /// Update after a search completes at a node.
    /// `diff` = search_score - CORRECTED static eval (residual); the caller applies the
    /// bound/tactical gating. `depth` scales the bonus (Alexandria/Obsidian: diff*depth/8).
    pub fn update(&mut self, color: Color, pawn_hash: u64, nonpawn_hash: [u64; 2], diff: i32, depth: i32) {
        let c = color.index();
        let bonus = (diff * depth / 8).clamp(-CORR_HIST_LIMIT / 4, CORR_HIST_LIMIT / 4);
        corr_update(&mut self.pawn[c][pawn_hash as usize & CORR_HIST_MASK], bonus);
        corr_update(&mut self.nonpawn[c][0][nonpawn_hash[0] as usize & CORR_HIST_MASK], bonus);
        corr_update(&mut self.nonpawn[c][1][nonpawn_hash[1] as usize & CORR_HIST_MASK], bonus);
    }

    pub fn clear(&mut self) {
        for color in self.pawn.iter_mut() {
            color.fill(0);
        }
        for stm in self.nonpawn.iter_mut() {
            for color in stm.iter_mut() {
                color.fill(0);
            }
        }
    }
}

/// Pick the best move from index `start` onwards (selection sort, one step)
/// Selection-sort one move into position `start`.
///
/// SAFETY: caller guarantees `scores[start..list.len]` are all initialized
/// (the `score_moves` loop wrote them).
pub fn pick_move(list: &mut MoveList, scores: &mut [MaybeUninit<i32>; MAX_MOVES], start: usize) -> Move {
    let mut best_idx = start;
    let mut best_score = unsafe { scores[start].assume_init() };

    for i in (start + 1)..list.len {
        let s = unsafe { scores[i].assume_init() };
        if s > best_score {
            best_score = s;
            best_idx = i;
        }
    }

    // Swap. MaybeUninit<T> is Copy when T is Copy, so this swaps the (possibly
    // initialized) cells just like the previous i32 swap did.
    if best_idx != start {
        list.moves.swap(start, best_idx);
        scores.swap(start, best_idx);
    }

    list.moves[start]
}
