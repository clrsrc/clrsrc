// ---- Move generation ----
// Generates pseudo-legal moves. Legality is checked after make_move
// by verifying the king isn't left in check.

use crate::types::*;
use crate::bitboard::*;
use crate::attacks;
use crate::magic;
use crate::board::Position;

/// Generate all pseudo-legal moves
pub fn generate_all(pos: &Position, list: &mut MoveList) {
    let us = pos.side;
    let occ = pos.occupancy();
    let our = pos.us();
    let their = pos.them();

    generate_pawns(pos, list, us, occ, our, their);
    generate_knights(list, us, occ, our, their, pos);
    generate_bishops(list, occ, our, their, pos);
    generate_rooks(list, occ, our, their, pos);
    generate_queens(list, occ, our, their, pos);
    generate_king(pos, list, us, occ, our, their);
    generate_castling(pos, list, us, occ);
}

/// Generate only capture moves (for quiescence search)
pub fn generate_captures(pos: &Position, list: &mut MoveList) {
    let us = pos.side;
    let occ = pos.occupancy();
    let our = pos.us();
    let their = pos.them();
    let pawns = pos.pieces[PAWN.index()] & our;

    generate_pawn_captures(pos, list, us, pawns, their);
    generate_piece_captures(list, occ, our, their, pos, KNIGHT);
    generate_piece_captures(list, occ, our, their, pos, BISHOP);
    generate_piece_captures(list, occ, our, their, pos, ROOK);
    generate_piece_captures(list, occ, our, their, pos, QUEEN);
    generate_king_captures(list, our, their, pos);
}

/// Staged move picker, phase 1: captures, en passant and ALL promotions (incl. quiet
/// promotion pushes). Together with `generate_quiets` this partitions `generate_all`.
pub fn generate_noisy(pos: &Position, list: &mut MoveList) {
    generate_captures(pos, list);
    let pawns = pos.pieces[PAWN.index()] & pos.us();
    generate_pawn_promo_pushes(list, pos.side, pawns, !pos.occupancy());
}

/// Staged move picker, phase 2: non-promotion pawn pushes, piece and king non-captures,
/// castling. Disjoint from `generate_noisy`; union == `generate_all` (unit-tested).
pub fn generate_quiets(pos: &Position, list: &mut MoveList) {
    let us = pos.side;
    let occ = pos.occupancy();
    let our = pos.us();
    let empty = !occ;
    let pawns = pos.pieces[PAWN.index()] & our;

    generate_pawn_quiet_pushes(list, us, pawns, empty);
    generate_piece_quiets(list, occ, our, pos, KNIGHT);
    generate_piece_quiets(list, occ, our, pos, BISHOP);
    generate_piece_quiets(list, occ, our, pos, ROOK);
    generate_piece_quiets(list, occ, our, pos, QUEEN);
    let ksq = pos.king_sq(us);
    for to in BitIter(attacks::king_attacks(ksq) & empty) {
        list.push(Move::new(ksq, to, Move::FLAG_QUIET));
    }
    generate_castling(pos, list, us, occ);
}

fn generate_piece_quiets(list: &mut MoveList, occ: u64, our: u64, pos: &Position, pt: PieceType) {
    let pieces = pos.pieces[pt.index()] & our;
    let empty = !occ;
    for from in BitIter(pieces) {
        let atk = match pt {
            PieceType::Knight => attacks::knight_attacks(from),
            PieceType::Bishop => magic::bishop_attacks(from, occ),
            PieceType::Rook => magic::rook_attacks(from, occ),
            PieceType::Queen => magic::queen_attacks(from, occ),
            _ => 0,
        };
        for to in BitIter(atk & empty) {
            list.push(Move::new(from, to, Move::FLAG_QUIET));
        }
    }
}

/// Is `mv` exactly one of the moves `generate_all` would produce for `pos`? Lets the
/// staged picker play the TT move BEFORE generating anything (a hash collision may hand
/// us an arbitrary 16-bit move, so this has to be exact; unit-tested against the
/// generator over the full u16 range).
pub fn is_pseudo_legal(pos: &Position, mv: Move) -> bool {
    if mv == Move::NULL {
        return false;
    }
    let us = pos.side;
    let from = mv.from();
    let to = mv.to();
    let flags = mv.flags();
    // Flags 6/7 are unused encodings (capture bit + undefined bit): never generated.
    if flags == 6 || flags == 7 {
        return false;
    }
    let piece = pos.mailbox[from as usize];
    if piece == EMPTY || piece_color(piece) != us {
        return false;
    }
    let pt = piece_type(piece);
    let target = pos.mailbox[to as usize];
    let occ = pos.occupancy();

    if flags == Move::FLAG_KING_CASTLE || flags == Move::FLAG_QUEEN_CASTLE {
        let mut l = MoveList::new();
        generate_castling(pos, &mut l, us, occ);
        return l.iter().any(|&m| m == mv);
    }
    if flags == Move::FLAG_EP {
        return pt == PAWN
            && pos.ep_square != NO_SQ
            && to == pos.ep_square
            && attacks::pawn_attacks(us, from) & bit(to) != 0;
    }
    // Capture flag must agree with the target square.
    if mv.is_capture() {
        if target == EMPTY || piece_color(target) == us {
            return false;
        }
    } else if target != EMPTY {
        return false;
    }
    let simple = flags == Move::FLAG_QUIET || flags == Move::FLAG_CAPTURE;
    match pt {
        PieceType::Pawn => {
            let promo_rank = if us == WHITE { RANK_8 } else { RANK_1 };
            if mv.is_promotion() != (bit(to) & promo_rank != 0) {
                return false;
            }
            if mv.is_capture() {
                attacks::pawn_attacks(us, from) & bit(to) != 0
            } else {
                let up: i32 = if us == WHITE { 8 } else { -8 };
                let d = to as i32 - from as i32;
                if flags == Move::FLAG_DOUBLE_PAWN {
                    let start_rank: u64 = if us == WHITE { 0x0000_0000_0000_FF00 } else { 0x00FF_0000_0000_0000 };
                    d == 2 * up
                        && bit(from) & start_rank != 0
                        && pos.mailbox[(from as i32 + up) as usize] == EMPTY
                } else if flags == Move::FLAG_QUIET || mv.is_promotion() {
                    d == up
                } else {
                    false
                }
            }
        }
        PieceType::Knight => simple && attacks::knight_attacks(from) & bit(to) != 0,
        PieceType::Bishop => simple && magic::bishop_attacks(from, occ) & bit(to) != 0,
        PieceType::Rook => simple && magic::rook_attacks(from, occ) & bit(to) != 0,
        PieceType::Queen => simple && magic::queen_attacks(from, occ) & bit(to) != 0,
        PieceType::King => simple && attacks::king_attacks(from) & bit(to) != 0,
        PieceType::None => false,
    }
}

// ---- Pawn moves ----

fn generate_pawns(pos: &Position, list: &mut MoveList, us: Color, occ: u64, our: u64, their: u64) {
    let pawns = pos.pieces[PAWN.index()] & our;
    let empty = !occ;
    generate_pawn_promo_pushes(list, us, pawns, empty);
    generate_pawn_quiet_pushes(list, us, pawns, empty);
    // Captures — reuse the pawns bitboard we already loaded
    generate_pawn_captures(pos, list, us, pawns, their);
}

/// Promotion pushes only (noisy, no capture).
fn generate_pawn_promo_pushes(list: &mut MoveList, us: Color, pawns: u64, empty: u64) {
    // Direct branches per color — avoids fn-pointer dispatch that LLVM may
    // not devirtualize across crate boundaries.
    let (single, promo_rank) = if us == WHITE {
        (shift_north(pawns) & empty, RANK_8)
    } else {
        (shift_south(pawns) & empty, RANK_1)
    };
    for to in BitIter(single & promo_rank) {
        let from = if us == WHITE { to - 8 } else { to + 8 };
        list.push(Move::new(from, to, Move::FLAG_QUEEN_PROMO));
        list.push(Move::new(from, to, Move::FLAG_ROOK_PROMO));
        list.push(Move::new(from, to, Move::FLAG_BISHOP_PROMO));
        list.push(Move::new(from, to, Move::FLAG_KNIGHT_PROMO));
    }
}

/// Non-promotion single and double pushes (quiet).
fn generate_pawn_quiet_pushes(list: &mut MoveList, us: Color, pawns: u64, empty: u64) {
    let (single, double, promo_rank) = if us == WHITE {
        let s = shift_north(pawns) & empty;
        let d = shift_north(s & RANK_3) & empty;
        (s, d, RANK_8)
    } else {
        let s = shift_south(pawns) & empty;
        let d = shift_south(s & RANK_6) & empty;
        (s, d, RANK_1)
    };
    for to in BitIter(single & !promo_rank) {
        let from = if us == WHITE { to - 8 } else { to + 8 };
        list.push(Move::new(from, to, Move::FLAG_QUIET));
    }
    for to in BitIter(double) {
        let from = if us == WHITE { to - 16 } else { to + 16 };
        list.push(Move::new(from, to, Move::FLAG_DOUBLE_PAWN));
    }
}

fn generate_pawn_captures(pos: &Position, list: &mut MoveList, us: Color, pawns: u64, their: u64) {
    let promo_rank = if us == WHITE { RANK_8 } else { RANK_1 };

    let (left, right, left_shift, right_shift) = if us == WHITE {
        (shift_nw(pawns) & their, shift_ne(pawns) & their, -7i8, -9i8)
    } else {
        (shift_sw(pawns) & their, shift_se(pawns) & their, 9i8, 7i8)
    };
    for to in BitIter(left & !promo_rank) {
        let from = (to as i8 + left_shift) as u8;
        list.push(Move::new(from, to, Move::FLAG_CAPTURE));
    }
    for to in BitIter(left & promo_rank) {
        let from = (to as i8 + left_shift) as u8;
        list.push(Move::new(from, to, Move::FLAG_QUEEN_PROMO_CAP));
        list.push(Move::new(from, to, Move::FLAG_ROOK_PROMO_CAP));
        list.push(Move::new(from, to, Move::FLAG_BISHOP_PROMO_CAP));
        list.push(Move::new(from, to, Move::FLAG_KNIGHT_PROMO_CAP));
    }

    for to in BitIter(right & !promo_rank) {
        let from = (to as i8 + right_shift) as u8;
        list.push(Move::new(from, to, Move::FLAG_CAPTURE));
    }
    for to in BitIter(right & promo_rank) {
        let from = (to as i8 + right_shift) as u8;
        list.push(Move::new(from, to, Move::FLAG_QUEEN_PROMO_CAP));
        list.push(Move::new(from, to, Move::FLAG_ROOK_PROMO_CAP));
        list.push(Move::new(from, to, Move::FLAG_BISHOP_PROMO_CAP));
        list.push(Move::new(from, to, Move::FLAG_KNIGHT_PROMO_CAP));
    }

    // En passant
    if pos.ep_square != NO_SQ {
        let attackers = attacks::pawn_attacks(us.flip(), pos.ep_square) & pawns;
        for from in BitIter(attackers) {
            list.push(Move::new(from, pos.ep_square, Move::FLAG_EP));
        }
    }
}

// ---- Piece moves ----

fn generate_knights(list: &mut MoveList, _us: Color, occ: u64, our: u64, their: u64, pos: &Position) {
    let knights = pos.pieces[KNIGHT.index()] & our;
    let empty = !occ;
    for from in BitIter(knights) {
        let atk = attacks::knight_attacks(from);
        for to in BitIter(atk & their) {
            list.push(Move::new(from, to, Move::FLAG_CAPTURE));
        }
        for to in BitIter(atk & empty) {
            list.push(Move::new(from, to, Move::FLAG_QUIET));
        }
    }
}

fn generate_bishops(list: &mut MoveList, occ: u64, our: u64, their: u64, pos: &Position) {
    let bishops = pos.pieces[BISHOP.index()] & our;
    let empty = !occ;
    for from in BitIter(bishops) {
        let atk = magic::bishop_attacks(from, occ);
        for to in BitIter(atk & their) {
            list.push(Move::new(from, to, Move::FLAG_CAPTURE));
        }
        for to in BitIter(atk & empty) {
            list.push(Move::new(from, to, Move::FLAG_QUIET));
        }
    }
}

fn generate_rooks(list: &mut MoveList, occ: u64, our: u64, their: u64, pos: &Position) {
    let rooks = pos.pieces[ROOK.index()] & our;
    let empty = !occ;
    for from in BitIter(rooks) {
        let atk = magic::rook_attacks(from, occ);
        for to in BitIter(atk & their) {
            list.push(Move::new(from, to, Move::FLAG_CAPTURE));
        }
        for to in BitIter(atk & empty) {
            list.push(Move::new(from, to, Move::FLAG_QUIET));
        }
    }
}

fn generate_queens(list: &mut MoveList, occ: u64, our: u64, their: u64, pos: &Position) {
    let queens = pos.pieces[QUEEN.index()] & our;
    let empty = !occ;
    for from in BitIter(queens) {
        let atk = magic::queen_attacks(from, occ);
        for to in BitIter(atk & their) {
            list.push(Move::new(from, to, Move::FLAG_CAPTURE));
        }
        for to in BitIter(atk & empty) {
            list.push(Move::new(from, to, Move::FLAG_QUIET));
        }
    }
}

fn generate_king(pos: &Position, list: &mut MoveList, _us: Color, occ: u64, _our: u64, their: u64) {
    let ksq = pos.king_sq(pos.side);
    let atk = attacks::king_attacks(ksq);
    for to in BitIter(atk & their) {
        list.push(Move::new(ksq, to, Move::FLAG_CAPTURE));
    }
    for to in BitIter(atk & !occ) {
        list.push(Move::new(ksq, to, Move::FLAG_QUIET));
    }
}

fn generate_king_captures(list: &mut MoveList, _our: u64, their: u64, pos: &Position) {
    let ksq = pos.king_sq(pos.side);
    let atk = attacks::king_attacks(ksq) & their;
    for to in BitIter(atk) {
        list.push(Move::new(ksq, to, Move::FLAG_CAPTURE));
    }
}

fn generate_piece_captures(list: &mut MoveList, occ: u64, our: u64, their: u64, pos: &Position, pt: PieceType) {
    let pieces = pos.pieces[pt.index()] & our;
    for from in BitIter(pieces) {
        let atk = match pt {
            PieceType::Knight => attacks::knight_attacks(from),
            PieceType::Bishop => magic::bishop_attacks(from, occ),
            PieceType::Rook => magic::rook_attacks(from, occ),
            PieceType::Queen => magic::queen_attacks(from, occ),
            _ => 0,
        };
        for to in BitIter(atk & their) {
            list.push(Move::new(from, to, Move::FLAG_CAPTURE));
        }
    }
}

// ---- Castling ----

fn generate_castling(pos: &Position, list: &mut MoveList, us: Color, occ: u64) {
    if us == WHITE {
        // Kingside: e1-g1, f1 and g1 must be empty, e1/f1/g1 not attacked
        if pos.castling.has(CastlingRights::WK)
            && occ & (bit(F1) | bit(G1)) == 0
            && !attacks::is_attacked(&pos.pieces, &pos.colors, E1, BLACK)
            && !attacks::is_attacked(&pos.pieces, &pos.colors, F1, BLACK)
            && !attacks::is_attacked(&pos.pieces, &pos.colors, G1, BLACK)
        {
            list.push(Move::new(E1, G1, Move::FLAG_KING_CASTLE));
        }
        // Queenside: e1-c1, b1/c1/d1 must be empty, e1/d1/c1 not attacked
        if pos.castling.has(CastlingRights::WQ)
            && occ & (bit(B1) | bit(C1) | bit(D1)) == 0
            && !attacks::is_attacked(&pos.pieces, &pos.colors, E1, BLACK)
            && !attacks::is_attacked(&pos.pieces, &pos.colors, D1, BLACK)
            && !attacks::is_attacked(&pos.pieces, &pos.colors, C1, BLACK)
        {
            list.push(Move::new(E1, C1, Move::FLAG_QUEEN_CASTLE));
        }
    } else {
        if pos.castling.has(CastlingRights::BK)
            && occ & (bit(F8) | bit(G8)) == 0
            && !attacks::is_attacked(&pos.pieces, &pos.colors, E8, WHITE)
            && !attacks::is_attacked(&pos.pieces, &pos.colors, F8, WHITE)
            && !attacks::is_attacked(&pos.pieces, &pos.colors, G8, WHITE)
        {
            list.push(Move::new(E8, G8, Move::FLAG_KING_CASTLE));
        }
        if pos.castling.has(CastlingRights::BQ)
            && occ & (bit(B8) | bit(C8) | bit(D8)) == 0
            && !attacks::is_attacked(&pos.pieces, &pos.colors, E8, WHITE)
            && !attacks::is_attacked(&pos.pieces, &pos.colors, D8, WHITE)
            && !attacks::is_attacked(&pos.pieces, &pos.colors, C8, WHITE)
        {
            list.push(Move::new(E8, C8, Move::FLAG_QUEEN_CASTLE));
        }
    }
}

// ---- Legal move generation (filters pseudo-legal) ----

/// Generate all legal moves
pub fn generate_legal(pos: &mut Position, list: &mut MoveList) {
    let mut pseudo = MoveList::new();
    generate_all(pos, &mut pseudo);

    for i in 0..pseudo.len {
        let mv = pseudo.moves[i];
        let undo = pos.make_move(mv);
        // After making the move, side has switched.
        // Check if the side that just moved left their king in check.
        let ksq = pos.king_sq(pos.side.flip());
        if !attacks::is_attacked(&pos.pieces, &pos.colors, ksq, pos.side) {
            list.push(mv);
        }
        pos.unmake_move(mv, undo);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    const FENS: &[&str] = &[
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "8/P1k5/8/8/8/8/5p1K/8 w - - 0 1",
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
        "r3k3/8/8/8/8/8/8/4K3 b q - 0 1",
    ];

    struct XorShift(u64);
    impl XorShift {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            self.0 = x;
            x
        }
    }

    fn positions() -> Vec<Position> {
        crate::init_tables();
        let mut out = Vec::new();
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        for fen in FENS {
            let mut pos = Position::from_fen(fen).expect("fen");
            out.push(pos.clone());
            // Random playouts from each seed: covers castling loss, EP, promotions, checks.
            for _ in 0..24 {
                let mut legal = MoveList::new();
                generate_legal(&mut pos, &mut legal);
                if legal.len == 0 { break; }
                let mv = legal.moves[(rng.next() % legal.len as u64) as usize];
                pos.make_move(mv);
                out.push(pos.clone());
            }
        }
        out
    }

    fn set(list: &MoveList) -> HashSet<u16> {
        list.iter().map(|m| m.0).collect()
    }

    #[test]
    fn noisy_plus_quiets_partition_generate_all() {
        for pos in positions() {
            let mut all = MoveList::new();
            generate_all(&pos, &mut all);
            let mut noisy = MoveList::new();
            generate_noisy(&pos, &mut noisy);
            let mut quiets = MoveList::new();
            generate_quiets(&pos, &mut quiets);
            let (a, n, q) = (set(&all), set(&noisy), set(&quiets));
            assert_eq!(a.len(), all.len, "duplicates in generate_all at {}", pos.to_fen());
            assert!(n.is_disjoint(&q), "noisy/quiet overlap at {}", pos.to_fen());
            let union: HashSet<u16> = n.union(&q).cloned().collect();
            assert_eq!(union, a, "partition mismatch at {}", pos.to_fen());
            for m in noisy.iter() {
                assert!(m.is_capture() || m.is_ep() || m.is_promotion(), "quiet in noisy: {} at {}", m, pos.to_fen());
            }
            for m in quiets.iter() {
                assert!(!(m.is_capture() || m.is_ep() || m.is_promotion()), "noisy in quiets: {} at {}", m, pos.to_fen());
            }
        }
    }

    #[test]
    fn pseudo_legal_matches_generator_over_full_u16() {
        for pos in positions() {
            let mut all = MoveList::new();
            generate_all(&pos, &mut all);
            let gen = set(&all);
            for v in 0..=u16::MAX {
                let mv = Move(v);
                assert_eq!(
                    is_pseudo_legal(&pos, mv), gen.contains(&v),
                    "is_pseudo_legal({} flags={}) disagrees with generator at {}", mv, mv.flags(), pos.to_fen()
                );
            }
        }
    }
}

