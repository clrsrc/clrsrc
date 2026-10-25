//! Finny-table king-march (plan `foamy-wiggling-pebble.md`): sequences of
//! positions deliberately chosen so several king squares repeat later in the
//! list (forcing Finny cache HITS on previously-written slots) while others
//! differ (forcing MISSES into fresh slots). At every step the Finny-path
//! accumulator must be bit-exact to a from-scratch `refresh()` on the same
//! position.
//!
//! Run TWICE, against both real bucket-key conventions in the repo — this is
//! the test that actually catches a wrong convention derivation; a run with
//! only the champion-default net would NOT have caught the stm_coherent bug
//! class this feature was redone for (mirror_sq(bk) for black's bucket key).
//! Plus a convention-flip test proving the FinnyTable::reset() protection
//! actually works, not just that it's called.
//!
//! The stm-coherent runs use the embedded default net; the champion-convention
//! runs need the (unpublished) champion fixture under ukopf/ and are skipped
//! with a notice when it is absent.

use clrsrc::board::Position;
use clrsrc::nnue::{Accumulator, FinnyTable, Nnue};

const CHAMPION_NET: &str = "ukopf/clrsrc_champion_u1.clru1";
const STMCOH_NET: &str = "<embedded clrsrc_d1_stmcoh_u1>";

const POSITIONS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", // kings e1/e8 (miss)
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3", // kings e1/e8, different pieces (hit)
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", // kings e1/e8 again (hit)
    "1r3rk1/p1p2ppp/2p5/8/4P3/2N5/PPP2PPP/2KR3R w - - 0 1", // white king c1, black king g8 (miss)
    "5rk1/pp3ppp/2p5/8/4P3/2N5/PPP2PPP/2KR3R w - - 0 1", // white king c1, black king g8 again (hit)
    "6k1/8/1p2R3/1Pb1p1B1/8/1r5P/6K1/8 w - - 4 45", // both kings far away (miss)
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", // white king a5, black king h4 (miss)
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", // back to kings e1/e8 (hit, 3rd visit)
    "r3k2r/pppq1ppp/2np1n2/1B2p3/1b2P3/2NP1N2/PPPQ1PPP/R3K2R b KQkq - 6 8", // kings e1/e8 yet again, castling rights (hit)
];

/// Embedded default net (stm-coherent) or a fixture file; `None` = fixture absent.
fn load_net(net: &str) -> Option<Nnue> {
    let mut nnue = Nnue::new();
    if net == STMCOH_NET {
        nnue.load_embedded().expect("embedded net loads");
        return Some(nnue);
    }
    match nnue.load(net) {
        Ok(()) => Some(nnue),
        Err(e) => { eprintln!("SKIP finny_king_march: {net} not available ({e})"); None }
    }
}

fn run_king_march(net: &str, stm_coherent: bool) {
    let Some(mut nnue) = load_net(net) else { return; };
    nnue.set_stm_coherent(stm_coherent);

    let mut table = FinnyTable::new();

    for (i, fen) in POSITIONS.iter().enumerate() {
        let pos = Position::from_fen(fen).expect("valid FEN");

        let mut via_finny = Accumulator::new();
        nnue.refresh_via_finny(&pos, &mut table, &mut via_finny);

        let mut via_full = Accumulator::new();
        nnue.refresh(&pos, &mut via_full);

        assert_eq!(via_finny.computed, via_full.computed, "{net} stm_coherent={stm_coherent} step {i} ({fen}): computed flag diverged");
        assert_eq!(via_finny.white_kb, via_full.white_kb, "{net} stm_coherent={stm_coherent} step {i} ({fen}): white_kb diverged");
        assert_eq!(via_finny.black_kb, via_full.black_kb, "{net} stm_coherent={stm_coherent} step {i} ({fen}): black_kb diverged");
        assert_eq!(via_finny.white, via_full.white, "{net} stm_coherent={stm_coherent} step {i} ({fen}): white accumulator diverged");
        assert_eq!(via_finny.black, via_full.black, "{net} stm_coherent={stm_coherent} step {i} ({fen}): black accumulator diverged");
    }
}

#[test]
fn finny_matches_full_refresh_champion_convention() {
    clrsrc::zobrist::init();
    clrsrc::magic::init();
    clrsrc::attacks::init();
    run_king_march(CHAMPION_NET, false);
}

#[test]
fn finny_matches_full_refresh_stm_coherent_convention() {
    clrsrc::zobrist::init();
    clrsrc::magic::init();
    clrsrc::attacks::init();
    run_king_march(STMCOH_NET, true);
}

/// Proves the reset in SearchInfo::clear_for_search() (mirrored here by an
/// explicit table.reset()) actually protects against a stale slot built under
/// one bucket-key convention being diffed under another after a mid-session
/// `setoption StmCoherent`/`TrainFaithful` flip -- not just that the call
/// exists. Populates the table under the champion convention, flips to
/// stm_coherent, resets, then checks the very next refresh is bit-exact to a
/// fresh refresh() under the NEW convention.
#[test]
fn finny_survives_convention_flip_after_reset() {
    clrsrc::zobrist::init();
    clrsrc::magic::init();
    clrsrc::attacks::init();

    let mut nnue = load_net(STMCOH_NET).expect("embedded net loads");

    let mut table = FinnyTable::new();
    let pos = Position::from_fen(POSITIONS[2]).expect("valid FEN");

    // Populate under champion convention (stm_coherent=false).
    nnue.set_stm_coherent(false);
    let mut warm = Accumulator::new();
    nnue.refresh_via_finny(&pos, &mut table, &mut warm);

    // Flip convention + reset (what clear_for_search() does at the top of
    // every search()) + refresh the SAME position again.
    nnue.set_stm_coherent(true);
    table.reset();
    let mut via_finny = Accumulator::new();
    nnue.refresh_via_finny(&pos, &mut table, &mut via_finny);

    let mut via_full = Accumulator::new();
    nnue.refresh(&pos, &mut via_full);

    assert_eq!(via_finny.black_kb, via_full.black_kb, "post-flip black_kb diverged -- stale champion-convention slot leaked");
    assert_eq!(via_finny.white, via_full.white, "post-flip white accumulator diverged");
    assert_eq!(via_finny.black, via_full.black, "post-flip black accumulator diverged -- stale champion-convention slot leaked");
}
