//! Inkrementeller Akkumulator-Pfad gegen Voll-Refresh, bit-exakt, ueber zufaellige
//! Legal-Zugketten (Querlesung-Paket 6 (d), externes Review 24.10.2026).
//!
//! Bisher pruefte nur tests/finny_king_march.rs Finny-vs-refresh() auf STATISCHEN
//! Stellungen; der eigentliche Suchpfad (compute_delta -> update_inc bzw. Refresh bei
//! king_bucket_changed) hatte keinen Referenzvergleich. Hier wird exakt die Verzweigung
//! aus search.rs nachgebildet und nach JEDEM Zug der Kind-Akkumulator mit einem frischen
//! refresh() verglichen (beide Perspektiven, beide kb-Felder). Laeuft gegen beide
//! Bucket-Key-Konventionen (Champion roh / stm_coherent ^56).
//!
//! Die Zugwahl bevorzugt Sonderzuege (Rochade, En-passant, Schlagpromotion, Koenigszuege
//! ueber Bucket-/Spiegelgrenzen), und der Test verlangt, dass jede Klasse mindestens
//! einmal vorkam -- sonst waere "gruen" nur Zufall der Zugkette.
//!
//! Die stm_coherent-Laeufe nutzen das eingebettete Standardnetz; die Champion-Laeufe
//! brauchen das (nicht veroeffentlichte) Champion-Fixture unter ukopf/ und werden
//! mit Hinweis uebersprungen, wenn es fehlt.

use clrsrc::board::Position;
use clrsrc::movegen::generate_legal;
use clrsrc::nnue::{compute_delta, Accumulator, FinnyTable, Nnue};
use clrsrc::types::{piece_type, Move, MoveList, BLACK, KING, WHITE};

const CHAMPION_NET: &str = "ukopf/clrsrc_champion_u1.clru1";
const STMCOH_NET: &str = "<embedded clrsrc_d1_stmcoh_u1>";

const START_FENS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    // Kiwipete: beide Rochaden, En-passant-nahe Bauern, viele Schlagzuege
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    // Promotionen fuer beide Seiten + Rochaderechte
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    // Position 4 (perft-Klassiker): Schlagpromotionen, Schach-Motive
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    // Koenigs-Endspiele: Koenige laufen weit (Bucket- und d/e-Grenzen in beiden Lagern)
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "6k1/8/1p2R3/1Pb1p1B1/8/1r5P/6K1/8 w - - 4 45",
];

const SEEDS_PER_FEN: u64 = 6;
const MAX_PLIES: usize = 80;

#[derive(Default, Debug)]
struct Coverage {
    castles: usize,
    ep: usize,
    promo_caps: usize,
    promos: usize,
    king_bucket_changes: usize,
    king_moves_same_bucket: usize,
    plies: usize,
}

fn splitmix(z: &mut u64) -> u64 {
    *z = z.wrapping_add(0x9E3779B97F4A7C15);
    let mut x = *z;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

fn moves_king(pos: &Position, mv: Move) -> bool {
    piece_type(pos.mailbox[mv.from() as usize]) == KING
}

fn is_special(pos: &Position, mv: Move) -> bool {
    mv.is_castle() || mv.is_ep() || mv.is_promotion() || moves_king(pos, mv)
}

fn assert_acc_eq(label: &str, got: &Accumulator, want: &Accumulator) {
    assert_eq!(got.computed, want.computed, "{label}: computed-Flag weicht ab");
    assert_eq!(got.white_kb, want.white_kb, "{label}: white_kb weicht ab");
    assert_eq!(got.black_kb, want.black_kb, "{label}: black_kb weicht ab");
    assert_eq!(got.white, want.white, "{label}: Weiss-Akkumulator weicht ab");
    assert_eq!(got.black, want.black, "{label}: Schwarz-Akkumulator weicht ab");
}

/// Eingebettetes Standardnetz (stm_coherent) oder Fixture-Datei; `None` = Fixture fehlt.
fn load(net: &str, stm_coherent: bool) -> Option<Nnue> {
    clrsrc::init_tables();
    let mut nnue = Nnue::new();
    if net == STMCOH_NET {
        nnue.load_embedded().expect("eingebettetes Netz laedt");
    } else if let Err(e) = nnue.load(net) {
        eprintln!("SKIP nnue_incremental_chain: {net} nicht verfuegbar ({e})");
        return None;
    }
    nnue.set_stm_coherent(stm_coherent);
    assert!(nnue.is_bucketed(), "{net}: Test setzt ein Bucket-Netz voraus");
    assert!(!nnue.needs_full_refresh_per_move(), "{net}: Inkrement-Pfad muss erreichbar sein");
    Some(nnue)
}

/// Ein Zug auf dem Suchpfad: Delta VOR make_move, dann exakt die Verzweigung aus search.rs
/// (Finny-Refresh bei king_bucket_changed, sonst update_inc) und Vergleich mit refresh().
fn step(nnue: &Nnue, finny: &mut FinnyTable, pos: &mut Position, mv: Move, stm_coherent: bool,
        parent: &mut Accumulator, child: &mut Accumulator, label: &dyn Fn() -> String) -> bool {
    let delta = compute_delta(pos, mv, stm_coherent);
    pos.make_move(mv);
    if delta.king_bucket_changed {
        nnue.refresh_via_finny(pos, finny, child);
    } else {
        nnue.update_inc(parent, child, &delta);
    }
    let mut fresh = Accumulator::new();
    nnue.refresh(pos, &mut fresh);
    assert_acc_eq(&format!("{} (kb_changed={})", label(), delta.king_bucket_changed), child, &fresh);
    std::mem::swap(parent, child);
    delta.king_bucket_changed
}

fn run_chains(net: &str, stm_coherent: bool) -> Option<Coverage> {
    let nnue = load(net, stm_coherent)?;
    let mut cov = Coverage::default();
    let mut finny = FinnyTable::new();

    for (fi, fen) in START_FENS.iter().enumerate() {
        for seed in 0..SEEDS_PER_FEN {
            let mut rng = seed.wrapping_mul(0xD1B54A32D192ED03) ^ (fi as u64);
            let mut pos = Position::from_fen(fen).expect("gueltige FEN");
            let mut parent = Accumulator::new();
            nnue.refresh(&pos, &mut parent);
            let mut child = Accumulator::new();
            let mut path: Vec<String> = Vec::new();

            for ply in 0..MAX_PLIES {
                let mut list = MoveList::new();
                generate_legal(&mut pos, &mut list);
                if list.len == 0 { break; }
                let legal: Vec<Move> = list.iter().copied().collect();
                // Sonderzuege bevorzugen (75 %), sonst gleichverteilt
                let specials: Vec<Move> = legal.iter().copied().filter(|&m| is_special(&pos, m)).collect();
                let r = splitmix(&mut rng);
                let mv = if !specials.is_empty() && (r >> 60) < 12 {
                    specials[(splitmix(&mut rng) % specials.len() as u64) as usize]
                } else {
                    legal[(r % legal.len() as u64) as usize]
                };
                let king_move = moves_king(&pos, mv);
                path.push(mv.to_uci());

                let label = || format!(
                    "{net} stm_coherent={stm_coherent} fen#{fi} seed={seed} ply={ply} zug={} pfad={}",
                    mv.to_uci(), path.join(" "));
                let changed = step(&nnue, &mut finny, &mut pos, mv, stm_coherent, &mut parent, &mut child, &label);

                if changed { cov.king_bucket_changes += 1; } else if king_move { cov.king_moves_same_bucket += 1; }
                if mv.is_castle() { cov.castles += 1; }
                if mv.is_ep() { cov.ep += 1; }
                if mv.is_promotion() {
                    cov.promos += 1;
                    if mv.is_capture() { cov.promo_caps += 1; }
                }
                cov.plies += 1;
            }
        }
    }
    Some(cov)
}

fn assert_coverage(net: &str, cov: &Coverage) {
    eprintln!("{net}: {cov:?}");
    assert!(cov.castles > 0, "{net}: keine Rochade in den Ketten");
    assert!(cov.ep > 0, "{net}: kein En-passant in den Ketten");
    assert!(cov.promo_caps > 0, "{net}: keine Schlagpromotion in den Ketten");
    assert!(cov.king_bucket_changes > 0, "{net}: kein Bucket-/Spiegelwechsel des Koenigs");
    assert!(cov.king_moves_same_bucket > 0, "{net}: kein inkrementeller Koenigszug");
}

#[test]
fn incremental_chain_matches_full_refresh_champion_convention() {
    let Some(cov) = run_chains(CHAMPION_NET, false) else { return; };
    assert_coverage(CHAMPION_NET, &cov);
}

#[test]
fn incremental_chain_matches_full_refresh_stm_coherent_convention() {
    let Some(cov) = run_chains(STMCOH_NET, true) else { return; };
    assert_coverage(STMCOH_NET, &cov);
}

/// Schwarz-Koenigszuege, die im ^56-Raum eine Bucket-Grenze kreuzen, roh aber nicht
/// (und umgekehrt): genau die Klasse, fuer die compute_delta die Spiegelung braucht.
/// Erzwingt Koenigszuege beider Seiten ueber viele Felder.
#[test]
fn incremental_chain_bare_king_walk_both_conventions() {
    for (net, coh) in [(CHAMPION_NET, false), (STMCOH_NET, true)] {
        let Some(nnue) = load(net, coh) else { continue; };
        let mut finny = FinnyTable::new();
        // Nur Koenige + je ein Turm weit weg: fast jeder Zug ist ein Koenigszug
        let mut pos = Position::from_fen("7r/8/8/3k4/8/8/4K3/R7 w - - 0 1").unwrap();
        let mut parent = Accumulator::new();
        nnue.refresh(&pos, &mut parent);
        let mut child = Accumulator::new();
        let mut rng = 0x5EEDu64;
        let mut changes = 0usize;
        for ply in 0..200 {
            let mut list = MoveList::new();
            generate_legal(&mut pos, &mut list);
            let kings: Vec<Move> = list.iter().copied().filter(|&m| moves_king(&pos, m)).collect();
            let pool: Vec<Move> = if kings.is_empty() { list.iter().copied().collect() } else { kings };
            if pool.is_empty() { break; }
            let mv = pool[(splitmix(&mut rng) % pool.len() as u64) as usize];
            let (wk, bk) = (pos.king_sq(WHITE), pos.king_sq(BLACK));
            let label = || format!("{net} coh={coh} king-walk ply={ply} zug={} wk={wk} bk={bk}", mv.to_uci());
            if step(&nnue, &mut finny, &mut pos, mv, coh, &mut parent, &mut child, &label) {
                changes += 1;
            }
        }
        assert!(changes >= 10, "{net}: nur {changes} Bucket-Wechsel im Koenigsmarsch");
    }
}
