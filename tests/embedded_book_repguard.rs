//! Buch-Wiederholungs-Guard im Embedded-Pfad (21.10.2026, bot #506 (3), y4zUAdEy).
//! Eigene Test-Binary: die Suchen hier stoppen ueber das prozessglobale STOP und wuerden den
//! bit-genauen Determinismus-Test in embedded_engine.rs bei parallelem Lauf stoeren.
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use clrsrc::board::Position;
use clrsrc::time::TimeControl;
use clrsrc::{EmbeddedConfig, EmbeddedEngine, EmbeddedLimits};

const NNUE: &str = "clrsrc_d1_stmcoh_u1.clru1"; // the embedded default net (stm-coherent CLRU1)
fn far_deadline() -> Instant { Instant::now() + Duration::from_secs(3600) }

/// (4) Wiederholungs-Guard (21.10.2026, bot #506 (3), y4zUAdEy): das Buch kennt die Partiehistorie nicht.
/// Ein handgebautes JBK2-Buch mit genau einem Eintrag; (a) der Buchzug wuerde eine schon dagewesene
/// Stellung wiederholen -> Suche statt Buch; (b) die aktuelle Stellung stand schon in der Partie ->
/// Buch wird uebersprungen. Kontrolle: ohne Historie spielt das Buch den Eintrag instant (depth 0, 0 Knoten).
fn write_single_entry_book(path: &std::path::Path, key: u64, pm: u16) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"JBK2");
    buf.extend_from_slice(&2u16.to_le_bytes()); // version
    buf.extend_from_slice(&1u16.to_le_bytes()); // flags SORTED
    buf.extend_from_slice(&1u64.to_le_bytes()); // entry_count
    buf.extend_from_slice(&0u64.to_le_bytes()); // timestamp
    buf.extend_from_slice(&0u64.to_le_bytes()); // reserved
    buf.extend_from_slice(&key.to_le_bytes());  // @0 key
    buf.extend_from_slice(&pm.to_le_bytes());   // @8 packed_move
    buf.extend_from_slice(&10i16.to_le_bytes()); // @10 score
    buf.extend_from_slice(&20i16.to_le_bytes()); // @12 depth
    buf.extend_from_slice(&10u16.to_le_bytes()); // @14 count
    buf.push(0x28);                              // @16 source SELFPLAY|clrsrc
    buf.push(0x01);                              // @17 flags VALIDATED
    buf.extend_from_slice(&5u16.to_le_bytes());  // @18 wdl_w
    buf.extend_from_slice(&2u16.to_le_bytes());  // @20 wdl_l
    buf.extend_from_slice(&i16::MIN.to_le_bytes()); // @22 nnue
    buf.extend_from_slice(&i16::MIN.to_le_bytes()); // @24 jug
    buf.extend_from_slice(&i16::MIN.to_le_bytes()); // @26 sf
    buf.extend_from_slice(&10i16.to_le_bytes());    // @28 clrsrc
    buf.extend_from_slice(&[0u8, 0u8]);             // @30 Padding auf 32 B
    assert_eq!(buf.len(), 64);
    std::fs::write(path, &buf).unwrap();
}

#[test]
fn embedded_engine_book_repetition_guard() {
    clrsrc::init_tables();
    let dir = std::env::temp_dir();
    let limits = || EmbeddedLimits {
        tc: TimeControl { wtime: 60_000, btime: 60_000, winc: 0, binc: 0,
                          movestogo: 0, movetime: 0, depth: 0, infinite: false, nodes: 0, soft_nodes: 0 },
        max_deadline: far_deadline(),
        ponder: false, game_ply: 0, depth: 0, nodes: 20_000,
    };
    let cancel = AtomicBool::new(false);
    let engine_for = |book: &std::path::Path| EmbeddedEngine::init(EmbeddedConfig {
        eval_file: Some(NNUE.to_string()),
        exp_file: Some(book.to_str().unwrap().to_string()),
        play_from_exp: true,
        book_variety: 0,
        ..Default::default()
    });

    // (a) Stellung nach 1.Nf3 Nf6 2.Nc3 Ng8 (Weiss am Zug), Bucheintrag 3.Nb1 -> Stellung nach 1.Nf3 = schon da.
    let mut pos = Position::startpos();
    for u in ["g1f3", "g8f6", "b1c3", "f6g8"] { let mv = pos.parse_uci_move(u).unwrap(); pos.make_move(mv); }
    let key_a = clrsrc::book::polyglot_hash(&pos);
    let nb1 = pos.parse_uci_move("c3b1").unwrap();
    let book_a = dir.join("clrsrc_test_repguard_a.book");
    write_single_entry_book(&book_a, key_a, clrsrc::book::encode_poly_move(nb1));
    let fen_a = pos.to_fen();
    let mut eng = engine_for(&book_a);
    // Kontrolle: ohne Historie (Start-FEN = Stellung selbst) spielt das Buch Nb1 instant.
    let ctrl = eng.search_position(&fen_a, &[], limits(), &cancel);
    assert_eq!(ctrl.best, nb1, "Kontrolle: Buchzug Nb1 erwartet");
    assert_eq!(ctrl.nodes, 0, "Kontrolle: Buch-Hit ohne Suche");
    // Mit Historie: Nb1 wiederholt die Stellung nach 1.Nf3 -> Suche statt Buch.
    let out = eng.search_position("startpos", &["g1f3", "g8f6", "b1c3", "f6g8"], limits(), &cancel);
    assert!(out.nodes > 0, "Guard (a): Buchzug wiederholt Stellung -> Suche muss laufen");
    assert!(out.depth > 0, "Guard (a): depth 0 = Buch-Hit, erwartet Suche");
    let _ = std::fs::remove_file(&book_a);

    // (b) Startstellung zum 2. Mal (1.Nf3 Nf6 2.Ng1 Ng8), Bucheintrag 1.Nf3 am Startpos-Key -> Buch uebersprungen.
    let start = Position::startpos();
    let key_b = clrsrc::book::polyglot_hash(&start);
    let nf3 = start.parse_uci_move("g1f3").unwrap();
    let book_b = dir.join("clrsrc_test_repguard_b.book");
    write_single_entry_book(&book_b, key_b, clrsrc::book::encode_poly_move(nf3));
    let mut eng = engine_for(&book_b);
    let ctrl = eng.search_position("startpos", &[], limits(), &cancel);
    assert_eq!(ctrl.best, nf3, "Kontrolle: Buchzug Nf3 erwartet");
    assert_eq!(ctrl.nodes, 0, "Kontrolle: Buch-Hit ohne Suche");
    let out = eng.search_position("startpos", &["g1f3", "g8f6", "f3g1", "f6g8"], limits(), &cancel);
    assert!(out.nodes > 0, "Guard (b): Stellung schon dagewesen -> Suche muss laufen");
    let _ = std::fs::remove_file(&book_b);
}
