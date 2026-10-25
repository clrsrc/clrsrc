mod types;
mod bitboard;
mod zobrist;
mod magic;
mod attacks;
mod board;
mod movegen;
mod perft;
mod tt;
mod eval;
mod ordering;
mod nnue;
mod search;
mod time;
mod book;
mod datagen;
mod selfplaybook;
mod tablebase;
mod tune;
mod rescore;
mod uci;

/// Bin-crate counterpart of `lib.rs::init_tables()`: `nnue.rs` is compiled for BOTH crate
/// roots and its unit test calls `crate::init_tables()`, so the bin test target needs this
/// symbol too (bug_nnue_test_init_tables_missing, 13.08.2026). Same init sequence as `main()`
/// always used. `Once` ist PFLICHT: im Bin-Test-Target rufen book/nnue/perft-Tests diese
/// Funktion aus parallelen Test-Threads auf; ohne `Once` initialisieren sie die statischen
/// Tabellen nebenlaeufig -> STATUS_ACCESS_VIOLATION (27.09.2026, intermittierend ~50 %).
static INIT: std::sync::Once = std::sync::Once::new();
fn init_tables() {
    INIT.call_once(|| {
        zobrist::init();
        magic::init();
        attacks::init();
        search::init_lmr();
    });
}

fn main() {
    // On Windows, create a Job Object so all child processes (e.g. Stockfish)
    // are automatically killed when this process exits, even on taskkill/crash.
    #[cfg(target_os = "windows")]
    unsafe { setup_job_object(); }

    // Initialize all lookup tables
    init_tables();

    // Check for CLI arguments
    let args: Vec<String> = std::env::args().collect();

    if args.len() > 1 {
        match args[1].as_str() {
            "perft" => {
                let depth = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
                let fen = if args.len() > 3 {
                    args[3..].join(" ")
                } else {
                    board::STARTPOS_FEN.to_string()
                };
                let mut pos = board::Position::from_fen(&fen).expect("valid FEN");
                println!("Position: {}", pos.to_fen());
                println!("Perft depth {}:", depth);
                let start = std::time::Instant::now();
                let nodes = perft::perft_divide(&mut pos, depth);
                let elapsed = start.elapsed();
                let nps = if elapsed.as_millis() > 0 {
                    nodes * 1000 / elapsed.as_millis() as u64
                } else {
                    nodes
                };
                println!("Time: {:?}, NPS: {}", elapsed, nps);
            }
            "test" => {
                perft::run_suite();
            }
            "bench" => {
                let depth = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(11);
                let nnue_path = args.get(3).map(|s| s.as_str()).unwrap_or("clrsrc_v32_seed_b.nnue");
                run_bench(depth, nnue_path);
            }
            "datagen" => {
                let games = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);
                let soft_nodes = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(200_000u64);
                let output = args.get(4).map(|s| s.as_str()).unwrap_or("data.bin");
                let threads = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
                let book_path = args.get(6).map(|s| s.as_str());
                datagen::run_datagen(games, soft_nodes, output, threads, book_path);
            }
            "genbook" => {
                // clrsrc self-play book generation → JBK2 overlay (source 0x28).
                // Usage: clrsrc genbook <games> <soft_nodes> <out.overlay> <threads> [diversity_book.bin]
                let games = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);
                let soft_nodes = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(100_000u64);
                let output = args.get(4).map(|s| s.as_str()).unwrap_or("clrsrc_selfplay.overlay");
                let threads = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
                let book_path = args.get(6).map(|s| s.as_str());
                selfplaybook::run_genbook(games, soft_nodes, output, threads, book_path);
            }
            "bookfens" => {
                // Mainline FEN extraction for A/B opening sets (count-weighted walk, dedup).
                // Usage: clrsrc bookfens <samples> <target_ply> <out.epd> <book> [min_count=5]
                if args.len() < 6 {
                    eprintln!("usage: clrsrc bookfens <samples> <target_ply> <out.epd> <book> [min_count=5]");
                    return;
                }
                let samples: u32 = args[2].parse().unwrap_or(1000);
                let target_ply: u32 = args[3].parse().unwrap_or(4);
                let output = args[4].as_str();
                let book_path = args[5].as_str();
                let min_count: u16 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(5);
                selfplaybook::run_bookfens(samples, target_ply, output, book_path, min_count);
            }
            "rescore" => {
                rescore::run(&args[2..]);
            }
            "evalbin" => {
                // u-Kopf Phase 0: statische Netz-Eval vs gespeichertes SF-Label ueber ein
                // Bullet-.bin dumpen (read-only Analyse, kein Play-Pfad).
                // Usage: clrsrc evalbin <input.bin> <out.tsv> <nnue> [stride=1] [max=0=alle]
                run_evalbin(&args[2..]);
            }
            "evalrec" => {
                // Record-DIREKTE Netz-Eval (KEIN FEN-Umweg) fuer die stmcoh-Referenzgegenprobe.
                // Position wird per Position::from_record aus occ/pcs+STM-Byte gebaut, nicht via
                // FEN (dessen Roundtrip die Koenigsfelder verfaelscht, nnue #259/#260).
                // Usage: clrsrc evalrec <input.bin> <nnue> [--stmcoh] [N=0=alle]
                run_evalrec(&args[2..]);
            }
            "tbrescore" => {
                rescore::run_tb(&args[2..]);
            }
            "uprobe" => {
                // CLRU1-Abnahme: Engine-u_eval/risk gegen das nnue_train-Verify-Sidecar
                // crosschecken (docs/spec_clru1_reader.md Abschnitt 5).
                // Usage: clrsrc uprobe <netz.clru1> <verify.tsv>
                run_uprobe(&args[2..]);
            }
            "exp" => {
                let path = args.get(2).map(|s| s.as_str()).unwrap_or("jugernaut_v2.book");
                let fen = if args.len() > 3 {
                    args[3..].join(" ")
                } else {
                    board::STARTPOS_FEN.to_string()
                };
                run_exp(path, &fen);
            }
            "expmerge" => {
                run_expmerge(&args[2..]);
            }
            _ => {
                run_uci();
            }
        }
    } else {
        run_uci();
    }
}

/// Run the UCI loop on a thread with a generous stack. The process main thread's default
/// stack (1 MB on Windows) is too small for the search/loader frames of an unoptimised
/// (debug) build -- `cargo run` / `cargo test` binaries overflowed it right at start-up --
/// and a release build gains headroom for deep recursion at no cost (the reservation is
/// virtual; pages are committed on use).
fn run_uci() {
    std::thread::Builder::new()
        .name("uci".into())
        .stack_size(128 * 1024 * 1024)
        .spawn(uci::uci_loop)
        .expect("spawn uci thread")
        .join()
        .expect("uci thread panicked");
}

/// Create a Windows Job Object with KILL_ON_JOB_CLOSE so that all child processes
/// (Stockfish instances from rescore/datagen) are automatically terminated when
/// clrsrc exits — whether cleanly, via Ctrl+C, or taskkill.
#[cfg(target_os = "windows")]
unsafe fn setup_job_object() {
    use std::ptr;

    // Windows API constants
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: u32 = 9;

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters { rc: u64, wc: u64, oc: u64, rb: u64, wb: u64, ob: u64 }

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimitInfo {
        per_process_user_time: i64,
        per_job_user_time: i64,
        limit_flags: u32,
        min_working_set: usize,
        max_working_set: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimitInfo {
        basic: BasicLimitInfo,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory: usize,
        peak_job_memory: usize,
    }

    extern "system" {
        fn CreateJobObjectW(attrs: *mut u8, name: *const u16) -> *mut u8;
        fn SetInformationJobObject(job: *mut u8, class: u32, info: *mut u8, len: u32) -> i32;
        fn AssignProcessToJobObject(job: *mut u8, process: *mut u8) -> i32;
        fn GetCurrentProcess() -> *mut u8;
    }

    let job = CreateJobObjectW(ptr::null_mut(), ptr::null());
    if job.is_null() {
        return; // non-fatal: worst case we get orphans like before
    }

    let mut info = ExtendedLimitInfo::default();
    info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

    SetInformationJobObject(
        job,
        JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
        &mut info as *mut _ as *mut u8,
        std::mem::size_of::<ExtendedLimitInfo>() as u32,
    );

    AssignProcessToJobObject(job, GetCurrentProcess());

    // Intentionally leak the job handle — it must stay open for the lifetime of the process.
    // When the process exits, Windows closes the handle and kills all children.
}

fn run_bench(depth: i32, nnue_path: &str) {
    // Bench positions cover opening/middlegame/endgame + a few Chess960 setups.
    // Adopted from Reckless 0.9.0 src/tools/bench.rs for representative PGO profiling.
    let positions = [
        "2k5/2P3p1/3r1p2/7p/2RB2rP/3K2P1/5P2/8 w - - 1 48",
        "8/8/1k1NK3/r7/2R2P1P/3n2P1/8/8 b - - 0 59",
        "r1r3k1/1bqnbp1N/ppn1p1p1/4P1B1/8/2N5/PPB1QPPP/R3R1K1 w - - 3 9",
        "2kr1b1r/pp1qpp2/1np4p/3n1Pp1/3PN2B/2N2Q2/1PP3PP/2KRR3 w - g6 0 12",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "6k1/8/pB2p1p1/3p3p/7q/PB6/Q7/2R3K1 w - - 0 37",
        "8/8/1p2k2P/1P6/P3B3/4B1K1/1b3P2/4n3 w - - 7 77",
        "7r/p1r1p2p/2k5/1p2n1N1/1Pp5/2R1P1P1/P4P1P/3R1K2 w - - 2 31",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "5rk1/1p2r1p1/p4np1/P2p4/2pNbP2/2P1PB2/6PP/3RR1K1 w - - 2 23",
        "8/3k4/3b3p/R1p1p2P/p1Pr4/P2P1r2/2K1R3/4B3 b - - 4 75",
        "rn1qr1k1/1b3n1p/p5p1/1p3p2/2p1P3/2P2N1P/PPBNQPP1/R4RK1 w - - 2 9",
        "r7/1ppq1pkp/1b1p1p2/p4P2/1P2R3/P2Q1NP1/2P2P1P/6K1 w - - 0 13",
        "8/R3bpk1/4p3/3pPn1P/3P2K1/1rP4P/4N3/2B5 b - - 3 50",
        "2kn3r/ppp1b2p/4qp2/2P3p1/8/1Q3NPP/PP2PPK1/R1B5 w - - 0 10",
        "1r6/p1q2kpp/2p2b2/5p2/3p1P2/BP1P2P1/P1P2Q1P/4R1K1 b - - 10 20",
        "3r1bk1/p4pp1/Pq4bp/1B2p3/1P2N3/1N5P/5PP1/1QB3K1 w - - 1 29",
        "8/1R3pk1/3rpb1p/1P1p1p2/1P1P4/r4N1P/2R3PK/8 b - - 2 27",
        "6k1/8/1p2R3/1Pb1p1B1/8/1r5P/6K1/8 w - - 4 45",
        "r4rk1/1pp1qppp/pnnbp3/7b/3PP3/1PN1BNPP/P4PB1/R2Q1RK1 w - - 2 13",
        "8/p2r2pk/1p6/3p2pP/7N/P1R5/2p1r3/5R1K w - - 0 50",
        "1r3r1k/p1pbb1pp/1p1p1q2/4pP2/2P1P3/1P1P2P1/PB5P/R2Q1RK1 b - - 0 11",
        "1r1q2k1/3r2p1/p4p2/5p2/2p4Q/P3B3/1bP3PP/3R1RK1 w - - 0 19",
        "2k4r/1pp1b2p/p1n2p2/2P3p1/8/1P2BNPP/1P2PPK1/2R5 w - - 1 13",
        "8/1p6/3p1k2/Pp1Pp1bn/1P2P2p/3K3P/4NB2/8 w - - 9 38",
        "r2qk2r/1bpnppbp/3p2p1/3P4/PN2P3/4BP2/1P1QN1PP/R3K2R b KQkq - 0 6",
        "8/5k2/4p3/2Np4/3P4/3K1P2/7b/8 w - - 69 92",
        "2r1kb1r/pp2pp1p/2nN1n2/3p2B1/3P2b1/4PN2/q3BPPP/1R1QK2R b Kk - 1 4",
        "1r4k1/1q3bp1/6r1/pp1pPpB1/2p1nP2/P1P1QB1P/1P4RK/R7 w - - 1 38",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r2q1rk1/1bpnbppp/1p2p3/8/p2PN3/2P2N2/PP1Q1PPP/1B1RR1K1 b - - 1 14",
        "r4rk1/2qbbppp/p1n1p3/8/2p2P2/P1N1BNQ1/1PP3PP/3R1RK1 b - - 5 11",
        "r4rk1/1bq1ppbp/6p1/2p5/P3P3/4BP2/1P1QN1PP/R2R2K1 w - - 2 11",
        "8/5pk1/4pr2/8/3Q1P2/7K/8/8 b - - 76 136",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "8/1k4p1/p4p1p/n1B5/2P3P1/7P/4KP2/8 w - - 0 41",
        "8/2q2p1k/1p2p1p1/4P1P1/p7/P4Q2/1p3PK1/1R6 b - - 3 38",
        "2r5/1pqn1pbk/p2p1np1/P2Pp1Bp/NPr1P3/6PP/3Q1PB1/1RR3K1 b - - 6 12",
        "6k1/5pbp/R5p1/Pp6/8/1r2P2P/6B1/6K1 w - - 0 31",
        "1r2qrk1/2p1bpp1/3p4/1pP2b1p/1P2N1nP/4P1P1/1BQ2PB1/3R2KR w - - 3 22",
        "2q1r1k1/1p2npbp/p5p1/8/8/2P2N1P/P2B1PP1/2QR2K1 w - - 2 17",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/8/1k1r2p1/p1p2nPp/P3RN1P/8/4KP2/8 b - - 13 55",
        "5r1k/1p3p1p/2p2p2/1q2bP1Q/3p1P2/1PP1R1P1/6KP/2N5 w - - 0 25",
        "8/8/5pk1/5Nn1/R3r1P1/8/6K1/8 w - - 4 65",
    ];

    let tt = tt::TTable::new_shared(64);
    let mut info = search::SearchInfo::new(tt);

    // Load NNUE so the PGO profile covers the real evaluation hot path.
    // Prefer the external file (dev; loaded with the classic encoding - set the
    // architecture gates yourself for an stm-coherent net), else fall back to the
    // embedded net so a bare binary benches the real NNUE eval (in-game strength).
    let load_res = if std::path::Path::new(nnue_path).exists() {
        info.nnue.load(nnue_path).map(|()| nnue_path.to_string())
    } else {
        info.nnue.load_embedded().map(|()| "<embedded>".to_string())
    };
    match load_res {
        Ok(src) => eprintln!("info string bench: loaded NNUE from {}", src),
        Err(e) => eprintln!("info string bench: NNUE load failed ({}); using classical eval", e),
    }

    info.silent = true;

    let start = std::time::Instant::now();
    let mut total_nodes = 0u64;

    for fen in &positions {
        let mut pos = board::Position::from_fen(fen).expect("valid FEN");
        if info.nnue.is_loaded() {
            info.nnue.refresh(&pos, &mut info.acc_stack[0]);
        }
        info.hash_history.clear();
        info.hash_history.push(pos.hash);
        info.game_history_len = 1;
        info.clear_for_search();
        let tc = time::TimeControl {
            wtime: 0, btime: 0, winc: 0, binc: 0,
            movestogo: 0, movetime: 0, depth,
            infinite: false, nodes: 0, soft_nodes: 0,
        };
        let mut tm = time::TimeManager::new(&tc, pos.side == types::WHITE, 0);
        search::search(&mut pos, &mut info, &mut tm);
        total_nodes += info.nodes;
    }

    let elapsed = start.elapsed();
    let nps = if elapsed.as_millis() > 0 {
        total_nodes * 1000 / elapsed.as_millis() as u64
    } else {
        total_nodes
    };
    println!("Bench: {} nodes {} nps", total_nodes, nps);
}

/// u-Kopf Phase 0/Training: fuer jede (stride-te) Position eines Bullet-.bin die
/// statische NNUE-Eval (roher Netz-Output, STM-Sicht, OHNE rule50-Skalierung/Mop-up —
/// der u-Kopf sitzt am Netz) gegen das gespeicherte SF-Label halten.
/// Output nach Endung:
///   *.tsv → fen \t sf_score \t result \t net_eval   (Phase-0-Analyse)
///   *.bin → 32-Byte-Entries 1:1 kopiert, score-Feld = e = min(|scale·net − sf|, 1000)
///           in SF-cp, Positionen mit |sf| > 2000 GEFILTERT (Matt-/TB-Band).
///           scale_x1000: Skalenkorrektur Netz-cp→SF-cp (Phase-0-Befund: Netz-cp ≈
///           1.8× SF-cp, OLS-Slope sf~net = 0.56 → 560). Ohne Korrektur waere das
///           Target von der trivialen |v|-Komponente dominiert (Bus nnue #243/#245).
fn run_uprobe(args: &[String]) {
    if args.len() < 2 {
        eprintln!("usage: clrsrc uprobe <netz.clru1> <verify.tsv>");
        eprintln!("       clrsrc uprobe <netz.clru1> --dump \"<fen>\"        (Akku-/Feature-Diagnose)");
        eprintln!("       clrsrc uprobe <netz.clru1> --tsv <in.tsv> <out.tsv> (clean Engine-Dump: fen/u/|v|cp/risk_pct/name; in=beliebige TSV mit fen in Sp.1, name in letzter Sp.)");
        return;
    }
    let net_path = &args[0];
    let mut nnue = nnue::Nnue::new();
    nnue.load(net_path).unwrap_or_else(|e| panic!("CLRU1 load {}: {}", net_path, e));
    assert!(nnue.has_u_head(), "{}: kein u-Kopf geladen", net_path);
    // --urisk-fixed: gefixte risk-Formel rank(u)*rank(|v|) (nnue #292). Verifikation des Engine-Flips.
    if args.iter().any(|a| a == "--urisk-fixed") {
        nnue.set_urisk_fixed_formula(true);
        eprintln!("info string uprobe: URiskFixedFormula=true");
    }

    if args[1] == "--dump" {
        let fen = &args[2];
        let pos = board::Position::from_fen(fen).unwrap_or_else(|e| panic!("FEN: {:?}", e));
        println!("fen={}", fen);
        print!("{}", nnue.u_debug_dump(&pos));
        return;
    }
    if args[1] == "--tsv" {
        use std::io::Write;
        let src = std::fs::read_to_string(&args[2]).unwrap_or_else(|e| panic!("read {}: {}", args[2], e));
        let f = std::fs::File::create(&args[3]).unwrap_or_else(|e| panic!("create {}: {}", args[3], e));
        let mut w = std::io::BufWriter::new(f);
        writeln!(w, "fen\tu_engine\tabsv_engine_cp\trisk\trisk_pct\tname").unwrap();
        let mut acc2 = nnue::Accumulator::new();
        for line in src.lines().skip(1) {
            let f: Vec<&str> = line.trim_end().split('\t').collect();
            if f.len() < 2 || f[0].is_empty() || f[0] == "-" {
                continue;
            }
            // fen-Spalte finden: erste Spalte die wie eine FEN aussieht (enthaelt '/')
            let fen = f.iter().find(|s| s.contains('/')).copied().unwrap_or(f[0]);
            let name = if f[0] == fen { *f.last().unwrap() } else { f[0] };
            let pos = match board::Position::from_fen(fen) { Ok(p) => p, Err(_) => continue };
            nnue.refresh(&pos, &mut acc2);
            let bucket = nnue::output_bucket_for_occupied(bitboard::popcount(pos.occupancy()));
            let v_cp = nnue.evaluate(&acc2, pos.side, bucket);
            let u = nnue.u_eval(&acc2, pos.side).unwrap();
            let (risk, pct) = nnue.u_risk(u, (v_cp as f32).abs()).unwrap();
            writeln!(w, "{}\t{:.5}\t{}\t{:.5}\t{:.2}\t{}", fen, u, (v_cp as i32).abs(), risk, pct, name).unwrap();
        }
        println!("geschrieben: {}", args[3]);
        return;
    }
    let tsv_path = &args[1];
    let tsv = std::fs::read_to_string(tsv_path).unwrap_or_else(|e| panic!("read {}: {}", tsv_path, e));

    let mut acc = nnue::Accumulator::new();
    let (mut n, mut fail) = (0usize, 0usize);
    println!("{:<10} {:>10} {:>10} {:>8} {:>7} {:>7} {:>8}  {}",
             "name", "u_engine", "u_ref", "rel_du", "pct_e", "pct_ref", "d_pct", "verdict");
    for line in tsv.lines().skip(1) {
        let f: Vec<&str> = line.trim_end().split('\t').collect();
        if f.len() < 6 {
            continue;
        }
        let (fen, name) = (f[0], f[5]);
        let u_ref: f32 = f[1].parse().unwrap();
        let pct_ref: f32 = f[4].parse().unwrap();
        let pos = board::Position::from_fen(fen).unwrap_or_else(|e| panic!("FEN {}: {:?}", fen, e));
        nnue.refresh(&pos, &mut acc);
        let bucket = nnue::output_bucket_for_occupied(bitboard::popcount(pos.occupancy()));
        let v_cp = nnue.evaluate(&acc, pos.side, bucket);
        let u = nnue.u_eval(&acc, pos.side).unwrap();
        let (_risk, pct) = nnue.u_risk(u, (v_cp as f32).abs()).unwrap();
        let v_ref_cp: f32 = f[2].parse::<f32>().unwrap() * 400.0; // Sidecar v_raw ist |v| roh
        let rel_du = (u - u_ref).abs() / u_ref.abs().max(1e-6);
        let d_pct = (pct - pct_ref).abs();
        let d_v = (v_cp as f32).abs() - v_ref_cp;
        // Abnahme: u relativ <1e-3; risk_pct +-1 Punkt Toleranz zzgl. Quantisierungs-
        // rauschen der |v|-Seite (Engine-i16-cp vs bullet-f32*400) — hart nur auf u.
        let ok_u = rel_du < 1e-3;
        let ok_p = d_pct <= 1.5;
        if !(ok_u && ok_p) {
            fail += 1;
        }
        n += 1;
        println!("{:<10} {:>10.5} {:>10.5} {:>8.1e} {:>7.2} {:>7.2} {:>8.2} {:>7.1}  {}",
                 name, u, u_ref, rel_du, pct, pct_ref, d_pct, d_v,
                 if ok_u && ok_p { "OK" } else { "FAIL" });
    }
    println!("\nuprobe: {}/{} OK{}", n - fail, n, if fail == 0 { " — ABNAHME BESTANDEN" } else { " — FAIL" });
    if fail > 0 {
        std::process::exit(1);
    }
}

fn run_evalbin(args: &[String]) {
    use std::io::Write;
    // Flags (--) von Positions-Argumenten trennen, damit --stmcoh an beliebiger Position steht.
    let stmcoh = args.iter().any(|a| a == "--stmcoh");
    // --no-filter: e-bin-Modus schreibt ALLE Records (statt |sf|>2000 zu ueberspringen). Fuer
    // 1:1-Alignment mit einem bestehenden Held-out-Set (nnue #290, e-Recompute).
    let no_filter = args.iter().any(|a| a == "--no-filter");
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if pos.len() < 3 {
        eprintln!("usage: clrsrc evalbin <input.bin> <out.tsv|out.bin> <nnue> [stride=1] [max=0=alle] [scale_x1000=1000] [--stmcoh]");
        eprintln!("       --stmcoh: STM-kohaerente Kodierung (fuer e-Recompute mit einem stmcoh-Netz)");
        return;
    }
    let (input, output, nnue_path) = (pos[0], pos[1], pos[2]);
    let stride: usize = pos.get(3).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
    let max: usize = pos.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
    let scale_x1000: i64 = pos.get(5).and_then(|s| s.parse().ok()).unwrap_or(1000);

    let data = std::fs::read(input).unwrap_or_else(|e| panic!("read {}: {}", input, e));
    assert!(data.len() % 32 == 0, "{} size not multiple of 32", input);
    let total = data.len() / 32;

    let mut nnue = nnue::Nnue::new();
    nnue.load(nnue_path).unwrap_or_else(|e| panic!("NNUE load {}: {}", nnue_path, e));
    nnue.set_stm_coherent(stmcoh);
    if stmcoh { eprintln!("info string evalbin: StmCoherent=true"); }
    let mut acc = nnue::Accumulator::new();

    let ebin_mode = output.ends_with(".bin");
    let f = std::fs::File::create(output).unwrap_or_else(|e| panic!("create {}: {}", output, e));
    let mut w = std::io::BufWriter::new(f);
    let (mut written, mut skipped, mut filtered) = (0usize, 0usize, 0usize);
    let mut i = 0usize;
    while i < total {
        let entry: &[u8; 32] = data[i * 32..i * 32 + 32].try_into().unwrap();
        let (fen, sf_score, result) = rescore::unpack_to_fen(entry);
        match board::Position::from_fen(&fen) {
            Ok(pos) => {
                if ebin_mode && !no_filter && sf_score.unsigned_abs() > 2000 {
                    filtered += 1;
                } else {
                    nnue.refresh(&pos, &mut acc);
                    let bucket =
                        nnue::output_bucket_for_occupied(bitboard::popcount(pos.occupancy()));
                    let e = nnue.evaluate(&acc, pos.side, bucket);
                    if ebin_mode {
                        let scaled_net = (e as i64 * scale_x1000 / 1000) as i32;
                        let err = (scaled_net - sf_score as i32).unsigned_abs().min(1000) as i16;
                        let mut out_entry = *entry;
                        out_entry[24..26].copy_from_slice(&err.to_le_bytes());
                        w.write_all(&out_entry).unwrap();
                    } else {
                        writeln!(w, "{}\t{}\t{}\t{}", fen, sf_score, result, e).unwrap();
                    }
                    written += 1;
                }
            }
            Err(_) => skipped += 1,
        }
        if max > 0 && written >= max {
            break;
        }
        i += stride;
    }
    w.flush().unwrap();
    let suffix = if ebin_mode {
        format!(" [e-bin: score=min(|{}/1000*net-sf|,1000)]", scale_x1000)
    } else {
        String::new()
    };
    println!(
        "evalbin: {} Positionen geschrieben ({} FEN-skip, {} |sf|>2000 gefiltert) aus {} (total {}, stride {}) -> {}{}",
        written, skipped, filtered, input, total, stride, output, suffix
    );
}

/// Record-direkte NNUE-Eval fuer die stmcoh-Referenzgegenprobe. Baut jede Position per
/// Position::from_record (occ/pcs + STM-Byte, KEIN FEN-Roundtrip — der ist fuer unseren
/// Korpus systematisch falsch, nnue #259/#260) und dumpt die rohe Netz-cp @ scale 400.
/// Mit `--stmcoh` wird die STM-kohaerente Kodierung eingeschaltet (arch-gate).
/// Ausgabe je Zeile: idx  net_cp  stored_score  stm  (Vergleich gegen die Referenztabelle
/// in _handoff_stmcoh — 8 stm=1-Zeilen = Lackmustest).
/// Usage: clrsrc evalrec <input.bin> <nnue> [--stmcoh] [N=0=alle]
fn run_evalrec(args: &[String]) {
    if args.len() < 2 {
        eprintln!("usage: clrsrc evalrec <input.bin> <nnue> [--stmcoh] [N=0=alle]");
        return;
    }
    let (input, nnue_path) = (&args[0], &args[1]);
    let stmcoh = args.iter().any(|a| a == "--stmcoh");
    let trainfix = args.iter().any(|a| a == "--trainfix");
    let uriskfix = args.iter().any(|a| a == "--urisk-fixed");
    let n_max: usize = args.iter()
        .filter(|a| !a.starts_with("--"))
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let data = std::fs::read(input).unwrap_or_else(|e| panic!("read {}: {}", input, e));
    assert!(data.len() % 32 == 0, "{} size not multiple of 32", input);
    let total = data.len() / 32;

    let mut nnue = nnue::Nnue::new();
    nnue.load(nnue_path).unwrap_or_else(|e| panic!("NNUE load {}: {}", nnue_path, e));
    nnue.set_stm_coherent(stmcoh);
    nnue.set_train_faithful(trainfix);
    nnue.set_urisk_fixed_formula(uriskfix);
    let has_u = nnue.has_u_head();
    let mut acc = nnue::Accumulator::new();

    println!("# evalrec input={} nnue={} stmcoh={} trainfix={} uriskfix={} u_head={} records={}",
             input, nnue_path, stmcoh, trainfix, uriskfix, has_u, total);
    if has_u {
        println!("{:>4} {:>10} {:>8} {:>4} {:>10} {:>8}", "idx", "net_cp", "score", "stm", "u", "risk_pct");
    } else {
        println!("{:>4} {:>10} {:>8} {:>4}", "idx", "net_cp", "score", "stm");
    }
    let count = if n_max == 0 { total } else { n_max.min(total) };
    for i in 0..count {
        let entry: &[u8; 32] = data[i * 32..i * 32 + 32].try_into().unwrap();
        let score = i16::from_le_bytes(entry[24..26].try_into().unwrap());
        let stm = entry[29] & 1;
        let pos = board::Position::from_record(entry);
        nnue.refresh(&pos, &mut acc);
        let bucket = nnue::output_bucket_for_occupied(bitboard::popcount(pos.occupancy()));
        let cp = nnue.evaluate(&acc, pos.side, bucket);
        if args.iter().any(|a| a == "--dumpfeat") {
            let (w, b) = nnue.debug_feature_indices(&pos);
            println!("# idx{} out_bucket={} cp={}", i, bucket, cp);
            println!("# slot1_sorted={:?}", w);
            println!("# slot2_sorted={:?}", b);
        }
        if has_u {
            let u = nnue.u_eval(&acc, pos.side).unwrap_or(0.0);
            let (_risk, pct) = nnue.u_risk(u, (cp as f32).abs()).unwrap_or((0.0, 0.0));
            println!("{:>4} {:>10} {:>8} {:>4} {:>10.5} {:>8.2}", i, cp, score, stm, u, pct);
        } else {
            println!("{:>4} {:>10} {:>8} {:>4}", i, cp, score, stm);
        }
    }
}

/// Validate a JBK2 experience/book file: load it, probe a position, show entries + selected move.
/// Usage: clrsrc exp <file.book> [FEN]
fn run_exp(path: &str, fen: &str) {
    let book = match book::ExpBook::load(path) {
        Some(b) => b,
        None => {
            eprintln!("exp: failed to load {}", path);
            return;
        }
    };
    println!("exp file: {} ({} entries)", path, book.entry_count());

    let mut pos = board::Position::from_fen(fen).expect("valid FEN");
    println!("position: {}", pos.to_fen());

    let entries = book.probe(&pos);
    println!("{} entries for this position:", entries.len());
    for e in &entries {
        println!(
            "  packed_move={:#06x} score={} depth={} count={} src={} flags={} wdl_w={} wdl_l={} jug={} sf={} clrsrc={}",
            e.packed_move, e.score, e.depth, e.count, e.source, e.flags, e.wdl_w, e.wdl_l, e.jug_score, e.sf_score, e.clrsrc_score
        );
    }

    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    for variety in 0..=2u8 {
        match book.probe_best(&mut pos, variety, seed.wrapping_add(variety as u64), crate::book::BAND_EQUAL) {
            Some(mv) => println!("probe_best(variety={}) = {}", variety, mv),
            None => println!("probe_best(variety={}) = none", variety),
        }
    }
}

/// Merge a JBK2 main book + overlay into a new sorted main file (multi-source policy §11).
/// Usage: clrsrc expmerge <book> <overlay> <out> [--clrsrc-mirror]
/// `--clrsrc-mirror` makes the canonical `score` mirror clrsrc_score first (for a clrsrc.exp home
/// book); default mirrors jug→sf→clrsrc (jugernaut.book priority, matches the golden fixture).
fn run_expmerge(args: &[String]) {
    if args.len() < 3 {
        eprintln!("usage: clrsrc expmerge <book> <overlay> <out> [--clrsrc-mirror]");
        return;
    }
    let (book_p, overlay_p, out_p) = (&args[0], &args[1], &args[2]);
    let clrsrc_first = args.iter().any(|a| a == "--clrsrc-mirror");

    let mut combined = Vec::new();
    let mut n_book = 0;
    let mut n_overlay = 0;
    if let Some(b) = book::ExpBook::load(book_p) {
        n_book = b.entry_count();
        combined.extend(b.all_entries());
    } else {
        eprintln!("expmerge: book {} not loadable (treating as empty)", book_p);
    }
    if let Some(o) = book::ExpBook::load(overlay_p) {
        n_overlay = o.entry_count();
        combined.extend(o.all_entries());
    } else {
        eprintln!("expmerge: overlay {} not loadable (treating as empty)", overlay_p);
    }
    if combined.is_empty() {
        eprintln!("expmerge: nothing to merge");
        return;
    }
    let merged = book::merge_entries(&combined, clrsrc_first);
    match book::write_sorted_main(out_p, &merged) {
        Ok(()) => println!(
            "expmerge: book={} + overlay={} → {} merged entries ({} mirror) written to {}",
            n_book,
            n_overlay,
            merged.len(),
            if clrsrc_first { "clrsrc-first" } else { "jug-first" },
            out_p
        ),
        Err(e) => eprintln!("expmerge: write failed: {}", e),
    }
}
