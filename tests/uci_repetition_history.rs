//! UCI path: the repetition history must follow every `position` command, not only the
//! first one of the process. Found 17.10.2026 (Contempt-Band-2 match, game R58): after the
//! first `go`, `position` wrote onto a placeholder SearchInfo that the next `go` discarded,
//! so the game history stayed frozen -> perpetual checks / shuffles into a 3-fold were not
//! seen as draws (strong side at +12 completed the repetition). Cold probes were correct.
//!
//! Position: R58 after 108 plies, White (K d3, R e1, pawns) to move in check from Rh3+;
//! 55.Kd2 completes the third occurrence of the position after 51.Re1 / 53.Kd2.
//! Correct behaviour: Kd2 scores as a draw (<= 0 for the side up material), never +9..+12.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

const START_FEN: &str = "rnbqk1nr/pp2bppp/4p3/2ppP3/3P4/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 1";
const MOVES_108: &str = "d1g4 g7g6 d4c5 h7h5 g4d4 a7a6 g1f3 g6g5 c3a4 g5g4 f3d2 b8c6 d4c3 b7b5 a4b6 a8b8 b6c8 d8c8 d2b3 b5b4 c3g3 h5h4 g3g4 c6e5 g4d1 g8f6 f1d3 h4h3 g2g3 b8a8 d1e2 e5d3 c2d3 a6a5 d3d4 a5a4 b3d2 c8a6 d2f3 f6e4 c1d2 a6e2 e1e2 e4d2 e2d2 e7f6 d2d3 e8d7 h1e1 d7c7 f3e5 f6e5 e1e5 a8g8 f2f4 h8h6 a1e1 a4a3 e5g5 h6h8 b2b3 c7d7 e1e5 g8e8 f4f5 e8g8 f5e6 f7e6 g5g8 h8g8 e5h5 g8g4 h5h4 g4g5 h4h3 g5f5 h3h7 d7c6 h7e7 f5f3 d3e2 f3c3 e2d2 c3f3 e7e6 c6b7 e6e2 b7c6 e2g2 c6d7 h2h4 d7e7 g3g4 f3h3 h4h5 e7f7 g2e2 h3g3 c5c6 g3h3 e2e1 h3h2 d2d3 h2h3 d3d2 h3h2 d2d3 h2h3";

fn uci_score_of(cmds: &[String]) -> Vec<i32> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_clrsrc"))
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null())
        .spawn().expect("spawn clrsrc");
    let mut stdin = child.stdin.take().unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut scores = Vec::new();
    writeln!(stdin, "uci\nsetoption name Threads value 1\nisready").unwrap();
    let mut line = String::new();
    loop {
        line.clear();
        if out.read_line(&mut line).unwrap() == 0 { panic!("engine died before readyok"); }
        if line.starts_with("readyok") { break; }
    }
    for c in cmds {
        writeln!(stdin, "{}", c).unwrap();
        if c.starts_with("go") {
            let mut last_cp: Option<i32> = None;
            loop {
                line.clear();
                if out.read_line(&mut line).unwrap() == 0 { panic!("engine died"); }
                if line.starts_with("info depth") {
                    if let Some(i) = line.find("score cp ") {
                        last_cp = line[i + 9..].split_whitespace().next().and_then(|v| v.parse().ok());
                    }
                }
                if line.starts_with("bestmove") { break; }
            }
            scores.push(last_cp.expect("cp score"));
        }
    }
    writeln!(stdin, "quit").unwrap();
    let _ = child.wait();
    scores
}

#[test]
fn second_go_of_a_process_sees_the_game_history() {
    let moves: Vec<&str> = MOVES_108.split_whitespace().collect();
    let p100 = format!("position fen {} moves {}", START_FEN, moves[..100].join(" "));
    let p108 = format!("position fen {} moves {}", START_FEN, moves.join(" "));
    // Reference: fresh process, first go -> Kd2 is a repetition draw.
    let fresh = uci_score_of(&[p108.clone(), "go depth 8 searchmoves d3d2".to_string()]);
    assert!(fresh[0] <= 0, "fresh process: Kd2 must score as draw, got {}", fresh[0]);
    // Regression: a previous search in the same process must not freeze the history.
    let warm = uci_score_of(&[p100, "go depth 6".to_string(), p108, "go depth 8 searchmoves d3d2".to_string()]);
    assert!(warm[1] <= 0, "second go: Kd2 must score as draw (history frozen?), got {}", warm[1]);
}

#[test]
fn ucinewgame_after_a_search_resets_the_history() {
    let moves: Vec<&str> = MOVES_108.split_whitespace().collect();
    let p108 = format!("position fen {} moves {}", START_FEN, moves.join(" "));
    // After ucinewgame, searching the bare FEN of the final position (no history) must NOT
    // inherit the old game's history: Kd2 is then a normal move with a positive score.
    let bare = "position fen 8/5k2/2P5/3p3P/1p1P2P1/pP1K3r/P7/4R3 w - - 9 55".to_string();
    let s = uci_score_of(&[p108, "go depth 6".to_string(), "ucinewgame".to_string(), bare, "go depth 8 searchmoves d3d2".to_string()]);
    assert!(s[1] > 0, "after ucinewgame the old history must be gone, Kd2 got {}", s[1]);
}
