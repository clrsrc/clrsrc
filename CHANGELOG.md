# Changelog

All notable changes to clrsrc are documented here.

## [1.4.0] - 2026-10-25

The first release since 1.3.0 that ships a **new network**, and the largest search
update so far. The public binary now matches the engine that plays live on Lichess.

### Added
- **New embedded network (`clrsrc_d1_stmcoh_u1.clru1`).** Same `768×16 → 1024 → 8`
  KB16 architecture as before, retrained with a **side-to-move-coherent feature
  encoding** (black's king bucket is mirrored, the two accumulator streams follow
  the side to move). It ships as a **CLRU1 container**: the base net plus a small
  **uncertainty head** (`u`) that is evaluated once per search at the root. The
  self-contained binary still needs nothing else in its folder.
- **URisk trouble extension (`URiskExtension`, default on).** When the root position
  is flagged as high-risk by the uncertainty head (percentile-ranked against the
  net's held-out distribution), the *soft* time budget is extended; the hard budget
  is never touched. Tunables: `URiskThreshold`, `URiskExtend`, `URiskMinPly`,
  `URiskModeTwoStage`, `URiskVThreshold`, `URiskLog`.
- **Staged move picker** (TT move → good captures → killers/counter → quiets →
  bad captures) — moves are generated lazily per stage.
- **Root history** — a dedicated `[colour][from][to]` history for root moves.
- **Correction history** (pawn-structure and non-pawn, per colour) corrects the static
  evaluation with the search's own observed error; quiescence stores the *raw* static
  eval in the TT so the correction is applied exactly once.
- **Singular extensions rebuilt** in the reference form (they had been disabled in 1.3.0).
- **Finny tables** — a per-king-bucket accumulator refresh cache, so a king moving
  across bucket borders no longer costs a full accumulator rebuild.
- **Lazy SMP in the embedded API** (`EmbeddedConfig::threads`).
- **`Contempt`** (draw-score contempt, bound to the engine's own game colour; `0` = off)
  and **`OppBand`** (opening-book repertoire by opponent-strength band; `0` = neutral).
- **Experience-book improvements:** pool tiering (only entries with a real search depth
  count as a judgement), an oracle mode for externally scored entries, an absolute WDL
  floor, and a repetition guard that keeps the book from walking into a repeated
  position (UCI **and** embedded path).
- `go searchmoves <m1> <m2> …` is implemented.
- Diagnostic UCI options `BotTiming` / `BotMoveOverhead` / `BotClockReserve` that
  reproduce how a bot host hands over the clock (measurement only, default off).

### Changed
- Null-move pruning: reduction `depth/3` and a TT gate (skip NMP when the TT already
  holds an upper bound below beta).
- History bonus/malus is capped-linear instead of `depth²`.
- Quiescence: generalised futility with best-score backup and SEE-based pruning.
- ProbCut is two-stage (qsearch verification before the reduced search).
- The `improving` flag no longer reads a stale sentinel after a check.
- The passed-pawn extension was removed.
- Repetition detection follows the Stockfish two-fold rule inside the tree (three-fold
  against the game history) with a null-move floor.
- Syzygy probing: memory-mapped tables and a lock-free fast path (~100× cheaper per
  probe); in-tree probes are 50-move-correct (cursed wins / blessed losses count as
  draws with a tendency; DTZ is consulted when the clock is running).
- Tablebase-win scores break ties by material, so the engine converts instead of
  shuffling inside a won tablebase position.
- Experience book: the pool cutoff anchors on the deepest evaluation.
- **Public defaults now equal the live configuration:** `StmCoherent`,
  `URiskFixedFormula`, `URiskExtension` and `ConvFloor` default to **true** (both in UCI
  and in `EmbeddedConfig::default()`). The two architecture gates belong to the embedded
  net — set them to `false` only when you load a net with the classic encoding via
  `EvalFile`.
- `bench` without a network path benches the embedded net. New reference node counts:
  `bench` (depth 11) = **4,608,325**, `bench 13` = **11,723,736**.
- NNUE loader: hidden sizes up to 2048, CLRU1 containers (format 1 and 2, the latter
  carrying its own quantisation), an optional 32-king-bucket layout behind the `kb32`
  cargo feature, and clear errors instead of panics on malformed files.

### Fixed
- UCI: the game history used for repetition detection is refreshed after **every**
  `position` command (it had been frozen after the first `go` of a process).
- Opening-book probe: the book no longer plays into a position the game already
  repeated.
- A known tree-search artefact (graph-history interaction) is partially mitigated for
  near-draw TT cutoffs at depth ≥ 7.
- Datagen: WDL targets are written side-to-move-relative; `tbrescore` follows the
  WDL classes of the new probe.
- The UCI loop runs on a dedicated thread with a large stack; unoptimised (debug)
  builds had overflowed the 1 MB main-thread stack on Windows at start-up.

### Internal
- New bit-exactness tests: incremental accumulator chains vs. full refresh (random
  legal move chains, both encodings), Finny king-march, a UCI repetition-history
  regression, and an embedded book-repetition guard test; embedded tests run serially
  (they share process-global state).

## [1.3.0] - 2026-07-16

A search-quality and endgame/mate-correctness release; the embedded network was
unchanged from 1.2.0.

### Changed
- Singular extensions disabled (validated in self-play at our time controls).
- Reworked mate / tablebase-win score banding (Viridithas-style geometry): tablebase
  wins occupy their own score band; `mate N` is reported only for genuine checkmates.
- Checkmate takes priority over the 50-move draw when the halfmove counter is exactly 100.

### Added
- `ConvFloor` (default on) — a conversion-time floor for clearly winning, low-piece
  endgames (time management only, bench-neutral). Tunable via `ConvThreshold`,
  `ConvExtend`, `ConvMaxPieces`, `ConvMinRemaining`.

### Fixed
- NNUE loader guard: a bucket layout that does not match the compiled layout yields a
  clear error instead of an out-of-bounds panic.
- Opening-book probe hygiene (pool cutoff anchored on the best evaluated score; empty
  results return cleanly).

## [1.2.0] - 2026-06-23

### Added
- **New NNUE — KB16 architecture.** The embedded network is now a `768 → 1024` perspective
  network with **16 king-input buckets** and **8 output buckets** (SCReLU), replacing the previous
  4-king-bucket `768 → 768` net. This is the headline strength gain of the release.
- **rule50 evaluation scaling.** The NNUE output is scaled by `(200 - halfmove_clock) / 200`, so a
  saturated net no longer overrates positions that are in fact drifting toward the 50-move draw
  (anti-shuffle / draw-distance awareness, as used by Stockfish/Lynx and others).
- **Mop-up endgame term.** A gated king-drive gradient (`≈ 4.7·CMD + 1.6·(14 - MD)`) for *pawnless,
  decisively winning* positions only, to convert wins beyond tablebase range faster. Gated by
  material so it cannot affect normal play and never flips the sign of a winning score.

### Changed
- **Time management (TMV1).** Higher soft-limit inflation cap and increment/defence-time
  refinements so the engine spends its clock more sensibly in sharp and must-defend positions.
- The search-tree changes above give a new reference `bench` node count of **1,527,458**
  (was 1,352,208). The default network is still embedded — the bare binary is self-contained.

### Fixed
- **Warm-TT mate handling / TT mate-band.** A winning decisive score (mate *or* tablebase-win band)
  is now re-verified to its claimed depth before it is trusted, so a shallow warm-TT "mate" can no
  longer trigger an instant material dump or a shuffle into a draw; combined with a mate-aware
  tablebase-root guard.
- **Embedded-engine PV consistency.** When the embedded API is used, the reported principal
  variation now always begins with the move actually played. Previously a time-aborted final
  iteration could surface a PV from the discarded depth. Move selection and the standalone UCI
  output were never affected.
- **Datagen WDL targets.** Win/draw/loss targets are now stored side-to-move-relative;
  black-to-move positions had been written with inverted results.

### Internal
- `debug_assert` bounds in the Zobrist key lookups, a Miri UB-sweep over move generation /
  make-unmake / perft, and Kani proof harnesses (score↔TT roundtrip, move packing, LMR index
  clamp, Zobrist involution).

## [1.1.1] - 2026-06-09

### Added
- **Self-contained binary — embedded NNUE.** The default network (`clrsrc_v32_seed_b`) is now
  embedded into the executable via `include_bytes!`, so the bare `clrsrc.exe` plays at full NNUE
  strength with no external `EvalFile` and no `.nnue` file in the working directory.
  `setoption name EvalFile value <path>` still overrides the embedded net (e.g. for net A/B
  testing); `clrsrc bench` falls back to the embedded net when no file is present.

### Changed
- **Fail-soft PVS.** The search now returns the best score actually found rather than clamping to
  the alpha/beta window, with the accompanying pruning adjustments. This changes the search tree:
  the `bench` node count is now **1,352,208** (was 2,846,610).
- **Late Internal Iterative Reduction (IIR).** IIR is applied *after* the pre-move pruning gates
  (reverse-futility / null-move / razoring / ProbCut), so those gates evaluate at the full,
  un-reduced depth; only the move-loop search is reduced. +55.9 ± 18.9 Elo in self-play SPRT
  (10+0.1, H1 accepted).
- **LMR tuning.** `LMR_DIVISOR` 175 → 137 (SPSA-tuned). Time-manager and transposition-table
  refinements; search stability multipliers.

### Fixed
- **Mate-distance early-exit (matefix).** Iterative deepening no longer breaks as soon as *any*
  mate score appears; a winning mate is accepted only once `depth >= mate_plies`, so the engine
  converges on the shortest mate instead of shuffling a won position. +48.4 Elo in self-play SPRT
  — a warm-TT depth-1 mate cut-off had been costing broad points (three-fold draws in won games).
- **Leaf draw detection (repfix).** The `depth <= 0` leaf now applies the same 50-move and
  repetition draw detection as the interior `depth >= 1` path before dropping into quiescence,
  fixing a long-mate → three-fold-repetition class in won endgames.

## [1.1.0] - 2026-05-31

### Added
- **Embedded library API (`[lib]` target).** clrsrc now builds as both the UCI binary and a
  Rust library, exposing an in-process search facade so a host (e.g. a Lichess bot) can run
  clrsrc without the UCI subprocess protocol and hand it the host's authoritative wall-clock as
  the search deadline. New: `EmbeddedEngine` (`init`, `nnue_loaded`, `search_position`),
  `EmbeddedConfig`, `EmbeddedLimits`, `SearchOutcome`, and `TimeManager::with_deadline`. The
  UCI binary and its behaviour are **unchanged** — the embedded path is purely additive. See
  [`EMBEDDED.md`](EMBEDDED.md). Reference consumer: the AGPL-3.0 LiRu-Bot (`--features embedded`).

### Performance
- **Incremental NNUE update fusion.** `update_inc` now folds `parent − removed (+ removed2) + added`
  into a single pass (`vec_add_sub` / `vec_add_sub_sub`) instead of copy-then-subtract-then-add.
  Bit-identical evaluation (i16-wrapping is associative), so the `bench` node count is unchanged
  (2,846,610) — this is free search speed (~+6–9% NPS), not a strength change.

### Fixed
- **`go nodes <N>` ignored the node limit.** The default-depth-10 fallback did not check
  `tc.nodes`, so `go nodes N` without a time control was capped at depth 10 and the node limit
  was silently dropped. Node-limited searches now run to the requested node count.
- **Search-thread panic dropped the NNUE.** If the search thread panicked, the join handler
  installed a placeholder `SearchInfo` with no NNUE, so the rest of the game ran on classical
  eval (~−200 Elo) with no visible error. The placeholder now retains the NNUE and the panic is
  reported on stderr.

### Internal
- Removed an unused `CorrectionHistory` update path (material/continuation tables were updated
  every quiet node but never read) — pure CPU/cache savings, `bench` node count unchanged.

## [1.0.2] - 2026-05-28

### Fixed
- **Polyglot hash en-passant gating.** `book::polyglot_hash` mixed the ep-file key whenever
  `pos.ep_square != NO_SQ`. `Position::make_move` sets `ep_square` on every double-pawn-push
  without checking whether a pawn of the side to move can actually capture there, so clrsrc's
  hash diverged from any Polyglot/JBK2 builder that follows the spec (e.g. the bundled
  `jugernaut_v4.book`). Effect: after any 2-step pawn push on the main line, the engine
  silently failed to look up its own book — the experience/book features only worked from
  positions without a "fresh" ep-square. The hash is now gated on capturable ep, matching
  the Polyglot specification. `bench` node count is unchanged (2,846,610); 7/7 tests pass
  including the `polyglot_hash_startpos_vector` regression vector.

## [1.0.1] - 2026-05-27

### Fixed
- **Pondering time management.** After a `ponderhit`, the engine reset its search clock to
  zero, granting a full fresh time budget *on top of* the (free) ponder time. Because the
  search was already at a deep ply from pondering, a single further iteration could consume
  the entire budget, occasionally flagging in increment games. The clock is no longer reset on
  `ponderhit`: time spent pondering now counts against the move budget, so total search time
  stays bounded by the normal per-move limit. Long ponders play instantly (banking the clock);
  short ponders think normally. `bench` node count is unchanged.

### Added
- **JBK2 experience / opening-book support (opt-in, all options default off).** These features
  do not touch the search; the `bench` node count is unaffected whether or not they are enabled.
  - Read a JBK2 book/experience file: UCI options `ExpFile`, `PlayFromExp`, `BookVariety`
    (strict / ±15cp / ±30cp tolerance with a WDL filter). CLI: `clrsrc exp <file> [FEN]`.
  - Persisted learning during play: UCI options `LearnDuringPlay` and `ExpMinSaveDepth`
    (default 16) write the engine's deep root judgments to an append-only `<ExpFile>.overlay`.
  - Offline consolidation: `clrsrc expmerge <book> <overlay> <out> [--clrsrc-mirror]` merges an
    overlay into a sorted main book per the multi-source field policy.
  - Interoperates byte-for-byte with the Jugernaut JBK2 v2 format.
- **Bundled opening/experience book `jugernaut_v4.book`** (~192k positions, JBK2 v2 format),
  generated entirely from self-play and freely redistributable under this project's license.
  Published as a release asset; enable it with `ExpFile` + `PlayFromExp` (off by default).

[1.1.1]: https://github.com/clrsrc/clrsrc/releases/tag/v1.1.1
[1.1.0]: https://github.com/clrsrc/clrsrc/releases/tag/v1.1.0
[1.0.2]: https://github.com/clrsrc/clrsrc/releases/tag/v1.0.2
[1.0.1]: https://github.com/clrsrc/clrsrc/releases/tag/v1.0.1
[1.0.0]: https://github.com/clrsrc/clrsrc/releases/tag/v1.0.0
