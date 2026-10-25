# clrsrc NNUE format & requirements

What an NNUE file must satisfy to be usable by clrsrc. Authoritative source:
`src/nnue.rs` (the `load()` auto-detection + the architecture constants).

clrsrc loads a network from a file with `Nnue::load(path)`. The loader **auto-detects
the format and the architecture parameters from the file's byte size** (and a header
for the CLNN format). If nothing matches it returns `Unknown NNUE format (size: N bytes)`.

---

## 1. Hard requirement — the feature encoding must match clrsrc

This is the part that size alone does **not** catch: a net with the wrong feature set
loads fine but produces a garbage evaluation. The net **must be trained with clrsrc's
exact input encoding**:

- **768 inputs per king-bucket** — `INPUT_SIZE = 768` = 6 piece types × 2 colors × 64 squares.
- **Perspective network** — two accumulators (white/black), side-to-move-relative; the
  black perspective is mirrored. See `feature_index(piece_color, pt, sq, perspective)`.
- **King-bucket indexing** per clrsrc's scheme (`feature_index_bucketed` / `king_bucket_info`):
  `feature = king_bucket(king_square) * 768 + piece_feature`. The live net uses **kb16**
  (16 king buckets).
- **Two encodings exist for the king bucket / stream order** and the file does not say
  which one a net was trained with:
  - *classic* (`StmCoherent false`): black's king bucket is taken from the raw square,
    the streams are white-first, the output is negated for black to move;
  - *stm-coherent* (`StmCoherent true`, **the released net**): black's king square is
    mirrored (`sq ^ 56`) for the bucket key and the two accumulator streams follow the
    side to move, no negation.

  Loading a net with the wrong setting succeeds silently and plays nonsense — set
  `StmCoherent` (and `URiskFixedFormula`, see §9) to match the net.

In practice: train with **clrsrc's `bullet` configuration** (the same harness used for the
training nets, e.g. `clrsrc_25ktest.rs`). An arbitrary NNUE (a Stockfish net, or any other
feature scheme / input order) will **not** work even if its size happens to match.

## 2. Quantization (must match)

- **i16 weights**, **SCReLU** activation.
- `QA = 255` (feature/clamp quantization), `QB = 64` (output-weight quantization).
  A CLRU1 format-2 container may carry its own `qb` (see §9); `qa` must be 255.

## 3. Architecture parameters (auto-detected; must be in the supported set)

| Constant | Value | Meaning |
|---|---|---|
| `INPUT_SIZE` | 768 | inputs per king-bucket (fixed) |
| `MAX_HIDDEN` | 2048 | max hidden size H |
| `MAX_BUCKETS` | 16 | max king buckets B (32 with the `kb32` cargo feature, a different bucket layout) |
| `NUM_OUTPUT_BUCKETS` | 8 | output buckets (MaterialCount<8> layout) |
| `L2_SIZE` | 16 | second hidden layer (L2 format only) |

- **Hidden size H** is auto-detected from `{256, 384, …, 1024, 1152, …, 2048}` (steps of
  128 above 1024; ≤ `MAX_HIDDEN`). Live = 1024.
- **King buckets B** from `{1, 2, 4, 8, 10, 16, 32}` (≤ `MAX_BUCKETS`). Live = 16.
- The file size must **exactly** equal the layout size for (H, B); a 64-byte-aligned padded
  size is also accepted (`padded = (expected + 63) & !63`). Any other size → `Unknown NNUE format`.

## 4. Supported formats and their byte sizes

The loader tries these in order (a net must be exactly **one** of them). `H` = hidden,
`B` = king buckets, `OB` = `NUM_OUTPUT_BUCKETS` = 8.

| Format | Size (bytes, before 64-byte padding) |
|---|---|
| CLNN (clrsrc header `"CLNN"`) | per-header |
| Single-layer `768 → H → 1` | `H * 1542 + 2` |
| King-bucketed `768×B → H → 1` | `H * (1536*B + 6) + 2` |
| King-bucketed + output buckets `768×B → H → OB` | `H * (1536*B + 34) + 16` |
| Threats-bucketed (V0): 896 feat/bucket (768 piece + 128 threat) | `H * (1792*B + 6) + 2` |
| Two-layer (L2) `768 → H → L2(16) → 1` | `768*H*2 + H*2 + H*2*16*2 + 16*2 + 16*2 + 2` |

(`1542 = 768*2 + 2 + 4`; `1536 = 768*2`; `1792 = 896*2`. The `+2` / `+16` are bias blocks.)

## 5. The live reference network

`clrsrc_d1_stmcoh_u1.clru1`, **25,435,664 bytes** — a **CLRU1 container** (§9) holding
a king-bucketed + output-bucketed base net with **B = 16**, **H = 1024**, 8 output buckets
(`1024*(1536*16 + 34) + 16 = 25,166,864`, padded to 25,172,032) in the **stm-coherent**
encoding, followed by the uncertainty head. The engine reports it at load as:
`NNUE loaded (bucketed 16): <embedded clrsrc_d1_stmcoh_u1> (768x16x1024→1)`.

Since **v1.1.1** the default net is **embedded** in the binary (`include_bytes!`), so the
bare `.exe` plays with it by default; `load_embedded()` also switches the two gates
(`StmCoherent`, `URiskFixedFormula`) on. Building from source therefore needs the
container file in the repository root (it is not stored in git — download it from the
release).

## 6. How clrsrc selects the net

In priority order:
1. `setoption name EvalFile value <path>` (UCI) — explicit override, loads from file.
2. The **embedded** default net (v1.1.1+) — used when no `EvalFile` is given.
3. CLI: `clrsrc bench <depth> <path>` loads `<path>` (falls back to embedded if absent).

(For SPRT net A/B testing, swap `EvalFile` per engine — see `.claude/skills/sprt`.)

## 7. Verifying a net loads

```bash
# Bench with the embedded net (reference: depth 11 = 4,608,325 nodes, depth 13 = 11,723,736):
clrsrc bench
# Bench with an explicit net (prints the detected layout + node count; the file is
# loaded with the classic encoding — stm-coherent nets need the UCI route below):
clrsrc bench 11 path/to/net.nnue
# or via UCI:
printf 'setoption name EvalFile value /abs/path/net.clru1\nsetoption name StmCoherent value true\nisready\nquit\n' | clrsrc
```
Look for `NNUE loaded (... ): <name> (768x B x H → …)`. A correct, encoding-matched net
also reproduces the expected `bench` node count for its architecture.

## 8. Why bigger-H experiments need no rebuild

A net with a different **hidden size** in the supported set loads on the existing binary
because the accumulator is sized to `MAX_HIDDEN` (`Accumulator { white: [i16; MAX_HIDDEN], … }`)
and H is read from the file. Example: the kb4 × **1024** headroom-test net (same scheme as
v32, only `H = 768 → 1024`) loads and plays on the current binary — `1024 ≤ MAX_HIDDEN`.
A larger king-bucket count, output-bucket count, L2 size, or a changed feature encoding,
however, **would** require code/constant changes (and a rebuild).

## 9. CLRU1 container (base net + uncertainty head)

Since 1.4.0 the released network is a **CLRU1** file: the plain base net (any format of
§4, byte-identical) wrapped with a small **uncertainty head** `u` that is evaluated **once
per search at the root** (never inside the tree, so it costs no NPS). `u` predicts how
unreliable the evaluation of the root position is; together with percentile look-up
tables baked in at export time it yields a *risk percentile* that the time manager uses
for the `URiskExtension` soft-budget extension. Little-endian throughout.

| Offset | Type | Content |
|---|---|---|
| 0 | `u8[6]` | magic `"CLRU1\0"` |
| 6 | `u8` | `format_version` — `1` or `2` |
| 7 | `u8` | `u_arch_version` = 1 (`Acc(2H) → Affine32 → SCReLU → Affine1`) |
| 8 | `u16` | *(format 2 only)* `qa` — must be 255 |
| 10 | `u16` | *(format 2 only)* `qb` — output-weight quantisation, replaces the default 64 |
| 8 / 12 | `u32` | `base_len` — byte length of the base-net section |
| … | `u8[base_len]` | base net, byte-identical to a standalone file (loaded by the §4 loader) |
| +0 | `f32[2H·32]` | `u_W1`, row-major `[input][hidden]` — input = the accumulator vector |
| +2H·32·4 | `f32[32]` | `u_b1` |
| | `f32[32]` | `u_W2` |
| | `f32[1]` | `u_b2` |
| | `f32[101]` | `LUT_u` — held-out quantiles P0..P100 of `u` |
| | `f32[101]` | `LUT_absv` — held-out quantiles of \|v\| (raw net output, cp, side to move) |
| | `f32[101]` | `LUT_risk` — held-out quantiles of the combined risk |
| end | `u32` | CRC-32 (IEEE) over everything before it |

The u-section size is `4·(2H·32 + 32 + 32 + 1 + 3·101)` bytes, i.e. `263,620` bytes for
`H = 1024`; the loader derives `H` from the file size and cross-checks it against the base
net. Unknown versions, a `qa ≠ 255`, or a CRC mismatch are **hard errors** (no silent
fallback). A file without the magic goes through the plain §4 loader.

**Risk formula.** `risk = rank(LUT_u, u) · rank(LUT_absv, |v_root|)` with
`URiskFixedFormula true` (the released net's tables were built with this form), or
`rank(LUT_u, u) · (1 − rank(LUT_absv, |v_root|))` with `false` (the original form). `rank()`
is a binary search with linear interpolation into the 101-point table, clamped to `[0, 1]`;
`risk_pct = rank(LUT_risk, risk)` is the percentile the `URiskThreshold` option compares
against. The gate must match the net, like `StmCoherent`.
