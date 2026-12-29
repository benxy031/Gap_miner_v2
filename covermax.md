# cover_max — CRT covering optimizer (CLI reference and notes)

`bin/cover_max` is the CPU-only covering-search tool behind the CRT covers: it picks the residue
`r_p ∈ [1, p)` for every prime of a cover to maximize composite coverage of the offsets
`j ∈ [1, gap_target)` (position `j` is covered iff `(r_p + j) ≡ 0 (mod p)`; objective: minimize the
number of *uncovered* offsets, called **survivors**). It is the same cost function as
`new_src/covering.c`'s lexicographic primary metric and the Ziller–Morack covering family.

It has two jobs:

1. **Mining covers** — minimize survivors (density axis; `--file`, `--primes`, `--anneal`, `--exact`).
2. **GAP_HUNT covers** — score and optimize the walker's actual per-window gap yield
   (`--yield-merits` / `--yield-gaps` / `--optimize-yield`) and extend a cover to the hunt prime
   budget (`--extend-to`).

The tool links the repo's own evaluator (`build/new_src/covering.o` — `covering_count_survivors`),
so the CRT file format and residue convention cannot drift from `gen_crt`.

Detailed background:

- [docs/COVERAGE_MAX_EXPERIMENT.md](docs/COVERAGE_MAX_EXPERIMENT.md) — method, ILS results, exact calibration
- [docs/COVERAGE_CERT.md](docs/COVERAGE_CERT.md) — certificates A–G, survivor counts, deployment record
- [docs/COVER_HUNT_YIELD.md](docs/COVER_HUNT_YIELD.md) — hunt prime budget, yield model, yield objective
- [README.md](README.md) — sections "CRT covering quality" and "GAP_HUNT — hunt-only covers and the yield objective"
- [gen_crt.md](gen_crt.md) — `gen_crt` side of the same objectives (`--ctr-anneal`, `--ctr-yield-merits`, …)

## Build

```sh
make bin/cover_max
```

Rule: `$(BUILD_DIR)/$(SRC_DIR)/covering.o` + `$(BUILD_DIR)/tools/cover_max.o` → `bin/cover_max`, `-lm`
(see `Makefile`). Source: [tools/cover_max.c](tools/cover_max.c).

## Synopsis

As printed by the tool when called with no arguments:

```
cover_max --file <crt> [--seconds N] [--seed N]
cover_max --primes N --gap-target G [--seconds N]
          [--with-two] [--shift S --merit M --out F]
cover_max --exact N --gap-target G
add --anneal [--moves N] to either search mode
```

There is no `--help`; an unknown option prints `unknown or incomplete option: <opt>` and exits 1.

## Options

| Option | Argument | Default | Meaning |
|---|---|---|---|
| `--file <path>` | CRT file | — | Load a `gen_crt` format file; reads `shift`, `merit`, `gap_target`, `n_candidates`; cross-checks `n_candidates` with `covering_count_survivors` (`MATCH` / `MISMATCH!`); then searches starting from (or anneals) its residues. |
| `--primes N` | N | — | Optimize residues for the first N odd primes (3, 5, 7, …); with `--with-two`, prime 2 (residue 1) is inserted first, giving N primes total starting at 2. |
| `--gap-target G` | G | — | Window `[1, G)` in adders (the cover's `gap_target`, an odd number in shipped files). |
| `--exact N` | N | — | Exhaustive DFS over all residue choices (true optimum), with remaining-prime upper bound. Limits: `N ≤ 10`, `G ≤ 200 000`. Also prints a `CALIB:` greedy+sweep line on the same config. |
| `--anneal` | flag | off | Use incremental simulated annealing (`covering_optimize_anneal`) instead of ILS restarts. O(1)-priced single-prime moves; reheat from best solution each call, fresh greedy start every 4th call. ~11M proposals/s on the reference host. |
| `--moves N` | N | `20 000 000` | Proposals per anneal call (and per `--optimize-yield` call). |
| `--t-start`, `--t-end` | double | 0 → engine defaults | SA temperature schedule. Anneal: survivor units, defaults `1.5 → 0.08`. Yield: ln(yield) units, defaults `0.02 → 0.0005`. |
| `--seconds N` | N | `120` | Wall-clock budget (SIGALRM). Applies to ILS, anneal, exact DFS and `--optimize-yield`. **Never use 0** — `alarm(0)` disables the timer and the search loop never stops. |
| `--seed N` | N | `20260907` | RNG seed (greedy tie-breaks, perturbations, SA). |
| `--with-two` | flag | off | Include prime 2 (as residue 1) in `--primes` mode — every CRT file has it, and the yield model requires a `"2 1"` row. |
| `--shift S` | S | `0` | Header `shift` written by `--out` in `--primes` mode (also the walker's scan-length scale). |
| `--merit M` | string | `30.00` | Header `merit` label written by `--out` (a label, not the objective). |
| `--out F` | path | — | Write the best residue set in `gen_crt` format, only if the evaluator confirms `best_survivors`. In `--primes` mode set `--shift` (and optionally `--merit`) so the written header carries them; otherwise the header gets `shift 0` / `merit 30.00`. |
| `--extend-to N` | N | off | With `--file`: append the next odd primes until the cover has N primes (max 4096), each placed on the residue class covering the most survivors in `[1, gap_target)`. Stops when the next prime would exceed `log2(P) ≤ shift + 191` (the hunt budget; every `k < 2^64` walk base stays inside `256 + shift` bits). Requires `--file` and a nonzero `shift`. |
| `--yield-merits m1,m2,...` | comma list (≤16) | — | Evaluate the GAP_HUNT yield model: expected emitted gaps per window at `gap ≥ ceil(m * logn)` for each merit `m`, over the walker's default scan geometry for this file's shift. Requires `--file` (shift header). |
| `--yield-gaps g1,g2,...` | comma list (≤16) | — | Evaluate the exact-gap (record) objective: expected emitted gaps of **exactly** length `g` per window (`E(g) = q² · Σ (1-q)^S`, both fences prime; odd g rounded up). Mutually exclusive with `--yield-merits`. Requires `--file`. |
| `--yield-min-merit M` | double | smallest target | Report threshold for the scan geometry (`back_limit`, scan end). Mirrors `gap_hunt.c`'s default geometry. Default: the smallest merit in `--yield-merits`, or the merit-equivalent of the smallest gap in `--yield-gaps`. |
| `--optimize-yield` | flag | off | With `--file` and `--yield-merits`/`--yield-gaps`: anneal residues for `-Σ ln Y_k` (or `-Σ ln E(g_k)`) instead of survivors; keeps the best objective across calls; writes with `--out`. |

## Output and exit status

- Evaluation header:
  `[cover_max] <file>: <N> primes, gap_target=<G>, file n_candidates=<X>, evaluator says <Y> (MATCH)`
  followed by `[cover_max] baseline: survivors=<Y> coverage=<C>%`
  (`coverage = 1 - survivors / (gap_target - 1)`).
- ILS mode ends with `[cover_max] DONE restarts=R best_survivors=S coverage=C% (baseline B / C%)`
  and `[cover_max] improvement over file: Δ survivors (old% -> new%)`.
- Anneal mode prints `[cover_max] anneal call N (reheat|fresh): survivors=… coverage=… (elapsed …s)`
  on each improvement and the shared `[cover_max] DONE restarts=R best_survivors=… coverage=…%
  (baseline B / C%)` line at the end (anneal calls are counted in `restarts`).
- Exact mode prints `[cover_max] EXACT: n=N gap_target=G nodes=… min_survivors=… coverage=…%`
  and `[cover_max] CALIB: greedy(+sweep) survivors=… (opt gap Δ survivors, …)`.
- Yield evaluation prints `[cover_max] yield geometry: span [lo, hi) logn=…` and one
  `[cover_max] yield m>=X.XX: <value> gaps/window` (or `yield gap G: …`) per target.
  `--optimize-yield` adds `[cover_max] yield call N: survivors=…  m16 … (x<ratio>)  (elapsed …s)`
  lines and `[cover_max] DONE yield calls=C best_survivors=… objective=…`.
- `--out` success: `[cover_max] wrote <path> (<survivors> candidates)`;
  on mismatch: `[cover_max] NOT writing out file: evaluator mismatch (<check> vs <best>)`.
- Errors (exit 1): `unknown or incomplete option: …`, `file load failed`,
  `give --yield-merits OR --yield-gaps, not both`,
  `--yield-merits/--yield-gaps need --file (shift header)`,
  `yield model needs a cover holding "2 1"`,
  `--extend-to needs --file and at most 4096 primes`,
  `--exact supports at most 10 primes and gap_target <= 200000`.

## CRT file format

```
# CRT sieve file generated by cover_max
n_primes 67
merit 30.00
shift 450
gap_target 14681
n_candidates 1101
2 1
3 2
5 4
...
```

- One row per prime: `p o`, where `o` is the file's covered offset class (stored as `1..p`, never 0).
- `cover_max` loader converts `o` → residue `r = (p - o) mod p`; the writer converts back
  `o = (p - r mod p) mod p`, `0 → p`. The evaluator marks position `j` covered iff
  `(r_p + j) ≡ 0 (mod p)`.
- Files live in `data/crt/m23/` (mining covers) and `data/crt/hunt/` (hunt-only covers).

## How the search works

- **prime-greedy (GPA-lite)** — repeatedly pick, over all unplaced primes and all nonzero residues,
  the single choice that covers the most uncovered offsets (randomized tie-breaking by seed).
- **local_sweep** — for each prime, re-pick its residue given all others fixed.
- **pair_sweep (2-opt)** — for every pair of primes (each ≤ 4096), re-choose both residues jointly
  to maximize the union of coverage (exact marginal union, up to 6 passes until no pair improves).
- **ILS** (default with `--file` / `--primes`) — restarts alternate between perturbations of the
  file solution and fresh prime-greedy + local_sweep + pair_sweep starts, all under `--seconds`.
- **Anneal** (`--anneal`) — `covering_optimize_anneal`: moves one prime to a new class, priced in
  O(1) from two maintained tables (`U[i]` = offsets covered only by prime i, `Z[i][c]` = uncovered
  offsets in class c mod p_i, Δsurvivors = `U[i] - Z[i][c]`); each round reheats from the best
  solution, every 4th is a fresh greedy start.
- **Exact** (`--exact`) — DFS with a remaining-prime budget bound; small configs only.
- **Yield model** — walker scans `t ∈ [-back_limit, gap_target + 18·logbase)`, odd `t` only;
  cover prime `p` makes `b_k + t` composite iff `t == c_p + 1 (mod p)`; uncovered odd `t` is prime
  with probability `q = Π p/(p-1) / ln N`; `Y(g) = q · Σ_a (1-q)^S(a,a+g)`; exact-gap target uses
  `E(g) = q² · Σ (1-q)^S` (both fences prime). Geometry comes from `covering_hunt_geometry()`
  (`back_limit = max(4096, ceil(2·logbase))` rounded even; scan end `gap_target + 18·logbase`, or
  `ceil(min_merit·logbase) + 2·logbase` when longer; `logbase = (256+shift)·ln2`,
  `logn = (255+shift)·ln2`).
- **`--optimize-yield`** — `covering_optimize_yield`: SA over the residues for `-Σ ln Y_k`
  (or `-Σ ln E(g_k)`), one `--moves` batch per call, up to `--seconds`, keeping the best.

## Recipes

### Evaluate a CRT file (fast, no search)

```sh
./bin/cover_max --file data/crt/m23/shift450_p67_covermax_m30.txt --seconds 1
```
`--file` always runs the search until `--seconds`; `1` is enough to get the MATCH/baseline lines
(e.g. `evaluator says 1101 (MATCH)`, `survivors=1101 coverage=92.5000%`).
The yield evaluation (`--yield-merits` / `--yield-gaps` without `--optimize-yield`) returns
immediately.

### ILS search from an existing cover, write the result

```sh
./bin/cover_max --file data/crt/m23/shift507_p74_lex_m30.txt \
    --seconds 600 --seed 20260907 --out /tmp/p74_ils.txt
```

### Incremental annealing (re-certification, ~11M proposals/s)

```sh
./bin/cover_max --file data/crt/m23/shift720_p98_covermax_m23.txt \
    --anneal --seconds 120 --seed 11 --out /tmp/p98_anneal.txt
```

### From scratch

```sh
# greedy + sweeps (no annealing), 74 primes including 2, window 15867
./bin/cover_max --primes 74 --with-two --gap-target 15867 --seconds 600

# anneal from scratch, write a CRT file (header values via --shift/--merit)
./bin/cover_max --primes 74 --with-two --gap-target 15867 --anneal \
    --shift 507 --merit 30 --seconds 600 --seed 1 --out /tmp/p74_new.txt
```

### Exact optimum (calibration for small configs)

```sh
./bin/cover_max --exact 8 --gap-target 300 --seconds 300
# => EXACT n=8 gap_target=300 nodes=6066281 min_survivors=87 coverage=70.9030%
#    CALIB greedy(+sweep) survivors=89 (opt gap 2 survivors)
```

### Yield model evaluation (GAP_HUNT)

```sh
# merit thresholds
./bin/cover_max --file data/crt/hunt/shift450_p90_ext_m30.txt \
    --yield-merits 16,18,20,22 --yield-min-merit 16
# => yield geometry: span [-4096, 23490) logn=488.6688
#    yield m>=16.00: 5.4134e-04 gaps/window
#    yield m>=18.00: 1.2331e-04 gaps/window
#    yield m>=20.00: 2.6161e-05 gaps/window
#    yield m>=22.00: 5.2269e-06 gaps/window

# exact gap lengths (record objective; odd lengths rounded up)
./bin/cover_max --file data/crt/hunt/shift1017_p150_y24_m30.txt \
    --yield-gaps 21488,22926 --yield-min-merit 24

# also accepts a plain mining cover (shift comes from its header)
./bin/cover_max --file data/crt/m23/shift450_p67_covermax_m30.txt \
    --yield-merits 16,18,20,22,24 --yield-min-merit 16
```

### Recommended hunt pipeline: extend to the hunt budget + yield annealing

```sh
./bin/cover_max --file data/crt/m23/shift450_p67_covermax_m30.txt --extend-to 999 \
    --yield-merits 16,18,20,22 --yield-min-merit 16 --optimize-yield \
    --moves 200000 --seconds 900 --seed 2 --out data/crt/hunt/shift450_p90_ext_m30.txt
./bin/test_crt_runtime data/crt/hunt/shift450_p90_ext_m30.txt   # ALL TESTS PASSED
```

`--extend-to 999` just means "until the budget stops it": at shift 450, `log2(P) ≤ 450 + 191` admits
90 primes (p_max 463). The written cover is **HUNT-ONLY** — `gapminer` refuses it in mining mode
(`GAP_HUNT-only cover`); the hunt walker accepts it:

```sh
bin/gapminer --gap-hunt --crt-file data/crt/hunt/shift450_p90_ext_m30.txt \
    --gap-hunt-min-merit 16 --gap-hunt-state data/gap_hunt_state_450x.txt \
    --gap-hunt-out data/gap_hunt_records_450x.txt
```

Use a **new** `--gap-hunt-state` file when switching covers: the state stores `k` only, and the
same `k` means a different number under another cover.

### Re-certify and verify a generated file

```sh
./bin/cover_max --file <crt-file> --seconds 600 --seed 20260907 --out <new-crt-file>
./bin/test_crt_runtime <new-crt-file>        # must print ALL TESTS PASSED
./bin/test_gap_hunt <hunt-output-file>       # every emitted gap exact: bad=0
```

Only a rerun that beats the certified survivor count supersedes it; certified numbers are never
patched in place. Certificate G (2026-12-09) notes that the small anneal gains (0.1–0.45 %) were
*not* written back to `data/crt/m23/` — recreate any of them with `--out`.

### Price a record target before the run

```sh
python3 scripts/record_price.py --cover data/crt/hunt/shift1017_p150_y24_m30.txt \
    --merit 24 --gap 21488,22926 --top 12 --any-record --win-s 4985
```

`scripts/record_price.py` reimplements `covering_hunt_yield` for arbitrary thresholds and exact
lengths (validated against `cover_max --yield-merits` / `--yield-gaps`) and prints quantiles/time.

### From scratch with `gen_crt` (weaker hunt seed, for comparison)

```sh
./bin/gen_crt --calc-ctr --ctr-primes max --ctr-hunt-shift 450 --ctr-merit 30 \
    --ctr-anneal --ctr-yield-merits 16,18,20,22 --ctr-seed 7 --ctr-file /tmp/scratch_hunt.txt
```

From-scratch yield SA measured x2.15 at shift 450 and *below* the shipped covers at 1017/1784;
seed from the best existing lex/evolution cover (`--extend-to`) instead.

## Verified results (certificates)

Min-survivor covers (`docs/COVERAGE_CERT.md`):

| Cover | Before | cover_max (ILS) | `--anneal --seconds 120 --seed 11` |
|---|---:|---:|---:|
| p67 shift450 (`shift450_p67_covermax_m30.txt`) | 1108 | **1101** (92.5000 %) | 1096 |
| p98 shift720 m23 (`shift720_p98_covermax_m23.txt`) | 987 | **952** (93.8814 %) | 951 |
| p74 shift507 (`shift507_p74_lex_m30.txt`) | 1141 | 1141 (92.8085 %) | 1140 |
| p43 shift258 m40 (`shift258_p43_covermax_m40.txt`) | 1311 | **1294** (90.9199 %) | 1291 |
| p130 shift1017 (`shift1017_p130_covermax_m30.txt`) | 1563 | **1544** (94.1672 %) | 1544 |
| p128 shift998 m40 (`shift998_p128_covermax_m40.txt`) | 2186 | **2177** (93.7385 %) | 2177 |

- Exact calibration: n=8, gap_target=300 → optimum 87 (70.9030 %) vs greedy+sweep 89 (70.2341 %),
  6,066,281 nodes, < 1 s.
- p74 is a fixed point of the ILS search (1355 restarts, 600 s, no improvement); mining covers are
  at most 0.1–0.5 % from their search-class optimum.
- Deployed covers: p98 `shift720_p98_covermax_m23.txt` and p67 `shift450_p67_covermax_m30.txt`;
  certified/deployment-ready: p130, p128-m40, p43-m40.

Hunt covers (`docs/COVER_HUNT_YIELD.md`), measured on the dev RTX 3070, gaps per million windows:

| Cover | Primes | Cand. | m≥16 | m≥18 | m≥20 | m≥22 | m≥24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `data/crt/m23/shift450_p67_covermax_m30.txt` (fleet) | 67 | 1101 | 107.8 | 23.0 | 4.28 | 0.95 | 0.13 |
| `data/crt/hunt/shift450_p90_ext_m30.txt` | 90 | 945 | **549.6** | **122.8** | **24.5** | **4.92** | 0.57 |

E/A per window: ×5.10 (m16), ×5.33 (m18), ×5.72 (m20), ×5.20 (m22); walk rate 0.951× → per
GPU-hour ×4.85–×5.44. The model predicted these before the walk (measured/model 0.94–1.02).

Other shipped hunt covers:

- `data/crt/hunt/shift1017_p150_ext_m30.txt` — 150 primes, 1418 cand., ×2.0–2.6 vs
  `shift1017_p130_covermax_m30` (×3.3–4.3 vs `lex_m30`).
- `data/crt/hunt/shift1784_p226_ext_m30.txt` — 226 primes, 2031 cand., ×4.0 at m21 vs
  `shift1784_p207_strong_m30`.
- Yield-optimized for report threshold 24 (model + GPU smoke test):
  `data/crt/hunt/shift{509,720,738,1017,1784}_p{96,119,121,150,226}_y24_m30.txt`
  (m30 headers recommended over the m45 twins: +0.1–1 % yield for a 28–31 % longer scan).

## Pitfalls and notes

- **`--file` alone searches for `--seconds` (default 120).** To only evaluate, pass `--seconds 1`.
  Never pass `--seconds 0`: `alarm(0)` cancels the timer and the loop never terminates.
- **`--yield-merits` / `--yield-gaps` require `--file`** (the shift comes from the header) and are
  mutually exclusive; the yield model needs the file to contain a `2 1` row. A from-scratch cover
  needs `--with-two` to qualify.
- **`--extend-to`** requires `--file` and a nonzero `shift`; it refuses more than 4096 primes and
  stops with a message when `log2(primorial)` would exceed `shift + 191`. Covers written
  this way are hunt-only and are rejected by `gapminer` in mining mode.
- **The header `merit` is a label and a scan-length selector, not the objective.** In
  `--gap-hunt` the file's `gap_target` only sets the scanned span (`gap_target + 18·logbase`); the
  residues decide the yield. The `_m30` hunt files are therefore preferred over `_m45` twins with
  the same residues.
- **Marking convention caveat for hunt:** the min-survivor objective uses `t ≡ -(file o) (mod p)`
  on `[1, gap_target)`, while `crt_runtime`'s delivered pattern is `t ≡ (file o + adj) (mod p)`
  (same residues can measure different odd-survivor counts for `adj=0/1`; e.g. p67/shift450:
  1102 odd survivors with `adj=1` vs 1368 with `adj=0`). Two attempts to replace the default
  objective with odd-only or whole-span variants scored better in the tool but measured **2 gaps vs
  25** in the walk and were reverted. For hunt covers use the yield objective
  (`--yield-merits` / `--yield-gaps` / `--optimize-yield`), which scores the walker's real pattern
  over the whole scan, odd offsets only.
- **A mining-certified cover is not automatically a hunt cover:** coverage optimizes survivors in
  `[1, gap_target)`, while the hunt needs a design region long enough to close the hunted gap
  (rule of thumb: design merit comfortably above the report threshold, ~30 at m16–m20). Yield is
  carried by the sparsest stretches over the whole scan (including the back region), not by the
  average density — the candidate count is the wrong target.
- **Seed decides the yield SA:** from-scratch seeds span up to 1.4× in predicted yield and can
  land below the shipped covers at 1017/1784; prefer extending an ILS/evolution cover
  (`--extend-to`) and keep the best of several `--seed` values by the model.
- **Weight choice:** an equal-weight `-Σ ln Y` over 18/20/22/24 let one run buy ×1.32 at m18 with
  ×0.90 at m24. For record hunting list only the deep targets (e.g. `--yield-merits 22,24
  --yield-min-merit 18`).
- **`--out` is written only when the evaluator agrees** (`check == best_surv`); otherwise the run
  reports `NOT writing out file: evaluator mismatch`.
- Certificates exist only as reruns: never patch a certified number in place; a new run supersedes
  it only if it is better.

## Related files and tools

| Path | Role |
|---|---|
| `tools/cover_max.c` | CLI, search drivers, yield-model glue |
| `new_src/covering.{c,h}` | `covering_count_survivors`, `covering_optimize_anneal`, `covering_optimize_yield`, `covering_hunt_yield`, `covering_hunt_geometry`, `covering_optimize_evolution`, `covering_optimize` |
| `Makefile` (`bin/cover_max`) | build target |
| `bin/gen_crt` | `--ctr-anneal`, `--ctr-yield-merits`, `--ctr-yield-gaps`, `--ctr-hunt-shift`, `--ctr-primes max`, `--ctr-file` |
| `bin/test_crt_runtime` | validates a CRT file and its pattern (`ALL TESTS PASSED`) |
| `bin/test_gap_hunt` | checks every emitted gap is exact (`bad=0`) |
| `bin/gapminer --gap-hunt` | the walker that consumes hunt covers |
| `scripts/record_price.py` | prices record targets from the yield model (thresholds, exact gaps, quantiles, time) |
| `scripts/cover_fence_rate.py` | fence-rate measurement used to validate the yield model |
| `data/crt/m23/` | mining CRT covers |
| `data/crt/hunt/` | hunt-only CRT covers (prime budget `log2(P) ≤ shift + 191`) |
| `docs/COVERAGE_MAX_EXPERIMENT.md`, `docs/COVERAGE_CERT.md`, `docs/COVER_HUNT_YIELD.md`, `gen_crt.md`, `docs/CLOSED_FINGERPRINTS.md` | experiment reports, certificates, yield-model report, `gen_crt` cross-reference, closed rows |
