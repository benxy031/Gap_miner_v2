# gen_crt — CRT Covering File Generator

`bin/gen_crt` generates the text CRT covering files that `bin/gapminer
--crt-file <file>` loads for CRT covering mode.

## What it does

A covering system chooses, for each small prime `p_i`, an offset `o_i`
(`0 <= o_i < p_i`) so that position `d` in `[1, gap_target)` is "covered"
(forced composite) when `d ≡ o_i (mod p_i)`. The optimizer greedily picks the
offset that covers the most still-uncovered positions, then runs a local
sweep to squeeze out more coverage. For the shipped files this covers ~93% of
`[1, gap_target)`.

The miner later solves the CRT alignment per block header so that
`base ≡ -(o_i + adj) (mod p_i)`, making that whole interior composite. Mining
at a **lower** live merit than the file's design merit then scans a window
`2 × needed_gap` that sits almost entirely inside the covered interior, so the
window is prime-poor and the consecutive-prime gap tail is stretched by ~1.27×
(`P(gap ≥ m) ≈ exp(-m/1.27)` instead of Cramér `exp(-m)`).

## Build

```bash
make bin/gen_crt
```

## CLI reference

```
Usage: bin/gen_crt --calc-ctr --ctr-primes N --ctr-file FILE [options]

  --calc-ctr            Calculate a CRT file (accepted for compatibility)
  --ctr-primes N        Number of CRT primes (2..256)
  --ctr-merit  M        Target merit (default 22.0)
  --ctr-bits   B        Extra bits: shift - log2(primorial) (default 0)
  --ctr-strength S      Greedy restarts / quality (default 50)
  --ctr-evolution       Enable evolutionary refinement
  --ctr-run-objective   Maximize longest covered run (tie-break: survivors)
                        instead of minimizing survivors. MEASURED WORSE for
                        mining (shift998/m40: sigma 1.87 -> 1.40): crossing
                        gaps are density-driven, not run-driven — keep the
                        default survivor objective
  --ctr-lex-objective   Lexicographic: minimize survivors first, then
                        maximize longest covered run. MEASURED at production
                        budget (strength 19000/ivs 6000, shift998/m40): 2186
                        candidates (<= baseline 2191) and P(merit>=10) per
                        window 2.02x HIGHER than the survivor-only file
                        (110 vs 69 gaps/60s; sigma ~2.15 vs ~1.87 estimate).
                        Regularized hole spacing stretches the tail at fixed
                        density. Weak-budget runs (strength 80) showed the
                        opposite — budget matters. Verify at live merit
                        before adopting as default
  --ctr-fixed  F        Primes frozen during evolution (default 8)
  --ctr-ivs    I        Population size for evolution (default 10)
  --ctr-blocks-objective Expected-blocks objective: minimize the sum of
                        1-P(gap>=D) over survivors (insurance for live
                        difficulties above the design merit). MEASURED
                        DEGENERATE (2026-09-01): runtime covered runs are
                        10-90 offsets, never approaching the merit scale,
                        so P(gap>=D) ~ 0 for every survivor and the
                        objective reduces to min-survivors.  Sigma is
                        CONDITIONING-driven (survivors avoid small-prime
                        divisibility classes), not run-driven — keep the
                        lex objective.  Flag retained for provenance;
                        the test_run_profile tool measures the real
                        runtime constellation.
                        EXACT REASON (derived 2026-09-24): while every
                        run is shorter than D the cost factorizes as
                           sum_j exp(-(D-r_j)/L) = exp(-D/L) * sum_j exp(r_j/L)
                        so D CANCELS OUT -- the objective (and therefore
                        the produced file) does not depend on D at all, and
                        the whole run family is bounded by exp(r_max/L) ~ 1.23.
                        Confirmed empirically at 74 primes / shift 507 / m30:
                        D=16 -> 1151/1154/1157 candidates, D=24 -> 1140/1164/1155
                        (production min-survivors file: 1141).
  --ctr-difficulty D    D (merit units) for --ctr-blocks-objective
                        (default: the --ctr-merit value).  DEAD DIAL while
                        D >> run length -- see the factorization above; the
                        flag is kept only so old command lines still parse.
  --ctr-range  R        Percent deviation from --ctr-primes (default 0)
  --ctr-anneal          Incremental simulated annealing (minimizes
                        survivors; runs after --ctr-evolution when both
                        are given, otherwise from a greedy start).  Every
                        single-prime move is priced in O(1); ~11M
                        proposals/s, reaches the certified p74 value
                        (1141) from scratch in ~10 s.  Default: off
  --ctr-anneal-moves N  Proposals per annealing round (default 20000000;
                        8 rounds, each reheating from the best solution)
  --ctr-hunt-shift S    GAP_HUNT-only geometry: header shift = S and
                        gap_target = merit*(256+S)*ln2, independent of the
                        primorial.  Requires log2(primorial) <= S + 191
                        (keeps every walk window k < 2^64 inside 256+S
                        bits).  Default: off (shift derived from the
                        primorial).  The miner refuses such a file
  --ctr-primes max      With --ctr-hunt-shift: the largest prime count
                        that fits (e.g. 90 at shift 450, 226 at 1784)
  --ctr-yield-merits L  GAP_HUNT yield objective: after the other phases,
                        anneal for -SUM ln Y(m) over the comma-separated
                        merits L (Y = expected emitted gaps per window over
                        the walker's real scan, see "GAP_HUNT yield model"
                        below).  Default: off.  For hunt covers only
  --ctr-yield-gaps G    exact-gap record objective: anneal for -SUM ln E(g)
                        over comma-separated exact gap lengths G (adders),
                        E(g) = expected emitted gaps of EXACTLY g per
                        window.  Use instead of --ctr-yield-merits
  --ctr-yield-min-merit M  Walk report threshold that sizes the scan
                        (default: the smallest yield merit, or the smallest
                        gap for --ctr-yield-gaps)
  --ctr-yield-moves N   Proposals per yield round (default 200000; 12
                        rounds, each reheating from the best)
  --ctr-seed   N        RNG seed (default: time-based; set it for a
                        reproducible file)
  --ctr-file   FILE     Output CRT file (required)
  --help                Show this help message
```

The file's shift is computed automatically:

```
shift = ceil(log2(2 * 3 * 5 * ... * p_N)) + ctr_bits
```

`ctr_bits` is slack so the primorial stays below `2^shift` (the alignment
offset `nadd0 ∈ [0, primorial)` must fit the block's variable-length nAdd).

## Basic usage

```bash
# A single shift-720 / merit-23 covering file (98 primes, ctr-bits 8):
./bin/gen_crt --calc-ctr --ctr-primes 98 --ctr-merit 23 --ctr-bits 8 \
  --ctr-file my_crt.txt
```

This prints the chosen prime count, candidate count, shift and gap target:

```
wrote my_crt.txt  (98 primes, 1028 candidates, shift=720, gap_target=15560)
```

## The shift ↔ prime-count table (merit-23, ctr-bits 8)

The shipped files under `data/crt/m23/` cover every prime count whose shift
falls in `[450, 1024]`. `shift = ceil(log2(primorial)) + 8`:

| primes | shift | primes | shift | primes | shift | primes | shift |
|-------:|------:|-------:|------:|-------:|------:|-------:|------:|
| 67 | 450 | 83 | 587 | 99 | 729 | 115 | 876 |
| 68 | 458 | 84 | 596 | 100 | 738 | 116 | 886 |
| 69 | 467 | 85 | 604 | 101 | 747 | 117 | 895 |
| 70 | 475 | 86 | 613 | 102 | 756 | 118 | 904 |
| 71 | 483 | 87 | 622 | 103 | 766 | 119 | 914 |
| 72 | 492 | 88 | 631 | 104 | 775 | 120 | 923 |
| 73 | 500 | 89 | 640 | 105 | 784 | 121 | 932 |
| 74 | 509 | 90 | 649 | 106 | 793 | 122 | 942 |
| 75 | 518 | 91 | 657 | 107 | 802 | 123 | 951 |
| 76 | 526 | 92 | 666 | 108 | 811 | 124 | 961 |
| 77 | 535 | 93 | 675 | 109 | 821 | 125 | 970 |
| 78 | 543 | 94 | 684 | 110 | 830 | 126 | 979 |
| 79 | 552 | 95 | 693 | 111 | 839 | 127 | 989 |
| 80 | 561 | 96 | 702 | 112 | 848 | 128 | 998 |
| 81 | 569 | 97 | 711 | 113 | 858 | 129 | 1008 |
| 82 | 578 | 98 | 720 | 114 | 867 | 130 | 1017 |

(The next prime, 131, yields shift 1027 > 1024, so 130 is the last.)

The prime-count cap was raised 200 -> 256 on 2026-09-23 so large-L covers can be
generated (a record hunt at 2048-bit numbers needs shift 1784). The same formula
continues:

| primes | shift | 256+shift | GPU AL | note |
|-------:|------:|----------:|-------:|------|
| 190 | 1609 | 1865 | 30 | AL%4, TPI=8 |
| 195 | 1660 | 1916 | 30 | AL%4, TPI=8 |
| 200 | 1712 | 1968 | 31 | odd AL -> scalar kernel (slow) |
| 205 | 1763 | 2019 | 32 | AL%4, TPI=8 (last TPI=8 width) |
| 207 | 1784 | 2040 | 32 | the shipped large-L file |
| 208 | 1794 | 2050 | 33 | needs GPU_BITS >= 2112 (odd AL -> scalar) |
| 256 | 2298 | 2554 | 40 | needs TPI=16 and GPU_BITS 2560 |

Pick a prime count whose `256+shift` lands on an even AL with `AL%4 == 0`
(that is the only family that runs CGBN at TPI=8, its measured optimum).

## Generating the whole set

```bash
mkdir -p data/crt/m23
for n in $(seq 67 130); do
  s=$(python3 -c "
import math
ps=[2]
m=3
while len(ps)<$n:
    if all(m%p for p in ps if p*p<=m): ps.append(m)
    m+=2
print(math.ceil(sum(math.log2(p) for p in ps))+8)
")
  ./bin/gen_crt --calc-ctr --ctr-primes "$n" --ctr-merit 23 --ctr-bits 8 \
    --ctr-file "data/crt/m23/shift${s}_p${n}_m23.txt"
done
```

Each file takes roughly a second (greedy + local sweep). 64 files ≈ one minute.

## Coverage quality vs. speed

- **Greedy + local sweep (default)**: ~93% coverage, ~1 s per file. Good enough
  for mining — the shipped files use this.
- **Evolutionary refinement (`--ctr-evolution`)**: a tournament/crossover/ILS
  pass that usually cuts a few more candidates, at the cost of ~5-10× the time.

```bash
# Higher-quality single file (slower):
./bin/gen_crt --calc-ctr --ctr-primes 98 --ctr-merit 23 --ctr-bits 8 \
  --ctr-evolution --ctr-strength 100 --ctr-ivs 20 --ctr-fixed 8 \
  --ctr-file my_crt_evo.txt
```

`scripts/gen_crt_batch.sh` mirrors these options. With `--run-objective` it
passes `--ctr-run-objective` to gen_crt, keeps the **longest-run** result of
its `--attempts` tries (instead of fewest candidates) and names the output
`*_objective_*` instead of `*_strong_*`:

```bash
scripts/gen_crt_batch.sh --only 128 --merit 40 --run-objective
```

(Measured worse for mining at shift 998 — σ 1.87 → 1.40 — so the default
survivor objective stays; the flag exists for the experiment/analysis.)

- **Incremental annealing (`--ctr-anneal`)**: fewest candidates for a fixed
  geometry in seconds.  On the certified files it matches or slightly beats
  them (p67 1101 → 1096, p43 1294 → 1291, p74 1141 → 1140, p98/m23 952 → 951,
  the others unchanged) — the density axis of a MINING cover is saturated,
  see `docs/COVER_HUNT_YIELD.md` §2.

```bash
./bin/gen_crt --calc-ctr --ctr-primes 74 --ctr-merit 30 --ctr-bits 8 \
  --ctr-anneal --ctr-lex-objective --ctr-seed 1 --ctr-file my_crt_ann.txt
```

## Hunt covers (`--gap-hunt`): prime budget and yield objective

A block cover must keep `primorial < 2^shift` (`nAdd < 2^shift`).  The hunt
has no nAdd: it walks `b_k = b0 + k*P` from `2^(255+shift)`, so a hunt cover
may use every prime with `log2(P) <= shift + 191` (the walk then stays inside
the nominal `256+shift` bits for every `k < 2^64`) — 90 primes instead of 67 at
shift 450, 226 instead of 207 at shift 1784.  The miner refuses such a file
(`GAP_HUNT-only cover`).

What a hunt cover should maximize is not its candidate count but the gaps the
walker emits.  `--ctr-yield-merits` anneals for the GAP_HUNT yield model

```
Y(g) = q * SUM_{a uncovered, a+g < span_hi} (1-q)^S(a, a+g),
q = prod_{p in cover} p/(p-1) / ln N
```

over the walker's real scan `[-back_limit, gap_target + 18*logbase)` (odd
offsets, `S` = uncovered offsets strictly inside the gap).  The model
reproduces the measured hunt yield to a few % from merit 10 to 20 on every
cover checked (shifts 450/507/1017/1784) - see `docs/COVER_HUNT_YIELD.md`.

`--ctr-yield-gaps` (2026-12-18) is the record objective: a world-record first
occurrence needs an exact gap length, not a threshold.  The exact-gap rate is

```
E(g) = q^2 * SUM_{a, a+g uncovered} (1-q)^S(a, a+g)
```

(both fences prime, every uncovered offset strictly between composite), and
the SA anneals `-SUM ln E(g)`.  `cover_max --yield-gaps g1,g2,...` evaluates
the same objective for an existing file; `scripts/record_price.py` prices
exact lengths and thresholds with quantiles and time (`docs/COVER_HUNT_YIELD.md`
§10).  Record-weighted annealing from the shipped shift1017 cover moved the
any-record rate by only +0.3-0.4% - the cover is on a plateau.

The yield SA is only as good as its seed.  From scratch (`gen_crt
--ctr-anneal --ctr-yield-merits`) it measured x2.15 the fleet cover's m16-m20
gaps per window at shift 450; seeded from the ILS-optimized fleet cover
extended to the hunt budget (`cover_max --extend-to`, below) it measured
**x5.1 (m16) to x5.7 (m20)** per window and x4.85-x5.44 per GPU-hour, with
every emitted gap exact.  At 1017 and 1784
the from-scratch path even ends below the shipped covers in the model.  So:

```bash
# recommended: extend the best existing cover, then anneal the yield
./bin/cover_max --file data/crt/m23/shift450_p67_covermax_m30.txt \
  --extend-to 999 --yield-merits 16,18,20,22 --yield-min-merit 16 \
  --optimize-yield --moves 200000 --seconds 900 --seed 2 \
  --out data/crt/hunt/shift450_p90_ext_m30.txt

# from scratch (weaker; run several --ctr-seed values, keep the best model
# objective - seeds differ by up to 1.4x in predicted yield)
./bin/gen_crt --calc-ctr --ctr-primes max --ctr-hunt-shift 450 --ctr-merit 30 \
  --ctr-anneal --ctr-yield-merits 16,18,20,22 --ctr-seed 7 \
  --ctr-file /tmp/scratch_hunt.txt

# predicted gaps/window of any cover for the walker's default scan
./bin/cover_max --file data/crt/hunt/shift450_p90_ext_m30.txt \
  --yield-merits 16,18,20,22 --yield-min-merit 16
```

`--extend-to N` stops at the hunt budget (`log2(P) <= shift + 191`) and
places each new prime on the class covering the most survivors in
`[1, gap_target)`.  `--ctr-anneal` alone (fewest candidates) is a MINING
tool: as a hunt cover it measured only x1.12 per window.

Choose `--ctr-yield-merits` from the report threshold you will run up to the
depth you hunt for, and `--ctr-yield-min-merit` equal to that report threshold
(it sizes the scan exactly as `gap_hunt.c` does).  The objective is
`-SUM ln Y(m)` with equal weights, so it may trade a deep target for a shallow
one (one shift-1017 run bought x1.32 at m18 for x0.90 at m24); for record
hunting list only the deep merits.

## File format

```
# CRT sieve file generated by gapminer gen_crt
n_primes 98
merit 23.00
shift 720
gap_target 15560
n_candidates 1028
2 1
3 2
5 2
...
```

The header is `n_primes / merit / shift / gap_target / n_candidates`, followed
by one `prime offset` pair per line. The convention: `offset o_i` is the
position `d ≡ o_i (mod p_i)` that is covered; the miner searches
`base ≡ -(o_i + adj) (mod p_i)`.

## Mining with the generated file

```bash
# GPU (fast — build with the CGBN kernel first):
make WITH_CUDA=1 WITH_CGBN_FERMAT=1
./bin/gapminer --crt-file my_crt.txt --enable-gpu-fermat \
  --enable-submission --coinbase-script-hex 76a914<20-byte-hash160>88ac \
  --host 127.0.0.1 --port 31397

# CPU (slower, deep sieve default 10M):
./bin/gapminer --crt-file my_crt.txt --host 127.0.0.1 --port 31397
```

See `README.md` → "CRT Covering Mode" for the full set of live-mining commands.

## Design-merit vs. live-merit

The covering is optimized for `gap_target = design_merit × logbase`. The miner
mines at the live node difficulty (`live_merit`). The boost appears when
`live_merit` is meaningfully **below** `design_merit`: the scan window
`2 × live_merit × logbase` then lies mostly inside the covered interior, so the
window is prime-poor. A file whose design merit equals the live difficulty
gives little or no boost — pick a design merit a few points above the expected
live difficulty (the shipped `m23` files target Gapcoin's ~22 difficulty).
