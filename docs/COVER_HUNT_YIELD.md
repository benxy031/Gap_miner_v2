# GAP_HUNT cover design: hunt prime budget, yield model, yield objective (2026-12-09)

Scope: CRT covers for **gapminer's `--gap-hunt` mode** (items 1-2 of the
three-program table in `AGENTS.md`); nothing here concerns phase0 or mining
blocks.  Tools: `bin/gen_crt`, `bin/cover_max`, `new_src/covering.c`.  GPU
numbers: dev RTX 3070, `bin/gapminer --gap-hunt`, default (2026-12-01) scan,
sieve 2M; every cover's arms resume its own state file, so no window is walked
twice, and every emitted gap of every new cover was checked exact with
`bin/test_gap_hunt` (`mpz_nextprime(start) == start + gap`, bad=0).

## 1. Result

shift 450 (706-bit numbers), `gap_target` 14681 (design merit 30) - the dev
fleet geometry.  Gaps per million windows; a rate at merit m pools every arm
whose report threshold is <= m (thresholds 10, 16 and 20 were run).

| cover | primes | cand. | m>=16 | m>=18 | m>=20 | m>=22 | m>=24 | windows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A `data/crt/m23/shift450_p67_covermax_m30.txt` (fleet) | 67 | 1101 | 107.8 | 23.0 | 4.28 | 0.95 | 0.13 | 30.6M |
| B 90 primes, fewest candidates (`--ctr-anneal`) | 90 | 939 | 120.5 | 25.6 | 5.55 | 1.51 | 0.25 | 15.9M |
| C B + yield anneal (180 s) | 90 | 995 | 157.1 | 35.6 | 8.24 | 1.52 | 0.13 | 7.9M |
| D `gen_crt` anneal + yield, best of 7 seeds | 90 | 995 | 231.7 | 49.4 | 9.22 | 1.35 | 0.18 | 22.2M |
| **E `data/crt/hunt/shift450_p90_ext_m30.txt`** | 90 | 945 | **549.6** | **122.8** | **24.5** | **4.92** | **0.57** | 21.1M |

E/A per window with 95 % Poisson intervals: **m16 5.10 [4.82, 5.39], m18 5.33
[4.73, 6.01], m20 5.72 [4.72, 6.93], m22 5.20 [3.44, 7.84]**, m24 4.35
[1.40, 13.5] (12 vs 4 events).  E walks at 0.951x A's rate (§6), so per
GPU-hour E/A = x4.85 (m16) to x5.44 (m20).

E is A's own residues with the 23 primes 337..463 appended greedily
(`cover_max --extend-to`) and then annealed for the yield model of §4.  The
model predicted E's rates before it was walked (m16 5.41e-4, m18 1.23e-4,
m20 2.62e-5, m22 5.23e-6 per window); measured/model = 1.02 / 1.00 / 0.94 /
0.94.

Claim layers: the table is **FACT**.  That the factor persists at the record
depth of this size is **HYPOTHESIS** — measured flat x4.4-x5.7 from m16 to m24,
but m24 rests on 12 events, and no record exists at shift 450 in these arms
(0 of ~25k emitted gaps beat `data/prime_gap_merits.txt`; best merit 27.18).

## 2. Fixed geometry: the density axis of a mining cover is saturated

`covering_optimize_anneal()` (`gen_crt --ctr-anneal`, `cover_max --anneal`)
prices a single-prime move in O(1): with `U[i]` = offsets covered only by
prime i and `Z[i][c]` = uncovered offsets in class c mod p_i, moving i to c
changes the survivor count by exactly `U[i] - Z[i][c]` (the classes are
disjoint).  ~11M proposals/s; it rebuilds the certified p74 value (1141) from
a fresh greedy start in 10 s.  On the certified files (120 s each, started from
the file) it finds p67 1101 -> 1096, p43 1294 -> 1291, p74 1141 -> 1140,
p98/m23 952 -> 951 and nothing for p98/m30, p98/m40, p130, p128 (also not under
200M-1000M proposal schedules).  Mining covers therefore keep the verdict of
`CLOSED_FINGERPRINTS.md`: at most 0.1-0.5 % left (Certificate G in
`COVERAGE_CERT.md`).  Everything below is about HUNT covers, where two
different axes were open.

## 3. The hunt's prime budget is not the block's

A block needs `nAdd = (X - H) mod P < 2^shift`, so every shipped cover has
`primorial < 2^(shift-8)`.  The hunt has no nAdd: it walks `b_k = b0 + k*P`
from `2^(255+shift)` (`gap_hunt.c`), and with `log2(P) <= shift + 191`,
`b_k < 2^(255+shift) + 2^64*P <= 2^(256+shift)` for every `k < 2^64`: same
GPU width, same kernel, same `ln N`.  Extra primes:

| shift | shipped primes | hunt maximum | p_max |
|---:|---:|---:|---:|
| 258 | 43 | 67 | 331 |
| 450 | 67 | 90 | 463 |
| 507 | 74 | 96 | 503 |
| 720 | 98 | 119 | 653 |
| 998 | 128 | 148 | 857 |
| 1017 | 130 | 150 | 863 |
| 1784 | 207 | 226 | 1429 |

`gen_crt --ctr-hunt-shift S --ctr-primes max` and `cover_max --extend-to`
write such files; the miner refuses them at load (`GAP_HUNT-only cover`).
The budget alone (B, fewest candidates: 1096 -> 939) is worth only x1.12 per
window and +8 % per hour at m16 (the jump2 chain tests fixed 16-candidate
chunks, so fewer candidates do not make a window cheaper): the candidate count
is not what the walker's yield depends on.

## 4. The yield model

The walker scans `t in [-back_limit, gap_target + 18*logbase)`, tests odd t
only, and cover prime p makes `b_k + t` composite iff `t == c_p + 1 (mod p)`
(`c_p` = the file's covered class; +1 is `crt_runtime`'s `adj` for a cover
holding "2 1").  An uncovered odd t is prime with probability
`q = prod_{p in cover} p/(p-1) / ln N` (Mertens; the 2M deep sieve only finds
composites faster, it does not change q).  The expected emitted gaps >= g per
window:

```
Y(g) = q * SUM_{a uncovered, a+g < span_hi} (1-q)^S(a, a+g)
```

with `S(a, a+g)` the uncovered odd offsets strictly between a and a+g.
`covering_hunt_yield()` computes it, `cover_max --file F --yield-merits ...`
prints it, and `test_crt_runtime` checks that its pattern equals the walker's
template exactly (it does, for every shipped file tried).

Validation, measured/model per window:

| data | m10 | m12 | m14 | m16 | m18 | m20 | m22 | m24 |
|---|---|---|---|---|---|---|---|---|
| A shift450 p67, 30.6M win | 0.99 | 0.97 | 0.97 | 0.98 | 1.06 | 1.02 | 1.23 | 0.94 |
| B shift450 p90 min-cand, 15.9M | 0.99 | 0.98 | 1.00 | 0.97 | 0.97 | 1.03 | 1.40 | |
| C shift450 p90 yield, 7.9M | | | | 0.93 | 1.01 | 1.20 | 1.21 | |
| D shift450 p90 gen_crt yield, 22.2M | | | | 0.98 | 1.00 | 0.98 | 0.86 | 0.74 |
| E shift450 p90 ext+yield, 21.1M | | | | 1.02 | 1.00 | 0.94 | 0.94 | 0.57 |
| `shift507_p74_lex_m36`, legacy scan, 31.4M (`data/gh_507_lex_m36.out`) | | | | | | | m21 1.17, m22 1.13, m23 1.63 | 1.5 |
| `shift1017_p130_covermax_m30`, legacy, 1.47M (RECORD_RATE_MODEL §13) | **29.07 vs 29.06 /1000 win** | | | | | | | |
| `shift1017_p130_lex_m30`, 81920 win (README scan-length table) | 0.94 | 0.89 | 1.03 | 1.31 | 1.97 | 2.1 | | |
| `shift1784_p207_strong_m30`, legacy, 7.66M (RECORD_RATE_MODEL §14) | | | | | | | m21: 114 vs 110.1 | |
| random residues, shift450 (README primorial A/B) | | m12: 29 vs 29.1 | | legacy m16: 6 vs 3.5 | | | | |

The model is absolute-calibrated to a few % from m10 to m20 on every cover
measured, across shifts 450/507/1017/1784, both scan geometries and cover
quality from random residues to the yield optimum; deeper it scatters both
ways (0.57-1.6) on 4-30 events per cell.  This is the instrument
`CLOSED_FINGERPRINTS.md` asked for in its "S_j yield model" row.  The earlier
model failed because it scored `[1, gap_target)` only, with a fitted `Λ`,
while the walker's gaps also start in the back region and end in the room: at
m16, 15 % of A's gaps and 28 % of B's start before t = 0.

## 5. What the yield wants, and how to get it

`covering_optimize_yield()` (`gen_crt --ctr-yield-merits`, `cover_max
--optimize-yield`) anneals the residues for `-SUM_k ln Y(m_k * ln N)` over the
walker's real span.  Two findings decide how to use it:

* **The candidate count is the wrong target.**  `(1-q)^S` is convex: one
  stretch of gap length with 30 fewer survivors doubles its term, so the yield
  is carried by the sparsest stretches and by the survivors OUTSIDE
  `[1, gap_target)` (back region, room), which no count objective sees.  m16
  stretch counts `S` (min / median): A 523 / 623, B 479 / 578, D 437 / 613,
  E 446 / 531; total survivors over the scan A 2306, B 2189, D 2235, E 2034.
* **The seed decides.**  Started from an anneal cover (B -> C, `gen_crt` -> D)
  the yield SA finds one deep hole (D: the best 10 % of starts carry 54 % of
  Y16) and stalls at x1.5-x2.2; started from the ILS-optimized fleet cover
  extended to the hunt budget, the plain greedy extension is already x2.8 (m16)
  to x4.6 (m22) in the model, and one SA call more gives E.  Seven `gen_crt`
  seeds from scratch span a factor 1.4 in predicted yield; for 1017 and 1784
  the from-scratch path even lands BELOW the shipped covers.  Use the
  `cover_max --extend-to` pipeline (§8) and keep the best of several seeds by
  the model.

Weights: an equal-weight `-SUM ln Y` over 18/20/22/24 let one 1017 run buy
x1.32 at m18 with x0.90 at m24; for record hunting list only the deep targets
(e.g. `--yield-merits 22,24` with `--yield-min-merit 18`).

## 6. Other geometries and walk rate

The same pipeline (`cover_max --file <fleet cover> --extend-to 999
--optimize-yield`, deep targets, best of two seeds by the model) for the two
record geometries, one GPU arm each (the old covers were not re-walked; their
rates are the model's, which reproduces exactly these files - §4):

| cover | windows | threshold | measured gaps (m>=) | measured / model | vs old cover (model) |
|---|---:|---:|---|---|---|
| `data/crt/hunt/shift1017_p150_ext_m30.txt` (150 primes, 1418 cand.) | 1.20M at 3010 win/s | 18 | 290 (18), 86 (20), 19 (22), 4 (24) | 0.98 / 1.16 / 1.07 / 1.01 | x2.0-2.6 `shift1017_p130_covermax_m30`, x3.3-4.3 `shift1017_p130_lex_m30` |
| `data/crt/hunt/shift1784_p226_ext_m30.txt` (226 primes, 2031 cand.) | 0.89M at 594 win/s | 21 | 51 (21), 18 (23), 3 (25), 1 (27) | 0.90 / 1.41 / 1.12 / 1.9 | x4.0 at m21 `shift1784_p207_strong_m30` |

Every emitted gap exact (`test_gap_hunt`: 290/290 and 51/51, bad=0).  No
record against the 2026-12-01 table snapshot; the closest was merit 28.2270 at
gap 39894 (table 28.4434) in the first 25 minutes at shift 1784.

Walk rate: the cover changes the walk rate only a little (B/C/D 13.1-13.2k
vs A 13.5k win/s at shift 450, m16).  E vs A, clean interleaved 150 s arms
(E, A, E, A; nothing else on the box): **E 12917 / 12895 win/s, A 13542 /
13591 win/s = x0.951**, so per GPU-hour **E/A = x4.85 (m16), x5.07 (m18),
x5.44 (m20), x4.95 (m22)**.

## 7. What this does not claim

* No record was found in these arms, and shift 450 may not be a record-yielding
  size at all (`RECORD_RATE_MODEL.md` §3/§14: the frontier binds on size).
  The lever multiplies qualifying gaps per window at every measured depth.
* Mining is untouched: block covers keep `primorial < 2^shift`, and §2 says
  their density is saturated.
* `gen_crt --ctr-anneal` covers are for mining (fewest candidates); they are a
  poor hunt seed (§5).

## 8. Reproduction

Raw artefacts of every arm above (gap outputs, logs, state files, all
generated covers): `data/cover_hunt_yield_20261209.tar.gz` (local, gitignored).

```sh
# the shipped shift450 hunt cover (E): extend the fleet cover, anneal the yield
bin/cover_max --file data/crt/m23/shift450_p67_covermax_m30.txt --extend-to 999 \
    --yield-merits 16,18,20,22 --yield-min-merit 16 --optimize-yield \
    --moves 200000 --seconds 900 --seed 2 --out data/crt/hunt/shift450_p90_ext_m30.txt
bin/test_crt_runtime data/crt/hunt/shift450_p90_ext_m30.txt   # ALL TESTS PASSED

# from scratch with gen_crt (weaker, see §5)
bin/gen_crt --calc-ctr --ctr-primes max --ctr-hunt-shift 450 --ctr-merit 30 \
    --ctr-anneal --ctr-yield-merits 16,18,20,22 --ctr-seed 7 --ctr-file /tmp/d.txt

# model numbers for any cover
bin/cover_max --file data/crt/m23/shift450_p67_covermax_m30.txt \
    --yield-merits 16,18,20,22,24 --yield-min-merit 16

# GPU arm (reuse the state file for every arm of one cover; new cover = new state)
GAP_HUNT_TIMING=1 timeout -s TERM 300 bin/gapminer --gap-hunt \
    --crt-file data/crt/hunt/shift450_p90_ext_m30.txt --gap-hunt-min-merit 16 \
    --gap-hunt-state /tmp/st_E.txt --gap-hunt-out /tmp/out_E.txt
bin/test_gap_hunt /tmp/out_E.txt          # bad=0
```

## 9. Covers for `--gap-hunt-min-merit 24` at shifts 509/720/738/1017/1784 (2026-12-09)

Requested: hunt covers at design merit 45 for report threshold 24.  Yield
targets m24/27/30/33, `--yield-min-merit 24`, every cover extended to the hunt
budget and annealed for the model (1500 s, `nice 19`).  The dev GPU was running
a live hunt, so these covers are **model predictions plus a GPU smoke test**
(each walker starts at the expected width and kernel: 509 AL=12, 720/738 AL=16,
1017 AL=20, 1784 AL=32/TPI=8), not GPU yield measurements.  The model is
calibrated within ~6 % at m10-m20 and was conservative deeper (§4).

### 9.1 The header merit only sets the scan length

In `--gap-hunt` the file's `gap_target` decides nothing but the scanned span
(`gap_target + 18*logbase`); the residues decide the yield.  The same residues
with an m45 and an m30 header (model, gaps per window):

| shift | header | scan end | m>=24 | m>=27 | m>=30 | m>=33 |
|---:|---|---:|---:|---:|---:|---:|
| 509 | m45 | 33407 | 9.874e-7 | 9.084e-8 | 7.537e-9 | 5.627e-10 |
| 509 | m30 | 25453 | 9.858e-7 | 9.070e-8 | 7.523e-9 | 5.605e-10 |
| 720 | m45 | 42622 | 1.927e-6 | 1.886e-7 | 1.680e-8 | 1.362e-9 |
| 720 | m30 | 32474 | 1.922e-6 | 1.880e-7 | 1.668e-8 | 1.344e-9 |
| 738 | m45 | 43407 | 1.607e-6 | 1.489e-7 | 1.262e-8 | 9.923e-10 |
| 738 | m30 | 33072 | 1.592e-6 | 1.468e-7 | 1.220e-8 | 9.080e-10 |
| 1017 | m45 | 55590 | 3.286e-6 | 3.190e-7 | 2.723e-8 | 2.066e-9 |
| 1017 | m30 | 42355 | 3.283e-6 | 3.188e-7 | 2.720e-8 | 2.059e-9 |
| 1784 | m45 | 89084 | 7.191e-6 | 6.545e-7 | 5.115e-8 | 3.604e-9 |
| 1784 | m30 | 67874 | 7.189e-6 | 6.543e-7 | 5.113e-8 | 3.602e-9 |

The m45 header buys 0.1-1 % at m24 (at most 9 %, 738 at m33) for a 28-31 %
longer scan per window, although the annealer optimized over the whole m45
span: the optimum puts the sparse stretch in the first ~30 logbase anyway.  The
scan-length measurement in README ("GAP_HUNT - scan length": x1.32-1.47 gaps/s
at an unchanged tail) is the same effect, so **the m30-header files are the
recommended ones**; the m45 files exist because they were requested.  The
win/s difference between the two headers is not measured here.

### 9.2 Result against the best existing cover per shift (model)

| file (m30 header = recommended) | primes | cand. | m>=24 | m>=27 | m>=30 | m>=33 | compared with |
|---|---:|---:|---:|---:|---:|---:|---|
| `data/crt/hunt/shift509_p96_y24_m30.txt` | 96 | 990 | x6.8 | x8.0 | x8.7 | x9.1 | `shift509_p74_covermax_m38` |
| `data/crt/hunt/shift720_p119_y24_m30.txt` | 119 | 1183 | x5.7 | x6.4 | x6.9 | x7.2 | `shift720_p98_lex_m45` |
| `data/crt/hunt/shift738_p121_y24_m30.txt` | 121 | 1295 | x3.7 | x3.8 | x3.8 | x3.5 | `shift738_p100_covermax_m45` |
| `data/crt/hunt/shift1017_p150_y24_m30.txt` | 150 | 1420 | x1.00 | x1.03 | x1.07 | x1.10 | `hunt/shift1017_p150_ext_m30` |
| | | | x2.6 | x3.0 | x3.5 | x3.9 | `shift1017_p130_covermax_m30` |
| `data/crt/hunt/shift1784_p226_y24_m30.txt` | 226 | 2011 | x1.09 | x1.12 | x1.17 | x1.22 | `hunt/shift1784_p226_ext_m30` |
| | | | x4.8 | x4.7 | x4.5 | x4.5 | `shift1784_p207_strong_m30` |

Per window; the 720/738 references have the longer m45 scan, so per hour the
factor is larger still.  At 1017 the new file equals the earlier hunt cover at
m24 and is better only deeper; at 1784 it supersedes it at every target.

### 9.3 What makes a good seed (model, all at 720 unless noted)

The yield SA improves a seed by only x1.0-x1.5 at these depths, so the seed
decides.  m24 yield of the extended seed (119 primes):

| seed | m>=24 |
|---|---:|
| `shift720_p98_covermax_m30` (= `lex_m30` residues, gen_crt evolution + lex) retargeted to m45 | 1.74e-6 |
| `shift720_p98_covermax_m23` / `lex_m40` / `lex_m45` | 1.15e-6 / 9.2e-7 / 9.5e-7 |
| incremental anneal, 98 primes, G' = m24 / m27 / m30 / m34 | 3.5e-7 / 3.5e-7 / 2.7e-7 / 2.4e-7 |
| ILS (`cover_max` prime-greedy + pair sweep), 98 primes, m30 | 1.2e-7 |
| ILS, all 119 primes jointly, m30 | 1.5e-7 |
| greedy by the yield model itself, from scratch | 1.9e-7 |
| anneal minimizing survivors over the walker's WHOLE span | 4.2e-8 |

Explanation (FACT for the counts, INFERENCE for the mechanism): `Y` is a sum of
`(1-q)^S` terms, i.e. convex in `S`, so at an equal survivor total it rewards
uneven survivor density, and every min-survivors optimizer works the other way.
A strong min-survivors search also pushes the pairwise overlap points (one per
`p1*p2` period, fixed by the CRT) out of `[1, G)` into the walker's back region
and room: in the odd-offset back region `[-4096, 0)` at 720 the lex_m30 cover
leaves 354 survivors, the anneal cover with the same in-region count (1326 vs
1330) leaves 432, and random classes would leave ~367.  The lex objective's
longest-run tie-break is the one that leaves the uneven structure, which is
why gen_crt evolution+lex covers are the seeds to start from.  The same
ranking held at 509/738/1017/1784 (retargeted lex/strong/covermax seeds 5-22x
above anneal seeds).  Recipe: take the best lex/evolution cover of the shift
whose design merit is near the hunted depth (m30 here), retarget its header,
`--extend-to 999`, `--optimize-yield`.

Raw artefacts (seeds, logs, every intermediate cover):
`data/cover_hunt_y24_20261209.tar.gz` (local, gitignored).

## 10. Record pricing: the BEACON cost law applied to gap_hunt (2026-12-18)

The BEACON cost surface (~/Git/beacon, `paper/story/03_law.md`,
`08_pricing.md`) prices a record target before the hunt:

```
E(m, L) = m * sigma(u),   u = 1 + ln(m/2) / ln(L)
sigma(u) ~ a (u-1) + b (u-1)^2,   a = 1.8169, b = -0.5587
```

with `L = ln N = (256+shift)*ln2` (gapminer's `logbase`).  `P(a window is a
record) = exp(-E)`; windows-to-success is geometric: mean `exp(E)`, median
`ln2*exp(E)`, 80% budget `2.32*median`, lucky quartile `0.415*median`.  The
microscopic law behind it is the fence rate `dE/dm = e^gamma*omega(u)` with
the Buchstab function omega.

### 10.1 What transfers and what does not

* **e^gamma is already exact in the yield model.**  `q = prod p/(p-1) / ln N`
  (exact product over the cover primes, `yld_init`) is the same Mertens
  factor as the BEACON beta.  No change.
* **The Buchstab omega(u) shape does NOT apply to mono-CRT covers.**  Measured
  with `scripts/cover_fence_rate.py` on `shift450_p90_ext_m30` (128 windows,
  one translate per window, depth 2M, 126,760 surviving positions, 6,667
  primes): observed prime rate 5.260% against Mertens at depth 5.289%
  (obs/exp 0.995); shape test with fitted scale (logL): constant -26123.7,
  Buchstab omega(u) -26163.2 (delta -39.6), inverse Buchstab -26150.5
  (delta -26.9).  A primorial center's survivors are `j = s*q` channels whose
  density follows omega(u); a mono-CRT cover's uncovered offsets are already
  enumerated exactly in `S(a, a+g)`, each with the same Mertens prime
  probability.  No omega weight is needed in `yld_eval`.
* **The sigma(u) surface still matches the yield slope:** `d ln Y/dm`
  measured 0.77-0.88 at m 23.7-33 on shifts 998/1017/1784 against
  `dE/dm` 0.80-0.85 from the shelf fit (not the untruncated
  `e^gamma*omega(u)` = 1.27-1.33 -- the difference is the channel-truncation
  filling of the BEACON paper).  The absolute shelf prior `e^E` is within
  30% of `1/Y` for the plain shift998 covermax file (ratio 0.69-0.79) and
  3-7x more pessimistic than the yield-annealed hunt covers (0.14-0.38),
  which is the value of the yield objective: Y sums over every possible gap
  start in the ~60*lambda scan, while a BEACON window is one centred
  candidate.

### 10.2 `scripts/record_price.py`

Exact price of a target before a run.  It reimplements `covering_hunt_yield`
(for the default scan geometry) so it can price arbitrary thresholds and
exact gap lengths (`E(g) = q^2 * SUM_{a, a+g uncovered} (1-q)^S`, both fences
prime).  Validated against `cover_max --yield-merits` (identical values at
shift 998) and `cover_max --yield-gaps` (identical to 4 digits).

```sh
python3 scripts/record_price.py --cover data/crt/hunt/shift1017_p150_y24_m30.txt \
    --merit 24 --gap 21488,22926 --top 12 --any-record --win-s 4985
```

Quantiles from the per-window rate `r`: `P = 1-exp(-r)`, mean `1/P`, median
`ln(0.5)/ln(1-P)`, 80% `ln(0.2)/ln(1-P)`, lucky quartile `ln(0.75)/ln(1-P)`.

Current table (`data/prime_gap_merits.txt`, 2026-12-18), shipped hunt cover
per shift, dev-3070 walk rates (`any record` = sum of exact gap rates over
all 10,758 winnable lengths in the scan span):

| cover | shift | win/s | any-record rate /win | median | mean |
|---|---:|---:|---:|---:|---:|
| `hunt/shift450_p90_ext_m30` | 450 | 12917 | 9.44e-9 | 1.58 h | 2.28 h |
| `hunt/shift720_p119_y24_m30` | 720 | 4965 | 3.66e-8 | 1.06 h | 1.53 h |
| `hunt/shift1017_p150_y24_m30` | 1017 | 4985 | 1.93e-7 | 12.0 min | 17.3 min |
| `hunt/shift1784_p226_y24_m30` | 1784 | 685 | 4.62e-8 | 6.1 h | 8.8 h |

(win/s: shift450 E clean arms 2026-12-09; 720 K=4096, 1017 K=8192+cap2048;
1784 32M sieve.)  The shift1017 file is the cheapest record at the current
table; 1784 fell because the frontier table is now dense there
(P(record | candidate) 0.585% vs 4.74% at 1017, `winnability_map.py`).

### 10.3 Exact-gap yield objective and the new-cover check

`covering_yield_config.gaps` (2026-12-18) makes the exact-gap rate `E(g)` a
target of the yield SA: `cover_max --yield-gaps g1,g2,...` (with
`--optimize-yield`) and `gen_crt --ctr-yield-gaps ...` evaluate and anneal
`-SUM ln E(g)` (identical to `scripts/record_price.py` to 4 digits; the
`tests/test_crt_runtime` test checks `E(g)` against a brute-force pairwise
sum).

Does a record-targeted new cover pay?  Starting from
`shift1017_p150_y24_m30`, 60-90 s anneals (dev CPU, two seeds) changed the
any-record rate by <0.5%:

| objective | any-record rate | change |
|---|---:|---:|
| baseline `shift1017_p150_y24_m30` | 1.9281e-7 | - |
| `--yield-merits 27,28,29,30` | 1.9363e-7 | +0.4% |
| `--yield-merits 26.5,27.5,28.5,29.5` | 1.9363e-7 | +0.4% |
| `--yield-gaps 24024,23880,23442,23994,24570,23440,23934,23408` | 1.9331e-7 | +0.3% |

The two merit runs converged to the same single prime move (839: 116 -> 667),
i.e. the landscape around this cover is flat.

The shipped cover is on a yield plateau (the targeted exact gaps rose 1-2% and
the total kept its ~0.3-0.4%); no new cover is warranted.  `record_price.py`
is the instrument to re-check when the table or the shift changes.

## 11. Mining-cover yield anneal at shift 998, m40 (2026-12-22)

The fleet was mining the shift-998 m40 cover (`shift998_p128_strong_m40.txt`,
2191 survivors) for a merit-40+ gap. The yield model of §4 was applied to the
mining cover itself (same 128 primes, same `gap_target 34769`, so the 8.08-bit
primorial headroom and the mining file format are unchanged; the residues are
annealed, nothing is extended).

| file | survivors | Y16 | Y20 | Y24 | Y30 | Y35 | Y40 | Y45 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `shift998_p128_strong_m40.txt` (fleet) | 2191 | 3.0618e-4 | 1.6383e-5 | 7.8920e-7 | 6.6908e-9 | 1.0043e-10 | 1.2307e-12 | 1.2479e-14 |
| `shift998_p128_yield_m40.txt` | **2181** | **3.4375e-4** | **1.9094e-5** | **9.4360e-7** | **8.1414e-9** | **1.2418e-10** | **1.5412e-12** | **1.5785e-14** |
| ratio (new / fleet) | −0.46 % | x1.123 | x1.166 | x1.196 | x1.217 | x1.237 | **x1.252** | x1.265 |

`Y_m` = `cover_max --file F --yield-merits m` = expected gaps >= m·lnN per
window over the walker's span `[-4096, 50415)` (`yield-min-merit 24.7` gives
the same span as 40: `gap_target + 18*logbase`). The new file also has fewer
survivors (2181 vs 2191), so win/s should not regress. `bin/test_crt_runtime`
on the new file: **ALL TESTS PASSED** (`survivors=5039`, MATCH).

Command:

```sh
bin/cover_max --file data/crt/m23/shift998_p128_strong_m40.txt \
    --yield-merits 35,40,45 --yield-min-merit 35 --optimize-yield \
    --moves 200000 --seconds 300 --seed 1 \
    --out data/crt/m23/shift998_p128_yield_m40.txt
```

Search evidence: four 300 s runs from strong_m40 (three with `--yield-merits 40`,
one with `35,40,45`) reached Y40 x1.238 / x1.245 / x1.245 / x1.252; warm starts
from the best file (three 360 s runs, seeds 11-13) found no further
improvement (objective unchanged: 81.787427 for 35,40,45; 27.198473 for 40).
The result is a local optimum of the yield annealer for these targets.

Layer: **model prediction** (the model is absolute-calibrated to a few % at
m10-m20 and conservative deeper; at m40 the ratio is not GPU-measured). The
validated-depth rows (m16-m20, +12-17 %) are the trustworthy part of the
comparison. No GPU A/B has been run; the fleet's measured baseline on
`strong_m40` is 337 accepted blocks in 10.56 h at difficulty 23.73
(~31.9 blocks/h, height 2585133 -> 2585472, 2026-12-22 06:00-16:37Z, best
merit 29.9526). The file is staged in `data/crt/m23/` on dev and fleet; the
fleet line was NOT restarted (still the user's call).

### Outcome on the dev box (measured)

The dev RTX 3070 was switched to `shift998_p128_yield_m40.txt` (2 workers,
`--sieve-primes 24000000`, live submission) at 17:04Z on 2026-12-22. At
17:28:46Z — 24 minutes in — it accepted block **2585504**:

* gap **31836**, merit **36.632600882294**, 378 digits, shift 998
  (`startprime` `268419817577765792510278629234433814990296633000908272802870273893521172816883915702496282…362369077600491903563080687723`);
* **3rd highest merit** in the 2,585,858-block Gapcoin chain (only the 2017
  gaps 41.9388 and 36.9292 are above it), the **best since 2017-10-19**, and
  the best of 2026 (previous 35.6252, 2026-09-20);
* a new **first-known-occurrence record at gap length 31836**: the live table
  (`primegaps.cloudygo.com/merits.txt`, fetched 2026-12-23) has 27.1274
  (RobSmith) → **+9.5052 = +35.0 %**;
* `scripts/verify_gap_candidate.py` on the chain row: **PASS** (gap 31836,
  merit 36.632600882294, all 15,917 odd intermediates composite, endpoints
  probable prime, 64 rounds);
* exported in `records_to_submit_01.txt` (generated 2026-12-23 03:51 UTC),
  submitted as `Gapcoin` and verified/published later that morning: `merits.txt`
  reads `31836 36.6326 Gapcoin` (worker `Verified! (0.4s)`).

Run totals on the new file, 17:04Z-04:13Z (11.2 h): 183 accepted, 2 rejected,
2 stale; the 36.6326 block is the run's only merit >= 30. Layer: **exact
facts** above; n=1 says nothing about the predicted +25 % m40 yield gain — it
is consistent with it but is not a measurement of it.

### Fleet vs dev run with the two covers (snapshot 2026-12-23 08:30Z)

Both runs mine shift 998, 128 primes, `gap_target 34769`,
`--sieve-primes 24000000`, `FUSED_GPU=1 GPU_SIEVE=1 MINING_JUMP2=1
MINING_JUMP2_BATCH=4096`, 2 workers per card and the same coinbase; they differ
in the cover and in the hardware.

| | dev | fleet (gap20) |
|---|---:|---:|
| GPU | 1x RTX 3070 8 GB | 2x RTX 3060 12 GB |
| `--threads` | 2 | 4 (2 per card) |
| cover | `shift998_p128_yield_m40.txt` | `shift998_p128_strong_m40.txt` |
| survivors / coverage | 2181 / 93.7270 % | 2191 / 93.6982 % |
| Y(24.26) per window | 7.718e-7 | 6.452e-7 (x1.196) |
| Y(40) per window | 1.541e-12 | 1.231e-12 (x1.252) |
| started (UTC) | 2026-12-22 17:03:40 | 2026-12-22 06:01:55 |
| elapsed to snapshot | 15.44 h | 26.47 h |
| accepted (whole run) | 234 | 596 |
| rejected / stale | 3 / 2 | 6 / 20 |
| accepted/h (whole run) | 15.15 | 22.51 |
| accepted per GPU-h (whole run) | 15.15 | 11.26 |
| mean template merit | 24.26 | 23.83 |
| mean merit accepted | 25.530 | 25.139 |
| best gap / merit | 31836 / 36.6326 | 28914 / 33.2706 |

The whole-run rows are not comparable across the two runs: the network
template merit rose from 23.15 to 24.45 over the 26.5 h and the accepted rate
tracks it.  The fleet in its first 11.03 h (2026-12-22 06:02-17:04Z, template
merit 23.53) accepted 352 blocks = 31.92/h = 15.96 per GPU-h, against 7.90 per
GPU-h during the overlap.  In the common window 17:03:40-08:30Z (15.44 h,
identical difficulty path, mean template merit 24.26):

| | dev (1 GPU, yield) | fleet (2 GPUs, strong) |
|---|---:|---:|
| accepted | 234 | 244 |
| accepted/h | 15.15 [13.33, 17.22] | 15.80 [13.94, 17.91] |
| accepted per GPU-h | 15.15 | 7.90 |
| mean merit / sd | 25.530 / 1.384 | 25.625 / 1.409 |
| max merit | 36.6326 | 33.2706 |
| accepted >= 30 | 2 | 5 |
| mean excess over template +/- se | 1.269 +/- 0.092 | 1.366 +/- 0.088 |

Per GPU the dev run accepted **1.92x** the fleet's rate (Poisson 95 % CI
[1.60, 2.30]).  The yield model attributes x1.197 of that to the cover at the
live threshold (x1.252 at m40): dividing it out leaves a hardware ratio of
1.60 [1.34, 1.92] for one RTX 3070 against one RTX 3060, between the measured
shift-720 2-worker ratio (6613 / 4483 = 1.48, README `--sieve-primes` and
`--threads` rows) and the CUDA-core x clock ratio (5888*1905 / 3584*1897 =
1.65).  Equivalently, model-implied effective windows are ~5586 win/s on the
3070 and ~3486 win/s per 3060 (fleet 6972 total in the overlap).

The merit shape carries no cover signal, as expected: model-expected mean
excess at this threshold is 1.271 (strong) vs 1.278 (yield) per block; the
conditional log-likelihood difference between the two covers on the dev merits
is -0.12 (yield vs strong) and +0.16 on the fleet overlap merits (n=234/244),
i.e. noise.  The covers differ in level, not in shape, and the level difference
is confounded with the GPU here.  Layers: counts, merits and times are exact
(both record logs); the per-window yield and the win/s split are model-based;
the 1.48 hardware ratio is borrowed from shift 720 (different covers).

Consequence (HYPOTHESIS, not yet a controlled measurement): the single RTX
3070 on the yield cover matched the pair of RTX 3060s on the strong cover block
for block over 15.4 h.  The clean test is to run `yield_m40` on one 3060 and
`strong_m40` on the other (or switch the fleet to `yield_m40`) at the same
difficulty; the model predicts about +20 % accepted blocks per GPU-hour.

## 12. Mining-cover yield anneal at shift 506, m40 (2026-12-26)

Requested: a yield-optimized mining cover for shift 506 and merit 40 — the
shift of the A. Garg 2026 record (gap 16094, merit 30.4833 at
`869712604531 * 541#/210 - 7082`, 230 digits): the start has 762 bits, so in
Gapcoin form `start = h256 << shift + adder` it is shift 506 (hash = start >>
506, adder 505 bits).

Geometry: `logbase = 762·ln2 = 528.178`, `logn = 761·ln2 = 527.485`,
`gap_target = ceil(40·logbase) = 21128`, yield span `[-4096, 30636)`, 74
primes (373#, `log2 P = 500.471`, 5.53 bits of headroom; 75 primes would need
509.04 bits and do not fit the mining budget).  No shift-506 cover existed, so
the seeds are the shift-509/507 p74 family retargeted to `shift 506`,
`merit 40.00`, `gap_target 21128`:

| retargeted seed | survivors | Y30 | Y35 | Y40 | Y45 |
|---|---:|---:|---:|---:|---:|
| `shift509_p74_covermax_m38` | 1595 | 8.7687e-10 | 1.0411e-11 | 1.0360e-13 | 8.8942e-16 |
| `shift509_p74_strong_m38` | 1601 | 8.1627e-10 | 9.4480e-12 | 9.1850e-14 | 7.6987e-16 |
| `shift509_p74_lex_m38` | 1604 | 8.2439e-10 | 9.1463e-12 | 8.6097e-14 | 6.9234e-16 |
| `shift507_p74_lex_m36` | 1609 | 1.0114e-09 | 1.0291e-11 | 8.7589e-14 | 6.4942e-16 |
| `shift509_p74_m35` | 1621 | 7.3994e-10 | 7.9958e-12 | 7.1340e-14 | 5.4732e-16 |
| `cover_max --primes 74 --anneal` 60 s from scratch | 1584 | 2.5742e-10 | 3.1832e-12 | 3.9750e-14 | 3.1408e-16 |
| `gen_crt` evolution+anneal (strength 500, 29 s) | 1594 | 2.4779e-10 | 3.0097e-12 | 3.6596e-14 | 3.0447e-16 |

Shipped: `data/crt/m23/shift506_p74_yield_m40.txt` (1597 survivors, coverage
92.4410 %):

| file | survivors | Y16 | Y20 | Y24 | Y30 | Y35 | Y40 | Y45 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `shift506_p74_yield_m40.txt` | **1597** | **1.0097e-04** | **4.0323e-06** | **1.4845e-07** | **8.8495e-10** | **1.0467e-11** | **1.0386e-13** | **8.8953e-16** |
| ratio to the seed | +2 | x1.017 | x1.020 | x1.017 | x1.009 | x1.005 | x1.003 | x1.000 |

`Y_m` = `cover_max --file F --yield-merits m` = expected gaps >= m·logn per
window over the walker's span `[-4096, 30636)`.  Command:

```sh
bin/cover_max --file <shift509_p74_covermax_m38 retargeted to shift 506/m40> \
    --yield-merits 35,40,45 --yield-min-merit 35 --optimize-yield \
    --moves 200000 --seconds 300 --seed 1 \
    --out data/crt/m23/shift506_p74_yield_m40.txt
bin/test_crt_runtime data/crt/m23/shift506_p74_yield_m40.txt   # ALL TESTS PASSED
```

Search evidence: all six 300 s arms from the `covermax_m38` and `strong_m38`
seeds (four `covermax` seeds, one `strong`, one `--yield-merits 40`-only,
29-54 calls each) converged to the identical residue set: from `covermax_m38`
only prime 353 moved (174 -> 51; `strong_m38` additionally 11: 10 -> 5),
survivors 1595 -> 1597, objective `-Σ ln Y` over 35/40/45 = 89.834318
(seed 89.842359; `-ln Y40` 29.895732 from 29.898239).  The other seeds end in
their own, worse optima: `lex_m38` and `m35` 89.942827 (1601 survivors),
`lex_m36` 89.927192 (1598), from-scratch anneal 92.877003 (1589), `gen_crt`
evolution 92.751708 (1607).  Six perturb-and-anneal restarts from the best
cover (2-4 primes re-randomized, 120 s) returned to the same file 5/6 times
(one stuck at 89.937413); slower-cooling arms (`--moves 1000000`, default and
`--t-start 0.05`, and `--moves 400000 --t-start 0.01`) and high-temperature
arms (`--t-start 0.2`, `0.05`) found nothing better.  The yield annealer is
therefore at a local optimum for these targets, and the gain over the best
existing seed is small (+0.25 % at m40): the shift-509 `covermax_m38` residues
were already yield-friendly at this geometry.

Pricing (`scripts/record_price.py --cover data/crt/m23/shift506_p74_yield_m40.txt
--merit 40`, "gaps >= merit 40.000, g >= 21128 adders"): exact yield
9.8661e-14 gaps/window (the logbase-threshold convention; the logn-threshold
Y40 above is 1.0386e-13), mean 1.013e13 windows, median 7.023e12, 80 % budget
1.631e13.  For scale, the shift-998 `yield_m40` cover's Y40 is 1.5412e-12 per
window (x15), and the shift-509 p96 hunt cover's is 9.1680e-13 (x9); those
geometries are different, so this is a per-window comparison only, not per
second.  No GPU walk of the new file has been run; layer: model prediction.

### Fleet outcome on the yield cover (measured 2026-12-29)

The fleet (gap20, 2x RTX 3060 12 GB, `--threads 8 --sieve-primes 24000000`) has
been running `shift998_p128_yield_m40.txt` continuously since 2026-12-24
17:40:20 UTC (PID 3354846, stdout on a tty; the only log is
`gapminer_records.log`).  In 104.1 h to 2026-12-29 01:49 UTC: 2225 accepted
blocks (21.4/h), 48 stale and 6 rejected gaps (highest lost merits 29.97 and
26.17, so nothing high-merit was lost); both GPUs at 100 %, no Xid.

Best gap: **merit 35.7202**, height **2588108**, 2026-12-26 20:54:37 UTC, gap
**31048** — a FIRST_KNOWN_OCCURRENCE record for that length (previous table
value 25.4645; `merits.txt` now `31048 35.7202 Gapcoin`; the explorer shows it
as `REC`, record_status tie at the 4-decimal table precision).  It came 51.2 h
into the run.  Accepted merit counts in the run: >=30 32, >=31 15, >=32 4,
>=33 1, >=34 1, >=35 1, >=36 0; next best 32.5502 (2587405), 32.5129 (2587881),
32.2907 (2587007), 31.9604 (2589351), 31.7097 (2587530).  Whole log (Dec
21-29, 3539 accepted across the shift 511 / 998 strong / 998 yield covers):
only three blocks >= 33 — 35.7202, 33.6677 (Dec 24), 33.2706 (Dec 23).

Why nothing above 35.7 yet is the tail, not a fault.  At the measured rate
(2225 accepted at mean template merit 24.20; `Y(24.20) = 8.1124e-7`/window
implies ~7320 win/s for the pair, v.s. 6972 model-implied in Dec 22): 104.1 h =
2.74e9 windows, so expected vs observed counts are >=30 22.3 / 32, >=31 9.8 /
15, >=32 4.3 / 4, >=33 1.9 / 1, >=34 0.8 / 1, >=35 0.34 / 1, >=36 0.14 / 0 and
>=40 0.004 / 0.  The yield decays x0.42 per merit step, so at 7320 win/s the
mean wait is ~13 d for a gap >= 35, ~30 d >= 36, ~72 d >= 37, ~173 d >= 38,
~421 d >= 39, **~2.8 years >= 40** (fleet alone; ~1.6 years fleet+dev at
~12.9k win/s), ~17 years >= 42.  The 35.7202 find at 51 h was early for its
class.  The dev's 36.6326 (Dec 22, 24 min in) is a bigger outlier: >= 36 is
expected every ~40 days even on the 3070.  Nothing in the fleet run needs
changing; the only lever for a 40+ is hash rate x time.

### Measured deep tail vs the yield model (2026-12-29)

All shift-998 blocks of dev+fleet since the shift-998 runs began (2026-12-22
06:00 -> 2026-12-29 01:50 UTC, 3964 blocks, covers `shift998_p128_strong_m40`
then `shift998_p128_yield_m40`) against the yield model summed over each
block's own difficulty, `sum_i Y(t)/Y(d_i)`:

| merit >= | observed | model expected | obs / exp |
|---:|---:|---:|---:|
| 28 | 224 | 206.7 | 1.08 |
| 29 | 99 | 92.8 | 1.07 |
| 30 | 52 | 41.2 | 1.26 |
| 31 | 26 | 18.2 | 1.43 |
| 32 | 10 | 7.9 | 1.26 |
| 33 | 5 | 3.4 | 1.46 |
| 34 | 3 | 1.5 | 2.04 |
| 35 | 3 | 0.63 | 4.78 |
| 36 | 2 | 0.26 | 7.55 |
| 37 | 0 | 0.11 | 0 |

The measured tail is fatter than the model at the deep end (the model is
calibrated only to m24 and "conservative deeper", §4).  Three events >= 35
against 0.63 expected (Poisson P(>=3) = 2.6 %) and two >= 36 against 0.26
(P(>=2) = 2.9 %): suggestive, not yet a measurement.  The two 36s are dev
machine blocks **2585504 merit 36.6326** (2026-12-22 17:24:56, 20 min after
the dev switched to the yield cover) and **2586381 merit 36.4277**
(2026-12-24 00:34:16); the fleet's 2225 blocks since Dec 24 17:40 top out at
35.7202 (2588108).  Fitting the decay ratio from 30 to 34 gives ~0.49 per
merit against the model's 0.435; carried to m40 that is ~4.2x the model's
Y40 (wait ~243 d for the fleet instead of ~1026 d), but it extrapolates two
to three events.  Watch the >=33..36 counts over the next weeks; at ~50
blocks >= 30 per week a month of data gives ~200 >= 30 events, enough for a
real slope.

### Live-merit annealed cover (2026-12-29)

`data/crt/m23/shift998_p128_y24p5_m40.txt` — the `yield_m40` template re-annealed
at the current live difficulty instead of at m40 (same 128 primes, shift 998,
gap_target 34769, n_candidates 2203):

```
bin/cover_max --file data/crt/m23/shift998_p128_yield_m40.txt \
  --yield-merits 24.5,25 --yield-min-merit 24.5 \
  --optimize-yield --moves 500000 --seconds 45 --seed 7 \
  --out data/crt/m23/shift998_p128_y24p5_m40.txt
bin/test_crt_runtime data/crt/m23/shift998_p128_y24p5_m40.txt   # ALL TESTS PASSED
```

| cover | Y(24.5) | Y(25) | Y(40) |
|---|---:|---:|---:|
| `shift998_p128_yield_m40.txt` | 6.4265e-7 | 4.3680e-7 | 1.5412e-12 |
| `shift998_p128_y24p5_m40.txt` | **8.8235e-7** (x1.373) | **5.9200e-7** (x1.355) | 1.2087e-12 (x0.784) |

The miner-geometry model over the real window (+40 % at m24.48) agrees, and a
GPU A/B at `--merit 18` (4 threads, two 92 s arms each) measured 106.6 vs 72.2
candidate gaps per million windows = **x1.48** (Poisson SE ~15 %, model x1.62).
Window rate is unchanged (6076 vs 6216 win/s, 93.0 vs 94.2 MR tests/window).
Warm starts from the annealed file (seeds 11/21, merits 24,24.5,25) found no
further gain — local optimum for this template.  Combined with `--threads 4`
(+24 % win/s on the 3070, see 2026-12-29 entry in `MEMORY.md`) it is ~x1.74
blocks/h at live difficulty (~23-25 blk/h on dev against 14.3 measured),
trading 22 % of Y40.  The file was synced to the fleet host on 2026-12-29
(md5 aa24418546677782c64f4e5e8b8bf563, `test_crt_runtime` ALL TESTS PASSED
there too); the fleet miner was stopped by SIGTERM on the user's request
2026-12-29 14:38 UTC so the user can start it on the new cover.  Keep
`yield_m40` where the m40 hunt is the objective, use the y24p5 file while
live difficulty stays in the 24-26 band.


### Yield-trimmed miner window (2026-12-29)

The cover's yield mass at live merit sits in starts `[0, ~16k]`; the legacy
miner scans `[base-4096, base+2*needed_gap)` (46,654 adders at m24.5, g=21279)
and owns starts `[-4096, needed_gap)` (21,279 adders).  In any window a
qualifying pair (p, q) satisfies `q <= scan_end - 1`, hence
`p <= scan_end - 1 - g = owned_limit - 1`: the legacy owned range already
contains every pair the scan can prove.  Trimming is therefore purely about
dropping scan adders whose starts carry little yield: `CRT_WINDOW_OWNED=U`
sets `back_limit = 0`, owned starts `[0, U)` and scan `[0, U + needed_gap)`.
**`U` itself — not the chain anchor — bounds the scannable starts**: a gap
starting above `U` has its endpoint beyond `U + g` and is never seen.

Model yields (`bin/cover_max --yield-span`, `shift998_p128_y24p5_m40.txt`,
m24.5, g=21279):

| geometry | owned starts | scan adders | Y (m24.5) | vs legacy |
|---|---|---:|---:|---:|
| legacy | [-4096, 21279) | 46,654 | 8.801e-7 | 1.000 |
| U=4000 | [0, 4000) | 25,279 | **1.147e-7** | 0.130 |
| U=8000 | [0, 8000) | 29,279 | 3.955e-7 | 0.449 |
| U=12000 | [0, 12000) | 33,279 | 7.154e-7 | 0.813 |
| U=14000 | [0, 14000) | 35,279 | 7.982e-7 | 0.907 |
| U=16000 | [0, 16000) | 37,279 | **8.376e-7** | 0.952 |
| U=18000 | [0, 18000) | 39,279 | 8.497e-7 | 0.965 |
| U=20000 | [0, 20000) | 41,279 | 8.570e-7 | 0.974 |

**The first attempt (U=4000) was wrong and broke the fleet.**  It kept 87 % of
the scan but lost 87 % of the yield; the "dynamic owned range" change that
accompanied it (owned_limit = offset of the chain's last anchor) could not add
yield because gaps starting above U have endpoints beyond `U + g` (outside the
candidate list) — and it was in fact a no-op for the emitted set (see above),
so it has been reverted.  Evidence: fleet ran U=4000 at 11.4k win/s for ~10
min (6.7M windows, expected ~0.8 candidates at 1.147e-7; none seen, vs ~6
expected at legacy yield) before being stopped; the legacy-geometry restart
produced 6 accepted blocks in ~3 min.

**Correct setting: `CRT_WINDOW_OWNED=16000`.**

* Dev 3070, `--threads 4 --sieve-primes 16000000 --merit 24.5`, 62 s arms
  (interleaved): legacy 6,074/6,180 win/s at 96.3 tests/window -> U=16000
  **8,627 win/s at 65.3 tests/window (+41 %)**; U=18000 8,476 at 66.6 tests;
  U=20000 7,649 at 75.3 tests (3rd chain probe starts once
  `U >= needed_gap - p0`).  Model yield ratio 8.376/8.801 = x0.952 ->
  **~+34 % blocks/h** at U=16000.
* Fleet (2x 3060, `--threads 8`, 16M, live merit 24.48): legacy 7,724-7,870
  win/s at 96.7 tests/window -> **U=16000 10,563-11,160 win/s at 63.3-63.4
  tests/window (+40 % win/s)**.  First 8 live minutes: 6 candidates, 6/6
  accepted as blocks (no rejects), 1.13/Mwin (n=6; the model says 0.838/Mwin
  and historically underpredicts the measured rate by ~1.2x -> ~35-40
  blocks/h expected for the pair vs ~23-24 before).
* Chain parity `MINING_JUMP2_VERIFY=1`: `bad_windows=0 bad_pairs=0` on dev at
  merit 20 for legacy, U=16000 and U=18000 (2048-window flights); a merit-18
  yield A/B (legacy 22 cand / 358k windows = 6.1e-5, U=16000 29 / 386k =
  7.5e-5; model ratio 1.01) confirms the chain realizes the full-scan yield
  of the trimmed window.
* Chain knob re-sweeps under trim (dev, 65 s): threads 4 best (3 -8 %, 5
  -29 %), sieve 16M = 20M (12M -14 %, 24M -9 %, 32M -12 %), chunk 8/10/12
  within noise, kernel band rule best (sos -7 %, cgbn -14 %), K=4096 blocked
  by VRAM (planner halves 4096 -> 2048 at cap 1200), GPU extract/mark/resid
  split unchanged (MR 79 % of kernel time).
* Annealing y24p5 on the trim span `[0, 37726)` (= starts `< 16447` at m24.5)
  found no further yield: the file is already a local optimum there.
* `tools/cover_max.c` gained `--yield-span LO,HI` for span-custom yield
  evals/anneals.

Failed variants (removed): widening the tail windows' slices (tests +30-60 %,
no win/s gain) and a slice-growth ceiling (tests +10-30 %, gather buffer
overflow); see CLOSED_FINGERPRINTS.


## 13. Mining-cover yield anneals at shifts 512 / 720 / 730 / 1017, m40 (2026-12-29)

Requested: new yield-optimized m40 mining covers for shifts 512, 720, 730
and 1017.  Geometry for each: `logbase = (256+shift)·ln2`,
`gap_target = ceil(40·logbase)`, primes = the largest cover that fits the
mining budget (`log2 P <= shift`) while keeping the CRT row-walk efficient
(see the headroom finding below).  Yield targets follow §11/§12:
`--yield-merits 35,40,45 --yield-min-merit 35`, then a 40-only polish
(`--yield-merits 40 --yield-min-merit 40`).

### Shipped files

| file | shift | primes | log2 P | headroom (bits) | gap_target | survivors | coverage | md5 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `data/crt/m23/shift512_p74_yield_m40.txt` | 512 | 74 | 500.471 | 11.53 | 21294 | 1618 | 92.4013 % | `f38f469b325df5b8e50bcd6e93e3d669` |
| `data/crt/m23/shift720_p98_yield_m40.txt` | 720 | 98 | 711.628 | 8.37 | 27061 | 1864 | 93.1116 % | `e474ff5550101526bd497fd4d4ef7700` |
| `data/crt/m23/shift730_p99_yield_m40.txt` | 730 | 99 | 720.659 | 9.34 | 27338 | 1870 | 93.1595 % | `66629e096302349ea0769896640f6c54` |
| `data/crt/m23/shift1017_p130_yield_m40.txt` | 1017 | 130 | 1008.947 | 8.05 | 35296 | 2216 | 93.7215 % | `7928d2edbbb286f4483dc3648040f7f1` |

`coverage = 1 - n_candidates/(gap_target-1)`.  `test_crt_runtime <file>`:
**ALL TESTS PASSED** for all four (template survivors == yield model).

### Yield result vs the best retargeted seed

`Y_m` = `bin/cover_max --file F --yield-merits m` (walker span of the m40
file: `[-4096, gap_target + 18·logbase)`), evaluated over 16/20/24/30/35/40/45.

| shift (file) | survivors | Y16 | Y20 | Y24 | Y30 | Y35 | Y40 | Y45 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 p74 | 1618 | 9.6670e-05 | 3.8123e-06 | 1.4000e-07 | 8.2642e-10 | 9.3953e-12 | **8.8087e-14** | 7.2979e-16 |
| ratio to seed (p74_lex_m30 retargeted) | -8 | x0.757 | x0.746 | x0.779 | x0.890 | x1.037 | **x1.195** | x1.395 |
| 720 p98 | 1864 | 1.9047e-04 | 9.0471e-06 | 3.9173e-07 | 2.8341e-09 | 3.7724e-11 | **4.1426e-13** | 3.8802e-15 |
| ratio to seed (p98_lex_m45 retargeted) | +4 | x1.117 | x1.150 | x1.173 | x1.172 | x1.160 | **x1.143** | x1.141 |
| 730 p99 | 1870 | 1.9357e-04 | 9.3047e-06 | 4.0420e-07 | 2.9446e-09 | 3.9406e-11 | **4.3232e-13** | 4.0013e-15 |
| ratio to seed (p98_lex_m45 retargeted, extended to 99) | +2 | x1.004 | x1.009 | x1.012 | x1.021 | x1.032 | **x1.036** | x1.038 |
| 1017 p130 | 2216 | 3.1964e-04 | 1.7127e-05 | 8.2601e-07 | 6.4648e-09 | 8.7431e-11 | **9.5766e-13** | 8.9146e-15 |
| ratio to seed (p130_lex_m30 retargeted) | -16 | x1.002 | x1.015 | x1.037 | x1.105 | x1.198 | **x1.304** | x1.395 |

The m40 anneal trades low-merit yield for the target (e.g. 512: Y16 x0.76,
Y40 x1.20, Y45 x1.40) — same shape as §11; use the m30 covers when the
objective is the live 24.5 difficulty, these when it is merit 40.

### Row-walk headroom decides prime count (found by the dev tests)

The CRT row walk batches `floor(2^shift/P)` translates of the cover per
header nonce (`CRT_ROWS_BATCH` default 64, `GPU_SIEVE_BATCH` 1024 windows).
A cover using the maximum prime count can fill nearly all of `2^shift` and
collapse the row/batch size:

| shift | cover | headroom | dev GPU sieve batch | dev win/s (m24.5) | Y40 | Y40 x win/s |
|---|---|---:|---:|---:|---:|---:|
| 512 | `p74_yield_m40` (shipped) | 11.53 bits | 64.00 win/batch | **14,900-15,225** | 8.8087e-14 | **1.33e-9** |
| 512 | `p75_yield_m40` (rejected; 2.96 bits -> ~7 rows) | 2.96 bits | 6.80 win/batch | 10,986-11,472 | 1.0908e-13 | 1.22e-9 |
| 730 | `p99_yield_m40` (shipped) | 9.34 bits | 64.00 win/batch | **13,042-13,107** | 4.3232e-13 | **5.66e-9** |
| 730 | `p100_yield_m40` (rejected; 0.26 bits -> 1.2 rows) | 0.26 bits | 1.00 win/batch | 4,618-4,666 | 4.6982e-13 | 2.17e-9 |

At shift 512 the 75-prime cover has 24 % higher Y40 but is 29 % slower
(6.8 windows/batch vs 64); at shift 730 the 100-prime cover has 8 % higher
Y40 but is 2.8x slower (1.0 windows/batch vs 64).  The shipped choices
maximize Y40 x win/s: p74 at 512 (+9 % vs p75 at m40, +26 % at live m24.5)
and p99 at 730 (x2.61 vs p100).  Lesson: keep at least ~8 bits of primorial
headroom on a mining cover (`2^headroom >> CRT_ROWS_BATCH`); existing
shift720 p98 (8.37) and shift1017 p130 (8.05) already do.  From-scratch
`gen_crt --ctr-anneal` seeds at 730 were ~3x worse than the retargeted 720
seeds (Y40 1.39e-13 p100 / 1.35e-13 p99) and were discarded.

### Commands and search evidence

Seed files are the existing covers for each shift retargeted to
`merit 40.00 / gap_target` (header rewrite + recomputed `n_candidates`);
730's seed is `shift720_p98_lex_m45` retargeted and extended with
`cover_max --file <seed> --extend-to 99 --seconds 1`.

```sh
bin/cover_max --file <retargeted seed> \
    --yield-merits 35,40,45 --yield-min-merit 35 --optimize-yield \
    --moves 200000 --seconds 300 --seed 1 --out <a>
bin/cover_max --file <a> \
    --yield-merits 40 --yield-min-merit 40 --optimize-yield \
    --moves 200000 --seconds 300 --seed 21 --out <final>
bin/test_crt_runtime <final>   # ALL TESTS PASSED
```

* 512 p74: the 35/40/45 run (43 calls) and the 40-only run (87 calls) from
  the seed converged to the identical residue set (`-ΣlnY(35,40,45)` =
  90.305035, `-lnY40` = 30.060452); a 40-only warm restart (101 calls) found
  no improvement.
* 720 p98: 35/40/45 run (39 calls) -> 85.745343; 40-only run (80 calls)
  -> -lnY40 = 28.512279 (Y40 4.1426e-13); 35/40/45 warm restart (40 calls) unchanged;
  second seed `p98_lex_m40` ended at 85.849930 (worse).
* 730 p99: 35/40/45 run (41 calls) -> 85.578859; both the 40-only run (73
  calls) and a warm restart (36 calls) produced the same file; p100 annealed
  to 85.3304 but lost on Y40 x win/s (table above).
* 1017 p130: 35/40/45 run (33 calls) -> 83.185536; warm restart (34 calls) and
  40-only run (66 calls) found no improvement; second seed `covermax_m30`
  ended at 83.434524 (worse).

### Dev tests (RTX 3070, `--threads 4 --sieve-primes 11000000`, `CRT_WINDOW_OWNED=16000`, dry-run)

`--merit 24.5`, 35 s arms (one 30 s ROLLING STATS block):

| cover | win/s | GPU MR tests/window | GPU sieve batch | GPU MR acc/wall |
|---|---:|---:|---:|---:|
| shift512 p74 | 15,225 | 64.7 | 64.00 | 1.63 |
| shift720 p98 | 12,644 | 62.7 | 64.00 | 2.04 |
| shift730 p99 | 13,042 | 60.8 | 64.00 | 2.14 |
| shift1017 p130 | 8,011 | 66.4 | 64.00 | 2.67 |

No warnings; one live-threshold candidate appeared during the 512 arm
(`cand=1`).  Empirical yield check at `--merit 18`, 65 s arms, against the
model on the miner's trimmed span (`cover_max --yield-span 0,16000+g18`):

| cover | candidates / windows | measured /win | model /win | ratio |
|---|---:|---:|---:|---:|
| shift512 p74 | 15 / 892,544 | 1.681e-05 | 1.660e-05 | 1.01 |
| shift720 p98 | 20 / 630,614 | 3.172e-05 | 3.850e-05 | 0.82 |
| shift730 p99 | 29 / 612,288 | 4.736e-05 | 3.914e-05 | 1.21 |
| shift1017 p130 | 27 / 391,168 | 6.902e-05 | 6.373e-05 | 1.08 |

(Poisson SE on n=15-29 is ~±20 %; all consistent with the model.)
`MINING_JUMP2_VERIFY=1` at `--merit 18`: 0 mismatches for all four covers
(`bad_windows=0 bad_pairs=0`, 14-24 verify lines each).  One 1017 merit-18
arm hit a transient startup VRAM OOM with 4 workers on the 8 GB dev card
("gpu_sieve: offsets alloc: out of memory", worker fell back to CPU); the
rerun was clean — a dev-VRAM capacity race, not cover-related
(`test_crt_runtime` and all other arms were clean).

Merit 40 itself is not measurable empirically (Y40 8.8e-14 .. 9.6e-13 per
window -> mean wait ~1e12-1e13 windows); layer: **model prediction** for
Y40, **measured** for win/s, parity and the merit-18 yield calibration.
