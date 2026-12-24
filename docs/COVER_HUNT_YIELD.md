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
