# Fleet miner record logs — the best run, and the HL 4-parameter comparison

**Scope.** Every record log the fleet host (`gap20`, `/home/deki/git/Gap_miner_v2`)
has produced, pulled verbatim to `data/fleet_miner_logs/` on 2026-12-06:
13 record logs plus the miner's stdout, 43 MB in total, **29,169 candidates**
between 2026-09-19T08:54Z and 2026-12-06T19:01Z.

**Tools.** `scripts/records_report.py` (one file at a time, 8-panel plot) and
`scripts/fleet_runs_compare.py` (new: the same comparison across runs, grouped
by CRT shift). The reference throughout is `scripts/hl_natural.py`, i.e. the
Hardy–Littlewood expansion with **four parameters**

    E(L, m) = c1(g)/L + c2(g)/L^2 + c3(g)/L^3 + c4(g)/L^4,    g = m*L

with `c1`, `c2` exact from the distributed coefficient database up to
`g = 90090`, `c3` a power law fitted to its sampled rows above that, and `c4`
fitted to the forum tables. `sigma_nat = 1/(dE/dm)` is what an *ideal* HL sieve
with no cover would produce; the miner's own tail scale `sigma_eff` is measured
from the log.

---

## 0. TL;DR

| | |
|---|---|
| **Best run** | `gapminer_records.old11` — shift **738**, 2026-10-19 17:12 → 10-28 13:02 (8.8 d), 5,463 candidates, 25.79/h |
| **Best block** | **merit 34.5103**, gap **23,758**, 299 digits, height **2555397**, 2026-10-23 — the fleet's best ever, and **the best known merit for gap length 23,758** (previous 26.7901, 2021) |
| **Its tail** | `sigma_eff = 1.219` vs HL `sigma_nat = 0.993` — a **1.23× fatter** tail: **2.60×** HL counted at `m0+5` (merit 28.74), **2.56×** at merit 29.83 |
| **Was the record luck?** | No. The median best of 5,463 draws at `sigma_eff` is **34.68** (5–95 %: 32.89–37.85); at HL's σ it is **32.65**. The block landed **on** the run's own median |
| **Cover shapes** | shift **720** σ_eff **1.227** (N=11,890) and **738** **1.219** (N=5,463) both beat shift **509** **1.171** (N=11,261) — by **3.6 σ** |
| **Records** | 32 above-table candidates in the logs, **29 on chain**; 3 lost (1 stale, 2 rejected) |
| **Toward merit 41.94** | at the measured tail ≈ **13.5 years**; at HL's σ ≈ **403 years**; at σ=1.40 ≈ **2.0 y**. **+0.1 in σ ≈ ×3 compute** |

---

## 1. What was collected

| file | candidates | from | to | hours |
|---|---:|---|---|---:|
| `gapminer_records.old1` | 127 | 2026-09-19 08:54 | 2026-09-19 17:52 | 9.0 |
| `gapminer_records.old2` | 225 | 2026-09-21 14:33 | 2026-09-22 15:53 | 25.3 |
| `gapminer_records.old3` | 183 | 2026-09-22 17:37 | 2026-09-23 14:34 | 21.0 |
| `gapminer_records.old4` | 643 | 2026-09-23 16:22 | 2026-09-25 15:43 | 47.3 |
| `gapminer_records.old5` | 20 | 2026-09-25 16:04 | 2026-09-25 17:11 | 1.1 |
| `gapminer_records.old6` | 6,837 | 2026-09-25 17:46 | 2026-10-07 13:17 | 283.5 |
| `gapminer_records.old7` | 1,601 | 2026-10-07 13:58 | 2026-10-10 04:27 | 62.5 |
| `gapminer_records.old8` | 5,043 | 2026-10-10 04:50 | 2026-10-18 15:42 | 202.9 |
| `gapminer_records.old9` | 607 | 2026-10-18 15:55 | 2026-10-19 15:55 | 24.0 |
| `gapminer_records.old11` | 5,463 | 2026-10-19 17:12 | 2026-10-28 13:02 | 211.8 |
| `gapminer_records.old12` | 4,410 | 2026-11-07 16:19 | 2026-11-14 10:50 | 162.5 |
| `gapminer_records.old13` | 2,930 | 2026-11-30 16:00 | 2026-12-04 16:56 | 96.9 |
| `gapminer_records.log` | 1,080 | 2026-12-04 17:35 | 2026-12-06 19:01 | 49.4 |
| `gapminer_fleet.log` | — (stdout, no timestamps) | 2026-09-25 | | |

**Coverage is 63.6 % of the 78.4-day envelope, not continuous.** Two large holes
have no log at all: **2026-10-28 13:02 → 11-07 16:19 (243 h)** and
**2026-11-14 10:50 → 11-30 16:00 (389 h)**. Rotation gaps are otherwise under
2 h, except `gapminer_records.old10`, which does not exist on the host (it would
cover the 1.3 h between `.old9` and `.old11`). Any fleet-wide total from these
logs is therefore a **lower bound**, not a census.

`gapminer_fleet.log` is the miner's stdout (`[Worker N] …`), not a record log;
it is kept for provenance only.

---

## 2. Every run at a glance

Conditional on each file's own logged template target `m0` (the censoring
boundary — the miner only reports candidates above the network difficulty, which
drifts). `x@+5` is `observed / HL-expected` for candidates at least 5 merit
above that run's own `m0`; a dash means the HL expectation there is under 5
candidates, where the ratio is not informative.

| run | shift | N | h | rate/h | L | m0 | max merit | σ_eff | σ_nat | x@+5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `.old11` | 738 | 5,463 | 211.8 | 25.79 | 688.7 | 23.7395 | **34.5103** | **1.219** | 0.992 | 2.60 |
| `.old12` | 720 | 4,410 | 162.5 | 27.14 | 676.2 | 24.3318 | 34.4061 | 1.192 | 0.993 | 2.44 |
| `.old6` | 720 | 6,837 | 283.5 | 24.11 | 676.2 | 24.0524 | 34.0274 | 1.256 | 0.991 | 2.85 |
| `.old13` | 509 | 2,930 | 96.9 | 30.23 | 530.0 | 23.4385 | 32.7428 | 1.182 | 0.987 | 2.66 |
| `.old9` | 509 | 607 | 24.0 | 25.29 | 529.9 | 23.3904 | 31.9222 | 1.151 | 0.987 | – |
| `.old7` | 509 | 1,601 | 62.5 | 25.62 | 529.9 | 23.4856 | 31.8421 | 1.205 | 0.990 | 2.47 |
| `.old8` | 509 | 5,043 | 202.9 | 24.86 | 529.9 | 23.5719 | 31.7809 | 1.161 | 0.990 | 2.14 |
| `.old4` | 720 | 643 | 47.3 | 13.58 | 676.2 | 24.5850 | 30.9220 | 1.156 | 0.992 | – |
| `records.log` | 509 | 1,080 | 49.4 | 21.85 | 530.0 | 23.3093 | 30.9178 | 1.151 | 0.990 | 1.62 |

Excluded from the tail comparison (`--min-n 300`): `.old1` (127 candidates, KS
D=0.38 — the mixed start of the deployment), `.old2` (225), `.old3` (183),
`.old5` (20). They are too short to fit a tail, but they are not empty
measurements: **`.old3` reached 33.2128 from only 183 candidates in 21 h**
(height 2537578, 2026-09-23, now the table entry for gap 17,560) — the best
per-candidate outcome of the whole deployment.

Note the two size classes: **L ≈ 530** (765-bit candidates, ~231 digits) and
**L ≈ 688** (994-bit, ~299 digits). `sigma_nat` is essentially the same in both
(0.987–0.993), so the natural reference does not favour either.

---

## 3. The best run: shift 738, 2026-10-19 → 10-28

`scripts/records_report.py data/fleet_miner_logs/gapminer_records.old11 --plot`

![records_report on the best run, 8 panels](../data/fleet_reports/best_run_shift738.png)

* **8.8 days, 5,463 candidates, 25.79/h** (95 % CI 25.11–26.48, exact Poisson).
  The rate is flat across the run (panel 2) — no outage.
* **Work source:** 5,375 accepted (98.4 %), 34 rejected (0.6 %), 54 stale (1.0 %).
* **Size:** `L = 688.7` mean = **994-bit candidates ≈ 299 digits**.
* **Tail:** `sigma_eff = 1.219` (mean-excess) and `1.219` from the quartiles —
  the two estimators agree, so this is not an artefact of the fit.
* **Shape:** KS `D = 0.009` against a single exponential at `n = 4788` (95 %
  bound 0.020) — **the tail is exponential**, which is what makes a single
  `sigma` the right summary.
* **`sigma_eff / sigma_nat = 1.23`** — the cover produces a tail 23 % fatter
  than the HL natural law at the same size.

### The block

| | |
|---|---|
| merit | **34.5103** |
| gap | **23,758** |
| digits | 299 |
| discovered | 2026-10-23T03:00:04Z, **81.8 h** into the run (day 3.4 of 8.8) |
| on chain | height **2555397**, 2026-10-23 02:58:43, payout `5120b33c…` (fleet) |
| previous best for gap 23,758 | 26.7901 — height 1424139, 2021-05-05, 386 digits |
| improvement at that gap length | **+7.7202 merit** |

Independently re-verified from the logged start (not from the chain):

```
scripts/verify_gap_candidate.py 23758 34.5103 <start>
  actual_gap=23758  computed_merit=34.510269621410
  prev_probable_prime=1  next_probable_prime=1
  odd_intermediates_tested=11878
  PASS: strict consecutive-prime gap candidate is valid.
```

### What the run lost

One candidate **above** the record table was thrown away as **stale**:

| gap | merit | table | delta | when | outcome |
|---:|---:|---:|---:|---|---|
| 19,966 | **28.9824** | 28.5814 | **+0.4010** | 2026-10-26T10:51:37Z (161.7 h in) | `status=stale` → never submitted |

It re-verifies as a valid consecutive-prime gap (`PASS`, 300 digits, 9,982 odd
intermediates composite). It is **not** on the chain — the pool's template
rotated between discovery and submission. So the run's real yield was two
above-table candidates, of which one reached the chain.

---

## 4. Against the HL 4-parameter law

`scripts/fleet_runs_compare.py data/fleet_miner_logs --out …/hl_4param_compare.png`

![HL 4-param comparison, 4 panels](../data/fleet_reports/hl_4param_compare.png)

**Panel A — the best run's conditional survival.** Above `m0 = 23.7395` the
observed curve leaves the HL dotted line and stays above it, with Poisson bars
that do not close the gap past merit 28:

| threshold | observed | HL expected | ratio |
|---|---:|---:|---:|
| 24.9585 | 1,798 | 1,396.4 | 1.29 |
| 26.1774 | 626 | 408.0 | 1.53 |
| 27.3964 | 240 | 119.3 | **2.01** |
| 28.6153 | 89 | 34.9 | **2.55** |
| 29.8343 | 26 | 10.2 | **2.56** |

**Panel B — every cover shape, pooled.** Shift 509 (N=11,261) reaches ×2.19 at
`m0+5`; shift 720 (N=11,890) reaches ×2.66 and ×3.82 at `m0+7`; shift 738
(N=5,463) reaches ×2.60. All three are above 1 by far more than the Poisson
noise, and the ordering is consistent with depth.

**Panel C — the tail scale itself.**

| shift | files | N | σ_eff | σ_nat | σ_eff/σ_nat |
|---|---:|---:|---:|---:|---:|
| 509 | 5 | 11,261 | 1.171 | 0.990 | ×1.18 |
| 720 | 3 | 11,890 | **1.227** | 0.991 | ×1.24 |
| 738 | 1 | 5,463 | 1.219 | 0.993 | ×1.23 |

The 720-vs-509 gap is `0.056 ± 0.016` → **3.6 σ**, not a fluctuation. The two
994-bit cover shapes are statistically indistinguishable from each other and
both are fatter-tailed than the 765-bit shift 509.

**Panel D — was the record luck?** For `k` candidates drawn above `m0`, the
median of the maximum is where `S(m) = 1 - 0.5^(1/k)`. At `k = 5,463`:

| assumed tail | median best | 5 % | 95 % |
|---|---:|---:|---:|
| HL natural (σ = 0.993) | 32.65 | 31.20 | 35.23 |
| this run (σ = 1.219) | **34.68** | 32.89 | 37.85 |
| observed | **34.5103** | | |

The block is **at the median of the run's own tail**, and 1.9 merit above what
HL alone would predict. In other words: the cover did the work, not luck. At
HL's tail, expecting this block needs ≈**35,600** candidates — 6.5× this run,
i.e. ~58 days at its own rate — rather than the 5,463 it took.

---

## 5. Records recovered from the logs

Taking, per gap length, the best candidate in all 13 record logs and comparing it with
`data/prime_gap_merits.txt` (129,041 rows, fleet copy dated 2026-12-02):
**32 candidates beat the table**, and **29 of them are on chain**.

| run | above table | on chain |
|---|---:|---:|
| `.old13` (shift 509, Dec) | 22 | 22 |
| `records.log` (shift 509, live) | 7 | 7 |
| `.old12` (shift 720, Nov) | 2 | 0 (both `rejected`) |
| `.old11` (shift 738, Oct) | 1 | 0 (one `stale`) |

The four largest, all on chain under the fleet payout script:

| gap | merit | table before | delta | height | date | digits |
|---:|---:|---:|---:|---:|---|---:|
| 15,836 | 29.8918 | 26.5922 | **+3.2996** | 2576098 | 2026-12-02 | 231 |
| 17,346 | 32.7428 | 30.5822 | **+2.1606** | 2576877 | 2026-12-03 | 231 |
| 15,142 | 28.5732 | 27.3608 | **+1.2124** | 2576466 | 2026-12-02 | 231 |
| 16,302 | 30.7489 | 29.6700 | **+1.0789** | 2578173 | 2026-12-06 | 231 |

**Why the December 509 run beats the October 738 run on this metric while
losing on absolute merit.** The two tails are exponential with `σ` within 4 %
(1.171 vs 1.219), so the difference is not tail *shape* — it is the arithmetic
of `merit = gap / ln x`. For a *fixed* gap length a smaller `x` gives a
higher merit: gap 15,836 at 231 digits scores 29.89, while the same gap at 299
digits scores 23.10 — below the 26.59 the table already holds. Beating the
table for a given gap length is therefore cheapest at small `D`, which is why
the 509 configuration collected 22 of them in four days.

The *absolute* merit is a different quantity: it is set by the largest gap a
cover can produce, not by `D`. The 994-bit cover reached gaps of 23,758
(23758 / 688.7 = **34.51**) while the 765-bit cover tops out near 17,300
(17346 / 530.0 = **32.74**) — hence the 738 run holds the fleet's best merit
even though it beats the table only once. The two configurations are
complementary, not competing: large covers chase the absolute record, small
`D` chases table entries.

---

## 6. What it means for merit 41.94

The fleet's current all-time best is 34.5103; the chain record is **41.9388**
(2017, unbroken for nine years). With the best run's measured numbers
(25.79 candidates/h, `m0 = 23.7395`), the mean time to see one candidate above
41.9388 is `exp(18.1993/σ)/25.79` hours:

| σ | mean time to merit 41.94 |
|---:|---:|
| 0.993 (HL, no cover) | 403 years |
| **1.219 (best run, measured)** | **13.5 years** |
| 1.30 | 5.3 years |
| 1.40 | 2.0 years |
| 1.60 | 4.7 months |

Each **+0.1 in σ is worth ≈ ×3 compute** at this operating point (1.219→1.319
divides the time by 3.1). The cover therefore buys ~30× over nature, and a
further 0.2 in σ would buy another ~7× — which is a cheaper lever than 7× the
GPUs, and the one the 720/738 measurements already show is reachable
(1.227 vs 1.171 at 765 bits).

These are single-run extrapolations of an exponential tail; the 34.51 block
itself shows the tail does extend that far, but nothing here rules out a
cut-off above it. Read them as a ranking of levers, not as a schedule.

---

## 7. Reproduce

```sh
# pull the logs (read-only copy from the fleet host)
mkdir -p data/fleet_miner_logs
rsync -a gap20:/home/deki/git/Gap_miner_v2/gapminer_records* \
         gap20:/home/deki/git/Gap_miner_v2/gapminer_fleet.log data/fleet_miner_logs/

# one run, text + 8-panel plot
scripts/records_report.py data/fleet_miner_logs/gapminer_records.old11 \
        --plot data/fleet_reports/best_run_shift738.png

# all runs: text table per run and pooled per shift + 4-panel HL comparison
scripts/fleet_runs_compare.py data/fleet_miner_logs \
        --out data/fleet_reports/hl_4param_compare.png

# verify a record candidate from its logged start
scripts/verify_gap_candidate.py 23758 34.5103 <start>
```

The logs themselves are gitignored (`gapminer_records.log*`); the two PNGs and
the text report in `data/fleet_reports/` are the artifacts worth keeping.
