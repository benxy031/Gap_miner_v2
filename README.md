# GapMiner V2 — Gapcoin Prime-Gap Miner

GapMiner V2 mines Gapcoin blocks by searching for **prime gaps**. Gapcoin's
proof-of-work is: find two consecutive primes `p1 < p2` whose gap

```
merit = (p2 - p1) / ln(p1)
```

meets the live network difficulty, then submit that gap as the block.

## How it works

Every candidate window runs the same four-stage pipeline:

```
sieve → probable-prime filter → gap/merit filter → BPSW verify → submit
```

1. **Sieve** — a segmented sieve removes numbers with small prime factors
   (64-bit bitmap, AVX2-marking/extraction on x86-64).
2. **Probable-prime filter** — the CPU Euler test by default, or — with
   `--enable-gpu-fermat` — a CUDA base-2 Miller-Rabin test that *replaces* it.
   Real primes pass, but a composite pseudoprime can split a gap before
   endpoint verification and cause it to be missed.
3. **Gap/merit filter** — among probable primes, find consecutive pairs whose
   gap merit clears the **template's own `nDifficulty`** (the Q48 value the node
   will check the submitted header against; `--merit` overrides it, and in pool
   mode the pool's share target takes its place). This is a *prefilter*: it sets
   the scan window, and every candidate that reaches the submit stage is then
   re-checked with Gapcoin's exact arithmetic before an RPC is spent — see
   "Q48 submit gate" below.
4. **BPSW verify** — only gaps above the threshold get the full Baillie–PSW
   check. By default the result is logged (`dry-run`); `--enable-submission`
   submits it as a real `submitblock` RPC call.

### Q48 submit gate and certified interval rejection

Gapcoin's proof of work is **not** "merit ≥ difficulty": the node accepts a gap
when its own Q48 fixed-point difficulty `merit + rand(start,end) % m2` is at
least the header's `nDifficulty` (`PoW::valid()`), and `rand()` can lift a gap
whose merit is *below* the target by up to `m2 = 2/ln(start)` (≈0.002-0.01
merit). Two consequences are handled explicitly:

- **Threshold source.** `nDifficulty` belongs to the *template* being mined,
  while `getmininginfo`'s `difficulty` describes the **tip**. When a template
  raises the target, mining on the tip's lower value admits extra candidates
  that fail the submit gate; when it lowers the target, the tip's higher value
  can cause qualifying gaps to be missed. The default threshold tracks the
  template (`[Main] Active merit threshold … from template nDifficulty`) and falls back to
  `getmininginfo` only before the first template is materialized.
- **Exact gate.** Every gap reaching the submit stage carries the difficulty the
  **worker** computed from its two endpoints (log line: `node_diff=…`), and
  `main` compares it against the `nDifficulty` inside the very 80-byte header it
  is about to submit. A gap that fails is dropped locally and counted as
  `below_target` instead of costing a `submitblock` (record log:
  `status=below-target`). Both sides fail open: an unknown target or an
  uncomputed difficulty submits as before.

The same arithmetic is used to **certify** skips: a span that provably cannot
reach the target (every gap inside it is shorter than the span itself, and even
`rand()` cannot lift it) is rejected without examining the covered region, with
any doubt falling back to examination. Emitted as `Q48 certificate: N covered
regions proven below target` in STATS. New `below_target=` field next to
`asm_fail=` in the submit line.

The port is bit-exact against the node's own implementation and is verified by
`tests/test_pow_q48.c` against committed vectors generated from Gapcoin's
`src/PoWCore/PoWUtils.cpp` (`scripts/gen_pow_q48_vectors.sh`, oracle in
`tools/pow_q48_oracle.cpp`). See `docs/GAPCOIN_Q48.md`.

### Phase-0 exhaustive scanner

The separate Phase-0 scanner is documented in [README_PHASE0.md](README_PHASE0.md).
The GPU scanner defaults to `--sieve-limit 10000000` with `--gpu-sieve` and
`30000` with `--cpu-sieve`; the standalone CPU scanner defaults to
`100000000`. Bounds are inclusive. Startup reports the count of odd primes
through that bound; the GPU scanner also counts primes above 13 after its 3..13
wheel. For example, at the GPU-sieve default those counts are 664,578 and
664,573:

```bash
./bin/phase0_scan_gpu --sieve-limit 10000000 --start 200000000000000000000 \
  --length 10000000000
```

In walk mode that table is not used; the startup line says so.
`--walk-primes` controls the separate walk sieve and defaults to `150000`.
The walk engine automatically selects a specialized base-2 test for
`2^67 <= n < 2^68` and a four-limb test for `2^105 <= n < 2^108`; other
magnitudes retain their existing dispatch. For example:

```bash
./bin/phase0_scan_gpu --engine walk \
  --start 100000000000000000000000000000000 --length 2000000000000 \
  --gap-min 2002 --walk-primes 150000 --no-records

# The 68-bit test is selected automatically.
./bin/phase0_scan_gpu --engine walk \
  --start 147573952600000000000 --length 2000000000000 \
  --gap-min 960 --walk-primes 150000 --no-records

# Explicitly select the four-limb test for an experiment.
P0_WALK_TESTMODE=5 ./bin/phase0_scan_gpu --engine walk \
  --start 100000000000000000000000000000000 --length 2000000000000 \
  --gap-min 2002 --walk-primes 150000 --no-records
```

For comparison, prefix the monolithic scanner command with
`P0_WALK_TESTMODE=0` to force the previous test. Forcing mode `5` outside its
range prints a warning and falls back to magnitude dispatch; the split/DLL
scanner always uses magnitude dispatch.

### Standalone pseudoprime hunt

`scripts/psp_hunt.py` searches for base-2 Fermat pseudoprimes independently of
gapminer and Phase-0. It uses Python 3 and `gmpy2` on POSIX systems; it does not
start a GPU scanner or submit anything. Results and restart progress are stored
in the specified SQLite database. Run the same command again to resume; a
conflicting search configuration is rejected.

The `pairs` and `scan` subcommands also have an opt-in CUDA backend
(`--backend cuda`; default `cpu`), which additionally requires NumPy.
For `pairs`, it batches arithmetic
progressions rather than transferring every candidate to the GPU. The GPU
tests `2^(p-1) mod q == 1`; the CPU still proves both factors, checks the full
Fermat congruence modulo `p*q`, and verifies the entire surrounding gap.
Euler/Jacobi or strong tests are recorded, **not** used to discard Fermat PSPs.
This is a semiprime hunter, not a Phase-0 scanner or a change to gapminer's
mining code.

For gaps below the deterministic MR12 bound, GMP first rejects definitely
composite interior candidates; remaining candidates are checked with MR12.
This is always enabled and preserves the full gap proof, output records and
checkpoint compatibility; the ordinary `pairs` examples below use it
automatically.

An earlier small-factor prefilter, on the dev RTX 3070 with an ext4 SSD
(2026-11-16), measured mean end-to-end times of
2.63 -> 2.07 s and 0.86 -> 0.70 s, respectively, compared with checking
every interior candidate by MR12. Both slices had byte-identical result
payloads and identical checkpoint stats. These short measurements do not
predict performance on another host or a mechanical disk. The first slice
can be reproduced with a free GPU and a new database:

```bash
python3 scripts/psp_hunt.py pairs --backend cuda --start 1e21 --end 1e22 \
  --p-start 10284000001 --p-end 10284300001 --batch-size 1048576 \
  --db data/psp_gap_sieve_bench.sqlite3
```

Replacing that prefilter with GMP's composite test (2026-11-22, same dev GPU
and SSD, unfiltered CUDA, batch 1048576) reduced mean end-to-end times from
3.235 to 2.945 s for `p=[10000000001,10000500001)` and from 1.350 to 1.225 s
for `p=[53600000001,53600500001)`, with two interleaved runs per variant.
All result payloads and checkpoint statistics matched. These are bounded
samples, not a prediction for the fleet's HDD or the wall range.

For an optional manual CPU/GPU overlap experiment, run two independent
`pairs` processes on the same GPU with contiguous, non-overlapping `p` ranges
and a separate database and output file for each. The default remains one
process; each process independently checkpoints and must be resumed with its
original range and database. Do not share a database between processes. Check
that both exit successfully: a failed or incomplete partition must be resumed
before the combined range is complete.

On the dev RTX 3070 and `/tmp` tmpfs (2026-11-22, CUDA batch 1048576, no gap
filter), two interleaved runs per arrangement took 10.35/10.42 s with one
process versus 5.52/5.51 s with two for
`p=[10000000001,10002000001)`, and 3.85/3.81 s versus 2.35/2.27 s for
`p=[53600000001,53602000001)`. Combined result payloads, work counters and
completed cursors matched the single-process runs; there were no duplicate
results. The split adds CPU, GPU-context memory and disk demand; these short
samples do not predict performance on the fleet's HDD, an occupied GPU, other
filter settings, or the wall range. For example, with a free GPU and new
databases:

```bash
python3 scripts/psp_hunt.py pairs --backend cuda --device 0 \
  --start 1e21 --end 1e22 --p-start 10000000001 --p-end 10001000001 \
  --batch-size 1048576 --db data/psp_split_a.sqlite3 > data/psp_split_a.out 2>&1 &
p1=$!
python3 scripts/psp_hunt.py pairs --backend cuda --device 0 \
  --start 1e21 --end 1e22 --p-start 10001000001 --p-end 10002000001 \
  --batch-size 1048576 --db data/psp_split_b.sqlite3 > data/psp_split_b.out 2>&1 &
p2=$!
if wait "$p1"; then s1=0; else s1=$?; fi
if wait "$p2"; then s2=0; else s2=$?; fi
printf 'partition exit codes: %s %s\n' "$s1" "$s2"
```

`pairs --min-gap G` (default `0`, retain every hit) keeps and prints only
PSPs in gaps of size **at least** G, on either CPU or CUDA. Before constructing
a full record, the CPU proves a prime on each side of the PSP: if their
separation is less than G, the containing gap cannot reach G. Such hits skip
the full interior proof and are not stored or printed as `HIT`. Retained hits
still receive the original full verification. This does not skip any factor
progressions or reduce the number of GPU congruence tests.

For filtered searches, `confirmed` still counts all proven PSPs;
`gap_filtered` counts discarded short-gap PSPs and `retained` is their
difference. These counters are checkpointed atomically, including batches
with no retained hits. The positive threshold is part of the database search
identity: use a new database to enable or change it, and repeat it on resume.
Unfiltered pre-existing databases remain resumable. Filtered product ranges
must stay below the deterministic MR12 bound; unprovable bracketing endpoints
abort the batch rather than silently discarding a candidate.

```bash
make bin/libpsp_pairs_gpu.so WITH_CUDA=1 CUDA_ARCH=-arch=sm_86
# Pause any competing GPU campaign before benchmarking/running this backend.
python3 scripts/psp_hunt.py pairs --backend cuda --device 0 \
  --batch-size 1048576 --p-start 10002000001 --p-end 10003000001 \
  --db data/psp_pairs_gpu_next.sqlite3
# Required GPU regression gate: Brian's 61 published >=800-gap PSPs.
make test-psp-gpu WITH_CUDA=1
# GMP/CUDA equality and median filter timing on Brian-derived progressions.
python3 scripts/psp_gpu_bench.py --count 1048576 --repeats 3
# Brian's entire 10^7-rough 21-digit range, retaining only gaps >=800.
# The maximum CUDA batch reduces checkpoint overhead in the small-p region.
python3 -u scripts/psp_hunt.py pairs --backend cuda --device 0 \
  --start 1e20 --end 1e21 --factor-floor 10000000 \
  --p-start 10000001 --p-end 31622776602 --min-gap 800 \
  --batch-size 16777216 --db data/psp_brian_1e20_1e21_g800.sqlite3 \
  >> data/psp_brian_1e20_1e21_g800.out 2>&1
python3 scripts/psp_hunt.py show \
  --db data/psp_brian_1e20_1e21_g800.sqlite3 --limit 0
```

Repeat the same search command to resume after Ctrl-C or SIGTERM; keep the
terminal/session open while it runs. Brian published 61 PSPs with gaps >=800;
two gaps are exactly 800, so use `--min-gap 802` for strictly greater than 800.
Compare the individual results, not just their count. Only a completed full
factor-range traversal covers this entire rough-composite interval: below
`1e21`, three factors each greater than `1e7` are impossible.

CUDA requires odd factors `p,q < 2^63`; unsupported ranges fail explicitly,
with no CPU fallback. `--device` defaults to `0`; `--gpu-library` defaults to
`bin/libpsp_pairs_gpu.so` relative to the repository. `--batch-size` keeps its
existing default `10000`, but `1048576` is recommended for GPU throughput;
the CUDA limit is `16777216`. Batch telemetry reports `q_tested`,
`filter_passers`, `kernel_ms`, and `batch_seconds` (including CPU scheduling
and verification). Since 2026-11-09 the CUDA backend enumerates `p` and the
exact order of 2 mod `p` with one segmented numpy sieve per `2^21` interval
(`prime_orders`) instead of per-`p` `next_prime` plus Python trial division of
`p-1`; orders, stats and records are identical to the CPU backend (pilot near
`p=2.6e10`: 208339 `p`, 3374 confirmed), and at `p~2.6e10` a batch size of
1048576 fell from ~130 s to ~13 s. The CUDA scheduler retains at most one
prime-order segment in memory across checkpoint batches instead of
recalculating its unconsumed portion. The cache is derived state, discarded
on exit and rebuilt from the checkpoint on resume; search coverage, checks and
defaults are unchanged. The speedup depends on how often batches share a
segment. The segmented sieve also supports the smallest valid factor `p=3`,
even when its sieving prime table is empty. Device/library/backend choices are
not part of the search identity: a CPU checkpoint can be resumed on CUDA, and
vice versa, without changing the interval or skipping candidates. CUDA
failures do not commit the unfinished batch. This tool never stops or restarts
another campaign itself.
On the dev RTX 3070 (CUDA 12.4), three end-to-end CLI runs per case, including
startup, SQLite checkpoints and verification, had these median times before
and after segment reuse. All used `--start 1e20 --end 1e21
--factor-floor 10000000 --min-gap 800`:

| Workload | Batch | Before | After | Speedup |
|---|---:|---:|---:|---:|
| `p=[26000000001,26000500001)`, full slice | 10000 | 1.51 s | 0.61 s | 2.5x |
| `p=[10000001,31622776602)`, first 5 batches | 16777216 | 1.37 s | 0.70 s | 2.0x |
| `p=[650967613,650977613)`, full slice | 1048576 | 0.377 s | 0.356 s | 1.06x |

These are bounded samples, not a whole-campaign forecast; little or no gain is
expected when a segment is consumed within one batch, and short runs are
sensitive to startup and timing noise. To reproduce the first case, use a free
GPU and a new database:

```bash
python3 scripts/psp_hunt.py pairs --backend cuda --start 1e20 --end 1e21 \
  --factor-floor 10000000 --p-start 26000000001 --p-end 26000500001 \
  --min-gap 800 --batch-size 10000 --db data/psp_cache_example.sqlite3
# Smallest-factor control; --min-gap defaults to 0.
python3 scripts/psp_hunt.py pairs --backend cuda --start 3 --end 100 \
  --factor-floor 2 --p-start 3 --p-end 4 --db data/psp_p3_example.sqlite3
```

`psp_gpu_bench.py` defaults to `--count 1048576`, `--repeats 3`, `--device 0`,
and the same `--gpu-library`. It prints JSON with equality-checked filter
timings (kernel and transfers separately) and a bounded CPU/GPU full-hunt
comparison near Brian's smallest published factor; it does not write a search
checkpoint or predict whole-range runtime.

Measured on the dev RTX 3070 (2026-11-07, CUDA 12.4, median of three runs),
with every returned index compared against scalar GMP:

| workload | CPU | CUDA | speedup |
|---|---:|---:|---:|
| 1,048,576 candidates per Brian-derived progression (three factor sizes) | 2.35-2.57 million q/s | 2.21-2.39 billion q/s including filter transfers | 929-941x |
| Full hunt in `[1e20,1e21)`, `p=[650967613,650977613)`: 6,450,178 q-tests, 246 PSPs | 2.997 s | 0.098 s | 30.6x |

For a positive `pairs --min-gap`, CUDA telemetry also includes
`gap_filtered` for that batch; progress and `show` additionally report the
cumulative `retained` and `gap_filtered` counts. The unfiltered output format
is unchanged.

The filter ratio is **not** a whole-search speedup. CPU prime generation,
factoring `p-1`, computing orders and proving gaps can dominate at larger `p`.
All 61 Brian >=800-gap controls were recovered with identical factors/gaps
(including the 24 that fail Euler/Jacobi); the CPU/CUDA threshold gates test
both 800 and 802, and Brian's four published short-gap examples are discarded
without constructing full records. CUDA memcheck reported zero errors.
The output buffer is sized for every candidate, so a dense batch cannot
silently drop hits. At most 1,048,576 progression descriptors are scheduled per
launch; reaching that limit commits the processed prefix and continues normally.

```bash
# Search a bounded smaller-factor slice beyond 10^21.
python3 scripts/psp_hunt.py pairs --p-start 10000000001 --p-end 10000003001 \
  --db data/psp_pairs.sqlite3
# Continue with the next factor slice in a separate database.
python3 scripts/psp_hunt.py pairs --p-start 10000003001 --p-end 10000006001 \
  --db data/psp_pairs_next.sqlite3
# Show the largest confirmed gaps; an unfiltered search keeps all hits.
python3 scripts/psp_hunt.py show --db data/psp_pairs.sqlite3 --min-gap 100
# Search a three-factor Carmichael family, also beyond 10^21.
python3 scripts/psp_hunt.py chernick --k-end 1670000 \
  --db data/psp_chernick.sqlite3
# Generic interval check, here on BrianK's known gap-956 pseudoprime.
python3 scripts/psp_hunt.py scan --start 160696461657079906273 \
  --end 160696461657079906274 --db data/psp_control.sqlite3
```

| option | effective default | meaning |
|---|---|---|
| `pairs`, `scan`, `chernick`, `show` | required subcommand | semiprime-factor slice, all-factor interval, Chernick family, or stored results |
| `--db FILE` | required | SQLite results and checkpoint; one configuration per file |
| `--start N` | `1e21` (`pairs`, `scan`) | inclusive product/interval start; exact decimal or decimal scientific notation |
| `--end N` | `2e21` (`pairs`); required (`scan`) | exclusive product/interval end |
| `--p-start P`, `--p-end P` | required (`pairs`) | inclusive/exclusive bounds for the smaller prime factor |
| `--k-start K`, `--k-end K` | `1666667`; required (`chernick`) | inclusive/exclusive bounds for the family parameter |
| `--factor-floor D` | `10000000` | all prime factors of a confirmed hit are strictly greater than D |
| `--batch-size N` | `10000` (`pairs`, `chernick`); `100000` (`scan`) | checkpoint work size: factor comparisons and completed factors / parameters / interval positions |
| `--max-batches N` | `0` (no extra limit) | pause after N committed batches; resume with the same search settings |
| `--min-gap G` (`pairs`) | `0` (retain every hit) | retain/print only PSPs whose proven surrounding gap is >= G; positive G is fixed for that database |
| `--backend`, `--device`, `--gpu-library` (`pairs`, `scan`) | `cpu`, `0`, `bin/libpsp_pairs_gpu.so` | choose CPU or CUDA, CUDA device, and shared library |
| `--min-gap G`, `--limit N`, `--status S` | `0`, `20`, `confirmed` (`show`) | filter displayed gaps, limit rows (`0` means all), and select `confirmed`, `pending`, or `all` |

`pairs` is complete only for semiprimes in the stated factor slice and product
interval; it includes prime squares. The example is a small slice, not all
semiprimes above `10^21`. For complete semiprime coverage in `[1e21, 2e21)`,
the contiguous smaller-factor slices must cover
`[10000001, 44721359550)` with the default floor. `--p-start` must exceed
`--factor-floor`; advancing to another slice requires a new database.
`chernick` covers only `(6k+1)(12k+1)(18k+1)` with proven prime factors.
Neither covers all composites above `10^21`: three or more large prime factors
become possible there. `scan` checks all eligible odd numbers in its stated
interval, irrespective of factor count, but is much slower.

On the dev i3-10100 with `/tmp` tmpfs (2026-11-22), an all-factor `scan`
of 10,000,000 integers near `7.9e28`, with `--factor-floor 85000` and
`--batch-size 100000`, took 11.59/11.08 s with one process, 5.98/5.94 s
with two, and 3.18/3.15 s with four. The interleaved runs used separate
databases and contiguous, non-overlapping interval partitions. All 149,932
result payloads and summed work counters matched. The interval was selected
to include the known three-factor Fermat PSP
`2361341467 * 4722682933 * 7084024399`; it is not a representative random
sample and is not within the fleet's stated wall interval.

The CPU scanner examined the entire interval, but returned exit code 4 because
149,931 Fermat passers remained `pending`; above the MR12 bound these may
include primes or unresolved pseudoprimes. Its one confirmed PSP had a
`probable_gmp` gap, not an MR12 proof. This CPU scan does not use a GPU or support
`--min-gap`, and this parallel speedup does not solve the pending cases or
predict fleet/HDD performance. Reproduce the one-process case with a new
database:

```bash
python3 scripts/psp_hunt.py scan \
  --start 79000098242502245419951065689 \
  --end 79000098242502245419961065689 --factor-floor 85000 \
  --batch-size 100000 --db data/psp_all_factors_bench.sqlite3
```

For GPU `scan`, the requested interval must lie in
`[2^95, 2^96 - 2^79)`. The CPU sieves and verifies every GPU Fermat passer;
the GPU also computes the MR12 and Euler/Jacobi outcomes. A GPU MR12 witness
is rechecked by the CPU before confirmation. GPU MR12 passers remain
`pending`, not proven prime or composite. CPU and CUDA use the same checkpoint
format and can resume each other's checkpoints. The default backend is `cpu`;
the default scan batch is 100000 interval positions, with a CUDA limit of
16777216. `CUDA` telemetry reports `sieve_survivors`, `filter_passers`,
`kernel_ms`, and `batch_seconds`. `scan` has no `--min-gap` filter.

```bash
make bin/libpsp_pairs_gpu.so WITH_CUDA=1
python3 scripts/psp_hunt.py scan --backend cuda --device 0 \
  --start 79000098242502245419955565689 --end 79000098242502245419956565689 \
  --factor-floor 85000 --batch-size 1048576 --db data/psp_scan_gpu_example.sqlite3
```

On the dev RTX 3070/i3-10100 and `/tmp` tmpfs (2026-11-22), the same
10-million-integer interval and floor as the CPU sample above, using batch
1048576, took 11.67/11.58 s on one CPU process versus 3.06/3.03 s on one
CUDA process (interleaved). Two CUDA processes sharing the GPU on adjacent
half-intervals took 1.86/1.83 s; four on adjacent quarters took 1.54/1.58 s
(interleaved). Separate databases were used, and all 149,932 result payloads
and summed work counters matched the CPU. These timings include output and
checkpointing but do not predict fleet/HDD performance. Splitting requires
one database per process and checking/resuming every partition separately.
All runs still had 149,931 unresolved passers and exited 4; faster scanning
does not make the wall search complete.

The prime-factor table is capped at `25000000`: this limits `scan`'s
`--factor-floor` and the table needed to factor `p-1` in `pairs`. `pairs` and
`chernick` reject ranges whose factor primality cannot be proven below the
exclusive MR12 bound `318665857834031151167461` (the first 12 prime
Miller-Rabin bases; [Sorenson and Webster](https://arxiv.org/abs/1509.00864)).
`scan` retains unresolved Fermat passers at or above that bound as `pending`.
Surrounding gaps below the bound are checked across their entire interior and
labelled `proven_mr12`; outside it they are labelled `probable_gmp`. Confirmed
JSON results include the Fermat, Euler/Jacobi and strong-base-2 outcomes,
factorization or a compositeness witness, and the surrounding gap.

Each checkpoint commits progress and results together; Ctrl-C or SIGTERM
stops without restarting a campaign, and the same search settings resume from
the last checkpoint. A changed batch size or batch limit is allowed. An
incomplete run or unresolved candidates returns exit code 4, invalid input or
database errors return 2, and an interrupt returns 130 or 143. The tool does
not claim that a hit is new.

## Two search modes

- **Non-CRT** (default) — workers scan fixed windows of adders materialized
  from the live block template. `--shift` sets the candidate width
  (`256 + shift` bits); `--threads` runs N parallel workers.
- **CRT covering** (`--crt-file <file>`) — a precomputed covering system makes
  the whole interior of `[1, gap_target)` composite, so the scan window is
  prime-poor and the gap tail stretches ~1.27× (`P(gap ≥ m) ≈ exp(-m/1.27)`
  instead of Cramér `exp(-m)`). This is the fast path for finding
  merit-qualified gaps. Prebuilt merit-23 files ship in `data/crt/m23/`; batch
  generate your own with `scripts/gen_crt_batch.sh` (see `gen_crt.md`).

The research tool `tools/cover_yield_model.py` (requires NumPy) estimates CRT
gap yield rather than measuring it. It requires `--merit` and one or more cover
files; `--geometry` defaults to `miner` (`hunt` is also available), `--cost-exp`
defaults to `2`, `--ref` defaults to the highest estimated yield, and `--top`
defaults to `0` (show all). The reported `rho@m` covers the complete design
interval even when the target-merit scan window is shorter. Expected gaps have
both endpoints in the scanned interval; `hunt` geometry includes its additional
24×ln(N) scan extension. This model and the correlated/row-selection tools
below require an active residue for prime 2; covers without one are rejected
rather than assuming a fixed row parity. Malformed cover data or an unknown
`--ref` is reported as an error. For example:

```bash
python3 tools/cover_yield_model.py --merit 24 \
  --ref shift720_p98_lex_m30.txt \
  data/crt/m23/shift720_p98_lex_m30.txt data/crt/m23/shift1017_p130_covermax_m30.txt
```

Its independence and cost assumptions require empirical validation; see
[`docs/COVER_EFFECTIVE_DENSITY.md`](docs/COVER_EFFECTIVE_DENSITY.md).

`tools/cover_correlated_model.py` is a separate NumPy research model for the
**miner** geometry. It samples one shared residue per additional sieve prime
and estimates expected gaps per window; it does not change mining or measure
speed. Supply cover files and `--merit` (one or comma-separated values).
Defaults are `--max-prime 10000`, `--samples 512`, and `--seed 1`;
`--max-prime 0` disables additional random sieving. The displayed uncertainty
is Monte Carlo uncertainty only, not a bound on model error. At least two
samples and a non-negative seed are required; the first file is the reference
for paired ratios. For example:

```bash
python3 tools/cover_correlated_model.py --merit 10,18,24 --max-prime 50000 \
  --samples 2048 --seed 731 \
  data/crt/m23/shift720_p98_lex_m30.txt \
  data/crt/m23/shift1017_p130_covermax_m30.txt
```

The cutoff, independence between different sampled primes, and conditional
prime probability are modeling assumptions; this is not a prediction of
candidates per hour or an independently validated replacement cover.
The model and its tests are described in
[`docs/COVER_EFFECTIVE_DENSITY.md`](docs/COVER_EFFECTIVE_DENSITY.md).

`tools/cover_row_selection_model.py` is an offline experiment that simulates
P-spaced CRT miner rows, ranks them after an early sieve, and evaluates the
selection with additional random sieve primes. It changes no mining behavior.
It requires one cover and `--merit`; defaults are `--early-prime 10000`,
`--late-prime 50000`, `--groups 128`, `--rows 64` and `--seed 1`. The late
cutoff must be at least the early cutoff; use at least two groups and a
multiple of eight rows that fits the cover's adder budget. Its ideal
break-even cost ignores selection overhead and must be measured on the actual
GPU. For example:

```bash
python3 tools/cover_row_selection_model.py --merit 24 --groups 256 --seed 4858 \
  data/crt/m23/shift720_p98_lex_m30.txt
```

`tools/cover_row_prime_control.py` checks the row-selection idea using actual
GMP probable-prime tests on a **small 256-bit, merit-5** CRT construction. It
requires NumPy and gmpy2, uses no GPU, and does not change mining behavior.
It defaults to `--groups 16` and `--seed 7831`; at least two groups and a
non-negative seed are required. The independent 512-group holdout below may
take several minutes on a CPU:

```bash
python3 tools/cover_row_prime_control.py --groups 512 --seed 32147
```

Its results are not primality proofs or measurements of live-merit miner
throughput; see [`docs/COVER_EFFECTIVE_DENSITY.md`](docs/COVER_EFFECTIVE_DENSITY.md).

### Experimental CRT row selection

`CRT_ROW_SELECT` is an **experimental** miner option and is off by default.
`observe` scores all 64 P-spaced CRT rows after a GPU
sieve through 10,000 but still mines every row, recording the BPSW candidates
in the best and remaining halves. `select` mines only the best 32 rows and
reuses the early bitmap when sieving the selected rows to `--sieve-primes`.
Each worker prints screened/processed counts and screening wall time on exit;
`observe` also logs completed groups and labels BPSW candidates so the two
halves can be compared on the same groups.
This intentionally skips eligible rows in `select` mode and is not a
production recommendation.

On the dev RTX 3070 with the shift720 cover, the selected half produced
1.141× and 1.154× the candidate rate **per row** at control merits 12 and
16. At merit 27 an ABBA test measured 0.913× the baseline windows/s but found
no candidates in either arm, so a merit-27 hourly gain is unverified. Full
method, uncertainty and limitations:
[`docs/COVER_EFFECTIVE_DENSITY.md` §12](docs/COVER_EFFECTIVE_DENSITY.md#12-real-cudacgbn-miner-test-of-staged-rows-2026-11-12).

Both modes require a CUDA/CGBN kernel for the complete candidate width
(not `GPU_FERMAT_NO_CGBN` or a CIOS kernel), `FUSED_GPU=1`,
the enabled-by-default `MINING_JUMP2` chain, 64-row batches,
an active cover prime 2 with all active cover primes at most 10,000, no
half/quarter-class filtering, `--sieve-primes` at least 10,007 (the first prime
above the early cutoff). Unsupported configurations and GPU errors are
reported rather than quietly treated as successful selection. For a local dry
run:

```bash
CRT_ROW_SELECT=observe FUSED_GPU=1 MINING_JUMP2=1 \
  ./bin/gapminer --crt-file data/crt/m23/shift720_p98_lex_m30.txt \
  --threads 4 --enable-gpu-fermat --sieve-primes 17000000 --merit 12 \
  --record-log /tmp/row-selection-observe.log
```

For real node or pool submissions, `CRT_ROW_SELECT_ALLOW_SUBMIT=1` **and**
`--enable-submission` are both required; the environment variable defaults to
`0` (off). A node submission also requires an explicit
`--coinbase-script-hex` for your wallet; without it the experimental mode
refuses to start. For example, replace the placeholder with your own
scriptPubKey hex:

```bash
PAYOUT_SCRIPT_HEX='YOUR_WALLET_SCRIPT_PUBKEY_HEX'
CRT_ROW_SELECT=select CRT_ROW_SELECT_ALLOW_SUBMIT=1 FUSED_GPU=1 \
  ./bin/gapminer --crt-file data/crt/m23/shift720_p98_lex_m30.txt \
  --threads 4 --enable-gpu-fermat --sieve-primes 17000000 \
  --coinbase-script-hex "$PAYOUT_SCRIPT_HEX" --enable-submission
```

For a pool, use the same two opt-ins with `--stratum` and
`--stratum-auth-file` instead of `--coinbase-script-hex`; the pool controls the
payout. This example uses the legacy Suprnova endpoint:

```bash
CRT_ROW_SELECT=select CRT_ROW_SELECT_ALLOW_SUBMIT=1 FUSED_GPU=1 \
  ./bin/gapminer --stratum stratum+tcp://gap.suprnova.cc:2434 \
  --stratum-auth-file ~/.gapminer-pool \
  --crt-file data/crt/m23/shift720_p98_lex_m30.txt --threads 4 \
  --enable-gpu-fermat --sieve-primes 17000000 --enable-submission
```

Without `--merit`, the miner follows the node's template from the first work
item, even when `getmininginfo` reports a different tip difficulty, or the
pool's share target. A higher explicit `--merit` intentionally misses
lower-merit work that might otherwise qualify. The selected half also skips
eligible work, and its profitability at live difficulty is unproven. GPU and
chain failures stop the experimental run instead of silently switching paths.
Both submission paths support nAdd values of up to 256 bytes and reject
negative or out-of-range adders. That is a miner encoding limit, not a
consensus guarantee: the current Gapcoin Core limits `shift` to 1024, while the
example uses 720. Pool
compatibility with wider nAdd payloads is not established by the local mock
alone; watch the pool's actual share verdicts. The existing miner's
merit-threshold discovery can also miss a borderline gap whose node Q48
difficulty qualifies only after the node's random refinement.

The local integration test uses a CUDA/CGBN GPU and `gmpy2`, starts mock RPC
and pool servers on loopback with ephemeral ports, and never contacts the
real network. It is skipped unless explicitly enabled (default: off):

```bash
GAPMINER_TEST_CRT_GPU_SUBMIT=1 python3 -m unittest -v tests/test_crt_live_submission.py
```

The default-miner pool dry-run also independently checks recorded gaps with
`gmpy2.next_prime`, reconstructs their starts from the header and nAdd, and
confirms that no shares were submitted. To run just that test:

```bash
GAPMINER_TEST_CRT_GPU_SUBMIT=1 python3 -m unittest -v \
  tests.test_crt_live_submission.LocalGPUIntegrationTests.test_default_pool_dry_run_does_not_submit
```

Mock acceptance verifies the miner's serialization and local handling, not
acceptance by a real node or pool.

## Quick start

```bash
# 1. Install dependencies
sudo apt-get install -y libgmp-dev libcurl4-openssl-dev libjansson-dev libssl-dev \
                        build-essential pkg-config

# 2. Build (CPU only)
cd /home/dejan/Git/gapminer_v2 && make clean && make

# 3. Run (dry-run against a local Gapcoin node, shift 26, 4 threads)
./bin/gapminer --host 127.0.0.1 --port 31397 --user benxy031 --pass xx \
  --threads 4 --shift 26
```

Nothing is submitted unless you add `--enable-submission` (with your payout
script):

```bash
./bin/gapminer --host 127.0.0.1 --port 31397 --user benxy031 --pass xx \
  --threads 4 --shift 26 \
  --enable-submission --coinbase-script-hex 76a914<20-byte-hash160>88ac
```

## Recommended commands

All GPU commands assume a `WITH_CUDA=1` build
(`make clean && make WITH_CUDA=1 WITH_CGBN_FERMAT=1 -j4`). `MINING_JUMP2` and
`GPU_MARK_SPLIT` are already on by default; only `FUSED_GPU=1` (which implies
`GPU_SIEVE=1`) has to be asked for. On the fused CRT chain path use **four worker
threads per GPU** (`--threads` = 4 x the number of GPUs; measured optimum, the table
is under `--threads` below) — the device is assigned round-robin (`worker i -> device
i % gpu_count`) and each worker owns its own GPU contexts and gather staging, so N
workers per card run N chains with N independent mark/extract streams. The reason
more workers help is that the **host side of a chain round is serialized per worker**
(mark, extract, round trip), not the batch size: at shift507 `p74_lex_m30`, 90 s ABBA
arms, `tests/window` identical (79.6-79.8) in every arm, win/s = **13,254 (2/card)**,
14,511 (3/card), **15,376 (4/card) = +16%** (the same comparison across all four arms of both runs: 13,173 -> 15,150 = **+15.0%**), and **+21.9%** against 2 workers at the
SAME K=1024 (12,613 -> 15,376); 8 workers on ONE card drops to 11,612 (-12%; its K
clamped to 512/256 per worker). Scope:
measured on the fused CRT chain path only — non-CRT keeps its own optimum
(`--threads 8` at shift 96).

```bash
# ── Mining: fused GPU pipeline + no-test chain (fastest CRT mining mode) ─────
# 4 workers on ONE card (the measured optimum); needs a CRT cover file; submits
# only with --enable-submission. Lower the count on a card with less free VRAM
# (the K auto-clamp then shrinks the flight instead of failing).
FUSED_GPU=1 ./bin/gapminer --host 127.0.0.1 --port 31397 --user benxy031 --pass xx \
  --crt-file data/crt/m23/shift507_p74_lex_m30.txt --threads 4 --enable-gpu-fermat \
  --enable-submission --coinbase-script-hex 76a914<20-byte-hash160>88ac

# Yield-trimmed geometry for the shift-998 live-merit covers (+34 % blocks/h
# at U=16000; see CRT_WINDOW_OWNED in the environment table):
CRT_WINDOW_OWNED=16000 FUSED_GPU=1 ./bin/gapminer --host 127.0.0.1 --port 31397 --user benxy031 --pass xx \
  --crt-file data/crt/m23/shift998_p128_y24p5_m40.txt --threads 4 --enable-gpu-fermat --sieve-primes 16000000

# Two GPUs: 8 workers = 4 per card (round-robin device assignment: workers
# 0,2,4,6 -> device 0 and 1,3,5,7 -> device 1).
FUSED_GPU=1 ./bin/gapminer --host 127.0.0.1 --port 31397 --user benxy031 --pass xx \
  --crt-file data/crt/m23/shift1017_p130_lex_m30.txt --threads 8 --enable-gpu-fermat

# ── Mining: non-CRT (no cover file), high shift + GPU Fermat ────────────────
FUSED_GPU=1 ./bin/gapminer --host 127.0.0.1 --port 31397 --user benxy031 --pass xx \
  --shift 96 --threads 8 --enable-gpu-fermat --sieve-primes 7000000

# ── Mining: GAPCOIN POOL instead of a node (legacy stratum, port 2434) ──────
# No node is contacted; the pool's share target becomes the merit threshold.
# ~/.gapminer-pool holds the worker on line 1 and the password on line 2
# (chmod 600) — see "Pool mining" below for how to create it.
FUSED_GPU=1 ./bin/gapminer --stratum stratum+tcp://gap.suprnova.cc:2434 \
  --stratum-auth-file ~/.gapminer-pool \
  --crt-file data/crt/m23/shift509_p74_covermax_m38.txt --threads 4 \
  --enable-gpu-fermat --enable-submission

# ── Record hunting (GAP_HUNT): single walker ────────────────────────────────
./bin/gapminer --gap-hunt --crt-file data/crt/m23/shift507_p74_lex_m30.txt \
  --gap-hunt-device 0 --gap-hunt-min-merit 19 \
  --gap-hunt-state data/gap_hunt_state_f1.txt \
  --gap-hunt-out data/gap_hunt_records_f1.txt

# ── Record hunting: fleet (one walker per conf line) ────────────────────────
./scripts/gap_hunt_fleet.sh                              # uses gap_hunt_fleet.conf
CONF=gap_hunt_fleet_dual3060.conf ./scripts/gap_hunt_fleet.sh   # dual-3060 config
# conf line format:  <crt-file> <gpu-device> <min-merit>

# ── Diagnostics / validation (slower; do not leave on in production) ────────
GPU_SIEVE_TIMING=1 FUSED_STAGE_TIMING=1 FUSED_GPU=1 ./bin/gapminer \
  --crt-file data/crt/m23/shift507_p74_lex_m30.txt --threads 1 --enable-gpu-fermat   # stage + kernel split lines
MINING_JUMP2_VERIFY=1 FUSED_GPU=1 ./bin/gapminer \
  --crt-file data/crt/m23/shift507_p74_lex_m30.txt --threads 1 --enable-gpu-fermat   # chain vs full-scan parity
MINING_JUMP2=0 FUSED_GPU=1 ./bin/gapminer \
  --crt-file data/crt/m23/shift507_p74_lex_m30.txt --threads 1 --enable-gpu-fermat   # restore the full scan
GPU_MARK_SPLIT=0 FUSED_GPU=1 ./bin/gapminer \
  --crt-file data/crt/m23/shift507_p74_lex_m30.txt --threads 1 --enable-gpu-fermat   # restore the per-prime mark walk

# ── Benchmarks / analysis tools ─────────────────────────────────────────────
make bin/bench_mark WITH_CUDA=1      # GPU mark-kernel cost model (see docs/MARK_SPLIT_RESULT.md)
./bin/bench_mark --primes 2000000 --rows 8 --window 10175
scripts/ab_shift_compare.sh          # accepted blocks / qualifying gaps per hour, two shifts
scripts/ab_cover_primorial.sh <crt>  # covered-vs-primorial-vs-random cover yield in --gap-hunt
scripts/rgm_exact.py                # exact factorisation of r_gm(n) = n*prod k^((-1)^k C(n,k))
scripts/rgm_exact.py --max-n 500 -o forum/rgm_exact_n2_500.txt
                                    # defaults: --max-n 500, --dps 400, output on stdout
scripts/rgm_exact.py --check forum/rgm_exact_n2_500.txt
                                    # verify a table row by row: definition vs closed-form
                                    # exponents AND the high-precision log10
scripts/watch_psp_sweep.py --db data/psp_A.sqlite3 --db data/psp_B.sqlite3
                                    # periodic progress for psp_hunt sweeps: p_frac,
                                    # confirmed, retained, max gap, q-tests, ETA
                                    # defaults: --interval 600, --log data/psp_status.log;
                                    # --once prints a single report and exits
scripts/watch_psp_sweep.py --coverage --db data/psp_A.sqlite3 --db data/psp_W1.sqlite3
                                    # union of the p ranges actually finished, and any
                                    # hole between them; exit 1 if a hole remains. A
                                    # split sweep is only complete when this says
                                    # "no holes"

# ── Arithmetic backend ceilings: would a different multiply carrier pay? ────
make bin/cuda_int_throughput WITH_CUDA=1   # build (same pattern as bin/bench_mark)
# or directly: nvcc -O3 -arch=sm_86 -o bin/cuda_int_throughput tools/cuda_int_throughput.cu
./bin/cuda_int_throughput 400000      # measured retire rates of THIS GPU:
                                     # 32-bit IMAD, 64-bit mul, mul64hi, __dp4a,
                                     # int8 mma.m16n8k16 (2048 MAC/instr), and
                                     # FP64 FMA (`fma64`; consumer 1:64 rate).
                                     # Independent accumulators = THROUGHPUT, not
                                     # latency; event timer is cross-checked
                                     # against wall clock.
# Montgomery carry-style ceiling (gECC check, 2026-09-29): plain C wins over every
# hand-written variant (measured, bit-exact):  build/run:
#   nvcc -O3 -arch=sm_86 -std=c++17 -o bin/bench_mont_ab tools/bench_mont_ab.cu
#   ./bin/bench_mont_ab 24 20000 256     # C 1210.6 > WIDE -7.6% > SPLIT6 -8.3% G limb-MAC/s
scripts/arith_ceiling.py             # paper model at our exact sizes (AL per
                                     # shift, modmuls per MR test): CGBN 64-bit
                                     # limbs (current) vs RNS-16 scalar / dp4a /
                                     # int8 MMA, each charged a full op mix
                                     # (products + reduction + recombination)
                                     # and the SAME realisation discount, which
                                     # is measured (22.6% of its own paper
                                     # ceiling at 768 bits), not assumed
scripts/arith_ceiling.py --json      # machine-readable
scripts/arith_ceiling.py --realisation 1.0   # optimistic: no discount
tools/rns_count.py [bits ...]        # "count before claiming" for the RNS-16 road
                                     # (default 768/1024/1280).  BIJ needs
                                     # M > 4N AND M' > 2N, i.e. K = K' = ceil((b+2)/16)
                                     # ~= 49 at 768-bit -- NOT the K'=10 an earlier
                                     # note assumed.  Multiply stream alone: 7203
                                     # 16-bit products = 28812 int8 MACs = 0.497 ns/
                                     # montmul at the measured mma8+repack rate
                                     # (57950 GMAC/s), vs CGBN's MEASURED 0.934 ns
                                     # (bin/bench_fermat 12 40000 20 = 1,394,233
                                     # cand/s = 717 ns/candidate / 768 squarings).
                                     # Best case 1.88x on the multiply stream only,
                                     # and 67% of
                                     # that work IS the base extension, while CGBN
                                     # already sits at 27% of the IMAD peak (3.7x
                                     # unused headroom in its own scalar domain).
                                     # Verdict: road closed; reopen only with a
                                     # MEASURED RNS-16 montmul step that beats
                                     # 0.934 ns/montmul end to end.
tools/convert_horizon_crt.py IN.txt OUT.txt --shift 512
                                     # convert a Horizon/Golden "ChineseSet" CRT
                                     # file into our text format so their covers
                                     # can be driven by our miner and checked by
                                     # our tools.  Their file is 4 lines
                                     # (n_primes / size / n_candidates / offset X);
                                     # the residues are o_p = (-X) mod p and their
                                     # n_candidates counts uncovered positions over
                                     # [0, size-1] (INCLUDING the anchor, ours
                                     # excludes it), so counts may differ by +-1 at
                                     # an identical cover.  Residue 0 means
                                     # "excluded" in our format, so their class-0
                                     # rows (o_p = 0) are written as r = p --
                                     # writing 0 would silently drop that prime
                                     # and weaken the cover (measured: 3,079
                                     # survivors instead of 876 on the m22 file at
                                     # gap_target 12,644).  The converter asserts
                                     # a round-trip against their own n_candidates
                                     # and exits 2 if the convention changes.
                                     # Their `size` IS their gap_target: m22@512 =
                                     # 11,703 vs our 11,712, and their
                                     # "crt-22m-512s-761-verified.txt" is really a
                                     # 11,319 window = merit 21.26, NOT an m22.
                                     # Licence note: Horizon ships GPL-3.0/MIT
                                     # notices - measuring their files locally is
                                     # fine, redistributing them is not.
# Measured on the devbox RTX 3070 (2026-09-21): 32-bit IMAD 4.8-5.3 T/s, 64-bit
# mul 1.10 T/s (one limb mul = 4.59 IMAD slots), dp4a 22.3 T MAC/s, int8 MMA
# 72.9 T MAC/s (89% of the card's INT8 peak).  Conclusion the model forces:
# RNS-16 is a 1.7x-4.6x multiply-count win that GROWS with size (K ~ bits vs
# AL^2 ~ bits^2), but our kernel already runs at only ~23% of its own multiply
# ceiling, so a multiply-carrier swap inherits the other ~77% and is capped
# end-to-end at 1 + (speedup-1)*0.79.  Counting pitfall when reproducing the
# micro-benchmark: mma is a WARP-level instruction (issues = threads/32, 2048
# MACs each) -- counting it per thread inflates the result by exactly 32x and
# yields a physically impossible >2 T MAC/s.

# ── Record-rate model: ranking without GPU time (docs/RECORD_RATE_MODEL.md) ─
scripts/record_rate_model.py gap_hunt_records_f1.txt gap_hunt_records_f2.txt
                                     # predicted vs observed records per file;
                                     # the `band` column is the +-5% sigma error
                                     # - a ranking is only real above it (§8)
                                     # --m0 AUTO-CLAMPS to the smallest merit in
                                     # the data (the walker's own report
                                     # threshold); passing a lower M0 would
                                     # otherwise measure (threshold-M0)+sigma
                                     # and inflate sigma and E[records]
scripts/record_rate_model.py --targets 6 gap_hunt_records_f2.txt   # nearest record targets
scripts/record_rate_model.py --shift-scan 900,1000,1017,1050       # shift/size alignment
                                     # sigma(L) interpolates the two measured
                                     # anchors (528->1.2618, 882->1.3716).  That
                                     # is a walk-to-walk trend, NOT a measured
                                     # size law: the natural HL tail moves only
                                     # -0.15 % between those sizes and the
                                     # same-size cover A/B changes sign.  The
                                     # scan header prints the natural reference
                                     # (scripts/hl_natural.py) next to the
                                     # anchors so the difference is visible.
scripts/record_rate_model.py gap_hunt_records_f1.txt --trunc-scan use
                                     # --trunc-scan report|use, DEFAULT report.
                                     # Scans the truncation point and prints the
                                     # sigma profile; `use` makes the detected
                                     # plateau the anchor of the fit instead of
                                     # the file's smallest merit (an order
                                     # statistic).  Measured 2026-10-25 on the
                                     # fleet log: anchored at the observed
                                     # minimum sigma=1.635 and E=98 records;
                                     # plateau from m0=23.615 gives
                                     # sigma=1.227+-0.021 and E=49, against 27
                                     # observed.  A flat profile ("sigma flat
                                     # from the observed minimum") means the
                                     # sample really is cut at a fixed floor --
                                     # the wall corpus and both hunt corpora
                                     # report flat, so nothing needs fixing
                                     # there.  Also WARNs when the L spread is
                                     # < 1%: at a single geometry merit is
                                     # g/L exactly, so "beats its length's
                                     # record" is deterministic and E is a
                                     # redraw expectation, not a count (the
                                     # wall shows 2 records from the 4-dp
                                     # reported merit vs 95 from the
                                     # length-derived merit -- ties decided in
                                     # the 4th decimal).  Use E to compare
                                     # geometries, the margins for status.
scripts/sieve_limit_records.py --gaps data/p0_walk_wall_c29_g1664.log \
        --events-per-int 3.64e-14 --table data/prime_gap_merits.txt
                                     # records/s as a function of the SIEVE LIMIT
                                     # (local port of Seth Troisi's
                                     # `prob_record_vs_plimit`).  Default cost
                                     # points = `--reference phase0` (measured
                                     # 2026-10-01 on the RTX 3070: 1e7/3e7/1e8 ->
                                     # 1.075e10/9.009e9/5.495e9 ints/s); pass
                                     # --point LIMIT:INTS_PER_S to substitute.
                                     # --events-per-int is REQUIRED to mean
                                     # anything: P(record|gap) is measured over
                                     # LOGGED gaps, so it must be multiplied by
                                     # logged events per integer (omit it and 1/L
                                     # is assumed, i.e. "the log lists every
                                     # pair").  In a COMPLETE scan the sweep is
                                     # 1/cost shaped: the sieve limit cannot
                                     # change which primes exist, so the
                                     # throughput optimum IS the records/s
                                     # optimum.  --check-invariance LOG_A LOG_B
                                     # falsifies that claim on two logs taken at
                                     # different sieve limits; --truncate
                                     # TESTS_PER_S shows the interior optimum a
                                     # test-budget-limited search would have.
scripts/tail_compare.py data/gap_hunt_records_f1.txt data/gap_hunt_records_f2.txt
                                     # cover A/B tail comparison; the verdict M0
                                     # auto-clamps to the data's own report
                                     # threshold (docs/RECORD_RATE_MODEL.md §8)
                                     # and the text output ends with the HL
                                     # natural baseline per corpus (sigma_nat
                                     # and the covering's cumulative gain).
scripts/tail_compare.py --plot /tmp/tc   # + tc_cdf.png, tc_sigma.png,
                                     # tc_bands.png, tc_panels.png
                                     # tc_cdf/tc_sigma/tc_bands draw the HL
                                     # natural curve (dotted) at that corpus's
                                     # own L = mean(gap/merit), so the distance
                                     # between an empirical curve and its
                                     # dotted line IS the covering's gain;
                                     # tc_sigma gained a second panel with
                                     # sigmaB-sigmaA and its errors, and flags
                                     # a SIGN FLIP (a flipped sign means no
                                     # single threshold can rank the two
                                     # files); tc_bands shows the local sigma
                                     # per merit band with errors, the single
                                     # number it averages, and the natural
                                     # line, so a depth-drift cannot be
                                     # mistaken for a size effect.
                                     # tc_panels.png is the same 8-panel
                                     # diagnostic set records_report.py draws
                                     # for miner logs, adapted to hunt corpora:
                                     # cumulative finds, merit vs order with a
                                     # running min/mean (a STEP in the minimum =
                                     # a mid-file --gap-hunt-min-merit change),
                                     # histogram vs fit, tail vs fit ("falling
                                     # faster than its dash line = fewer deep
                                     # finds than the fit predicts"), sigma PER
                                     # MERIT BAND with errors, gap vs the record
                                     # table + closest approach, threshold-
                                     # normalised tail superposition, and the
                                     # CCDF ratio B/A with Poisson errors.  The
                                     # text output also prints the band-sigma
                                     # table.  Hunt caveats, printed on the
                                     # figure: these logs carry NO timestamp
                                     # (order axis = candidate index, drawn as
                                     # a fraction of the file) and NO
                                     # denominator (only finds are written, so
                                     # a finds-per-hour panel is impossible;
                                     # the merit sequence replaces it).
                                     # tc_frontier.png puts the record table in
                                     # the style of the forum FO plots: it maps
                                     # every table row as a first occurrence
                                     # (L = gap/merit_required) against our
                                     # corpora (vertical bands - each corpus has
                                     # ONE L - spanning the gap range it
                                     # observed) and the certified m40 cover
                                     # targets (stars, with the margin to the
                                     # table), with a full-range inset and a
                                     # provenance footer.  It also prints, per
                                     # corpus, the easiest reachable gap and the
                                     # strict "any margin" boundary: below that
                                     # gap the table's merit exceeds what that L
                                     # can produce at all, so no find of that
                                     # length can ever be a record there.
scripts/analyze_n3.py               # f1 vs f2 N3 report + analysis/n3_*.png
                                     # (merit hist, tail cdf, sigma convergence,
                                     # best progression, gap hist, sigma vs
                                     # threshold, bands).  The cdf, threshold
                                     # and bands figures carry the HL natural
                                     # reference, and the captions state the
                                     # attribution the data supports: the two
                                     # corpora differ in size AND cover, the
                                     # natural tail is size-flat to ~0.5 %
                                     # between them, and the same-size cover
                                     # A/B changes sign - so the separation is
                                     # a fact about those two WALKS, not a
                                     # measured size law.
scripts/hl_natural.py               # the natural (no-cover) HL merit law at
                                     # any L: exact c1,c2 from the distributed
                                     # coefficient database (forum/
                                     # hl_gap_distributed) with power-law c3/c4:
                                     # dE/dm, sigma_nat, and the covering's
                                     # cumulative gain (x8 at merit 28, x175 at
                                     # merit 40 for a sigma_eff of 1.327);
                                     # prints which coefficients are exact and
                                     # flags everything beyond g=90090 as
                                     # modelled.
scripts/hl_natural.py 528.9 881.7   # same, as a table for given L values
scripts/tail_shape.py --selftest    # verify the exp/stretched/GPD estimators firstscripts/tail_shape.py gap_hunt_records_f1.txt --u-fit 16 --u-test 18,20,22
                                     # is the tail exponential at depth? (S9)
scripts/tail_shape.py FILE ... --pool --u-fit 21
                                     # merge same-config files (same L, and fit
                                     # above the highest report threshold)

# ── Record LOG report: what did the miner actually find? ───────────────
# Reads the node log AND the pool log (gapminer_records.log /
# gapminer_pool_records.log, or any path you give it), pairs each found
# candidate with the verdict it later received, and answers: how many, how
# fast, at which merits, ruled how by the work source, and how close to a
# known record.  --plot writes an 8-panel PNG.
scripts/records_report.py            # auto: both default logs in CWD
scripts/records_report.py --source pool --plot
                                     # pool only -> records_report.png
                                     # (the output directory is created if it
                                     # does not exist yet)
                                     # panels 2-3 carry the HL natural curve
                                     # (dotted, no cover, at the run's own
                                     # L = mean ln(start), from
                                     # scripts/hl_natural.py) next to the
                                     # self-referential exponential fit, and
                                     # the text report prints sigma_nat, the
                                     # covering gain (xG at merit 28/40) and a
                                     # "vs nature" threshold table: the
                                     # observed tail is compared with the
                                     # natural reference; this is descriptive,
                                     # not a controlled cover-gain test.
                                     #
                                     # The estimates are
                                     # labelled by what they rest on:
                                     #   rate       -> exact Poisson (Garwood)
                                     #                 interval, not normal
                                     #   vs HL      -> MODEL and COUNTED
                                     #                 comparisons use the same
                                     #                 conditional tail anchor;
                                     #                 neither alone proves a
                                     #                 causal cover gain.
                                     #   deep scale -> sigma re-read at the
                                     #                 DEEPEST threshold that
                                     #                 still carries counts, with
                                     #                 the drift's sigma. If it
                                     #                 is below 2 sigma the
                                     #                 report says "not
                                     #                 resolvable" and keeps the
                                     #                 global value.
                                     #   merit tail -> conditional on the
                                     #                 highest logged template
                                     #                 target; target coverage
                                     #                 and drift are shown.
                                     #                 A shape mismatch is not
                                     #                 proof of missed
                                     #                 candidates, since the log
                                     #                 has no eligible-work
                                     #                 denominator.
                                     #   records    -> counted per DISTINCT
                                     #                 gap length (the site takes
                                     #                 one per length), with rows
                                     #                 inside the table's
                                     #                 4-decimal granularity
                                     #                 reported as TIE, never as a
                                     #                 record, and a measured
                                     #                 records-per-hour yield.
scripts/records_report.py --figsize 10,11 --dpi 130 --plot web.png
                                     # a narrower canvas with the same font
                                     # size: for a fixed-width audience (a
                                     # ~900 px web column) the default 15,16
                                     # canvas scales its labels past
                                     # legibility.  Defaults: 15,16 and 110.
scripts/records_report.py --since 2026-09-19T12:00 --until 2026-09-19T18:00
                                     # a window; ALSO turns "nothing found"
                                     # into a 95% rate upper bound (3.0/span)
scripts/records_report.py --log old.log --share-target 15.772589 --top 10
scripts/records_report.py --selftest   # verify the tool itself on a synthetic
                                     # log with a known distribution (sigma 1.2)

# ── Regenerate the site's per-year blockchain charts ──────────────────
# The Gapcoin site renders one difficulty chart and one speed chart per year as
# Jekyll collection items with an inline csvdata of one sample per day.  The
# upstream 2014-2021 items were scraped from a live node; this tool rebuilds the
# same series from gapchain.sqlite3, so the charts can be kept current with no
# node running.
#
# Sampling convention, which is what makes the new items comparable with the
# old ones: the FIRST block at or after 00:00 UTC of each day, because a
# block's stored difficulty is the difficulty in force when it was mined.
# Checked against the upstream 2021 difficulty item over its 74 days: mean
# difference -0.007 merit, median absolute difference 0.011.  The speed series
# is the MEDIAN of primesps over the day's blocks instead of a single sample
# (same quantity -- 0.998 of upstream -- with less per-block noise), and it is
# drawn on a log axis because the value spans four decades.
#
# A day with no block produces no sample, not a carried-forward value: the
# chain's real stops (2024-07-28 -> 08-03, 2025-12-25 -> 2026-01-04) have to
# stay visible as holes instead of being smoothed away.
scripts/chain_daily_series.py --from-year 2022 --to-year 2026 \
        --upto 2026-12-06 --out ~/Git/benxy031.github.io
                                     # writes _diffgraphs/ and _hashgraphs/
scripts/chain_daily_series.py --year 2021 --out SITE \
        --filename-suffix=-full --title-suffix=" (full year, from the chain table)"
                                     # a second chart of a year that already
                                     # has one, without overwriting it
scripts/chain_daily_series.py --year 2026 --kind hash --out SITE --dry-run
                                     # --dry-run lists what would be written;
                                     # --kind diff|hash|both (default both)

# ── Compare record logs ACROSS runs, by CRT shift ─────────────────────
# records_report.py answers for ONE log.  This one reads a whole directory of
# them and asks which cover shape produces the fattest merit tail, with error
# bars: every file is normalised at its own logged template target m0 (the
# censoring boundary), so runs at different network difficulty are comparable.
# It prints per-run and per-shift tables (N, rate, sigma_eff, observed/HL at
# m0+5 / +7 / +9) and writes a 4-panel PNG:
#   A  the best run's conditional survival vs the HL 4-parameter law and its
#      own exponential fit, with exact Poisson bars;
#   B  observed/HL ratio per shift on an EXCESS axis (m - m0), so anchors
#      do not skew the comparison;
#   C  measured tail scale sigma_eff per shift against sigma_nat;
#   D  the best run's best-so-far curve against the median maximum expected
#      from k draws, at its own sigma and at HL's (was the record luck?).
# The reference is hl_natural.py: c1,c2 exact to g=90090, c3 sampled power
# law, c4 fitted -- the four parameters.  A ratio above 1 is descriptive, not
# a controlled cover-gain measurement (the log has no eligible-work
# denominator).
scripts/fleet_runs_compare.py data/fleet_miner_logs \
        --out data/fleet_reports/hl_4param_compare.png
                                     # --min-n 300 (default) drops runs too
                                     # short to fit a tail; --best NAME picks
                                     # the panel-A/D run instead of the one
                                     # with the highest single merit;
                                     # --figsize W,H and --dpi (default
                                     # 15.5,11 and 115) size the canvas --
                                     # 10,8 /dpi 130 for a ~900 px column

# ── Did our block actually reach the chain? (pool mode) ─────────────
# A block is valid only for the TEMPLATE it was mined on, so the miner logs the
# template identity at submit time (`status=submitted template_prevhash=...
# template_time=... template_merit=...`).  This audit reads that back and asks the
# local node what happened: built, lost to a stale template, or lost with a fresh
# template (i.e. the pool never landed a valid block).  Needs a synced node.
PATH=$HOME/Git/gapcoin-core/src:$PATH scripts/pool_block_audit.py
PATH=$HOME/Git/gapcoin-core/src:$PATH scripts/pool_block_audit.py --selftest
                                     # replays the 2026-09-19 cases whose
                                     # answers are known: 4 built, 3 lost
```

## GPU acceleration (CUDA)

Optional. Build with the fast [CGBN](https://github.com/NVlabs/CGBN) kernel
(auto-cloned into `tools/cgbn/` on first build):

```bash
make clean && make WITH_CUDA=1 WITH_CGBN_FERMAT=1
# GPU_BITS default is 2048 (32 limbs) = h256 256 bits + shift 1792, the widest
# CGBN wide instances accept TPI 4/8/16/32 (see GPU_FERMAT_TPI below).
# AL=5/10 use fixed unpadded TPI=2/4 respectively; AL=24/28 use the scalar
# kernel. A smaller
# GPU_BITS build rejects the shifts above GPU_BITS-256.
# Beyond the mining shifts: GPU_BITS=4096 adds AL=40/48/64 (2560/3072/4096-bit)
# and GPU_BITS=8192 adds AL=96/128 (6144/8192-bit), all at fixed TPI=8.  These
# are for bulk base-2 MR on numbers the miner never sees (e.g. auditing an
# external gap list's interiors); measured 2026-12-01 on an RTX 3070 with
# bin/bench_fermat <AL> 4096 10: AL=32 (2048-bit) 107,031 tests/s,
# AL=40 56,529, AL=48 35,457, AL=64 15,621, AL=96 3,898, AL=128 1,849
# (8192-bit, 2,466 digits) - i.e. 1,600-25,000x the standalone GpuVerify
# kernel at the same widths, and 0 mismatches / 0 false negatives vs GMP at
# every one of those widths in ./bin/test_gpu_fermat.
# verify the kernel against CPU/GMP ground truth (must show 0 mismatches):
./bin/test_gpu_fermat
# Width-selection and adapter checks only (default: run the full suite):
GPU_FERMAT_TPI=8 ./bin/test_gpu_fermat --width-only
```

Build flags are tracked: `build/.build_flags` records the compiler and flag
set, and every object depends on it, so changing `WITH_CUDA`,
`WITH_CGBN_FERMAT`, `GPU_BITS` or `CUDA_ARCH` recompiles everything instead of
relinking stale objects (the first build after such a change is a full one).
Always pass the same flags to every `make` invocation, including `make test`.

Check the kernel banner on stderr. The CGBN build prints
`GPU Fermat: CGBN kernel active (AL=12, 768-bit, TPI=4)`. A binary built
without `WITH_CGBN_FERMAT=1` prints
`GPU Fermat: WARNING scalar kernel active ... built WITHOUT WITH_CGBN_FERMAT=1`
and runs the MR test far slower. Measured 2026-10-30 on an RTX 3070 with
`--gap-hunt`: 1060 vs 8141 win/s at shift507, and 1295 vs 8798 win/s at
shift450. A CGBN build that has no CGBN case for the active width (AL=24/28 or an
unsupported odd AL), or that runs with `GPU_FERMAT_NO_CGBN` set, prints
`GPU Fermat: scalar kernel active (AL=.., ...; no CGBN case ...)` once instead.

A native **Windows** build (nvcc + MSVC producing `bin/gapgpu.dll` for the GPU
side, MinGW-w64 for the host and tests, no WSL) is documented in
[`README_WINDOWS.md`](README_WINDOWS.md); the Linux Makefile is unaffected.

Then enable it in the live pipeline with `--enable-gpu-fermat`; the CUDA
base-2 Miller-Rabin test becomes the primality filter and the CPU Euler test is
skipped. Candidates are batched across windows before each GPU call to amortize
the kernel launch (a single window is far too small).

The active limb count is rounded up to a supported width: CGBN uses
`2, 4, 5, 6, 8, 10, 12, 16, 20, 32` limbs; `24/28` use the scalar
kernel because their CGBN AoS path is not reliable. The 2048-bit (AL=32)
kernel is reported as CGBN and follows the same batch-layout setting as
the other CGBN widths: `GPU_FERMAT_CGBN_SOA=1` (default) packs SoA, while
`0` uses AoS. To test the latter:

```bash
make WITH_CUDA=1 WITH_CGBN_FERMAT=1 bin/bench_fermat
GPU_FERMAT_CGBN_SOA=0 ./bin/bench_fermat 32 20000 12
```

By default, candidates
that fit use the unpadded **320-bit/TPI=2** or **640-bit/TPI=4** instances
instead of padding to 384 or 768 bits. The miner accounts for its complete
window and CRT period, and the hunt accounts for its anchor and walk; an
out-of-range miner window falls back to CPU, while the hunt exits nonzero and,
when `--gap-hunt-state` is set, checkpoints the earliest unprocessed window
for replay. A failed hunt state
write is also reported as a nonzero exit. The startup line shows
the nominal candidate bits, the conservative bound and the selected kernel.
On the dev RTX 3070,
same-candidate ABBA kernel tests at batch 32768 measured 311-bit candidates
at 9.43 → 15.45 million/s and 514-bit candidates at 2.54 → 3.48 million/s;
these are kernel rates, not claims about whole-miner speed. Smaller batches
can behave differently.

End-to-end, same-binary ABBA tests on the dev RTX 3070 measured:

| Pipeline and configuration | Previous width | Narrow width |
| --- | ---: | ---: |
| Hunt, shift258, min-merit 10 | 7,787 windows/s | 9,997 windows/s (+28.4%) |
| Fused CRT miner, shift258, 4 workers, batch 1024, sieve 11M | 31,425 windows/s | 37,632 windows/s (+19.8%) |
| Non-CRT miner, shift55, 4 workers, sieve 5M | 265 windows/s | 446 windows/s (+68.4%) |

The hunt arms each scanned 120,832 windows and emitted the same 817 gaps.
The miner measurements used a local mock pool with submission disabled.
With the actual automatic CRT batch settings, one comparison measured
30,771 vs 36,922 windows/s; the narrower buffers allowed batch 2048 rather
than the previous VRAM-clamped 1024. Results depend on GPU, CPU and geometry.

At shift55 the non-CRT automatic sieve default remains about 19.9M. With the
new 320-bit kernel, a separate ABBA test on this machine measured 330 vs 468
windows/s in the second 30-second tick for sieve 19.9M vs 5M. The default has
not been retuned for other hardware; the older depth recommendation in the
options table was measured with the padded kernel. An explicit local tuning
example is:

```bash
./bin/gapminer --shift 55 --threads 4 --enable-gpu-fermat --sieve-primes 5000000
```

Set `GPU_FERMAT_NARROW_WIDTHS=0` to restore the previous 384/768-bit dispatch
when the build's `GPU_BITS` capacity allows it:

```bash
GPU_FERMAT_NARROW_WIDTHS=0 ./bin/gapminer --shift 55 --enable-gpu-fermat
```

```bash
# GPU-accelerated dry-run
./bin/gapminer --threads 1 --shift 26 --enable-gpu-fermat
```

Two environment variables control an *experimental* GPU bitmap sieve (the
residue-marking step also moves to the GPU). It is **off by default** and is
only worth trying on multi-GPU hosts:

```bash
GPU_SIEVE=1 GPU_SIEVE_BATCH=16 ./bin/gapminer --threads 1 --shift 26 --enable-gpu-fermat
```

GPU odd-slot marking uses exact modular halving to find the first multiple:
for `x = -remainder mod p`, the slot is
`(x >> 1) + (x odd ? (p >> 1) + 1 : 0)`. This replaces inverse-by-two
products and their modular divisions across the batch, row, pair and folded
paths, without changing defaults or the marked set for normal sieve primes.
It also fixes product overflow for wide divisors in the host-residue API:
with `p=2^61-1`, a first hit at slot 8 previously marked slot 0 instead.
This does not extend the range of the separate raw-base residue-reduction
kernels.

On the dev RTX 3070, ABBA runs of `bench_mark --primes 150000 --rows 8
--window 17916 --iters 300 --chunks 5` measured row-mark kernel means
196.71 -> 190.34 us (3.2% less time), and full row-mark API means
235.89 -> 225.44 us (4.4% less time). These are isolated marking
measurements, **not** a claim of the same gain in mining throughput.

A third variable, `FUSED_GPU`, runs the whole CRT window pipeline on the GPU:
residue computation, bitmap marking, survivor extraction/packing and the
Miller-Rabin kernel all stay in device memory (no bitmap/candidate H2D/D2H
round-trips). The pipeline is **asynchronous and double-buffered**: two
windows are in flight (ping-pong bitmaps/candidate buffers and the two
Fermat slots), the MR kernel overlaps the next window's mark+extract, and
extraction is an ordered single-block stream compaction so the host never
sorts `(offset, is_prime)` pairs. It implies `GPU_SIEVE`, is **off by
default**, and falls back to the hybrid sieve + H2D path on any CUDA error:

```bash
FUSED_GPU=1 GPU_SIEVE=1 ./bin/gapminer --crt-file data/crt/m23/shift450_p67_strong_m23.txt --threads 8 --enable-gpu-fermat
```

An experimental `GPU_SIEVE_PAIR=1` variant batch-marks **two** windows with
one kernel (each into its own ping-pong bitmap), halving mark kernel
launches and stream syncs per window. Measured on the dev host (RTX 3070,
8 workers, one GPU): **-58% throughput** (shift258: 1262 vs 3022 win/s) —
the monolithic 2-window kernel starves the small extract/MR kernels at the
GPU scheduler, producing 2-50 ms stalls in `cudaEventSynchronize`. It is
**off by default** and kept as a benchmark-gated experiment (see
`GPU_SIEVE_PAIR` in the environment table).

A fourth variable, `HALF_CLASS`, enables the *two-pass half-class scan*: only
the 8 visible residue classes coprime to 60 (`1,7,11,13,17,19,23,29 mod 60`)
are sieved and primality-tested, which halves the Miller-Rabin candidate
load.  The hidden classes (`31,37,41,43,47,49,53,59 mod 60`) are never
scanned normally; instead, every visible gap that meets the merit threshold
is verified on demand (its interior is mini-sieved in the hidden classes and
MR-tested), so no true qualifying gap can be missed — a hidden endpoint only
enlarges the visible gap, which then still exceeds the threshold.
Verification events are rare (rate ≈ qualifying-gap rate), so the cost is
negligible.  The gap-distribution health histogram is disabled in this mode
(visible gaps are not consecutive-prime gaps), and
`candidates_generated`/`candidates_tested` in the rolling stats count
visible-class candidates only.

In CRT mode `HALF_CLASS` also works: the covering template pre-filters the
on-demand verification (CPU-only measured on shift509: 20 → 28 win/s, +40%).
**RE-MEASURED on the current fused chain (2026-09-28): HALF_CLASS is a
REGRESSION — do not enable it on the mining fleet.**  Shift509
`p74_covermax_m38` fused: 12,667 → 10,650 win/s (−16%; −11% at the live
threshold); shift720 `p98_lex_m45`: 7,066 → 5,457 (−23%).  Root cause:
`candidates/window` is UNCHANGED (70.6 → 71.7; 85.9 → 86.8) — in the
stop-at-first-pair chain the visible gap closes ~2× farther away, so
halving the visible-class density keeps the MR test count the same while
the longer per-window scan costs extra sieve/mark work.  The historic
"+14.6% fused" figure (1647 → 1888 win/s) predates the chain rework and is
superseded.  The back-lookahead region is scanned
in ALL classes so its primes anchor the prefix chain directly; the terminal
pair (last back prime → first visible prime) is resolved only when its merit
can qualify:

```bash
HALF_CLASS=1 ./bin/gapminer --threads 8 --shift 55 --enable-gpu-fermat
HALF_CLASS=1 FUSED_GPU=1 GPU_SIEVE=1 ./bin/gapminer --crt-file data/crt/m23/shift509_p74_strong_m32.txt --threads 8 --enable-gpu-fermat
```

### CPU primality filter (ported fixed-limb Montgomery path)

The CPU-only primality filter was ported from cpugapminer: `primality_limbs`
implements base-2 Fermat and Euler–Plumb tests over fixed-limb little-endian
CIOS Montgomery arithmetic with an ADX/BMI2 (MULX + ADCX/ADOX) inner loop,
runtime CPUID detection and a portable fallback (`new_src/primality_limbs.{c,h}`,
ported and refactored — dead bucket-layer variants dropped, 4-bit fixed-window
exponentiation, exact-per-limb-count specializations for 2..20 limbs).

Measured on the dev host (GMP 6.x, modern x86-64) GMP's hand-tuned assembly is
faster at every width (311/765/1280-bit), so **GMP stays the default**. The
limb path is opt-in via `GAPMINER_CPU_LIMBS=1` for hosts where GMP's tuned asm
is unavailable or slower (its original cpugapminer target). The path is
verified against GMP by `./bin/test_primality` (limb-vs-GMP cross-check on
random candidates for limb counts 2..12).

```bash
GAPMINER_CPU_LIMBS=1 ./bin/gapminer --crt-file data/crt/m23/shift509_p74_strong_m32.txt --threads 2
```

The RPC thread polls the node for a new block template every **500 ms**
(average new-block detection latency ≈ 0.25 s, ~0.2% of the ~118 s block
interval).

## The SOS kernel (AL=20)

`GPU_MR_KERNEL` selects the MR kernel. The third option, `sos`, is a
hand-generated **SOS Montgomery** core — separated operand scanning, one thread
per candidate, all 40 x 32-bit limbs in registers, inline PTX — that covers
**AL=20 (1280 bits)**, the shift 768-1023 end of the miner's range. It needs no
external headers, so it is part of every CUDA build with `GPU_NLIMBS >= 20`; the
generated core is `new_src/gpu/sos40_generated.cuh` and the kernel plus test is
`new_src/gpu/gpu_sos_mr.cuh`.

Why it exists: at 40 limbs CGBN spreads one candidate over TPI=4 lanes and the
one-thread-per-candidate CIOS shape runs out of registers (`cios_supports_al`
stops at AL=16 for exactly that reason), so before this kernel AL=20 had a
single arithmetic backend. SOS keeps the accumulator in registers (168
registers, 464 B stack) and squares with the upper triangle only — 820 products
instead of 1600 — which at this width beats CGBN outright.

**Which shifts use it.** Verified on the shipped binary with
`--shift N --enable-gpu-fermat` (the banner prints the chosen kernel): every
shift **≤ 767** lands on AL ≤ 16 and stays on CGBN (the tight candidate bound
puts shift 512 on AL=12 instead of AL=16); **768-1023** lands on AL=20, where
SOS is the candidate kernel; **1024** also stays on AL=20 now — the tight bound
is 1280 bits (`period <= 2^shift - interval`), so the old 1281-bit conservative
estimate that forced AL=24 and the scalar fallback no longer applies when the
CRT period leaves the scan interval headroom.  Outside that condition the
conservative estimate is unchanged.

**It is selected by batch size as well as width, and the rule is not a single
threshold.** Both kernels quantise badly on a 46-SM card: each SM holds 5 CGBN
blocks of 32 candidates (a 7360-candidate wave) or 3 SOS blocks of 128
candidates (a 5888-candidate layer, 17664 per full wave), and a launch just past
a layer boundary spends a second, mostly empty layer on a few SMs.  Measured at
AL=20 on the RTX 3070, 2026-12-15, `bin/bench_fermat 20 <batch> 15`,
candidates/s, CGBN -> SOS:

| batch | CGBN | SOS | picked |
|---|---|---|---|
| 4 000 | 352k | 342k | CGBN |
| 4 400 | 434k | 377k | CGBN |
| 4 500 | 316k | 386k | **SOS** |
| 5 500 | 430k | 466k | **SOS** |
| 5 888 | 452k | 489k | **SOS** |
| 6 000 | 383k | 348k | CGBN |
| 7 000 | 442k | 404k | CGBN |
| 7 360 | 465k | 427k | CGBN |
| 7 380 | 401k | 426k | **SOS** |
| 8 000 | 431k | 460k | **SOS** |
| 11 776 | 472k | **661k** | **SOS** |
| 32 000 | 478k | 594k | **SOS** |
| 160 000 | 487k | 660k | **SOS** |

So `launch_fermat` runs SOS when `count > 7360` (CGBN has spilled past its
5-block wave) or when `count` is in `(4416, 5888]` (CGBN has spilled past its
3-block layer while SOS still fits its first); otherwise CGBN.  This also keeps
the plain non-fused path on CGBN: it submits ~2000 candidates per call, where
SOS measured 2.2x slower when forced unconditionally at shift 1008 (3584 vs 7808
scans per 80 s), while with the rule the arms are identical (6784 vs 6784).  An
explicit `GPU_MR_KERNEL=sos` is a measurement override and skips the rule; the
startup banner states it (`SOS-EJ ... batch>7360 or (4416,5888] else CGBN`) and
the launcher logs once when the rule sends AL=20 to CGBN.

On the real miner at shift 1008 (`FUSED_GPU=1`, one worker, K=2048 from the VRAM
clamp, rounds of ~7800 candidates) the rule picks SOS.  On the shift 998 fused
job with `--threads 4` the VRAM clamp gives K=512 to three workers and the chain
submits rounds of 3072-4096 candidates, i.e. below 4416: CGBN, which is what
measured **1.6x faster** there (147,200 / 126,976 vs 79,360 / 79,872 scans per
90 s with SOS forced).

**Hunt (`--gap-hunt`) at shift 1017** lands on AL=20 too.  Its jump2 chain
submits one MR batch per round and the round size varies, so the rule is
evaluated per submit - both kernels work in the same walk: the shipped binary
at `data/crt/hunt/shift1017_p150_y24_m30.txt`, min-merit 20, logs `SOS kernel
active` for the large rounds and, for a 4368-candidate round, `batch 4368 is in
a CGBN-favoured band -> CGBN` + `CGBN kernel active`.  That mixed selection
measured **4521 / 4518 win_s_avg** (42 s arms) and 4486 (26 s arm), against
**4012** with `GPU_MR_KERNEL=sos` forced and **3755** with `GPU_MR_KERNEL=cgbn`
forced (fresh-state 26 s arms, 2026-12-16) - the band rule beats both pure
choices (+12% / +19%).  The earlier forced A/B on the same cover read 3916 /
4004 with SOS against 3681 / 3710 with CGBN (+7%), and the later numbers also
include the row-mark sieve fixes below.
Hunt covers at shifts 450/509/720/738 are AL=12/16 and stay on CGBN; shift 1784
is AL=32 (2048 bits, CGBN TPI=8), where no SOS core exists (both checked on the
shipped binary).  The miner shifts were verified the same way on the shipped
binary: 450 and 509 -> AL=12 CGBN TPI=4, 720 and 738 -> AL=16 CGBN TPI=4, 998
-> AL=20, where the 1-worker run submits batches of 6736 candidates - inside
the CGBN-favoured `(5888, 7360]` band, so the rule keeps CGBN and logs
`batch 6736 is in a CGBN-favoured band`; 1008/1017 -> AL=20 SOS above 7360.

It runs **Euler-Jacobi base 2** rather than Miller-Rabin base 2:
`2^((n-1)/2) mod n` must equal the Jacobi symbol `(2|n)`, i.e. `1` for
`n = ±1 (mod 8)` and `n-1` for `n = ±3 (mod 8)`. Same cost as Fermat base 2 and
**strictly stronger** — a number that passes Euler-Jacobi and fails base-2 MR
does not exist, so the candidate set reaching the BPSW confirmation can only
shrink and no prime can be lost. The reason it is not MR: MR keeps `Mont(1)`
live through the whole ladder, which at 40 limbs costs 40 more live registers
and pushed this kernel from 464 B to 816 B of stack (measured).

Measured on the RTX 3070, 2026-12-14, candidates 1273 bits (shift 1017), device
resident (the miner's own submit shape), GMP-verified with 0 mismatches:

| batch per submit | CGBN TPI=4 | SOS-EJ | gain |
|---|---|---|---|
| 8 000 (one fused flight: 8 windows x ~1000 survivors) | 2.273 us | **2.109 us** | +7.8% |
| 32 000 | 2.024 us | **1.718 us** | +17.8% |
| 128 000 | 1.959 us | **1.595 us** | +22.8% |
| 320 000 (`GPU_ADAPTER_MAX_BATCH`) | 1.960 us | **1.482 us** | +32.3% |

The same A/B through `bin/bench_fermat 20 <batch> 40` (which adds the H2D copy)
gives 419,495 -> 470,176 candidates/s at a 8000 batch (+12.1%) and
481,770 -> 613,303 at 32000 (+27.3%), and it also wins at a 128000 batch.

**ncu profile** (RTX 3070, AL=20, batch 8192 = 256 CGBN blocks / 64 SOS blocks,
`ncu --set full`, 2026-12-15):

| metric | CGBN TPI=4 | SOS-EJ |
|---|---|---|
| registers / thread | 94 | 168 |
| blocks per SM (register limit) | 5 | 3 |
| theoretical occupancy | 41.7% | 25.0% |
| achieved occupancy (batch 8192) | 31.1% | 12.4% |
| compute (SM) throughput | 73.2% | 59.9% |
| warp cycles per issued instruction | 10.06 | 4.37 |
| executed warp instructions | 2.195e9 | 1.598e9 |
| kernel duration (ncu-locked clocks) | 23.08 ms | 21.22 ms |

SOS executes 27% fewer instructions and its warps issue 2.3x more often, but it
runs at a third of CGBN's occupancy: at batch 8192 its 64 blocks fill only 0.46
of a wave on the 46-SM card.  That launch geometry - not just the per-candidate
cost - is why the selection is the band rule above rather than a single
"always SOS at AL=20" toggle.

**End to end on the real miner** (`FUSED_GPU=1`, shift 1008 cover, one worker,
90 s arms, ABBA, scans per arm): SOS 305,152 / 305,152 against CGBN 284,672 /
282,624, i.e. **+7.6% windows/s** with everything else identical (SOS was
forced in the A/B; the rounds here are ~7800 candidates, above the 7360
boundary, so the band rule now selects SOS by default on this path).  An
earlier comparison with the old fixed gate read 307,200 / 307,008 against
282,624 / 284,672 (+8.3%) for unconditionally forced SOS, so the gate costs
nothing here - the fused flight already reaches ~7800 candidates.
`./bin/test_gpu_fermat` covers it: `[TEST] SOS kernel at AL=20` checks 256
candidates (random full-width, real primes, `2^(b-1)+1`, `2^b-1`, partial top
limb) against an exact GMP Euler-Jacobi reference and asserts the
Euler-Jacobi-passes-implies-MR2-passes subset relation.

**Why the same core is NOT used at AL=12/16.** The 24- and 32-limb versions are
1.4-2.0x *slower* than CGBN, measured with a full occupancy sweep so this is not
a launch-bounds artefact: at 768 bits (AL=12, the width shift 509, i.e. 1987 of
the last 2000 blocks, lands on) `__launch_bounds__` configurations of 3/4/5/6/7/8/10
blocks per SM at 128/96/64/32 threads all land in 0.93-0.97 us per candidate
against CGBN TPI=4's 0.597 us at the same 8000 batch; at 1024 bits it is
0.40 us against CGBN's 0.80. The accumulator overhead that SOS pays per candidate
is amortised over 40 limbs but not over 24 or 32, and CGBN's 4-lane split
already keeps more independent chains in flight there. So AL=12/16 stay on CGBN
and only an explicit `GPU_MR_KERNEL=sos` (or a future wider core) changes that.

Rollback is one variable: `GPU_MR_KERNEL=cgbn` puts AL=20 back on CGBN. The
generator is vendored as `tools/gen-sos.py`; regenerate with
`python3 tools/gen-sos.py new_src/gpu/sos40_generated.cuh 40` and note the
output is deterministic (a regeneration reproduces the checked-in file byte for
byte — verified with sha256), then re-run `./bin/test_gpu_fermat` before
deploying. Do not hand-edit the generated file.

## GPU sieve row-batch marking (2026-12-15)

ncu profiles of the row-batch mark path on the shift-998 shape (`rows` 64, odd
window ~20915, 1.742M sieve primes; `bin/bench_mark --primes 1742000 --rows 64
--window 20915` and the miner itself, RTX 3070, ncu-locked clocks 1.46-1.49
GHz).  One `gpu_sieve_mark_rows_from_base` call marks a whole 64-row batch and
launches, in order: `gpu_sieve_rows_base_residues_kernel` (base mod p, step
cached, ~184 us), `gpu_sieve_rows_mark_prep_kernel` (row lattice descriptors,
3 us), `gpu_sieve_rows_mark_dense_split_kernel` (p <= window) and
`gpu_sieve_rows_mark_kernel` (p > window, sparse).

| kernel | before | after |
|---|---|---|
| sparse `gpu_sieve_rows_mark_kernel` | 480-570 us; 244 MB local loads + 136 MB local stores; 86.5M warp instructions; 10.03 active threads/warp; 784 B stack/thread | **189 us** (200 us inside the miner); 0 local traffic; 37.7M warp instructions; 31.99 threads/warp |
| `gpu_sieve_rows_mark_dense_split_kernel` | 370-456 us (4096 slots); 9.7M warp instructions; p=3 block tail: max SM active 549k cycles vs 150k average; 30.4M instructions at 1024 slots | **198 us** (4096 slots); 4.8M warp instructions; 22 regs; 64.6% achieved occupancy; now memory/atomic-bound (L1/TEX 64.6%, compute 9.9%, 36.8 warp cycles per instruction) |

**Sparse row walk.** `gpu_sieve_rows_mark_sparse_lattice` picks, per sparse
prime, the rows where the lattice node lands inside the window.  The old code
always ran a continued-fraction "next event" search whose backtracking stack
(3 x 64 entries) ptxas placed in local memory - 380 MB of local traffic per
launch on this shape, while at most 64 rows are walked anyway.  For
`n_rows <= 64` (`GPU_SIEVE_SPARSE_DIRECT_MAX`) it now walks the rows directly
with 32-bit decrements (pos, step, p and the window all fit in 32 bits in this
regime; the caller routes p >= 2^32 to the dense kernel).  The Euclid skip is
kept for `gap_hunt` row batches with more than 64 rows (`GAP_HUNT_ROWS` 128 or
256).

**Dense split.** `gpu_sieve_rows_mark_dense_split_kernel` (one work item per
(prime <= window, row, chunk)) computed its item index with 64-bit divisions
by `chunks` and `row_count`, its row offset with two more 64-bit modulos and
the first slot with a 64-bit division - about 308 instructions per item.  The
rewrite puts the chunk index in `blockIdx.y` (grid `(pair blocks, chunks)`), so
the per-prime descriptors are warp-uniform broadcasts; turns a power-of-two
`row_count` (64 in the mining path) into a shift/mask; and computes the row
offset and ceil-div with the existing Barrett reciprocal `inv_p`
(`gpu_sieve_fast_mod` / `gpu_sieve_ceil_div`).  That halves the instructions
(9.7M -> 4.8M at 4096 slots) and drops the kernel from 370-456 us to 198 us
(ncu); what remains is the bitmap atomics (L1/TEX throughput is now the top
limiter).

Isolated bench (`bin/bench_mark`, real API, boost clocks): the mark accounting
(dense split + sparse) 436 -> 343 us/call and the whole row-mark API 598 -> 505
us/call at the default 4096 slots; 2048: 340 -> 296 us, 1024: 315 -> 288 us,
512: 436 -> 319 us (mark kernel only; the best slot count at this geometry is
1024, the default stays 4096 because the shift-507 end-to-end data in the
`GPU_MARK_SPLIT_SLOTS` row still favours coarse chunks).  `tools/bench_mark.cu`
used to pass the prime table again as `inv_p` (harmless until this rewrite
started reading it); it now computes `floor((2^64-1)/p)` like the miner.  The
bit-exactness of both kernels is covered by `./bin/test_gpu_sieve` (odd/even
step parities, 16- and 7-row batches, forced 64-slot chunks, early-context and
selected-row paths - all pass).

**End to end.** Shift 998, 4 workers, live node, 46 s arms: 4454 win/s before
the dense-split rewrite (four arms, 4233-4727) and 4556 after (four arms,
4369-4743) - +2.3%, at the edge of the GPU power-cap arm spread.  The mark
kernels are only ~10% of the GPU-accounted time there (`GPU_SIEVE_TIMING`:
mark 8-12%, extract 12-19%, residues 8-12%, CGBN MR 306-341%), so the
kernel-level 2.6x speedup of the mark path translates to a small miner-level
gain.  The next-largest sieve consumers are `gpu_sieve_extract_fused_kernel`
(one launch per row, ~10 us each, 64 launches per batch) and the residue
kernels.

## A/B shift comparison

`scripts/ab_shift_compare.sh` runs two CRT shifts back-to-back (default:
`shift258_p43_strong_m40.txt` vs `shift998_p128_strong_m40.txt` — same
covering generation, merit-40 "strong" files), parses the final
`ROLLING STATS` block of each run, and prints `accepted/hour` and
`candidates/hour` for both. Runs are **dry-run by default** — set
`COINBASE_HEX` to your payout script to enable real submissions:

```bash
DURATION=3600 ITERATIONS=2 COINBASE_HEX=76a914<20-byte-hash160>88ac \
  ./scripts/ab_shift_compare.sh
```

Duration is per single-shift run (`3600` s default); iteration order
alternates to cancel difficulty drift. Results land in
`/tmp/ab_shift_results.tsv` (`OUT=`), logs in `/tmp/ab_shift_logs`
(`LOGDIR=`). Treat runs with <5 merit candidates as noisy (Poisson).

## GAP_HUNT — head-to-head vs Seth Troisi's prime-gap-gpu

`scripts/hunt_gpu_bench.sh [SECS] [MERIT]` runs the primorial-hunt class on one
GPU for the same wall time: arm A = Seth Troisi's `prime-gap-gpu`
(`/tmp/gpugpu/gap_search_primorial`, build `make ARCH=sm_86 BITS=1024
CC=g++-13 NVCC="nvcc -ccbin g++-13"` - building with mixed gcc 15/13 host
compilers makes `std::format` crash in the testing thread), arm B =
`bin/gapminer --gap-hunt` with the fleet CRT file
(`data/crt/m23/shift450_p67_covermax_m30.txt`).  The anchor semantics differ
(his: every `m` around `m·491#/210` - a complete sweep; ours: CRT-cover
survivors of a 442-bit primorial interval - a biased sampler whose cover
boosts the endpoints), so the comparison metric is the hunt-relevant one:
**gaps with merit ≥ M found per second** on the same card.  Measured
2026-10-10, RTX 3070, merit ≥ 10, 420 s per arm: **Seth 95.5 finds/s vs our
67.7 finds/s (deduplicated)** - the tools are within ~30 % at this threshold,
and ours is a covered sampler (higher merit-per-candidate, skips candidates),
so the per-candidate comparison is even closer.  His `--minc` is one work
unit: 200M never finishes its sieve phase in a 7-minute arm, 20M does.
Raw record: `data/hunt_gpu_bench_results.txt`.  Needs the GPU to itself.

## GAP_HUNT — primorial (m·P#/d) shape vs our optimized cover

`scripts/ab_cover_primorial.sh <reference-cover>` answers "should the hunt
grow a primorial mode?" before any mode code exists: it runs the SAME walk
(same geometry, deep sieve, MR kernel and anchor) over covers that differ only
in the residue column.  Arms: `ref` (the cover as given), `rand` (random
residues over the same primes - the null), `prim` (every covered prime carries
one shared class, so the base is `0 mod p` for the whole set, i.e. his
`m·491#/d` centre with `d = 1`) and `prim_d210` (the same with 3,5,7 dropped -
his `-d 210`, where the small primes divide the divisor instead of covering).
Twins are built with `tools/cover_variants.py` from the reference's own
`n_primes`/`shift`/`merit`, and the prime lists are diffed first: a reference
that is not the first N primes is rejected rather than silently confounded.

Each arm is a fresh walk from `k = 0` for `GAP_HUNT_KMAX` windows (whole walk
batches, ABBA order), so every arm scans the same `k` range and the gap set is
deterministic - only the wall time carries noise.  The metric is verified gaps
per second at the same `--gap-hunt-min-merit M`; `M` is a work parameter (it
sets the jump2 chain stop distance), so each `M` needs its own arms.

```sh
WINDOWS=409600 MERITS="16" PASSES=2 \
    scripts/ab_cover_primorial.sh data/crt/m23/shift450_p67_covermax_m30.txt
```

(The bare `scripts/ab_cover_primorial.sh <cover>` default is 102400 windows at
m12 and m16, two ABBA passes - about 4 minutes on a 3070.)

Env: `WINDOWS` (default 102400, multiple of the 1024-window walk batch; fewer
windows give no m16 signal at all - 20480 returned 0 gaps for every arm),
`MERITS` (default `"12 16"`), `PASSES` (default 2), `DEV` (default 0), `OUT`
(default `/tmp/ab_cover_primorial`), `VARIANTS`, `RAND_SEED`,
`RECORD=1` to append to `data/ab_cover_primorial_results.txt`.
Error bars are Poisson on the deduplicated gap count, which overstates the
spatial variance of a quasi-random walk - read them as a floor.  Needs the GPU
to itself.

Measured 2026-12-01, devbox RTX 3070, `shift450_p67_covermax_m30.txt`
(67 primes, `gap_target` 14681, window 29362), gaps found per arm.  The table
below is on the pre-2026-12-01 (legacy) scan geometry, which is what the
numbers in `data/hunt_gpu_bench_results.txt` also used; re-running under the
introduced-below scan rule keeps the ranking and sharpens it (m12, 102400
windows: ref 221, rand 29, prim 11, prim_d210 17).

| arm | survivors | m12 | m14 | m16 (409600 win) | m18 |
|---|---|---|---|---|---|
| `ref` (cover_max) | 1101 | 239 | 54 | 50 | 3 |
| `rand` | 1385 | 51 | 7 | 6 | 0 |
| `prim` (d=1) | 1651 | 30 | 2 | 0 | 0 |
| `prim_d210` | 3356 | 25 | 2 | 1 | 0 |

m12/m14/m18 are 102400 windows, one pass; m16 is 409600 windows, two ABBA
passes.  Every arm returned the identical count in both m16 passes (50/50,
6/6, 0/0, 1/1) and win/s repeated within 1 %, i.e. the walk is deterministic
in `k`: these are cover-quality differences, not sampling noise.  At m16 that
is **ref 1.00 gaps/s vs rand 0.12 (x0.12 +- 0.05) vs prim 0.00 vs prim_d210
0.02 (x0.02 +- 0.02)**, while the primorial arms are slightly FASTER per
window (8476 vs 8256 win/s) - their loss is cover quality, not throughput.
The 102400-window default reproduces the same ordering at both thresholds
(m12 239/51/30/25, m16 14/1/0/0).

Two readings, both consistent with the table: cover_max's gain is *placement*,
not survivor count (`rand` carries MORE survivors, 1385 vs 1101, and still
loses 8x at m16), and the primorial shape is worse than random placement at
every threshold where both were measured.

The same script on the fleet's record-hunt geometry
(`shift1017_p130_lex_m30.txt`, 130 primes) is even more one-sided: 4096
windows at m10 gave **ref 83 gaps vs `prim` 1 (x0.01)**, with `prim` running
faster (971 vs 812 win/s) and carrying 2777 survivors against 1563.  Both
shifts therefore agree: the primorial class is a weaker cover, not a faster
search.  The likely reason (inference, not measured): his shape guarantees a
long composite run only around one centre - `cover_variants` reports a longest
covered run of 335 inside a 29362-offset window for `prim` - while a merit-16
gap needs ~7800 consecutive adders, so the centre buys nothing at that length
and the 50 % heavier survivor set costs extra MR.  `cover_max` instead fills
the whole designed `[1, gap_target)` region (92.5 % of it).

Consequence: a primorial hunt mode would run this same walk on this same
hardware, so it cannot win where its cover loses by an order of magnitude - the
answer to "should we add an m*P#/d mode" is no, on the devbox geometry.
Caveats still open: the record-hunt threshold m20 is below the resolution of
this test at shift 450 (204800 windows gave 0 gaps for BOTH `ref` and `prim`,
and m18 is the deepest threshold with >1 event per 100k windows, so m20 here
is uninformative rather than evidence for the primorial shape), and a larger
shift shrinks `back_limit` relative to the window.  Re-run with
`MERITS`/`WINDOWS` on the cover that is actually deployed before rejecting a
mode for a specific shift.

## GAP_HUNT — scan length (2026-12-01)

The hunt scans `[b_k - back_limit, b_k - back_limit + interval)` per window.
Only the designed region `[1, gap_target)` of the file's window is prime-poor;
everything past it is covered at the natural density.  The geometry used to
scan `2*gap_target + 24*logbase` on top of `back_limit`, i.e. the designed
region plus a second, undesigned copy of it plus a 24-spacing extension.
Measured 2026-12-01 (devbox RTX 3070, fixed `GAP_HUNT_KMAX` ranges, 2 ABBA
passes, `bin/test_gap_hunt` bad=0 on the emitted sets):

| cover / threshold | interval | gaps/s | best merit |
|---|---|---|---|
| `shift450_p67_covermax_m30`, m16 | 45202 -> 27579 | 1.14 -> **1.50** (x1.32) | 19.15 (same) |
| `shift450_p67_covermax_m30`, m12 | 45202 -> 27579 | 14.7 -> **19.6** (x1.33) | 19.15 (same) |
| `shift1017_p130_lex_m30`, m10 (81920 win) | 78215 -> 46443 | 19.1 -> **25.7** (x1.35) | 24.11 (same) |

The second half of the window and the extension are not just less productive
per adder, they are nearly empty: at shift1017 the 24-spacing extension carried
**3.6 % of the gaps at mean merit 10.8 (max 12.9) for 27 % of the work**.  The
new default keeps the whole designed region plus 18 spacings of room to close
a long gap (`interval = back_limit + gap_target + 18*logbase`, or
`ceil(min_merit*logbase) + 2*logbase` when that is longer).  On the same 81920
windows and gate the tail is untouched:

| threshold | new | legacy | kept | rate ratio |
|---|---|---|---|---|
| m>=10 | 1709 | 1862 | 91.8 % | x1.35 |
| m>=12 | 394 | 411 | 95.9 % | x1.41 |
| m>=14 | 111 | 111 | **100 %** | **x1.47** |
| m>=16 | 34 | 34 | **100 %** | **x1.47** |
| m>=18 | 12 | 12 | **100 %** | **x1.47** |
| m>=20 | 3 | 3 | **100 %** | **x1.47** |

i.e. the trim costs only short gaps near the gate and pays ~1.35-1.47x in
volume at every threshold at or above merit 14, with the top three merits and
the emitted set a strict subset of the old one (0 new-only gaps across all
arms).  This is the same principle the miner has always used - `worker_gpu.c`
sizes each CRT window as `2 * needed_gap` at the LIVE merit, not at the file's
design merit - so the hunt was the only path still scanning the design
geometry regardless of the threshold it was asked for.  Aggressive trims are
*not* safe: `GAP_HUNT_SCAN=<gap_target>` reaches x1.5-1.6 but a merit-17.5
gap that starts late in the designed region can no longer close (measured:
1 of 5 m>=16 events survived at shift1017), so 18 spacings of room is the
documented compromise.

- **Hunt yield is a steep function of the odd-offset survivor count.**  The
  walk only ever tests ODD offsets (an even offset added to an even base is an
  even number), so the quantity that matters is the number of odd offsets the
  cover leaves uncovered over the *whole scanned span*, not the file's
  `n_candidates` (which some files compute over the designed region only).
  Measured 2026-12-01 at shift450/p67, merit 16, 204800 windows per cover, two
  independent k-ranges each (`test_gap_hunt` clean):

  | cover | odd survivors [1,23489] | gaps found | gaps per 100k windows |
  |---|---|---|---|
  | `shift450_p67_covermax_m30` | 1932 | 25 | 12.2 |
  | `shift450_p67_strong_m31` | 1970 (+2.0 %) | 22 | 10.7 |
  | new optimize-from-scratch run | 2176 (+12.6 %) | 2 | 1.0 |
  | random residues, same primes | 2261 (+17.0 %) | 3 | 1.5 |

  A 2 % difference in survivor count is mild (12 %), but 13 % costs an order of
  magnitude - so the incumbent cover's count is close to a cliff and any
  replacement must be measured, not argued from its optimizer score.
- **`cover_max`'s objective is NOT the walker's pattern.**  It marks
  `t ≡ -(file o) (mod p)` while `crt_runtime` marks `t ≡ (file o + adj) (mod p)`
  with `adj` the parity of the CRT solution, so the file it writes delivers the
  optimized cover shifted by up to one class.  Because only odd offsets are
  tested, that is a parity change, not a translation: the same p67/shift450
  residues measure **1102 odd survivors with `adj=1` and 1368 with `adj=0`** on
  `[1,14681]`.  Two attempts to optimize directly for the hunt (an odd-only
  objective, and optimizing over the whole scanned span) both produced covers
  that scored better in the tool and measured **2 gaps vs 25** in the walk, so
  the tool change was reverted rather than shipped.  Anyone touching
  `cover_max` should first make its marking convention match `crt_runtime`
  (compute `adj`, mark `o+adj`) and then re-measure - a cover is only as good
  as the pattern it actually delivers.  (2026-12-09: the GAP_HUNT yield model,
  `cover_max --yield-merits` / `--optimize-yield` and `gen_crt
  --ctr-yield-merits`, does exactly that - it scores the walker's own
  `t == c+1 (mod p)` pattern over the whole scanned span, odd offsets only -
  and its covers were re-measured on the GPU; see the section below.)
- **A mining-certified cover is not automatically a hunt cover.**  The
  certificate optimises survivors per covered adder, but a hunt also needs the
  designed region to be long enough to close the gap it is hunting.  Measured
  at shift720 (16384 windows, m16, dev 3070): the coverage-certified
  `shift720_p98_covermax_m23.txt` (gap_target 15560 = 1.15x the m16 gap) finds
  **0.34 gaps/s**, while `shift720_p98_covermax_m30.txt` (gap_target 20296,
  identical residues to `lex_m30`) finds **2.08** - 6x more; at m20 over 131072
  windows the same file measures 0.112 gaps/s (best merit 21.16) against 0.046
  (m40) and 0.044 (m45).  Rule of thumb: hunt with a cover whose design merit
  exceeds the report threshold by a comfortable margin (~30 works at m16-m20).
- `GAP_HUNT_GEOM=legacy` restores the pre-2026-12-01 geometry exactly
  (`interval = back_limit + 2*gap_target + 24*logbase`) - use it for work that
  needs the old sampling geometry, e.g. comparing gap distributions with data
  collected before this date.
- `GAP_HUNT_SCAN=<adders>` overrides the span in either mode (1024..4*window);
  the aggressive x1.5-1.6 figure is `GAP_HUNT_SCAN=14681` on the p67 file.
- `GAP_HUNT_EXT=<logbase units>` adds an extension past the span (default 0;
  24 under `legacy`).
- The deeper hunt sieve still pays under the shorter scan: shift1017/m10 with
  40960 windows, `--sieve-primes 10000000` measures 1319.8 vs 1235.1 win/s at
  2M (+6.9 %, identical gap set), so the fleet recommendation to pass
  `--sieve-primes 10000000` at shift1017 stands.  Going deeper does NOT: at
  shift450/p67 10M measures 10167 and 32M 6763 win/s against 2M's 12231, because
  the hunt streams one residue triple per sieve prime per window, so the table
  traffic (not the marking work) is what a deep sieve costs.
- **MR flight size now follows the geometry** (same 2026-12-01 pass).  With the
  shorter scan a window is cheaper, so a fixed K=1024 flight no longer amortizes
  the per-round floor at long arithmetic: shift1017/p130 m10 measures **K=1024
  1230 -> K=2048 1361 -> K=4096 1429-1440 win/s (+16.5 %)**, shift720/p98 m16
  **4466 -> 4936 -> 4965 (+11.2 %)**, shift1008/p129 m16 **2648 -> 3078 (+16.2 %)**,
  while shift450/p67 m16 prefers 1024 (12238 vs 12006 at 4096, -1.9 %).  The
  default is therefore derived from `logbase` (>= 800 -> 4096, >= 600 -> 2048,
  else 1024) and `GAP_HUNT_BATCH` still pins it; the gap set is identical at
  every K in every arm above (`test_gap_hunt` bad=0 on 854 gaps at K=4096).

## GAP_HUNT — hunt-only covers and the yield objective (2026-12-09)

Full report: `docs/COVER_HUNT_YIELD.md`.  Three findings, all for the hunt only
(mining covers are untouched and their density is saturated):

1. **Prime budget.**  A block cover keeps `primorial < 2^shift` because of
   `nAdd`; the hunt walks `b_k = b0 + k*P` and only needs
   `log2(P) <= shift + 191` (every `k < 2^64` then stays inside `256+shift`
   bits: same GPU width, same kernel): 90 primes instead of 67 at shift 450,
   150 instead of 130 at 1017, 226 instead of 207 at 1784.  The miner refuses
   such a file at load (`GAP_HUNT-only cover`).
2. **Yield model.**  The walker's per-window yield is
   `Y(g) = q * SUM_a (1-q)^S(a,a+g)` over its real scan (uncovered odd offsets
   `a` in `[-back_limit, gap_target + 18*logbase)`, `q = prod p/(p-1) / ln N`,
   `S` = uncovered offsets inside the gap).  It reproduces the measured gaps
   per window to a few % from merit 10 to 20 on every cover checked (shifts
   450/507/1017/1784, current and legacy scan, random to optimized residues;
   e.g. 29.06 vs 29.07 gaps/1000 windows for `shift1017_p130_covermax_m30` over
   1.47M windows, 110 vs 114 gaps >= m21 for `shift1784_p207_strong_m30` over
   7.66M).  `bin/cover_max --file F --yield-merits ...` prints it.
3. **Yield objective.**  The candidate count is the wrong target: the yield is
   carried by the sparsest gap-length stretches over the whole scan (including
   the back region), not by the average density.  Extending the ILS-optimized
   fleet cover to the hunt budget and annealing for `-SUM ln Y`
   (`bin/cover_max --extend-to 999 --optimize-yield`) is far stronger than any
   from-scratch run.  `bin/cover_max --yield-gaps g1,g2,...` (and
   `gen_crt --ctr-yield-gaps`, 2026-12-18) targets EXACT gap lengths instead
   of merit thresholds: `E(g) = q^2 * SUM (1-q)^S` is the expected number of
   emitted gaps of exactly g per window, the record (first-occurrence) price.
4. **Record pricing before the run (2026-12-18).**  The BEACON cost law
   `E(m) = m*sigma(u)`, `u = 1 + ln(m/2)/ln(logbase)`, with median `ln2*e^E`
   windows (`80% = 2.32x`, lucky `0.415x`), is reproduced by the yield model's
   slope (`d ln Y/dm` 0.77-0.88 vs `dE/dm` 0.80-0.85 at m 23.7-33 on shifts
   998/1017/1784).  The Buchstab omega(u) shape does NOT apply to mono-CRT
   covers: a 128-window fence-rate measurement at shift 450 (126,760 surviving
   positions) found 5.260% primes against 5.289% Mertens (obs/exp 0.995) and
   rejected omega(u) by -39.6 logL; `q = prod p/(p-1)/ln N` is already the
   exact e^gamma factor.  `scripts/record_price.py` prints the invoice for any
   cover/target: exact threshold `Y(g)` and exact-length `E(g)` rates,
   quantiles, and time at a measured win/s.  Current median price of ANY
   table record: shift 1017 ~12 min (1.93e-7/win at 4985 win/s), shift 720
   ~1.06 h, shift 450 ~1.58 h, shift 1784 ~6.1 h.  A record-weighted re-anneal
   of the 1017 cover (`--yield-gaps`, top record lengths or merit 27-30) moved
   the any-record rate by only +0.3-0.4% (one prime move): the shipped cover
   is on a plateau, no new cover needed.  Details:
   `docs/COVER_HUNT_YIELD.md` §10.

Measured on the dev 3070 at the dev fleet's geometry (shift 450), every
emitted gap exact (`bin/test_gap_hunt` bad=0), gaps per million windows:

| cover | candidates | m>=16 | m>=18 | m>=20 | m>=22 | m>=24 |
|---|---:|---:|---:|---:|---:|---:|
| `data/crt/m23/shift450_p67_covermax_m30.txt` (fleet, 30.6M windows) | 1101 | 107.8 | 23.0 | 4.28 | 0.95 | 0.13 |
| 90 primes, fewest candidates | 939 | 120.5 | 25.6 | 5.55 | 1.51 | 0.25 |
| **`data/crt/hunt/shift450_p90_ext_m30.txt`** (21.1M windows) | 945 | **549.6** | **122.8** | **24.5** | **4.92** | **0.57** |

i.e. **x5.10 [4.82, 5.39] at m16, x5.33 at m18, x5.72 [4.72, 6.93] at m20,
x5.20 [3.44, 7.84] at m22** per window (95 % Poisson); the new cover walks at
0.951x the old rate (12906 vs 13566 win/s, clean interleaved arms), so per
GPU-hour **x4.85 (m16) to x5.44 (m20)**.  The model had predicted each of
those rates within 6 % before the cover was walked.  The same pipeline at the
record geometries, one GPU arm each, matched its model too (measured/model
0.90-1.16 at the thresholds with >= 19 events): `data/crt/hunt/shift1017_p150_ext_m30.txt`
~x2.0-2.6 over `shift1017_p130_covermax_m30` (x3.3-4.3 over `lex_m30`) and
`data/crt/hunt/shift1784_p226_ext_m30.txt` ~x4.0 at m21 over
`shift1784_p207_strong_m30` (old covers by the model that reproduces them).  Records:
none at this size in these arms; whether the factor holds at record depth is
measured only to m24 (12 vs 4 events).

```sh
bin/cover_max --file data/crt/m23/shift450_p67_covermax_m30.txt --extend-to 999 \
    --yield-merits 16,18,20,22 --yield-min-merit 16 --optimize-yield \
    --moves 200000 --seconds 900 --seed 2 --out data/crt/hunt/shift450_p90_ext_m30.txt
bin/gapminer --gap-hunt --crt-file data/crt/hunt/shift450_p90_ext_m30.txt \
    --gap-hunt-min-merit 16 --gap-hunt-state data/gap_hunt_state_450x.txt \
    --gap-hunt-out data/gap_hunt_records_450x.txt

# price a record target before the run (exact yield, quantiles, time)
python3 scripts/record_price.py --cover data/crt/hunt/shift1017_p150_y24_m30.txt \
    --merit 24 --gap 21488,22926 --top 12 --any-record --win-s 4985
```

Use a NEW state file when you switch covers: the state stores `k` only, and
`k` of one cover means a different number under another.

Covers for report threshold 24 (`data/crt/hunt/shift{509,720,738,1017,1784}_p*_y24_m30.txt`,
yield-optimized for m24/27/30/33; model, GPU-smoke-tested only): x6.8-x9.1 the
yield per window of `shift509_p74_covermax_m38`, x5.7-x7.2 of
`shift720_p98_lex_m45`, x3.5-x3.8 of `shift738_p100_covermax_m45`, x1.00-x1.10
of the earlier `shift1017_p150_ext_m30` and x1.09-x1.22 of
`shift1784_p226_ext_m30`.  The `_m45` twins carry the same residues with an m45
header: in the hunt the header only lengthens the scan (`gap_target +
18*logbase`), and the model gives them +0.1-1 % yield at m24 for a 28-31 %
longer scan, so the `_m30` files are the recommended ones
(`docs/COVER_HUNT_YIELD.md` §9).

```sh
bin/gapminer --gap-hunt --crt-file data/crt/hunt/shift720_p119_y24_m30.txt \
    --gap-hunt-min-merit 24 --gap-hunt-state data/gap_hunt_state_720y24.txt \
    --gap-hunt-out data/gap_hunt_records_720y24.txt
```  `gen_crt` builds
hunt covers from scratch too (`--ctr-hunt-shift S --ctr-primes max
--ctr-anneal --ctr-yield-merits ...`), but measured x2.15 rather than x5 at
shift 450 and below the shipped covers at 1017/1784 - seed from the best
existing cover instead.

## GAP_HUNT — standalone record-hunting mode

`--gap-hunt` decouples gap discovery from Gapcoin's PoW: no headers, no
difficulty, no submissions.  The CRT cover of a design file is periodic with
period `P` (product of the cover primes), so every translate
`b_k = b0 + k·P` of an aligned base carries the identical cover template and
the same σ-conditioned gap distribution the miner exploits.  The walk runs the
**chunk-parallel backward chain** by default (`GAP_HUNT_JUMP2=1` since
2026-09-15; `GAP_HUNT_JUMP2=0` restores the full-scan batch walk, ~2.9–4×
slower) on the fused GPU pipeline (device sieve + CGBN MR) and reports every
gap whose both endpoints are BPSW-verified and whose merit is at least
`--gap-hunt-min-merit`.  Merit is the **true record merit** `gap / ln(start)`
(the prime-gap community convention, matching external verifiers) — NOT the
miner's nominal `gap / ln(2^(256+shift))` protocol merit.

`GAP_HUNT_CENTER=1` enables an experimental center-first chain. It finds the
nearest MR2-positive candidates on both sides of the CRT target's midpoint,
then searches both outer regions for qualifying gaps. It is **off by default**
and retains the same MR2-fence and endpoint-BPSW limitations as jump2; it is
not a proof of primality or a guarantee of higher throughput. It requires the
default jump2 mode, with serial jump and quarter-class modes disabled. Only
`0` and `1` are accepted; incompatible settings are rejected before walking.
An exhausted pair capacity stops the walk with an error and, when a state
file is configured, checkpoints the first unprocessed flight. After rebuilding
the CUDA/CGBN binary, for example:

```bash
make WITH_CUDA=1 WITH_CGBN_FERMAT=1 bin/gapminer
GAP_HUNT_CENTER=1 GAP_HUNT_KMAX=1024 ./bin/gapminer --gap-hunt \
    --crt-file data/crt/m23/shift507_p74_lex_m30.txt \
    --gap-hunt-state /tmp/gap_hunt_center.state \
    --gap-hunt-out /tmp/gap_hunt_center.txt
```

The walk banner reports `center=0` or `center=1`. With
`GAP_HUNT_TIMING=1`, the center chain's `ff` counts both searches for the
nearest center fences, `jb` counts the outer jump searches in both directions,
and `fe` counts their endpoint searches. The `tests/window` total counts actual
MR tests; it is not an estimate of GPU speed. Timing is off by default and
adds measurement overhead. For example, a longer run can display its periodic
timing counters:

```bash
GAP_HUNT_CENTER=1 GAP_HUNT_TIMING=1 GAP_HUNT_KMAX=65536 \
    ./bin/gapminer --gap-hunt --crt-file data/crt/m23/shift507_p74_lex_m30.txt \
    --gap-hunt-state /tmp/gap_hunt_center_timing.state \
    --gap-hunt-out /tmp/gap_hunt_center_timing.txt
```

On the dev RTX 3070 (2026-11-09, CGBN, batch 1024, chunk 16, wave 8,
timing instrumentation off), matched `k` ranges were run in ABBA order:

| Cover / threshold / sieve | Windows | Default jump2, win/s | Center, win/s | Mean change | Equal records |
|---|---:|---:|---:|---:|---:|
| shift507 / merit 16 / 2M | 131072 | 7821.3, 7761.2 | 7397.0, 7429.2 | -4.9% | 15 |
| shift1784 / merit 20 / 32M | 8192 | 390.0, 388.4 | 393.6, 394.6 | +1.3% | 1 |

The small wide-cover gain needs replication and is not a general speedup.
Separate instrumented runs over the first 8192 windows counted 178.0 versus
191.7 MR tests/window at shift507 and 267.1 versus 267.7 at shift1784 (default
versus center). The previously simulated center-only count omitted the
necessary searches on both sides and is not the measured cost of this mode.
A separate exploratory shift507 sweep over 65536 windows tried six chunk/wave
combinations once each: center reached 6861-7276 win/s versus 7713-7774 for
the two bracketing default controls, with the same eight records in every run.
This was not an exhaustive parameter search.

The CPU state-machine oracle is part of `make test`; on a CUDA/CGBN machine,
`make WITH_CUDA=1 WITH_CGBN_FERMAT=1 test-gap-hunt-center` also checks
full-scan/jump2/center output parity, resume, option validation and safe
checkpointing across 320-, 640- and 2048-bit CGBN widths. To leave the normal
build untouched, pass isolated paths, for example
`make WITH_CUDA=1 WITH_CGBN_FERMAT=1 BUILD_DIR=/tmp/gh-build BIN_DIR=/tmp/gh-bin test-gap-hunt-center`.

Windows are `P` apart (not contiguous), so gaps are chained only within a
window; the first prime of each window is skipped for gap measurement
(unknown predecessor).  Windows accumulate into **K=1024 async MR batches**
(tunable via `GAP_HUNT_BATCH`, 1..8192; raised 64 → 128 → 512 → 1024 across
2026-09-15..09-21, when the measured K scaling had not flattened at 512 --
shift1017 881 win/s at K=128 -> 1001 (256) -> 1172 (512), +33%).  That is the end
of the K lever: `GAP_HUNT_TIMING` shows **MR = 79-85% of the window** at
shift507/AL=12 (mark 15%, extract 6%), but the in-walk MR rate is
**batch-independent** above a ~6k-candidate round (K=1024 5.9k tests at 0.60
µs/test; K=1024 -> 2048 -> 4096 7421 -> 7391 -> 7409 win/s at the old fixed
quantum, and 8085.6 vs 7890 with the fill self-tuned), i.e. `bench_fermat`'s
"bigger batch = faster test" curve does not transfer to the walk, where its
per-round launch/alloc overheads are already overlapped.  VRAM is the limit,
15.1 MiB per
window at shift998 (banner `vram_est=9676MB` at K=640), so **K=640 is the
practical maximum on a 12 GB card while 8 GB cards are already at their edge with
K=512**; an allocation failure prints the size and stops the walk, it never falls
back silently) with two alternating flights: the host
processes one collected batch while the GPU runs the next flight's MR kernel.
Since 2026-10-02 the host also **fills the next flight while the current one is on
GPU** (`GAP_HUNT_PREFETCH`, `0` = off): the fill was serialized with the MR round
and cost 16–20 % end-to-end (measured +20.0 % at merit 10, +17.8 % at merit 18,
byte-identical record sets).  Since 2026-10-07 the quantum is **self-tuned**
unless the variable pins it: the fill must move `K / rounds-per-flight` windows
per round (33 at shift507 m16/K=1024), which is 7.75 % more walk than the old
fixed 20 (8085.6 vs 7503.7 win/s, byte-identical record sets).
Since 2026-10-05 that fill runs as a **fill pipeline**: per window the mark no
longer synchronizes (the caller's extract follows on the sieve stream and only
consumes the mark after its own sync) and the extract pays **one** stream sync
instead of two (the survivor-offset copy stays in flight until the next sync,
which is safe because the host only reads those offsets after the flight
boundary's `gpu_sieve_sync_stream`).  Measured at shift258 / min-merit 24 /
K=1024 (ABBA, 45 s arms, byte-identical record sets): **+5.5 %** (7807 → 8233
win/s).  `GPU_SIEVE_TIMING`'s `stage us/window` line is unchanged, but the mark
sample is now drained at the next sync instead of inside the mark call (its
elapsed time is identical; only the reporting point moved).  A *look-ahead*
variant was also built and measured (mark the next window before waiting for
this window's count, so the wait overlaps that mark): **-5 %**, because the
event wait costs more host time than the GPU idle it hides, and the idle it
hides already overlaps the MR kernel on the other stream — do not re-try it
without re-measuring.
**Parallel ordered extract (2026-10-05):** the extract stage was ONE 1024-thread
block on ONE SM (47 of 48 idle) and cost 43 µs/window — co-limiting with the
mark's 52 µs. It is now a deterministic three-kernel sweep (count items →
exclusive scan of block totals → write), 8 bits per item, many blocks, with the
**identical** output contract (ascending offsets, contiguous packing from
`slot_base`, count = total keepers, high bit = capacity overflow, same candidate
limbs) — verified bit-exact by `test_gpu_sieve` against a CPU reference and by
byte-identical jump2 records over 1,000,448 windows (min-merit 18, 5/5 records,
`test_gap_hunt` bad=0). Measured at shift258 / min-merit 24 / K=1024 (ABBA 45 s
arms): extract **43.0 → 12.4 µs/window** and **8228 → 9598 win/s = +16.7 %**
(on top of the fill pipeline's +5.5 %). It engages for ranges of ≥ 512 items
(≈ 64 words) so the quarter-mode tail slices keep the old kernel, and a failed
scratch allocation falls back to it as well.
The dense mark now computes each prime's start index **once per prime** in a
prep kernel (`gpu_sieve_pair_fold_prep_kernel`) instead of once per (prime,
chunk) work item, and the remaining per-item division is done with the
`inv_p` reciprocal instead of a 64-bit software division — measured **speed-
neutral** at this geometry (the dense kernel is not ALU-bound: 41.6 vs 41.6 µs
per pair round), kept because it is strictly less work and bit-exact.  A
**word-mask** marking variant (one `atomicOr` per 64-bit word instead of one
per multiple) measured **worse** (21.3 vs 20.8 µs/window: the majority of work
items have no multiple in their chunk, so the word loop is pure overhead) and
was reverted — do not re-try it without measuring.  Likewise, an "atomic-free
simulation" that appeared to isolate a 4.4 µs atomic cost was a compiler
artifact (`acc += q` over an arithmetic progression is closed-form and the loop
was optimised away); the real atomic cost is small.
Since 2026-10-06 the fill marks **two windows per round** (`GAP_HUNT_PAIR`, on
by default) and that sweep is fused into a **single launch**
(`GPU_SIEVE_EXTRACT_FUSED`, on by default): see the walk section below for the
measurements; both are rollback knobs (`=0`) whose off-arm emits byte-identical
records.  `tools/bench_hunt_mark.cu` (`make bin/bench_hunt_mark WITH_CUDA=1`)
prints the per-stage mark split and the pair-vs-single bit-exactness check.
The batch is large because a chain round pays a **~4 ms per-LAUNCH floor** of the
CGBN MR kernel (measured with `GAP_HUNT_TIMING=1`), which every window sharing
the round amortizes; going 32 → 64 windows per round measured **+27% at shift507
(1876 → 2386 win/s) and +21% at shift1017 (559 → 677 win/s)**. Cost is staging
memory: the MR staging buffers are sized by `GPU_ADAPTER_MAX_BATCH` (320000
candidates ≈ 200 MB per adapter at 20 limbs), and the walk auto-reduces the
batch with a warning if a cover's windows hold so many survivors that a round
would not fit.  The walk is single-threaded by
design — `--threads` is **inert** in this mode (no worker farm is created and
`gap_hunt.c` uses no threads), as are the other miner flags; GPU concurrency
comes from the K flights and the 2 alternating batches inside one walker.  The
way to add walkers is one PROCESS per GPU (the fleet script): measured at
shift258, min-merit 18 — **1 walker 3858 win/s vs 2 walkers on the SAME GPU
1144 + 1144 = 2288 win/s (−41%)**, because the walk is GPU-bound and the two
processes split the device.  Never run two walkers per card; use one per GPU.
State is written to
`--gap-hunt-state` every 1024 windows and on `SIGINT`/`SIGTERM`; `k` resumes
from the state file. When limiting a run with GNU `timeout`, use
`timeout --foreground -s INT 30s` before the hunt command: the default
process-group signalling can cause an immediate `SIGKILL` before the final
checkpoint on some versions. `timeout` returns 124 on a time limit even after
a clean drain; check the hunt's `stopped:` line. The same 1024-window tick
prints the walk rate:
`[GAP_HUNT] k=… windows=… gaps=… best_merit=… win_s=… win_s_avg=…` —
`win_s` is the instantaneous windows/s since the previous tick and
`win_s_avg` the average since the walk started (the `stopped:` line also
carries `win_s_avg`).

```bash
# Requires WITH_CUDA=1 build (the same binary as the miner)
# The chunk-parallel chain walk is the default (GAP_HUNT_JUMP2=1 since
# 2026-09-15); it is 2.9-4x faster than the full-scan batch walk and finds the
# same records.  Add GAP_HUNT_JUMP2=0 to fall back to the full scan.
# The host fills the next flight while the current one is on the GPU
# (GAP_HUNT_PREFETCH=20 since 2026-10-02, +18-20%); GAP_HUNT_PREFETCH=0
# restores the older serial fill.
# Two windows are marked per round and the extract is a single fused launch
# (GAP_HUNT_PAIR=1 / GPU_SIEVE_EXTRACT_FUSED=1 since 2026-10-06, +14.5%);
# setting either to 0 restores the previous shape with identical records:
#   GAP_HUNT_PAIR=0 GPU_SIEVE_EXTRACT_FUSED=0 ./bin/gapminer --gap-hunt ...
./bin/gapminer --gap-hunt \
    --crt-file data/crt/m23/shift507_p74_lex_m30.txt \
    --gap-hunt-min-merit 15 \
    --gap-hunt-state data/gap_hunt_state.txt \
    --gap-hunt-out data/gap_hunt_records.txt

# Example: stop gracefully after 30 seconds and keep a separate checkpoint
timeout --foreground -s INT 30s ./bin/gapminer --gap-hunt \
    --crt-file data/crt/m23/shift507_p74_lex_m30.txt \
    --gap-hunt-state /tmp/gap_hunt_timed.state
```

Each out record is `<gap> <merit> <startprime>` (one per line; merit printed
with 6 decimals, the record-submission precision).  Validate with
`bin/test_gap_hunt <out-file>` (checks `nextprime(start) == start + gap` for
every record).

Validate the proof-of-work arithmetic against the node's own implementation:
`./bin/test_pow_q48` (bit-exact vectors in `tests/data/pow_q48_vectors.txt`;
regenerate with `GAPCOIN_SRC=/path/to/Gapcoin scripts/gen_pow_q48_vectors.sh`).

Automatic record checking while the hunt runs (follows the results file,
compares each gap against `data/prime_gap_merits.txt`, appends new records to
`gap_hunt_records_found.txt` with a versioned comparison snapshot and the
strongest claim label):

```bash
scripts/watch_gap_hunt_records.py data/gap_hunt_records.txt &
```

Record lines carry `claim=FIRST_KNOWN_OCCURRENCE` and
`coverage=known_table_<sha256[:12]>` — the taxonomy labels are defined in
`docs/CLOSED_FINGERPRINTS.md` (the watcher never claims `FIRST_OCCURRENCE`,
`MAXIMAL_GAP`, `MERIT_RECORD`, or `NETWORK_ACCEPTED`, which require coverage
or network evidence it does not have).

Multi-size / multi-GPU fleets: `scripts/gap_hunt_fleet.sh` reads
`gap_hunt_fleet.conf` (one `<crt-file> <device> <min-merit>` line per walker),
launches one walker + one record watcher per line with separate
state/out/log files, and stops all of them losslessly on `SIGINT`/`SIGTERM`
(each walker resumes from its own state file).  The record landscape is
nearly flat across sizes (easiest record merit ≈ 24.35 at shift 1017 vs
26.44 at shift 507), so several sizes in parallel sum independent record
lotteries.  Example config:

```bash
# gap_hunt_fleet.conf
# crt-file                                device  min-merit
data/crt/m23/shift507_p74_lex_m30.txt     0       18
data/crt/m23/shift998_p128_m23.txt        1       18
# coverage-certified p98 walker (952 survivors / 93.88%; cert:
# docs/COVERAGE_CERT.md):
# data/crt/m23/shift720_p98_covermax_m23.txt  0  8
```

CRT covering quality is certified in `docs/COVERAGE_CERT.md` (search tool:
`bin/cover_max`, report: `docs/COVERAGE_MAX_EXPERIMENT.md`). The p74
production cover is at its search optimum (1141 survivors, 92.81% coverage);
the p98 cover was improved from 987 to 952 survivors (93.66% → 93.88%) and
the p67 cover from 1108 to 1101 survivors (92.45% → 92.50%); both improved
covers are deployed in `gap_hunt_fleet.conf`.  `bin/cover_max --anneal`
(incremental annealing, default 20M proposals per call; e.g.
`bin/cover_max --file <crt> --anneal --seconds 120 --out <new>`) re-checks any
file in minutes and moves the certified mining covers by at most 0.5 %; hunt
covers are designed differently (previous section,
`docs/COVER_HUNT_YIELD.md`).

## CLI reference

Worker statistics include all configured threads up to the 64-worker limit;
the farm API rejects larger configurations. For example, `--threads 12`
includes all 12 workers in the reported totals.

| Option | Default | Description |
|---|---|---|
| `--host <addr>` | `127.0.0.1` | Gapcoin node RPC host |
| `--port <port>` | `31397` | Gapcoin node RPC port |
| `--user <name>` | `benxy031` | RPC username |
| `--pass <pass>` | `xx` | RPC password |
| `--threads <n>` | `1` | Worker threads. **Clamped to 64 with a loud message** — the per-worker telemetry block is indexed by worker id, and before 2026-09-24 a 9th worker's per-window counter increment landed on the global stop flag (`nm`: the array was `0x800` bytes at `0x14e0280` with `g_stop_requested` immediately after it at `0x14e0a80`), so `--threads 9+` silently stopped the whole run after ~1 header while the GPUs sat at 0-2%. **On the fused CRT chain path the measured optimum is 4 per GPU** (`--threads` = 4 x the number of GPUs), not one per GPU: the host side of a chain round (mark / extract / round trip) is serialized inside a worker, so a second, third and fourth worker per card add host parallelism and keep more rounds in flight at the same `tests/window`. Measured at shift507 `p74_lex_m30` (RTX 3070, i3-10100 4C/8T, 90 s ABBA arms, dry-run at `--merit 16`, `tests/window` identical 79.6-79.8 in every arm): win/s = **13,295 / 13,212 (2 workers, K=2048, the previous default packing)**; 12,688 / 12,538 (2 workers at K=1024); 14,982 / 14,039 (3 workers, K=2048); **15,053 / 15,698 (4 workers, K=1024) = +16.0%** vs 2 workers at the old packing and **+21.9%** vs 2 workers at the same K=1024; 6 and 8 workers on ONE card are WORSE (13,412-14,199 and 11,452-11,772: the box has 4 physical cores, so beyond 4 the host work oversubscribes the CPU). The gain survives the MR ceiling argument: at 2 workers the card is only 85-90% GPU-busy (`GPU MR acc/wall` 0.85-0.90), at 4 it is queue-saturated (1.41-1.43). Per-window yield is unchanged within sampling (`per Mwin` 114.8-151.6 across all six arms, consistent with Poisson on n=130-178), so blocks/h scale with win/s. **CONFIRMED on the fleet** (2x RTX 3060 12 GB, 12 cores, shift720 `p98_lex_m42`, `--sieve-primes 11000000`, live merit, 90 s arms, ABBA): win/s = 8,966 (2/card) / 9,536 & 9,453 (3/card) / **9,686 & 9,587 (4/card)** = **+6.6% over 2/card**; 5/card 9,634 & 9,888 (inside the arm spread) and 6/card 9,373 & 9,384 (**-2.7%**), so 4 per card is the optimum on a 12-core box too, not just on the 4-core dev box. Scope: measured on the fused CRT chain path (`FUSED_GPU=1` + `MINING_JUMP2`) only; the non-CRT path has no chain and keeps its own optimum |
| `--shift <v>` | `26` | Non-CRT shift (`20..1792`); candidate = `256+shift` bits. The ceiling is `GPU_BITS-256` (default `GPU_BITS=2048` = 32 limbs = shift 1792, the widest CGBN instantiation) |
| `--crt-file <path>` | none | Enable CRT covering mode; the file's shift overrides `--shift`. Mining refuses a cover whose primorial exceeds `2^shift` (a `gen_crt --ctr-hunt-shift` hunt-only file) with `[Main] CRT file ... is a GAP_HUNT-only cover`; `--gap-hunt` accepts it |
| `--sieve-primes <n>` | `50000` | Small-prime sieve limit. Non-CRT + `--enable-gpu-fermat`: adaptive bit-scaled default (`log2(depth)` interpolated between 282-bit → window+halo cover and 311-bit → 20M, clamped to `[cover, 20M]`; measured +14% win/s at shift 55, deeper than 20M makes the CPU sieve the bottleneck). With `HALF_CLASS` the 311-bit anchor drops to 5M (measured peak at shift 55: 5M = 609 win/s vs 20M = 391). CRT mode: `10000000` on CPU, `100000` on GPU, **`11000000` on the fused GPU path** (`FUSED_GPU=1`; default changed from `2000000` on 2026-09-28 — the fused optimum is the broad 11M–20M plateau; the old shift475 production-host sweep (500K=3183, 1M=3197, 2M=3324, 5M=3205 win/s) that set 2M predates the current fused chain and is superseded). GAP_HUNT: default **`2000000`** (lowered from 10M on 2026-09-15; re-measured with the chunked mark split and the jump2 chain on, where the curve is flat-then-falling: shift507 0.5M=1893, 1M=1908, 2M=1897, 5M=1819, 10M=1736, 20M=1558 win/s; shift1017 2M=599, 5M=596, 10M=593, 20M=538 — 2M is equal-best at both shifts with 5× less prime table and faster startup; record parity at 2M vs 10M verified: identical gap/merit/start over the same k range. The older "deeper sieving trims survivors directly" advice (2M=91, 10M=154, 20M=161 win/s at shift1017) was measured in the full-scan path *before* the mark split, when the host sieve dominated; it no longer holds in chain mode). **RE-MEASURED on the fleet (2026-09-24)**: 2x RTX 3060 12 GB, shift720 `p98_lex_m42`, 4 workers per card, live merit, dry-run, 90 s arms with the two extremes ORDER-SWAPPED (the screening ran 500K -> 20M in one sequence, so the swap is what makes the trend trustworthy): win/s = 8,628 (500K), 9,213 / 9,205 (2M), 9,485 (5M), **9,571 / 9,616 (11M)**, 9,658 / 9,547 (20M) -> at that geometry the optimum is 11M (20M is equal within the arm spread) and SHALLOWER IS MONOTONICALLY WORSE (2M -4%, 500K -10%), because `tests/window` rises as the sieve gets shallower (102.7 -> 94.7 -> 90.8 -> 87.4 -> 84.9) while `survivors/window` rises 952 -> 1,212. NOTE this corrects the scope of an earlier claim that the chain's `tests/window` is policy-determined rather than density-driven: it was measured at shift507 with only a 2.7% density change, whereas at shift 720 the effect is -17% across 500K -> 20M, so the packed geometry decides which regime you are in. **Dev-box replication (2026-09-28, RTX 3070, fused, 2 threads, 75 s arms)**: shift509 2M=12302 vs 11M=12826 (+4.3%); shift720 p98 m23 2M=6242, 11M=6613 (+5.9%), 20M=6639 (+6.4%), 50M=6301, 100M=5694 (-8.8%), 500M=2786 (-55%; 26.4M gpu primes, host-bound); shift720 lex_m40 2M=6276 vs 11M=6532 (+4.1%); shift729 2M=6082/11M=6381/20M=6436; shift738 2M=6071/11M=6478/20M=6369; `tests/window` falls monotonically 93.7 -> 76.8 (2M -> 100M); RSS 0.93 -> 1.10 GB. This replication is the basis of the 11M fused default (2026-09-28). |
| `--merit <v>` | template `nDifficulty` (pool mode: the pool's share target; before the first template: `getmininginfo`'s difficulty) | Merit threshold override — a **prefilter**, not the submit rule. The default is the template's own Q48 `nDifficulty` divided by 2^48, re-read automatically on every new template; `--merit` pins it and disables those re-reads. The threshold sizes the scan window and the BPSW work, so lowering it costs CPU while the exact Q48 gate (see "Q48 submit gate") still decides what is actually submitted. Example: `--merit 22.5` |
| `--enable-submission` | off | Submit BPSW-verified gaps via `submitblock`. In **pool mode** (`--stratum`) this is what enables share submission: without it the miner connects, finds qualifying gaps and sends **nothing** to the pool (the record log still fills up, which is exactly how a "mining but never credited" run looks). The block-assembly buffer is **sized from the live template** (`gapcoin_gbt_submission_hex_need()`: header + CompactSize + a coinbase bound + every template tx), with `GAPCOIN_SUBMIT_HEX_CAP` (256 KiB of hex = a 128 KiB block) only as a FLOOR — a node whose mempool holds large transactions hands out templates well above that floor, and a hard ceiling there makes the builder return `-1` for every candidate with no RPC attempt at all (2026-09-18 incident: 470 KB of template txs vs the old 128 KB cap; 6 gaps lost and, worse, never written to the record log). The stats line reports `Submit: attempts=… accepted=… rejected=… stale=… asm_fail=… below_target=…`, where **`asm_fail` is local assembly failure, NOT a node rejection**: the gap was never offered to the node (it used to be added to `stale`), and it is written to the record log with `status=assemble-failed`. `stale` means only that the header had already rotated when the gap was queued. Assembly failures are always loud on stderr (`[gapcoin_work] block assembly needs …` / `coinbase build failed` / `template tx N/M unusable`). Segwit/witness transactions in the template are handled per BIP141: the block merkle root is built from **txids** (the template's `transaction_hashes`, i.e. the non-witness serialization), a witness merkle root is computed from the wtxids (`SHA256d` of each raw `data`) and cross-checked against the template's `default_witness_commitment`, and the coinbase gains the witness-commitment output plus a 32-byte zero witness reserved value whenever any template transaction carries witness data (2026-12-24 `bad-txnmrklroot` fix — before it, raw template data was hashed as if it were the txid, which is the wtxid for witness txs) |
| `--coinbase-script-hex <hex>` | none (`OP_TRUE`) | Payout scriptPubKey for submitted blocks. **Ignored in pool mode** (`--stratum`): the pool owns the coinbase and pays your pool account, so the OP_TRUE fallback warning is suppressed there too |
| `--stratum <host:port>` | off | Mine on a Gapcoin **pool** instead of a local node (accepts `stratum+tcp://host:port`). Speaks the **legacy** Gapcoin pool protocol — the one the official miners use — which is what suprnova serves on port **2434**; port **2433** is suprnova's private "new stratum" that only their own closed miners implement, so it is not supported. Pool mode contacts **no node**: the pool's 80-byte header becomes the work, the pool's **share target** becomes the merit threshold, and solutions go back as `mining.submit` PoW payloads (`hdr80 + nNonce(LE) + nShift(LE) + nAdd(LE)`, >86 bytes) — no coinbase, no block assembly, no `submitblock`. There is **no share/block flag in the protocol**: the envelope is identical and the pool classifies the solution by merit (share above its target, block above network difficulty), which is why the default threshold is the share target rather than the network difficulty — override with `--merit`. Record-log entries carry `height=0` (the legacy protocol has no height) and the verdict adds `status=accepted` / `rejected` / `unresolved`. Verified live on 2026-09-19 against `gap.suprnova.cc:2434`: 90 s, **88 shares queued, 88 accepted, 0 rejected**, pool share target 15.7726 merit with network difficulty 23.7473 merit decoded from the header; and a 6-minute run after the push-method fix: **308 queued, 308 accepted, 0 rejected** across 40 adopted template rotations. See `docs/POOL_STRATUM.md` |
| `--stratum-user <name>` | — | Pool worker, or the wallet address for anonymous mining (fallback: `GAPMINER_STRATUM_USER`). Only needed when no auth file is used: a worker name on line 1 of `--stratum-auth-file` takes precedence over this flag |
| `--stratum-auth-file <path>` | — | Text file with the worker on line 1 and the password on line 2 (a group/other-readable file triggers a warning; use `chmod 600`). Simplest creation, without leaking the password into `ps` or shell history: `{ read -rp 'worker: ' w; read -rsp 'password: ' p; printf '%s\n%s\n' "$w" "$p"; } > ~/.gapminer-pool && chmod 600 ~/.gapminer-pool`. The password is deliberately **not** a CLI option because it would be visible in `ps`; fallbacks are `GAPMINER_STRATUM_PASS`, then `x` (which pools accept for wallet logins). See the Credentials block under Pool mining |
| `--enable-gpu-fermat` | off | Use the CUDA base-2 MR kernel as the primality filter (requires `WITH_CUDA=1`; falls back to CPU on failure) |
| `--record-log <path>` | `gapminer_records.log` (`gapminer_pool_records.log` in pool mode) | Log every BPSW-verified candidate with full parameters; each line carries `new_record=yes/no/unknown` and the strongest claim label `claim=FIRST_KNOWN_OCCURRENCE` (known-corpus first occurrence) or `none` — never a bare "record". **Pool runs write their own file** (`gapminer_pool_records.log`) unless `--record-log` is given, because a pool share is not a node-accepted gap: its verdict comes from the pool (`accepted`/`rejected`/`unresolved`), the threshold is the pool's share target, and `height` is always 0, so mixing the two would change what the node file means without any field saying which source a line came from |
| `--merit-records <path>` | `data/prime_gap_merits.txt` | Best-known-merit table used to flag `new_record=yes` |
| `--gap-hunt` | off | Standalone record-hunting walk (requires `--crt-file` and a `WITH_CUDA=1` build; runs the walk and exits instead of starting the miner) |
| `--gap-hunt-start <hex>` | `2^(255+shift)` | Base anchor for the walk (hex); default follows the CRT file's shift; CRT-aligned internally |
| `--gap-hunt-min-merit <m>` | `15` | Report gaps with merit ≥ m (true record merit `gap/ln(start)`) |
| `--gap-hunt-state <path>` | none | Resume state file (k and diagnostic last prime) |
| `--gap-hunt-out <path>` | none | Results file (`<gap> <merit> <startprime>` per line; stdout-only if unset) |
| `--gap-hunt-device <n>` | `0` | CUDA device id for the walk (multi-GPU fleets); `--threads` is ignored in `--gap-hunt` mode (one walker per process/GPU) |
| `--help` | — | Print the help message |

Environment variables:

| Variable | Default | Description |
|---|---|---|
| `GPU_SIEVE` | off | Experimental GPU bitmap sieve (`1` enables; multi-GPU only) |
| `GPU_SIEVE_TIMING` | off | CUDA-event accounting for the GPU sieve kernels: adds a `GPU kernel split` line to `ROLLING STATS` with the pure kernel time of the MR, mark, extract and residue-preparation launches as a share of uptime (`gpu_sieve_accounted_mark_us` / `_extract_us` / `_residues_us`; `resid=` added 2026-10-03). In `--gap-hunt` it additionally prints a `stage us/window` line on the periodic tick (`mark=`/`extract=`/`resid=`/`mr=` per window and as a share of the window; `resid=` is the residue-preparation kernel — full base-mod-p reduction or the amortized CRT step (0.00 with the folded-step default, see `GAP_HUNT_RESIDUE_INCR`); added 2026-10-03). Events are recorded around the launches and read after the stream sync those paths already perform, so no extra synchronization is added. Measured (RTX 3070, shift512 `p75_lex_m30`, difficulty ≈ 23.9, 1 thread, fused chain, chunk 32): **MR 45.6% + mark 31.2% + extract 5.6% = 82.4% of wall is GPU kernel execution** (nvidia-smi utilization 93%, the difference being gather/memset kernels and copies) — that was BEFORE the `GPU_MARK_SPLIT` rewrite; after it the mark share drops to 3.5% and the MR kernel becomes the wall (see `GPU_MARK_SPLIT`). Hunt (jump2, 2M hunt default, per window): shift1017 1683 µs total — mark 59 µs (3.5%) + extract 60 µs (3.6%) + **MR 1421 µs (84.5%)**; shift507 576 µs total — mark 46 µs (8.0%) + extract 30 µs (5.1%) + **MR 387 µs (67%)**, the rest host/gather overhead |
| `GPU_SIEVE_STEP_CACHE` | **1** | **Row-batch step-residue cache (WS-B, 2026-10-03).** In the CRT row walk (`CRT_ROWS_BATCH` > 1) every nonce used to recompute BOTH `base mod p` and `step mod p` (step = the row stride P) over the whole sieve table — but P is fixed for a whole run, so once the worker has called `gpu_sieve_set_residue_step()` a row batch whose `step_limbs` byte-match the cached ones reduces only the BASE limbs (kernel `gpu_sieve_rows_base_residues_kernel`); the row mark kernels keep reading the cached `d_step_mod_p`. Any mismatch falls back to the old double reduction and refreshes the cache, so mixing strides stays correct; output is identical either way (unit-tested: cached-step and fallback row batches both match the CPU reference row by row). `0` forces the old behaviour (same-binary A/B knob). Measured at the production packing (dev RTX 3070, shift509 `p74_covermax_m38`, 4 threads, live node, ABBA 60 s arms): **+1.3% win/s (18,599/18,636 cached vs 18,331/18,415 old — both cached arms above both old arms)**; `GPU_SIEVE_TIMING=1` shows the residue kernel time drop **3.29 s → 2.31 s per 35 s (-30%)**. The win scales with how little the sweep is amortized: at the low-row geometry (shift512 `p75_lex_m30`, ~8 rows/nonce, same packing, ABBA 45 s arms) it is **+9.8% (12,096/12,340 cached vs 11,054/11,197 old win/s)**. |
| `GPU_SIEVE_BATCH` | `1024` | Windows per GPU bitmap-sieve batch (`1..4096`, autotuned) |
| `FUSED_GPU` | off | Full GPU-resident CRT pipeline (sieve+extract+MR on-device; implies `GPU_SIEVE`, defaults to a 2M deep sieve) |
| `STRATUM_REFRESH_S` | `10` | Pool mode only: seconds between getwork-style work re-requests (`0` disables). **This is a safety net for a pool that never pushes work, not the mechanism suprnova uses** (it pushes `mining.notify` — see the pool section): its `mining.request` answers with the template cached at session start, so polling cannot detect a rotation (30+ requests in a 5-minute session returned one single template while the pushes carried a newer one). An unchanged answer is not republished, so a short interval costs nothing; two consecutive rejections force an immediate refresh |
| `FUSED_STAGE_TIMING` | off | Adds a `Fused stage split` line to `ROLLING STATS` with the host wall time of each fused stage (mark / extract / chain, plus the chain's own gather and MR round trips) as a percentage of uptime, and the chain round count. Costs four `clock_gettime` calls per window plus four per chain round — diagnostics only. **`gather` measures the host call only (2026-09-19):** the round's staging kernel now runs on the fermat slot stream with one async parameter upload and no device-wide barrier, so its share of wall dropped from 4.5-17.9% (old binary, chunk 32/16) to **0.2-0.4%** at every chunk, and the time it used to absorb now shows up in `mr` (the submit+collect round trip), which is where the chain's remaining per-round cost lives. Measured (RTX 3070, shift512 `p75_lex_m30`, live difficulty ≈ 23.9, 1 thread, fused chain): at chunk 32 **mark 20.8% + extract 36.2% (host side 57%) vs chain 42.0%** (gather 14.7%, MR round trip 27.0%) with ~16.6k chain rounds per 120 s ≈ 3 ms per round — i.e. after the chunk fix the host sieve side is the bottleneck, not the MR kernel. In the clean chunk-sweep runs the split was mark 35.3% / extract 11.1% / chain 51.8% (rounds 35479) at the default chunk 32 and 36.1% / 11.1% / 51.0% (rounds 23106) at chunk 64; with `GPU MR acc/wall = 0.492` and external `nvidia-smi` utilization **93% (50/50 samples ≥ 90%)** the fused path is GPU-saturated, so the non-MR ~50% of wall is the mark/extract kernels, **not idle time** — hiding the chain round trip (second in-flight context) buys nothing |
| `GPU_FERMAT_NARROW_WIDTHS` | **`1`** | Use the unpadded 320-bit/TPI=2 and 640-bit/TPI=4 CGBN kernels when the complete candidate range fits; `0` restores the previous padded widths. These two instances use fixed TPI even when `GPU_FERMAT_TPI` is set: other TPIs pad the CGBN radix and are not valid for these kernels. The option has no effect when CGBN is disabled or `GPU_MR_KERNEL=cios` is selected. Example: `GPU_FERMAT_NARROW_WIDTHS=0 ./bin/gapminer --shift 55 --enable-gpu-fermat` |
| `GPU_FERMAT_TPI` | per width: **`4`** at 768/1024/1280-bit (AL=12/16/20), `8` at AL≥24 | Threads per CGBN arithmetic instance (= per MR candidate) on the wide CGBN MR kernels (768/1024/1280/1536/1792/2048-bit, AL=12/16/20/24/28/32). `4`, `8`, `16` and `32` are accepted at every wide AL (anything else falls back to the width default). Until 2026-09-29 `4` was impossible at these widths because CGBN's divider helpers (`cgbn_bn2mont` → `rem_wide` → `dlimbs_algs_multi`) need NVIDIA's unimplemented multi-limb path; the MR kernels now build the Montgomery constants arithmetically (`np0` by Newton inversion of N mod 2^32, `R mod N` by subtract-and-double), so that class is never instantiated and `TPI=4` compiles at any width. **TPI=4 trades fewer broadcast rounds for 2× the threads per candidate, so it wins only when the MR batch fills the SMs — measured 2026-09-29 (devbox 3070, candidate/prime counts identical in every pair):** `bench_fermat` candidates/s TPI=4 vs TPI=8 — **batch 2048**: 768-bit 769k vs 1,036k (−26%), 1024-bit 419k vs 575k (−27%), 1280-bit 286k vs 300k (−4.5%), 2048-bit 89k vs 98k (−9%); **batch 10000**: 1,463k vs 1,386k (+5.5%), 797k vs 714k (+12%), 458k vs 402k (+14%), 129k vs 120k (+7%); **batch 40000**: 1,768k vs 1,473k (+20%), 887k vs 709k (+25%), 474k vs 416k (+14%), 129k vs 122k (+6%). In the production fused chain (ABBA 70 s arms, K=2048, chunk 12, `--merit 16` dry-run, `tests/window` identical between arms) it wins **+8.6% at shift507** (15,076/14,706 vs 13,758/13,677 win/s) and **+8.8% at shift720 with the fleet cover** (7,704/7,635 vs 7,032/7,063 win/s), with the `CGBN kernel active` banner confirming the kernel and `MINING_JUMP2_VERIFY` parity `bad_windows=0 bad_pairs=0`. In the jump2 hunt walker (K=1024, `--gap-hunt-min-merit 20`, ABBA 70 s arms) it wins **+4.7% windows at shift998** (87,040 vs 91,136; `win_s_avg` 1,243.6 vs 1,290.7, banner-confirmed) but is a **wash at shift1784 (−2.2%)**, so AL=12/16/20 default to 4 while AL≥24 stay at 8 (AL=32 hunt measured; AL=24/28 not yet A/B'd). Every number in this row is **sm_86 (RTX 3070, CGBN's WMAD core)**; on another architecture (e.g. Pascal `sm_61` uses the XMAD core) A/B with the override before trusting the defaults. Rollback / A/B example: `GPU_FERMAT_TPI=8 ./bin/bench_fermat 12 40000 20` |
| `GPU_FERMAT_CGBN_SOA` | `1` | Layout of the CGBN MR candidate buffer: `1` = structure-of-arrays (`cgbn_fermat_kernel_soa_t`, host packs the limbs), `0`/`n`/`f` = array-of-structures (plain memcpy). Affects the **batch** submit path only (`gpu_fermat_submit_locked`); the chain's own walk kernel is a separate AoS kernel. **Measured 2026-09-24** (devbox 3070, `bench_fermat 12 <batch> 12`): AoS is **+11.3% at batch 2000 (1,003k vs 901k cand/s) and +7.5% at batch 20000 (1,453k vs 1,352k)** — but in the production pipeline (`FUSED_GPU=1`, `shift507_p74_lex_m30`, 3 workers, 60 s arms) the difference is **0.03% (14,259 vs 14,255 win/s, GPU acc/wall 0.915 vs 0.913)**: there the host-side SoA transpose cost and the kernel-side gain cancel. The default therefore stays SoA. Example: `GPU_FERMAT_CGBN_SOA=0 ./bin/bench_fermat 12 20000 12` |
| `GPU_FERMAT_NO_CGBN` | off | Measurement hook: forces the **scalar** Montgomery path (all AL limbs in one thread's registers) even where CGBN is available, so both arithmetic backends can be A/B'd at the same size from the same binary. They are not comparable by limb count alone -- CGBN runs TPI threads per candidate (1-3 limbs per thread plus inter-thread carries), the scalar path keeps everything in registers -- so this is how the "is CGBN the right backend" question gets a number instead of an assumption. Prints one `CGBN DISABLED` line to stderr when active. **Measured 2026-09-21** (devbox 3070, the same 45 s hunt arms as the `GPU_FERMAT_TPI` row, `scalar-path` confirmed by that DISABLED line): **768-bit 3020 vs 730 win/s (CGBN 4.2x faster), 1024-bit 1765 vs 239 (7.4x), 1280-bit 771 vs 110 (7.0x)**. So a straightforward register-resident 64-bit-limb kernel is far *worse* than CGBN, and the ~80% gap between the MR stream and the raw IMAD/issue bound is intrinsic to 64-bit-limb Montgomery on this GPU, not a CGBN tuning miss. Keep the hook for future backend questions |
| `GPU_MR_BATCH` | `8` | Windows per accumulated MR batch on the fused path (`1..64`; `1` = per-window, the old behavior). One `gpu_fermat_submit_device` per K windows instead of K small-batch launches. Measured on the dev host (RTX 3070, 8 workers, 20s runs, 0 failures): shift258 K=1 3047 → K=8 **5715 (+88%)**; shift509 K=1 1971 → K=8 **3211 (+63%)**. K=8 vs K=4 (all wins, no regressions): +6.5% (258), +2.7% (450), +4.5% (509), +1.4% (657), +0.7% (720), +1.9% (1008). Candidate counts per window are identical across K (verified per shift). Memory note: K=8 sizes the device candidate buffers at 8 windows; on ≤4 GB cards with 8 workers at shifts ≥ 1008 this may OOM and fail-closed to the CPU path |
| `GPU_MR_KERNEL` | `cgbn` (unset) | `cgbn` forces the CGBN kernel, `cios` the 32-bit-limb CIOS kernel, `sos` the SOS (Euler-Jacobi base 2) kernel at AL=20; unset keeps the production defaults. **At AL=20 (1280 bits, shift 768-1023) the kernel is chosen per submit by the batch band: SOS for batches > 7360 or in (4416, 5888], CGBN otherwise**; every other width is CGBN. See [The SOS kernel](#the-sos-kernel-al20) for the measurement and the band rule. `cios` selects the **32-bit-limb CIOS** MR kernel instead of CGBN — one thread per candidate, all limbs in registers, no shuffles and no barriers, so a warp carries 32 independent candidates in lockstep instead of CGBN TPI=8's 4. Instantiated for AL 5/6/12/16/32 (320/384/768/1024/2048-bit; 16 and 32 are the `--gap-hunt` widths at shift 720 and 1784); every other width stays on CGBN, so setting this never regresses a shift whose width has no instantiation. The wide instantiations need `cios_mr_base2`'s slim live set (n, y and the accumulator only — Mont(1) is recomputed after the squaring loop and the exponent bits are read out of n); the previous 6-array shape is what capped it at 24 limbs. **Do not "optimize" the outer multiply loop back to a full unroll: nvcc 12.4 (V12.4.131) segfaults on the 64-limb instantiation ("cicc: Segmentation fault", no diagnostic) and needs minutes on the smaller ones — `#pragma unroll 1` on that one loop keeps every width compiling in seconds.** **Any other value (unset, `cgbn`, a typo) keeps the CGBN/scalar default, so rollback is unsetting the variable.** Correctness: `tests/test_gpu_fermat` passes in both modes (0 mismatches, 0 false negatives vs GMP, AoS + SoA, AL=5/12/16/32 on CIOS, including partial-top-limb and half-width candidates). **Measured 2026-09-22 — the standalone win does NOT transfer to the chain:** in a pure large-batch MR stream (`tools/bench_cios_mr.cu`, GMP-validated, 8 streams x batch 2048) CIOS does **1,734,623 cand/s vs CGBN TPI=8's 1,387,762 (+25%)**, but end-to-end on the devbox 3070 (shift507 lex_m31, fused chain, `scripts/ab_mr_kernel.sh`) it is **slower**: 8 workers (VRAM-clamped to K=256-512) 7,260/7,007 vs CGBN 11,160/10,779 win/s = **-35%**; 4 workers (K=1024) 13,722 vs 14,924 = **-8%**; 2 workers (K=2048) 11,232 vs 12,393 = **-9%**. Reason: 1 thread per candidate needs ~16-24k threads in flight to fill 48 SMs, while the chain submits only a few hundred to ~2k candidates per MR launch; CGBN's 8-lanes-per-candidate shape fills the machine at any batch size. CIOS shows a *higher* `acc/wall` (more GPU-busy time per unit work) at *lower* win/s, i.e. it is more GPU-expensive in this regime, not less. **That is why the 2026-09-26 reopen targeted `--gap-hunt` instead** — the walk's jump2 rounds batch ~11.7k candidates per MR launch (33 windows x ~355 tests) — **and it still loses, at both large-shift widths**: devbox 3070, quiet GPU, fixed covers, fresh state file per arm, 25 s arms, 2 reps (win/s; µs per MR test in brackets): **shift 720 / 1024-bit (AL=16) CGBN 2095.5 / 2077.6 (1.25) vs CIOS 1359.8 / 1347.1 (2.18) = -35%**; **shift 1784 / 2048-bit (AL=32) CGBN 299.2 / 298.4 (8.50) vs CIOS 136.8 / 136.4 (18.95) = -54%**; tests per window are identical within the arms (268.3 vs 267.9 and 354.7 vs 353.5), so the whole delta is MR time (MR = 71/81% of the window at 720, 91/96% at 1784). Mechanism (`cuobjdump -res-usage` on the shipped binary): one thread per candidate hits the register ceiling as the width grows — 126 regs/192 B stack at 24 limbs, 172/256 at 32, **255 regs/576 B stack at 64** — while CGBN TPI=8 runs 86 regs/0 spill at 2048-bit, i.e. CIOS pays local-memory spill traffic for the arithmetic CGBN keeps in registers. Keep the instantiations (opt-in, zero production risk) for future backends: a 28-SM card needs far fewer threads in flight than this 46-SM devbox, so the shape is not universally ruled out. Example: `GPU_MR_KERNEL=cios FUSED_GPU=1 ./bin/gapminer --crt-file data/crt/m23/shift507_p74_lex_m31.txt --threads 2 --enable-gpu-fermat` |
| `CRT_ROW_SELECT` | off | Experimental CRT miner option: `observe` ranks all 64 rows and mines both halves; `select` mines only the best 32. See the [usage, restrictions and measured results](#experimental-crt-row-selection). |
| `CRT_ROW_SELECT_ALLOW_SUBMIT` | `0` | Set to `1` to permit real node or pool submission in `CRT_ROW_SELECT` mode; `--enable-submission` is still required. See the [live mining examples](#experimental-crt-row-selection). |
| `GPU_SIEVE_PAIR` | off | Experimental 2-window pair-batched fused mark (one kernel writes both ping-pong bitmaps). Measured **-58%** win/s on the dev host (8 workers / 1 GPU, shift258: 1262 vs 3022); the monolithic kernel starves extract/MR kernels at the GPU scheduler. Benchmark-gated — do not enable in production |
| `CRT_ROWS_BATCH` | `64` | CRT row-walk (Horizon-style): one header nonce yields several aligned bases `base + m·P` (P = the cover primorial), amortizing the per-window SHA256 + CRT alignment over a batch of rows (`0` disables, `1..1024`; the remaining nonce space `(2^shift − nadd0)/P` also bounds the rows — ~64 rows at shift507 with the p74 cover (log2 P = 500.5), only ~8 at shift512 with the p75 cover (log2 P = 509.0)). That starvation is measurable and matters: at shift512, ctr_bits=3 (7 rows) costs ~9% of win/s versus a ctr_bits≥6 cover at the same shift (measured 2026-09-17, quiet GPU, K=128 chain, identical 120.3 MR tests/window: 4809/5047 win/s for `shift512_p75_lex_m30` vs 5288 for `shift509_p74_strong_m32` and 5229/5464 for a freshly generated 73-prime `--ctr-bits 20` file, so **any shift512 benchmark number taken with the p75 file is ~9% low**). Rule of thumb: keep `ctr_bits ≥ 6` (≥ 64 rows, the measured saturation point); the shipped m23 table uses 8, and the production fleet configs are all in that regime. On the fused GPU path (`FUSED_GPU=1`) rows > 1 additionally switch to the **row-batch mark**: one residue sweep computes `base mod p` AND `P mod p` on-device, then one kernel marks all row bitmaps (rank-major: thread = prime, rows in the inner loop). The per-row first-odd-offset flips with the row parity only when P is odd (some covers have an even primorial P — the even-P grid bug was caught by a false-gap flood and fixed; `test_gpu_sieve` covers both step parities). Measured at shift507 with kernel accounting (`GPU_SIEVE_TIMING=1`, fused chain, chunk 32, 1 thread, 120 s): **rows=64 → 2861 win/s vs 2428 with the row walk off (+17.8%)**; mark cost only drops 0.138 → 0.121 ms/window while the per-window SHA256/alignment/launch bucket drops 0.077 → 0.032 ms/window (this supersedes the older "statistically neutral at 4 threads" note). Correctness: parity-verified per row vs the CPU sieve. With `GPU_MARK_SPLIT` (default on) the dense part (`p ≤ window`) of that marking is chunked over (prime, row, chunk) work items instead of one thread per prime — see `GPU_MARK_SPLIT` below (that is where the row batch's mark cost went: 32% → 3.5% of wall). Example: `FUSED_GPU=1 CRT_ROWS_BATCH=64 ./bin/gapminer --crt-file data/crt/m23/shift507_p74_lex_m30.txt --threads 4 --enable-gpu-fermat` |
| `GPU_MARK_SPLIT` | on | Dense marking for primes `p ≤ window` is done by **chunked work items** — one per (prime, row, odd-slot chunk) — instead of the per-prime walk (rows in the inner loop), on **all three** fused marking shapes: the CRT row batch, the single-window mark (`rows == 1`, e.g. `CRT_ROWS_BATCH=0`) and the 2-window pair batch (`GPU_SIEVE_PAIR=1`). Same slots marked (bit-exact: `test_gpu_sieve` `split-rows` + `pair rows1` cases cover both stride parities, the split+sparse mixed table, forced chunk sizes and both ping-pong windows) at **~9–14× less mark kernel time**: **+47–55%** windows/s on the row batch (shift512 and shift507), **+43%** single-window (`CRT_ROWS_BATCH=0`: 2399 → 3439 win/s, mark 33.7% → 5.3% of wall), **+40%** pair batch (2400 → 3354, mark 33.7% → 5.2%), and **+16%** on the standalone `--gap-hunt` walk used by the fleet (shift507, min-merit 19, default 10M hunt depth: 724/726 → 839/845 win/s, order swapped — smaller because the walk is CGBN-MR-bound). Cost model behind it (`tools/bench_mark.cu`, `make bin/bench_mark WITH_CUDA=1`): the old walk's time is set by the warp with the longest trip count (the `p = 3..131` warp walks `W/3` slots per row) and 73% of it is the marking loop, **not** the atomic store — which is why cutting atomics by 4.5× was a −15% regression and why the 100k→2M sieve-depth sweep was flat. `0` disables (falls back to the per-prime walks, byte-for-byte the old behavior); it also fails closed to them if the prime table is not ascending (the split domain is the `p ≤ window` prefix of the table). Expensive MR tests per window unchanged in all A/Bs and `MINING_JUMP2_VERIFY` parity clean (1173 flights at rows=64, 1138 at rows=1). **2026-12-15, row-batch dense split rewritten:** chunk index moved to `blockIdx.y`, power-of-two row count is a shift/mask, row offset and ceil-div use the Barrett `inv_p` table instead of 64-bit divisions; ncu on the shift-998 shape (rows 64, W 20915) 9.7M -> 4.8M warp instructions and 370-456 -> 198 us, `bin/bench_mark` mark 436 -> 343 us and API 598 -> 505 us (details and the sparse-walk fix in "GPU sieve row-batch marking" above). Example: `GPU_MARK_SPLIT=0 FUSED_GPU=1 ./bin/gapminer --crt-file data/crt/m23/shift512_p75_lex_m30.txt --threads 1 --enable-gpu-fermat` |
| `GAP_HUNT_TIMING` | off | Hunt diagnostics: adds three lines to the periodic tick — **GPU kernel split** (mark/extract/resid/MR per window and as a share of the window; `resid=` = residue-preparation kernels, 2026-10-03; arms the same CUDA-event accounting as `GPU_SIEVE_TIMING`, which it enables automatically), **host stage split** (setup / mark / extract / submit / detect per window) and **chain bookkeeping** — per-window MR candidates by phase (`ff` = first-prime scan, `jb` = jump-back hops, `fe` = gap-end scan), rounds/1k-win, hops/1k-win, emits/1k-win and the per-hop cost (`jb-slices/hop`, `jb-tests/slice`, `ext/hop`). Measured 2026-10-03 (shift507 `p74_lex_m30`, 2M depth): the per-hop cost is threshold-independent (2.22 slices × 12.4 tests at BOTH merit 10 and merit 18) while the hop count scales as `span/thr` ≈ `1/threshold` (9.5 vs 5.0 hops/window, ratio = threshold ratio) — that is the entire merit-10 vs merit-18 chain penalty (jb 261 vs 136 tests/window; `ff` stays ~27 and `fe` is negligible, 0.5 vs 0.0 — so report-side 'resolution pipelining' has no lever here). The chain-round slice schedule is also at its optimum: an offline simulator on 30 dumped windows (see `GHDBG_DUMP_RANGE`) reproduces the walk exactly (9.43 vs 9.51 hops/window at merit 10) and shows every (wave, chunk) variant trades fewer tests for more rounds at equal or worse wall. Diagnostics only — leave it off in production. Measured at shift1017 `p130_lex_m30`, jump2, chunk 64, 2M depth (RTX 3070): window 1748 µs — **MR 1538 µs (88%)**, extract 68 µs (4%), mark 32 µs (2%), with ~65 µs (3.5%) of host-side call time outside the kernels → the walk is MR-throughput bound and the host sieve side is no longer a lever. At shift507 the same split is MR 387 µs (67%) of a 576 µs window (mark 8%, extract 5%). The chain line also prints `pref-qty=` (the live next-flight fill quantum, self-tuned since 2026-10-07; see the `GAP_HUNT_PREFETCH` row). |
| `GPU_MARK_SPLIT_SLOTS` | `4096` | Odd slots per marking chunk when `GPU_MARK_SPLIT` is active (clamped to `32..4096`; chunks per row = `ceil(window / slots)`, capped at 1024). The optimum is broad: 32–128 chunks per row all land within noise at shift512 (isolated bench: 21 µs at 64 chunks vs 42 µs at 8 chunks vs 757 µs for the per-prime row walk). Example: `GPU_MARK_SPLIT_SLOTS=64 FUSED_GPU=1 ./bin/gapminer --crt-file data/crt/m23/shift512_p75_lex_m30.txt --threads 1 --enable-gpu-fermat` **Default 4096 since 2026-10-06 (was 160).** The split kernel maps one thread per (prime, row, chunk) work item and most items find no multiple of their prime inside their chunk, so the *item count* — and the SM time the mark steals from the MR kernel — scales with the **chunk count**, not with the marks actually set: at shift507 the default 160 means 152 chunks/row = ~110 M no-op items per window. Measured end-to-end in the fused chain (dev 3070, shift507 `p74_lex_m30`, live difficulty, 4 workers, interleaved arms, tests/window identical at 65.1): **19,148 win/s at 152 chunks (160) → 20,162 at 6 chunks (4096) = +5.3 %** (2560 → 20,355, 1280 → 19,975, 640 → 19,953, 320 → 19,518); 2 workers +5.1 %, 1 worker +0.3 % (host-bound, neutral), shift1017 4 workers 4,179 → 4,255 (+1.8 %, within arm spread). The isolated kernel bench above prefers *more* chunks because it measures the mark alone; end-to-end the coarser grid wins because the card is saturated with MR work. The clamp stays `32..4096`, so a geometry that wants the old behaviour pins `GPU_MARK_SPLIT_SLOTS=160`. **After the 2026-12-15 dense-split rewrite** (chunk in `blockIdx.y`, Barrett arithmetic) the isolated sweep at the shift-998 geometry (rows 64, W 20915, `bin/bench_mark` real API, mark kernel only) reads 4096: 343 us, 2048: 296, 1024: 288, 512: 319, 256: 407 - the kernel is now memory/atomic-bound and prefers finer chunks, by 16% at 1024; end-to-end 4-worker arms at shift 998 (33-46 s, taken before the rewrite) did not resolve it (4096 vs 2048 means 4454 vs 4723 win/s over 4 arms each, arm spread +-6% under the 220 W GPU power cap), so the production default stays **4096**. |
| `MINING_JUMP2` | **on** | **No-test chain** (Horizon M19-style certificates) on the fused CRT mining path: per-window backward-search chain in chunked MR rounds shared across K flight windows (~3× fewer MR tests per window; stops at the merit frontier — every skipped interior gap is provably below threshold). **Default on since 2026-09-15** (measured +70–76% windows/s, see below); `MINING_JUMP2=0` restores the full scan. **Inert without `FUSED_GPU=1`** (the chain lives on the fused pipeline; without that gate `chain_on` stays 0 and the run is a plain full scan). Works with `HALF_CLASS`/`QUARTER_CLASS` (the chain walks the class-filtered survivor list; reported visible pairs are identical to the full scan's and hidden interiors are resolved by the existing on-demand machinery). Each worker owns its GPU contexts (gather staging is per-worker), so the chain runs on every worker independently; `--threads` is therefore the number of chains and the measured optimum is **4 per card** (see the packing table under `--threads`), not one per GPU. Fail-closed: any chain error falls back to a full scan of the same flight, then to the CPU path. Disables the gap-dist health histogram (the frontier cut distorts small-gap frequencies, same policy as `HALF_CLASS`). Parity-verified via `MINING_JUMP2_VERIFY` vs the full scan: **0 mismatched merit-candidate sets** (2370 flights at shift507, 1173 at shift512 rows=64, 1138 at `CRT_ROWS_BATCH=0`). A/B on the dev host (RTX 3070, fused chain, 1 thread, default chunk 32, `GPU_MARK_SPLIT` on, 90 s per point, order swapped): shift512 `p75_lex_m30` **2353 / 2300 win/s full-scan → 4002 / 3994 with the chain (+70%)**, shift507 `p74_lex_m30` **2416 / 2423 → 4275 / 4250 (+76%)**, with expensive MR tests per window **620.7 / 622.0 → 120.1 / 120.5 (5.2× fewer)** at the same settings. (An earlier 300 s A/B measured +41%/+51% — the gain is larger now because the mark kernel no longer dominates the window.) Class modes (parity-verified, 0 mismatches): `HALF_CLASS` 1973 → **2630 (+33%)**, `QUARTER_CLASS` 928 → **1018 (+9.7%)** (quarter stays host-bound at 1 thread). 2 chain workers on one 3070: `3639 win/s` vs `2953` for one. Example: `MINING_JUMP2=0 FUSED_GPU=1 ./bin/gapminer --crt-file data/crt/m23/shift507_p74_lex_m30.txt --threads 1 --enable-gpu-fermat` |
| `MINING_JUMP2_BATCH` | `2048` | Windows per chain flight (`1..4096`; the compile-time cap was raised 128 → 256 → 512 on 2026-09-18, then 512 → 1024 (2026-09-19) and 1024 → 4096 (2026-09-21, together with the candidate-buffer right-sizing that made the larger K affordable) after the 2026-09-17 "K=256 corrupts the emitted set" verdict was traced to the **verifier**, not the chain: `MINING_JUMP2_VERIFY` replayed the whole flight's full scan in ONE submit (256 x ~1800 = 455k candidates at shift512, 256 x ~2676 = 685k at shift1017) and the MR staging cap (320000) truncated it, so the verifier reported the untestable tail as `bad`; the replay is now sliced at the context cap and every size verifies clean — K=256: 214 flights at shift512 and 67 at shift1017, K=512: 123 flights, all `bad_windows=0 bad_pairs=0`, while the chain's own submits are K x chunk = 16k candidates, far below the cap). **This batch is a lever that has not saturated:** shift512 5264 (K=128) → 6113 (K=256) → **6725 win/s (K=512)**; shift1017 1498 → 1788 → **2014 win/s**. The cost is device memory — the sieve sizes its candidate buffers as `2 x odd_interval_size x K x limbs x 8 B` (shift512 K=512 ≈ 1.6 GB, shift1017 K=512 ≈ 4.6 GB; measured 5.6/8 GB used) — so lower K on cards with less free VRAM; an allocation failure fails closed to the CPU path, never to a wrong result. The per-round gather/submit/collect latency is amortized over K windows. **Default raised 64 → 128 (2026-09-17, +35% measured** on the quiet dev GPU, shift512 `p75_lex_m30`, 1 thread, fused chain, chunk 32, 45 s runs, order swapped: K=64 3902/3780 → K=128 5218/5175 win/s, identical 120.3 MR tests/window), parity-verified with the new default: 377 clean `windows=128 bad_windows=0 bad_pairs=0` flights, 0 bad). **Raised 128 → 256 (2026-09-18): +17% at shift512** (`p75_lex_m30`, 1 thread: 5264 → 6113 win/s, 119.7/122.6 → 141.4/143.3/141.5 mH/s) **and +19.4% at shift1017** (`p130_lex_m30`: 1498 → 1788 win/s), both parity-verified with the sliced replay). **VRAM is the binding constraint on 8 GB cards (measured 2026-09-19):** one production instance at shift509 with 2 workers and K=512 holds **4.9 GB**, so a second overlapping instance exceeds 8 GB and its `cudaMalloc` fails — the worker then **fails closed to the CPU sieve (~19 win/s instead of ~11.5k, i.e. ~600×)**. That failure now prints the needed size, the candidate capacity x K x limbs that set it, `cudaMemGetInfo` free/total, and the fix (`lower MINING_JUMP2_BATCH`) — and since 2026-09-21 that capacity is no longer the pathological `odd_interval x K` but the measured survivor density (see `GPU_EXTRACT_CAND_CAP`), so the same K costs ~4.4x less VRAM. Run one instance per 8 GB card, or lower K; K=256 halves the candidate buffers for ~10% less throughput. **Re-measured at the current chunk 12 (2026-09-19, shift507 `p74_lex_m30`, 100 s arms):** K=128 7,053 → K=256 9,773 → **K=512 11,192 win/s (+59%)** at an *unchanged* 79.6 MR tests/window — K grows the MR batch without adding a single MR test, which is exactly why it beats a bigger chunk. Batch fullness, not the round count, is the lever here: at K=128/chunk 12 a flight costs 34 rounds of which ~27 carry only ~12 candidates each (mean 297 per round) and the GPU retires 561k tests/s, versus 891k at K=512; a "widen the tail chunk" variant was derived from those round counts, implemented, and **refuted** (a round trip costs ~10 µs against a ~3-4 µs MR test, so the whole tail overhead is ~0.6% of wall). Worker count is dominated by batch too: **1** worker at K=1024 (8,434 win/s) beats **2** workers at K=128 (7,053). K is VRAM-bound on this 8 GB card at 512 with 2 workers (4.9 GB) — **K=1024 fails `cudaMalloc` at shift507 as well and falls closed to the CPU sieve**, so the compile-time cap was raised 512 → 1024 (2026-09-19) only to make K=1024 reachable on 12 GB cards, where 2 workers × K=1024 ≈ 6.4 GB fits (extrapolated ~12.9k win/s; not yet measured locally). **K=768 measured (2026-09-21, 2 workers, chunk 12, ABBA 70 s arms):** 11,601 / 11,630 win/s vs K=512 11,337 / 11,166 = **+3.2%** (overlapping ranges, so the sign is solid but not the size), at ~3.7 GB per worker — 2 workers = 7.4 GB, which fits an 8 GB card with a light desktop. This is why the cap raise matters on the dev box too: K=768 was simply unreachable before it. **After the buffer right-sizing (2026-09-21, same box/cover, ABBA 70 s arms):** K=512 11,374 / 11,606 → **K=2048 12,398 / 12,397 win/s (+7.9%, non-overlapping)**, K=4096 11,963 / 11,623 (the batch saturates there; one 9,553 reading was an outlier) — at an unchanged 79.5 MR tests/window, so the whole gain is `tests/s` (913k → 984k). The control arm that pins the OLD capacity (`GPU_EXTRACT_CAND_CAP=17916`) measured 11,261 win/s, i.e. the right-sized default is not a regression. Parity with the right-sized buffer: **211 flights, `windows=512 bad_windows=0 bad_pairs=0`, 0 buffer/OOM/fallback messages.** **Default raised 512 → 2048 (2026-09-21)** on the strength of that measurement (K=2048 +7.9%, K=4096 saturated), and the batch is now **clamped to the card at start-up**: each worker plans for its share `(free VRAM − 256 MiB) / ceil(nthreads / gpu_count)` and halves K (floor 256) until the candidate buffers fit, printing `[Worker 2] MINING_JUMP2_BATCH 4096 -> 2048 (candidate buffers need 3200 MiB at K=4096 but only 6418 MiB is free)`. Reason: an oversize K is not a correctness risk but a throughput one (cudaMalloc fails and the worker falls closed to the CPU sieve, ~600× slower), so the default must not be able to break on a smaller card or a higher shift. **Host arrays right-sized in the same pass (2026-09-22):** the per-flight offsets/offsets-sorted/is_prime arrays used to be `candidate_capacity × K` = one entry per ADDER per window (~36× more than the ~1,000 survivors a window actually has at shift507); they now use the same survivor-density rule as the device buffers and the sieve's capacity is pinned to the allocation (`gpu_sieve_set_cand_cap_limit`), so host and device cannot disagree and an extraction that does not fit fails closed instead of overrunning the host array. Measured effect at shift507/K=2048 with 2 workers: **peak RSS 674 MB** (the arrays alone used to be 2 × 1.32 GB), with no throughput change and parity still clean.
Verified: default K=2048 at shift507 with 2 workers (11.8k win/s) and with 3 workers (all three clamp to 2048, no OOM); at **4 workers the VRAM auto-clamp lands on K=1024** (4 x 1600 MiB at K=2048 does not fit an 8 GB card) and **K is a WASH there**, so the clamp's choice costs nothing: 4 workers at K=1024 is a CLEAN arm (all four workers at K=1024, no clamp) = 15,020 / 14,827 win/s, while a requested K=1536 could NOT be tested cleanly on this box — the auto-clamp is applied **per worker** from the free VRAM that worker sees at its own init, so the later workers dropped to K=768 / 384 and those mixed arms landed at 15,287 / 14,983, i.e. the same as K=1024 within the arm spread. Two consequences worth knowing: a larger K buys nothing measurable at 4 workers here, and **the startup log can show different `K=... windows` values for workers on the same card** (measured: 1536/1536/1536/384 and 512 x 5 / 256 x 3), so read each worker's own line instead of assuming they are equal. Parity at the new default is **54 flights, `windows=2048 bad_windows=0 bad_pairs=0`** (and 48 flights with the right-sized host arrays). **Default plan trades candidate capacity for K (2026-12-16):** the clamp below used to halve K whenever the full-window candidate estimate did not fit the worker's VRAM share; it now first lowers the per-window capacity to what fits `(avail / (K x per_slot))`, down to a floor of `odd_max/18`, and only then halves K (see `GPU_EXTRACT_CAND_CAP`). At shift 998 / 4 workers this keeps **K=2048** (was 512/1024) at **6157 win/s**, and at 2 workers `MINING_JUMP2_BATCH=4096` keeps K=4096 (was 2048) at **5734 win/s** — no env var needed. Example: `MINING_JUMP2_BATCH=256 FUSED_GPU=1 ./bin/gapminer --crt-file data/crt/m23/shift509_p74_covermax_m38.txt --threads 2 --enable-gpu-fermat` |
| `MINING_JUMP2_CHUNK` | `8` | Survivor chunk size for one backward-search step (`8..512`). The chain tests a whole C-wide slice and keeps only **one** prime from it (the first when searching forward, the last when searching backward), so a bigger chunk means fewer rounds but more wasted MR tests per anchor, and a smaller chunk the reverse. **Default 12 since 2026-09-19 (was 32)** — measured on the dev host (RTX 3070, `shift509_p74_covermax_m38`, live difficulty ≈ 23.6, fused chain, 90 s arms, run-to-run spread ~4-5%): win/s at 2 threads = 10923 (8), **11161 / 11652 (12)**, 11052 (14), 10877 / 11457 (16), 11183 (20), 10636 (24), **9437 (32, the old default, old binary)**; at 4 threads 12 → **11680** vs 16 → 10742; at 1 thread 12 → 7298, 16 → 7168, 20 → **7774**, 32 → 7305. So the flat optimum is 12..20 (the ordering inside it is not resolvable at ±4-5%), 8 and ≥24 are clearly worse, and **chunk 12 is a safe single default: it matches the old default at ONE worker per GPU (7298 vs 7305) and is 18-21% faster at the production packing of 2+ workers per GPU**. Wasted MR tests per window scale with the chunk: 72.8 (8), 79.7 (12), 87.1 (16), 120.2 (32). **Chunk 12 re-confirmed at the now-default K=512 (2026-09-19, shift507 `p74_lex_m30`, 2 workers, 80 s arms):** 12 → **11,277** vs 24 → 10,616 win/s; the bigger chunk adds +29% MR tests per window (79.6 → 102.8) for a batch that K=512 already saturates, and pushes `extract` from 52.8% to 82.6% of wall. At large K keep the chunk at the small end. **Chunk 8 re-tested at large K (2026-09-21, ABBA 70-80 s arms, 2-3 workers):** it is a WASH once K is large — 1w/K=1024 8,003 (12) vs 7,731 (8) = −3.4%; 2w/K=512 11,252 vs 10,929 = −2.9%; 2w/K=768 11,616 vs 11,757 = +1.2%; 3w/K=512 13,068 vs 13,143 = +0.6% (arm spread ~±5%, so only the two negative arms resolve). Chunk 8 reliably cuts MR tests per window (79.5 → 72.5, −8.8%) but loses a comparable share of tests/s, because halving the chunk halves the per-round batch (K × C) and doubles the round count; the two effects cancel. Keep 12 — the earlier "8 is clearly worse" verdict was measured at K=128, where the batch was starved. Emitted-set parity vs a full scan is verified at chunks 12/16/24/32 (`bad_windows=0 bad_pairs=0`, ~900 flights each, `--merit 16`). Example: `MINING_JUMP2_CHUNK=16 FUSED_GPU=1 ./bin/gapminer --crt-file data/crt/m23/shift509_p74_covermax_m38.txt --threads 2 --enable-gpu-fermat` **RE-SWEPT 2026-10-06 on the CURRENT build and the production 4-worker packing, and the default is now 8:** dev 3070, shift507 `p74_lex_m30`, live difficulty 23.22, fused chain, 4 workers, K clamped to 1024, interleaved same-binary arms (5 batches, 12 paired arms, 35-40 s each): pooled **20,427 (8) vs 19,456 (12) win/s = +5.0 %** (per-batch +3.0 %, +3.3 %, +7.9 %), with **MR tests/window 70.2 → 65.1 (−7.3 %) in every single batch** — the two independent signals agree. Mechanism (measured on the same build): wall per window = **22.0 µs of mark+extract+resid + 0.44 µs × MR tests**, so MR is 58 % of the wall and the per-window sieve floor the other 42 % (`MINING_JUMP2=0` full-scan arm: 554.4 tests → 3,320 win/s vs 65.2 → 19,926, which is where the slope comes from; a `--merit 120` arm (23.4 tests → 30,920 win/s) confirms the intercept). A C-wide slice costs the survivors it contains and keeps only one prime, so C/2 of the slice that contains the found prime is burned on average; at this worker count the card runs at 99-100 % GPU utilization and the extra rounds are nearly free on the host, which is why the small end wins here. The 2026-09-21 verdict above ("chunk 8 is a wash at large K") was measured at **2-3 workers**, where the round cost is not yet free; today 2 workers measure +3.6 % (16,834 → 17,444) and 1 worker is neutral (11,285 (12) vs 11,264 (8), −0.2 %), so single-worker setups lose nothing and can still pin `MINING_JUMP2_CHUNK=12` (also the wave interaction differs there: wave 2 costs ~2 % at 1 worker). Below 8 the round count takes over: 6 ≈ 8 (within noise), 4 → −4 %, 2 → −28 %. Parity re-verified at the new default: `MINING_JUMP2_VERIFY=1` **308 full-flight replays, bad_windows=0 bad_pairs=0**. Example: `MINING_JUMP2_CHUNK=12 FUSED_GPU=1 ./bin/gapminer --crt-file data/crt/m23/shift507_p74_lex_m30.txt --threads 1 --enable-gpu-fermat` (single-worker pin) |
| `MINING_JUMP2_WAVE` | `6` | **BEACON-style adaptive wave start** for the chain: each window's scan tests chunks w0, 2·w0, … capped at `MINING_JUMP2_CHUNK`, so small slices are used near the anchor (where the searched prime usually sits) and large ones far out (where the round count matters). `0` (or ≥ the chunk cap) forces the fixed chunk — the pre-2026-09-28 behaviour. Same mechanism as `GAP_HUNT_JUMP2_WAVE` on the hunt walk. Measured 2026-09-28 (dev 3070, shift509 `p74_covermax_m38`, 1 thread, 90 s arms): 8,761 win/s (wave 0) vs **8,943 / 8,814 / 8,784 (wave 6) = +0.6–1.0 %**, MR tests/window 79.6 → 76.9 (−3.4 %), the extra rounds absorbing the rest; no clean arm ever lost to the baseline (one 2,965 outlier under external load did not reproduce — repeat 8,913). Parity: `MINING_JUMP2_VERIFY=1` clean (`bad_windows=0 bad_pairs=0` on 2048-window full-flight replays). Example: `MINING_JUMP2_WAVE=6 MINING_JUMP2_CHUNK=12 FUSED_GPU=1 ./bin/gapminer --crt-file data/crt/m23/shift509_p74_covermax_m38.txt --threads 1 --enable-gpu-fermat` **Re-checked 2026-10-06 at the new chunk default 8** (4 workers, interleaved arms): wave 6 → 19,977 vs wave 2 → 20,075 win/s (within noise, and wave 2 tests 63.9 vs 65.1/window), but at ONE worker wave 2 costs ~2 % (11,059 vs 11,264) because the extra rounds are exposed there — so the default stays 6, which at chunk 8 means slices 6, 8, 8. |
| `CRT_WINDOW_OWNED` | unset (legacy geometry) | **Yield-trimmed CRT window** for the CRT mining path: when set to `U` adders (`>= 1024`) the miner drops the 4096-adder back-lookahead (`back_limit = 0`), owns gap starts `[0, U)` and scans `[0, U + needed_gap)` instead of the legacy `[base - 4096, base + 2*needed_gap)` scan. With a fixed scan of `U + needed_gap` only starts `< U` can have their endpoint inside the window, so `U` must cover the cover's yield mass: on `shift998_p128_y24p5_m40.txt` at live merit 24.5 the cover yield model gives starts `[0, U)` = 1.15e-7/window at `U=4000`, 4.00e-7 at `U=8000`, 8.38e-7 at `U=16000`, 8.50e-7 at `U=18000` vs 8.80e-7 for the legacy owned range `[-4096, needed_gap)` — **`U=4000` loses 87 % of the yield** (fleet: 0 candidates in ~10 min at 11.4k win/s; do not use). Measured on the dev RTX 3070 (`--threads 4`, `--sieve-primes 16000000`, `--merit 24.5`, 62 s arms): legacy 6.1k win/s at 96 MR tests/window → **`U=16000` 8.6k win/s at 65 tests/window (+41 %)**, `U=18000` 8.5k at 67 tests (same blocks/h within noise), `U=20000` 7.6k at 75 tests (3rd chain probe starts, +22 %); model yield ratio ×0.952 at `U=16000` → **~+34 % blocks/h**. Fleet (2x RTX 3060, `--threads 8`, 16M, live merit 24.48): legacy 7.7-7.9k win/s at 97 tests → **`U=16000` 10.6-11.2k win/s at 63 tests (+40 % win/s)**; first 8 live min: 6 candidates, 6/6 accepted blocks, 0 rejects, 1.13/Mwin (n=6, consistent with the model's 0.84/Mwin plus the ~1.2x underprediction seen historically → ~35-40 blocks/h expected for the pair). Chain parity `MINING_JUMP2_VERIFY=1` clean (`bad_windows=0 bad_pairs=0`, 2048-window replays at merit 18/20). Example: `CRT_WINDOW_OWNED=16000 MINING_JUMP2=1 FUSED_GPU=1 GPU_SIEVE=1 ./bin/gapminer --crt-file data/crt/m23/shift998_p128_y24p5_m40.txt --threads 4 --enable-gpu-fermat --sieve-primes 16000000` |
| `MINING_JUMP2_VERIFY` | off | Dev-only parity check: full-scans every flight and compares the emitted merit-candidate sets with the chain (doubles MR work — benchmark/validation only) |
| `CUDA_BLOCKING_SYNC` | off | Env-gated `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` before the first CUDA call (covers both `--gap-hunt` and mining): the CUDA context SLEEPS in `cudaEventSynchronize` instead of spin-waiting. **Measured −19.8 % win/s on the 4-worker mining packing (2026-10-02, ABBA 60 s: base 18,053/18,568 vs 14,633/14,729)** — at this packing the spin-wait does not starve the other workers' host work and the sleep wake-latency dominates every chain round. Kept for packings with many more workers than logical cores; default off. Example: `CUDA_BLOCKING_SYNC=1 ./bin/gapminer --enable-gpu-fermat ...` |
| `HALF_CLASS` | off | Two-pass scan: sieve/test only residues `{1,7,11,13,17,19,23,29} mod 60`, verify the hidden classes on demand (~2× fewer MR candidates; non-CRT +87% at shift 55, CRT fused +14.6% at shift509 — **both measured on the pre-chain scan path**); disables the gap-dist health histogram. In CRT mode the covering template pre-filters the verification and the back-lookahead stays unfiltered. **REFUTED as a throughput lever on the fused chain (2026-10-02, production geometry: base 18,220 vs HALF 13,536 = −25.7 %, QUARTER 3,093 = −83 % win/s):** the chain's tests/window is ~independent of survivor thickness, so the mode only adds the hidden-resolution work (trigger ~every window at merit 16). Keep it for correctness studies only — parity tests green |
| `GPU_EXTRACT_CAND_CAP` | auto | Candidate-buffer capacity in **slots per window** (the extract/pack buffer that holds survivors, and whose size used to be one slot per odd position = the pathological "every odd slot is a survivor" bound). With the default (unset/0) the capacity starts at `max(4096, window/8)`, is right-sized after the FIRST measured window to `4 x survivors + 1024` (applied at the next flight boundary, never mid-flight), and GROWS (loudly, `slots/window` reported) if a later window needs more — it is never truncated, because a dropped survivor would make two non-consecutive primes look consecutive, i.e. a false gap. The kernel signals overflow in the high bit of the count word it already publishes, so the check costs no extra CUDA call. Measured survivor density at shift507 / 2M-3M sieve primes: **1,000.2 per 17,916-slot window** (380.2M survivors / 380.1k windows), so the old allocation was ~18x oversized; the effect is that the same `MINING_JUMP2_BATCH` now costs ~4.4x less VRAM (K=1024 went from "needs 2 x 1680 MiB, device free 1363 MiB → fails closed to the CPU sieve" to ~0.77 GB/worker), which is what lets K reach 2048-4096 at all. Setting a positive value pins the initial capacity (useful for experiments and for reproducing the old behaviour: `GPU_EXTRACT_CAND_CAP=17916` at shift507). The capacity is additionally pinned from BELOW by the callers' host arrays (`gpu_sieve_set_cand_cap_limit`, see `MINING_JUMP2_BATCH`/`GAP_HUNT_BATCH`): the host arrays hold the same dense layout, so the device may never be able to hold more than they do — an extraction that does not fit fails closed loudly instead of overrunning host memory. Correctness is not traded away: on a capacity that is reached the extraction fails that window closed (loudly) instead of dropping survivors. Parity with the right-sized buffer: 211 flights `bad_windows=0 bad_pairs=0`; `test_gpu_sieve` 32/32. The hunt's `GAP_HUNT_BATCH` VRAM fit uses `min(estimate, GPU_EXTRACT_CAND_CAP)` when the variable is set (2026-12-16), so a deliberately lowered cap lets a larger K fit the card instead of being sized from the estimate and halved back. **The miner's VRAM planner now makes the same trade by itself (2026-12-16, `worker_gpu.c`):** when `MINING_JUMP2_BATCH` does not fit at the full design-window estimate (`max(4096, odd_max/8)`, 4602 slots/window at shift 998) it computes the capacity that DOES fit (`avail / (K x per_slot)`) and pins it with `gpu_sieve_set_cand_cap` if it is at least `odd_max/18` (2045 at shift 998), halving K only when even that floor does not fit. The floor still holds ~1.2x the survivors a design-merit window would produce and ~2x the live one: measured density is 917 survivors per 19,433 odd slots at shift 998 with the 28M sieve / merit 20 and 1,130 per 22,278 at live merit 23.3, stable to +-0.3 per window over 380k windows. Measured effect (dev 3070, shift 998, `p128_covermax_m40`, merit 20 override, 40 s runs): **4 workers now keep K=2048 with capacities 2188-2384 and run 6157 win/s** (previously the full estimate halved K to 512/1024, ~4,530-4,900 win/s; 5972 with `GPU_EXTRACT_CAND_CAP=2048` forced — the auto cap lands slightly higher and is 2.4x the measured 926 survivors/window), and **2 workers at `MINING_JUMP2_BATCH=4096` now keep K=4096 with capacity 2440-2442 and run 5734 win/s** with no env var. `MINING_JUMP2_VERIFY` parity with the traded capacity: 3 flights x 4 workers, `windows=2048 bad_windows=0 bad_pairs=0`; 0 overflow/OOM/fallback lines. Setting `GPU_EXTRACT_CAND_CAP` still pins the capacity explicitly and disables the trade. Example: `GPU_EXTRACT_CAND_CAP=8192 FUSED_GPU=1 ./bin/gapminer --threads 2 --enable-gpu-fermat` |
| `QUARTER_CLASS` | off | Generalizes `HALF_CLASS` to 4 visible / 12 hidden coprime classes (`{1,7,11,13} mod 60` visible). The containment lemma (every true qualifying gap is contained in a visible qualifying gap) guarantees no blocks are lost while the GPU MR load halves. Hidden resolution runs on the GPU MR pipeline (base-2+3 batch + BPSW only on MR survivors; falls back to the CPU path without CUDA), and the fused head is extended ~12·logbase in this mode to keep tail re-marks rare. **Old claim (+10.7 % vs HALF, 3515 vs 3176 win/s) was measured on the pre-chain scan path and does NOT transfer: on the fused chain (2026-10-02, shift509/merit 16/4 thr) QUARTER = 3,093 vs base 18,220 = −83 % win/s** (visible-gap resolution dominates; `acc/wall` 1.01 = host-bound). Parity unit tests stay green (a perf, not a correctness, refutation) |
| `GAPMINER_CPU_LIMBS` | off | Use the ported fixed-limb Montgomery Fermat/Euler path instead of GMP `mpz_powm` for the CPU-only Euler filter (slower than GMP 6 on the dev host; opt-in for hosts without GMP's tuned asm) |
| `GAPMINER_CPU_WINDOW_OVERRIDE` | `4` | Force the CPU limb path's exponentiation window width (`3`, `4` or `5`; `4` is the specialized default) |
| `GAPMINER_CPU_WINDOW_LOG` | off | Log the selected window width once per limb count (diagnostic) |
| `GAP_HUNT_CENTER` | `0` (off) | Experimental center-first bidirectional jump2 chain. `1` enables it; it searches both flanks and the center gap, uses the existing MR2 fence semantics and remains subject to their pseudoprime limitation. Requires `GAP_HUNT_JUMP2=1`, `GAP_HUNT_JUMP=0`, and `GAP_HUNT_QUARTER=0`. The walk banner reports `center=0` or `center=1`. Example: `GAP_HUNT_CENTER=1 GAP_HUNT_KMAX=1024 ./bin/gapminer --gap-hunt --crt-file data/crt/m23/shift507_p74_lex_m30.txt --gap-hunt-state /tmp/center.state --gap-hunt-out /tmp/center.txt` |
| `GHDBG_DUMP_K` | none | Bounded per-window dump for hunting a lost record: writes EVERY candidate (index, offset, MR verdict) of windows `<k>` .. `<k>+GHDBG_DUMP_RANGE-1` plus the prime offsets to `GHDBG_DUMP_FILE` (default `/tmp/ghdump_<k>.txt`), hard-capped at 300000 lines PER WINDOW (raised from 40000 when ranges were added; the file is opened append-per-window, so delete it before a run). It is how a missing gap is diagnosed (endpoint absent vs present-with-wrong-flag vs present-but-unpaired). **Gotcha (2026-10-03): the hook lives in the full-scan batch path, so with the default `GAP_HUNT_JUMP2=1` it never fires** — dump with `GAP_HUNT_JUMP2=0` (the candidate list and MR verdicts are identical either way; only the resolver differs) |
| `GHDBG_DUMP_RANGE` | `1` | Number of consecutive windows dumped by `GHDBG_DUMP_K` (2026-10-03). A range > 1 feeds offline chain simulators with a real candidate/verdict corpus; keep it small (30 windows ≈ 56k lines, ~2 MB). Example: `GHDBG_DUMP_K=100 GHDBG_DUMP_RANGE=30 GAP_HUNT_JUMP2=0 ./bin/gapminer --gap-hunt ...` |
| `GHDBG_DUMP_FILE` | `/tmp/ghdump_<k>.txt` | Destination of the `GHDBG_DUMP_K` dump. There is deliberately **no** "dump every window" mode: an earlier version of it wrote 8.1 GB in one run and took the editor down (`docs/BUILD_HYGIENE_INCIDENT.md`) |
| `GHDBG_SUBMIT` | off | Prints, once per process, the first `gpu_fermat_submit*` call with `count > 100000` together with the context's real `max_batch`. Use it to catch a stale-object/macro mismatch that would silently drop candidates |
| `GAPDEBUG` | off | CRT gap diagnostics (HALF_CLASS and full-class modes): for every emitted gap, log to stderr the window class, gap class endpoints, and the interior candidates with their MR flags; in HALF_CLASS mode also logs `[HIDDBG]` hidden-class resolution counters (candidates tested / primes found per resolved interval). Used to trace false-gap regressions; verbose — development only |
| `GAP_HUNT_BATCH` | `1024` | GAP_HUNT windows per accumulated MR batch (`1..8192`; raised 32 → 64 on 2026-09-15, 64 → 128 on 2026-09-17, **64 → 512 on 2026-09-18**, 512 → 1024 on 2026-09-21, 1024 → 4096 on 2026-10-07, 4096 → 8192 on 2026-12-16). **The K lever is FLAT: K=1024 1097 · K=2048 1089 · K=4096 1092 win/s (2026-09-22, dev 3070, shift998 `p128_covermax_m40`, min-merit 20, 45 s arms)** and re-measured 2026-10-07 (shift507 `p74_lex_m30` m16, KMAX=131072, self-tuned prefetch, so the fill is no longer the other bottleneck): **K=1024 8085.6 vs K=2048 7890 win/s** — the +32.5 % that 512 → 1024 bought does not continue, because the in-walk MR rate is batch-independent above a ~6k-candidate round (the standalone `bench_fermat` batch curve does not transfer: the per-round launch/alloc overheads it measures are overlapped in the walk) while VRAM doubles per K step. Default stays 1024. Note the 2026-09-22 arms above ran against a ceiling of 1024 (the file still said 1024 until 2026-10-07), so they measured K=1024 three times; the 2026-10-07 re-measurement is the first with a real 2048. `GAP_HUNT_BATCH` above the ceiling now reports the clamp on stderr instead of silently truncating (2026-10-07). The two flight structs are `static` (at MAX=8192 each is ~24 MB of BSS), and so is `gh_ctx` (its `jump_gaps` array is ~8.4 MB at 8192 — as a stack local it overflowed the 8 MB thread stack at that ceiling). Full sweep on the quiet dev GPU with the mode-aware bound below (jump2 on, min-merit 19, fixed k range 0..65535, emitted sets identical): shift507 **2452 (K=64) → 3156 (128) → 3601 (256) → 3824 win/s (512), +56%**; shift1017 **881 (128) → 1001 (256) → 1172 win/s (512), +33%**. Non-vacuous parity at min-merit 16 over k∈[0,131072): **15 gaps, set-identical** at K=512 vs K=64, 3434.6 vs 2291.8 win/s (**+49.9%**). A chain round pays a ~4 ms per-launch floor in the CGBN MR kernel, so more windows per round = cheaper rounds. **Device-memory cost is now `2 × cand_cap_per_window × K × limbs × 8 B`**, where `cand_cap_per_window` is the MEASURED survivor density (see `GPU_EXTRACT_CAND_CAP`: `max(4096, odd_interval/8)` at the first window, then 4× the measured count), printed by the walk banner as `vram_est=<MB>`. **Right-sized 2026-09-21 (the same change as the mining path):** the old formula reserved one slot per odd position, so shift1017 K=512 reported **6407 MB** and really used ≈7.3/8 GB; it now reports **967 MB** (an 8× honest correction) and K=1024 = **1934 MB**, which is why the old "on an 8 GB card at shift ≥ 1000 use `GAP_HUNT_BATCH=256`" advice no longer applies. Measured walk rate at shift998 `p128_covermax_m40`, min-merit 20, ABBA 40 s arms on the dev 3070: **K=128 773 win/s → K=512 971-1019 → K=1024 1025 win/s (+32.5% vs K=128)** — the K lever that the VRAM bound had blocked is now usable on an 8 GB card. Still fail-closed: an allocation failure is visible (`gpu_sieve: cands[0] alloc: out of memory`) and stops the walk, and a window denser than the reserved capacity GROWS the buffer loudly instead of dropping survivors. **Default raised 512 → 1024 (2026-09-21)** on the strength of that measurement, and the batch is now **clamped to the card at start-up** (same rule as the mining chain: halve K, floor 128, until the candidate buffers fit the free VRAM minus a 256 MiB reserve, with a loud `[GAP_HUNT] GAP_HUNT_BATCH X -> Y (...)` line). Verified at the new default: `batch=1024 vram_est=1934MB`, 1063 win/s, no clamp, no OOM. A walker cannot see other walkers on the same card (separate processes), so the clamp divides by the *process's* free memory only — when stacking several walkers on one GPU, lower `GAP_HUNT_BATCH` for all but the first. **Host arrays right-sized (2026-09-22):** the walk's offsets/flags arrays used to be `candidate_capacity × K`/per-adder (~16× oversized at shift998: `cumcap=48,380,928` at K=512), now the same survivor-density rule as the device buffers with the sieve pinned to it (`cumcap=6,046,720` at K=1024, i.e. 97 MB instead of 1.55 GB); a dense window fails closed rather than overrunning the host array. Measured: a K=1024 walker peaks at **456 MB RSS** and 617 emitted gaps at `--gap-hunt-min-merit 10` validate `bad=0` with `test_gap_hunt`. An allocation failure is visible (`gpu_sieve: cands[0] alloc: out of memory`) and stops the walk; it never falls back silently. The batch is bounded by the mode: with the full-scan head (`GAP_HUNT_JUMP`/`GAP_HUNT_JUMP2` off) it is clamped per window to the MR context's REAL per-call cap. Batch 128 measures **+19.6%** (shift507 `p74_lex_m30`, min-merit 19, fixed k range 0..65536, quiet GPU: 64 → 2435.1/2450.5 win/s, 128 → 2917.3/2924.8 win/s) and the emitted gap set is batch-independent at that setting, but **the default stays 64** because the larger setting only pays off when the batch fits the MR context's real cap: at min-merit 16 over k∈[0,131145) the K=128 and K=64 chains both emitted the same 15 gaps while the full scan emitted 11 — that discrepancy turned out to be **build hygiene, not gap logic** (a stale `gpu_adapter.o` carried the old 160000 candidate cap and every candidate past it was dropped silently; see `docs/BUILD_HYGIENE_INCIDENT.md`), and after the clean rebuild the same plain run gives 15/15 byte-identical to the chain. Batches are sized from the MR context's REAL per-call cap (`gpu_fermat_max_batch()`, printed as `mrcap=` in the walk banner), never from a compile-time macro: a stale object can carry an older cap and an oversize batch is then truncated silently (see `docs/BUILD_HYGIENE_INCIDENT.md`). The walk auto-reduces the batch when the density estimate does not fit and the fill fails closed. **Re-measured 2026-12-01 under the post-trim scan (the default K is now geometry-derived: `logbase >= 800` -> 4096, `>= 600` -> 2048, else 1024; explicit `GAP_HUNT_BATCH` still pins it):** the K lever is NOT flat once the scan is short - shift1017/p130 m10 **K=1024 1230 -> 2048 1361 -> 4096 1429-1440 win/s (+16.5 %)**; shift720/p98 m16 4466 -> 4936 -> 4965 (+11.2 %); shift1008/p129 m16 2648 -> 3078 (+16.2 %); shift450/p67 m16 1024 12238 vs 2048 12218 / 4096 12006 (keep 1024 there, -1.9 % at 4096). Every arm emitted an identical gap set (ABBA passes, `test_gap_hunt` bad=0 on 854 gaps at K=4096), and K=512 is still worse everywhere (shift1017 1047 vs 1230 at 1024).  The earlier "flat" verdict (2026-09-22 shift998, 2026-10-07 shift507) was measured at the long scan geometry, where a window cost ~1.6x more and 1024 already filled the flight. **K=8192 at shift 1017 (2026-12-16):** with the ceiling raised to 8192 the batch DOES pay at the wide shift: `GAP_HUNT_BATCH=8192 GPU_EXTRACT_CAND_CAP=2048` on `data/crt/hunt/shift1017_p150_y24_m30.txt`, min-merit 20, 2M sieve, ABBA 27 s arms (fresh state, final binary) gave **4985 win/s (4967.8 / 5002.7) against 4611 (4591.8 / 4630.0) at the default K=4096 = +8.1%**, tests/window unchanged (125), MR 191 vs 212 us/window, rounds/1k-win 4.3 vs 8.1; a 60 s soak (311,296 windows, 16 gaps >= m20, `test_gap_hunt` bad=0) ran without overflow. Why the cap is needed: on this 8 GB card K=8192 at the default cap (4096 slots/window) needs ~10.7 GB; lowering the per-window cap to 2048 (the cap=1024 probe reported 1345 survivors in a window at 1017, so 2048 leaves ~52% headroom) puts the candidate buffers at ~5.0 GiB. The VRAM fit now honours `GPU_EXTRACT_CAND_CAP` (it used to size the flight from the estimate and halved K back to 4096), and `struct gh_ctx` had to become `static` (its `jump_gaps[K*128]` is 8.4 MB at K=8192 and overflowed the 8 MB thread stack once the ceiling was raised). The default stays the geometry rule (4096 at logbase >= 800): a lowered cap is only known-safe once the survivor density for the cover is known, so K=8192 + `GPU_EXTRACT_CAND_CAP=<~1.5-2x measured survivors>` stays an explicit opt-in. |
| `GAP_HUNT_QUARTER` | off | **FALSIFIED experiment** — 4-visible-class scan + on-demand hidden resolution (containment lemma, exact — parity-tested identical to full-class). At record thresholds (merit ≥ 15) the visible-gap trigger fires ~1.3×/window (visible gaps inherit the σ-tail with mean merit ≈ 8) and CPU resolution costs ~40 ms each → 46 win/s vs 893 full-class. Kept off; exact but not profitable. **Fixed 2026-12-04:** since `GAP_HUNT_JUMP2` became the default (2026-09-15) `QUARTER=1` silently ran the jump chain, which walks only the visible-class candidates and never resolves the hidden classes, so it emitted FALSE gaps (shift450/p67, K=51200, min-merit 14: 19,846 records, every one failing `nextprime(start) == end`). Quarter now forces the batch walk (`JUMP`/`JUMP2` off, with a notice); re-verified byte-identical to full-class (41 gaps, shift450, K=20480, min-merit 12, `test_gap_hunt bpsw` bad=0) |
| `GAP_HUNT_ROWS` | `64` | **Row-walk fill** (2026-12-04, CUDA review item #4): up to R consecutive windows of a prefetch quantum are marked by ONE `gpu_sieve_mark_rows_from_base` call (one base reduction per block, cached `P mod p` as row step, sparse primes skip across rows on their Euclid lattice) and each row is extracted from the row arena. Measured on an RTX 3070, ABBA, gap sets byte-identical to `ROWS=0`: shift450/p67 m16 K=1024 **12.23k → 13.08k win/s (+7 %)** (the fill is that round's critical path), shift720/p98 +2 %, shift1017/p130 +1 % (MR-bound). `0` restores the pair/mw fill; turned off automatically with `GAP_HUNT_RESIDUE_CHECK`. Bigger quanta (R=128/256 with a larger `GAP_HUNT_PREFETCH`) were slower. Building it exposed a **parallel-extract clip bug** (`extract_item_survivors` clipped `lo`/`hi` relative to bit 0 of the 2-bit item): a range ending on an odd `hi` lost its last slot (the hunt's fo=1 windows: a possible missed gap at the window edge), and an odd `lo` re-included the slot below it, which compensated at head/tail splits. Fixed, with a deterministic test in `test_gpu_sieve` ("extract range clip"); emitted gap sets were unchanged on every checked range. `GAP_HUNT_DEFER_COUNT=1` measured +7 % at shift450 on its own (+14 % with rows) — still default off because it was neutral at shift720 |
| `GAP_HUNT_PIN_OFFSETS` | on | Pin the hunt walker's survivor-offset slices (**ON**; `0` disables). The fill copies each window's survivor offsets to host memory and, in fill-pipeline mode, deliberately leaves those copies in flight, so a pageable destination serialises them through the driver's staging path. Measured 2026-10-29, dev RTX 3070, `shift720_p98_lex_m40`, `GAP_HUNT_BATCH=2048`, min-merit 40, ABBA, three pairs of 55 s arms: **+4.2% `win_s_avg`** (pin 6993.6/6866.2/6863.9 vs 6662.7/6620.0/6610.9; every pin-ON run above every pin-OFF run; a single pair drifts between +1.9% and +4.6%, so use pairs). Cost is `~2 x GAP_HUNT_BATCH x win_cap x 8 B` of non-pageable RAM (~104 MB at K=2048), which is why it stays switchable: `GAP_HUNT_PIN_OFFSETS=0` for small-RAM hosts |
| `GAP_HUNT_KMAX` | none | Stop the walk at this k (tests/benchmarks) |
| `GAP_HUNT_JUMP` | off | **FALSIFIED experiment** — Kehrig-style per-window serial CGBN walk (jump-by-threshold + backward search, ~1.5 MR tests per prime instead of all survivors). Exact: parity-identical gap sets on shift507 (299/299) and shift1017 (411/411). But 6.3× slower at shift1017 (23.5 vs 147 win/s) — CGBN cooperative-test latency (~10 ms/test under load) cannot be hidden by 32-way window parallelism. Follow-up diagnosis: the 1017 batch path is **MR-bound** (147 win/s × 2,675 survivors = 393k tests/s ≈ CGBN AL=20 capacity scaled from the 907k/s AL=12 measurement); `GPU_FERMAT_TPI` 16/32 are slower than 8 at AL=20 (66 vs 44 vs 24 win/s). Kept off; reopen trigger: per-thread low-latency MR or a quiet dedicated GPU |
| `GAP_HUNT_JUMP2` | **on** | **Chunk-parallel backward search (Kehrig-exact, latency-free)** — the same jump-by-threshold chain semantics as `GAP_HUNT_JUMP`, but each step tests a CHUNK of survivors batched across all K windows (default 512) in one tight MR submit (gather kernel → `gpu_fermat_submit_device`), so the cooperative-test latency that killed the serial jump is hidden. Parity-verified: gap sets byte-identical to the full-scan batch path on shift507 (KMAX=128), shift1017 (KMAX=64), and the full 188k-window production range on shift998 (k 12819456..13007648, `test_gap_hunt` bad=0). A production false-gap bug (stale per-flight `jump_s/jump_e` pairs re-emitted against later windows) was fixed by resetting the per-fill record slots; `verify_gap_candidate.py` confirms the strict interior scan. Measured on the dev host (RTX 3070, record walker sharing the GPU, shift1017 merit 20): **~486 win/s vs ~159 full-scan = 3.0×** (stable across runs). Fail-closed: any CUDA error falls back to the batch path. **Per-window pair capacity:** the chain's result slots are a fixed `GAP_HUNT_JUMP_CAP` per window, raised **16 → 64 → 128** on 2026-09-18. The number of pairs a window needs scales *inversely* with the merit threshold, and 16 sat in the way of a recommended configuration — measured on shift507 `p74_lex_m30` (16k windows, quiet GPU): merit 10 → **2 pairs/window** (the fleet setting, 8× margin at cap 16), merit 3 → **14** (1.1× margin), merit 1 → **16 = the cap** and the walk STOPPED (`jump2 pair capacity reached`); re-measured with cap 64 the true merit-1 value is **43**, so the old ceiling was 2.7× too small. Lower thresholds are a documented record-rate lever (merit 10 ≈ 14× records/h vs 18), so the ceiling was a live trap rather than a theoretical one; 128 gives ~3× margin at merit 1 and 64× at the fleet setting, and costs 512 KiB of host arrays plus the same on the device for the serial jump path. A **startup advisory** now estimates the worst case from the geometry (`2 × odd_interval_size / thr`) and warns before the walk when it passes half the cap, so a too-low threshold is announced up front instead of killing the walk hours in. The walk summary reports `jump2_pairs_max=<n> cap=<n> jump2_cap_hits=<n>`, so the worst case is measured instead of assumed; the mid-walk guard stays fail-closed (truncating a chain silently would drop records). `GAP_HUNT_JUMP2_CHUNK` (default **16** since 2026-09-28, was 32 since 2026-09-15; 8..512) sets the per-window chunk size; it is coupled to `GAP_HUNT_BATCH`: with a 64-window batch the optimum is the smaller chunk (shift1017: chunk 32 → 679 win/s at 268 tests/window vs chunk 64 → 664 win/s at 390 tests/window; shift507: 2406 win/s at 222 tests vs 2283 at 369), while at K=32 the old default of 64 was better (425 vs 559 win/s) — a chain round pays a fixed per-launch floor, so the two knobs must be tuned together. **Chunk re-swept at K=1024 (2026-09-28) and the BEACON-style adaptive wave added: `GAP_HUNT_JUMP2_CHUNK` default 32 → 16, plus `GAP_HUNT_JUMP2_WAVE` (default 8) — each window's scan tests chunks 8 → 16 → 16 … capped at the chunk, so small slices are used near the anchor and large ones far out (`0` = fixed chunk, the pre-2026-09-28 behaviour). Measured (dev 3070, K=1024, emitted gap sets byte-identical): 1784/merit-21 284.8 → 302.0 win/s (+6.0 %), 507/merit-8 1694 → 1937 (+14.3 %), 1017/merit-10 603 → 668 (+10.8 %); tests/window at 1784/m21: 354.5 (chunk 32) → 309.1 (chunk 16) → 306.4 (wave 8).** **Re-measured 2026-09-15 with the current defaults** (`GPU_MARK_SPLIT` on, 2M hunt depth, fixed k ranges of 16384 windows, no competing GPU work): shift507 **888 win/s full-scan → 1799 win/s with jump2 (+103%)**, shift1017 **170 → 579 win/s (3.4×)** at the then-default K=32/chunk 64; with the 2026-09-15 defaults (K=64, chunk 32) the same fixed k ranges measure **2386 win/s (shift507, +27% vs K=32) and 677 win/s (shift1017, +21%)**. Chunk re-swept at K=64 (shift1017): 8=262, 16=456, 24=577, **32=679**, 64=664 win/s — with the bigger batch the optimum moves to the smaller chunk. With the mark split in place the walk is now **MR-throughput bound**: `GPU_SIEVE_TIMING=1` reports mark 3.5% + extract 3.6% + **MR 84.5%** of the window at shift1017 (shift507: 8.0% + 5.1% + 67%), so the remaining levers are the MR tier itself (per-test cost/rejected-candidate count), not the host sieve side. Chain trade-off measured with `GAP_HUNT_TIMING=1` at shift1017 (tests the chain submits vs the rounds it needs): chunk 16 → **216 tests/window, 879 rounds/1k-windows, 283 win/s**; chunk 32 → 266 tests, 490 rounds, **455 win/s**; chunk 64 → **386 tests, 300 rounds, 563 win/s**; chunk 128 → 673 tests, 222 rounds, 437 win/s. Smaller chunks really do test fewer candidates (44% fewer at chunk 16), but every round costs a gather+submit+collect+sync, so the optimum sits where that fixed cost balances the candidate count — and it MOVES with the batch (K=32 → chunk 64; K=64 → chunk 32), because the fixed cost is per LAUNCH, not per candidate. Host-side batching was evaluated and rejected: the host contributes only ~3.5% of the window, so batching the per-window D2H/state work has no measurable headroom. **Fill/scan overlap (2026-10-02):** the host now fills the NEXT flight while the current one's MR batch is on the GPU — see `GAP_HUNT_PREFETCH`. **Fill pipeline (2026-10-05):** the per-window mark is no longer a synchronizing call and the extract pays one stream sync instead of two (its survivor-offset copy stays in flight until the next sync, and the flight boundary drains the stream) — measured **+5.5 %** at shift258 / min-merit 24 / K=1024 (ABBA 45 s arms, byte-identical records, `test_gpu_sieve` clean); a look-ahead variant that marked the next window before waiting for the current count measured **-5 %** and was rejected — do not re-try it without re-measuring. **Parallel ordered extract (2026-10-05):** the extract stage is a deterministic multi-block sweep (8-bit items → block counts → exclusive scan → write) with the identical output contract, engaged for ranges ≥ 512 items; measured **extract 43.0 → 12.4 µs/window** and **8228 → 9598 win/s (+16.7 %)** at shift258 / m24 / K=1024, bit-exact per `test_gpu_sieve` and byte-identical records over 1,000,448 windows. **Two-window fill round + single-launch extract (2026-10-06):** `GAP_HUNT_PAIR` (default **1**) marks two consecutive walk windows in ONE folded mark — the suffix mark is pure table traffic (one thread per prime, 24 B read per prime) while its own marking work is at most one `atomicOr`, so the pair kernel reads those tables ONCE for both windows and the two extracts queue behind it; `GPU_SIEVE_EXTRACT_FUSED` (default **1**) replaces the three extract launches with a single decoupled-lookback kernel (count → block prefix → write, epoch-tagged states so a stale entry is never summed). Measured together at shift258 / m24 / K=1024 (ABBA 45 s arms, 2 reps): **both ON 11,681 vs both OFF 10,201 win/s = +14.5 %**, per-window wall 98 → 86 µs, `tests/window` identical (107.8 → 107.8), records over 1,000,448 windows **byte-identical** and `test_gap_hunt` bad=0; the isolated pair mark measures 21.1 µs/window vs 39.4 for two single marks in `bin/bench_hunt_mark` (bit-exact vs two single marks, including the base-parity flip). The pair path needs the folded residue cache (mode 2) and an even flight index so window i uses bitmap 0 and i+1 bitmap 1; anything else falls back to the per-window path automatically. Overflow detection is host-side (`slot_base + count > capacity`, exactly equivalent to the kernels' `slot >= max_batch`) because the fused launch writes the count from its last block while another block may still set the flag |
| `GAP_HUNT_MARK_SLOTS` | `0` (auto) | **Dense-marking chunk for the pair mark** (odd slots per work item). `0` = auto = `clamp(window/86, 160, 1024)`, i.e. ~86 chunks per window. Measured with `bin/bench_hunt_mark` at shift258 / W=20574 (interleaved, 3 reps of 120 iterations): **240 slots 19.2-20.3 µs per window vs 160 slots 20.7-20.9** (~5.5 % of the mark), and end-to-end **+3.0 %** (11,805 → 12,158 win/s, ABBA 45 s, same record set). The trade-off is per-item overhead (smaller chunks = more work items, and the dense kernel's cost has a per-item component) against the small-prime straggler chain (inside one item p=3 walks `slots/3` slots serially). The mining path keeps its own `GPU_MARK_SPLIT_SLOTS` default of 160; set this variable to override the auto rule (64..4096). |
| `GAP_HUNT_PAIR` | `1` | **Two-window fill round for the jump2 chain.** When set (default), the fill marks two consecutive walk windows with ONE folded pair mark (`gpu_sieve_mark_pair_fold`): the suffix mark is pure table traffic — one thread per prime reading `primes[i]`/`base_mod_p[i]`/`step_mod_p[i]`, ~24 B, while its own marking work is at most one `atomicOr` — so the pair kernel reads those tables once for BOTH windows instead of once each, and the two extracts then queue behind that single mark. Requires the folded residue cache (`GAP_HUNT_RESIDUE_INCR=2`) and an even flight index (window i → bitmap 0, i+1 → bitmap 1); any other state (re-anchor needed, residual check enabled, odd index, last window of a flight) falls back to the per-window path automatically, and a pair mark that the sieve declines falls back too. Measured at shift258 / min-merit 24 / K=1024 with the fused extract: **ON 11,681 vs OFF 10,201 win/s (+14.5 %, ABBA 45 s arms, tests/window identical at 107.8, records byte-identical over 1,000,448 windows, `test_gap_hunt` bad=0)**; the isolated pair mark is 21.1 µs/window against 39.4 µs for two single marks (`bin/bench_hunt_mark`, bit-exact vs two single marks, base-parity flip included). `GAP_HUNT_PAIR=0` restores the per-window mark. |
| `GPU_SIEVE_EXTRACT_FUSED` | `1` | **Single-launch ordered extraction.** The parallel extract normally runs as three kernels (per-item counts → exclusive scan of block totals → write); with this set (default) they are fused into ONE kernel that computes each block's total, publishes it, walks backwards over its predecessors (classic decoupled lookback) to obtain an inclusive prefix as its base, and then writes. Output is bit-identical (the blocks are visited in `blockIdx` order, i.e. ascending odd position); the per-block states are epoch-tagged so an entry left over from the PREVIOUS extraction is recognised as "not published yet" rather than summed. Measured: extract **13.3 → 10.0 µs/window** (≈ +3.5 % end-to-end on top of `GAP_HUNT_PAIR`). Overflow is detected host-side (`slot_base + count > capacity`, exactly equivalent to the kernel's `slot >= max_batch`) because the fused launch writes the count from its last block while another block may set the flag afterwards. `GPU_SIEVE_EXTRACT_FUSED=0` restores the three-kernel sweep (both arms emit byte-identical records). |
| `GAP_HUNT_PREFETCH` | self-tuned (floor `20`) | **Fill/scan overlap for the jump2 chain (`0..512`; `0` = off = the serial fill of 2026-10-02-and-earlier builds; unset = self-tuned).** The chain alternates two flight buffers; previously the host finished filling flight B *after* collecting flight A's MR results, so the sieve's `mark`+`extract` cost (~98 µs/window) was serialized with the MR round. With prefetch the fill of the next flight proceeds in N-window steps inside the `submit → collect` window, so it is hidden behind the GPU's MR kernel (measured 2026-10-02, merit 10 → 3116.6 (0) vs 3741.7 (20) = +20.0 %; merit 18 → 4735.8 (0) vs 5581.0 (20) = +17.8 %). **The quantum is now self-tuned (2026-10-07):** the fill runs inside the round, so it has exactly as many rounds as the current flight's chain takes (31 at shift507/m16/K=1024, `GAP_HUNT_TIMING` `rounds/1k-win`) to deliver the *next* flight's K windows — i.e. it has to move `K / rounds-per-flight` windows per round. A fixed quantum that misses that either starves the pipeline or becomes the round's critical path, and the balanced value moves with K, the window geometry and the merit threshold; the walk measures its own flight length and sets the quantum to `K / rounds-per-flight`, floored at 20. Measured 2026-10-07 (dev RTX 3070, shift507 `p74_lex_m30` m16, K=1024, KMAX=131072, interleaved same-binary arms, last-tick spread ±0.1 %): **auto 8085.6 vs fixed 20 → 7503.7 win/s = +7.75 %**, equal to the hand-tuned fixed 33 (8089.6) — the 2026-10-02 sweep that chose 20 predates the pair-folded fill of 2026-10-06 (and that sweep's 24+/32 arms measured a fill that then *extended* the round). Scaling check: K=512 → tuner floors at 20 (6883 fixed 16 loses to 7039 at 20), K=1024 → 33, K=2048 → ~61 (61/66 ≈ 7890 vs 7583 at a fixed 20); shift1017 m16 → floors at 20 (+0.26 % vs the old default, 33 only +0.5 %); shift507 m10 → picks 21 (+0.25 %, and correctly avoids the 33 that costs −2.5 %). Emitted sets are byte-identical to the pre-change binary (262144 windows, 37 records, `bin/test_gap_hunt` bad=0) in every arm, and `GAP_HUNT_TIMING` prints the active value as `pref-qty=`. Example: `GAP_HUNT_PREFETCH=32 ./bin/gapminer --gap-hunt --crt-file data/crt/m23/shift507_p74_lex_m30.txt --gap-hunt-min-merit 10` (pin the quantum and lose the self-tuning) |
| `GAP_HUNT_RESIDUE_INCR` | **2** | **CRT residue amortization for the hunt walk** (`0` = off/full reduction, `1` = per-window step kernel, **`2` = folded m-step — default since 2026-10-03**). The walk is CRT-periodic (`wb_{k+1} = wb_k + P`): mode 2 leaves the device `base mod p` array ANCHORED at an earlier window and the mark kernels fold the step in themselves (`residue = cache + m*step mod p`, m = k − anchor, passed as a kernel scalar), so **no residue kernel runs per window at all**; mode 1 advances the cache with ONE add per prime per window (kernel `gpu_sieve_residues_step_kernel`). Either way the per-window Horner reduction over the base limbs is gone. That reduction is not small: measured with `GAP_HUNT_TIMING=1` (RTX 3070) it costs **103.8 µs/window at shift507/2M (40 % of the window) and ~1115 µs/window at shift1784/2M** — the biggest single sieve-stream item; mode 1's step kernel still streams `primes + step_mod_p + base_mod_p` (~56 µs at 507, ~350–725 µs at 1784), which is exactly what mode 2 removes (`resid=` 0.00 µs). Any k not at-or-after the anchor within the device's m limit (first fill, resume from state, jump, k regression) falls back to the full reduction, so a desynced cache can only cost time, never correctness. Byte-parity across ALL modes: `bin/test_gpu_sieve` (4 consecutive steps × odd/even step parities; step and folded identical; refuses without a cached step; wrong-m and beyond-limit controls) plus engine runs — shift507/2M 65536 windows / 930 gaps and shift1784/32M 8192 windows / 269 gaps, mode 0 = mode 1 = mode 2 byte-identical. Measured (ABBA): mode 1 vs full — shift507 m10 **+4.5 %** (3909.8 → 4084.3 win/s at 2M), shift1784 m21 +0.7 % at 2M; **the deep sieve only pays with amortized residues** (1784/m21 32M: 371–372 with mode 1 vs 332.0 full). Mode 2 vs mode 1: **1784/m21 32M +2.3 % (394.7/393.7 vs 385.4/385.3)**, wash at 507/2M and 1017/10M. Depth (1784/m21, folded): 2M ≈ 349, 8M 370, **32M 376–395, 64M 378**, 128M 357 win/s → `--sieve-primes 32000000` recommended (batch-to-batch spread ~±4 %; 32M vs 64M not resolved); shift507 m10 keeps the 2M default (deeper LOSES there); shift1017 m10 (fleet geometry) → `--sieve-primes 10000000` = **+4–5 %** (844/859 → 890/893 win/s; 32M 846 = wash). The built-in hunt default stays 2M — pass `--sieve-primes` explicitly for deep geometries. |
| `GAP_HUNT_SCAN` | auto | **Scan length for the hunt walk** (adders, `1024..4*window`; unset = the 2026-12-01 rule `back_limit + gap_target + 18*logbase`).  The designed region `[1, gap_target)` is the only prime-poor part of the window; scanning `2*gap_target` plus `24*logbase` measured 45202 adders at shift450/p67 and 78215 at shift1017/p130, of which the part past `gap_target + 18*logbase` carried 3.6 % of the gaps at mean merit 10.8 (max 12.9) for 27 % of the work.  Shortening the span to `gap_target + 18*logbase` measures **x1.32-1.35 gaps/s at the gate and x1.47 at every threshold >= 14, with 100 % of the m>=14 tail kept** (81920 windows, shift1017/m10: 1709 vs 1862 gaps, m>=16 34 vs 34, best merit 24.11 in both, `test_gap_hunt` bad=0); a strict scan (`GAP_HUNT_SCAN=<gap_target>`) goes to x1.5-1.6 but loses the m>=16-19 tail (1 of 5 survived) and is therefore NOT the default.  Unset the override to return to the rule; `GAP_HUNT_GEOM=legacy` restores the pre-2026-12-01 geometry exactly. |
| `GAP_HUNT_RESIDUE_CHECK` | off | Desync guard for `GAP_HUNT_RESIDUE_INCR`: every N amortized windows, recompute `base mod p` fully into scratch and compare on-device against the mode's own formula (mode 2 compares `cache + m*step`); ANY mismatch stops the walk fail-closed (prints differing-prime count and k; `GPU_SIEVE_RESIDUES_DEBUG=1` additionally prints the first mismatching prime). Costs one full residue sweep per N windows — use it to soak a new geometry, leave it off in production. Primes < 3 are skipped (the even prime's Barrett reciprocal is degenerate by design and no mark kernel reads it). |

## Build hygiene

The Makefile generates and includes header dependencies (`-MMD -MP` + the
`.d` files), so changing a header rebuilds every user of it. Keep it that way: a
header-only change (for example raising a batch-cap constant) that does NOT
recompile its users leaves objects built from different revisions linked
together, and constants can then disagree silently. If a measurement contradicts
itself by *configuration* rather than by data — the 2026-09-17 case was "the same
window reports its gap with `GAP_HUNT_BATCH=64` but not with 128" — run
`make clean` before chasing the logic. Full write-up:
`docs/BUILD_HYGIENE_INCIDENT.md` (stale-object silent truncation + the bounded
diagnostics that localized it).

## Testing

```bash
make clean && make test      # all suites
./bin/test_sieve_core        # scalar vs AVX2 sieve equivalence
./bin/test_gpu_fermat        # GPU kernel vs GMP ground truth + device-pointer path (WITH_CUDA build)
./bin/test_gpu_sieve         # first-hit overflow regression + extract/pack parity vs CPU/GMP (WITH_CUDA build)
./bin/test_gpu_resolve       # hidden-candidate GPU/CPU parity and fallback (WITH_CUDA build)
make WITH_CUDA=1 WITH_CGBN_FERMAT=1 test-gap-hunt-width  # parity, width crossings and checkpoint failures; GPU_BITS=2048
./bin/test_halfclass         # HALF_CLASS two-pass pipeline parity vs full-class pipeline
./bin/test_stratum           # pool protocol conformance vs an in-process mock pool (47 checks)
```

## Pool mining (legacy stratum)

```bash
# suprnova: port 2434 is the legacy protocol; 2433 is their private dialect
bin/gapminer --stratum stratum+tcp://gap.suprnova.cc:2434 \
             --stratum-auth-file ~/.gapminer-pool \
             --crt-file data/crt/m23/shift509_p74_covermax_m38.txt \
             --threads 4 --enable-gpu-fermat --enable-submission
```

### Credentials

`--stratum-auth-file <path>` points at a **tiny text file** that holds both pool
credentials:

```
line 1:  worker name  (or the wallet address for anonymous mining)
line 2:  password
```

Create it without leaving the password in your shell history or in `ps`:

```bash
{ read -rp 'worker: ' w; read -rsp 'password: ' p; printf '%s\n%s\n' "$w" "$p"; } \
  > ~/.gapminer-pool && chmod 600 ~/.gapminer-pool
```

The path is free-form — `~/.gapminer-pool` is just the convention used in these
examples. The miner warns when the file is readable by group or others, because
the password is in it.

Why a file and not a flag: a `--stratum-pass` option would put the password in
the process's command line, where every user on the box can read it with `ps`.
There is therefore deliberately **no password CLI option**. Resolution order:

| value | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| worker | auth file line 1 | `--stratum-user` | `GAPMINER_STRATUM_USER` | — (required) |
| password | auth file line 2 | `GAPMINER_STRATUM_PASS` | `x` | — |

So `--stratum-auth-file` alone is enough; `--stratum-user` is for the case where
no file is used (or the file holds only a password line). Note the precedence:
a worker name in the file **wins over** `--stratum-user`.

### Working example: suprnova, verified end to end

```bash
# 2 workers on one card (the production packing is 2 per card, 4 on 2 cards).
# setsid+nohup+</dev/null matters on a remote host: a miner started from a
# terminal that later closes gets SIGHUP and silently stops earning.
setsid nohup env FUSED_GPU=1 ./bin/gapminer \
  --stratum stratum+tcp://gap.suprnova.cc:2434 \
  --stratum-auth-file ~/.gapminer-pool \
  --crt-file data/crt/m23/shift509_p74_covermax_m38.txt \
  --threads 2 --enable-gpu-fermat --enable-submission \
  > gapminer_pool.log 2>&1 < /dev/null &
```

What it prints (verbatim from the 90 s live run on 2026-09-19, `--threads 2` on
one RTX 3070):

```
[Main] Configuration:
  Work source: pool stratum+tcp://gap.suprnova.cc:2434
  Payout: the pool account (the pool owns the coinbase at payout)
  Threads: 2
  User shift: 509
  Sieve primes: 2000000
  Merit threshold: pool share target (read right after connecting)
  Mode: POOL CRT scan (submission enabled)

[Main] POOL MODE: gap.suprnova.cc:2434 as 'deki.1' (legacy Gapcoin stratum)
  No local node is used: the pool supplies work and the share target.
[stratum] connected to gap.suprnova.cc:2434 as 'deki.1'
[stratum] new work: share=15.772589 merit, network=23.747338 merit
  Pool share target: 15.7726 merit | network difficulty: 23.7473 merit
  Active merit threshold: 15.7726 (pool share target)

  Pool shares: queued=88 accepted=88 rejected=0 duplicate=0 send-failed=0 unresolved=0
  Pool link: connected | reconnects=0 connect-failures=0 | share target=15.7726 network=23.7473 merit
  Yield: 3520.00 blocks/h expected | 88.733 per Mwin (1 in 11k windows) | 88 candidates @ merit>=15.77 (live) | n=88, 1-sigma 11% | accepted 3520.00/h (100% of 88 attempts)
```

Reading the pool lines:

| field | meaning | expectation |
|---|---|---|
| `share target` (`Pool link`) | the pool's live share difficulty in merit | moves with the pool; the miner follows it automatically **unless** `--merit` pinned a threshold |
| `queued` | shares handed to the pool client | scales with hashrate: at share merit 15.77 this fleet measured **88.7 per Mwin**, i.e. ~3.2-3.5k shares/h at ~10k win/s |
| `accepted` / `rejected` | the pool's verdicts (also written to the record log) | rejects should be ~0 (measured 0 of 88 in the short run, **0 of 308 in a 6-minute run after the push fix**); a reject carries the pool's own message, so read it before suspecting the miner |
| `unresolved` | the connection dropped with the share in flight | **not** a rejection — the pool never answered; the counter exists so a dropped link cannot masquerade as pool-rejected work |
| `duplicate` / `send-failed` | shares the client refused to queue | `duplicate` = byte-identical payload re-sent after a header rotation (the pool rejects those too, so it is dropped locally); `send-failed` = socket down at send time |
| `Pool link: down` + `reconnects` | the link dropped and is being retried with backoff | keep mining: the client reconnects and re-requests work on its own; in-flight shares are reported as `unresolved` |

Notes specific to pool work:

* `--enable-submission` is required here too — without it the run is dry-run and
  **nothing** is sent to the pool (the record log still fills up, which is
  exactly how a "mining but never credited" run looks).
* `--coinbase-script-hex` is ignored (and its OP_TRUE warning is suppressed):
  the pool owns the coinbase, and rewards are paid to your pool account, not to
  a script you pass here.
* Everything else is the same pipeline as against a node: `--shift`/`--crt-file`,
  `--sieve-primes`, `HALF_CLASS`/`QUARTER_CLASS`, and the `FUSED_GPU`/`MINING_JUMP2`
  chain knobs. `--threads` is the worker count (2 per card in this example).
* **The record log goes to its own file: `gapminer_pool_records.log`** (node runs
  keep `gapminer_records.log`; `--record-log <path>` overrides both). Pool shares
  and node gaps are different objects — the verdict comes from the pool
  (`accepted`/`rejected`/`unresolved`), the threshold is the pool's share target,
  and `height` is always 0 — so keeping one file per work source keeps each file's
  meaning intact. The startup line prints which file is in use:
  `[RecordLog] Logging BPSW candidates to gapminer_pool_records.log`.
* **Every submitted solution records which TEMPLATE it belonged to**
  (`status=submitted template_prevhash=<64 hex, display order> template_time=<unix>
  template_ndiff=<n> template_merit=<m>`). A block is valid only for its own
  template — its parent must still be the tip when the solution is submitted — so
  this is the field that tells a block that was accepted but never landed apart
  from one that was never submitted; `scripts/pool_block_audit.py` turns it into
  a verdict against the chain. Added 2026-09-19, after a run in which **3 of 7
  block-level finds were accepted and never appeared on chain**, with no stale
  fork at their heights (the audit of those cases says the templates were FRESH,
  i.e. a valid block existed and the pool did not put it on chain).
  **Both work sources log it (2026-09-20):** the pool path at
  `stratum_submit_share`, and the node path (`--enable-submission`) immediately
  before `submitblock` — the node path writes it for every *attempted*
  submission, accepted or rejected, because a rejection is exactly when the
  template identity matters. `template_ndiff` is the header's raw nDifficulty
  (bytes 72..79), which the node path fills from the GBT template's difficulty
  (`gapcoin_work.c`) and the pool path from the pool's own header, so the same
  quantity is logged on both. Reading old files: a node-mode log written before
  2026-09-20 has no `template_*` fields even if its binary contains the code,
  because the call lived inside the pool branch only.
* `--gap-hunt` still takes precedence: it runs the standalone record walk and
  exits instead of joining a pool (it writes its own `--gap-hunt-out` file and
  never opens the record log).
* Wrong credentials look like two different things: a JSON `error` answered to
  `mining.request` means the worker/password is rejected, while **no answer at
  all** means the pool dropped the request (a bogus worker name gets silence, not
  an error — silence alone is not proof of a broken client).
* **New work arrives as a push, and the method name is not the one the
  protocol documents.** suprnova pushes the rotated template as
  `{"id":null,"method":"mining.notify","params":{"data":...,"difficulty":...}}`
  — *not* `blockchain.block.new`. A client that filters pushes by method name
  throws those pushes away without a trace, keeps mining a header the pool has
  abandoned, and then has **every** share rejected with **no error message**
  (measured 2026-09-19, shift509 CRT, live pool: 108 accepted, then 202-228
  rejected in a row across three runs, with six ignored `mining.notify` pushes
  in five minutes). The miner now accepts **any** push whose `params` carries a
  work object (a bare object, or a one-element array wrapping one) — the same
  rule the reference client uses — and re-seats the search on it, logging
  `new work: ... (pool rotated its template)`; `bin/test_stratum` pins both the
  `mining.notify` name and a deliberately unknown method name.
* **Do not try to detect a rotation by polling.** `mining.request` on this pool
  answers with the template cached at session start: in a 5-minute capture every
  request returned the same `data`, while the pushes carried a different one.
  Push delivery is the only mechanism here, which is also why a rejected run
  looks so strange — the share target and the network difficulty never change.
  To see the pushes, run with `STRATUM_DEBUG=1` and grep for `push method`.
* **Work is additionally re-requested on a timer** (`STRATUM_REFRESH_S`, default
  **10 s**) as a safety net for a pool that pushes nothing. A refresh whose
  answer is identical is not republished (no chain restart, no dropped shares),
  so polling costs nothing; a refresh whose answer differs re-seats the search
  and logs `new work: ... (pool rotated its template)`. Two consecutive
  rejections also force an immediate refresh, since that is the only signal a
  message-less rejection gives.
* Check the pool's dashboard for your worker; the miner's `accepted` counter is
  the same number, and both should track each other.

### Non-CRT at a pool (the shift-44 command)

The best non-CRT configuration against a node
(`HALF_CLASS=1 --shift 44 --threads 8 --enable-gpu-fermat --sieve-primes 3000000`)
becomes this on a pool — same knobs, pool as the work source, plus submission:

```bash
HALF_CLASS=1 ./bin/gapminer \
  --stratum stratum+tcp://gap.suprnova.cc:2434 \
  --stratum-auth-file ~/.gapminer-pool \
  --shift 44 --threads 8 --enable-gpu-fermat --sieve-primes 3000000 \
  --enable-submission
```

It runs correctly, but **it is the wrong tool for pool work** — and that is
measured, not argued. Both rows below ran 60 s on the same card against the same
share target (merit 15.77, the pool's live value):

| config | win/s | adders/s | shares earned | share probability per adder |
|---|---|---|---|---|
| shift 44 non-CRT + HALF_CLASS (this command) | 549 | 576M | **480/h** (4 in 60 s, 1σ ±50%) | 2.3e-10 |
| shift 509 CRT `p74_covermax_m38` + chain (example above) | 11,319 | 456M | **3,480/h** (58 in 60 s, 1σ ±13%) | 2.1e-9 |

The non-CRT config covers **26% more adders per second** (its window is 2^20
adders against the cover's 40,300) and still earns **7× fewer shares**, because
per-adder share probability is *not* geometry-independent: the covering stretches
the tail (σ ≈ 1.5 here), which multiplies `P(merit ≥ m)` by ~9×. Two consequences:

* At a pool, prefer a CRT cover config. Adders/s ranks configurations only at
equal σ, and a miner's hashrate number is not the number the pool credits.
* Do not compare geometries by the `per Mwin` figure alone: it is per *window*,
  and these windows differ 26× in adders. Normalize per adder — or per hour —
  whenever the window sizes differ.

One pool-specific effect worth knowing when tuning: with `HALF_CLASS` the GPU was
fed ~35% less work (acc/wall 4.0-4.2 in pool mode vs 6.4-6.7 against a node at the
same window rate), most likely because the hidden-class resolution path fires far
more often at a low share threshold and that path is CPU-side. It does not flip
the ranking (`HALF_CLASS` still beats the full-class scan in pool mode, 549 vs
299 win/s), but it is the one scan knob whose cost is threshold-dependent.

Pool mode replaces the node: the covering file, shift, sieve depth and GPU knobs
behave exactly as in node mode, but the pool's header takes the place of the GBT
template and the search front is the pool's **share target** (printed at startup
and again whenever the pool moves it). Two stats lines are added:

```
  Pool shares: queued=88 accepted=88 rejected=0 duplicate=0 send-failed=0 unresolved=0
  Pool link: connected | reconnects=0 connect-failures=0 | share target=15.7726 network=23.7473 merit
```

Key semantics, all verified against the live pool:

* **No node, no block assembly.** The pool holds the template (its merkle root is
  already in the header it hands out), so the miner sends the PoW *solution*:
  `hdr80 + nNonce + nShift + nAdd`, the same shape gapcoind's legacy getwork
  submit expects. Our CRT shift (2 bytes) and the full-width CRT `nAdd` fit.
* **Shares vs blocks need no marker.** A solution at or above the share target is
  a share; at or above network difficulty it is also a block. The pool decides;
  we only choose the threshold. Mining at network difficulty would starve the
  pool's share accounting, which is why the default is the share target.
* **Duplicates are dropped locally** (the pool rejects them) and the verdict is
  written to the record log by a callback from the receive thread — the worker
  already logged `status=queued`, so each gap gets `queued` plus one terminal
  state. A dropped connection reports `unresolved`, never `rejected`.
* **Reconnects** are automatic with backoff; in-flight shares at the moment of a
  drop are counted and reported as unresolved instead of being silently lost.

Testing without a pool account: `scripts/mock_stratum_pool.py` is a standalone
mock pool (work, pushes, gated difficulty changes, optional rejects) and
`bin/test_stratum` runs the same conformance checks in-process with no network.
The full protocol reference, field-by-field layout and evidence are in
`docs/POOL_STRATUM.md`.

## Rolling stats (`acc/wall`)

Every 30 seconds the miner prints a `ROLLING STATS` block. With GPU Miller-Rabin
active (`--enable-gpu-fermat`), the `GPU MR acc/wall` line reports the fraction
of wall-clock time the GPU actually spent executing the MR kernel:

```
GPU MR acc/wall: 3.792 (113.780 s GPU-accounted of 30.0 s wall) [<1 host-bound, >1 GPU-bound]
```

- **`acc` (GPU-accounted)** — the sum of pure MR-kernel execution time over all
  workers, measured with CUDA events around each batch (`cudaEventElapsedTime`).
  It excludes host launch/sync gaps, H2D/D2H copies, and idle time.
- **`wall`** — the elapsed wall-clock interval of the stats window (≈30 s).

Because the workers share one GPU, their kernels serialize on the device, so the
summed `acc` equals the GPU's total busy time. Interpreting the ratio:

| `acc/wall` | Meaning |
|---|---|
| `< 1.0` | Host-bound: the GPU is idle part of the time (launch/sync gaps or CPU work starving it). This is the invisible host-contention signal the metric exists to surface. |
| `≈ 1.0` | Balanced: the GPU is nearly fully busy. |
| `> 1.0` | GPU-bound: workers demand more GPU time than wall clock provides (the healthy, saturated mining case). |

The metric is only meaningful with GPU MR active and stays `0.000` in pure-CPU
runs or when the GPU path is disabled.

The block's power line reports the chain's own mining-power metric and ours:

```
Network power: 77.49M mH/s | Miner power: 410.233 mH/s (owned nAdd/s) = 0.771M primes/s (Gapcoin miningpower)
```

`Miner power` = `windows/s × adders_per_window / 1e6` — the rate at which the
miner walks its own `nAdd` space (adders = candidate integers `n = h256<<shift +
nAdd`). The window is `2 × ceil(merit_req × (256+shift) × ln2)` in CRT mode (the
per-window scan range at the live threshold) and the owned window
(`2^clamp(shift−6,12,20)`) in non-CRT mode. The `primes/s` figure converts it to
the reference miner's unit (`src/PoWCore/Sieve.cpp` `primes_per_sec()`: the
expected number of primes inside the sieved window, `sievesize / ln(start)`,
accumulated per window), i.e. exactly `mH/s ÷ ln N` with `N ≈ 2^(256+shift)`
(the `nAdd` offset is < 2^-200 of the base) — the same quantity a legacy miner
reports as "primes/s", and the unit Gapcoin's wallet renders as `H/s`…`PH/s`.
**Do not divide `Miner power` by `Network power`**: the node's
`networkminingpower` (`src/rpc/mining.cpp` `GetNetworkMiningPower`) is a
standardized estimate — chain-work delta over the last 120 blocks, calibrated so
1 corresponds to a minimum-difficulty block every 150 s, proportional to
`Difficulty^(constellation_len+2.3)` — not a candidate rate. Both figures are
within-geometry metrics: a different shift/cover/difficulty changes the window
(and therefore `mH/s` at unchanged win/s), so compare them only at fixed
geometry.

The same block reports the expensive-test density on a `GPU MR tests` line:

```
GPU MR tests: 47185920 (90.0/window, 78.8 per 1000 survivors)
```

`GPU MR tests` is the number of candidates actually submitted to the GPU MR
kernel (not the number of sieve survivors). In full-scan mode it tracks the
survivor count; in `MINING_JUMP2` chain mode it drops to the frontier candidates
only. Both ratios are geometry-independent and are the metric to compare against
other miners' per-row test counts (e.g. a 74-prime/S512 cover with 761
candidates/row and ~19 expensive tests/row).

The block-finding rate is reported on a `Yield` line:

```
Yield: 9.53 blocks/h expected | 0.289 per Mwin (1 in 3.46M windows) | 57 candidates @ merit>=23.80 (live) | n=57, 1-sigma 13% | accepted 8.92/h (94% of 57 attempts)
```

`expected blocks/h` is `win/s × P(merit ≥ m)` where **P is measured**, not
modelled: `P = merit candidates / windows`, so the line is exactly
`candidates / uptime` (the two forms are identical by construction and cannot
drift from the `Throughput` line above). A σ-fitted model is deliberately *not*
used here — it needs a second threshold point, and the naive Cramér form is
uncalibrated for the chain (measured: P = 1.7e-7 per window against a Cramér
estimate of 3.5e-9 at m = 23.8 on the fleet, i.e. ~50× fewer, because it is the
covering, not Poisson hole statistics, that produces the qualifying windows). The **per-million-window** rate is the geometry
instrument *at equal window size*: it divides throughput out, so two CRT covers
(both ~40k-adder windows) can be compared directly. It is **not** comparable
across window sizes — a non-CRT shift-44 window holds 2^20 adders against a
cover's 40,300, so at the same threshold non-CRT prints 243 per Mwin against the
cover's 86 per Mwin while the cover still earns **7× more shares per hour**
(measured: 480/h vs 3,480/h). When windows differ, normalize per adder or per
hour instead. For a "candidates/hour" comparison between miners, reduce to
shares or candidates per hour, never per window. `1 in NM windows` is the
same number inverted for readability (scaled to `k`/`M` as the rate rises, so a
low-threshold run does not print a useless `1 in 0.00M windows`). `accepted X/h (Y% of N attempts)` is
appended only with `--enable-submission`.

Both figures are **cumulative** and therefore only meaningful at a fixed
threshold: if the network difficulty moves during the run the rate blends
thresholds (the mix is visible because the line prints the threshold and its
source, `live` or `CLI`). In dry-run mode the line reports what *would* have been
submitted. Use it in place of hand-parsing the log for
`scripts/ab_shift_compare.sh`-style comparisons.

The line always prints the **sample size** of the rate beside it, because a rate
rebuilt from `n` events carries a 1-sigma relative error of `1/sqrt(n)` and
finding a qualifying gap is a rare event: a 30 s sample that happens to catch 2
candidates reported ~240 blocks/h, while the same quantity measured over the
next 3.1M windows (0 events) is bounded at <38 blocks/h (95% CL) — a ~20x error
from reading a short run. When `n = 0` the line prints the 95% upper bound
(`3/uptime`) instead of a meaningless `0.00`, so a cold run cannot be mistaken
for a measured zero. Trust the figure only once `1/sqrt(n)` is acceptable
(`n >= 100` for ~+/-10%), which at ~10 blocks/h means hours, not minutes.

In `MINING_JUMP2` mode the `Max Euler pair` line reports the largest **chain certificate span** (≈ active difficulty by construction: the frontier jump pair's gap is `ceil(difficulty·logbase) − ε`, always just below the threshold), not a true consecutive-prime pair — the true per-window max pair (full-scan) is the cross-cover gap ≈ 9-10k (merit ~17-19). `Merit candidates`/BPSW/submission are unaffected (parity-verified, 0 mismatches).

In `HALF_CLASS` mode the `Max Euler pair` and `Merit candidates` lines reflect
**true** consecutive-prime gaps (resolved by the on-demand hidden-class
verification), never the raw visible-class gaps: a visible gap sums several
true gaps between hidden-class primes, and reporting it would print a bogus
record-looking merit (e.g. `merit=36` while `Merit candidates` stays 0).
`Max Euler pair` is `gap=0` in intervals where no visible candidate exceeded
the merit threshold (every true gap was then below it).

### Gap distribution health check

The same `ROLLING STATS` block also carries a running **correctness alarm**:

```
Gap-dist health: 312456 gaps | dev g=4:+0.4% g=6:-1.1% g=8:+0.9% g=10:-0.3% g=12:+1.2% [OK]
```

Every consecutive probable-prime pair found by the scanner feeds a global gap
histogram. The frequencies of the smallest gaps (`g = 4, 6, 8, 10, 12`, relative
to `g = 2`) are compared with the Hardy–Littlewood k-tuple asymptotic model

$$\frac{P(g)}{P(2)} = \prod_{\substack{p\ \text{odd prime}\\ p \mid g}} \frac{p-1}{p-2}\;\cdot\;e^{-(g-2)/\ln n}.$$

In CRT mode only *honest* gaps are used: both endpoints must lie outside the
covering's region (the covering conditions the gap distribution inside it, so
covered and boundary-crossing pairs are skipped). Even so, the covering's
periodic structure modulates the small-gap frequencies by up to ~30% in
uncovered regions (empirically measured, file-dependent), so the warning
threshold is **20%** in non-CRT mode and **50%** in CRT mode. Once 50 000
gaps and 1 000 gap-2 pairs have accumulated, a small-gap deviation beyond the
threshold prints a warning:

```
⚠ GAP-DIST DEVIATION: g=6 deviates -51.2% from Hardy-Littlewood (|dev| > 20%) — possible sieve/primality bug
```

That signals a real bug (composites not marked, primes falsely rejected, or
candidate offsets corrupted) — not a performance issue. The check adds one
relaxed atomic increment per honest gap pair and has no measurable mining
overhead.

## GpuVerify — standalone GPU gap verification

`GpuVerify/` is an independent tool (own build, own sources; CUDA + GMP
only) that re-verifies prime-gap records: BPSW-grade endpoint checks
batched on the GPU plus a GPU interval sieve and probable-prime checks for
the interior. It was built for the prime-gap-list data-quality audit
(issue primegap-list-project/prime-gap-list#38): its parser reads **100%**
of `allgaps.sql` rows (714 more than `check.py`), and it reproduces the 4
invalid Payne rows as endpoint-composite / prime-between with witnesses.

```
cd GpuVerify && make            # -> GpuVerify/bin/gpuverify
./bin/gpuverify verify --expr "10^19662 - 58727" --gap 161450
./bin/gpuverify sweep --db allgaps.sql --min-digits 400 --max-digits 9864
./bin/gpuverify verify --expr 101 --gap 2 --cpu --pmax 100000  # CPU-only
```

GPU verification is the default; `--cpu` defaults to off and checks the
endpoints and any requested interval with GMP without using a GPU. Sweep checks
endpoints only by default; add `--with-interval` for the interval. A CUDA
or I/O failure yields an error and a nonzero exit, never `VALID`; a requested
interval that cannot be checked is reported as incomplete. CPU interval
checks use a segmented sieve before GMP. `--pmax` defaults to 1048576;
the CPU and GPU sieves use primes up to `--pmax`. Pass `--pmax 0` to disable
the CPU sieve.

The former 2.5-hour endpoint-sweep projection is not a measured wall-clock
result. Full docs, current measurements, design notes and validation log:
[`GpuVerify/README.md`](GpuVerify/README.md).

## Project structure

```
new_src/          Core miner (sieve_core, worker_gpu, miner_farm, crt_*, …)
new_src/gpu/      CUDA kernels (gpu_fermat.cu, gpu_sieve.cu)
tests/            Unit/integration tests
data/crt/m23/     Prebuilt merit-23 CRT covering files (shift 450..1017)
data/crt/hunt/    GAP_HUNT-only covers (primorial > 2^shift, yield objective;
                  the miner refuses them) - docs/COVER_HUNT_YIELD.md
data/prime_gap_merits.txt  Best-known-merit reference table (local only,
                  generated by scripts/update_merits.sh; not in git)
scripts/          gen_crt_batch.sh, update_merits.sh, ab_shift_compare.sh,
                  watch_gap_hunt_records.py, gap_hunt_stats.py, analyze_n3.py,
                  tail_compare.py, tail_shape.py, record_rate_model.py,
                  hl_natural.py (HL natural baseline; reads forum/*.csv),
                  records_report.py, pool_block_audit.py, arith_ceiling.py,
                  vps_setup_gapcoin_node.sh (public Gapcoin Core 2606 node
                  bootstrap on Ubuntu 26.04: binaries, config, systemd, ufw)
explorer/         Chainz-style Gapcoin block explorer (Flask + PostgreSQL +
                  nginx): indexer (blk*.dat/RPC), web UI, JSON API, deploy
                  units; see explorer/README.md
tools/            cuda_int_throughput.cu (GPU integer rate benchmark; build with
                  nvcc -O3 -arch=sm_86 -o bin/cuda_int_throughput ...),
                  bench_mont_ab.cu (Montgomery row carry-style A/B: compiler C vs
                  hand mad.wide vs INT-pipe-heavy; measured verdict in its header)
gen_crt.md        CRT covering-file generator guide
docs/             Architecture references, GAP_HUNT plan, closed-fingerprints registry (dead routes and their reopen triggers)
```

## License

GPL-3.0-or-later. See `LICENSE.md`.
