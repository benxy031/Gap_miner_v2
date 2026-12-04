# GpuVerify

Standalone GPU-accelerated verifier for prime gaps. **Fully independent of
the gapminer and phase0 packages**: it has its own build, its own sources,
and depends only on CUDA and GMP — no includes from `new_src/`, `phase0/`,
or `tools/`.

It re-checks gap records of the form stored in `allgaps.sql`
(`10^x ± y`, `m*p#/d ± a`, `p# ± a`, plain digits, ...): both endpoints
must be prime and no prime may lie strictly between them.

## Why it exists

The prime-gap-list DB is only lightly checked on import: its `check.py`
endpoint-tests only rows `< 400 digits` (trial division only above that),
never tests consecutiveness, and its regex cannot even parse 714 rows
(see [primegap-list-project/prime-gap-list#38](https://github.com/primegap-list-project/prime-gap-list/issues/38)).
GpuVerify does the full check, batched on the GPU:

* **endpoints**: strong probable-prime base 2 on the GPU, then GMP's BPSW
  (strong base-2 + Lucas) on the host for every GPU passer;
* **interval**: GPU sieve of the gap interval, then the same PRP pipeline
  for every survivor.

Verdict semantics:

| verdict | meaning |
| --- | --- |
| `VALID` | both endpoints BPSW-probable-prime, no BPSW-probable-prime between |
| `INVALID (endpoint composite)` | proven composite (base-2 witness or Lucas) |
| `INVALID (prime between)` | a prime strictly inside the gap (witness printed) |
| `UNVERIFIED` | the requested interval was not checked |
| `ERROR` | verification could not complete because an operation failed |

A failing strong base-2 test is a proof of compositeness; a passing one is
confirmed with GMP 6.3's `mpz_probab_prime_p(n, 1)`, which includes the
strong Lucas test (BPSW). Prime verdicts are therefore BPSW probable
primes — the same standard used for the Payne-row audit. `verify` exits with
0 for `VALID`, 1 for a composite endpoint, 2 for a prime between, 3 for a
parse error, 4 for an incomplete check, and 5 for an operational error.
On a CUDA failure the program reports an error, never `VALID`.
The GPU `selftest` and `bench` commands also return a nonzero exit on failure.

## Build

```
cd GpuVerify
make            # -> bin/gpuverify, RTX 3070 (sm_86); override with ARCH=sm_XX
make test       # GPU selftest and CLI failure-path tests (no DB needed)
make test-cli   # CLI CPU/GPU and fault-injection tests
make test-parser
make test-mont  # GPU Montgomery arithmetic vs GMP
make test-prp   # GPU strong PRP decisions vs GMP through 8193 bits
```

Requirements: CUDA toolkit (nvcc 12.x), GMP dev (`libgmp-dev`), Linux.

## Usage

```sh
# one gap: endpoints + interval scan
./bin/gpuverify verify --expr "10^19662 - 58727" --gap 161450 --pmax 1000000

# a primorial-form row
./bin/gpuverify verify --expr "19307#/390637 - 1" --gap 206048

# batch over the DB (endpoints only; add --with-interval for full check)
./bin/gpuverify sweep --db allgaps.sql --min-digits 400 --max-digits 9864 \
    --out sweep.log

# full CPU-only check, including the interval; optionally set sieve depth
./bin/gpuverify verify --expr 101 --gap 2 --cpu --pmax 100000

# throughput measurement
./bin/gpuverify bench --bits 4096 --count 5000
```

Flags (see also `--help`):

| flag | default | meaning |
| --- | --- | --- |
| `--expr E` | – | start expression (verify) |
| `--gap G` | – | gap size (verify) |
| `--db FILE` | – | allgaps.sql for sweep |
| `--min-digits` / `--max-digits` | 0 / 0 | row filter |
| `--with-interval` | off | also check the gap interval in sweep |
| `--pmax P` | 1048576 | largest sieving prime for CPU and GPU interval scans; 0 disables CPU sieving |
| `--limit K` / `--skip K` | 0 / 0 | process rows [skip, skip+limit) |
| `--cpu` | off | skip the GPU; use GMP BPSW for endpoints and requested intervals |
| `--cpu-max-digits D` | 200000 | CPU rows above D digits are skipped |
| `--out LOG` | stdout | sweep failure log |

`--cpu` uses a segmented CPU sieve followed by GMP BPSW on each survivor;
for a start of 2 it checks the interior directly. A sweep returns 0 when all selected rows were processed,
including rows correctly identified as invalid, 4 when any selected row was
skipped or could not be fully checked, and 5 on an operational failure.
Its `interval_skipped` and `errors` counters report incomplete and failed
intervals; neither is included in `ok`.

## Design

```
src/
  parse.c          start-expression parser + quote-aware DB row extractor
                   (parses 100% of allgaps.sql; check.py manages 123,188/123,902)
  mont.cuh         CIOS Montgomery mul/sqr on 32-bit limbs (HAC 14.36)
  prp_kernel.cu    batched strong PRP base 2, one candidate per thread
  sieve_kernel.cu  interval sieve (host precomputes N mod p per prime)
  host.cu          mont constants via GMP, batch dispatch, prime list
  main.c           CLI: verify / sweep / selftest / bench
tests/
  test_mont.cu     GPU-vs-GMP cross-check (7,850 random cases, all sizes)
  test_parse.c     full-DB parse check (123,902/123,902, digits verified)
  test_cli.sh      CLI CPU/GPU, incomplete-check, and failure-path tests
  mock_gpu.c       deterministic GPU failure test double
data/bench_results.txt  measured throughput and sweep projection
```

* Numbers up to 32768 bits (≈9,864 digits) run on the GPU in limb buckets
  (16..1024 limbs, zero-padded); larger endpoints fall back to CPU BPSW.
  Without `--cpu`, a requested interval above that limit is reported as
  `UNVERIFIED`; explicitly use `--cpu` to scan it on the CPU.
* Montgomery constants (`R`, `mont(2)`, `mont(N-1)`, `mont(1)`, `np0`) are
  derived with GMP per candidate. For buckets of 256 limbs and larger,
  arithmetic uses the actual limb count rather than the padded buffer width.
  The kernel reads exponent bits from the prepared `d = (N-1)/2^s`.
* The interval sieve marks even offsets `k` (`N+k` odd) with small primes;
  the host precomputes each prime's first hit so the kernel never sees big
  integers, and skips the degenerate `N+k == p` mark (the candidate would
  be the prime p itself).

## Measured (RTX 3070)

The base-2 exponentiation uses modular doubling rather than a Montgomery
multiplication for set exponent bits. On 2026-11-30, interleaved runs of
`/usr/bin/time -p ./bin/gpuverify bench --bits 4096 --count 128` took
21.00 s before and 12.75 s after the change (about 65% more throughput).
At 2048 bits, the same test took 1.58–1.67 s before and 0.92–0.93 s after.
At 8192 bits, two candidates took 45.06 s before and 27.27 s after.
These are synthetic batches, not endpoint-sweep throughput.

An additional exact-limb-width optimization measured on 2026-11-30 used
two candidates per batch: at 4253 bits, 14.52 s before and 3.69 s after;
at 6144 bits, 20.29 s before and 10.76 s after. Savings depend on how much
the number would otherwise be padded; these measurements are not a full
database projection.

The `bench` and `sweep` built-in timers use CPU time, not wall time; use
`/usr/bin/time` for elapsed-time measurements. The earlier full-DB 2.5-hour
projection was not supported by measured sweep times and should not be used.
The sweep tests only two endpoints per GPU batch; GPU occupancy and CPU BPSW
confirmation materially affect its actual throughput.

## Known limits / next steps

* **Large-number GPU throughput remains poor** (one thread per candidate,
  local memory). Cooperative multi-thread arithmetic and batching across
  rows are possible future improvements; their benefit is not yet measured.
  If you need bulk throughput rather than this tool's verdict semantics, the
  gapminer CGBN kernel is 1,600-25,000x faster at the same widths (measured
  2026-12-01, RTX 3070, base-2 MR tests/s): 2048-bit 107,031, 2560-bit 56,529,
  3072-bit 35,457, 4096-bit 15,621, 6144-bit 3,898, 8192-bit 1,849.  It is
  built with `make WITH_CUDA=1 WITH_CGBN_FERMAT=1 GPU_BITS=8192` and exercised
  by `bin/bench_fermat <AL> 4096 10`; widths AL=40/48/64/96/128 were added on
  2026-12-01 and are validated against GMP at 0 mismatches.  Use this tool
  (GpuVerify) for the parse, the VALID/INVALID/UNVERIFIED bookkeeping and the
  interval sieve, and the CGBN kernel as the arithmetic back end when a sweep
  is size-dominated.
* Rows > 9,864 digits (16,110 of them) are CPU BPSW only; by default their
  requested intervals are reported as skipped, not valid. Explicit `--cpu`
  interval scans can be extremely slow. `--cpu-max-digits` guards the tail
  (largest row: 385,713 digits).
* The sweep is single-GPU, single-stream; multi-GPU would scale linearly.

## Validation log

* CIOS layer: 7,850 random `a*b*R^-1 mod n` cases vs GMP at 16..1024
  limbs — 0 mismatches.
* PRP kernel vs CPU reference on primes (2, 3, 89, 523, 1e9+7, 2^61-1) and
  composites (2047..341550071728321 strong pseudoprime list) — all correct,
  GPU passers correctly re-classified by BPSW.
* The 4 invalid Payne rows reproduce: 161450, 191356, 263402 →
  endpoint composite; 226058 → prime between (witness `10^16104 + 28021`
  re-verified prime); 206048 primorial form → VALID.
* The `m*p# ± a` rows that `check.py` cannot parse (85 small rows) verify
  VALID, matching the earlier GMP sweep.
