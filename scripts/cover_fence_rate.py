#!/usr/bin/env python3
"""cover_fence_rate.py -- measure where fence primes actually appear on a
REAL cover geometry, then score the candidate rate models against the count.

Scope: gap_hunt, the record-hunting MODE of gapminer (run as
`bin/gapminer --gap-hunt`; source new_src/gap_hunt.c), over a gen_crt cover,
with gapminer's 2e6 deep sieve.  gap_hunt is not the miner (that is gapminer,
new_src/main.c) and not an engine of its own.

This is NOT phase0, the exhaustive scanner (`bin/phase0_scan_gpu`,
tools/phase0_scan_gpu.cu): different program, different sieve depth
(`--walk-primes`, 85000-150000), different candidate convention.  Do not carry a
number out of this file into a phase0 claim or the reverse.

Why this exists.  `docs/COVER_COVERAGE_LAW.md` predicts achieved merit from
coverage alone (achieved ~= 2.05/(1-coverage)) and says the lever is coverage.
BEACON prices the same thing differently: the rate at which candidate fences
turn out prime is lambda(u) = e^gamma * omega(u), omega = Buchstab's function,
u = ln(zd + |t|)/ln(zd), so positions just outside the free region are far more
likely to be prime than the asymptotic (Mertens) rate assumes.  If that holds
on our covers, the covering optimiser's objective - which weights every
survivor equally - is mispriced, and it should weight survivors by 1/omega(u).

Before any of that can be used, the observed survivor/prime counts have to be
reproduced in a REAL window.  That is what this tool does: no model is assumed
to be true, and the models are scored against the same counted integers.

Geometry (measured, not assumed).  A CRT file with `shift S` defines a base
B with B = -offsets[i] (mod primes[i]); gapminer's candidate at offset t is
B + t, and the cover periodic in P = prod(primes).  `--from-find` reconstructs
the base of a logged find by taking the CRT repsresentative nearest to the
find's lower prime; it then reports the fence offsets the log implies, so the
reconstruction is checked before anything is counted.

What is counted:
  * survivors - offsets surviving a sieve to --depth (cover primes + all
    primes (zd, depth]), i.e. exactly the positions the miner would test;
  * primes among them - gmpy2.is_prime(B + t, 25).

Models scored on the same counts:
  M1 Mertens/classical, constant rate   p = e^gamma*ln(depth)/ln(B+t)
  M2 Mertens at the cover depth         p = e^gamma*ln(zd)/ln(B+t)
  M3 Buchstab, constant numerator       p = e^gamma*omega(u)/ln(B+t)
  M4 Buchstab through the rough density p = 1/(ln(B+t)*omega(u)), u as above
The distinction between M3 and M4 is exactly the e^gamma normalisation question
that decides whether the law says "more primes than classical" (M3, lambda>1
near the edge) or "fewer" (M4).  The data settles it.

  python3 scripts/cover_fence_rate.py --cover data/crt/m23/shift720_p98_lex_m40.txt --from-find data/gh_m40_720.txt
  python3 scripts/cover_fence_rate.py --cover ... --measure --windows 24 --depth 2000000
"""
import argparse
import math
import os
import sys
import time

import numpy as np

try:
    import gmpy2
except ImportError:  # pragma: no cover - environment guard
    sys.exit("needs gmpy2:  python3 -m pip install gmpy2")

EG = math.exp(0.5772156649015329)


# --------------------------------------------------------------- Buchstab --
def _omega_table(h=1e-4, umax=12.0):
    n = int(round((umax - 1.0) / h))
    us = 1.0 + h * np.arange(n + 1)
    w = np.zeros(n + 1)
    w[us <= 2.0] = 1.0 / us[us <= 2.0]
    i2 = int(round(1.0 / h))
    for i in range(i2, n + 1):
        if us[i] <= 2.0:
            continue
        w[i] = (us[i - 1] * w[i - 1] + 0.5 * h * (w[i - 1 - i2] + w[i - i2])) / us[i]
    return us, w


_US, _W = _omega_table()


def omega(u):
    """Buchstab: w(u)=1/u on [1,2], minimum 0.5 at u=2, tending to e^-gamma."""
    u = np.asarray(u, dtype=float)
    out = np.where(u < 1.0, 0.0, np.interp(u, _US, _W))
    return out


# ------------------------------------------------------------------ sieve --
def primes_upto(n):
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.flatnonzero(s).astype(np.int64)


def ln_int(n):
    """log of a python int of any size (math.log overflows past ~2^1024)."""
    n = int(n)
    if n <= 0:
        return float("-inf")
    b = n.bit_length()
    if b <= 1000:
        return math.log(n)
    return math.log(n >> (b - 900)) + (b - 900) * math.log(2.0)


def mertens_rough(depth, memo={}):
    """prod_{3<=p<=depth} (1 - 1/p): the survival density of an odd number
    with no odd prime factor <= depth.  Evaluated exactly, not from the
    e^-gamma/ln y asymptotic -- at these depths the two agree to 1e-4, and the
    exact product is what the survivor count has to be compared with."""
    if depth in memo:
        return memo[depth]
    pr = primes_upto(int(depth))
    v = float(np.prod(1.0 - 1.0 / pr[pr >= 3]))
    memo[depth] = v
    return v


def load_cover(path):
    """-> (primes, residues) as read from a gen_crt cover file."""
    pr, rs = [], []
    for ln in open(path):
        f = ln.split()
        if len(f) >= 2 and f[0].isdigit():
            pr.append(int(f[0]))
            rs.append(int(f[1]))
    if not pr:
        sys.exit(f"{path}: no 'prime residue' rows -- not a CRT cover file")
    return np.array(pr, dtype=np.int64), np.array(rs, dtype=np.int64)


def crt_base(primes, residues):
    """Smallest non-negative B with B = -residue (mod prime); returns (B, P)."""
    B, M = 0, 1
    for p, r in zip(primes.tolist(), residues.tolist()):
        t = ((-r) - B) * pow(M % p, -1, p) % p
        B += M * t
        M *= p
    return B, M


def base_near(B, P, target):
    """The representative of B (mod P) closest to target."""
    m = (target - B) // P
    best = None
    for d in (m, m + 1):
        c = B + d * P
        if best is None or abs(target - c) < abs(target - best):
            best = c
    return best


def survivors(B, lo, hi, depth, zd):
    """Even offsets t in [lo, hi] with B+t surviving a sieve to `depth`.

    B is odd under our parity convention (residue 1 for p=2), so odd offsets
    are even numbers and only even t can be prime.  Returns the sorted array.
    """
    js = np.arange(lo + (lo & 1), hi + 1, 2, dtype=np.int64)
    alive = np.ones(len(js), dtype=bool)
    if len(js) == 0:
        return js
    span = js[-1] - js[0] + 2
    pr = primes_upto(max(depth, zd))
    small = pr[pr <= span]
    for q in small.tolist():
        start = (-int(B % q)) % q
        # first even offset >= js[0] congruent to start
        t0 = js[0] + ((start - js[0]) % q)
        if t0 & 1:
            t0 += q if q & 1 else 0
            if t0 & 1:
                continue
        if t0 <= js[-1]:
            alive[(t0 - js[0]) // 2::q // 2 if q % 2 == 0 else q] = False
    big = pr[pr > span]
    if len(big):
        # One multiple of q fits in the window, but its representative in
        # [0,q) can be far outside it (t and t-q are the same class).  Reduce
        # RELATIVE to js[0], exactly as the small-prime branch does, then take
        # the even representative; without the reduction the negative half of
        # the window is never sieved by these primes.
        r = np.array([int(B % int(q)) for q in big], dtype=np.int64)
        d = ((-r) - js[0]) % big
        d = np.where(d & 1, d + big, d)
        ok = d <= js[-1] - js[0]
        alive[d[ok] // 2] = False
    return js[alive]


# ------------------------------------------------------------------ models --
def survivor_spf(B, lo, hi, depth, zd):
    """(offsets, smallest odd prime factor <= depth) for every even offset.

    One sieve pass to the deepest bound needed; a depth sweep is then a
    threshold on the recorded factor instead of a fresh sieve, so the counts
    at every depth come from the SAME window and are mutually consistent.
    0 means "no factor <= depth": a survivor at that depth.
    """
    js = np.arange(lo + (lo & 1), hi + 1, 2, dtype=np.int64)
    spf = np.zeros(len(js), dtype=np.int64)
    if len(js) == 0:
        return js, spf
    a = js[0]
    span = js[-1] - a
    pr = primes_upto(max(depth, zd))
    pr = pr[pr >= 3]
    small = pr[pr <= span]
    for q in small.tolist():
        d = ((-int(B % q)) - a) % q
        if d & 1:
            d += q
        if d > span:
            continue
        idx = np.arange(d // 2, len(js), q)
        spf[idx] = np.where(spf[idx] == 0, q, spf[idx])
    big = pr[pr > span]
    if len(big):
        r = np.array([int(B % int(q)) for q in big], dtype=np.int64)
        d = ((-r) - a) % big
        d = np.where(d & 1, d + big, d)
        ok = d <= span
        idx = d[ok] // 2
        qq = big[ok]
        spf[idx] = np.where(spf[idx] == 0, qq, spf[idx])
    return js, spf


def u_of(offs, zd):
    a = np.abs(np.asarray(offs, dtype=float))
    return np.log(np.maximum(zd + a, zd + 1.0)) / math.log(zd)


def model_rates(B, offs, zd, depth):
    """Predicted P(B+t prime | t survived the sieve to `depth`).

    Candidates are ODD numbers (the base is odd and t is even).  The parity
    factor cancels: the prime density among odd numbers is 2/ln x and the
    density of odd numbers with no odd factor <= y is 2*e^-gamma/ln y, so

        P(prime | rough) = (2/ln x) / (2*e^-gamma/ln y) = e^gamma*ln y / ln x

    which is the plain Mertens figure with no factor 2 anywhere.

    M1/M2 are the constant-rate (classical) models at the sieve depth and at
    the cover depth.  M3/M4 carry the Buchstab shape with the two candidate
    normalisations; the data decides which (if either) is right.
    """
    w = omega(u_of(offs, zd))
    lnx = ln_int(B) + 0.0 * np.asarray(offs, dtype=float)
    return {
        "M1 Mertens@depth": EG * math.log(depth) / lnx,
        "M2 Mertens@zd": EG * math.log(zd) / lnx,
        "M3 e^g*w/ln x": EG * w / lnx,
        "M4 1/(ln x * w)": 1.0 / (lnx * w),
    }


def score_shape(offs, prime, zd, width):
    """Constant-rate vs Buchstab-shape, both with their best-fit scale.

    Each model is p(t) = C * shape(t) with C fitted by maximum likelihood
    (C = n_prime / sum(shape)), so the normalisation cancels and only the
    SHAPE inside the window is tested -- which is the actual claim.
    """
    offs = np.asarray(offs, dtype=float)
    prime = np.asarray(prime, dtype=float)
    shapes = {
        "constant (Mertens shape)": np.ones_like(offs),
        "Buchstab w(u)": omega(u_of(offs, zd)),
        "inverse Buchstab 1/w(u)": 1.0 / omega(u_of(offs, zd)),
    }
    out = {}
    for name, s in shapes.items():
        s = np.asarray(s, dtype=float)
        if s.sum() <= 0:
            continue
        C = prime.sum() / s.sum()
        p = np.clip(C * s, 1e-12, 1 - 1e-12)
        ll = float(np.sum(prime * np.log(p) + (1 - prime) * np.log1p(-p)))
        out[name] = (C, ll)
    return out


def bin_table(offs, prime, zd, edges):
    """Observed vs fitted rate in each offset bin (goodness of fit by eye)."""
    rows = []
    offs = np.asarray(offs, dtype=float)
    prime = np.asarray(prime, dtype=float)
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        sel = (offs >= lo) & (offs < hi)
        n = int(sel.sum())
        k = int(prime[sel].sum())
        if n:
            mid = 0.5 * (lo + hi)
            rows.append((lo, hi, n, k, k / n, float(omega(u_of(mid, zd)))))
    return rows


def selftest(seed=7, L=200):
    """Brute-force cross-check of `survivors` on random bases.

    The vectorised sieve has two branches (stride for q <= span, single hit
    for q > span) and the single-hit branch is where a representative in
    [0,q) gets mistaken for a representative inside the window: t and t-q are
    the same class, so the negative half of the window would never be sieved
    by primes larger than the window.  That bug was real (368 of 2568
    survivors survived it) and this test is what caught it.
    """
    import random
    random.seed(seed)
    pr = primes_upto(200_000).tolist()
    lo = -L + ((-L) & 1)          # same parity rule the sieve uses
    bad = 0
    for trial in range(6):
        B = random.getrandbits(320) | 1
        fast = set(survivors(B, -L, L, 200_000, 61).tolist())
        brute = {t for t in range(lo, L + 1, 2)
                 if all((B + t) % q for q in pr if q >= 3)}
        if fast != brute:
            bad += 1
            print(f"  trial {trial}: MISMATCH spurious={len(fast - brute)} "
                  f"missed={len(brute - fast)}")
        else:
            print(f"  trial {trial}: {len(fast)} survivors, exact match")
    print("SELFTEST", "PASSED" if bad == 0 else f"FAILED ({bad})")
    return bad


def main():
    ap = argparse.ArgumentParser(
        description="measure the fence-prime rate on a real cover geometry")
    ap.add_argument("--cover", required=True, help="gen_crt cover file")
    ap.add_argument("--from-find", help="logged find file: 'gap merit start'")
    ap.add_argument("--base", help="explicit base (decimal) instead of --from-find")
    ap.add_argument("--windows", type=int, default=24,
                    help="how many consecutive bases b + m*P to measure")
    ap.add_argument("--depth", type=int, default=2_000_000,
                    help="sieve depth; gapminer's production default is 2e6")
    ap.add_argument("--L", type=int, default=None,
                    help="half-width in offsets (default: the cover's gap_target)")
    ap.add_argument("--bins", type=int, default=8, help="offset bins for the rate table")
    ap.add_argument("--csv", help="write every (window, offset, is_prime) row here")
    ap.add_argument("--seed", type=int, default=0, help="window offset (in P steps)")
    ap.add_argument("--selftest", action="store_true",
                    help="brute-force cross-check of the sieve, then exit")
    ap.add_argument("--control", action="store_true",
                    help="measure random bases (no cover structure) as the null")
    ap.add_argument("--depth-sweep", default="",
                    help="comma list of depths, e.g. 1e5,1e6,1e7: report "
                         "survivor and prime counts at each from ONE sieve")
    ap.add_argument("--control-bits", type=int, default=976,
                    help="size of the random control bases (default: the "
                         "campaign geometry, 976 bits = 294 decimal digits)")
    a = ap.parse_args()

    if a.selftest:
        sys.exit(1 if selftest() else 0)

    primes, residues = load_cover(a.cover)
    zd = int(primes.max())
    B0, P = crt_base(primes, residues)

    if a.L is None:
        gt = None
        for ln in open(a.cover):
            if ln.startswith("gap_target"):
                gt = int(ln.split()[1])
        a.L = gt if gt else 8 * zd
    print(f"cover {a.cover}")
    print(f"  {len(primes)} primes, zd={zd}, P={P.bit_length()} bits, "
          f"L={a.L}, depth={a.depth:,}")

    # ---- locate the real base -------------------------------------------
    if a.control:
        import random
        random.seed(a.seed)
        bits = a.control_bits
        bases = [(random.getrandbits(bits) | 1) for _ in range(a.windows)]
        B_real = bases[0]
        find = None
        print(f"  CONTROL: {a.windows} random odd bases of {bits} bits "
              f"(no cover structure) -- the null for the whole measurement")
    elif a.base:
        B_real = int(a.base)
        bases = None
        find = None
    elif a.from_find:
        f = open(a.from_find).read().split()
        gap, merit, start = int(f[0]), float(f[1]), int(f[2])
        B_real = base_near(B0, P, start)
        bases = None
        find = (gap, merit, start)
        off_lo = start - B_real
        print(f"  logged find: gap={gap} merit={merit} start={len(f[2])} digits")
        print(f"  reconstructed base: lower fence at offset {off_lo:+d}, "
              f"upper at {off_lo + gap:+d}  (cover gap_target {a.L})")
        if not (-a.L <= off_lo and off_lo + gap <= a.L):
            print("  WARNING: the find does not sit inside the cover window -- "
                  "this base may belong to a different design")
    else:
        sys.exit("give --from-find, --base or --control")

    ln_n0 = ln_int(B_real)
    print(f"  ln(base) = {ln_n0:.2f} nats  -> 1 merit = {ln_n0:.1f} offsets")
    print(f"  u at the window edge = ln(zd+L)/ln(zd) = "
          f"{math.log(zd + a.L) / math.log(zd):.3f}")

    nd = primes
    print(f"\n  reproduction of the single logged window (depth sweep):")
    nwin = len(range(-a.L + ((-a.L) & 1), a.L + 1, 2))
    for d in (zd, 100_000, a.depth):
        sv = survivors(B_real, -a.L, a.L, d, zd)
        print(f"    sieve {d:>9,}: {len(sv):6,} survivors "
              f"({100 * len(sv) / nwin:5.2f} % of the {nwin:,} odd numbers "
              f"in the window)")
    if not a.control:
        print(f"    (Mertens, exact product over 3<=p<={a.depth:,}: "
              f"{100 * mertens_rough(a.depth):5.2f} % -- a match here means the "
              f"sieve is complete)")

    # ---- measure --------------------------------------------------------
    t_start = time.time()
    rows = []
    fences = []
    for m in range(a.seed, a.seed + a.windows):
        B = B_real + m * P
        sv = survivors(B, -a.L, a.L, a.depth, zd)
        isp = np.array([bool(gmpy2.is_prime(B + int(t), 25)) for t in sv])
        rows.append((m, sv, isp))
        prim = sv[isp]
        jl = int(prim[prim < 0].max()) if np.any(prim < 0) else None
        jr = int(prim[prim > 0].min()) if np.any(prim > 0) else None
        fences.append((jl, jr))
        if (m - a.seed) % 4 == 3 or m == a.seed + a.windows - 1:
            done = m - a.seed + 1
            el = time.time() - t_start
            print(f"\r  windows {done}/{a.windows}  {el:6.1f}s "
                  f"({el / done:.2f} s/window)", end="", file=sys.stderr)
    print(file=sys.stderr)
    if a.csv:
        with open(a.csv, "w") as fh:
            fh.write("window\toffset\tis_prime\n")
            for m, sv, isp in rows:
                for t, p in zip(sv.tolist(), isp.tolist()):
                    fh.write(f"{m}\t{t}\t{int(p)}\n")
        print(f"  raw rows -> {a.csv}")

    # ---- totals ---------------------------------------------------------
    all_t = np.concatenate([r[1] for r in rows])
    all_p = np.concatenate([r[2] for r in rows])
    n_t, n_p = len(all_t), int(all_p.sum())
    print(f"\n  measured over {a.windows} windows at depth {a.depth:,}:")
    print(f"    candidate positions tested : {n_t:,}")
    print(f"    primes found               : {n_p:,}  "
          f"({100.0 * n_p / max(n_t, 1):.3f} %)")

    edges = np.linspace(-a.L, a.L, a.bins + 1)
    print(f"\n  prime rate by offset (the quantity every model below predicts):")
    print(f"    {'offset bin':>22s} {'tested':>8s} {'primes':>7s} {'rate':>8s} "
          f"{'u(edge)':>8s} {'omega':>6s}")
    for lo, hi, n, k, rate, w in bin_table(all_t, all_p, zd, edges):
        mid = 0.5 * (lo + hi)
        u = math.log(zd + abs(mid)) / math.log(zd)
        print(f"    [{lo:+9.0f},{hi:+9.0f}) {n:8d} {k:7d} {rate:8.5f} "
              f"{u:8.3f} {w:6.3f}")

    # ---- model scoring ---------------------------------------------------
    print(f"\n  absolute predictions (expected primes among the same "
          f"{n_t:,} tests):")
    ln_n0 = ln_int(B_real)
    for name, p in model_rates(B_real, all_t, zd, a.depth).items():
        exp = float(np.sum(p))
        print(f"    {name:22s} expected {exp:9.2f}   observed {n_p:6d}   "
              f"obs/exp {n_p / exp:6.3f}")
    print("    (the classical Mertens figure at the sieve depth is the null "
          "the cover has to beat)")

    print(f"\n  shape test -- scale fitted, so only the SHAPE is compared:")
    sc = score_shape(all_t, all_p, zd, a.L)
    base = None
    for name, (C, ll) in sc.items():
        if base is None:
            base = ll
        print(f"    {name:26s} best-fit scale {C:8.5f}   logL {ll:12.1f}   "
              f"delta {ll - base:+10.1f}")
    print("    higher logL is better; a delta above ~2 is a real improvement, "
          "and the sign of the delta decides which way the law points.")

    # ---- depth sweep -----------------------------------------------------
    if a.depth_sweep:
        depths = sorted({int(float(x)) for x in a.depth_sweep.split(",") if x.strip()})
        dmax = max(depths)
        print(f"\n  depth sweep (one sieve to {dmax:,}; a depth is a threshold "
              f"on the recorded smallest factor):")
        print(f"    {'depth':>10s} {'survivors':>10s} {'surv %':>7s} "
              f"{'primes':>7s} {'P(prime|surv)':>13s} {'Mertens':>9s} {'obs/exp':>8s}")
        tot = {d: [0, 0] for d in depths}
        for m, sv, isp in rows:
            B = B_real + m * P
            js, spf = survivor_spf(B, -a.L, a.L, dmax, zd)
            lnx = ln_int(B)
            for d in depths:
                sel = (spf == 0) | (spf > d)
                n = int(sel.sum())
                k = int(isp[sel].sum()) if n == len(sv) else \
                    sum(1 for t in js[sel] if gmpy2.is_prime(B + int(t), 25))
                tot[d][0] += n
                tot[d][1] += k
        for d in depths:
            n, k = tot[d]
            p = k / n if n else float("nan")
            mer = EG * math.log(d) / ln_n0
            print(f"    {d:10,} {n:10,} {100 * n / (nwin * a.windows):6.2f}% "
                  f"{k:7,} {p:13.5f} {mer:9.5f} {p / mer:8.3f}")
        print("    obs/exp landing on 1.00 across the sweep is the check that "
              "the sieve depth, not the cover, sets the fence rate.")

    # ---- fences ----------------------------------------------------------
    ok = [(l, r) for l, r in fences if l is not None and r is not None]
    if ok:
        gaps = [r - l for l, r in ok]
        legs = [abs(l) for l, _ in ok] + [r for _, r in ok]
        print(f"\n  fences ({len(ok)}/{a.windows} windows had both sides "
              f"inside +-{a.L}):")
        print(f"    gap  median {np.median(gaps):8.0f}  mean {np.mean(gaps):8.0f} "
              f"max {max(gaps):8d}  merit(max) {max(gaps) / ln_n0:.3f}  "
              f"merit(median) {np.median(gaps) / ln_n0:.3f}")
        print(f"    leg  median {np.median(legs):8.0f}  mean {np.mean(legs):8.0f}")

    # tests actually spent to reach a fence: candidates strictly between the
    # window edge and the fence on that side (this is the quantity the 1/rate
    # models predict, so it is counted rather than inferred from the totals)
    spent = []
    for m, sv, isp in rows:
        prim = sv[isp]
        for t in (int(prim[prim < 0].max()) if np.any(prim < 0) else None,
                  int(prim[prim > 0].min()) if np.any(prim > 0) else None):
            if t is not None:
                spent.append(int(np.sum(np.abs(sv) < abs(t))))
    if spent:
        p_hat = n_p / n_t
        print(f"    candidates tested per leg (counted): mean {np.mean(spent):.1f}, "
              f"median {np.median(spent):.0f}")
        print(f"    null for the same quantity under a constant rate p={p_hat:.5f}: "
              f"1/p = {1 / p_hat:.1f}   "
              f"(Mertens asymptotic at this depth: "
              f"{2 * ln_n0 / (EG * math.log(a.depth)):.1f})")
    print(f"\n  total {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
