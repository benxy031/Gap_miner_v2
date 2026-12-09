#!/usr/bin/env python3
"""Exact factorisation of r_gm(n) = n * prod_{k=2..n} k^((-1)^k C(n,k)).

The number itself is never materialised: for n = 500 the numerator would have
~10^150 digits, so the value is kept as the exponent vector (p, a(n,p)).

Two independent routes are computed and compared:

  definition : accumulate (-1)^k C(n,k) * v_p(k) over k, plus v_p(n)
  closed form: a(n,p) = v_p(n) + sum_m sum_j (-1)^(j p^m) C(n, j p^m)

log10 is taken from the defining log-sum with high precision.  It is NOT the
sum of the exponents: for n = 500 the largest single term is
a(500,2)*log10(2) ~ 1.05e150 while the result is 3.77456, i.e. 150 digits of
cancellation, so log10(p) would have to be known to more than ~155 digits.

Usage:
  scripts/rgm_exact.py --max-n 500                 # write the table to stdout
  scripts/rgm_exact.py --max-n 500 -o out.txt
  scripts/rgm_exact.py --check forum/rgm_exact_n2_500.txt
"""
import argparse
import sys
from math import comb, gcd

try:
    import mpmath as mp
except ImportError:  # pragma: no cover
    sys.exit("needs mpmath (pip install mpmath)")


def primes_up_to(n):
    sieve = bytearray([1]) * (n + 1)
    sieve[0:2] = b"\x00\x00"
    for p in range(2, int(n**0.5) + 1):
        if sieve[p]:
            sieve[p * p :: p] = bytearray(len(sieve[p * p :: p]))
    return [p for p in range(2, n + 1) if sieve[p]]


def factorise(k):
    f = {}
    d = 2
    while d * d <= k:
        while k % d == 0:
            f[d] = f.get(d, 0) + 1
            k //= d
        d += 1
    if k > 1:
        f[k] = f.get(k, 0) + 1
    return f


def exponents_from_definition(n):
    e = dict(factorise(n))
    for k in range(2, n + 1):
        c = comb(n, k)
        if k & 1:
            c = -c
        for p, v in factorise(k).items():
            e[p] = e.get(p, 0) + c * v
    return {p: v for p, v in e.items() if v}


def exponent_from_formula(n, p):
    m0, v = n, 0
    while m0 % p == 0:
        m0 //= p
        v += 1
    s, m = v, 1
    while p**m <= n:
        q = p**m
        for j in range(1, n // q + 1):
            s += (-1) ** (j * q) * comb(n, j * q)
        m += 1
    return s


def log10_from_definition(n, dps):
    with mp.workdps(dps):
        s = mp.log(n)
        for k in range(2, n + 1):
            c = comb(n, k)
            s += (-c if k & 1 else c) * mp.log(k)
        return s / mp.log(10)


def format_exponents(e):
    neg = [(p, -v) for p, v in sorted(e.items()) if v < 0]
    pos = [(p, v) for p, v in sorted(e.items()) if v > 0]

    def fmt(terms):
        return "*".join(f"{p}^{v}" if v != 1 else str(p) for p, v in terms)

    if not neg:
        return fmt(pos)
    if not pos:
        return "1 / " + fmt(neg)
    return fmt(pos) + " / " + fmt(neg)


def generate(max_n, dps):
    lines = [
        "# r_gm(n) = n * prod_{j=2..n} j^((-1)^j*C(n,j)) = prod_p p^a(n,p)",
        "# n | log10(r_gm) | gcd(exponents) | factorisation",
        f"# log10 is the defining log-sum evaluated at dps={dps}; "
        "it is NOT the sum of the exponents (those cancel catastrophically)",
    ]
    for n in range(2, max_n + 1):
        e = exponents_from_definition(n)
        g = 0
        for v in e.values():
            g = gcd(g, abs(v))
        val = log10_from_definition(n, dps)
        lines.append(f"{n} | {float(val):12.6f} | {g} | {format_exponents(e)}")
    return lines


def check(path, dps):
    bad = 0
    rows = 0
    checked = 0
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        n_s, log10_s, _g, _fac = [x.strip() for x in line.split("|")]
        n = int(n_s)
        rows += 1
        e = exponents_from_definition(n)
        for p in primes_up_to(n):
            checked += 1
            if exponent_from_formula(n, p) != e.get(p, 0):
                bad += 1
                print(f"  MISMATCH n={n} p={p}")
        mine = log10_from_definition(n, dps)
        if abs(mine - mp.mpf(log10_s)) > mp.mpf("1e-6"):
            bad += 1
            print(f"  LOG10 n={n}: file {log10_s} vs {mp.nstr(mine, 10)}")
    print(f"{path}: {rows} rows, {checked} (n,p) pairs, {bad} mismatches")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-n", type=int, default=500)
    ap.add_argument("-o", "--output")
    ap.add_argument("--dps", type=int, default=400, help="decimal digits for log10")
    ap.add_argument(
        "--check",
        metavar="FILE",
        help="verify a table instead of generating one (definition vs closed form + log10)",
    )
    a = ap.parse_args()
    if a.check:
        return 1 if check(a.check, a.dps) else 0
    lines = generate(a.max_n, a.dps)
    text = "\n".join(lines) + "\n"
    if a.output:
        open(a.output, "w").write(text)
        print(f"wrote {a.output} ({len(lines) - 3} rows)", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
