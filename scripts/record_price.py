#!/usr/bin/env python3
"""record_price.py -- price a gap_hunt record target before the run.

Applies the BEACON cost law (Buchstab / e^gamma measurement law) to
gapminer's `--gap-hunt` mode:

    E(m, L) = m * sigma(u),   u = 1 + ln(m/2) / ln(L)     (BEACON shelf law)
    sigma(u) ~ a (u-1) + b (u-1)^2,  a = 1.8169, b = -0.5587

with L = (256+shift)*ln 2 (gapminer's `logbase`) and m = gap / L.  P(a
window is a record) = exp(-E); windows-to-success is geometric, so the
cost quantiles are exact: mean exp(E), median ln2 * exp(E), 80%-budget
2.32 * median, lucky quartile 0.415 * median.

When a cover file is given the script also evaluates gapminer's EXACT
yield model (covering_hunt_yield in new_src/covering.c, reproduced here
for arbitrary gap thresholds and exact gap lengths):

    Y(g)   = q * SUM_{a uncovered} (1-q)^S(a, a+g)       gaps >= g
    E(g)   = q^2 * SUM_{a, a+g uncovered} (1-q)^S(a, a+g) gaps == g

with q = prod_{p in cover} p/(p-1) / ln N (the e^gamma Mertens rate; the
exact product, not the asymptote).  Y(g)/window is the price of ANY gap
of at least g adders per window; E(g)/window the price of the exact
length g (the first-occurrence board).

Cost quantiles for a per-window rate r: P(success in a window) =
1 - exp(-r); mean windows = 1/(1-exp(-r)), median = ln(0.5)/ln(1-p),
80% budget = ln(0.2)/ln(1-p), lucky quartile = ln(0.75)/ln(1-p).

Examples
    # price a record ≥ merit 25 at shift 1017 without a cover (shelf law)
    python3 scripts/record_price.py --shift 1017 --merit 25 --win-s 4985

    # price any gap ≥ m24 and the exact gap 21488 on the shipped cover
    python3 scripts/record_price.py --cover data/crt/hunt/shift1017_p150_y24_m30.txt \
        --merit 24 --gap 21488 --win-s 4985

    # rank the cheapest winnable record lengths of this cover
    python3 scripts/record_price.py --cover data/crt/hunt/shift1017_p150_y24_m30.txt \
        --top 15 --win-s 4985

    # expected any-record rate (sum over all winnable lengths)
    python3 scripts/record_price.py --cover data/crt/hunt/shift1017_p150_y24_m30.txt \
        --any-record --win-s 4985
"""

import argparse
import math
import os
import sys

LN2 = math.log(2.0)
DEFAULT_TABLE = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "prime_gap_merits.txt")

# BEACON shelf fit (paper/story/03_law.md 3.4; sigma(u) measured on 26
# exact-sieved artifacts, valid u <= 1.66)
SIGMA_A = 1.8169
SIGMA_B = -0.5587
U_MAX = 1.66
# BEACON cost quantiles in units of the median (paper 4.5 / 8.1)
P80_OVER_MEDIAN = 2.32
LUCKY_OVER_MEDIAN = 0.415


def load_table(path):
    tab = {}
    mx = 0
    with open(path, "r", errors="ignore") as f:
        for line in f:
            p = line.split()
            if len(p) < 2:
                continue
            try:
                g = int(p[0])
                v = float(p[1])
            except ValueError:
                continue
            tab[g] = v
            if g > mx:
                mx = g
    return tab, mx


def is_winnable(g, merit, tab, tab_max):
    if g > tab_max or g not in tab:
        return True
    return merit > tab[g]


def load_cover(path):
    info = {"n_primes": 0, "merit": 0.0, "shift": 0, "gap_target": 0,
            "n_candidates": 0}
    primes, offsets = [], []
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            if p[0] == "n_primes":
                info["n_primes"] = int(p[1])
            elif p[0] == "merit":
                info["merit"] = float(p[1])
            elif p[0] == "shift":
                info["shift"] = int(p[1])
            elif p[0] == "gap_target":
                info["gap_target"] = int(p[1])
            elif p[0] == "n_candidates":
                info["n_candidates"] = int(p[1])
            elif len(p) == 2 and p[0].isdigit():
                primes.append(int(p[0]))
                offsets.append(int(p[1]))
    info["primes"] = primes
    info["offsets"] = offsets
    return info


class YieldModel:
    """Python port of covering_hunt_yield / covering_hunt_geometry."""

    def __init__(self, primes, offsets, shift, gap_target,
                 min_merit=20.0):
        self.shift = shift
        self.gap_target = gap_target
        self.logbase = (256.0 + shift) * LN2
        self.logn = (255.0 + shift) * LN2
        if min_merit <= 0.0:
            min_merit = 20.0
        back = math.ceil(2.0 * self.logbase)
        if back < 4096:
            back = 4096
        if back & 1:
            back += 1
        scan = gap_target + math.ceil(18.0 * self.logbase)
        need = math.ceil(min_merit * self.logbase) + math.ceil(2.0 * self.logbase)
        if need > scan:
            scan = need
        self.span_lo = -back
        self.span_hi = scan
        self.t0 = self.span_lo + (1 if self.span_lo % 2 == 0 else 0)
        self.ns = (self.span_hi - self.t0 + 1) // 2

        # Mark covered odd slots exactly as yld_mark does.
        cnt = bytearray(self.ns)  # cover prime count per slot (small)
        mert = 1.0
        for p, o in zip(primes, offsets):
            # cover_max load_file stores residue = (p - offset) % p; yld_init
            # turns that back into the covered class cls = (p - residue) % p.
            r = (p - o) % p
            if r == 0:
                r = 1
            cls = (p - r) % p
            mert *= p / (p - 1.0)
            if p == 2:
                continue
            d = (cls + 1 - self.t0) % p
            k0 = (d * ((p + 1) // 2)) % p
            for k in range(k0, self.ns, p):
                cnt[k] += 1
        self.covered = cnt
        self.q = mert / self.logn

        self.pre = [0] * (self.ns + 1)
        acc = 0
        for k in range(self.ns):
            if cnt[k] == 0:
                acc += 1
            self.pre[k + 1] = acc
        # uncovered slot indices (for exact-length pricing)
        self.uncovered = [k for k in range(self.ns) if cnt[k] == 0]
        self.powt = [0.0] * (self.ns + 1)
        v = 1.0
        for k in range(self.ns + 1):
            self.powt[k] = v
            v *= (1.0 - self.q)

    def yield_ge(self, g):
        """Expected emitted gaps of length >= g per window (C Y_k)."""
        g = int(g)
        if g < 1:
            return 0.0
        h = (g - 1) // 2
        lim = self.span_hi - g - self.t0 - 1
        if lim < 0:
            return 0.0
        amax = lim // 2
        if amax >= self.ns:
            amax = self.ns - 1
        pre = self.pre
        ns1 = self.ns - 1
        s = 0.0
        q = self.q
        powt = self.powt
        for a in self.uncovered:
            if a > amax:
                break
            end = a + h
            if end > ns1:
                end = ns1
            s += powt[pre[end + 1] - pre[a + 1]]
        return q * s

    def rate_exact(self, g):
        """Expected emitted gaps of length exactly g per window."""
        g = int(g)
        if g <= 0 or (g & 1):
            return 0.0
        half = g // 2
        pre = self.pre
        powt = self.powt
        cov = self.covered
        ns = self.ns
        s = 0.0
        for a in self.uncovered:
            j = a + half
            if j >= ns:
                break
            if cov[j]:
                continue
            s += powt[pre[j] - pre[a + 1]]
        return self.q * self.q * s

    def exact_rates_all(self, max_gap=None):
        """{gap: expected gaps of exactly that length per window} for all
        even lengths fitting the span (pair sum over uncovered slots)."""
        u = self.uncovered
        m = len(u)
        if max_gap is None:
            max_gap = self.span_hi - self.t0
        max_half = max_gap // 2
        rates = [0.0] * (max_half + 1)
        q2 = self.q * self.q
        powt = self.powt
        for i in range(m):
            ui = u[i]
            if ui + 1 > max_half:
                break
            for j in range(i + 1, m):
                h = u[j] - ui
                if h > max_half:
                    break
                rates[h] += q2 * powt[j - i - 1]
        out = {}
        for h in range(1, len(rates)):
            if rates[h] > 0.0:
                out[2 * h] = rates[h]
        return out


def quantiles_windows(rate):
    """Windows-to-success quantiles for a per-window Poisson rate."""
    if rate <= 0.0:
        return None
    p = 1.0 - math.exp(-rate)
    mean = 1.0 / p
    median = math.log(0.5) / math.log(1.0 - p)
    p80 = math.log(0.2) / math.log(1.0 - p)
    quart = math.log(0.75) / math.log(1.0 - p)
    return {"mean": mean, "median": median, "p80": p80, "quartile": quart,
            "rate": rate}


def shelf_prior(m, L):
    """BEACON shelf law: E = m * sigma(u)."""
    u = 1.0 + math.log(m / 2.0) / math.log(L)
    if u > U_MAX or u <= 1.0:
        return None
    s = SIGMA_A * (u - 1.0) + SIGMA_B * (u - 1.0) ** 2
    E = m * s
    return {"u": u, "sigma": s, "E": E}


def fmt_time(seconds):
    if seconds is None:
        return "-"
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.1f}min"
    if seconds < 2 * 86400:
        return f"{seconds / 3600:.1f}h"
    return f"{seconds / 86400:.1f}d"


def print_price(label, rate, win_s):
    q = quantiles_windows(rate)
    if q is None:
        print(f"  {label}: rate 0 (no room in the scan span)")
        return
    print(f"  {label}: {rate:.4e} gaps/window")
    txt = (f"    windows: mean {q['mean']:.3e}  median {q['median']:.3e}  "
           f"80% {q['p80']:.3e}  lucky {q['quartile']:.3e}")
    if win_s:
        txt += (f"\n    time at {win_s:.0f} win/s: mean "
                f"{fmt_time(q['mean'] / win_s)}  median "
                f"{fmt_time(q['median'] / win_s)}  80% "
                f"{fmt_time(q['p80'] / win_s)}  lucky "
                f"{fmt_time(q['quartile'] / win_s)}")
    print(txt)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cover", help="CRT cover file (with shift header)")
    ap.add_argument("--shift", type=int, help="shift (required without --cover)")
    ap.add_argument("--merit", type=float,
                    help="price gaps of at least merit M (threshold g = ceil(M*L))")
    ap.add_argument("--gap", default="",
                    help="price gap(s) of exactly this length (comma-separated)")
    ap.add_argument("--top", type=int, metavar="N",
                    help="rank the N cheapest winnable exact record lengths")
    ap.add_argument("--any-record", action="store_true",
                    help="expected rate of ANY record (sum over winnable lengths)")
    ap.add_argument("--min-merit", type=float, default=0.0,
                    help="optional floor merit for --top / --any-record")
    ap.add_argument("--table", default=DEFAULT_TABLE,
                    help="record table (data/prime_gap_merits.txt)")
    ap.add_argument("--win-s", type=float, default=0.0,
                    help="measured windows/s (converts windows to time)")
    ap.add_argument("--budget-hours", type=float, default=0.0,
                    help="optional budget; flags targets whose 80%% quantile fits")
    args = ap.parse_args()

    tab, tab_max = load_table(args.table)

    if args.cover:
        cov_info = load_cover(args.cover)
        shift = cov_info["shift"]
        if args.shift and args.shift != shift:
            print(f"warning: --shift {args.shift} ignored; cover says {shift}",
                  file=sys.stderr)
        vm = YieldModel(cov_info["primes"], cov_info["offsets"], shift,
                        cov_info["gap_target"],
                        args.min_merit if args.min_merit > 0 else 20.0)
        L = vm.logbase
        print(f"cover: {args.cover}")
        print(f"  {len(cov_info['primes'])} primes, shift={shift}, "
              f"gap_target={cov_info['gap_target']}, n_candidates="
              f"{cov_info['n_candidates']}, L={L:.2f}, logn={vm.logn:.2f}")
        print(f"  scan span [{vm.span_lo}, {vm.span_hi}), {vm.ns} odd slots, "
              f"q={vm.q:.5f}")
    else:
        if args.shift is None:
            ap.error("give --cover or --shift")
        shift = args.shift
        L = (256.0 + shift) * LN2
        vm = None
        print(f"shift {shift}: L={L:.2f} (no cover: BEACON shelf prior only)")

    if args.merit is not None:
        m = args.merit
        g = math.ceil(m * L)
        prior = shelf_prior(m, L)
        print(f"\ntarget: gaps >= merit {m:.3f} (g >= {g} adders)")
        if prior:
            print(f"  BEACON shelf: u={prior['u']:.3f} sigma={prior['sigma']:.3f} "
                  f"E={prior['E']:.2f}")
            print_price("shelf prior (any gap >= m)", math.exp(-prior["E"]),
                        args.win_s)
        else:
            print("  BEACON shelf: u outside the certified range (1, 1.66]")
        if vm is not None:
            print_price("exact yield Y(g) (any gap >= g)", vm.yield_ge(g),
                        args.win_s)

    gaps_arg = [x for x in args.gap.replace(" ", "").split(",") if x]
    if gaps_arg:
        for tok in gaps_arg:
            try:
                g = int(tok)
            except ValueError:
                ap.error(f"bad --gap value: {tok}")
            while g & 1:
                g += 1
            m = g / L
            t = tab.get(g)
            winnable = is_winnable(g, m, tab, tab_max)
            print(f"\ntarget: exact gap {g} (merit {m:.4f})")
            if t is not None:
                print(f"  table: t({g}) = {t:.4f}  margin = {m - t:+.4f}  "
                      f"{'WINNABLE' if winnable else 'NOT winnable at this shift'}")
            else:
                print(f"  table: length {g} not known -> any emitted gap is a "
                      f"FIRST_KNOWN_OCCURRENCE")
            prior = shelf_prior(m, L)
            if prior:
                print(f"  BEACON shelf prior: u={prior['u']:.3f} "
                      f"sigma={prior['sigma']:.3f} E={prior['E']:.2f}")
            if vm is not None:
                rate = vm.rate_exact(g)
                print_price(f"exact gap {g}", rate, args.win_s)
                if args.budget_hours and args.win_s > 0 and rate > 0:
                    qq = quantiles_windows(rate)
                    ok = qq["p80"] / args.win_s <= args.budget_hours * 3600.0
                    print(f"    80% budget {args.budget_hours:g} h: "
                          f"{'FITS' if ok else 'DOES NOT FIT'}")

    if args.top is not None or args.any_record:
        if vm is None:
            ap.error("--top / --any-record need --cover")
        rates = vm.exact_rates_all()
        total = 0.0
        items = []
        ns_span = vm.span_hi - vm.t0
        for g, r in rates.items():
            m = g / L
            if m < args.min_merit:
                continue
            if not is_winnable(g, m, tab, tab_max):
                continue
            total += r
            items.append((r, g, m, (m - tab.get(g, 0.0)) if g in tab else float("inf")))
        items.sort(reverse=True)
        if args.top is not None:
            print(f"\ncheapest winnable record lengths (top {args.top}):")
            print(f"  {'gap':>8} {'merit':>8} {'margin':>8} {'rate/win':>11} "
                  f"{'median':>10} {'80%':>10}")
            for r, g, m, margin in items[:args.top]:
                qq = quantiles_windows(r)
                med_t = fmt_time(qq["median"] / args.win_s) if args.win_s else "-"
                p80_t = fmt_time(qq["p80"] / args.win_s) if args.win_s else "-"
                ms = "+inf" if math.isinf(margin) else f"{margin:+.4f}"
                print(f"  {g:8d} {m:8.4f} {ms:>8} {r:11.3e} "
                      f"{med_t:>10} {p80_t:>10}")
        print(f"\nany record (all winnable lengths in span):")
        print_price("record", total, args.win_s)
        if args.budget_hours and args.win_s > 0 and total > 0:
            qq = quantiles_windows(total)
            ok = qq["p80"] / args.win_s <= args.budget_hours * 3600.0
            print(f"  80% budget {args.budget_hours:g} h: "
                  f"{'FITS' if ok else 'DOES NOT FIT'}")

    if (args.merit is None and not gaps_arg and
            args.top is None and not args.any_record):
        ap.error("give one of --merit, --gap, --top, --any-record")


if __name__ == "__main__":
    sys.exit(main())
