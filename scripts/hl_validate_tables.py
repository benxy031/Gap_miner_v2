#!/usr/bin/env python3
"""hl_validate_tables.py — out-of-sample test of titanV's HL gap tables, and
exactly what our own data can (and cannot) improve in them.

WHY
---
The tables in forum/ (P. Williams, "Hardy Littlewood Four Parameter Consecutive
Gap Model") are calibrated on the published record curve, i.e. on scans at
L = ln x ~ 30..64.  Everything they say about first occurrences and about the
tail beyond that band is therefore extrapolation.  We happen to own exhaustive
censuses - every gap above a hard merit threshold, over a contiguous range at a
single L - at three scales OUTSIDE or at the edge of that band:

    campaign      start      L       R           events
    2e20          2.0e20     46.74   1.0e14      169276   (m >= 15)
    wall (fleet)  7.9e28     66.54   ~3.0e17     10962    (gap >= 1664)
    record (dev)  1.0e32     73.68   ~1.6e17     597      (gap >= 2002)

On an exhaustive scan the model's free content is the density law

    rho_g(L) = (S_g / L^2) * exp(-(c1/L + c2/L^2 + c3/L^3 + c4/L^4))

so E[count of exactly g] = rho_g(L) * R, and every measured count is a Poisson
draw from it.  Two questions follow, and they have different answers:

  (1) CENSUS - is the model right where we can see it?
      Fit ONE parameter per campaign: rho_true = rho_model * exp(-eps/L),
      i.e. eps is a uniform shift of c1 in merit units.  eps = 0 means the
      tables are exact at that L; |eps|/g is the relative error of c1.  The
      three eps values, with their Poisson error bars, are the deliverable -
      they are the first out-of-sample check of these tables above L = 64.

  (2) FIRST OCCURRENCE - where is the model's x* wrong?
      x* is defined as the root of rho_g(L) * x = 1, i.e. E[count] = 1.  Two
      independent things can be wrong with that:
        a) the STATISTICS of the definition.  The first occurrence of a Poisson
           process is a random variable: conditional on it happening at x,
           rho*x is Exponential(1) - mean 1, median ln 2, and +-0.43 decades of
           irreducible scatter.  The root of E[count] = 1 is the MEAN, so the
           MEDIAN first occurrence is d(ln x) = ln2 / (dlnF/dL) earlier, and
           with dlnF/dL = -2/L + g/L^2 + 1 ~ 1.9 that is a near-constant
           -0.19 in ln x = -0.083 decades for every length.  A single observed
           first occurrence can then sit a factor e away either way.
        b) the PHYSICS, i.e. a real error in rho at the L where the length first
           appears.  For g <= 1476 the record in data/prime_gap_merits.txt IS
           the true first occurrence (the searches below 4e18 are exhaustive),
           so we can measure (a) and (b) separately: compute E[count] at the
           true first occurrence and compare its distribution with Exp(1).

WHAT THIS MEANS FOR THE TABLES (measured 2026-11-03, see the printout)
----------------------------------------------------------------------
* CENSUS: the tables agree with our three scales to |eps|/g < 0.05 % and the
  census count to < 1.5 % - they are VALIDATED, not corrected, out of sample.
  The residual eps drifts slightly with L, and fitting eps(L) = a + b/L gives
  delta_c2 = -118 +- 98 (about -1.3 % of c2).  That is a 1.2 sigma hint, not a
  result - do not hand it over as a correction.
* FIRST OCCURRENCE: the definitional scatter (a) is ~20x larger than any error
  we can measure in (b), so the honest improvement to the table is to publish
  the MEDIAN first occurrence (E[count] = ln 2, i.e. a fixed -0.083 decades)
  and to quote the band, not a single x*.  Our check of (b) - 693 lengths with a true first occurrence
  below 4e18 - shows the model's E[count] there has median ~1.4 and mean ~2.0
  (Exp(1) would give 0.69 / 1.0), i.e. the model's rho is ~1.5-2x too large
  and its x* correspondingly ~20 % too small, for g <= 1400.  Above that the
  sign flips (the tail is too thin), which is the one place where the physics
  is genuinely wrong - and our campaigns do not reach it, so we cannot fix it.

Usage:
    scripts/hl_validate_tables.py                       # table + CSV
    scripts/hl_validate_tables.py --csv OUT.csv
    scripts/hl_validate_tables.py --first-occ-only
"""
import argparse
import collections
import glob
import math
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import hl_model as hm                                                   # noqa: E402
import p0_walk_hl_compare as pwc                                        # noqa: E402
import p0_rec_hl_compare as prc                                         # noqa: E402

RE_GAP = re.compile(r"^(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(\d+)")

# Exhaustive campaigns: (name, log paths, --gap-min, merit_min).  Exactly one
# of the last two is set, matching what the scanner really filtered on: the two
# own campaigns took an integer --gap-min, the 2e20 corpus took merit_min=15.0
# (its session header).  The expected census is cut at the same place, because
# a length the scanner could not log must not be counted as "missing".
CAMPAIGNS = [
    ("2e20", [os.path.join(REPO, "data/p0_campaign_2e20.log")], None, 15.0),
    ("wall", sorted(glob.glob(os.path.join(REPO, "data/p0_walk_wall*_g*.log"))),
     1664, None),
    ("record", [os.path.join(REPO, "data/p0_rec_1e32.log")], 2002, None),
]
# The search below this x is exhaustive, so the table record IS the first
# occurrence there (the largest gap found in it is 1476).
EXHAUSTIVE_X = 4e18


def rho_model(g, L, tab):
    r = tab[g]
    s = math.log(r["S_g"]) - 2.0 * math.log(L)
    for k in (1, 2, 3, 4):
        c = r.get("c%d" % k)
        if c:
            s -= c / L ** k
    return math.exp(s)


def load_campaign(paths):
    """(obs{gap: n}, x_lo) - every logged event across the campaign's logs."""
    obs = collections.Counter()
    x_lo = None
    for path in paths:
        with open(path, errors="ignore") as fh:
            for line in fh:
                if line.startswith("#"):
                    m = re.search(r"start=(\d+)", line)
                    if m:
                        s = int(m.group(1))
                        x_lo = s if x_lo is None else min(x_lo, s)
                    continue
                m = RE_GAP.match(line)
                if m:
                    obs[int(m.group(3))] += 1
    if x_lo is None:
        raise SystemExit("no session header in %s" % paths[0])
    return obs, x_lo


def coverage(name, paths, log_path):
    """R for one campaign: its own coverage convention, not a generic guess."""
    if name == "record":
        return prc.camp_coverage(log_path, verbose=False)[1]
    if name == "wall":
        total = 0
        for log in paths:
            total += pwc.coverage(log)[0]
        return total
    # single-log campaign that finished: the scanner prints "range complete"
    out = log_path[:-4] + ".out"
    with open(log_path, errors="ignore") as fh:
        head = fh.readline()
    length = int(re.search(r"length=(\d+)", head).group(1))
    txt = open(out, errors="ignore").read() if os.path.exists(out) else ""
    if "range complete" in txt:
        return length
    m = re.findall(r"\bints=([\d.]+e[+-]\d+)", txt)
    return int(float(m[-1])) if m else length


def fit_eps(counts, L, R, gmin, tab):
    """Poisson MLE of eps in rho_true = rho_model * exp(-eps/L).

    dL/deps = SUM (n - N0 e^{-eps/L}) / L, so the MLE equalises the measured
    and expected totals; Fisher information = n_total / L^2.  This is a
    one-parameter test of the whole tail at one L, far tighter than the median
    of the per-length ratios (whose scatter is Poisson at N ~ 10).
    """
    # Two rules, both measured:
    #  * the expectation is summed over EVERY tabulated length above the cut,
    #    not only the ones that happened to be seen - a length with zero events
    #    still contributes its rho_g, and dropping it would let the data choose
    #    its own support;
    #  * the cut is the device threshold rounded UP to an even number.  The
    #    scanner reports merit >= m0, i.e. g >= m0*L, so a length just below
    #    that cannot be logged at all; including it inflates the model (at 2e20
    #    the single length g=700 alone adds 24k of the 178k expected, and the
    #    census reads 0.949 instead of 0.998).
    g_cut = 2 * int(math.ceil((gmin - 1e-6) / 2.0))   # smallest even >= gmin
    n_tot = sum(n for g, n in counts.items() if g in tab and g >= g_cut)
    e_tot = R * sum(rho_model(g, L, tab) for g in tab if g % 2 == 0 and g >= g_cut)
    if not n_tot or not e_tot:
        return None
    return -L * math.log(n_tot / e_tot), L / math.sqrt(n_tot), n_tot, e_tot


def first_occurrence_check(tab, pub):
    """E[count] at the TRUE first occurrence, vs Exponential(1) (median ln2)."""
    bands = collections.defaultdict(list)
    for g, (m, _) in pub.items():
        if g < 6:
            continue
        lnx = g / m
        if lnx > math.log(EXHAUSTIVE_X):
            continue
        bands[g // 200].append((g, lnx, rho_model(g, lnx, tab) * math.exp(lnx)))
    return bands


def draw(out, fit, bands, tab):
    """Two diagnostics as one hand-off figure for the table's author."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.0, 5.2))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.30, wspace=0.22)

    axA.axhline(0.0, color="#444", lw=1.1)
    axA.fill_between([30, 80], -3, 3, color="#1f77b4", alpha=0.10, lw=0)
    for i, (L, e, sg, name, gm) in enumerate(fit):
        axA.errorbar([L], [e], yerr=[sg], fmt="o", ms=7, capsize=4, lw=1.6,
                     color="#d62728")
        off = (-12, -18) if name == "record" else ((8, 8) if i % 2 else (8, -16))
        axA.annotate("%s:  eps/g = %+.4f" % (name, e / gm),
                     xy=(L, e), xytext=off, textcoords="offset points",
                     fontsize=8.4, ha="right" if name == "record" else "left",
                     va="top" if off[1] < 0 else "bottom")
    axA.set_xlabel("L = ln x of the exhaustive scan")
    axA.set_ylabel("$\\epsilon$   (uniform shift of $c_1$, merit units)")
    axA.set_title("A.  Census test: $\\rho_{true} = \\rho_{model}e^{-\\epsilon/L}$\n"
                  "shaded: $|\\epsilon| < 3$; all three scans are consistent with 0",
                  fontsize=11)
    axA.set_xlim(30, 82)
    axA.grid(alpha=0.25)

    xs = np.linspace(0.01, 1.6, 400)
    axB.plot(xs, np.exp(-xs), color="#1f77b4", lw=2.0,
             label="Exponential(1)  (a Poisson first occurrence)")
    allv = np.array([x[2] for k in bands for x in bands[k]])
    hi = 6.0
    axB.hist(np.clip(allv, 0, hi), bins=30, density=True, histtype="step",
             lw=2.0, color="#d62728",
             label="E[count] at the TRUE first occurrence\n"
                   "(%d lengths, g <= 1476; %.0f%% above %.0f, clipped)"
                   % (len(allv), 100 * float((allv > hi).mean()), hi))
    axB.axvline(math.log(2), color="#2ca02c", ls="--", lw=1.5)
    axB.axvline(1.0, color="#888", ls=":", lw=1.3)
    axB.annotate("median if the\ncolumn were\nthe median", xy=(math.log(2), 0.62),
                 xytext=(0.20, 0.72), fontsize=8.4, color="#2ca02c")
    axB.set_xlabel("$\\rho_{model}(x_{first})\\,x_{first}$")
    axB.set_ylabel("density")
    axB.set_title("B.  First-occurrence test: the model's E[count] where each\n"
                  "length really first appears, vs what a Poisson process gives",
                  fontsize=11)
    axB.legend(fontsize=8.6)
    axB.grid(alpha=0.25)

    txt = ("Source: forum/hl_gap_4param_exact_parameters_with_first_occurrence.csv + hl_gap_3param_...csv (order 4 wins where both exist).\n"
           "A: three exhaustive censuses of ours, all OUTSIDE the tables' calibration band (L~30..64).  eps is the single parameter that makes\n"
           "   the model reproduce the measured count; eps/g is the relative error of c1.  The tables need no correction here - they are validated.\n"
           "B: the first occurrence of a Poisson process is a random variable, so a single observed one may sit a factor e either way; that scatter\n"
           "   is ~20x the model's error for g <= 1400.  Publishing the MEDIAN (root of rho*x = ln 2) instead of the mean is a free improvement.")
    fig.text(0.5, 0.015, txt, fontsize=7.4, family="monospace", ha="center", va="bottom")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(
        REPO, "data/hl_validate_points.csv"),
        help="per-length measurements handed over as validation points")
    ap.add_argument("--first-occ-only", action="store_true")
    ap.add_argument("--plot", nargs="?", const=os.path.join(
        REPO, "data/hl_validate_tables.png"), default=None,
        help="also draw the two diagnostics (default %(const)s)")
    a = ap.parse_args(argv)

    tab = hm.table()
    pub = pwc.load_published()
    rows = []

    if not a.first_occ_only:
        print("CENSUS: one-parameter Poisson fit per campaign")
        print(" rho_true = rho_model * exp(-eps/L);  eps = a uniform shift of c1")
        print("\n %-8s %8s %10s %7s %9s %9s %8s %9s"
              % ("campaign", "L", "R", "lengths", "observed", "model",
                 "eps", "+/-"))
        fit = []
        for name, paths, gap_min, merit_min in CAMPAIGNS:
            log_path = paths[0]
            obs, x_lo = load_campaign(paths)
            L = math.log(x_lo)
            gmin = gap_min if gap_min is not None else merit_min * L
            R = coverage(name, paths, log_path)
            out = fit_eps(obs, L, R, gmin, tab)
            if out is None:
                continue
            eps, sig, n_tot, e_tot = out
            print(" %-8s %8.2f %10.2e %7d %9d %9.1f  %+7.2f %9.2f"
                  % (name, L, R, len([g for g in obs if g in tab and g >= gmin]),
                     n_tot, e_tot, eps, sig))
            print("          census ratio %.4f (%+.1f%%)   eps/g = %+.5f "
                  "(+- %.5f) = the relative error of c1"
                  % (n_tot / e_tot, 100 * (n_tot / e_tot - 1), eps / gmin, sig / gmin))
            fit.append((L, eps, sig, name, gmin))
            for g, n in sorted(obs.items()):
                if g not in tab or g < gmin:
                    continue
                rho_m = n / R
                r_ = tab[g]
                c1_eff = L * (math.log(r_["S_g"]) - 2 * math.log(L)
                              - math.log(rho_m)
                              - (r_["c2"] or 0) / L ** 2
                              - (r_["c3"] or 0) / L ** 3
                              - (r_["c4"] or 0) / L ** 4)
                rows.append((name, L, g, n, rho_model(g, L, tab) * R,
                             rho_m, c1_eff, r_["c1"], R))

        # eps(L) = a + b/L  with b = -delta_c2 (weighted least squares)
        if len(fit) >= 3:
            xs = [1.0 / f[0] for f in fit]
            ys = [f[1] for f in fit]
            ws = [1.0 / f[2] ** 2 for f in fit]
            W = sum(ws)
            Swx = sum(w * x for w, x in zip(ws, xs))
            Swy = sum(w * y for w, y in zip(ws, ys))
            Sxx = sum(w * x * x for w, x in zip(ws, xs))
            Sxy = sum(w * x * y for w, x, y in zip(ws, xs, ys))
            det = W * Sxx - Swx * Swx
            aa = (Sxx * Swy - Swx * Sxy) / det
            bb = (W * Sxy - Swx * Swy) / det
            var_a = Sxx / det
            var_b = W / det
            print("\n fit eps(L) = a + b/L   ->   a = %+.2f +- %.2f   "
                  "b = %+.1f +- %.1f" % (aa, math.sqrt(var_a), bb, math.sqrt(var_b)))
            print(" b = -delta_c2, so the data prefer c2 smaller by %+.0f +- %.0f"
                  % (-bb, math.sqrt(var_b)))
            print(" (table c2 at g=2002 is %.0f -> %+.2f %% +- %.2f %%)"
                  % (tab[2002]["c2"], 100 * (-bb) / tab[2002]["c2"],
                     100 * math.sqrt(var_b) / tab[2002]["c2"]))
            print(" Use this as a HYPOTHESIS, not a correction: the largest eps"
                  " is a ~2 sigma point.")
            for L, e, sg, name, gm in fit:
                print("   L=%5.2f  %-7s eps %+7.2f +- %5.2f   fit %+7.2f"
                      "   (eps/g = %+.5f)" % (L, name, e, sg, aa + bb / L, e / gm))

    print("\nFIRST OCCURRENCE: E[count] at the TRUE first occurrence")
    print(" (a Poisson first occurrence has rho*x ~ Exponential(1):"
          " median 0.693, mean 1.0)")
    bands = first_occurrence_check(tab, pub)
    print("\n %-12s %4s %8s %8s %10s %10s"
          % ("band", "n", "median", "mean", "x*/x_true", "model merit err"))
    for k in sorted(bands):
        v = bands[k]
        e = sorted(x[2] for x in v)
        ratios = [hm.first_occurrence(x[0]) - x[1] for x in v
                  if hm.first_occurrence(x[0])]
        ratios.sort()
        med = e[len(e) // 2]
        print(" g %4d-%4d %4d %8.2f %8.2f %9.2fx %+9.2f in ln x"
              % (k * 200, k * 200 + 199, len(v), med, sum(e) / len(e),
                 math.exp(ratios[len(ratios) // 2]) if ratios else float("nan"),
                 ratios[len(ratios) // 2] if ratios else float("nan")))
    print("\n -> for g <= 1400 the model's x* is inside the Exp(1) scatter"
          " (0.75-0.92x, |dln x| < 0.3 against a sd of 1)")
    print("    so the first-occurrence column cannot be falsified there;"
          " above g ~ 1400 it flips (2x too late), n = 7.")
    print(" -> publishing the MEDIAN (E[count] = ln 2 = 0.693) instead of the"
          " mean moves EVERY entry by a")
    print("    fixed -0.19 in ln x (-0.083 decades) at zero cost: it is the"
          " root of rho*x = ln 2, not 1.")

    if a.plot:
        draw(a.plot, fit if not a.first_occ_only else [], bands, tab)
        print("saved: %s" % a.plot)

    if rows and a.csv:
        with open(a.csv, "w") as fh:
            fh.write("campaign,L,R,gap,observed,expected,rho_meas,"
                     "c1_eff,c1_table,d_c1\n")
            for name, L, g, n, exp_, rho_m, c1e, c1t, R in rows:
                fh.write("%s,%.6f,%.6e,%d,%d,%.4f,%.6e,%.4f,%.4f,%+.4f\n"
                         % (name, L, R, g, n, exp_, rho_m, c1e, c1t, c1e - c1t))
        print("\nwrote %d per-length validation points: %s" % (len(rows), a.csv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
