#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fleet_runs_compare.py — compare miner record logs against the HL 4-parameter law.

`records_report.py` reads ONE record log and prints its own tail against the
Hardy–Littlewood natural reference.  This tool does the same comparison across
several runs at once, grouped by CRT shift, so the question "which cover shape
produces the fattest merit tail?" gets an answer with error bars instead of one
run's anecdote.

The reference is `scripts/hl_natural.py`, i.e. the HL expansion

    E(L, m) = c1(g)/L + c2(g)/L^2 + c3(g)/L^3 + c4(g)/L^4,   g = m*L

with c1, c2 exact from the distributed coefficient database up to g = 90090,
c3 a power law fitted to its sampled rows and c4 a power law fitted to the
forum tables.  Those four coefficients are the "4 parameters"; the natural
survival is S_nat(m) = exp(-(E(L,m) - E(L,m0))).

Everything is CONDITIONAL on each file's logged template target m0 (the
censoring boundary), because the miner only reports candidates above the
network difficulty and that difficulty drifts.  A ratio above 1 means the run
found more deep candidates than an ideal HL sieve of the same size would; it is
descriptive, not proof of cover gain (the log has no denominator for all
eligible work).

Usage:
    scripts/fleet_runs_compare.py data/fleet_miner_logs
    scripts/fleet_runs_compare.py data/fleet_miner_logs --out cmp.png --min-n 300
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import records_report as rr
import hl_natural

SHIFT_COLOUR = {507: "#e69f00", 509: "#0072b2", 720: "#009e73", 738: "#cc0000",
                512: "#9467bd"}


def load_run(path):
    """Parse one record log into (candidates, anchor m0, mean L, file name)."""
    entries, _bad = rr.load_file(path)
    built, _repeats = rr.build_candidates(entries)
    cands = [c for c in built if c.merit is not None and c.shift is not None]
    if not cands:
        return None
    merits = [c.merit for c in cands]
    m0, _info = rr.tail_fit_anchor(cands, merits)
    return {
        "name": os.path.basename(path),
        "cands": cands,
        "merits": merits,
        "m0": m0,
        "L": rr.group_L(cands),
        "shift": max(set(c.shift for c in cands), key=lambda s: sum(1 for c in cands if c.shift == s)),
        "hours": (max(c.t for c in cands) - min(c.t for c in cands)) / 3600.0,
    }


def ratio_curve(run, nat, excess):
    """obs/nat ratio at thresholds m0 + excess, conditional on the run's anchor.

    The thresholds are expressed as an EXCESS above the run's own censoring
    boundary, not as absolute merits: two runs with different network
    difficulty normalise at different points, so an absolute grid would make a
    run with a higher anchor look deeper than it is.
    """
    merits = np.asarray(run["merits"])
    m0, L = run["m0"], run["L"]
    grid = m0 + np.asarray(excess, dtype=float)
    n_at = int((merits >= m0).sum())
    if n_at < 2:
        return None, None
    s_nat0 = nat.survival(L, m0, [m0])[0]
    s_nat = np.array(nat.survival(L, m0, grid))
    nat_exp = n_at * s_nat / s_nat0
    obs = np.array([(merits >= m).sum() for m in grid], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(nat_exp > 0, obs / nat_exp, np.nan)
    return obs, nat_exp, ratio


def median_best(k_grid, m0, sigma, L=None, nat=None):
    """Median (and 5/95%) of the maximum of k truncated-exponential draws."""
    k = np.asarray(k_grid, dtype=float)
    out = {}
    for q in (0.05, 0.5, 0.95):
        # P(max of k draws >= m) = q  =>  S(m) = 1 - q^(1/k)
        target = -np.log(-np.expm1(np.log(q) / k))
        if nat is None:
            out[q] = m0 + sigma * target
        else:
            e0 = nat.E(L, m0)
            out[q] = np.array([_solve_E(nat, L, e0 - math.log(p)) for p in target])
    return out


def _solve_E(nat, L, e_target, lo=10.0, hi=80.0):
    """Invert E(L, m) = e_target by bisection (E is increasing in m)."""
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if nat.E(L, mid) < e_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logdir", nargs="?", default="data/fleet_miner_logs")
    p.add_argument("--pattern", default="gapminer_records*",
                   help="glob inside logdir (default gapminer_records*)")
    p.add_argument("--min-n", type=int, default=300,
                   help="ignore files with fewer candidates (default 300)")
    p.add_argument("--best", default=None,
                   help="file name (or prefix) to use as 'the best run' panel")
    p.add_argument("--out", default="fleet_runs_compare.png")
    p.add_argument("--figsize", default="15.5,11",
                   help="plot canvas in inches, W,H (default 15.5,11; use "
                        "10,7.2 for a ~900 px web column, so the labels stay "
                        "legible after the image is scaled down)")
    p.add_argument("--dpi", type=int, default=115,
                   help="raster density (default 115)")
    args = p.parse_args(argv)

    nat = hl_natural.load()
    if nat is None or not getattr(nat, "ok", False):
        print("!! HL coefficient tables unavailable (forum/) — cannot compare",
              file=sys.stderr)
        return 2

    paths = sorted(glob.glob(os.path.join(args.logdir, args.pattern)))
    runs = [r for r in (load_run(x) for x in paths) if r]
    kept = [r for r in runs if len(r["cands"]) >= args.min_n]
    skipped = [r for r in runs if len(r["cands"]) < args.min_n]
    if not kept:
        print("no run with enough candidates", file=sys.stderr)
        return 1

    best = None
    if args.best:
        best = next((r for r in kept if r["name"].startswith(args.best)), None)
    if best is None:
        best = max(kept, key=lambda r: max(r["merits"]))

    excess = np.arange(0.0, 11.01, 0.25)

    # ── text table ──────────────────────────────────────────────────────────
    print(f"HL 4-parameter natural law: c1,c2 exact to g={nat.exact_max_g}, "
          f"c3 power law g={nat._c3_lo}..{nat._c3_hi}, c4 fitted")
    print(f"{'run':26s} {'shift':>5s} {'N':>6s} {'h':>7s} {'rate/h':>6s} "
          f"{'L':>7s} {'m0':>7s} {'max':>7s} {'sig_eff':>7s} {'sig_nat':>7s} "
          f"{'x@+5':>6s} {'x@+7':>6s}")
    rows = []
    for r in sorted(kept, key=lambda r: -max(r["merits"])):
        sig_eff, _ = rr.fit_sigma(list(r["merits"]), r["m0"])
        sig_nat = nat.sigma(r["L"], m=min(24.0, 0.5 * r["m0"]))
        _, nat_exp, ratio = ratio_curve(r, nat, excess)
        def at(d):
            i = int(np.argmin(np.abs(excess - d)))
            return ratio[i] if nat_exp[i] >= 5 else float("nan")
        rows.append((r, sig_eff, sig_nat, at(5.0), at(7.0)))
        print(f"{r['name']:26s} {r['shift']:5d} {len(r['cands']):6d} "
              f"{r['hours']:7.1f} {len(r['cands'])/max(r['hours'],1e-9):6.2f} "
              f"{r['L']:7.1f} {r['m0']:7.4f} {max(r['merits']):7.4f} "
              f"{sig_eff:7.3f} {sig_nat:7.3f} {at(5.0):6.2f} {at(7.0):6.2f}")
    if skipped:
        print("\nignored (--min-n %d): %s" % (
            args.min_n, ", ".join(f"{r['name']}({len(r['cands'])})" for r in skipped)))

    # ── pooled by shift ────────────────────────────────────────────────────
    groups = {}
    for r in kept:
        groups.setdefault(r["shift"], []).append(r)
    print(f"\n{'shift':>5s} {'files':>5s} {'N':>6s} {'sig_eff':>7s} {'sig_nat':>7s} "
          f"{'x@+5':>6s} {'x@+7':>6s} {'x@+9':>6s}")
    pooled = {}
    for sh in sorted(groups):
        rs = groups[sh]
        w = sum(len(r["cands"]) for r in rs)
        sig_eff = math.fsum(rr.fit_sigma(list(r["merits"]), r["m0"])[0] * len(r["cands"])
                            for r in rs) / w
        sig_nat = math.fsum(nat.sigma(r["L"], m=24.0) * len(r["cands"]) for r in rs) / w
        obs_t = np.zeros_like(excess, dtype=float)
        nat_t = np.zeros_like(excess, dtype=float)
        for r in rs:
            o, e, _ = ratio_curve(r, nat, excess)
            obs_t = obs_t + o
            nat_t = nat_t + e
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(nat_t >= 5, obs_t / nat_t, np.nan)
        pooled[sh] = (obs_t, nat_t, ratio, sig_eff, sig_nat, len(rs), w)
        def at(d):
            i = int(np.argmin(np.abs(excess - d)))
            return ratio[i]
        print(f"{sh:5d} {len(rs):5d} {w:6d} {sig_eff:7.3f} {sig_nat:7.3f} "
              f"{at(5.0):6.2f} {at(7.0):6.2f} {at(9.0):6.2f}")

    # ── figure ─────────────────────────────────────────────────────────────
    try:
        fw, fh = (float(v) for v in args.figsize.split(","))
    except (AttributeError, ValueError):
        fw, fh = 15.5, 11.0
    fig, ax = plt.subplots(2, 2, figsize=(fw, fh))

    # A: the best run's conditional survival against HL
    bm = np.asarray(best["merits"])
    grid = np.arange(best["m0"] - 1.0, max(bm) + 0.25, 0.25)
    n_at = int((bm >= best["m0"]).sum())
    s_nat = np.array(nat.survival(best["L"], best["m0"], grid))
    nat_abs = n_at * s_nat
    obs_abs = np.array([(bm >= m).sum() for m in grid], dtype=float)
    lo = np.array([rr._chi2_q(2 * o, 0.025) / 2 for o in obs_abs])
    hi = np.array([rr._chi2_q(2 * (o + 1), 0.975) / 2 for o in obs_abs])
    a = ax[0][0]
    a.errorbar(grid, obs_abs, yerr=[np.maximum(obs_abs - lo, 0), np.maximum(hi - obs_abs, 0)],
               fmt="o", ms=3.4, lw=1.1, color="#2255aa",
               label=f"{best['name']} (n={len(bm)}, shift {best['shift']})")
    a.plot(grid, nat_abs, ":", color="#d55", lw=2.2,
           label=f"HL 4-param, sigma_nat={nat.sigma(best['L'], m=24.0):.3f}")
    sig_eff, _ = rr.fit_sigma(list(bm), best["m0"])
    a.plot(grid, n_at * np.exp(-(grid - best["m0"]) / sig_eff), "--", color="#e07b00",
           lw=1.6, label=f"run's own fit, sigma_eff={sig_eff:.3f}")
    for m, tag in ((max(bm), f"{max(bm):.4f}"),
                   (28.9824, "28.9824 (stale)")):
        if m >= best["m0"]:
            a.annotate(tag, xy=(m, (bm >= m).sum()), xytext=(m - 5.2, (bm >= m).sum() * 3),
                       fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8, color="#555"))
    a.set_yscale("log")
    a.set_xlabel("merit")
    a.set_ylabel("candidates with merit >= m")
    a.set_title(f"A  the best run's tail vs the HL 4-parameter law\n"
                f"Poisson bars, conditional on m0 = {best['m0']:.4f}")
    a.legend(fontsize=8, loc="lower left")
    a.grid(alpha=.25)

    # B: obs/nat ratio per shift group
    b = ax[0][1]
    for sh, (o, e, ratio, *_rest) in sorted(pooled.items()):
        b.plot(excess, ratio, "-", lw=2.0, color=SHIFT_COLOUR.get(sh, None),
               label=f"shift {sh}  (x{ratio[int(np.argmin(abs(excess-5)))]:.2f} at m0+5)")
    b.axhline(1.0, color="#333", lw=1.2, ls="--", label="HL natural = 1")
    b.fill_between(excess, 0.8, 1.25, color="#999", alpha=.18)
    b.set_xlabel("merit above the run's own threshold  (m - m0)")
    b.set_ylabel("observed / HL-expected")
    b.set_title("B  how far above HL each cover shape sits\n"
                "pooled per shift, on an excess axis")
    b.set_ylim(0.5, 3.2)
    b.legend(fontsize=8, loc="upper left")
    b.grid(alpha=.25)

    # C: sigma bars
    c = ax[1][0]
    shs = sorted(pooled)
    xs = np.arange(len(shs))
    eff = [pooled[s][3] for s in shs]
    natv = [pooled[s][4] for s in shs]
    c.bar(xs, eff, 0.55, color=[SHIFT_COLOUR.get(s, "#777") for s in shs], alpha=.85)
    c.plot(xs, natv, "o--", color="#d55", lw=1.6, ms=6, label="HL natural sigma")
    for x, s in zip(xs, shs):
        c.text(x, eff[xs.tolist().index(x)] + 0.03, f"x{eff[xs.tolist().index(x)]/natv[xs.tolist().index(x)]:.2f}",
               ha="center", fontsize=9)
    c.set_xticks(xs)
    c.set_xticklabels([f"shift {s}\n(N={pooled[s][6]})" for s in shs])
    c.set_ylabel("tail scale sigma (merit units)")
    c.set_title("C  measured tail scale per cover shape\n"
                "higher sigma = more deep candidates per candidate")
    c.legend(fontsize=8)
    c.grid(alpha=.25, axis="y")

    # D: cumulative best vs expectation
    d = ax[1][1]
    t0 = min(c.t for c in best["cands"])
    ts = np.array([(c.t - t0) / 3600.0 for c in sorted(best["cands"], key=lambda c: c.t)])
    ms = np.array([c.merit for c in sorted(best["cands"], key=lambda c: c.t)])
    k = np.arange(1, len(ms) + 1)
    d.step(ts, np.maximum.accumulate(ms), where="post", color="#2255aa", lw=2.0,
           label=f"{best['name']} best-so-far")
    for sig, col, lab in ((sig_eff, "#e07b00", f"own sigma {sig_eff:.2f} median"),
                          (nat.sigma(best["L"], m=24.0), "#d55", "HL sigma median")):
        q = median_best(k, best["m0"], sig)
        d.plot(ts, q[0.5], "--", color=col, lw=1.5, label=lab)
        d.fill_between(ts, q[0.05], q[0.95], color=col, alpha=.10)
    d.set_xlabel("hours since first candidate")
    d.set_ylabel("merit of the best candidate so far")
    d.set_title("D  the record vs what the count predicts\n"
                "bands = 5..95% of the maximum of k draws")
    d.legend(fontsize=8, loc="lower right")
    d.grid(alpha=.25)

    fig.suptitle("fleet miner record logs vs Hardy–Littlewood 4-parameter reference", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96), w_pad=2.2, h_pad=2.2)
    fig.savefig(args.out, dpi=args.dpi)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
