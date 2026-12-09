#!/usr/bin/env python3
"""Periodic status for scripts/psp_hunt.py pairs sweeps.

Reads the SQLite checkpoint (meta/progress/results) of one or more databases and
appends one line per sweep: fraction of the p range done, confirmed and retained
counts, the largest retained gap, and an ETA from the observed rate.

Usage:
  scripts/watch_psp_sweep.py --db data/psp_A.sqlite3 --db data/psp_B.sqlite3
  scripts/watch_psp_sweep.py --db data/psp_A.sqlite3 --interval 600 --log data/psp_status.log

Defaults: --interval 600 s, --log data/psp_status.log, output also on stdout.
With --once it prints one report and exits.
"""
import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime, timedelta


def read_state(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        cfg = json.loads(db.execute("select value from meta where key='config'").fetchone()[0])
        cur, stats, complete = db.execute(
            "select cursor, stats, complete from progress where id=1"
        ).fetchone()
        cur, stats = json.loads(cur), json.loads(stats)
        gaps = [int(g) for (g,) in db.execute("select gap from results where gap is not null")]
    finally:
        db.close()
    return cfg, cur, stats, complete, gaps


def q_remaining(cfg, p, done):
    """q-tests left from p to p_end.

    The count falls as 1/p, not 1/(p log p): the progressions for a fixed p are
    spaced order_p(2) apart, so the survivors in [start,end) number ~ I/(p*order)
    and the order averages ~p/log p, leaving q ~ C*I/p.  C is fitted from this
    DB's own counters, so the estimate needs no external constant.
    """
    p0 = cfg["p_start"]
    pend = min(cfg["p_end"], int((cfg["end"] - 1) ** 0.5) + 1)
    if p <= p0 or done <= 0:
        return 0.0
    c = done / ((cfg["end"] - cfg["start"]) * (1.0 / p0 - 1.0 / p))
    return max(0.0, c * (cfg["end"] - cfg["start"]) * (1.0 / p - 1.0 / pend))


def primes_between(lo, hi):
    """pi(hi) - pi(lo), from the logarithmic integral (good to ~1e-3 here)."""
    import mpmath
    return float(mpmath.li(hi) - mpmath.li(lo))


def coverage(paths):
    """Union of the p ranges each DB has actually finished, and any holes.

    The config p_end is what a search was *allowed* to reach; the DB only covers
    up to its saved cursor, and only up to min(p_end, isqrt(end-1)+1).
    """
    segs = []
    for path in paths:
        try:
            cfg, cur, stats, complete, _ = read_state(path)
        except Exception:
            continue
        pend = min(cfg["p_end"], int((cfg["end"] - 1) ** 0.5) + 1)
        segs.append([cfg["p_start"], pend, cur["p"], bool(complete)])
    segs.sort()

    # a finished DB covers to p_end; an unfinished one only to its cursor
    merged = []
    for start, pend, p, done in segs:
        reach = pend if done else min(p, pend)
        if reach <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], reach)
        else:
            merged.append([start, reach])
    holes = []
    for i in range(len(merged) - 1):
        if merged[i][1] < merged[i + 1][0]:
            holes.append((merged[i][1], merged[i + 1][0]))
    return merged, holes


def report(path):
    cfg, cur, stats, complete, gaps = read_state(path)
    p0, p1, p = cfg["p_start"], cfg["p_end"], cur["p"]
    frac = (p - p0) / (p1 - p0) if p1 > p0 else 1.0
    conf = stats.get("confirmed", 0)
    kept = len(gaps)
    maxgap = max(gaps) if gaps else 0
    over600 = sum(1 for g in gaps if g >= 600)
    tag = path.rsplit("/", 1)[-1]
    eta = ""
    if complete:
        eta = "  DONE"
    else:
        # time per unit of p advance, from the process start is not stored, so
        # the caller supplies wall time since the first sample via the log.
        eta = ""
    return (
        f"{tag:34s} p={p:>13,} {frac*100:5.2f}%  confirmed={conf:>11,}  "
        f"retained={kept:>6,}  >=600:{over600:>4,}  maxgap={maxgap:>5}  q={stats.get('q_tested',0):.2e}{eta}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", action="append", required=True, help="psp_hunt SQLite file (repeatable)")
    ap.add_argument("--interval", type=float, default=600.0, help="seconds between reports")
    ap.add_argument("--log", default="data/psp_status.log")
    ap.add_argument("--once", action="store_true")
    ap.add_argument(
        "--coverage",
        action="store_true",
        help="print the union of finished p ranges and any holes, then exit",
    )
    a = ap.parse_args()

    if a.coverage:
        merged, holes = coverage(a.db)
        for lo, hi in merged:
            print(f"  covered [{lo:>14,} , {hi:>14,})")
        if holes:
            for lo, hi in holes:
                print(f"  HOLE    [{lo:>14,} , {hi:>14,})  ({hi - lo:,} wide)")
        else:
            print("  no holes")
        return 0 if not holes else 1

    prev = {}

    def eta_seconds(cfg, stats, cur, dq, dp, dt):
        """Seconds left, whichever of the two limits binds.

        q-tests fall as 1/p, so they dominate at small p; the per-prime order
        computation is linear in the number of primes, so it dominates at large
        p.  Both are extrapolated from this sample.
        """
        import mpmath
        pend = min(cfg["p_end"], int((cfg["end"] - 1) ** 0.5) + 1)
        p = cur["p"]
        eta_q = 0.0
        if dq > 0:
            eta_q = q_remaining(cfg, p, stats.get("q_tested", 0)) / (dq / dt)
        eta_p = 0.0
        if dp > 0:
            primes_left = float(mpmath.li(pend) - mpmath.li(p))
            primes_rate = dp / dt * float(mpmath.li(pend) - mpmath.li(p)) / (pend - p)
            if primes_rate > 0:
                eta_p = primes_left / primes_rate
        return max(eta_q, eta_p)

    while True:
        stamp = datetime.now().strftime("%H:%M:%S")
        lines = []
        for path in a.db:
            try:
                line = report(path)
            except Exception as exc:  # a DB may not exist yet
                lines.append(f"[{stamp}] {path:34s} ERROR {exc}")
                continue
            cfg, cur, stats, complete, gaps = read_state(path)
            if path in prev and not complete:
                t0, q0, p0v = prev[path]
                dt = time.time() - t0
                dq = stats.get("q_tested", 0) - q0
                dp = cur["p"] - p0v
                if dt > 0:
                    eta = eta_seconds(cfg, stats, cur, dq, dp, dt)
                    if eta > 0:
                        line += f"  eta~{timedelta(seconds=eta)}"
            prev[path] = (time.time(), stats.get("q_tested", 0), cur["p"])
            lines.append(f"[{stamp}] {line}")
        text = "\n".join(lines)
        print(text, flush=True)
        with open(a.log, "a") as fh:
            fh.write(text + "\n")
        if a.once:
            return 0
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
