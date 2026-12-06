#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""chain_daily_series.py — regenerate the site's blockchain charts from the chain.

The Gapcoin site renders one difficulty chart and one hash-rate chart per year as
Jekyll collection items with an inline `csvdata:` of `date,value` pairs, one
sample per day. The upstream 2014-2021 items were scraped from a live node at
midnight; this tool rebuilds the same series from `gapchain.sqlite3`, so the
charts can be kept current without a node.

The sampling convention is what makes the new items comparable with the old
ones: **the first block at or after 00:00:00 UTC** of each day. A block's stored
difficulty is the difficulty in force when it was mined, so that block reports
the difficulty at midnight. Checked against the upstream 2021 difficulty item,
the agreement over its 74 days is a mean difference of -0.007 merit and a median
absolute difference of 0.011, which is the convention's own noise.

Days with no block at all produce no sample rather than a carried-forward value:
a hole in the chain should look like a hole in the chart.

Usage:
    scripts/chain_daily_series.py --from-year 2021 --to-year 2026 --out DIR
    scripts/chain_daily_series.py --year 2026 --kind hash --out DIR
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sqlite3
import sys
from statistics import median

DEF_DB = "gapchain.sqlite3"

# front-matter block, kept byte-compatible with the items already in the site
TEMPLATE = """---
layout: {layout}
title: "{title}"
description: "{description}"
author: Dejan Benko
category: blockchain
tags: graph
year: {year}
xscale: scaleTime
yscale: {yscale}
startdate: {startdate}
enddate: {enddate}
csvdata: "{csvdata}"
---

{{% include {layout}.html %}}
"""

KINDS = {
    "diff": {
        "collection": "_diffgraphs",
        "layout": "diffgraph",
        "column": "difficulty",
        "agg": "first",
        "yscale": "scaleLinear",
        "title": "Difficulty for {year}",
        "desc": ("Difficulty at 00:00 UTC each day of {span}. Rebuilt from the "
                 "complete chain table, one sample per day; a day with no block "
                 "has no sample."),
        "fmt": "{:.2f}",
    },
    "hash": {
        "collection": "_hashgraphs",
        "layout": "hashgraph",
        "column": "primesps",
        "agg": "median",
        "yscale": "scaleLog",
        "title": "Hashrate for {year}",
        "desc": ("Network speed in primes per second for each day of {span}, as "
                 "the median over that day's blocks. Rebuilt from the complete "
                 "chain table; a day with no block has no sample. Note that "
                 "primesps counts the primes the network tests, which depends on "
                 "the shift a block commits to: a step between eras that mined "
                 "different shifts is not by itself a change in hash power."),
        "fmt": "{:.2f}",
    },
}


def open_db(path):
    if not os.path.exists(path):
        sys.exit(f"!! {path} not found")
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def daily_series(conn, column, agg, first, last):
    """date -> value for each day, aggregated per `agg`.

    `first` reports the day's first block, which is the difficulty in force at
    midnight. `median` reports the median over the day's blocks, which is the
    right estimator for a per-block rate: primesps is difficulty over solve
    time, so a single block can be 100x off (the first block after an outage
    carries the whole outage in its solve time). Checked against the upstream
    2021 hash item, the daily median and the single midnight sample both land
    at 0.998 of it over its 74 overlapping days, so the median measures the
    same quantity with less noise.
    """
    rows = conn.execute(
        f"select date, {column} from gapchain "
        f"where date >= ? and date <= ? and {column} is not null "
        f"order by height asc",
        (first.isoformat(), last.isoformat()),
    ).fetchall()
    out, buckets = [], {}
    for date, value in rows:                # already in height order
        if date not in buckets:
            buckets[date] = []
            out.append(date)
        buckets[date].append(value)
    if agg == "first":
        return [(d, buckets[d][0]) for d in out]
    return [(d, median(buckets[d])) for d in out]


def year_span(conn, year, upto=None):
    """The chart's x-range: the whole calendar year, clipped at --upto.

    Not the range the chain happens to cover. The 2025/2026 boundary is a real
    9-day stop (heights 2387756 -> 2387757, 2025-12-25 21:54 to 2026-01-04
    05:45), and clipping to "days that have a block" would hide it by ending
    the 2025 chart on the 25th and starting 2026 on the 4th. A hole in the
    chain has to stay a hole in the chart.
    """
    lo = dt.date(year, 1, 1)
    hi = dt.date(year, 12, 31)
    if upto and hi > upto:
        hi = upto
    row = conn.execute(
        "select count(*) from gapchain where date >= ? and date <= ?",
        (lo.isoformat(), hi.isoformat()),
    ).fetchone()
    if not row or not row[0]:
        return None, None
    return lo, hi


def render(kind, year, series, first, last, missing, title_suffix=""):
    spec = KINDS[kind]
    span = f"{first.isoformat()} to {last.isoformat()}"
    csvdata = "\\n".join(f"{d},{spec['fmt'].format(v)}" for d, v in series)
    desc = spec["desc"].format(span=span, year=year)
    if missing:
        desc += (f" {missing} day(s) of this range carry no block at all.")
    desc = desc.replace('"', "'")          # the value is a double-quoted YAML string
    return TEMPLATE.format(
        layout=spec["layout"],
        title=spec["title"].format(year=year) + title_suffix,
        description=desc, year=year, yscale=spec["yscale"],
        startdate=first.isoformat(),
        enddate=last.isoformat(), csvdata=csvdata)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=DEF_DB)
    p.add_argument("--from-year", type=int, default=None)
    p.add_argument("--to-year", type=int, default=None)
    p.add_argument("--year", type=int, default=None, help="a single year")
    p.add_argument("--kind", choices=["diff", "hash", "both"], default="both")
    p.add_argument("--out", required=True,
                   help="the site root (items go to _diffgraphs/ and _hashgraphs/)")
    p.add_argument("--upto", default=None,
                   help="stop at this date (YYYY-MM-DD), e.g. today for a "
                        "partial final year")
    p.add_argument("--filename-suffix", default="",
                   help="append to the item filename, e.g. '-full' for a "
                        "second chart of a year that already has one")
    p.add_argument("--title-suffix", default="",
                   help="append to the chart title, e.g. ' (full year)'")
    p.add_argument("--dry-run", action="store_true",
                   help="print what would be written, write nothing")
    args = p.parse_args(argv)

    if args.year:
        years = [args.year]
    elif args.from_year and args.to_year:
        years = list(range(args.from_year, args.to_year + 1))
    else:
        p.error("give --year, or --from-year and --to-year")

    upto = dt.date.fromisoformat(args.upto) if args.upto else None
    conn = open_db(args.db)
    kinds = ["diff", "hash"] if args.kind == "both" else [args.kind]
    written = 0

    for year in years:
        first, last = year_span(conn, year, upto)
        if first is None:
            print(f"!! {year}: no blocks in the chain", file=sys.stderr)
            continue
        for kind in kinds:
            spec = KINDS[kind]
            series = daily_series(conn, spec["column"], spec["agg"], first, last)
            span_days = (last - first).days + 1
            missing = span_days - len(series)
            text = render(kind, year, series, first, last, missing,
                          args.title_suffix)
            outdir = os.path.join(args.out, spec["collection"])
            path = os.path.join(outdir,
                                f"gapcoin{year}{args.filename_suffix}.md")
            note = (f"{len(series):4d} samples, {missing:3d} day(s) without a "
                    f"block, {len(text):6d} B")
            if args.dry_run:
                print(f"  would write {path:52s} {note}")
                continue
            os.makedirs(outdir, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
            written += 1
            print(f"  wrote {path:52s} {note}")

    print(f"{written} file(s) written" if not args.dry_run
          else "dry run: nothing written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
