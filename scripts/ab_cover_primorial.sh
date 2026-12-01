#!/usr/bin/env bash
# ab_cover_primorial.sh - does Seth Troisi's primorial residue pattern
# (base = m*P#/d, every covered prime carrying the SAME residue class) beat
# an optimized cover inside OUR gap-hunt walk?
#
# This is the decisive cheap test for "should gapminer grow a primorial
# (m*P#/d) hunt mode": the walker, the geometry, the deep sieve, the MR kernel
# and the anchor are held fixed, and the ONLY difference between arms is the
# residue column of the cover file.  If the primorial shape loses here, a
# separate mode cannot win, because that mode would run the same walk on the
# same hardware.  If it wins, the gain is attributable to the cover class
# alone and is worth a mode.
#
# Arms (all built from the reference cover's own prime set and gap_target, so
# shift / window / prime count / anchor stay identical):
#   ref        the reference cover as given (e.g. cover_max output)
#   prim       every covered prime carries the same class (p-1): the base is
#              0 mod p for every prime in the set, i.e. his m*P#/d shape with
#              d = 1 (the classic primorial centre)
#   prim_d210  the same with 3,5,7 dropped from the cover (his -d 210: the
#              small primes divide the divisor instead of covering)
#   prim_d2310 the same with 3,5,7,11 dropped (his -d 2310)
#   rand       random residues over the reference's prime set: the null arm.
#              If a primorial cover cannot beat this, the m*P#/d structure
#              contributes nothing beyond "some CRT cover"; if it beats the
#              null but not the optimized cover, its value is real but smaller
#              than what cover_max already extracts.
#
# Each arm is a fresh walk from k=0 for GAP_HUNT_KMAX windows (a whole number
# of walk batches), ABBA order, so every arm scans the same k range and the
# gap set is deterministic - only the wall time carries noise.
#
# Metric: verified gaps with merit >= M per second at the SAME
# --gap-hunt-min-merit M.  M is a work parameter, not a filter: it sets the
# jump2 chain stop distance, so arms are only comparable at equal M and each
# M needs its own arms.  Also reported: win/s and yield per 1000 windows.
# Error bars are Poisson on the deduplicated gap count, which overstates the
# true spatial variance of a quasi-random walk - read them as a floor.
#
# Usage:
#   scripts/ab_cover_primorial.sh data/crt/m23/shift450_p67_covermax_m30.txt
#   MERITS="12" WINDOWS=204800 scripts/ab_cover_primorial.sh <cover>
#
# Env: WINDOWS   windows per arm, multiple of the walk batch (default 20480)
#      MERITS    space-separated merit thresholds (default "12 16")
#      PASSES    passes, 2 = ABBA (default), 1 = single pass
#      DEV       CUDA device id (default 0)
#      OUT       work dir (default /tmp/ab_cover_primorial)
#      BIN       miner binary (default bin/gapminer)
#      VARIANTS  arms to run (default "ref rand prim prim_d210")
#      RAND_SEED seed of the rand arm (default 20261201)
#      RECORD=1  append the summary to data/ab_cover_primorial_results.txt
# Needs the GPU to itself; the walk is timing-sensitive.
set -uo pipefail

if [ "$#" -lt 1 ]; then
    echo "usage: $0 <reference-cover.txt>" >&2
    exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Absolutize: arms run from /tmp so no artifact lands in the repo.
REF="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
BIN=${BIN:-$ROOT/bin/gapminer}
WINDOWS=${WINDOWS:-102400}
MERITS=${MERITS:-"12 16"}
PASSES=${PASSES:-2}
DEV=${DEV:-0}
OUT=${OUT:-/tmp/ab_cover_primorial}
VARIANTS=${VARIANTS:-"ref rand prim prim_d210"}
RAND_SEED=${RAND_SEED:-20261201}   # fixed so re-runs compare the same null cover
BATCH=${GAP_HUNT_BATCH:-1024}   # compile-time walk batch (GAP_HUNT_BATCH_MAX)

log() { printf "[acp %s] " "$(date -u +%H:%M:%S)"; printf "$@"; echo; }
fdiv() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.3f", (b > 0 ? a/b : 0) }'; }

[ -x "$BIN" ] || { echo "missing binary: $BIN" >&2; exit 2; }
[ -f "$REF" ] || { echo "missing cover: $REF" >&2; exit 2; }
if [ $((WINDOWS % BATCH)) -ne 0 ]; then
    echo "WINDOWS=$WINDOWS is not a multiple of the walk batch $BATCH;" \
         "GAP_HUNT_KMAX stops on whole batches" >&2
    exit 2
fi
if ps -eo args | grep -E "bin/gapminer|phase0_scan" | grep -v grep >/dev/null; then
    log "WARNING: another gapminer/phase0 process is running; win/s will be noisy"
fi

COVDIR="$OUT/covers"
ARMDIR="$OUT/arms"
mkdir -p "$COVDIR" "$ARMDIR"
REF_NAME="$(basename "$REF" .txt)"

# --- primorial twins of the reference cover --------------------------------
# cover_variants mode 2 emits the first N primes with one shared class, so a
# twin is only comparable when the reference itself holds the first N primes:
# verify that rather than assume it, otherwise the A/B would be confounded by
# a different prime set.
prime_column() { awk 'NF==2 && $1 ~ /^[0-9]+$/ { print $1 }' "$1" | sort -n; }

exclude_for() {   # $1=variant -> comma separated primes dropped from the cover
    case "$1" in
        prim) echo "" ;;
        prim_d210) echo "3,5,7" ;;
        prim_d2310) echo "3,5,7,11" ;;
        *) echo "unsupported variant: $1" >&2; return 1 ;;
    esac
}

# Random-residue cover with the reference's own prime set = the null arm: same
# P, same window, same anchor magnitude, but no designed structure.  Seeded so
# a re-run compares the same covers.
build_rand_cover() {   # $1=output
    python3 - "$REF" "$RAND_SEED" "$1" <<'PY'
import random, re, sys
ref, seed, dst = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rows, hdr = [], {}
for ln in open(ref):
    m = re.match(r'^(\d+)\s+(\d+)\s*$', ln)
    if m:
        rows.append((int(m.group(1)), int(m.group(2))))
        continue
    m = re.match(r'^(n_primes|merit|shift|gap_target|n_candidates)\s+(\S+)', ln)
    if m:
        hdr[m.group(1)] = m.group(2)
rnd = random.Random(seed)
new = [(p, rnd.randrange(1, p) if p > 2 else r) for p, r in rows]


def count_candidates(pairs, gap_target):
    """Same convention as new_src/covering.c: t in [1, gap_target] survives
    iff (t - r) % p != 0 for every row; residue-0 rows mark nothing
    (crt_runtime.c skips them)."""
    cand = bytearray(b"\x01") * (gap_target + 1)
    cand[0] = 0
    for p, r in pairs:
        r %= p
        if r == 0:
            continue
        for t in range(r, gap_target + 1, p):
            cand[t] = 0
    return sum(cand)


gt = int(hdr["gap_target"])
out = ["# CRT sieve file generated by ab_cover_primorial.sh (random residues, seed %d)" % seed]
for k in ("n_primes", "merit", "shift", "gap_target"):
    if k in hdr:
        out.append("%s %s" % (k, hdr[k]))
out.append("n_candidates %d" % count_candidates(new, gt))
for p, r in new:
    out.append("%d %d" % (p, r))
open(dst, "w").write("\n".join(out) + "\n")
PY
}

build_cover() {   # $1=variant -> cover path (twin built on demand)
    local v="$1"
    if [ "$v" = ref ]; then echo "$REF"; return 0; fi
    local dst="$COVDIR/${REF_NAME}__${v}.txt"
    [ -f "$dst" ] && { echo "$dst"; return 0; }
    if [ "$v" = rand ]; then
        build_rand_cover "$dst" || return 1
        echo "$dst"
        return 0
    fi

    local excl n_primes shift merit want got
    excl=$(exclude_for "$v") || return 1
    n_primes=$(awk '$1=="n_primes"{print $2}' "$REF")
    shift=$(awk '$1=="shift"{print $2}' "$REF")
    merit=$(awk '$1=="merit"{print $2}' "$REF")
    python3 "$ROOT/tools/cover_variants.py" --primes "$n_primes" \
        --shift "$shift" --merit "$merit" ${excl:+--exclude "$excl"} \
        --out "$dst" >/dev/null || return 1

    want=$(prime_column "$REF" | awk -v e=",$excl," 'index(e, "," $1 ",") == 0')
    got=$(prime_column "$dst")
    if [ "$want" != "$got" ]; then
        echo "cover $REF is not the first $n_primes primes;" \
             "its $v twin would not be comparable" >&2
        rm -f "$dst"
        return 1
    fi
    echo "$dst"
}

# Survivors in [1, gap_target] with the evaluator's convention - computed here
# instead of read from n_candidates, which a transformed cover may leave stale.
count_candidates() {
    python3 - "$1" <<'PY'
import re, sys
rows, gt = [], 0
for ln in open(sys.argv[1]):
    m = re.match(r'^(\d+)\s+(\d+)\s*$', ln)
    if m:
        rows.append((int(m.group(1)), int(m.group(2)) % int(m.group(1))))
        continue
    m = re.match(r'^gap_target\s+(\d+)', ln)
    if m:
        gt = int(m.group(1))
cand = bytearray(b"\x01") * (gt + 1)
cand[0] = 0
for p, r in rows:
    if r == 0:
        continue
    for t in range(r, gt + 1, p):
        cand[t] = 0
print(sum(cand))
PY
}

# --- one arm ---------------------------------------------------------------
run_arm() {   # $1=variant $2=merit $3=pass
    local v="$1" m="$2" pass="$3"
    local tag="${v}_m${m}_p${pass}"
    local log_file="$ARMDIR/$tag.log" res="$ARMDIR/$tag.out"
    local cover t0 t1 rc secs gaps wins win_s best
    cover=$(build_cover "$v") || return 1
    rm -f "$res"
    t0=$(date +%s.%N)
    ( cd /tmp && GAP_HUNT_KMAX="$WINDOWS" \
        "$BIN" --gap-hunt --crt-file "$cover" \
        --gap-hunt-min-merit "$m" --gap-hunt-device "$DEV" \
        --gap-hunt-out "$res" >"$log_file" 2>&1 )
    rc=$?
    t1=$(date +%s.%N)
    secs=$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", b - a }')
    gaps=$( [ -f "$res" ] && wc -l < "$res" || echo 0 )
    # Actual windows, not the request: GAP_HUNT_KMAX stops on whole batches.
    wins=$(grep -oE "windows=[0-9]+" "$log_file" | tail -1 | cut -d= -f2)
    wins=${wins:-$WINDOWS}
    [ "$wins" = "$WINDOWS" ] || log "note: $v m=$m p$pass ran $wins windows (asked $WINDOWS)"
    win_s=$(grep -oE "win_s_avg=[0-9.]+" "$log_file" | tail -1 | cut -d= -f2)
    best=$(grep -oE "best_merit=[0-9.]+" "$log_file" | tail -1 | cut -d= -f2)
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
        "$v" "$m" "$pass" "$gaps" "$wins" "$rc" "$secs" \
        "${win_s:-0}" "${best:-0}" >> "$ARMDIR/arms.tsv"
    log "%-10s m=%-3s p%s gaps=%-6s %8ss win/s=%-8s best=%s%s" \
        "$v" "$m" "$pass" "$gaps" "$secs" "${win_s:-?}" "${best:-?}" \
        "$( [ "$rc" = 0 ] || echo "  <-- rc=$rc" )"
    [ "$rc" = 0 ]
}

# --- run -------------------------------------------------------------------
log "A/B primorial vs %s | windows=%s merits=%s passes=%s device=%s" \
    "$(basename "$REF")" "$WINDOWS" "$MERITS" "$PASSES" "$DEV"
for v in $VARIANTS; do
    build_cover "$v" >/dev/null || exit 2
done
rm -f "$ARMDIR/arms.tsv"

for pass in $(seq 1 "$PASSES"); do
    if [ $((pass % 2)) = 1 ]; then order=$VARIANTS; else
        order=$(echo $VARIANTS | tr ' ' '\n' | tac | tr '\n' ' ')
    fi
    for m in $MERITS; do
        for v in $order; do
            run_arm "$v" "$m" "$pass" || log "ARM FAILED: $v m=$m pass=$pass"
        done
    done
done

# --- summary ---------------------------------------------------------------
# The gap set is deterministic in k, so passes re-find the same gaps: dedupe
# for n, average the per-pass wall time for the rate.
{
    echo
    echo "=== ${REF_NAME} (${WINDOWS} windows/arm, ${PASSES} pass(es), device $DEV) ==="
    printf "%-11s %3s %7s %7s %9s %8s %12s %16s\n" \
        "variant" "M" "gaps" "win/s" "secs/arm" "gaps/s" "yield/1kwin" "vs ref"
    for m in $MERITS; do
        ref_n=0; ref_secs=0
        for v in $VARIANTS; do
            read -r secs win_s wins < <(awk -F'\t' -v v="$v" -v m="$m" '
                $1==v && $2==m { s+=$7; w+=$8; n+=$5; c++ }
                END { printf "%.3f %d %d", (c?s/c:0), (c?w/c:0), (c?n/c:0) }' "$ARMDIR/arms.tsv")
            n=$(cat "$ARMDIR"/${v}_m${m}_p*.out 2>/dev/null | sort -u | wc -l)
            rate=$(fdiv "$n" "$secs")
            yld=$(awk -v n="$n" -v w="${wins:-0}" 'BEGIN { printf "%.2f", (w>0?1000*n/w:0) }')
            if [ "$v" = ref ]; then
                ref_n=$n; ref_secs=$secs
                ratio="-"
            elif [ "$ref_n" -gt 0 ] && [ "$n" -gt 0 ]; then
                ratio=$(awk -v n="$n" -v s="$secs" -v rn="$ref_n" \
                            -v rs="$ref_secs" 'BEGIN {
                    r = (n/s) / (rn/rs); e = sqrt(1/n + 1/rn)
                    printf "%.2f +- %.2f", r, r*e }')
            else
                ratio="n/a"
            fi
            printf "%-11s %3s %7d %7s %9.1f %8s %12s %16s\n" \
                "$v" "$m" "$n" "${win_s:-0}" "$secs" "$rate" "$yld" "$ratio"
        done
    done
    echo "cover quality (survivors in [1,gap_target]; fewer = lighter):"
    for v in $VARIANTS; do
        printf "  %-11s %s\n" "$v" "$(count_candidates "$(build_cover "$v")")"
    done
    echo "raw arms: $ARMDIR/arms.tsv   covers: $COVDIR   logs: $ARMDIR/*.log"
} | tee "$OUT/summary.txt"

if [ "${RECORD:-0}" = 1 ]; then
    {
        echo "# ab_cover_primorial $(date -u +%Y%m%dT%H%M%SZ)" \
             "ref=$(basename "$REF") windows=$WINDOWS merits=$MERITS" \
             "passes=$PASSES device=$DEV git=$(cd "$ROOT" && git rev-parse --short HEAD)"
        sed -n '/^=== /,$p' "$OUT/summary.txt"
        echo
    } >> "$ROOT/data/ab_cover_primorial_results.txt"
    log "appended to data/ab_cover_primorial_results.txt"
fi
