/*
 * Copyright (C) 2026  GapMiner V2 contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * GAP_HUNT implementation (see gap_hunt.h for the design).
 *
 * M1.5: K-window accumulated MR batches (GAP_HUNT_BATCH env, default 8,
 * max GAP_HUNT_BATCH_MAX windows per gpu_fermat_submit_device call, two
 * alternating flights so the host processes one collected batch while the
 * GPU runs the next).  Out format: `<gap> <merit> <startprime>` per line.
 */

/* POSIX sigaction/sigemptyset under -std=c99 */
#define _POSIX_C_SOURCE 200809L

#include "gap_hunt.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <math.h>
#include <time.h>
#include <gmp.h>

#include "crt_runtime.h"
#include "sieve_core.h"
#include "primality_bpsw.h"
#include "halfclass.h"

#ifdef WITH_CUDA
#include "gpu_adapter.h"
#include "gpu/gpu_sieve.h"
#include "gpu/gpu_fermat.h"
#include "gap_hunt_center.h"
#endif

#ifdef WITH_CUDA
static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

/* Solve b0 ≡ -(o_i + adj) (mod p_i) for every cover prime with o_i != 0,
   starting from the target anchor; returns the smallest solution >= target
   in [0, P).  Mirrors crt_runtime's align_base (incremental CRT). */
static int align_anchor(mpz_t b0, const mpz_t target,
                        const struct crt_runtime *rt) {
    mpz_t nadd, M, Mmod, inv, term;
    mpz_init_set_ui(nadd, 0);
    mpz_init_set_ui(M, 1);
    mpz_inits(Mmod, inv, term, NULL);

    uint32_t adj = rt->adj;
    for (uint32_t i = 0; i < rt->n_primes; i++) {
        uint64_t p = rt->primes[i];
        uint64_t o = rt->offsets[i];
        if (o == 0)
            continue;

        uint64_t base_mod_p = mpz_fdiv_ui(target, p);
        uint64_t sum = (base_mod_p + o + adj) % p;
        uint64_t target_r = (sum == 0) ? 0 : (p - sum);

        uint64_t curr_r = mpz_fdiv_ui(nadd, p);
        uint64_t diff = (target_r + p - curr_r) % p;

        uint64_t M_mod_p = mpz_fdiv_ui(M, p);
        mpz_set_ui(Mmod, M_mod_p);
        mpz_set_ui(term, p);
        if (mpz_invert(inv, Mmod, term) == 0) {
            mpz_clears(nadd, M, Mmod, inv, term, NULL);
            return 0;
        }
        uint64_t k = (diff * mpz_get_ui(inv)) % p;

        mpz_set_ui(term, k);
        mpz_addmul(nadd, term, M);
        mpz_mul_ui(M, M, p);
    }

    mpz_add(b0, target, nadd);
    /* b0 must be EVEN (candidates are the odd offsets after it).  P is odd
       (product of odd primes), so adding one period flips the parity. */
    if (mpz_odd_p(b0))
        mpz_add(b0, b0, M);

    mpz_clears(nadd, M, Mmod, inv, term, NULL);
    return 1;
}

static int save_state(const char *path, uint64_t k, const mpz_t last_prime,
                      int have_last) {
    if (!path)
        return 0;
    char tmp[1024];
    int len = snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    if (len < 0 || (size_t)len >= sizeof(tmp))
        return -1;
    FILE *f = fopen(tmp, "w");
    if (!f)
        return -1;
    int ok = fprintf(f, "k %llu\n", (unsigned long long)k) >= 0;
    if (have_last) {
        char *dec = mpz_get_str(NULL, 10, last_prime);
        if (dec) {
            if (fprintf(f, "last_prime %s\n", dec) < 0)
                ok = 0;
            free(dec);
        } else
            ok = 0;
    }
    if (fclose(f) != 0)
        ok = 0;
    if (!ok)
        return -1;
    if (rename(tmp, path) != 0)
        return -1;
    return 0;
}

static int load_state(const char *path, uint64_t *k, mpz_t last_prime,
                      int *have_last) {
    *have_last = 0;
    if (!path)
        return 0;
    FILE *f = fopen(path, "r");
    if (!f)
        return 0;   /* no state yet */
    char line[8192];
    while (fgets(line, sizeof(line), f)) {
        unsigned long long v;
        if (sscanf(line, "k %llu", &v) == 1)
            *k = (uint64_t)v;
        else if (strncmp(line, "last_prime ", 11) == 0) {
            char *p = line + 11;
            p[strcspn(p, "\r\n")] = 0;
            if (mpz_set_str(last_prime, p, 10) == 0)
                *have_last = 1;
        }
    }
    fclose(f);
    return 0;
}

/* ── M1.5: K-window accumulated MR batches ──────────────────────────────
   One flight = K windows marked into ping-pong bitmaps and packed
   contiguously into the slot's device candidate buffer, then ONE async MR
   submission.  Two flights alternate: while the host processes the
   collected flight, the GPU runs the other flight's MR kernel. */

/* Windows per MR batch.  Raised 32 -> 64 (2026-09-15): the chain's rounds are
   dominated by a ~4 ms per-LAUNCH floor of the CGBN MR kernel (measured with
   GAP_HUNT_TIMING=1: 512 candidates/round -> 4.1 ms, 2048 -> 5.3 ms, i.e.
   ~3.6 ms fixed + 0.76 us/test), so every window in a round pays that floor
   divided by the number of windows sharing it.  More windows per round =
   cheaper rounds; the device cost is only the gather/candidate buffers
   (K x chunk x limbs), well within the 160000-candidate adapter cap.
   Cap raised 64 -> 128 (2026-09-17) and 128 -> 512 (2026-09-18): with the
   mode-aware cum bound (see the guard in gap_hunt_run) the chain path -- the
   fleet default -- is no longer limited by the MR context cap, because it
   never submits the window-major head batch (it gathers K x chunk candidates
   per round).  The plain path keeps the MR-cap bound and is auto-reduced.
   Cap raised 512 -> 1024 (2026-09-21): the measured K scaling had NOT flattened
   at 512 (shift1017 881 (128) -> 1001 (256) -> 1172 (512), +33%), and K is the one
   lever left on this walk -- GAP_HUNT_TIMING shows MR = 85% of the window at
   shift998/AL=20 and the MR rate TRACKS the per-round batch, so more windows per
   round means a fuller batch and a faster MR stage.  The cap is what limited it:
   VRAM was 14.4 MiB per window (both buffers) while the buffers were sized for
   the pathological "every odd slot is a survivor" case -- MEASURED 2026-09-21
   with the candidate buffers right-sized (see GPU_EXTRACT_CAND_CAP): the same
   K=512 at shift998 now costs ~0.7 GB instead of ~7.4 GB, the walk runs at
   **1010 win/s vs 773 at K=128 (+30.7%, ABBA 40 s arms, dev 3070)** and it is no
   longer refused by an 8 GB card at all.  K<=512 behaves exactly as before.
   Raised 4096 -> 8192 on 2026-12-16 after measuring shift 1017 (y24_m30, m20,
   2M sieve, ABBA 27 s arms): GAP_HUNT_BATCH=8192 GPU_EXTRACT_CAND_CAP=2048
   4985 win/s (4967.8/5002.7) vs 4611 (4591.8/4630.0) at the default 4096 =
   +8.1%, tests/window unchanged, a 60 s soak (311k windows) clean.  It needs
   the per-window cap lowered (1345 survivors/window measured at 1017; default
   cap 4096 x K=8192 = 10.7 GB does not fit an 8 GB card, 2048 x K=8192 = 5 GB
   does); the VRAM fit below honours GPU_EXTRACT_CAND_CAP for that reason. */
#define GAP_HUNT_BATCH_MAX 8192
/* Default 512 (was 64; the ~4 ms per-LAUNCH floor of a chain round is amortized
   over the windows sharing it).  Doubling history: 32 -> 64 was +21% (shift1017
   559 -> 679 win/s) and +28% (shift507 1876 -> 2406 win/s); re-measured
   2026-09-18 on the quiet dev GPU with the mode-aware cum bound (jump2 on,
   min-merit 19, fixed k range, emitted sets identical): shift507 2452 (K=64)
   -> 3156 (128) -> 3601 (256) -> **3824 win/s (512) = +56%**; shift1017 881
   (128) -> 1001 (256) -> **1172 win/s (512) = +33%**.
   Device cost is now `2 x cand_cap_per_window x K x limbs x 8 B` where the
   capacity is the MEASURED survivor density (max(4096, odd_interval/8) at the
   first window, then 4x the measured count), i.e. ~0.7 GB at shift998 K=512 and
   ~1.4 GB at K=1024 -- the walk banner prints `vram_est=<MB>` with this rule.
   Before the 2026-09-21 right-sizing it was one slot per odd position, which is
   why the old banner reported 6.4-7.7 GB at K=512 and why K>512 was refused on
   8 GB cards.  An allocation failure is still visible ("gpu_sieve: cands[0]
   alloc: out of memory") and stops the walk; it never falls back silently to a
   slower path. */
static int g_batch = 1024;     /* GAP_HUNT_BATCH env, clamped 1..MAX */
static int g_quarter = 0;      /* GAP_HUNT_QUARTER env: 4-visible-class scan */
static uint64_t g_kmax = 0;    /* GAP_HUNT_KMAX env: stop hook (tests/bench) */
/* Per-window chain-pair capacity in jump/jump2 mode. RAISED 16 -> 64 -> 128 on
   2026-09-18 after MEASURING the real envelope (the number of pairs a window
   needs scales INVERSELY with the merit threshold: a lower threshold = shorter
   jumps = more steps). shift507 p74_lex_m30, 16k windows, quiet GPU:
     merit 10 (the fleet setting) ->  2 pairs/window   (8x margin at cap 16)
     merit  3                     -> 14 pairs/window   (1.1x margin at cap 16)
     merit  1                     -> 16 = cap 16 => the walk DIED; re-measured
                                     with cap 64 the true value is **43**, so
                                     the old ceiling was 2.7x too small
   Lower thresholds are a documented record-rate lever (merit 10 is ~14x
   records/h better than 18), so this ceiling sat directly in the way of a
   recommended configuration. 128 gives ~3x margin at merit 1 and 64x at the
   fleet setting; it costs 512 KiB of host arrays (2 x 512 x 128 x 4 B) plus the
   same on the device for the SERIAL jump path. The mid-walk guard stays
   fail-closed (truncating a chain silently would drop records) and the startup
   advisory below warns before the walk when the geometry says the ceiling is
   reachable. The walk summary reports the observed worst case as
   `jump2_pairs_max` / `jump2_cap_hits`. */
#define GAP_HUNT_JUMP_CAP 128
/* The number of chain pairs ONE window can produce is data-dependent: with a
   low merit threshold (the fleet configs run --gap-hunt-min-merit 10) and a
   large window the chain needs many steps, and GAP_HUNT_JUMP_CAP is a
   compile-time ceiling on that. Two bounded counters make the worst case a
   measurement instead of an assumption -- reported in the walk summary as
   `jump2_pairs_max` / `jump2_cap_hits`. (`cap_hits > 0` means the run STOPPED
   because a window needed more pairs than the ceiling allows.) */
static uint32_t g_j2_max_pairs = 0;
static uint64_t g_j2_cap_hits = 0;
/* Hard line cap for the GHDBG_DUMP_K diagnostics file.  The cap is the point:
   the first version of that hook could dump every candidate of every window,
   which wrote 8.1 GB and took the editor down (2026-09-17).  A diagnostic must
   never be able to flood the terminal again. */
#define GHDUMP_CAP 300000
static int g_jump = 0;         /* GAP_HUNT_JUMP env: Kehrig-style walk */
/* Per-window chunk cap for the chain.  Default 32 (was 64): with a 64-window
   batch the round floor is amortized, so the optimum moves to the smaller
   chunk that tests fewer candidates per window (measured shift1017: K=64
   chunk 32 -> 679 win/s with 268 tests/window vs K=64 chunk 64 -> 664 win/s
   with 390 tests/window; shift507: 2406 win/s @222 tests vs 2283 @369).  It is
   coupled to GAP_HUNT_BATCH: at K=32, chunk 32 is worse than 64.
   LOWERED 32 -> 16 (2026-09-28, K=1024, dev 3070, ABBA-style arms, emitted
   sets byte-identical): 1784/m21 284.8 -> 301-302 win/s (+6%), 507/m8 1694 ->
   1903 (+12%), 1017/m10 603 -> 662 (+10%).  The optimum is flat 12..20 (as in
   the mining chain's own sweep); 8 and >=24 are worse. */
#define GAP_HUNT_JUMP2_CHUNK_DEFAULT 16
#define GAP_HUNT_PREFETCH_DEFAULT 20   /* floor of the next-flight prefetch
                                          (windows/round; 0 = off, old serial
                                          fill+scan).  The active quantum is
                                          self-tuned from the flight's chain
                                          length unless GAP_HUNT_PREFETCH pins
                                          it -- see gh_prefetch_qty().  This
                                          value is also the floor: it was the
                                          fixed optimum of the 2026-10-02
                                          sweep (shift507, K=1024, before the
                                          pair fold: m10 12->3604, 16->3700,
                                          20->3741, 24->3632, 32->3437; m18
                                          16->5488, 20->5581, 28->5572) and it
                                          is still the best value on surfaces
                                          whose flights need <=20 windows per
                                          round (measured 2026-10-07: m10
                                          21->+0.25%, shift1017 m16 33->+0.5%,
                                          K=512 floor). */
static int g_jump2 = 1;        /* GAP_HUNT_JUMP2=0 restores the full scan */
static int g_center = 0;      /* experimental center-first chain */
static int g_jump2_chunk = GAP_HUNT_JUMP2_CHUNK_DEFAULT;
/* BEACON-style wave start (GAP_HUNT_JUMP2_WAVE): each window's scan tests
   chunks w0, 2*w0, 4*w0 ... capped at GAP_HUNT_JUMP2_CHUNK.  DEFAULT 8 =
   half of the default chunk 16 (measured 2026-09-28: vs the same binary's
   fixed chunk it is +1.8% at 507/m8, +0.8% at 1017/m10 and neutral at
   1784/m21 -- never a regression in any arm).  Set 0 to force the fixed
   chunk (the pre-2026-09-28 behaviour), or a value >= the cap (also fixed). */
static int g_jump2_wave = 8;

/* Optional HOST-stage accounting (GAP_HUNT_TIMING=1, diagnostics only).  The
   walk's windows/s is only meaningful if the host side is not the wall, so the
   per-window host cost is split into the four things the host actually does:
   window setup (mpz base/wb + limb export), the mark call, the extract call,
   the MR submit (jump2 chunk scan or batched submit) and the collect+detect
   gap processing.  Printed on the periodic tick next to the GPU kernel line. */
static int g_host_timing = 0;
static uint64_t g_ht_setup, g_ht_mark, g_ht_extract, g_ht_submit, g_ht_process;

/* Chain bookkeeping for the same diagnostic line: how many MR candidates the
   jump2 chain actually submitted and in how many rounds (the two numbers that
   decide whether the walk is MR-throughput bound or round-latency bound). */
static uint64_t g_j2_tests, g_j2_rounds;
/* Per-phase breakdown of the chain's MR tests (diagnostic, GAP_HUNT_TIMING):
   ff = FIND_FIRST sweeps, jb = JUMP_BACK slices, fe = FIND_END slices;
   hops = primes found by the backward search, emits = reported pairs. */
static uint64_t g_j2_t_ff, g_j2_t_jb, g_j2_t_fe;
static uint64_t g_j2_hops, g_j2_emits;
static uint64_t g_j2_jb_slices, g_j2_jb_ext;
static uint64_t g_j2_pref_windows;   /* windows filled by the jump2 prefetch */
static uint64_t g_rt_prefetch_us;    /* prefetch time inside rounds (diag)  */

/* Round-internal split for the same diagnostic line: a chain round is
   gather -> submit -> collect, and at small chunks the FIXED part of a round
   (not the MR work) decides whether small chunks are viable. */
static uint64_t g_rt_gather_us, g_rt_submit_us, g_rt_collect_us;

static uint64_t gh_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000);
}

struct gh_batch {
    int active;                 /* submitted, not yet collected */
    int slot;                   /* fermat slot + candidate buffer (0/1) */
    uint32_t n_windows;
    uint32_t total;             /* MR candidates in the batch */
    uint64_t base_k[GAP_HUNT_BATCH_MAX];
    uint32_t count[GAP_HUNT_BATCH_MAX];
    uint32_t cum[GAP_HUNT_BATCH_MAX + 1];   /* prefix sums into the flags array */
    mpz_t win_base[GAP_HUNT_BATCH_MAX];
    uint64_t *win_off[GAP_HUNT_BATCH_MAX];  /* host offset slices */
    uint8_t base_even[GAP_HUNT_BATCH_MAX];  /* template prefilter validity */
    /* jump mode results (host copies of the device walk's output) */
    uint32_t jump_n[GAP_HUNT_BATCH_MAX];
    uint32_t jump_s[GAP_HUNT_BATCH_MAX][GAP_HUNT_JUMP_CAP];
    uint32_t jump_e[GAP_HUNT_BATCH_MAX][GAP_HUNT_JUMP_CAP];
};

struct gh_ctx {
    struct gpu_sieve_ctx *sieve;
    struct gpu_fermat_ctx *fermat;
    int fermat_limbs;
    int gpu_limbs;
    uint64_t *base_limbs;
    uint64_t capacity;          /* host offsets capacity per window */
    uint64_t cap;               /* REAL per-submit candidate cap of the MR ctx */
    uint64_t interval;
    uint64_t odd_interval_size;
    uint64_t back_limit;
    int quarter;                /* GAP_HUNT_QUARTER active */
    uint64_t region_start;      /* offsets below this are all-class scanned */
    uint64_t tail_start;        /* offsets at/after this are all-class scanned */
    uint64_t owned_limit;       /* in-window high endpoint (offset rel base) */
    struct halfclass_tpl tpl;   /* CRT template prefilter for resolution */
    const uint64_t *primes;
    const uint64_t *inv_p;
    size_t prime_count;
    mpz_t bk, wb;               /* scratch */
    mpz_t b0;
    mpz_t P;
    int jump;                   /* GAP_HUNT_JUMP active */
    int jump2;                  /* GAP_HUNT_JUMP2 active (chunk-parallel) */
    int center;                 /* center-first bidirectional chain */
    uint64_t center_offset;
    int jump2_chunk;            /* per-window chunk size for jump2 rounds */
    double min_merit;           /* report threshold (jump thresholds) */
    uint64_t jump_thresh[GAP_HUNT_BATCH_MAX];
    uint64_t jump_gaps[GAP_HUNT_BATCH_MAX * GAP_HUNT_JUMP_CAP];
    uint32_t jump_n[GAP_HUNT_BATCH_MAX];
    /* Residue amortization (GAP_HUNT_RESIDUE_INCR): the walk is CRT-periodic
       (wb_{k+1} = wb_k + P), so the device base_mod_p array can be advanced
       by ONE add per prime per window instead of a full limb reduction.
       res_k/res_valid track which window the cached residues belong to; ANY
       k gap (first fill, resume, jump) falls back to the full reduction. */
    int residue_incr;
    uint64_t residue_check;     /* verify every N incr windows (0 = off) */
    uint64_t res_k;
    int res_valid;
    uint64_t res_windows;
    uint64_t *p_limbs;          /* P limbs: the per-window CRT step */
    uint64_t res_m_limit;       /* max folded m_steps (device limit) */
    /* Deferred per-window survivor counts (GAP_HUNT_DEFER_COUNT): the fill
       places window i's survivors at i*stride WITHOUT waiting for the count,
       so all K windows' extracts run back-to-back on the sieve stream and the
       counts are read back once per flight.  Measured 2026-10-25: the fill is
       179 us/window of which ~53 us is isolated kernel work -- the rest is the
       one-sync-per-window round trip this mode removes. */
    int defer_counts;
    uint32_t stride;
    /* Row-walk fill (GAP_HUNT_ROWS): R consecutive windows marked in one
       gpu_sieve_mark_rows_from_base call (bitmaps in the row arena). */
    uint32_t rows;
    uint64_t *rows_limbs;       /* rows * GAP_HUNT_MAX_LIMBS */
};

static void gh_batch_init(struct gh_batch *b) {
    memset(b, 0, sizeof(*b));
    for (int i = 0; i < GAP_HUNT_BATCH_MAX; i++)
        mpz_init(b->win_base[i]);
}

static void gh_batch_clear(struct gh_batch *b) {
    for (int i = 0; i < GAP_HUNT_BATCH_MAX; i++)
        mpz_clear(b->win_base[i]);
}

/* ln(n) via mantissa+exponent: mpz_get_d overflows (>2^1024) to +inf,
   which silently zeroed every merit at shift 1017 (1273-bit starts). */
static double gh_log_mpz(const mpz_t n) {
    if (mpz_sgn(n) <= 0)
        return 0.0;
    signed long int e = 0;
    double m = mpz_get_d_2exp(&e, n); /* n = m * 2^e, 0.5 <= |m| < 1 */
    return log(m) + (double)e * 0.69314718055994530942;
}

/* Fill one flight with K windows (mark + extract into the slot's candidate
   buffer) and submit ONE async MR batch.  Returns 1 on success; on failure
   or an empty batch, active stays 0. */

/* First index > p whose offset gap reaches thr (offsets are ascending). */
static uint32_t gh_jump2_find_q(struct gh_batch *b, uint32_t i, uint32_t p,
                                uint64_t thr) {
    uint32_t lo = p + 1, hi = b->count[i];
    uint64_t target = b->win_off[i][p] + thr;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (b->win_off[i][mid] >= target)
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo < b->count[i] ? lo : UINT32_MAX;
}

/* Upper bound on the per-window base-limb count (mirrors GPU_SIEVE_MAX_BASE_LIMBS
   in gpu_sieve.cu, which is the capacity of the sieve's base buffer; the walk's
   own width is g->gpu_limbs <= this). */
#define GAP_HUNT_MAX_LIMBS 64

/* One window of a flight fill, split into a MARK PHASE and an EXTRACT PHASE
   (2026-10-06) so two consecutive windows can be marked in ONE round (see
   gh_fill_pair_step): the pair needs both windows' mark inputs before it can
   issue the shared mark, and the extracts must then run per window.  The
   mark phase does the host-side work (bases, mpz export, geometry, residue
   mode decision) and stashes everything the extract needs in the struct
   below; the commit runs the mark; the extract runs the (parallel) survivor
   extraction and updates the running candidate count `cum_io`.
   Returns 1 on success, 0 on failure (fail-closed; the failing check prints
   its own diagnostic). */
struct gh_fill_win {
    uint32_t i;                 /* window index inside the flight        */
    uint64_t k;                 /* its k (diagnostics)                   */
    int      buf;               /* bitmap ping-pong buffer (i & 1)       */
    uint64_t first_odd_offset;  /* this window's geometry (parity flip)  */
    uint64_t odd_size;
    /* This window's base limbs.  NOT g->base_limbs: in a two-window round the
       second mark phase overwrites the shared buffer before the FIRST window
       has been extracted, which would build its candidates from the wrong base
       (shifted by one CRT step P) and emit false records.  The mark phase
       fills this copy and the extract uploads it. */
    uint64_t *limbs;
    uint64_t lo_tail_odd;
    uint64_t class_mask;
    uint32_t base_mod60;
    int      used_mode;         /* residue mode the phase selected       */
    uint64_t used_m;
    uint64_t ht0;               /* host-timing base for the extract      */
    const uint64_t *bitmap;     /* row-arena bitmap (NULL = ping-pong buf) */
};

static int gh_fill_mark_phase(struct gh_batch *b, uint32_t i, uint64_t k,
                              struct gh_ctx *g, struct gh_fill_win *w,
                              uint64_t *limbs) {
    uint64_t ht0 = g_host_timing ? gh_now_us() : 0;
    b->base_k[i] = k;
    w->i = i;
    w->k = k;
    w->limbs = limbs;
    mpz_set(g->bk, g->b0);
    mpz_addmul_ui(g->bk, g->P, (uint64_t)k);
    mpz_sub_ui(g->wb, g->bk, g->back_limit);
    mpz_set(b->win_base[i], g->wb);
    /* The CRT template prefilter assumes an EVEN base (even t -> even
       value).  P is odd, so b_k alternates parity with k; for odd bases
       the template's shortcut would kill odd interior primes, so the
       prefilter is skipped there (mini-sieve alone, still exact). */
    b->base_even[i] = (uint8_t)(mpz_odd_p(g->wb) ? 0 : 1);

    if (!gpu_adapter_window_fits(g->wb, g->interval, g->gpu_limbs)) {
        fprintf(stderr,
                "[GAP_HUNT] fill fail: window is negative or exceeds the "
                "%d-limb GPU width (k=%llu i=%u)\n",
                g->gpu_limbs, (unsigned long long)k, i);
        return 0;
    }
    memset(limbs, 0, (size_t)g->gpu_limbs * sizeof(uint64_t));
    size_t exported = 0;
    mpz_export(limbs, &exported, -1, sizeof(uint64_t), 0, 0, g->wb);
    if (exported > (size_t)g->gpu_limbs) {
        fprintf(stderr,
                "[GAP_HUNT] fill fail: base export %zu > %d limbs "
                "(k=%llu i=%u)\n",
                exported, g->gpu_limbs, (unsigned long long)k, i);
        return 0;
    }
    uint64_t first_odd_offset = (limbs[0] & 1ULL) ? 0U : 1U;
    uint64_t odd_size = 0;
    if (g->interval > first_odd_offset)
        odd_size = (g->interval - first_odd_offset + 1ULL) >> 1;

    w->buf = (int)(i & 1);
    w->first_odd_offset = first_odd_offset;
    w->odd_size = odd_size;
    if (g_host_timing) {
        uint64_t ht1 = gh_now_us();
        g_ht_setup += ht1 - ht0;
        ht0 = ht1;
    }
    /* Residue amortization (GAP_HUNT_RESIDUE_INCR): consecutive windows
       differ by exactly P (wb_{k+1} = wb_k + P), so residues can be carried
       instead of recomputed:
         mode 2 (folded m-step): the cache stays anchored at res_k and the
           mark kernels compute cache + m*step themselves - no residue
           kernel per window at all; the full path re-anchors whenever m
           would exceed the device's m limit (or on any k regression);
         mode 1 (per-window step): the cache is advanced by ONE add per
           prime per window (res_k tracks k).
       Every other k (first window, resume from state, jump, re-fill) falls
       back to the full reduction, so a desynced cache can only lose time,
       never correctness; the optional GAP_HUNT_RESIDUE_CHECK still stops
       the walk fail-closed on a detected desync. */
    w->used_mode = 0;
    w->used_m = 0;
    if (g->residue_incr >= 2 && g->res_valid && k >= g->res_k &&
        (k - g->res_k) <= g->res_m_limit) {
        w->used_mode = 2;
        w->used_m = k - g->res_k;
    } else if (g->residue_incr == 1 && g->res_valid &&
               k == g->res_k + 1) {
        w->used_mode = 1;
    }

    w->class_mask = g->quarter ? halfclass_visible_mask() : UINT64_MAX;
    /* The extract filter classes VALUES by (base + offset) mod 60 - pass the
       real window-base residue, never 0. */
    w->base_mod60 = (uint32_t)mpz_fdiv_ui(g->wb, 60);
    /* Extension band [tail_start, interval): extracted ALL-classes so
       every prime there is a chain anchor (containers always exist). */
    uint64_t lo_tail_odd = 0;
    if (g->tail_start > first_odd_offset)
        lo_tail_odd = (g->tail_start - first_odd_offset + 1ULL) >> 1;
    if (lo_tail_odd > odd_size)
        lo_tail_odd = odd_size;
    if (!g->quarter)
        lo_tail_odd = odd_size;   /* full-class: one whole-range pass */
    w->lo_tail_odd = lo_tail_odd;
    w->ht0 = ht0;
    w->bitmap = NULL;
    return 1;
}

/* Execute the mark the phase selected (residue mode 0/1/2) and update the
   cached-residue bookkeeping. */
static int gh_fill_mark_commit(struct gh_ctx *g, struct gh_fill_win *w) {
    int mark_ok;
    uint64_t k = w->k;
    uint32_t i = w->i;
    switch (w->used_mode) {
    case 2:
        mark_ok = gpu_sieve_mark_from_base_mw(g->sieve, w->odd_size,
                                              w->first_odd_offset, w->buf,
                                              w->used_m, g->primes, g->inv_p,
                                              g->prime_count, NULL, 0);
        break;
    case 1:
        mark_ok = gpu_sieve_mark_from_base_incr(g->sieve, w->odd_size,
                                                w->first_odd_offset, w->buf,
                                                g->primes, g->inv_p,
                                                g->prime_count, NULL, 0);
        break;
    default:
        mark_ok = gpu_sieve_mark_from_base(g->sieve, w->odd_size,
                                           w->first_odd_offset, w->limbs,
                                           g->gpu_limbs, w->buf, g->primes,
                                           g->inv_p, g->prime_count,
                                           NULL, 0);
        break;
    }
    if (!mark_ok) {
        g->res_valid = 0;   /* the cached residues may be half-advanced */
        fprintf(stderr, "[GAP_HUNT] fill fail: mark "
                "(k=%llu i=%u odd=%llu fo=%llu)\n",
                (unsigned long long)k, i,
                (unsigned long long)w->odd_size,
                (unsigned long long)w->first_odd_offset);
        return 0;
    }
    if (w->used_mode != 2) {
        /* Modes 0/1 leave the cache corresponding to k itself; mode 2
           leaves it anchored (m carries the difference). */
        g->res_k = k;
        g->res_valid = 1;
    }
    if (w->used_mode != 0 && g->residue_check) {
        g->res_windows++;
        if (g->res_windows >= g->residue_check) {
            g->res_windows = 0;
            uint64_t mismatches = 0;
            if (!gpu_sieve_residues_check(g->sieve, w->limbs,
                                          g->gpu_limbs, g->primes,
                                          g->inv_p, g->prime_count,
                                          w->used_m, &mismatches)) {
                fprintf(stderr, "[GAP_HUNT] residue check call failed "
                        "(k=%llu)\n", (unsigned long long)k);
                g->res_valid = 0;
                return 0;
            }
            if (mismatches != 0) {
                fprintf(stderr,
                        "[GAP_HUNT] RESIDUE DESYNC: %llu/%zu primes differ "
                        "(k=%llu) - stopping fail-closed\n",
                        (unsigned long long)mismatches, g->prime_count,
                        (unsigned long long)k);
                g->res_valid = 0;
                return 0;
            }
        }
    }
    if (g_host_timing) {
        g_ht_mark += gh_now_us() - w->ht0;
        w->ht0 = gh_now_us();
    }
    return 1;
}

/* EXTRACT PHASE: launch the (parallel) survivor extraction for this window,
   collect its count and offsets, and advance the running candidate count. */
static int gh_fill_extract(struct gh_batch *b, int slot, struct gh_ctx *g,
                           struct gh_fill_win *w, uint32_t *cum_io) {
    uint64_t *d_cands = NULL;
    unsigned int nc = 0;
    if (g->defer_counts) {
        /* Fixed-stride placement: the next window's base is known without
           this window's count, so no host sync here (see the note in
           gpu_sieve.cu / gpu_sieve_extract_pack_device_defer). */
        uint64_t base = (uint64_t)w->i * (uint64_t)g->stride;
        if ((uint64_t)g->stride * (uint64_t)g_batch > g->cap) {
            fprintf(stderr, "[GAP_HUNT] defer stride %u x K=%d exceeds cap "
                    "%llu\n", g->stride, g_batch,
                    (unsigned long long)g->cap);
            return 0;
        }
        if (!(w->bitmap
              ? gpu_sieve_extract_pack_device_defer_bitmap(
                    g->sieve, w->bitmap, w->odd_size, w->first_odd_offset, 0,
                    w->lo_tail_odd, slot, w->limbs, g->fermat_limbs,
                    b->win_off[w->i], (uint32_t)base, (int)w->i,
                    w->base_mod60, w->class_mask, g->region_start)
              : gpu_sieve_extract_pack_device_defer(
                    g->sieve, w->odd_size, w->first_odd_offset, 0,
                    w->lo_tail_odd, w->buf, slot, w->limbs, g->fermat_limbs,
                    b->win_off[w->i], (uint32_t)base, (int)w->i,
                    w->base_mod60, w->class_mask, g->region_start))) {
            fprintf(stderr, "[GAP_HUNT] fill fail: deferred extract "
                    "(k=%llu i=%u)\n", (unsigned long long)w->k, w->i);
            return 0;
        }
        b->count[w->i] = 0;      /* filled by the flight-boundary readback */
        b->cum[w->i] = (uint32_t)base;
        *cum_io = (uint32_t)(base + (uint64_t)g->stride);
        if (g_host_timing) {
            uint64_t ht1 = gh_now_us();
            g_ht_extract += ht1 - w->ht0;
            w->ht0 = ht1;
        }
        return 1;
    }
    if (!(w->bitmap
          ? gpu_sieve_extract_pack_device_range_bitmap(
                g->sieve, w->bitmap, w->odd_size, w->first_odd_offset, 0,
                w->lo_tail_odd, slot, w->limbs, g->fermat_limbs, &d_cands,
                b->win_off[w->i], &nc, w->base_mod60, w->class_mask,
                g->region_start, (*cum_io))
          : gpu_sieve_extract_pack_device_range_ex(
                g->sieve, w->odd_size, w->first_odd_offset, 0,
                w->lo_tail_odd, w->buf, slot, w->limbs, g->fermat_limbs,
                &d_cands, b->win_off[w->i], &nc, w->base_mod60,
                w->class_mask, g->region_start, (*cum_io)))) {
        fprintf(stderr, "[GAP_HUNT] fill fail: extract "
                "(k=%llu i=%u lo_tail_odd=%llu)\n",
                (unsigned long long)w->k, w->i,
                (unsigned long long)w->lo_tail_odd);
        return 0;
    }
    if ((uint64_t)nc > g->capacity) {
        fprintf(stderr, "[GAP_HUNT] fill fail: nc=%u > capacity=%llu "
                "(k=%llu i=%u)\n", nc,
                (unsigned long long)g->capacity,
                (unsigned long long)w->k, w->i);
        return 0;
    }
    if ((*cum_io) + nc > g->cap) {
        fprintf(stderr, "[GAP_HUNT] fill fail: cum=%u + nc=%u > %llu "
                "(k=%llu i=%u)\n", (*cum_io), nc,
                (unsigned long long)g->cap,
                (unsigned long long)w->k, w->i);
        return 0;
    }
    b->count[w->i] = nc;
    b->cum[w->i] = (*cum_io);
    (*cum_io) += nc;

    if (g->quarter && w->lo_tail_odd < w->odd_size) {
        unsigned int nc2 = 0;
        if (!(w->bitmap
              ? gpu_sieve_extract_pack_device_range_bitmap(
                    g->sieve, w->bitmap, w->odd_size, w->first_odd_offset,
                    w->lo_tail_odd, w->odd_size, slot, w->limbs,
                    g->fermat_limbs, &d_cands, b->win_off[w->i] + nc, &nc2,
                    w->base_mod60, UINT64_MAX, 0, (*cum_io))
              : gpu_sieve_extract_pack_device_range_ex(
                    g->sieve, w->odd_size, w->first_odd_offset,
                    w->lo_tail_odd, w->odd_size, w->buf, slot, w->limbs,
                    g->fermat_limbs, &d_cands, b->win_off[w->i] + nc, &nc2,
                    w->base_mod60, UINT64_MAX, 0, (*cum_io))))
            return 0;
        if ((uint64_t)(nc + nc2) > g->capacity)
            return 0;
        if ((*cum_io) + nc2 > g->cap)
            return 0;
        b->count[w->i] = nc + nc2;
        (*cum_io) += nc2;
    }
    if (g_host_timing) {
        uint64_t ht1 = gh_now_us();
        g_ht_extract += ht1 - w->ht0;
        w->ht0 = ht1;
    }
    return 1;
}

/* One window = mark phase + commit + extract. */
static int gh_fill_window_step(struct gh_batch *b, int slot, uint32_t i,
                               uint64_t k, struct gh_ctx *g, uint32_t *cum_io) {
    struct gh_fill_win w;
    uint64_t limbs[GAP_HUNT_MAX_LIMBS];
    if (!gh_fill_mark_phase(b, i, k, g, &w, limbs))
        return 0;
    if (!gh_fill_mark_commit(g, &w))
        return 0;
    return gh_fill_extract(b, slot, g, &w, cum_io);
}

/* Can windows k and k+1 be marked TOGETHER?  Only when both fold from the
   same anchored residue cache (mode 2), which is the mode that reads the
   prime/step tables once per mark: the pair kernel needs a valid anchor and
   m+1 inside the fold limit.  The optional residue check keeps the
   single-window path (debug only). */
static int g_pair_fill = 1;      /* GAP_HUNT_PAIR=0 disables two-window rounds */
/* Dense-marking chunk (odd slots per work item) for the pair mark.  0 = auto:
   ~86 chunks per window, which is where the isolated sweep puts the optimum
   (measured 2026-10-06 with tools/bench_hunt_mark.cu at shift258: 240 slots
   = 20.3/19.2/19.3 us per window vs 160 slots = 20.7/20.9/20.7 - i.e. ~5.5%
   on the mark, reproduced 3x interleaved).  The trade-off is per-item
   overhead (more, smaller chunks = more items) against the small-prime
   straggler chain (p=3 walks slots/3 slots serially inside one item).  The
   mining path keeps its own GPU_MARK_SPLIT_SLOTS default of 160. */
static int g_hunt_mark_slots = 0;

static int gh_fill_pair_ok(const struct gh_ctx *g, uint64_t k) {
    if (!g_pair_fill || g->residue_check)
        return 0;
    if (g->residue_incr < 2 || !g->res_valid || k < g->res_k)
        return 0;
    return (k + 1ULL - g->res_k) <= g->res_m_limit;
}

/* One TWO-window round: both windows are marked by a single folded pair mark
   (one table read for both), then each window is extracted in turn.  The
   pair mark is issued before either extract, so the two extracts queue behind
   it on the sieve stream and their counts are collected back to back.
   Returns 1 on success, 0 if the pair could not be marked (the caller falls
   back to the per-window path; nothing has been extracted yet, so the fallback
   cannot double-count). */
static int gh_fill_pair_step(struct gh_batch *b, int slot, uint32_t i,
                             uint64_t k, struct gh_ctx *g, uint32_t *cum_io) {
    struct gh_fill_win wa, wb;
    uint64_t limbs_a[GAP_HUNT_MAX_LIMBS], limbs_b[GAP_HUNT_MAX_LIMBS];
    if (!gh_fill_mark_phase(b, i, k, g, &wa, limbs_a))
        return 0;
    if (!gh_fill_mark_phase(b, i + 1, k + 1, g, &wb, limbs_b))
        return 0;
    if (wa.used_mode != 2 || wb.used_mode != 2) {
        /* A re-anchor would be needed: let the single path do it. */
        return 0;
    }
    uint64_t m = wa.used_m;
    uint64_t slots = 0;
    if (g_hunt_mark_slots > 0) {
        slots = (uint64_t)g_hunt_mark_slots;
    } else {
        uint64_t wmax = wa.odd_size > wb.odd_size ? wa.odd_size : wb.odd_size;
        slots = (wmax + 85ULL) / 86ULL;
        if (slots < 160ULL) slots = 160ULL;
        if (slots > 1024ULL) slots = 1024ULL;
    }
    if (!gpu_sieve_mark_pair_fold(g->sieve, wa.odd_size,
                                  wa.first_odd_offset, wb.odd_size,
                                  wb.first_odd_offset, m, g->primes,
                                  g->inv_p, g->prime_count, slots)) {
        fprintf(stderr, "[GAP_HUNT] pair mark declined (k=%llu i=%u) - "
                "falling back to the per-window mark\n",
                (unsigned long long)k, i);
        return 0;
    }
    if (g_host_timing) {
        uint64_t now = gh_now_us();
        g_ht_mark += now - wa.ht0;
        /* Both windows' extract clocks start here: phase(b) ran BEFORE the
           shared mark, so leaving its base untouched would charge the mark
           (and window a's extract) to window b's extract bucket. */
        wa.ht0 = now;
        wb.ht0 = now;
    }
    if (!gh_fill_extract(b, slot, g, &wa, cum_io))
        return 0;
    return gh_fill_extract(b, slot, g, &wb, cum_io);
}

/* Row-walk fill (GAP_HUNT_ROWS=R): n <= R consecutive windows k..k+n-1 are
   marked by ONE gpu_sieve_mark_rows_from_base call -- one base reduction for
   the block, the cached P mod p as the row step, and the sparse primes walk
   their Euclid lattice across the rows instead of being re-placed per window
   (docs/CUDA_SPEEDUP_REVIEW_2026-09-27.md item #4).  Row j is bit-identical
   to the folded mw mark of window k+j (checked 2026-12-04 at hunt geometry;
   tests/test_gpu_sieve.c "hunt-rows" checks every row against the CPU
   reference).  With P odd and an odd interval the rows alternate between two
   odd sizes: ONE mark covers the larger one and each row extracts its own.
   Every row is then extracted from its arena bitmap.  The arena is reused by
   the next block, which is safe because the marks and extracts all run in
   order on the sieve stream.  The row residue kernel overwrites the anchored
   mode-2 cache, so res_valid is dropped and any non-row mark re-anchors. */
#define GAP_HUNT_ROWS_MAX 256
static int gh_fill_rows_step(struct gh_batch *b, int slot, uint32_t i,
                             uint64_t k, struct gh_ctx *g, uint32_t *cum_io,
                             uint32_t n) {
    struct gh_fill_win w[GAP_HUNT_ROWS_MAX];
    if (n == 0 || n > g->rows || n > GAP_HUNT_ROWS_MAX)
        return 0;
    uint64_t odd_max = 0;
    const uint64_t fo_flip = g->p_limbs[0] & 1ULL;
    for (uint32_t j = 0; j < n; j++) {
        if (!gh_fill_mark_phase(b, i + j, k + j, g, &w[j],
                                g->rows_limbs +
                                    (size_t)j * GAP_HUNT_MAX_LIMBS))
            return 0;
        uint64_t want = w[0].first_odd_offset ^ (fo_flip & (uint64_t)j);
        if (w[j].first_odd_offset != want) {
            fprintf(stderr, "[GAP_HUNT] rows fill: parity mismatch "
                    "(k=%llu row %u) - failing closed\n",
                    (unsigned long long)(k + j), j);
            return 0;
        }
        if (w[j].odd_size > odd_max)
            odd_max = w[j].odd_size;
    }
    g->res_valid = 0;
    if (!gpu_sieve_mark_rows_from_base(g->sieve, odd_max,
                                       w[0].first_odd_offset, w[0].limbs,
                                       g->p_limbs, g->gpu_limbs, n,
                                       g->primes, g->inv_p,
                                       g->prime_count)) {
        fprintf(stderr, "[GAP_HUNT] fill fail: rows mark (k=%llu i=%u "
                "n=%u)\n", (unsigned long long)k, i, n);
        return 0;
    }
    uint64_t now = 0;
    if (g_host_timing) {
        now = gh_now_us();
        g_ht_mark += now - w[0].ht0;
    }
    for (uint32_t j = 0; j < n; j++) {
        w[j].bitmap = gpu_sieve_row_bitmap(g->sieve, j);
        if (!w[j].bitmap)
            return 0;
        if (g_host_timing) {
            w[j].ht0 = now;
        }
        if (!gh_fill_extract(b, slot, g, &w[j], cum_io))
            return 0;
        if (g_host_timing)
            now = w[j].ht0;
    }
    return 1;
}

/* Fill `q` windows (1, or 2 when the pair path applies) starting at index i,
   each window's k = k + (index - i).  A pair that cannot be marked falls back
   to the per-window path (nothing has been extracted yet). */
static int gh_fill_step(struct gh_batch *b, int slot, uint32_t i, uint64_t k,
                        struct gh_ctx *g, uint32_t *cum_io, uint32_t q) {
    if (g->rows)
        return gh_fill_rows_step(b, slot, i, k, g, cum_io, q);
    if (q == 2) {
        if (gh_fill_pair_step(b, slot, i, k, g, cum_io))
            return 1;
        if (!gh_fill_window_step(b, slot, i, k, g, cum_io))
            return 0;
        return gh_fill_window_step(b, slot, i + 1, k + 1, g, cum_io);
    }
    return gh_fill_window_step(b, slot, i, k, g, cum_io);
}

/* How many windows the next step should fill: 2 when the pair path applies
   (an even flight index so that window i uses bitmap 0 and i+1 bitmap 1, and
   both windows eligible to fold), else 1. */
static uint32_t gh_fill_quantum(const struct gh_ctx *g, uint32_t i,
                                uint64_t k) {
    if (g->rows) {
        uint32_t left = (uint32_t)g_batch - i;
        (void)k;
        return left < g->rows ? left : g->rows;
    }
    if ((i & 1U) != 0 || i + 1 >= (uint32_t)g_batch)
        return 1;
    return gh_fill_pair_ok(g, k) ? 2U : 1U;
}

/* Flight-fill finalization (shared by the serial fill and the prefetch). */
static void gh_fill_finalize(struct gh_batch *b, int slot, uint32_t cum) {
    b->cum[g_batch] = cum;
    b->n_windows = (uint32_t)g_batch;
    b->total = cum;
    b->slot = slot;
}

/* Flight boundary: finalize, make the deferred survivor counts host-visible
   (ONE D2H for the whole flight), sync the sieve stream, and install the
   counts.  In deferred mode a window whose count exceeds its fixed stride
   would have spilled into the NEXT window's offsets, so that is a hard
   fail-closed (never a silent truncation: a dropped survivor is a false gap). */
static int gh_fill_commit(struct gh_batch *b, int slot, uint32_t cum,
                          struct gh_ctx *g) {
    gh_fill_finalize(b, slot, cum);
    if (g->defer_counts &&
        !gpu_sieve_counts_request(g->sieve, (size_t)g_batch))
        return 0;
    /* Deferred mark/extract work of this fill must be drained before the scan
       of this flight starts (the MR gather reads the device candidate buffer
       from the fermat stream, so it must not race the sieve stream's last
       extract).  Once per flight, not per window. */
    if (!gpu_sieve_sync_stream(g->sieve))
        return 0;
    if (g->defer_counts) {
        const unsigned int *hc = gpu_sieve_counts_host(g->sieve);
        if (!hc)
            return 0;
        for (uint32_t i = 0; i < (uint32_t)g_batch; i++) {
            unsigned int c = hc[i];
            if (c & 0x80000000U) {
                fprintf(stderr, "[GAP_HUNT] deferred extract: capacity flag "
                        "on window %u - failing closed\n", i);
                return 0;
            }
            if (c > g->stride) {
                fprintf(stderr, "[GAP_HUNT] deferred extract: window %u has "
                        "%u survivors > stride %u - failing closed\n",
                        i, c, g->stride);
                return 0;
            }
            b->count[i] = c;
        }
    }
    return 1;
}

/* Serial fill of a whole flight (mark + extract, NO scan).  Split out of the
   old gh_batch_fill so the jump2 prefetch can fill the NEXT flight in quanta
   while the current one scans. */
static int gh_fill_only(struct gh_batch *b, int slot, uint64_t k0,
                        struct gh_ctx *g) {
    uint32_t cum = 0;
    for (uint32_t i = 0; i < (uint32_t)g_batch; ) {
        uint32_t q = gh_fill_quantum(g, i, k0 + i);
        if (!gh_fill_step(b, slot, i, k0 + i, g, &cum, q))
            return 0;
        i += q;
    }
    return gh_fill_commit(b, slot, cum, g);
}

/* ── P1: next-flight fill prefetch (2026-10-02) ─────────────────────────
   Measured motivation: at shift507 m10 the per-window cost SUMD to
   fill ~99 us + scan ~194 us (host us/window: mark+extract; the 'submit'
   field is the whole scan), i.e. gh_batch_fill serialized the two.  Filling
   the NEXT flight in bounded quanta between the current round's MR submit
   and its blocking collect hides the fill behind the running MR kernel:
   the fill's mark/extract use the sieve stream + its own bitmap/cand_buf
   (buf = i&1, cand_buf = the TARGET slot), the MR runs on the current
   flight's fermat slot stream -- no shared buffer.  GAP_HUNT_PREFETCH =
   windows per round (default 16, 0 = off -> exact old serial behavior).
   Only active on the jump2 path; every other path is untouched. */
struct gh_prefetch {
    struct gh_batch *b;      /* target flight                        */
    int slot;                /* its fermat/sieve slot                */
    uint64_t k0;             /* first k of the target flight         */
    uint32_t next_i;         /* next window index to fill            */
    uint32_t cum;            /* running candidate count              */
    int done;                /* all windows filled + finalized       */
    int failed;              /* a step failed (fail-closed)          */
};
static struct gh_prefetch g_pref;
static int g_pref_qty = GAP_HUNT_PREFETCH_DEFAULT;
static int g_pref_qty_env = 0;   /* GAP_HUNT_PREFETCH given -> fixed value */
/* Self-tuning quantum (used when GAP_HUNT_PREFETCH is not set).  The fill runs
   inside the current round's submit->collect window, so it has exactly as many
   rounds as the current flight's chain takes to deliver the NEXT flight's K
   windows -- i.e. the fill rate has to be K / rounds-per-flight, and a fixed
   quantum that misses that either starves the pipeline or becomes the round's
   critical path.  The flight's chain length is a property of the chain alone
   (all K windows advance one slice per round, independent of how fast the fill
   feeds them), so it is the one signal that is not self-confirming; the
   completion rate per round is NOT usable for this (it is pinned to the fill
   rate by conservation).
   Measured 2026-10-07 (shift507/p74_lex_m30, m16, interleaved ABBA arms,
   byte-identical emitted sets): the optimum follows K / rounds-per-flight,
   20 (floor, = old default) at K=512 (drain 16.5), 33 at K=1024 (31 rounds,
   +8.1% over a fixed 20), ~66 at K=2048 (66 -> 7894 and 33 -> 7915 vs 7583 at
   a fixed 20).  The 2026-10-02 sweep that picked 20 as the default predates the
   pair-folded fill of 2026-10-06, whose per-round cost structure moved the
   optimum.
   GH_PREF_TUNE_FLIGHTS flights are averaged (a flight's chain length moves with
   the window geometry and drifts with the anchor), and the result is floored at
   GAP_HUNT_PREFETCH_DEFAULT, so a geometry that needs no more than the old
   default keeps the pre-existing behaviour bit for bit. */
static int g_pref_rounds_flight = 0;   /* smoothed chain rounds per flight */
#define GH_PREF_TUNE_FLIGHTS 4
#define GH_PREF_QTY_MAX 512

/* Windows of the next flight to fill per round: the explicit
   GAP_HUNT_PREFETCH value when given (0 = fill disabled), else the estimate. */
static int gh_prefetch_qty(void) {
    if (g_pref_qty_env)
        return g_pref_qty;
    if (g_pref_rounds_flight <= 0)
        return GAP_HUNT_PREFETCH_DEFAULT;
    uint32_t k = g_batch > 0 ? (uint32_t)g_batch : 1U;
    int q = (int)((k + (uint32_t)g_pref_rounds_flight - 1U) /
                  (uint32_t)g_pref_rounds_flight);
    if (q < GAP_HUNT_PREFETCH_DEFAULT)
        q = GAP_HUNT_PREFETCH_DEFAULT;
    if (q > GH_PREF_QTY_MAX)
        q = GH_PREF_QTY_MAX;
    return q;
}

/* One flight's chain finished after `rounds` rounds: fold it into the estimate
   the next flight's fill uses. */
static void gh_prefetch_note_flight(uint32_t rounds) {
    if (rounds == 0)
        return;
    g_pref_rounds_flight = g_pref_rounds_flight > 0
        ? (3 * g_pref_rounds_flight + (int)rounds + 2) / GH_PREF_TUNE_FLIGHTS
        : (int)rounds;
}

/* Fill up to g_pref_qty windows of the prefetch target.  Returns 1 while
   healthy (done included), 0 on failure. */
static int gh_prefetch_step(struct gh_prefetch *pf, struct gh_ctx *g) {
    if (!pf->b || pf->done || pf->failed)
        return !pf->failed;
    const uint32_t qty = (uint32_t)gh_prefetch_qty();
    uint32_t left = qty;
    while (left > 0 && pf->next_i < (uint32_t)g_batch) {
        uint32_t q = gh_fill_quantum(g, pf->next_i, pf->k0 + pf->next_i);
        /* A row block is split freely: clamp it to the round's quantum. */
        if (g->rows && q > left)
            q = left;
        /* Never split a pair across quanta; a quantum that is too small to
           hold one still gets it when nothing has been done yet (the quantum
           is a scheduling knob, not a correctness boundary). */
        if (q > left && left < qty)
            break;
        if (!gh_fill_step(pf->b, pf->slot, pf->next_i, pf->k0 + pf->next_i,
                          g, &pf->cum, q)) {
            pf->failed = 1;
            return 0;
        }
        pf->next_i += q;
        left -= q;
        g_j2_pref_windows += q;
    }
    if (pf->next_i >= (uint32_t)g_batch) {
        /* Flight boundary: commit = finalize + deferred counts + the ONE
           stream sync of this whole flight (mark/extract drain before the
           scan can read the candidate buffer). */
        if (!gh_fill_commit(pf->b, pf->slot, pf->cum, g))
            pf->failed = 1;
        pf->done = 1;
    }    return !pf->failed;
}

/* ── Jump2: chunk-parallel backward search (Kehrig-exact, latency-free) ───
   Same chain semantics as cgbn_jump_scan_kernel_t (parity-exact), but every
   step tests a CHUNK of candidates batched across all windows in one tight
   MR submit, so the cooperative-test latency that killed the serial jump is
   hidden.  Fills b->jump_n/s/e for the existing jump-mode reporter. */
enum { J2_FIND_FIRST = 0, J2_JUMP_BACK = 1, J2_FIND_END = 2, J2_DONE = 3 };

static int gh_jump2_submit_ranges(struct gh_batch *b, int slot,
                                  struct gh_ctx *g, uint8_t *flags,
                                  struct gh_prefetch *pf, const uint32_t *lo,
                                  const uint32_t *hi, const uint32_t *dcum,
                                  uint32_t K, uint32_t total) {
    uint32_t gathered = 0;
    uint64_t rt0 = g_host_timing ? gh_now_us() : 0;
    /* Gather and MR must use the same stream for staging-buffer ordering. */
    if (gpu_fermat_gather_run(g->fermat, slot,
            gpu_sieve_candidate_buffer(g->sieve, slot),
            b->cum, lo, hi, dcum, K, g->fermat_limbs,
            &gathered) != 0 || gathered != total) {
        fprintf(stderr, "[GAP_HUNT] jump2 gather fail: total=%u "
                        "gathered=%u K=%u\n", total, gathered, K);
        return 0;
    }
    uint64_t rt1 = g_host_timing ? gh_now_us() : 0;
    if (gpu_fermat_submit_device(g->fermat, slot,
                                 gpu_fermat_gather_buffer(g->fermat),
                                 (size_t)total) < 0) {
        fprintf(stderr, "[GAP_HUNT] jump2 submit fail: total=%u\n", total);
        return 0;
    }
    uint64_t rt2 = g_host_timing ? gh_now_us() : 0;
    g_j2_tests += total;
    g_j2_rounds++;
    /* Fill the next flight while this round's MR kernel runs. */
    if (pf && !pf->done && !pf->failed) {
        uint64_t p0 = g_host_timing ? gh_now_us() : 0;
        gh_prefetch_step(pf, g);
        if (g_host_timing)
            g_rt_prefetch_us += gh_now_us() - p0;
    }
    uint64_t rt2b = g_host_timing ? gh_now_us() : 0;
    if (gpu_fermat_collect(g->fermat, slot, flags, (size_t)total) < 0) {
        fprintf(stderr, "[GAP_HUNT] jump2 collect fail: total=%u\n", total);
        return 0;
    }
    if (g_host_timing) {
        uint64_t rt3 = gh_now_us();
        g_rt_gather_us += rt1 - rt0;
        g_rt_submit_us += rt2 - rt1;
        g_rt_collect_us += rt3 - rt2b;
    }
    return 1;
}

static uint64_t gh_jump2_threshold(const struct gh_ctx *g,
                                   const mpz_t win_base) {
    uint64_t threshold =
        (uint64_t)ceil(g->min_merit * gh_log_mpz(win_base));
    return threshold < 1 ? 1 : threshold;
}

static int gh_jump2_scan(struct gh_batch *b, int slot, struct gh_ctx *g,
                         uint8_t *flags, struct gh_prefetch *pf) {
    const uint32_t C = (uint32_t)g->jump2_chunk;
    const uint32_t K = b->n_windows;
    if (K == 0)
        return 1;
    if (K > GAP_HUNT_BATCH_MAX)
        return 0;

    /* BEACON-style adaptive wave (GAP_HUNT_JUMP2_WAVE): scan every window in
       GROWING chunks w0, 2*w0, ... capped at C instead of one fixed C-wide
       chunk.  Measured 2026-09-28 at shift1784/m21/K=1024 (dev 3070):
       tests/window 287.8 (C=8) vs 354.5 (C=32), rounds/1k-win 104.5 vs 27.3
       -- a small fixed chunk saves MR tests but pays rounds, a large one the
       other way (the 2026-09-19 mining sweep shows the same flat optimum
       12..20 with 8 and >=24 clearly worse).  The wave buys small near the
       anchor and large far out.  w0 >= C restores fixed-chunk behaviour. */
    const uint32_t w0 = (g_jump2_wave >= 2 && (uint32_t)g_jump2_wave < C)
                            ? (uint32_t)g_jump2_wave : C;

    uint64_t thr[GAP_HUNT_BATCH_MAX];
    uint32_t pidx[GAP_HUNT_BATCH_MAX];
    uint32_t qidx[GAP_HUNT_BATCH_MAX];
    uint8_t  phase[GAP_HUNT_BATCH_MAX];
    uint32_t clo[GAP_HUNT_BATCH_MAX];
    uint32_t chi[GAP_HUNT_BATCH_MAX];
    uint32_t wcur[GAP_HUNT_BATCH_MAX];   /* current wave width per window */

    for (uint32_t i = 0; i < K; i++) {
        /* Reset per-fill record slots: the flight struct is reused across
           fills, and stale jump_s/jump_e pairs from earlier windows were
           re-emitted (with the new win_base) whenever both stale offsets
           happened to be prime in a later window — false gaps whose length
           equals the original record's (the "identical gaps" bug). */
        b->jump_n[i] = 0;
        thr[i] = gh_jump2_threshold(g, b->win_base[i]);
        pidx[i] = UINT32_MAX;
        qidx[i] = UINT32_MAX;
        phase[i] = J2_FIND_FIRST;
        clo[i] = 0;
        chi[i] = b->count[i] < w0 ? b->count[i] : w0;
        wcur[i] = (w0 * 2 < C) ? w0 * 2 : C;
    }

    uint32_t lo[GAP_HUNT_BATCH_MAX], hi[GAP_HUNT_BATCH_MAX];
    uint32_t dcum[GAP_HUNT_BATCH_MAX];
    int any_active = 1;
    uint32_t rounds_flight = 0;
    while (any_active) {
        rounds_flight++;
        uint32_t total = 0;
        for (uint32_t i = 0; i < K; i++) {
            int on = (phase[i] != J2_DONE && chi[i] > clo[i]);
            lo[i] = on ? clo[i] : 0;
            hi[i] = on ? chi[i] : 0;
            dcum[i] = total;
            if (on) {
                uint32_t n = chi[i] - clo[i];
                total += n;
                if (phase[i] == J2_FIND_FIRST) {
                    g_j2_t_ff += n;
                } else if (phase[i] == J2_JUMP_BACK) {
                    g_j2_t_jb += n;
                    g_j2_jb_slices++;
                } else {
                    g_j2_t_fe += n;
                }
            }
        }
        if (total > 0 &&
            !gh_jump2_submit_ranges(b, slot, g, flags, pf, lo, hi, dcum,
                                    K, total))
            return 0;

        any_active = 0;
        for (uint32_t i = 0; i < K; i++) {
            if (phase[i] == J2_DONE)
                continue;
            uint32_t n = (chi[i] > clo[i]) ? chi[i] - clo[i] : 0;
            const uint8_t *fl = flags + dcum[i];
            uint32_t base = clo[i];

            if (phase[i] == J2_FIND_FIRST) {
                uint32_t found = UINT32_MAX;
                for (uint32_t j = 0; j < n; j++)
                    if (fl[j]) { found = base + j; break; }
                if (found != UINT32_MAX) {
                    pidx[i] = found;
                    qidx[i] = gh_jump2_find_q(b, i, found, thr[i]);
                    if (qidx[i] == UINT32_MAX) {
                        phase[i] = J2_DONE;
                    } else {
                        phase[i] = J2_JUMP_BACK;
                        wcur[i] = w0;
                        uint32_t cl = qidx[i] > wcur[i]
                                          ? qidx[i] - wcur[i] : 0;
                        clo[i] = (cl > found + 1) ? cl : found + 1;
                        chi[i] = qidx[i];
                        wcur[i] = (wcur[i] * 2 < C) ? wcur[i] * 2 : C;
                    }
                } else {
                    clo[i] = chi[i];
                    chi[i] = (chi[i] + wcur[i] < b->count[i])
                                 ? chi[i] + wcur[i] : b->count[i];
                    wcur[i] = (wcur[i] * 2 < C) ? wcur[i] * 2 : C;
                    if (clo[i] >= b->count[i])
                        phase[i] = J2_DONE;
                }
            } else if (phase[i] == J2_JUMP_BACK) {
                uint32_t found = UINT32_MAX;
                for (int32_t j = (int32_t)n - 1; j >= 0; j--)
                    if (fl[j]) { found = base + (uint32_t)j; break; }
                if (found != UINT32_MAX) {
                    g_j2_hops++;
                    pidx[i] = found;
                    qidx[i] = gh_jump2_find_q(b, i, found, thr[i]);
                    if (qidx[i] == UINT32_MAX) {
                        phase[i] = J2_DONE;
                    } else {
                        phase[i] = J2_JUMP_BACK;
                        wcur[i] = w0;
                        uint32_t cl = qidx[i] > wcur[i]
                                          ? qidx[i] - wcur[i] : 0;
                        clo[i] = (cl > found + 1) ? cl : found + 1;
                        chi[i] = qidx[i];
                        wcur[i] = (wcur[i] * 2 < C) ? wcur[i] * 2 : C;
                    }
                } else {
                    if (base == pidx[i] + 1) {
                        /* (p, q) fully composite: find the true endpoint. */
                        phase[i] = J2_FIND_END;
                        wcur[i] = w0;
                        clo[i] = qidx[i];
                        chi[i] = (qidx[i] + wcur[i] < b->count[i])
                                     ? qidx[i] + wcur[i] : b->count[i];
                        wcur[i] = (wcur[i] * 2 < C) ? wcur[i] * 2 : C;
                        if (chi[i] <= clo[i])
                            phase[i] = J2_DONE;
                    } else {
                        uint32_t old_lo = base;
                        uint32_t new_lo = (old_lo > pidx[i] + 1 + wcur[i])
                                              ? old_lo - wcur[i] : pidx[i] + 1;
                        chi[i] = old_lo;
                        clo[i] = new_lo;
                        wcur[i] = (wcur[i] * 2 < C) ? wcur[i] * 2 : C;
                        g_j2_jb_ext++;
                    }
                }
            } else { /* J2_FIND_END */
                uint32_t found = UINT32_MAX;
                for (uint32_t j = 0; j < n; j++)
                    if (fl[j]) { found = base + j; break; }
                if (found != UINT32_MAX) {
                    if (b->jump_n[i] >= GAP_HUNT_JUMP_CAP) {
                        g_j2_cap_hits++;
                        fprintf(stderr,
                                "[GAP_HUNT] jump2 pair capacity reached: k=%llu "
                                "i=%u cap=%d pairs/win (chain truncated, walk "
                                "stops; GAP_HUNT_JUMP_CAP is a compile-time "
                                "ceiling)\n",
                                (unsigned long long)b->base_k[i], i,
                                GAP_HUNT_JUMP_CAP);
                        return 0;   /* fail-closed */
                    }
                    if (b->jump_n[i] + 1U > g_j2_max_pairs)
                        g_j2_max_pairs = b->jump_n[i] + 1U;
                    b->jump_s[i][b->jump_n[i]] =
                        (uint32_t)b->win_off[i][pidx[i]];
                    b->jump_e[i][b->jump_n[i]] =
                        (uint32_t)b->win_off[i][found];
                    b->jump_n[i]++;
                    g_j2_emits++;
                    pidx[i] = found;
                    qidx[i] = gh_jump2_find_q(b, i, found, thr[i]);
                    if (qidx[i] == UINT32_MAX) {
                        phase[i] = J2_DONE;
                    } else {
                        phase[i] = J2_JUMP_BACK;
                        wcur[i] = w0;
                        uint32_t cl = qidx[i] > wcur[i]
                                          ? qidx[i] - wcur[i] : 0;
                        clo[i] = (cl > found + 1) ? cl : found + 1;
                        chi[i] = qidx[i];
                        wcur[i] = (wcur[i] * 2 < C) ? wcur[i] * 2 : C;
                    }
                } else {
                    clo[i] = chi[i];
                    chi[i] = (chi[i] + wcur[i] < b->count[i])
                                 ? chi[i] + wcur[i] : b->count[i];
                    wcur[i] = (wcur[i] * 2 < C) ? wcur[i] * 2 : C;
                    if (clo[i] >= b->count[i])
                        phase[i] = J2_DONE;
                }
            }
            if (phase[i] != J2_DONE)
                any_active = 1;
        }
    }
    gh_prefetch_note_flight(rounds_flight);
    return 1;
}

static int gh_center_scan(struct gh_batch *b, int slot, struct gh_ctx *g,
                          uint8_t *flags, struct gh_prefetch *pf) {
    uint32_t K = b->n_windows;
    struct gh_center_state state[GAP_HUNT_BATCH_MAX];
    uint32_t lo[GAP_HUNT_BATCH_MAX], hi[GAP_HUNT_BATCH_MAX];
    uint32_t dcum[GAP_HUNT_BATCH_MAX];
    size_t cap = gpu_fermat_max_batch(g->fermat);
    uint32_t rounds_flight = 0;
    int C = g->jump2_chunk;
    if (K == 0)
        return 1;
    if (K > GAP_HUNT_BATCH_MAX) {
        fprintf(stderr, "[GAP_HUNT] center: too many windows in flight: %u\n", K);
        return 0;
    }
    if (cap == 0) {
        fprintf(stderr, "[GAP_HUNT] center: invalid MR batch capacity\n");
        return 0;
    }
    if (cap > UINT32_MAX)
        cap = UINT32_MAX;
    if ((uint64_t)K * (uint64_t)C > cap) {
        C = (int)(cap / K);
        if (C < 1)
            C = 1;
    }
    int w0 = (g_jump2_wave >= 2 && g_jump2_wave < C)
                 ? g_jump2_wave : C;

    for (uint32_t i = 0; i < K; i++) {
        b->jump_n[i] = 0;
        int rc = gh_center_init(&state[i], b->win_off[i], b->count[i],
                                g->center_offset,
                                gh_jump2_threshold(g, b->win_base[i]),
                                (uint32_t)C, (uint32_t)w0,
                                b->jump_s[i], b->jump_e[i],
                                GAP_HUNT_JUMP_CAP);
        if (rc != GH_CENTER_OK) {
            fprintf(stderr, "[GAP_HUNT] center initialization failed: "
                            "k=%llu result=%d\n",
                    (unsigned long long)b->base_k[i], rc);
            return 0;
        }
    }

    for (;;) {
        uint32_t total = 0;
        int active = 0;
        for (uint32_t i = 0; i < K; i++) {
            dcum[i] = total;
            lo[i] = hi[i] = 0;
            if (state[i].phase == GH_CENTER_DONE)
                continue;
            active = 1;
            lo[i] = state[i].lo;
            hi[i] = state[i].hi;
            if (lo[i] >= hi[i] || hi[i] > b->count[i] ||
                (size_t)(hi[i] - lo[i]) > cap - total) {
                fprintf(stderr, "[GAP_HUNT] center: invalid MR range or "
                                "capacity at k=%llu range=[%u,%u) total=%u\n",
                        (unsigned long long)b->base_k[i], lo[i], hi[i], total);
                return 0;
            }
            uint32_t n = hi[i] - lo[i];
            total += n;
            if (state[i].phase == GH_CENTER_FIND_LEFT ||
                state[i].phase == GH_CENTER_FIND_RIGHT) {
                g_j2_t_ff += n;
            } else if (state[i].phase == GH_CENTER_LEFT_JUMP ||
                       state[i].phase == GH_CENTER_RIGHT_JUMP) {
                g_j2_t_jb += n;
                g_j2_jb_slices++;
            } else {
                g_j2_t_fe += n;
            }
        }
        if (!active)
            break;
        rounds_flight++;
        if (!gh_jump2_submit_ranges(b, slot, g, flags, pf, lo, hi, dcum,
                                    K, total))
            return 0;
        for (uint32_t i = 0; i < K; i++) {
            if (state[i].phase == GH_CENTER_DONE)
                continue;
            int rc = gh_center_accept(&state[i], flags + dcum[i],
                                      hi[i] - lo[i]);
            if (rc != GH_CENTER_OK) {
                if (rc == GH_CENTER_CAPACITY)
                    g_j2_cap_hits++;
                fprintf(stderr, "[GAP_HUNT] center scan failed: k=%llu "
                                "result=%d pair_capacity=%d\n",
                        (unsigned long long)b->base_k[i], rc,
                        GAP_HUNT_JUMP_CAP);
                return 0;
            }
        }
    }
    for (uint32_t i = 0; i < K; i++) {
        b->jump_n[i] = state[i].n_pairs;
        if (state[i].n_pairs > g_j2_max_pairs)
            g_j2_max_pairs = state[i].n_pairs;
        g_j2_emits += state[i].n_pairs;
        g_j2_hops += state[i].hops;
        g_j2_jb_ext += state[i].extensions;
    }
    gh_prefetch_note_flight(rounds_flight);
    return 1;
}

static int gh_batch_fill(struct gh_batch *b, int slot, uint64_t k0,
                         struct gh_ctx *g, uint8_t *flags) {
    if (!gh_fill_only(b, slot, k0, g))
        return 0;
    uint64_t ht_s = g_host_timing ? gh_now_us() : 0;
    if (b->total == 0) {
        if (g->center)
            memset(b->jump_n, 0, b->n_windows * sizeof(b->jump_n[0]));
        return 1;               /* nothing to MR-test; process as empty */
    }
    if (g->jump2) {
        /* Chunk-parallel backward search: exact Kehrig chain semantics but
           each step is one batched MR round across all windows. */
        int ok = g->center ? gh_center_scan(b, slot, g, flags, NULL)
                           : gh_jump2_scan(b, slot, g, flags, NULL);
        if (!ok) {
            fprintf(stderr, "[GAP_HUNT] fill fail: jump2 scan (k0=%llu)\n",
                    (unsigned long long)k0);
            return 0;
        }
        if (g_host_timing) g_ht_submit += gh_now_us() - ht_s;
        return 1;
    }
    if (g->jump) {
        /* Jump mode: per-window serial MR chain on the GPU (Kehrig-style),
           ~1.5 tests per prime instead of all survivors.  Synchronous, so
           the batch is processed immediately (active stays 0). */
        for (uint32_t i = 0; i < (uint32_t)g_batch; i++) {
            g->jump_thresh[i] = (uint64_t)ceil(
                g->min_merit * gh_log_mpz(b->win_base[i]));
            if (g->jump_thresh[i] < 1)
                g->jump_thresh[i] = 1;
        }
        uint64_t *d_batch = gpu_sieve_candidate_buffer(g->sieve, slot);
        const uint64_t *d_offs = gpu_sieve_device_offsets(g->sieve);
        if (!d_offs ||
            gpu_fermat_jump_scan(g->fermat, d_batch, d_offs,
                                 b->count, b->cum, g->jump_thresh,
                                 g->fermat_limbs, (uint32_t)g_batch,
                                 g->jump_gaps, g->jump_n) != 0) {
            fprintf(stderr, "[GAP_HUNT] fill fail: jump scan (k0=%llu)\n",
                    (unsigned long long)k0);
            return 0;
        }
        for (uint32_t i = 0; i < (uint32_t)g_batch; i++) {
            if (g->jump_n[i] > GAP_HUNT_JUMP_CAP) {
                fprintf(stderr, "[GAP_HUNT] fill fail: jump overflow "
                        "(k=%llu i=%u n=%u)\n",
                        (unsigned long long)(k0 + i), i, g->jump_n[i]);
                return 0;       /* fail-closed */
            }
            b->jump_n[i] = g->jump_n[i];
            for (uint32_t jj = 0; jj < b->jump_n[i]; jj++) {
                uint64_t pair = g->jump_gaps[
                    (size_t)i * GAP_HUNT_JUMP_CAP + jj];
                b->jump_s[i][jj] = (uint32_t)(pair >> 32);
                b->jump_e[i][jj] = (uint32_t)pair;
            }
        }
        if (g_host_timing) g_ht_submit += gh_now_us() - ht_s;
        return 1;
    }
    uint64_t *d_batch = gpu_sieve_candidate_buffer(g->sieve, slot);
    if (gpu_fermat_submit_device(g->fermat, slot, d_batch, (size_t)b->total) != 0) {
        fprintf(stderr, "[GAP_HUNT] fill fail: fermat submit "
                "(slot=%d cum=%u k0=%llu)\n", slot, b->total,
                (unsigned long long)k0);
        return 0;
    }
    b->active = 1;
    if (g_host_timing) g_ht_submit += gh_now_us() - ht_s;
    return 1;
}

/* Report one verified gap in `<gap> <merit> <startprime>` format. */
static void gh_report_gap(FILE *out, uint64_t *gaps, double *best,
                          uint64_t gap_u, double merit,
                          const char *start_dec, const char *end_dec) {
    fprintf(stderr,
            "[GAP_HUNT] gap=%llu merit=%.6f start=%s end=%s\n",
            (unsigned long long)gap_u, merit,
            start_dec ? start_dec : "?",
            end_dec ? end_dec : "?");
    if (out) {
        fprintf(out, "%llu %.6f %s\n",
                (unsigned long long)gap_u, merit,
                start_dec ? start_dec : "?");
        fflush(out);
    }
    if (merit > *best)
        *best = merit;
    (*gaps)++;
}

/* Chain consecutive primes within each window of a collected flight,
   report every BPSW-verified gap with merit >= min_merit in the
   `<gap> <merit> <startprime>` format, and advance the counters.
   Merit is the TRUE record merit: gap / ln(start).
   QUARTER_CLASS: only pairs inside the all-class back region are true
   consecutive pairs (reported directly); every other qualifying pair is
   resolved on demand — its interior is mini-sieved in the hidden classes
   (CRT template as prefilter) and the emitted true gaps are reported. */
static void gh_batch_process(struct gh_batch *b, const uint8_t *flags,
                             const struct gap_hunt_config *cfg,
                             const struct gh_ctx *g,
                             uint64_t *windows,
                             uint64_t *gaps, double *best,
                             FILE *out, mpz_t p1, mpz_t p2,
                             mpz_t last_prime, int *have_last) {
    if (g->jump || g->jump2) {
        /* Jump mode: the device walk already certified the chains; only
           BPSW-verify the reported endpoints and emit (the walk tests the
           same MR2 the batch path uses, so the gap set is identical). */
        for (uint32_t i = 0; i < b->n_windows; i++) {
            for (uint32_t jj = 0; jj < b->jump_n[i]; jj++) {
                uint64_t off_s = b->jump_s[i][jj];
                uint64_t off_e = b->jump_e[i][jj];
                mpz_set(p1, b->win_base[i]);
                mpz_add_ui(p1, p1, off_s);
                mpz_set(p2, b->win_base[i]);
                mpz_add_ui(p2, p2, off_e);
                double merit = (double)(off_e - off_s) / gh_log_mpz(p1);
                if (merit < cfg->min_merit)
                    continue;   /* exact gate (threshold was on wb) */
                if (baillie_psw_test(p1) && baillie_psw_test(p2)) {
                    char *sd = mpz_get_str(NULL, 10, p1);
                    char *ed = mpz_get_str(NULL, 10, p2);
                    gh_report_gap(out, gaps, best,
                                  (uint64_t)(off_e - off_s), merit,
                                  sd, ed);
                    free(sd);
                    free(ed);
                }
            }
        }
        *windows += b->n_windows;
        return;
    }
    for (uint32_t i = 0; i < b->n_windows; i++) {
        /* Windows are P apart (NOT contiguous): chain only within the
           window; its first prime has an unknown predecessor. */
        *have_last = 0;
        uint64_t prev_off = 0;
        /* Bounded dump hook (diagnostics only).  GHDBG_DUMP_K=<k> writes EVERY
           candidate (index, offset, MR verdict) of windows k .. k+RANGE-1
           (GHDBG_DUMP_RANGE, default 1) into GHDBG_DUMP_FILE (default
           /tmp/ghdump_<k>.txt), hard-capped at GHDUMP_CAP lines PER WINDOW.
           That is what a missed gap must be diagnosed with: is the endpoint
           absent from the candidate list, or present with a wrong flag?
           A range > 1 feeds offline chain simulations with a real corpus. */
        const char *dump_k_env = getenv("GHDBG_DUMP_K");
        FILE *dump_fp = NULL;
        long dump_lines = 0;
        unsigned long long dump_range = 1;
        if (dump_k_env && dump_k_env[0]) {
            const char *dr = getenv("GHDBG_DUMP_RANGE");
            if (dr && dr[0]) {
                dump_range = strtoull(dr, NULL, 10);
                if (dump_range < 1)
                    dump_range = 1;
            }
        }
        if (dump_k_env && dump_k_env[0] &&
            b->base_k[i] >= strtoull(dump_k_env, NULL, 10) &&
            b->base_k[i] < strtoull(dump_k_env, NULL, 10) + dump_range) {
            const char *df = getenv("GHDBG_DUMP_FILE");
            char dpath[512];
            if (!df || !df[0]) {
                snprintf(dpath, sizeof(dpath), "/tmp/ghdump_%s.txt", dump_k_env);
                df = dpath;
            }
            dump_fp = fopen(df, "a");
            if (dump_fp)
                fprintf(dump_fp, "[GHDUMP] win k=%llu count=%u\n",
                        (unsigned long long)b->base_k[i], b->count[i]);
        }
        for (uint32_t j = 0; j < b->count[i]; j++) {
            uint8_t is_prime = flags[b->cum[i] + j];
            if (dump_fp && dump_lines < GHDUMP_CAP) {
                fprintf(dump_fp, "[GHDUMP]   j=%u off=%llu prime=%u\n", j,
                        (unsigned long long)b->win_off[i][j], is_prime);
                dump_lines++;
            }
            if (!is_prime)
                continue;
            uint64_t off = b->win_off[i][j];
            if (dump_fp && dump_lines < GHDUMP_CAP) {
                fprintf(dump_fp, "[GHDUMP]   prime off=%llu\n",
                        (unsigned long long)off);
                dump_lines++;
            }
            mpz_set(p1, b->win_base[i]);
            mpz_add_ui(p1, p1, off);
            if (*have_last) {
                mpz_sub(p2, p1, last_prime);
                /* True merit (record convention): gap / ln(start). */
                double merit = mpz_get_d(p2) / gh_log_mpz(last_prime);
                if (merit >= cfg->min_merit) {
                    int direct = !g->quarter ||
                        (prev_off < g->region_start &&
                         off < g->region_start) ||
                        (prev_off >= g->tail_start &&
                         off >= g->tail_start);
                    if (direct) {
                        if (baillie_psw_test(p1) &&
                            baillie_psw_test(last_prime)) {
                            if (getenv("GAPDEBUG")) {
                                fprintf(stderr,
                                        "[GHDBG] k=%llu off_prev=%llu "
                                        "off=%llu direct=1\n",
                                        (unsigned long long)b->base_k[i],
                                        (unsigned long long)prev_off,
                                        (unsigned long long)off);
                            }
                            char *sd = mpz_get_str(NULL, 10, last_prime);
                            char *ed = mpz_get_str(NULL, 10, p1);
                            gh_report_gap(out, gaps, best,
                                          (uint64_t)mpz_get_ui(p2), merit,
                                          sd, ed);
                            free(sd);
                            free(ed);
                        }
                    } else {
                        /* Visible pair over the covered region: resolve the
                           hidden classes in the interior, BPSW the emitted
                           endpoints, report the true gaps. */
                        struct gap_result *res = NULL;
                        uint32_t rc = 0;
                        const struct halfclass_tpl *t =
                            (g->quarter && b->base_even[i]) ? &g->tpl : NULL;
                        if (halfclass_resolve_gap_ex(
                                b->win_base[i], prev_off, off,
                                g->owned_limit, cfg->min_merit,
                                t, &res, &rc) && rc > 0) {
                            if (getenv("GAPDEBUG")) {
                                fprintf(stderr,
                                        "[QHDBG] k=%llu base_even=%u "
                                        "off_a=%llu off_b=%llu emitted=%u\n",
                                        (unsigned long long)b->base_k[i],
                                        (unsigned)b->base_even[i],
                                        (unsigned long long)prev_off,
                                        (unsigned long long)off, rc);
                            }
                            mpz_t rs, re;
                            mpz_init(rs);
                            mpz_init(re);
                            for (uint32_t r = 0; r < rc; r++) {
                                if (getenv("GAPDEBUG")) {
                                    fprintf(stderr,
                                            "[GHDBG] k=%llu off_p1=%llu "
                                            "off_p2=%llu direct=0\n",
                                            (unsigned long long)b->base_k[i],
                                            (unsigned long long)res[r].offset_p1,
                                            (unsigned long long)res[r].offset_p2);
                                }
                                mpz_set(rs, b->win_base[i]);
                                mpz_add_ui(rs, rs, res[r].offset_p1);
                                mpz_set(re, b->win_base[i]);
                                mpz_add_ui(re, re, res[r].offset_p2);
                                double tm =
                                    (double)res[r].gap_length /
                                    gh_log_mpz(rs);
                                if (baillie_psw_test(rs) &&
                                    baillie_psw_test(re)) {
                                    char *sd = mpz_get_str(NULL, 10, rs);
                                    char *ed = mpz_get_str(NULL, 10, re);
                                    gh_report_gap(out, gaps, best,
                                                  res[r].gap_length, tm,
                                                  sd, ed);
                                    free(sd);
                                    free(ed);
                                }
                            }
                            mpz_clear(rs);
                            mpz_clear(re);
                            gap_detection_free_results(res);
                        }
                    }
                }
            }
            mpz_set(last_prime, p1);
            *have_last = 1;
            prev_off = off;
        }
        if (dump_fp) {
            fprintf(dump_fp, "[GHDUMP] end (lines=%ld, cap=%d)\n",
                    dump_lines, GHDUMP_CAP);
            fclose(dump_fp);
            dump_fp = NULL;
        }
        (*windows)++;
    }
}
#endif /* WITH_CUDA (helpers) */

#ifdef WITH_CUDA   /* uses GAP_HUNT_JUMP_CAP and is only called
                      from the CUDA branch of gap_hunt_run */
/* Startup advisory for the jump/jump2 per-window pair ceiling.  The chain takes
   at most ~2 x odd_interval_size / thr steps (offsets are in ODD units, thr is
   in ADDERS), measured slack 2-4.6x, so this is an upper bound rather than a
   prediction.  Warning when the bound passes cap/2 turns "the walk dies after
   hours" into an announcement before the first window. */
static void gh_jump_capacity_advisory(double min_merit, double thr,
                                      double odd_span) {
    if (!(thr > 0.0) || odd_span <= 0.0)
        return;
    double est = 2.0 * odd_span / thr;
    if (est <= (double)GAP_HUNT_JUMP_CAP / 2.0)
        return;
    fprintf(stderr,
            "[GAP_HUNT] WARNING: min-merit %.4f gives a step threshold of %.0f "
            "adders over a %.0f-offset window, i.e. up to ~%.0f chain pairs per "
            "window against a capacity of %d. If any window exceeds it the walk "
            "STOPS (fail-closed). Raise --gap-hunt-min-merit, or rebuild with a "
            "larger GAP_HUNT_JUMP_CAP.\n",
            min_merit, thr, odd_span, est, GAP_HUNT_JUMP_CAP);
}
#endif /* WITH_CUDA (jump capacity advisory) */

int gap_hunt_run(const struct gap_hunt_config *cfg) {
#ifndef WITH_CUDA
    (void)cfg;
    fprintf(stderr, "[GAP_HUNT] requires a WITH_CUDA build\n");
    return 1;
#else
    if (!cfg || !cfg->crt_file)
        return 1;

    /* Runtime K (GAP_HUNT_BATCH env): windows per accumulated MR batch. */
    int batch_pinned = 0;
    {
        const char *kb = getenv("GAP_HUNT_BATCH");
        if (kb && kb[0]) {
            int v = atoi(kb);
            if (v >= 1 && v <= GAP_HUNT_BATCH_MAX) {
                g_batch = v;
                batch_pinned = 1;
            }
            else if (v > GAP_HUNT_BATCH_MAX)
                fprintf(stderr,
                        "[GAP_HUNT] GAP_HUNT_BATCH=%d exceeds the compile-time "
                        "ceiling %d -> using %d (K>%d is measured to buy nothing "
                        "on this walk and the buffers are sized by this cap; "
                        "raise GAP_HUNT_BATCH_MAX to experiment)\n",
                        v, GAP_HUNT_BATCH_MAX, GAP_HUNT_BATCH_MAX,
                        GAP_HUNT_BATCH_MAX);
        }
        const char *qv = getenv("GAP_HUNT_QUARTER");
        if (qv && qv[0] && atoi(qv) > 0)
            g_quarter = 1;
        const char *km = getenv("GAP_HUNT_KMAX");
        if (km && km[0])
            g_kmax = strtoull(km, NULL, 10);
        const char *jv = getenv("GAP_HUNT_JUMP");
        if (jv && jv[0] && atoi(jv) > 0)
            g_jump = 1;
        /* GAP_HUNT_JUMP2 (chunk-parallel Kehrig chain) is ON by default since
           2026-09-15: measured +169% at shift507 (888 -> 2386 win/s) and +300%
           at shift1017 (170 -> 677 win/s) vs the full-scan batch walk, with
           byte-identical gap sets (parity verified at 507/998/1017 and by
           test_gap_hunt).  GAP_HUNT_JUMP2=0 restores the full-scan walk. */
        const char *j2v = getenv("GAP_HUNT_JUMP2");
        if (j2v && j2v[0] && atoi(j2v) <= 0)
            g_jump2 = 0;
        else
            g_jump2 = 1;
        const char *cv = getenv("GAP_HUNT_CENTER");
        g_center = 0;
        if (cv) {
            if (strcmp(cv, "1") == 0)
                g_center = 1;
            else if (strcmp(cv, "0") != 0) {
                fprintf(stderr, "[GAP_HUNT] GAP_HUNT_CENTER must be 0 or 1\n");
                return 1;
            }
        }
        if (g_center &&
            (!g_jump2 || g_jump || g_quarter ||
             (j2v && j2v[0] && strcmp(j2v, "1") != 0) ||
             (jv && jv[0] && strcmp(jv, "0") != 0) ||
             (qv && qv[0] && strcmp(qv, "0") != 0))) {
            fprintf(stderr, "[GAP_HUNT] GAP_HUNT_CENTER=1 requires "
                            "GAP_HUNT_JUMP2=1, GAP_HUNT_JUMP=0, and "
                            "GAP_HUNT_QUARTER=0\n");
            return 1;
        }
        /* QUARTER resolves hidden classes only on the batch (full-scan) path;
           the jump chains walk the visible-class candidates and report their
           chain gaps directly, i.e. NOT true gaps (measured: shift450 K=51200
           min-merit 14 with jump2 on emitted 19,846 "gaps", all failing
           nextprime(start) == end).  Quarter therefore forces the batch walk. */
        if (g_quarter && (g_jump2 || g_jump)) {
            fprintf(stderr, "[GAP_HUNT] GAP_HUNT_QUARTER=1: jump chains do not "
                            "resolve hidden classes -> GAP_HUNT_JUMP/JUMP2 "
                            "disabled (batch walk)\n");
            g_jump2 = 0;
            g_jump = 0;
        }
        const char *j2c = getenv("GAP_HUNT_JUMP2_CHUNK");
        if (j2c && j2c[0]) {
            int c = atoi(j2c);
            if (c >= 8 && c <= 512)
                g_jump2_chunk = c;
        }
        /* GAP_HUNT_JUMP2_WAVE = first chunk width of the adaptive wave
           (default 8; 0 forces the fixed chunk; >= the cap is fixed too). */
        const char *j2w = getenv("GAP_HUNT_JUMP2_WAVE");
        if (j2w && j2w[0]) {
            int w = atoi(j2w);
            if (w >= 0 && w <= 512)
                g_jump2_wave = w;
        }
        /* GAP_HUNT_PREFETCH = windows of the NEXT flight filled per round
           (0 disables -> the old serial fill+scan).  Unset = self-tuning: the
           quantum follows the flight's measured chain length (gh_prefetch_qty). */
        const char *j2p = getenv("GAP_HUNT_PREFETCH");
        if (j2p && j2p[0]) {
            int pp = atoi(j2p);
            if (pp >= 0 && pp <= GH_PREF_QTY_MAX) {
                g_pref_qty = pp;
                g_pref_qty_env = 1;
            }
        }
        /* GAP_HUNT_PAIR=0 disables the two-window fill round (kept as a
           parity/rollback knob: the pair mark is bit-exact per
           tools/bench_hunt_mark.cu, and on/off must emit identical records). */
        const char *pfv = getenv("GAP_HUNT_PAIR");
        if (pfv && pfv[0] && atoi(pfv) <= 0)
            g_pair_fill = 0;
        /* GAP_HUNT_MARK_SLOTS = dense-marking chunk in odd slots (0 = auto,
           see g_hunt_mark_slots). */
        const char *msv = getenv("GAP_HUNT_MARK_SLOTS");
        if (msv && msv[0]) {
            int v = atoi(msv);
            if (v >= 64 && v <= 4096)
                g_hunt_mark_slots = v;
        }
    }

    /* GAP_HUNT_RESIDUE_INCR = amortize base mod p across the CRT-periodic
       walk.  Values: 0 = off (full reduction per window); 1 = per-window
       step (one add per prime per window); 2 = folded m-step (WS-A2: the
       cache stays anchored and the mark kernels compute cache + m*step
       themselves - no residue kernel per window; re-anchored automatically
       when m would exceed the device limit).  DEFAULT 2 since 2026-10-03:
       byte-parity proven across modes 0/1/2 and mode 2 vs mode 1 measured
       +2.3% at 1784/m21 32M (wash elsewhere, never negative); it is also
       what makes the deep sieve pay (+7.6% at 32M on 1784 vs the full
       path).
       GAP_HUNT_RESIDUE_CHECK = recompute+compare every N amortized windows
       as a desync guard (stops the walk fail-closed on any mismatch);
       default OFF (debug/soak only). */
    int residue_incr = 2;
    uint64_t residue_check = 0;
    {
        const char *ri = getenv("GAP_HUNT_RESIDUE_INCR");
        if (ri && ri[0]) {
            int v = atoi(ri);
            if (v >= 0 && v <= 2) residue_incr = v;
        }
        const char *rc = getenv("GAP_HUNT_RESIDUE_CHECK");
        if (rc && rc[0]) {
            long v = strtol(rc, NULL, 10);
            if (v > 0) residue_check = (uint64_t)v;
        }
    }

    struct crt_runtime rt;
    if (!crt_runtime_load(&rt, cfg->crt_file)) {
        fprintf(stderr, "[GAP_HUNT] failed to load CRT file: %s\n",
                cfg->crt_file);
        return 1;
    }
    double logbase = (256.0 + (double)rt.shift) * log(2.0);
    /* ---- windows per MR flight (2026-12-01) ------------------------------
       A bigger flight pays when a window is expensive: the per-round fixed
       cost and the fill/scan overlap amortise over more windows, and the
       longer MR round hides the next fill.  Measured at the post-trim scan
       geometry, ABBA passes, identical gap sets: shift450/p67 m16 K=1024
       12238 win/s vs 2048 12218 / 4096 12006 (1024 is best there);
       shift720/p98 m16 1024 4466 vs 2048 4936 / 4096 4965 (+11.2%);
       shift1017/p130 m10 1024 1230 vs 2048 1361 / 4096 1429-1440 (+16.5%).
       So the default follows logbase and GAP_HUNT_BATCH still pins it. */
    if (!batch_pinned) {
        if (logbase >= 800.0)
            g_batch = 4096;
        else if (logbase >= 600.0)
            g_batch = 2048;
    }
    /* ---- scan length (2026-12-01) ---------------------------------------
       The scan is [b_k - back_limit, b_k - back_limit + interval).  Only the
       designed region [1, gap_target) of the window is prime-poor; the rest
       of the file's 2*gap_target window is covered at the natural density.
       Measured (devbox 3070, fixed k ranges, 102400-81920 windows/arm): the
       second half of that window plus the old 24*logbase extension carried
       2-8% of the qualifying gaps for 23-58% of the work, so the scan is now

           scan = gap_target + 18*logbase     (auto, the default)
           scan = 2*gap_target + 24*logbase   (GAP_HUNT_GEOM=legacy)

       i.e. the designed region plus 18 spacings of room for a gap to END in,
       and nothing past that.  18 is the measured compromise: at shift1017/p130
       90% of gap ends lie within gap_target+13 spacings and the m>=16-19
       events within +16.  Aggressive trims (the designed region alone,
       GAP_HUNT_SCAN=gap_target) reach 1.5-1.6x but cost that tail - a merit-17
       gap starting late in the designed region can no longer close (1 of 5
       m>=16 events survived), so it is NOT the default.  The 18-spacing rule
       in turn kept 100% of the m>=14 tail (81920 windows: 12 gaps at m>=18,
       3 at m>=20, top merit 24.1 - all identical to legacy, emitted set a
       strict subset) at 1.32-1.47x the gaps/s.  See the README section
       "GAP_HUNT - scan length".  GAP_HUNT_SCAN=<n> overrides the span (both
       modes), GAP_HUNT_EXT=<logbase units> adds an extension past the span
       (default 0, 24 in legacy mode). */
    int legacy_geom = 0;
    {
        const char *gv = getenv("GAP_HUNT_GEOM");
        if (gv && gv[0]) {
            if (strcmp(gv, "legacy") == 0)
                legacy_geom = 1;
            else if (strcmp(gv, "auto") != 0) {
                fprintf(stderr, "[GAP_HUNT] GAP_HUNT_GEOM must be auto or "
                                "legacy (got %s)\n", gv);
                crt_runtime_free(&rt);
                return 1;
            }
        }
    }
    uint64_t back_limit = (uint64_t)ceil(2.0 * logbase);
    if (back_limit < 4096)
        back_limit = 4096;
    if (back_limit & 1ULL)
        back_limit++;
    uint64_t margin = (uint64_t)ceil(2.0 * logbase);
    uint64_t scan = rt.window;
    if (!legacy_geom) {
        /* room = how far past the designed region a gap may END.  Measured
           (shift1017/p130): 90% of ends lie within gap_target+13 spacings,
           the m>=16-19 events within +16, and the 24-spacing extension past
           the 2*gap_target window carries only 3.6% of gaps at mean merit
           10.8 (max 12.9) for 27% of the work.  18 spacings keeps 100% of the
           measured m>=14 tail at ~59% of the old interval. */
        uint64_t room = (uint64_t)ceil(18.0 * logbase);
        uint64_t need = (uint64_t)ceil(cfg->min_merit * logbase) + margin;
        scan = rt.gap_target + room;
        if (need > scan)
            scan = need;
    }
    {
        const char *sv = getenv("GAP_HUNT_SCAN");
        if (sv && sv[0]) {
            uint64_t v = strtoull(sv, NULL, 10);
            if (v < 1024 || v > 4 * rt.window) {
                fprintf(stderr, "[GAP_HUNT] GAP_HUNT_SCAN=%s out of range "
                        "(1024..%llu)\n", sv,
                        (unsigned long long)(4 * rt.window));
                crt_runtime_free(&rt);
                return 1;
            }
            scan = v;
        }
    }
    if (!crt_runtime_set_window(&rt, scan)) {
        fprintf(stderr, "[GAP_HUNT] template build failed for scan=%llu\n",
                (unsigned long long)scan);
        crt_runtime_free(&rt);
        return 1;
    }
    uint64_t interval = back_limit + rt.window;
    {
        double ext_mult = legacy_geom ? 24.0 : 0.0;
        const char *ev = getenv("GAP_HUNT_EXT");
        if (ev && ev[0]) {
            double v = atof(ev);
            if (v < 0.0 || v > 64.0) {
                fprintf(stderr, "[GAP_HUNT] GAP_HUNT_EXT=%s out of range "
                        "(0..64 logbase units)\n", ev);
                crt_runtime_free(&rt);
                return 1;
            }
            ext_mult = v;
        }
        interval += (uint64_t)(ext_mult * logbase);
    }
    if (g_quarter) {
        halfclass_set_quarter(1);
        if (!crt_runtime_build_template(&rt)) {
            fprintf(stderr, "[GAP_HUNT] template build failed\n");
            crt_runtime_free(&rt);
            return 1;
        }
    }
    uint64_t odd_interval_size = interval >> 1;

    /* Anchor: default 2^(255+shift) — half the file's candidate width, so
       merit uses the file-consistent logbase.  Override with
       --gap-hunt-start (any hex anchor works; alignment is recomputed). */
    mpz_t target, b0, P, p1, p2, last_prime;
    mpz_init(target);
    if (cfg->start_hex && cfg->start_hex[0]) {
        if (mpz_set_str(target, cfg->start_hex, 16) != 0) {
            fprintf(stderr, "[GAP_HUNT] bad --gap-hunt-start hex\n");
            crt_runtime_free(&rt);
            return 1;
        }
    } else {
        mpz_set_ui(target, 1);
        mpz_mul_2exp(target, target, 255U + rt.shift);
    }
    mpz_inits(b0, P, p1, p2, last_prime, NULL);
    mpz_set(P, rt.primorial);
    if (!align_anchor(b0, target, &rt)) {
        fprintf(stderr, "[GAP_HUNT] CRT alignment failed\n");
        mpz_clears(target, b0, P, p1, p2, last_prime, NULL);
        crt_runtime_free(&rt);
        return 1;
    }
    /* Geometry dump (GAPDEBUG=1): window k covers
       [b0 + k*P - back_limit, b0 + k*P - back_limit + interval), so a
       reported start prime maps back with k = (p + back_limit - b0) / P.
       Needed to reproduce a specific window from its emitted gap. */
    if (getenv("GAPDEBUG")) {
        char *b0s = mpz_get_str(NULL, 10, b0);
        char *ps = mpz_get_str(NULL, 10, P);
        fprintf(stderr, "[GHDBG] geometry: back_limit=%llu interval=%llu "
                        "window=%llu n_primes=%u shift=%u\n",
                (unsigned long long)back_limit,
                (unsigned long long)interval,
                (unsigned long long)rt.window, rt.n_primes, rt.shift);
        fprintf(stderr, "[GHDBG] b0=%s\n", b0s);
        fprintf(stderr, "[GHDBG] P=%s\n", ps);
        free(b0s);
        free(ps);
    }

    /* GAP_HUNT_TIMING=1 must also turn on the gpu_sieve CUDA-event accounting,
       which is armed at gpu_sieve_init() below, so it has to be exported
       BEFORE that init (otherwise the kernel line reports zeros while the
       host line reports real numbers). */
    {
        const char *ht = getenv("GAP_HUNT_TIMING");
        if (ht && ht[0] && ht[0] != '0') {
            setenv("GPU_SIEVE_TIMING", "1", 1);
        }
    }

    /* Deep-sieve prime table (same engine the miner uses). */
    uint32_t sieve_primes = cfg->sieve_primes ? cfg->sieve_primes : 2000000U;
    struct sieve_core sieve;
    memset(&sieve, 0, sizeof(sieve));
    if (!sieve_core_init_window(&sieve, interval, sieve_primes)) {
        fprintf(stderr, "[GAP_HUNT] sieve init failed\n");
        mpz_clears(target, b0, P, p1, p2, last_prime, NULL);
        crt_runtime_free(&rt);
        return 1;
    }

    /* GPU contexts. */
    struct gpu_adapter *gpu = gpu_adapter_init(cfg->device);
    struct gpu_fermat_ctx *fermat = NULL;
    struct gpu_sieve_ctx *gpu_sieve = NULL;
    int gpu_limbs = 0;
    uint64_t *base_limbs = NULL;
    if (!gpu) {
        fprintf(stderr, "[GAP_HUNT] GPU adapter init failed\n");
        sieve_core_free(&sieve);
        mpz_clears(target, b0, P, p1, p2, last_prime, NULL);
        crt_runtime_free(&rt);
        return 1;
    }
    {
        uint64_t last_k = UINT64_MAX;
        if (g_kmax && g_kmax < UINT64_MAX - GAP_HUNT_BATCH_MAX)
            last_k = g_kmax + GAP_HUNT_BATCH_MAX;
        mpz_t bound, extra;
        mpz_inits(bound, extra, NULL);
        mpz_import(bound, 1, -1, sizeof(last_k), 0, 0, &last_k);
        mpz_mul(bound, bound, P);
        mpz_add(bound, bound, b0);
        mpz_import(extra, 1, -1, sizeof(interval), 0, 0, &interval);
        mpz_add(bound, bound, extra);
        size_t bits = mpz_sizeinbase(bound, 2);
        uint64_t nominal = 256ULL + rt.shift;
        if (bits < nominal) bits = (size_t)nominal;
        if (bits > (size_t)GPU_NLIMBS * 64U) {
            fprintf(stderr,
                    "[GAP_HUNT] walk may exceed the %u-bit GPU limit; "
                    "it will stop before an out-of-range window\n",
                    (unsigned)GPU_NLIMBS * 64U);
            bits = (size_t)GPU_NLIMBS * 64U;
        }
        mpz_clears(bound, extra, NULL);
        gpu_adapter_set_candidate_bits(gpu, (uint32_t)bits);
    }
    gpu_limbs = gpu_adapter_get_limbs(gpu);
    fermat = gpu_adapter_get_fermat_ctx(gpu);
    if (gpu_limbs <= 0 || !fermat) {
        fprintf(stderr, "[GAP_HUNT] GPU Fermat setup failed\n");
        gpu_adapter_free(gpu);
        sieve_core_free(&sieve);
        mpz_clears(target, b0, P, p1, p2, last_prime, NULL);
        crt_runtime_free(&rt);
        return 1;
    }
    gpu_sieve = gpu_sieve_init(cfg->device, sieve.small_primes_count,
                               odd_interval_size);
    if (!gpu_sieve) {
        fprintf(stderr, "[GAP_HUNT] GPU sieve init failed\n");
        gpu_adapter_free(gpu);
        sieve_core_free(&sieve);
        mpz_clears(target, b0, P, p1, p2, last_prime, NULL);
        crt_runtime_free(&rt);
        return 1;
    }
    /* Fill pipeline (2026-10-05): the walk chain is mark(window i) ->
       extract(window i) on the sieve stream, and per-window the two calls cost
       TWO host round trips (one stream sync each) that the GPU waits out -- the
       measured handicap of the --gap-hunt fill (mark 49 us + extract 43 us of
       kernel against 118-120 us of wall at shift258/m24, i.e. ~25 us/window of
       bubbles, while MR at 55 us/window rides in the shadow of it).  In this
       mode the mark does not sync and the extract syncs once instead of twice;
       the flight fill already ends in gpu_sieve_sync_stream() (see
       gh_fill_finalize users), which is what makes the device candidate buffer
       safe to hand to the MR gather on the fermat stream. */
    gpu_sieve_set_fill_pipeline(gpu_sieve, 1);
    /* Size the batch to the CARD (same policy as the mining chain): the
       candidate buffers cost 2 x cap x K x limbs x 8 B + cap x K x 8 B with
       cap from the measured-density rule, and the old one-slot-per-odd-position
       sizing is what used to refuse K=512 on an 8 GB card.  Halving to fit
       beats a cudaMalloc failure, which stops the walk (and beats the old
       "lower GAP_HUNT_BATCH by hand" advice).  DEFAULT 1024 since 2026-09-21
       (was 512): measured on the dev 3070 at shift998 p128_covermax_m40,
       min-merit 20, ABBA 40 s arms: K=128 773 win/s -> K=512 971-1019 ->
       **K=1024 1025 win/s (+32.5%)**. */
    uint64_t cap_est = gpu_sieve_cand_cap_estimate(odd_interval_size);
    /* GPU_EXTRACT_CAND_CAP pins the sieve's initial per-window capacity; size
       the flight (and the vram_est banner) from it too, or a deliberately
       smaller cap would still be counted at the estimate here and the flight
       halved. */
    {
        const char *cc_env = getenv("GPU_EXTRACT_CAND_CAP");
        if (cc_env && cc_env[0]) {
            long cv = strtol(cc_env, NULL, 10);
            if (cv > 0 && (uint64_t)cv < cap_est) cap_est = (uint64_t)cv;
        }
    }
    if (gpu_limbs > 0) {
        uint64_t per_k = cap_est * (2U * (uint64_t)gpu_limbs * 8U + 8U);
        size_t vfree = 0;
        size_t reserve = (size_t)256U << 20;
        if (per_k > 0 && gpu_sieve_mem_info(gpu_sieve, &vfree, NULL) == 0 &&
            vfree > reserve) {
            size_t avail = vfree - reserve;
            int fit = g_batch;
            while (fit > 128 && (uint64_t)fit > avail / per_k)
                fit /= 2;
            if (fit != g_batch) {
                fprintf(stderr,
                        "[GAP_HUNT] GAP_HUNT_BATCH %d -> %d (candidate "
                        "buffers need %.0f MiB at K=%d but only %.0f MiB is "
                        "free)\n",
                        g_batch, fit,
                        (double)(per_k * (uint64_t)g_batch) /
                            (1024.0 * 1024.0),
                        g_batch, (double)vfree / (1024.0 * 1024.0));
                g_batch = fit;
            }
        }
    }
    gpu_sieve_set_extract_accum(gpu_sieve, (uint32_t)g_batch);
    if (g_jump) {
        if (gpu_fermat_jump_alloc(fermat, (uint32_t)g_batch,
                                  GAP_HUNT_JUMP_CAP) != 0) {
            fprintf(stderr, "[GAP_HUNT] jump buffer alloc failed\n");
            free(base_limbs);
            gpu_sieve_destroy(gpu_sieve);
            gpu_adapter_free(gpu);
            sieve_core_free(&sieve);
            mpz_clears(target, b0, P, p1, p2, last_prime, NULL);
            crt_runtime_free(&rt);
            return 1;
        }
    }
    if (g_jump2) {
        if (gpu_fermat_gather_alloc(fermat, (uint32_t)g_batch,
                                    (uint32_t)g_jump2_chunk,
                                    gpu_fermat_get_limbs(fermat)) != 0) {
            fprintf(stderr, "[GAP_HUNT] jump2 gather alloc failed\n");
            free(base_limbs);
            gpu_sieve_destroy(gpu_sieve);
            gpu_adapter_free(gpu);
            sieve_core_free(&sieve);
            mpz_clears(target, b0, P, p1, p2, last_prime, NULL);
            crt_runtime_free(&rt);
            return 1;
        }
    }
    base_limbs = (uint64_t *)calloc((size_t)gpu_limbs, sizeof(uint64_t));
    /* Host candidate arrays: the SAME survivor-density rule the device
       buffers use.  This used to be `sieve.candidate_capacity` = one entry per
       ADDER in the window (69,538 at shift998) where a window has ~4,300
       survivors -> ~16x over-allocation, i.e. 1.2 GB of host RAM per walker at
       K=1024, which was the real limit on stacking walkers. */
    size_t win_cap = (size_t)gpu_sieve_cand_cap_estimate(odd_interval_size);
    /* Batch/round guard: one chain round submits up to g_batch x survivors
       candidates and the MR context must hold them -- the fill fails closed
       otherwise.  The bound comes from the CONTEXT (gpu_fermat_max_batch),
       never from the compile-time macro: on 2026-09-17 a stale gpu_adapter.o
       still carried the old 160000 while this file guarded against the newer
       320000, so every oversize batch was truncated silently and its tail
       windows lost their verdicts (the full-scan miss investigated that day).
       NOTE: win_cap is the per-window CAPACITY (an upper bound), not the
       survivor count; clamping with it would shrink the batch to a handful of
       windows (measured: batch 6 at shift507, 3 at shift1017 -> 420 and
       67 win/s).  Use the observed survivor density instead: a CRT cover
       leaves ~1/8 of the odd slots as survivors, so odd_interval_size/8 is a
       realistic estimate with margin, and the hard `cum + nc > cap` check in
       the fill remains the final guard. */
    uint64_t cap_real = 0;   /* real per-submit cap of the MR context */
    uint64_t cum_cap = 0;    /* bound on the window-major candidate index */
    {
        uint64_t est = (uint64_t)(odd_interval_size / 8U);
        cap_real = (uint64_t)gpu_fermat_max_batch(fermat);
        if (cap_real == 0)
            cap_real = GPU_ADAPTER_MAX_BATCH;
        if (est < 1) est = 1;
        /* The chain paths never submit the window-major head batch: jump2
           gathers K x chunk candidates per round and the serial jump walks one
           window at a time.  Their only bound is the capacity of the flags and
           offsets arrays (g_batch x win_cap), so the MR cap must NOT shrink
           their batch.  Only the plain path submits the head batch whole and
           is therefore auto-reduced to fit the MR context. */
        int head_batch = !(g_jump2 || g_jump);
        if (head_batch && (uint64_t)g_batch * est > cap_real) {
            int nb = (int)(cap_real / est);
            if (nb < 1) nb = 1;
            if (nb != g_batch) {
                fprintf(stderr, "[GAP_HUNT] batch reduced %d -> %d "
                                "(est survivors/window=%llu, mrcap=%llu; "
                                "chain modes avoid this bound)\n",
                        g_batch, nb, (unsigned long long)est,
                        (unsigned long long)cap_real);
                g_batch = nb;
            }
        }
        cum_cap = head_batch ? cap_real
                             : (uint64_t)g_batch * (uint64_t)win_cap;
        /* Pin the sieve to the allocation above (see the note on win_cap). */
        gpu_sieve_set_cand_cap_limit(gpu_sieve, cum_cap);
    }
    uint64_t *offsets = (uint64_t *)malloc(
        2U * (size_t)g_batch * win_cap * sizeof(uint64_t));
    /* Pin the offset slices (GAP_HUNT_PIN_OFFSETS=0 disables): the fill copies
       survivor offsets to host memory once per window and, in fill-pipeline
       mode, deliberately leaves those copies in flight, so a pageable
       destination serialises them through the driver's staging path.
       MEASURED 2026-10-29 (the note this comment used to point at did not
       exist): dev RTX 3070, shift720_p98_lex_m40, K=2048, min-merit 40,
       ABBA order, alternating, three pairs of 55 s arms --
         pin ON   6993.6 / 6866.2 / 6863.9   (mean 6908)
         pin OFF  6662.7 / 6620.0 / 6610.9   (mean 6631)
       i.e. **+4.2%**, and EVERY pin-ON run finishes above EVERY pin-OFF run
       (min 6863.9 vs max 6662.7), so the sign does not depend on picking a
       rep.  A single pair measured anywhere from +1.9% to +4.6% depending on
       machine drift - use pairs, not single runs.  The default is therefore
       justified and this is not a free knob to flip back.  The price is
       ~2 x K x win_cap x 8 B of non-pageable RAM, which is why it stays
       switchable for small-RAM hosts. */
    {
        const char *pin_env = getenv("GAP_HUNT_PIN_OFFSETS");
        int want_pin = !(pin_env && pin_env[0] == '0');
        if (want_pin && offsets &&
            !gpu_sieve_pin_host(offsets,
                                2U * (size_t)g_batch * win_cap *
                                    sizeof(uint64_t)))
            fprintf(stderr, "[GAP_HUNT] note: offsets buffer stays pageable "
                            "(pin failed)\n");
    }
    uint8_t *flags = (uint8_t *)malloc(
        (size_t)g_batch * win_cap);
    if (!base_limbs || !offsets || !flags) {
        fprintf(stderr, "[GAP_HUNT] host buffers failed\n");
        free(base_limbs);
        free(offsets);
        free(flags);
        gpu_sieve_destroy(gpu_sieve);
        gpu_adapter_free(gpu);
        sieve_core_free(&sieve);
        mpz_clears(target, b0, P, p1, p2, last_prime, NULL);
        crt_runtime_free(&rt);
        return 1;
    }

    /* Residue amortization init (plan WS-A): export P once and cache
       step_mod_p = P mod p on the device.  Any failure disables the mode
       and leaves the walk on the proven full per-window reduction. */
    uint64_t *p_limbs = NULL;
    uint64_t res_m_limit = 0;
    if (residue_incr) {
        size_t pbits = mpz_sizeinbase(P, 2);
        size_t plimbs = (pbits + 63U) / 64U;
        if (plimbs < 1) plimbs = 1;
        if (plimbs <= (size_t)gpu_limbs) {
            p_limbs = (uint64_t *)calloc((size_t)gpu_limbs,
                                         sizeof(uint64_t));
        }
        if (p_limbs) {
            size_t pexp = 0;
            mpz_export(p_limbs, &pexp, -1, sizeof(uint64_t), 0, 0, P);
        }
        if (!p_limbs) {
            fprintf(stderr, "[GAP_HUNT] residue incr disabled: P needs "
                    "%zu > %d limbs\n", plimbs, gpu_limbs);
            residue_incr = 0;
        } else if (!gpu_sieve_set_residue_step(gpu_sieve, p_limbs,
                                               gpu_limbs,
                                               sieve.small_primes,
                                               sieve.inv_p,
                                               sieve.small_primes_count)) {
            fprintf(stderr, "[GAP_HUNT] residue incr disabled: "
                    "gpu_sieve_set_residue_step failed\n");
            free(p_limbs);
            p_limbs = NULL;
            residue_incr = 0;
        } else {
            res_m_limit = gpu_sieve_residue_m_limit(gpu_sieve);
        }
    }

    uint64_t k = 0;
    int have_last = 0;
    /* last_prime is saved in the state file only for diagnostics; it is
       NOT restored across runs (windows are non-contiguous). */
    load_state(cfg->state_path, &k, last_prime, &have_last);
    have_last = 0;

    FILE *out = NULL;
    if (cfg->out_path && cfg->out_path[0]) {
        out = fopen(cfg->out_path, "a");
        if (!out)
            fprintf(stderr, "[GAP_HUNT] cannot open out file %s\n",
                    cfg->out_path);
    }

    /* Persistent handlers tolerate repeated SIGINT/SIGTERM deliveries while
       the current flight drains. For timeout(1), use --foreground: some
       versions escalate the process-group signal before the drain completes. */
    {
#ifdef _WIN32
        /* No sigaction on Windows; the MS CRT keeps a SIGINT handler
           installed for console Ctrl+C, which is all this needs. */
        signal(SIGINT, on_signal);
        signal(SIGTERM, on_signal);
#else
        struct sigaction sa;
        memset(&sa, 0, sizeof(sa));
        sa.sa_handler = on_signal;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        sigaction(SIGINT, &sa, NULL);
        sigaction(SIGTERM, &sa, NULL);
#endif
    }

    fprintf(stderr,
            "[GAP_HUNT] walk: shift=%u n_primes=%u P bits=%.0f window=%llu "
            "sieve=%u batch=%d mrcap=%llu cumcap=%llu vram_est=%lluMB quarter=%d "
            "jump=%d "
            "jump2=%d "
            "center=%d "
            "jump2_chunk=%d "
            "jump2_wave=%d "
            "prefetch=%d "
            "prefetch_auto=%d "
            "residue_incr=%d "
            "kmax=%llu min_merit=%.6f "
            "k0=%llu device=%d\n",            rt.shift, rt.n_primes,
            (double)mpz_sizeinbase(P, 2),
            (unsigned long long)rt.window, sieve_primes, g_batch,
            (unsigned long long)cap_real, (unsigned long long)cum_cap,
            /* Real candidate-buffer cost: the buffers hold SURVIVORS, and the
               sieve sizes them from the measured density (max(4096,
               odd_interval/8) at the first window, then 4x the measured
               count), not one slot per odd position.  The old formula here
               over-estimated by ~8x, which mattered operationally: it is what
               told the fleet not to stack a second walker. */
            (unsigned long long)(2U * cap_est *
                                 (uint64_t)g_batch *
                                 (uint64_t)gpu_fermat_get_limbs(fermat) * 8U /
                                 1000000U),
            g_quarter,
            g_jump, g_jump2, g_center, g_jump2_chunk, g_jump2_wave, g_pref_qty,
            !g_pref_qty_env,
            residue_incr,
            (unsigned long long)g_kmax, cfg->min_merit,
            (unsigned long long)k, cfg->device);

    /* A low merit threshold is a legitimate lever (more gaps, more records per
       hour), but it also makes the per-window chain longer.  Say so BEFORE the
       walk starts rather than letting the pair ceiling kill it hours in. */
    if (g_jump2 || g_jump) {
        double ln_base = gh_log_mpz(b0);
        if (ln_base > 0.0) {
            gh_jump_capacity_advisory(cfg->min_merit,
                                      cfg->min_merit * ln_base,
                                      (double)odd_interval_size);
        }
    }

    uint64_t windows = 0, gaps_reported = 0;
    double best_merit = 0.0;

    /* Walk-rate timing (monotonic): the periodic line reports the
       instantaneous windows/s since the last save and the average since
       the walk started. */
    struct timespec t0, t_last;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    t_last = t0;
    uint64_t win_last = 0;

    /* Optional per-stage GPU accounting on the periodic line
       (GPU_SIEVE_TIMING=1).  Mark/extract come from the gpu_sieve CUDA events,
       MR from the fermat context events; all three are cumulative counters, so
       the tick prints the DELTA divided by the windows in the tick -> us/window
       and the share of the tick's wall time.  Diagnostics only: off by default
       so production walk rates are not perturbed. */
    const char *stage_timing_env = getenv("GPU_SIEVE_TIMING");
    int stage_timing = (stage_timing_env && stage_timing_env[0] &&
                        stage_timing_env[0] != '0') ? 1 : 0;
    /* GAP_HUNT_TIMING=1 turns on BOTH the GPU kernel line and the host stage
       line (host stages alone cannot explain a walk rate without them). */
    const char *host_timing_env = getenv("GAP_HUNT_TIMING");
    if (host_timing_env && host_timing_env[0] && host_timing_env[0] != '0') {
        g_host_timing = 1;
        stage_timing = 1;
    }
    uint64_t acc_mark_prev = 0, acc_ext_prev = 0, acc_mr_prev = 0;
    uint64_t acc_res_prev = 0;
    if (stage_timing) {
        acc_mark_prev = gpu_sieve_accounted_mark_us(gpu_sieve);
        acc_ext_prev = gpu_sieve_accounted_extract_us(gpu_sieve);
        acc_mr_prev = gpu_fermat_accounted_us(fermat);
    }

    /* Two alternating flights (fermat slots 0/1).  STATIC, not stack: with
       GAP_HUNT_BATCH_MAX=4096 each struct is ~12 MB (jump_s/jump_e/jump_gaps
       are [MAX][GAP_HUNT_JUMP_CAP]) and the default 8 MB thread stack would
       overflow.  One walker per process, so static is safe. */
    static struct gh_batch A, B;
    gh_batch_init(&A);
    gh_batch_init(&B);
    /* STATIC for the same reason as A/B: gh_ctx carries
       jump_gaps[GAP_HUNT_BATCH_MAX * GAP_HUNT_JUMP_CAP] (8.4 MB at
       GAP_HUNT_BATCH_MAX=8192, 4.2 MB at 4096), which overflows the default
       8 MB thread stack once the batch cap is raised. */
    static struct gh_ctx g;
    memset(&g, 0, sizeof(g));
    g.sieve = gpu_sieve;
    g.fermat = fermat;
    g.fermat_limbs = gpu_fermat_get_limbs(fermat);
    g.gpu_limbs = gpu_limbs;
    g.base_limbs = base_limbs;
    g.capacity = (uint64_t)sieve.candidate_capacity;
    g.cap = cum_cap;
    g.interval = interval;
    g.odd_interval_size = odd_interval_size;
    g.back_limit = back_limit;
    g.primes = sieve.small_primes;
    g.inv_p = sieve.inv_p;
    g.prime_count = sieve.small_primes_count;
    mpz_init(g.bk);
    mpz_init(g.wb);
    mpz_init(g.b0);
    mpz_init(g.P);
    mpz_set(g.b0, b0);
    mpz_set(g.P, P);
    g.quarter = g_quarter;
    g.jump = g_jump;
    g.jump2 = g_jump2;
    g.center = g_center;
    g.center_offset = back_limit + rt.gap_target / 2U;
    g.jump2_chunk = g_jump2_chunk;
    g.min_merit = cfg->min_merit;
    g.residue_incr = residue_incr;
    g.residue_check = residue_check;
    g.p_limbs = p_limbs;
    g.res_m_limit = res_m_limit;
    g.region_start = g_quarter ? back_limit : 0;
    g.tail_start = back_limit + rt.window;
    g.owned_limit = interval;   /* the whole scan is ours */
    if (g_quarter) {
        g.tpl.bits = rt.template;
        g.tpl.words = rt.template_words;
        g.tpl.base_off = (int64_t)back_limit;
        g.tpl.window = rt.window;
    } else {
        memset(&g.tpl, 0, sizeof(g.tpl));
    }

    for (int i = 0; i < g_batch; i++) {
        A.win_off[i] = offsets + (size_t)i * win_cap;
        B.win_off[i] =
            offsets + ((size_t)g_batch + (size_t)i) * win_cap;
    }

    /* Deferred per-window survivor counts (GAP_HUNT_DEFER_COUNT=1 enables).
       The fill needs each window's survivor count only to place the NEXT
       window's survivors, so with a FIXED stride the placement is known up
       front and the per-window sync disappears: all K extracts run back to
       back and the counts are read back once per flight.

       DEFAULT OFF: measured 2026-10-25 over three interleaved ABBA blocks at
       shift720/p98/m40, K=2048 -- +1.6%, -5.7% (bulk-copy variant) and -0.3%
       respectively, while arms of the SAME configuration varied by up to 5.7%.
       The mechanism is hidden host work, not wasted time: with the syncs gone
       the host side drops from 140 to 49.5 us/window and the WALL does not
       move, because that work was already overlapped with GPU work.  Batching
       the offset copy into one 76 MB D2H per flight made it clearly worse (the
       copy lands in the scan's critical path).  Keep the mode for a geometry
       where the HOST is the bottleneck (slower CPU, or a GPU fast enough that
       the 4.8 MB prime-table streaming per window stops dominating).

       Requirements when enabled: the host stride must equal the device's
       per-window capacity (both come from gpu_sieve_cand_cap_estimate, and
       right-sizing is skipped in this mode), and the window must be extracted
       in ONE range (quarter mode issues a second extract per window). */
    {
        const char *dv = getenv("GAP_HUNT_DEFER_COUNT");
        int want = (dv && dv[0] && dv[0] != '0');
        if (want && g_quarter) {
            fprintf(stderr, "[GAP_HUNT] note: deferred counts are off in "
                            "quarter mode\n");
        } else if (want) {
            gpu_sieve_set_cand_cap(gpu_sieve, (uint64_t)win_cap);
            if (!gpu_sieve_defer_prepare(gpu_sieve, (size_t)g_batch)) {
                fprintf(stderr, "[GAP_HUNT] note: deferred counts unavailable "
                                "(device count array alloc failed)\n");
            } else if (gpu_sieve_cand_cap_per_window(gpu_sieve) !=
                       (uint64_t)win_cap) {
                fprintf(stderr, "[GAP_HUNT] note: deferred counts off "
                                "(device capacity %llu != host stride %zu)\n",
                        (unsigned long long)
                            gpu_sieve_cand_cap_per_window(gpu_sieve),
                        win_cap);
            } else if ((uint64_t)win_cap * (uint64_t)g_batch > g.cap) {
                fprintf(stderr, "[GAP_HUNT] note: deferred counts off "
                                "(stride x K exceeds the candidate cap)\n");
            } else {
                g.defer_counts = 1;
                g.stride = (uint32_t)win_cap;
                fprintf(stderr, "[GAP_HUNT] deferred survivor counts ON "
                                "(stride=%u slots/window, one count readback "
                                "per %d-window flight)\n",
                        g.stride, g_batch);
            }
        }
    }

    /* Row-walk fill (GAP_HUNT_ROWS=R, default 64, 0 = old pair/mw fill): see
       gh_fill_rows_step.  Needs the cached CRT step (p_limbs) and no residue
       check (that verifies the anchored mode-2 cache, which rows bypass).
       Measured 2026-12-04 on an RTX 3070, ABBA, emitted gap sets
       byte-identical to ROWS=0 in every arm: shift450/p67 m16 K=1024
       11.9k -> 13.1k win/s (+10%; the fill was the round's critical path),
       shift720/p98 +2%, shift1017/p130 +1% (MR-bound);
       re-measured after the extract clip fix: 12.23k -> 13.08k (+7%).
       R is clamped to the prefetch quantum per round; forcing larger quanta
       (GAP_HUNT_PREFETCH=96/256 with R=128/256) starved the MR and lost. */
    {
        const char *rv = getenv("GAP_HUNT_ROWS");
        long rows = (rv && rv[0]) ? strtol(rv, NULL, 10) : 64;
        if (rows > GAP_HUNT_ROWS_MAX)
            rows = GAP_HUNT_ROWS_MAX;
        if (rows > 0 && (!p_limbs || residue_check ||
                         g.gpu_limbs > GAP_HUNT_MAX_LIMBS)) {
            fprintf(stderr, "[GAP_HUNT] note: row-walk fill off (needs the "
                            "cached CRT step and no residue check)\n");
            rows = 0;
        }
        if (rows > 0) {
            g.rows_limbs = (uint64_t *)calloc((size_t)rows *
                                                  GAP_HUNT_MAX_LIMBS,
                                              sizeof(uint64_t));
            if (!g.rows_limbs) {
                fprintf(stderr, "[GAP_HUNT] note: row-walk fill off "
                                "(alloc failed)\n");
                rows = 0;
            } else {
                g.rows = (uint32_t)rows;
                fprintf(stderr, "[GAP_HUNT] row-walk fill ON (up to %u "
                                "windows per rows mark)\n", g.rows);
            }
        }
    }

    uint64_t next_k = k;
    uint64_t last_save = windows;
    struct gh_batch *fls[2] = { &A, &B };
    int turn = 0;
    int exit_status = 0;
    uint64_t failure_k = next_k;

    /* Alternate the two fermat slots so one flight's host processing
       overlaps the other flight's in-flight MR kernel. */
    while (!g_stop) {
        struct gh_batch *fl = fls[turn];

        if (fl->active) {
            if (gpu_fermat_collect(fermat, fl->slot, flags,
                                   (size_t)fl->total) < 0) {
                fprintf(stderr, "[GAP_HUNT] GPU collect failed\n");
                exit_status = 1;
                failure_k = fl->base_k[0];
                break;
            }
            uint64_t ht_p = g_host_timing ? gh_now_us() : 0;
            gh_batch_process(fl, flags, cfg, &g, &windows,
                             &gaps_reported, &best_merit, out,
                             p1, p2, last_prime, &have_last);
            if (g_host_timing) g_ht_process += gh_now_us() - ht_p;
            fl->active = 0;
            fl->n_windows = 0;
            fl->total = 0;
        }

        /* Refill and resubmit this flight so it is in flight while the other
           is collected next; empty batches (cum==0) process inline.
           P1 (2026-10-02): on the jump2 path the NEXT flight is filled in
           bounded quanta between this flight's MR submit and collect (see
           gh_jump2_scan), so fill and scan stop serializing.  GAP_HUNT_
           PREFETCH=0 restores the old serial fill+scan. */
        if (g.jump2) {
            int filled_now = 0;
            if (g_pref.b == fl) {
                /* Prefetched while the previous flight scanned. */
                while (!g_pref.done && !g_pref.failed)
                    gh_prefetch_step(&g_pref, &g);
                if (g_pref.failed) {
                    exit_status = 1;
                    failure_k = g_pref.k0;
                    break;      /* the failing step printed the reason */
                }
                g_pref.b = NULL;
                filled_now = 1;
            } else if (!g_stop && !(g_kmax && next_k >= g_kmax)) {
                if (next_k > UINT64_MAX - (uint64_t)g_batch) {
                    fprintf(stderr, "[GAP_HUNT] window index would overflow\n");
                    exit_status = 1;
                    failure_k = next_k;
                    break;
                }
                if (!gh_fill_only(fl, turn, next_k, &g)) {
                    fprintf(stderr,
                            "[GAP_HUNT] batch fill failed (k=%llu)\n",
                            (unsigned long long)next_k);
                    exit_status = 1;
                    failure_k = next_k;
                    break;
                }
                next_k += (uint64_t)g_batch;
                filled_now = 1;
            } else if (!g_pref.b && A.n_windows == 0 && B.n_windows == 0) {
                g_stop = 1;     /* KMAX reached and both flights drained */
            }
            struct gh_prefetch *pf = NULL;
            if (filled_now && !g_stop && gh_prefetch_qty() > 0 &&
                !(g_kmax && next_k >= g_kmax) &&
                next_k <= UINT64_MAX - (uint64_t)g_batch) {
                g_pref.b = fls[turn ^ 1];
                g_pref.slot = turn ^ 1;
                g_pref.k0 = next_k;
                g_pref.next_i = 0;
                g_pref.cum = 0;
                g_pref.done = 0;
                g_pref.failed = 0;
                next_k += (uint64_t)g_batch;
                pf = &g_pref;
            }
            if (filled_now) {
                int ok = 1;
                if (fl->total > 0)
                    ok = g.center ? gh_center_scan(fl, turn, &g, flags, pf)
                                  : gh_jump2_scan(fl, turn, &g, flags, pf);
                else if (g.center)
                    memset(fl->jump_n, 0,
                           fl->n_windows * sizeof(fl->jump_n[0]));
                if (!ok) {
                    fprintf(stderr,
                            "[GAP_HUNT] batch fill failed (k=%llu)\n",
                            (unsigned long long)fl->base_k[0]);
                    exit_status = 1;
                    failure_k = fl->base_k[0];
                    break;
                }
                if (pf && !g_pref.done) {
                    /* Empty flight: no rounds to hide the prefetch behind;
                       finish it serially (rare, keeps the pipeline simple). */
                    while (!g_pref.done && !g_pref.failed)
                        gh_prefetch_step(&g_pref, &g);
                    if (g_pref.failed) {
                        exit_status = 1;
                        failure_k = fl->base_k[0];
                        break;
                    }
                }
                gh_batch_process(fl, flags, cfg, &g, &windows,
                                 &gaps_reported, &best_merit, out,
                                 p1, p2, last_prime, &have_last);
                fl->n_windows = 0;
            }
        } else if (!g_stop && !(g_kmax && next_k >= g_kmax)) {
            if (next_k > UINT64_MAX - (uint64_t)g_batch) {
                fprintf(stderr, "[GAP_HUNT] window index would overflow\n");
                exit_status = 1;
                failure_k = next_k;
                break;
            }
            if (!gh_batch_fill(fl, turn, next_k, &g, flags)) {
                fprintf(stderr, "[GAP_HUNT] batch fill failed (k=%llu)\n",
                        (unsigned long long)next_k);
                exit_status = 1;
                failure_k = next_k;
                break;
            }
            next_k += (uint64_t)g_batch;
            if (!fl->active) {
                gh_batch_process(fl, flags, cfg, &g, &windows,
                                 &gaps_reported, &best_merit, out,
                                 p1, p2, last_prime, &have_last);
                fl->n_windows = 0;
            }
        } else if (!A.active && !B.active) {
            g_stop = 1;         /* KMAX reached and both flights drained */
        }

        if (windows - last_save >= 1024ULL) {
            struct timespec tn;
            clock_gettime(CLOCK_MONOTONIC, &tn);
            double dt_avg = (double)(tn.tv_sec - t0.tv_sec) +
                            (double)(tn.tv_nsec - t0.tv_nsec) * 1e-9;
            double dt_now = (double)(tn.tv_sec - t_last.tv_sec) +
                            (double)(tn.tv_nsec - t_last.tv_nsec) * 1e-9;
            double win_s_now =
                dt_now > 0.0 ? (double)(windows - win_last) / dt_now : 0.0;
            double win_s_avg =
                dt_avg > 0.0 ? (double)windows / dt_avg : 0.0;
            uint64_t dw_tick = windows - win_last;   /* windows in THIS tick */
            t_last = tn;
            win_last = windows;
            /* CONSERVATIVE WATERMARK: a flight that is still in the air has
               been FILLED but not yet COLLECTED, so its windows are not in the
               output file yet.  Saving next_k here would claim them as done and
               a hard kill (SIGKILL/OOM/power, i.e. anything that skips the
               drain below) would then skip up to g_batch windows forever.
               Save the oldest unprocessed window instead: after a hard kill the
               walk redoes at most one batch, which is harmless (the same gaps
               are re-emitted), while a skip is a lost lottery ticket. */
            uint64_t k_safe = next_k;
            if (A.active && A.base_k[0] < k_safe)
                k_safe = A.base_k[0];
            if (B.active && B.base_k[0] < k_safe)
                k_safe = B.base_k[0];
            /* P1: a prefetched-but-unscanned flight is FILLED yet its windows
               are not processed (not counted in `windows`): after a hard kill
               it must be redone, so the watermark is its k0. */
            if (g.jump2 && g_pref.b &&
                (g_pref.next_i > 0 || g_pref.done) &&
                g_pref.k0 < k_safe)
                k_safe = g_pref.k0;
            if (getenv("GAPDEBUG"))
                fprintf(stderr, "[GAPDEBUG] watermark next_k=%llu "
                        "A(act=%d n=%u k0=%llu) B(act=%d n=%u k0=%llu) "
                        "-> k_safe=%llu\n",
                        (unsigned long long)next_k, A.active, A.n_windows,
                        (unsigned long long)A.base_k[0],
                        B.active, B.n_windows,
                        (unsigned long long)B.base_k[0],
                        (unsigned long long)k_safe);
            if (save_state(cfg->state_path, k_safe, last_prime, have_last) != 0) {
                fprintf(stderr, "[GAP_HUNT] failed to save periodic state\n");
                exit_status = 1;
                failure_k = k_safe;
                break;
            }
            last_save = windows;
            fprintf(stderr,
                    "[GAP_HUNT] k=%llu windows=%llu gaps=%llu best_merit=%.6f "
                    "win_s=%.1f win_s_avg=%.1f jump2_pairs_max=%u/%d "
                    "cap_hits=%llu\n",
                    (unsigned long long)next_k,
                    (unsigned long long)windows,
                    (unsigned long long)gaps_reported, best_merit,
                    win_s_now, win_s_avg,
                    g_j2_max_pairs, GAP_HUNT_JUMP_CAP,
                    (unsigned long long)g_j2_cap_hits);
            if (stage_timing) {
                uint64_t dw = dw_tick;
                uint64_t mark_now = gpu_sieve_accounted_mark_us(gpu_sieve);
                uint64_t ext_now = gpu_sieve_accounted_extract_us(gpu_sieve);
                uint64_t res_now = gpu_sieve_accounted_residues_us(gpu_sieve);
                uint64_t mr_now = gpu_fermat_accounted_us(fermat);
                double per_win = 1e6 / (win_s_now > 0.0 ? win_s_now : 1.0);
                double m_us = dw ? (double)(mark_now - acc_mark_prev) / (double)dw : 0.0;
                double e_us = dw ? (double)(ext_now - acc_ext_prev) / (double)dw : 0.0;
                double s_us = dw ? (double)(res_now - acc_res_prev) / (double)dw : 0.0;
                double r_us = dw ? (double)(mr_now - acc_mr_prev) / (double)dw : 0.0;
                fprintf(stderr,
                        "[GAP_HUNT] stage us/window: total=%.0f mark=%.2f "
                        "extract=%.2f resid=%.2f mr=%.2f (mark=%.0f%% "
                        "extract=%.0f%% resid=%.0f%% mr=%.0f%%; totals "
                        "mark=%llu extract=%llu resid=%llu mr=%llu us)\n",
                        per_win, m_us, e_us, s_us, r_us,
                        per_win > 0 ? 100.0 * m_us / per_win : 0.0,
                        per_win > 0 ? 100.0 * e_us / per_win : 0.0,
                        per_win > 0 ? 100.0 * s_us / per_win : 0.0,
                        per_win > 0 ? 100.0 * r_us / per_win : 0.0,
                        (unsigned long long)mark_now,
                        (unsigned long long)ext_now,
                        (unsigned long long)res_now,
                        (unsigned long long)mr_now);
                acc_mark_prev = mark_now;
                acc_ext_prev = ext_now;
                acc_res_prev = res_now;
                acc_mr_prev = mr_now;
            }
            if (g_host_timing) {
                uint64_t dw = dw_tick;
                double setup = dw ? (double)g_ht_setup / (double)dw : 0.0;
                double mk = dw ? (double)g_ht_mark / (double)dw : 0.0;
                double ex = dw ? (double)g_ht_extract / (double)dw : 0.0;
                double sb = dw ? (double)g_ht_submit / (double)dw : 0.0;
                double pr = dw ? (double)g_ht_process / (double)dw : 0.0;
                double per_win = 1e6 / (win_s_now > 0.0 ? win_s_now : 1.0);
                fprintf(stderr,
                        "[GAP_HUNT] host us/window: total=%.0f setup=%.1f "
                        "mark=%.1f extract=%.1f submit=%.1f detect=%.1f "
                        "(%.0f%% host; GAP_HUNT_TIMING)\n",
                        per_win, setup, mk, ex, sb, pr,
                        per_win > 0
                            ? 100.0 * (setup + mk + ex + sb + pr) / per_win
                            : 0.0);
                g_ht_setup = g_ht_mark = g_ht_extract = g_ht_submit =
                    g_ht_process = 0;
            }
            if (stage_timing) {
                uint64_t dw = dw_tick;
                uint64_t rounds_tick = g_j2_rounds;
                fprintf(stderr,
                        "[GAP_HUNT] chain: tests/window=%.1f "
                        "(ff=%.1f jb=%.1f fe=%.1f) "
                        "rounds/1k-win=%.1f prefetch/1k-win=%.1f "
                        "pref-qty=%d "
                        "hops/1k=%.1f emits/1k=%.1f "
                        "jb-slices/hop=%.2f jb-tests/slice=%.1f ext/hop=%.2f "
                        "(jump2 only)\n",
                        dw ? (double)g_j2_tests / (double)dw : 0.0,
                        dw ? (double)g_j2_t_ff / (double)dw : 0.0,
                        dw ? (double)g_j2_t_jb / (double)dw : 0.0,
                        dw ? (double)g_j2_t_fe / (double)dw : 0.0,
                        dw ? 1000.0 * (double)rounds_tick / (double)dw : 0.0,
                        dw ? 1000.0 * (double)g_j2_pref_windows / (double)dw : 0.0,
                        gh_prefetch_qty(),
                        dw ? 1000.0 * (double)g_j2_hops / (double)dw : 0.0,
                        dw ? 1000.0 * (double)g_j2_emits / (double)dw : 0.0,
                        g_j2_hops ? (double)g_j2_jb_slices / (double)g_j2_hops : 0.0,
                        g_j2_jb_slices ? (double)g_j2_t_jb / (double)g_j2_jb_slices : 0.0,
                        g_j2_hops ? (double)g_j2_jb_ext / (double)g_j2_hops : 0.0);
                if (g_host_timing && rounds_tick > 0) {
                    fprintf(stderr,
                            "[GAP_HUNT] round us (mean of %llu): "
                            "gather=%.1f submit=%.1f collect=%.1f "
                            "prefetch=%.1f total=%.1f\n",
                            (unsigned long long)rounds_tick,
                            (double)g_rt_gather_us / (double)rounds_tick,
                            (double)g_rt_submit_us / (double)rounds_tick,
                            (double)g_rt_collect_us / (double)rounds_tick,
                            (double)g_rt_prefetch_us / (double)rounds_tick,
                            (double)(g_rt_gather_us + g_rt_submit_us +
                                     g_rt_collect_us + g_rt_prefetch_us) /
                                (double)rounds_tick);
                }
                g_j2_tests = 0;
                g_j2_rounds = 0;
                g_j2_pref_windows = 0;
                g_j2_t_ff = g_j2_t_jb = g_j2_t_fe = 0;
                g_j2_hops = 0;
                g_j2_emits = 0;
                g_j2_jb_slices = 0;
                g_j2_jb_ext = 0;
                g_rt_gather_us = g_rt_submit_us = g_rt_collect_us = 0;
                g_rt_prefetch_us = 0;
            }
        }

        turn ^= 1;
    }

    /* A failed or reserved flight must be replayed, not checkpointed past. */
    uint64_t save_k = exit_status ? failure_k : next_k;
    if (g_pref.b && g_pref.k0 < save_k)
        save_k = g_pref.k0;

    /* Drain the in-flight flights so no window is lost. */
    if (A.active) {
        if (gpu_fermat_collect(fermat, A.slot, flags, (size_t)A.total) >= 0)
            gh_batch_process(&A, flags, cfg, &g, &windows,
                             &gaps_reported, &best_merit, out,
                             p1, p2, last_prime, &have_last);
        else {
            fprintf(stderr, "[GAP_HUNT] GPU collect failed during drain\n");
            if (A.base_k[0] < save_k) save_k = A.base_k[0];
            exit_status = 1;
        }
        A.active = 0;
    }
    if (B.active) {
        if (gpu_fermat_collect(fermat, B.slot, flags, (size_t)B.total) >= 0)
            gh_batch_process(&B, flags, cfg, &g, &windows,
                             &gaps_reported, &best_merit, out,
                             p1, p2, last_prime, &have_last);
        else {
            fprintf(stderr, "[GAP_HUNT] GPU collect failed during drain\n");
            if (B.base_k[0] < save_k) save_k = B.base_k[0];
            exit_status = 1;
        }
        B.active = 0;
    }
    gh_batch_clear(&A);
    gh_batch_clear(&B);
    mpz_clears(g.bk, g.wb, g.b0, g.P, NULL);

    if (save_state(cfg->state_path, save_k, last_prime, have_last) != 0) {
        fprintf(stderr, "[GAP_HUNT] failed to save final state\n");
        exit_status = 1;
    }
    {
        struct timespec tn;
        clock_gettime(CLOCK_MONOTONIC, &tn);
        double dt = (double)(tn.tv_sec - t0.tv_sec) +
                    (double)(tn.tv_nsec - t0.tv_nsec) * 1e-9;
        double win_s = dt > 0.0 ? (double)windows / dt : 0.0;
        fprintf(stderr,
                "[GAP_HUNT] stopped: windows=%llu gaps=%llu best_merit=%.6f "
                "next_k=%llu win_s_avg=%.1f jump2_pairs_max=%u cap=%d "
                "jump2_cap_hits=%llu\n",
                (unsigned long long)windows, (unsigned long long)gaps_reported,
                best_merit, (unsigned long long)save_k, win_s,
                g_j2_max_pairs, GAP_HUNT_JUMP_CAP,
                (unsigned long long)g_j2_cap_hits);
    }

    if (out)
        fclose(out);
    free(base_limbs);
    free(p_limbs);
    free(g.rows_limbs);
    free(offsets);
    free(flags);
    gpu_sieve_destroy(gpu_sieve);
    gpu_adapter_free(gpu);
    sieve_core_free(&sieve);
    mpz_clears(target, b0, P, p1, p2, last_prime, NULL);
    crt_runtime_free(&rt);
    return exit_status;
#endif /* WITH_CUDA */
}
