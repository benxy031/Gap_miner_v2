/*
 * Copyright (C) 2026  GapMiner V2 contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "gpu_sieve.h"

/* MSVC host compiler (Windows DLL build): clock_gettime / __atomic shims. */
#ifdef _MSC_VER
#  include "compat_win32.h"
#endif

#include <cuda_runtime.h>

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Max base limbs (64-bit) the residue kernel accepts; covers GPU_NLIMBS=20
   (1280-bit) with headroom, and the pair-batch mark uploads 2× limbs. */
#define GPU_SIEVE_MAX_BASE_LIMBS 64

/* Split (chunked) dense row-batch marking.  Default ON (bit-exact vs the
   per-prime row walk; measured +47-55% end-to-end windows/s and 14x less mark
   kernel time in the fused chain, shift512 p75, RTX 3070 -- see README and
   docs/GPU_SCREEN_ANALYSIS.md).  GPU_MARK_SPLIT=0 disables it; the chunk size
   in odd slots is GPU_MARK_SPLIT_SLOTS (default 4096 since 2026-10-06, was
   160, clamped to [32, 4096] -- see the note in gpu_mark_split_slots()).
   Isolated measurement: 25-38x faster marking (21-30 us vs 700-810 us for
   W=10175, rows=8, 2M primes) with 0 differing bitmap bits. */
static int gpu_mark_split_enabled(void) {
    const char *v = getenv("GPU_MARK_SPLIT");
    if (v && v[0] == '0') return 0;
    return 1;
}

/* Single-launch (fused) ordered extract, on by default: GPU_SIEVE_EXTRACT_FUSED=0
   restores the three-kernel count/scan/write sweep (parity/rollback knob; the
   two paths must produce identical offsets and counts). */
static int gpu_extract_fused_enabled(void) {
    const char *v = getenv("GPU_SIEVE_EXTRACT_FUSED");
    if (v && v[0] && v[0] == '0') return 0;
    return 1;
}

static uint64_t gpu_mark_split_slots(void) {
    const char *v = getenv("GPU_MARK_SPLIT_SLOTS");
    /* DEFAULT 4096 since 2026-10-06 (was 160).  The split kernel maps one
       thread per (prime, row, chunk) work item and most items find no
       multiple of their prime inside a chunk, so the item count -- and with
       it the SM time the mark steals from the MR kernel -- scales with the
       CHUNK COUNT and not with the marks that are actually set.  Measured
       end-to-end in the fused chain (dev 3070, shift507 p74_lex_m30, live
       difficulty, 4 workers, interleaved arms, tests/window identical at
       65.1): 152 chunks (160 slots) 19,148 win/s -> 10 chunks (2560) 20,355
       -> 6 chunks (4096) 20,162, i.e. **+5-6%**, with the same change at
       2 workers (+5.1%) and neutral at 1 worker (+0.3%; that configuration
       is host-bound).  shift1017 was re-checked too: 4,179 -> 4,255 win/s
       (+1.8%, within arm spread, no regression).  The isolated kernel bench
       in the header comment prefers more chunks because it measures the
       kernel alone; end-to-end the coarser grid wins because the card is
       saturated with MR work.  The clamp [32, 4096] is unchanged, so 4096
       is the coarsest expressible value -- a geometry that needs finer
       chunking (or an isolated mark benchmark) can pin 160. */
    uint64_t s = 4096;
    if (v && v[0]) {
        unsigned long long parsed = strtoull(v, NULL, 10);
        if (parsed > 0) s = (uint64_t)parsed;
    }
    if (s < 32) s = 32;
    if (s > 4096) s = 4096;
    return s;
}

/* The split domain is "p <= odd_interval_size", and the row walk then runs on
   the remaining SUFFIX of the table -- which is only the same set if the
   table is ascending.  Verify that once per (table, count) and fail closed
   (row walk over the whole table) if it is not. */
static int gpu_mark_primes_ascending(const uint64_t *primes, size_t count) {
    static const uint64_t *cached_ptr = NULL;
    static size_t cached_count = 0;
    static int cached_ok = 0;
    if (primes == cached_ptr && count == cached_count) return cached_ok;
    int sorted = 1;
    for (size_t i = 1; i < count; i++) {
        if (primes[i] <= primes[i - 1]) { sorted = 0; break; }
    }
    cached_ptr = primes;
    cached_count = count;
    cached_ok = sorted;
    return sorted;
}

/* Floor for the right-sized candidate-buffer capacity, in slots per window
   (see gpu_sieve_ctx.cand_cap_per_window).  The measured survivor density is
   ~1,000 per 17,916-slot window at shift507/2M sieve primes, so 4096 leaves a
   4x margin before the buffer ever has to grow. */
#define GPU_EXTRACT_CAND_CAP_MIN 4096U

struct gpu_sieve_ctx {
    int device_id;
    size_t max_primes;
    uint64_t max_odd_interval;
    size_t max_bitmap_words;
    size_t batch_capacity;
    size_t bitmap_words_capacity;
    uint64_t last_elapsed_us;
    uint64_t *d_primes;
    uint64_t *d_base_mod_p;
    uint64_t *d_inv_p;
    uint64_t *d_base_offsets;
    uint64_t *d_bitmap[2];   /* ping-pong: async fused pipeline marks window
                                i into buf i&1 while window i-1 is in flight */
    cudaStream_t stream;
    uint64_t *d_base_limbs;
    int base_limbs_capacity;
    size_t primes_uploaded_count;
    char dev_name[256];

    /* Fused-pipeline extract+pack buffers (Stage 1). */
    uint64_t *d_cands_aos[2];   /* [max_candidates * active_limbs] AoS limbs,
                                   ping-pong for the async fused pipeline */
    uint64_t *d_offsets;        /* [max_candidates] full adder offsets */
    unsigned int *d_count;      /* survivor counter (written by the scan);
                                   its HIGH BIT is set when a survivor did
                                   not fit the candidate-buffer capacity */
    unsigned int *h_count_pinned; /* PINNED mirror of d_count (see the
                                   readback in gpu_sieve_extract_pack_impl:
                                   a pageable 4-byte D2H cannot be a real
                                   async DMA and costs a driver round trip
                                   per window) */
    /* Deferred per-window counts (gpu_sieve_defer_prepare +
       gpu_sieve_extract_pack_device_defer).  The hunt fills K windows per
       flight and used to take ONE stream sync per window just to learn that
       window's survivor count; here the counts land in d_counts[i] and the
       whole flight is read back with one D2H.  Filled by gpu_sieve_defer_prepare. */
    unsigned int *d_counts;
    unsigned int *h_counts_pinned;
    size_t counts_cap;
    size_t max_candidates;
    uint32_t extract_accum;     /* K: candidate buffers sized K× per window
                                   (MR batch accumulation across windows) */
    int active_limbs_capacity;

    /* Candidate-buffer RIGHT-SIZING (see gpu_sieve_extract_pack_impl).  The
       buffer only ever holds SURVIVORS, and the survivors are a small
       fraction of the odd slots (measured 1,000 of 17,916 per window at
       shift507 / 2M sieve primes), so allocating one slot per odd position
       is a ~18x over-allocation that is what caps MINING_JUMP2_BATCH by
       VRAM.  cand_cap_per_window is the real capacity: it starts small,
       is right-sized after the first measured window, and grows (loudly)
       if a later window ever needs more.  Growth is always prefered over
       truncation: a dropped survivor would make two non-consecutive primes
       look consecutive, i.e. a FALSE GAP. */
    uint64_t cand_cap_per_window;      /* slots reserved per window */
    uint64_t cand_cap_limit;           /* caller's host allocation (slots,
                                          0 = no limit; see the setter) */
    uint64_t cand_cap_pending;         /* capacity to apply at the next
                                          slot_base == 0 (never mid-flight) */
    uint64_t cand_cap_measured;        /* max survivors seen in one window */
    int cand_cap_calibrated;           /* first window already measured */
    int cand_cap_env;                  /* GPU_EXTRACT_CAND_CAP: initial cap */
    int cand_cap_reported;             /* one-shot stderr reporting */

    /* Row-batch mark (CRT row-walk): rows × max_bitmap_words bitmaps so one
       residues pass can mark a whole row batch; d_step_mod_p[i] = P mod p. */
    uint64_t *d_row_bitmaps;
    uint32_t row_bitmap_cap;
    uint64_t *d_step_mod_p;
    int rows_full_valid;
    uint32_t rows_last_count;
    uint64_t rows_last_odd_interval;
    uint64_t rows_last_first_offset;
    size_t rows_last_prime_count;
    int rows_last_limb_count;
    uint64_t rows_last_base[GPU_SIEVE_MAX_BASE_LIMBS];
    uint64_t rows_last_step[GPU_SIEVE_MAX_BASE_LIMBS];
    const uint64_t *rows_last_primes;
    const uint64_t *rows_last_inv_p;

    /* Fused row-batch mark, split (chunked) parallelization: per-prime row
       lattice descriptors (pos0, pair decrement, first-row decrement)
       computed once per batch by gpu_sieve_rows_mark_prep_kernel, then one
       work item per (prime <= odd_interval_size, row, chunk).  Measured
       ~25-38x faster than the per-prime row walk (tools/bench_mark.cu,
       bit-exact on the same slot sets); see GPU_MARK_SPLIT. */
    uint64_t *d_mark_pos0;
    uint64_t *d_mark_pair;
    uint64_t *d_mark_firstdec;
    /* Pair-batch path (rows == 1) needs one pos0 per (window, prime); the
       window-0 values use d_mark_pos0, the window-1 values use d_mark_pos1. */
    uint64_t *d_mark_pos1;

    /* Optional per-stage kernel accounting (GPU_SIEVE_TIMING=1): CUDA events
       around the mark and extract launches.  stage 0 = none, 1 = mark,
       2 = extract; the elapsed time is drained right after the stream sync
       those paths already perform.  A second event pair times the residue
       preparation kernels (full base-mod-p reduction and the one-step CRT
       increment), which are otherwise hidden inside the mark call. */
    int timing_on;
    int t_inited;
    int t_stage;
    cudaEvent_t t_start;
    cudaEvent_t t_end;
    uint64_t accounted_mark_us;
    uint64_t accounted_extract_us;
    int t_res_stage;
    cudaEvent_t t_res_start;
    cudaEvent_t t_res_end;
    uint64_t accounted_residues_us;
    /* Deferred-mark accounting: a mark that does NOT synchronize (see
       fill_pipeline below) still reports its kernel time, bracketed by its own
       event pair and drained at the next sync -- the first point where those
       events are known to have completed. */
    int t_def_pending;
    cudaEvent_t t_def_start;
    cudaEvent_t t_def_end;
    /* Fill-pipeline mode (opt-in, gpu_sieve_set_fill_pipeline): the caller
       walks windows in a chain on this context's stream and consumes a
       window's results only after the extract that follows its mark, so the
       mark does not have to synchronize and the extract needs one stream sync
       instead of two.  Default 0 = the synchronizing behaviour every other
       caller (miner fused path, tests) relies on. */
    int fill_pipeline;
    /* Scratch for the parallel (multi-block) ordered extraction: blk_tot[]
       followed by blk_base[], EXTRACT_MAX_BLOCKS entries each.  Allocated
       lazily; if the allocation fails the caller keeps the single-block
       kernel (fail-safe, never a silent skip). */
    uint32_t *d_ext_scan;
    int ext_scan_ok;
    /* Single-launch ordered extract (decoupled lookback): per-block scan
       states, each tagged with the launch epoch so a stale entry from the
       previous extraction is recognised as "not published yet" instead of
       being summed (which would corrupt every following window's base). */
    unsigned long long *d_ext_states;
    uint32_t ext_epoch;
    /* Precomputed mark indices for the two windows of a pair round: one entry
       per (small prime, window), written by gpu_sieve_pair_fold_prep_kernel
       and read by the dense marking kernel (see gpu_sieve_mark_index). */
    uint64_t *d_rem[2];
    size_t rem_cap;
    /* Cached CRT step (d_step_mod_p = P mod p): valid for step_ready_count
       primes after a successful gpu_sieve_set_residue_step().  step_m_limit
       is the largest safe window offset m for the folded-step mark
       (residue = cache + m*step, see gpu_sieve_window_residue). */
    size_t step_ready_count;
    uint64_t step_m_limit;
    /* WS-B (miner rows path): host copy of the cached step limbs so every
       row batch can verify its `step_limbs` against the cache before taking
       the base-only fast path; a mismatch falls back to the double
       reduction and refreshes this copy after a successful sync. */
    uint64_t step_limbs_copy[GPU_SIEVE_MAX_BASE_LIMBS];
    int step_limb_count_copy;
    int rows_step_cache;        /* GPU_SIEVE_STEP_CACHE=0 disables */
    /* Verification scratch for gpu_sieve_residues_check (allocated lazily). */
    uint64_t *d_residues_scratch;
    unsigned long long *d_mismatch;
};

/* ── Per-stage kernel accounting helpers (no-op unless GPU_SIEVE_TIMING=1) ── */
static void sieve_timing_begin(struct gpu_sieve_ctx *ctx, int stage) {
    if (!ctx->timing_on || !ctx->t_inited || ctx->t_stage != 0) return;
    if (cudaEventRecord(ctx->t_start, ctx->stream) != cudaSuccess) return;
    ctx->t_stage = stage;
}

static void sieve_timing_end(struct gpu_sieve_ctx *ctx) {
    if (ctx->t_stage == 0) return;
    if (cudaEventRecord(ctx->t_end, ctx->stream) != cudaSuccess) {
        ctx->t_stage = 0;
        return;
    }
}

static void sieve_timing_drain(struct gpu_sieve_ctx *ctx) {
    if (ctx->t_stage == 0) return;
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, ctx->t_start, ctx->t_end) == cudaSuccess &&
        ms > 0.0f) {
        uint64_t us = (uint64_t)(ms * 1000.0f + 0.5f);
        if (ctx->t_stage == 1)
            __atomic_fetch_add(&ctx->accounted_mark_us, us, __ATOMIC_RELAXED);
        else
            __atomic_fetch_add(&ctx->accounted_extract_us, us, __ATOMIC_RELAXED);
    }
    ctx->t_stage = 0;
}

uint64_t gpu_sieve_accounted_mark_us(gpu_sieve_ctx *ctx) {
    if (!ctx) return 0;
    return __atomic_load_n(&ctx->accounted_mark_us, __ATOMIC_RELAXED);
}

uint64_t gpu_sieve_accounted_extract_us(gpu_sieve_ctx *ctx) {
    if (!ctx) return 0;
    return __atomic_load_n(&ctx->accounted_extract_us, __ATOMIC_RELAXED);
}

/* Residue-preparation accounting: own event pair, same drain-after-sync
   discipline as the mark/extract stages. */
static void sieve_res_timing_begin(struct gpu_sieve_ctx *ctx) {
    if (!ctx->timing_on || !ctx->t_inited || ctx->t_res_stage != 0) return;
    if (cudaEventRecord(ctx->t_res_start, ctx->stream) != cudaSuccess) return;
    ctx->t_res_stage = 1;
}

static void sieve_res_timing_end(struct gpu_sieve_ctx *ctx) {
    if (ctx->t_res_stage == 0) return;
    if (cudaEventRecord(ctx->t_res_end, ctx->stream) != cudaSuccess) {
        ctx->t_res_stage = 0;
        return;
    }
}

static void sieve_res_timing_drain(struct gpu_sieve_ctx *ctx) {
    if (ctx->t_res_stage == 0) return;
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, ctx->t_res_start, ctx->t_res_end) ==
            cudaSuccess && ms > 0.0f) {
        uint64_t us = (uint64_t)(ms * 1000.0f + 0.5f);
        __atomic_fetch_add(&ctx->accounted_residues_us, us, __ATOMIC_RELAXED);
    }
    ctx->t_res_stage = 0;
}

uint64_t gpu_sieve_accounted_residues_us(gpu_sieve_ctx *ctx) {
    if (!ctx) return 0;
    return __atomic_load_n(&ctx->accounted_residues_us, __ATOMIC_RELAXED);
}

/* ── Deferred-mark accounting (fill-pipeline mode) ──────────────────────
   The drain MUST run after a stream sync: an event that has not completed
   reads back as an error, which would silently drop the sample (and be
   indistinguishable from a fast kernel). */
static void sieve_timing_drain_deferred(struct gpu_sieve_ctx *ctx) {
    if (!ctx->t_def_pending) return;
    ctx->t_def_pending = 0;
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, ctx->t_def_start, ctx->t_def_end) ==
            cudaSuccess && ms > 0.0f)
        __atomic_fetch_add(&ctx->accounted_mark_us,
                           (uint64_t)(ms * 1000.0f + 0.5f), __ATOMIC_RELAXED);
}

static void sieve_timing_defer_begin(struct gpu_sieve_ctx *ctx) {
    if (!ctx->timing_on || !ctx->t_inited) return;
    /* Anything still pending belongs to the previous window, whose extract
       already synchronized, so it can be read out (and must be, before the
       events are re-armed below). */
    sieve_timing_drain_deferred(ctx);
    if (!ctx->t_def_pending &&
        cudaEventRecord(ctx->t_def_start, ctx->stream) == cudaSuccess)
        ctx->t_def_pending = 1;
}

static void sieve_timing_defer_end(struct gpu_sieve_ctx *ctx) {
    if (!ctx->t_def_pending) return;
    if (cudaEventRecord(ctx->t_def_end, ctx->stream) != cudaSuccess)
        ctx->t_def_pending = 0;
}

/* Fill-pipeline mode (see the ctx field).  Returns 1 on success. */
int gpu_sieve_set_fill_pipeline(gpu_sieve_ctx *ctx, int on) {
    if (!ctx) return 0;
    ctx->fill_pipeline = on ? 1 : 0;
    return 1;
}

/* Drain the sieve stream: completes any work the fill path left in flight
   (deferred mark sync, deferred offset copies).  The fill-pipeline caller
   MUST call this at a flight boundary, before it reads host offsets/counts or
   hands the device candidate buffer to another stream. */
int gpu_sieve_sync_stream(gpu_sieve_ctx *ctx) {
    if (!ctx) return 0;
    cudaError_t err = cudaStreamSynchronize(ctx->stream);
    sieve_timing_drain(ctx);
    sieve_timing_drain_deferred(ctx);
    sieve_res_timing_drain(ctx);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: sync_stream: %s\n",
                cudaGetErrorString(err));
        return 0;
    }
    return 1;
}

uint64_t gpu_sieve_residue_m_limit(const gpu_sieve_ctx *ctx) {
    if (!ctx) return 0;
    return ctx->step_m_limit;
}

static uint64_t gpu_sieve_clock_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000ULL +
           (uint64_t)ts.tv_nsec / 1000ULL;
}

static __host__ __forceinline__ cudaError_t gpu_sieve_ensure_device(int device_id) {
    int current = -1;
    cudaError_t err = cudaGetDevice(&current);
    if (err != cudaSuccess) return err;
    if (current == device_id) return cudaSuccess;
    return cudaSetDevice(device_id);
}

/* ── Composite marking for one progression ──────────────────────────────────
   Mark every q = pos + k*p < odd_interval_size in the bitmap `wb`.

   NOTE (measured, negative result, 2026-09-14): an accumulating variant of
   this loop (pack the bits of each 64-bit word in a register and flush ONE
   atomicOr per word instead of one per multiple) was implemented and measured
   as a REGRESSION: mark kernel 0.125 -> 0.178 ms/window and end-to-end
   2718 -> 2318 win/s (-15%) on the shift512 p75 fused chain, 2x120 s, order
   swapped.  Reason: the per-multiple atomicOr here is fire-and-forget (the
   return value is unused), so same-address atomics coalesce in L2 and issue in
   parallel, while the accumulating variant introduces a serial
   compare/accumulate dependency in the loop.  The mark kernel is therefore NOT
   atomic-issue bound; do not "optimize" the atomic count here again without a
   counter-example measurement. */
__device__ static void gpu_sieve_mark_progression(uint64_t *wb,
                                                  uint64_t odd_interval_size,
                                                  uint64_t p, uint64_t pos) {
    for (; pos < odd_interval_size; pos += p) {
        atomicOr((unsigned long long *)&wb[pos >> 6],
                 (unsigned long long)(1ULL << (pos & 63U)));
    }
}

/* Residue of one prime for a window that sits `m_steps` CRT steps ahead of
   the cached anchor: (cache + m_steps * step) mod p.  With m_steps == 0 this
   is the cached value itself and neither step_mod_p nor inv_p is
   dereferenced.  TWO conditional subtracts make the Barrett form exact for
   any q in [floor(v/p)-2, floor(v/p)] (the one-subtract form relies on the
   Horner loop's narrower value structure and is not enough here).
   Host side guards (m_steps + 1) * p < 2^63 via ctx->step_m_limit. */
__device__ static __forceinline__ uint64_t gpu_sieve_window_residue(
        uint64_t r0, const uint64_t *step_mod_p, const uint64_t *inv_p,
        uint64_t idx, uint64_t p, uint64_t m_steps) {
    if (m_steps == 0) return r0;
    uint64_t v = r0 + m_steps * step_mod_p[idx];
    uint64_t q = __umul64hi(v, inv_p[idx]);
    uint64_t r = v - q * p;
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return r;
}

/* Reciprocal-based modulo/division (inv = floor(2^64 / p), the table the
   sieve already keeps as inv_p).  Both helpers here are exact:
   q = mulhi(x, inv) is at most one below floor(x/p), so a single correction
   suffices. */
__device__ static __forceinline__ uint64_t gpu_sieve_fast_mod(uint64_t x,
                                                              uint64_t p,
                                                              uint64_t inv)
{
    uint64_t q = __umul64hi(x, inv);
    uint64_t r = x - q * p;
    if (r >= p) r -= p;
    return r;
}

/* ceil(x / p) for any x < 2^64 (same reciprocal, one correction). */
__device__ static __forceinline__ uint64_t gpu_sieve_ceil_div(uint64_t x,
                                                              uint64_t p,
                                                              uint64_t inv)
{
    uint64_t q = __umul64hi(x, inv);
    uint64_t r = x - q * p;
    if (r >= p) { q++; r -= p; }
    return q + (r != 0 ? 1ULL : 0ULL);
}

/* Solve remainder + 2*slot == 0 mod odd p, with remainder < p.
   Halving the reduced negative residue avoids division and the overflowing
   product x*((p+1)/2).  Split the addition so it is safe even for wide p. */
__device__ static __forceinline__ uint64_t gpu_sieve_first_slot(
        uint64_t remainder, uint64_t p)
{
    const uint64_t x = remainder ? p - remainder : 0;
    return (x >> 1) + ((x & 1U) ? (p >> 1) + 1U : 0U);
}

/* The mark start index for one prime and one window: the smallest odd-slot
   index q with base + first_odd_offset + 2q == 0 (mod p), i.e. exactly what
   the dense/batch kernels compute inline as
   `(((p - remainder) % p) * inverse_two) % p`. */
__device__ static __forceinline__ uint64_t gpu_sieve_mark_index(
        uint64_t base_mod, const uint64_t *step_mod_p, const uint64_t *inv_p,
        uint64_t idx, uint64_t p, uint64_t m_steps, uint64_t first_odd_offset)
{
    uint64_t remainder = gpu_sieve_window_residue(base_mod, step_mod_p,
                                                  inv_p, idx, p, m_steps);
    remainder += first_odd_offset % p;
    if (remainder >= p) remainder -= p;
    return gpu_sieve_first_slot(remainder, p);
}

__device__ static __forceinline__ uint64_t gpu_sieve_mark_index2(
        uint64_t base_mod, const uint64_t *step_mod_p, const uint64_t *inv_p,
        uint64_t idx, uint64_t p, uint64_t m_steps, uint64_t first_odd_offset,
        uint64_t base_offset_mod)
{
    uint64_t remainder = gpu_sieve_window_residue(base_mod, step_mod_p,
                                                  inv_p, idx, p, m_steps);
    remainder += base_offset_mod;
    if (remainder >= p) remainder -= p;
    remainder += first_odd_offset % p;
    if (remainder >= p) remainder -= p;
    return gpu_sieve_first_slot(remainder, p);
}

__global__ static void gpu_sieve_mark_kernel_batch(uint64_t *bitmap,
                                                   uint64_t bitmap_words,
                                                   uint64_t odd_interval_size,
                                                   uint64_t first_odd_offset,
                                                   const uint64_t *base_offsets,
                                                   uint64_t batch_count,
                                                   const uint64_t *primes,
                                                   const uint64_t *base_mod_p,
                                                   const uint64_t *step_mod_p,
                                                   const uint64_t *inv_p,
                                                   uint64_t m_steps,
                                                   uint64_t prime_count) {
    uint64_t flat_idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                        (uint64_t)threadIdx.x;
    uint64_t total_threads = batch_count * prime_count;
    if (flat_idx >= total_threads) return;

    uint64_t window_idx = flat_idx / prime_count;
    uint64_t prime_idx = flat_idx - window_idx * prime_count;

    uint64_t p = primes[prime_idx];
    if (p < 3U) return;

    uint64_t base_offset = base_offsets[window_idx];
    uint64_t *window_bitmap = bitmap + window_idx * bitmap_words;

    uint64_t remainder = gpu_sieve_window_residue(
        base_mod_p[prime_idx], step_mod_p, inv_p, prime_idx, p, m_steps);
    remainder += base_offset % p;
    if (remainder >= p) remainder -= p;

    remainder += first_odd_offset % p;
    if (remainder >= p) remainder -= p;

    uint64_t pos = gpu_sieve_first_slot(remainder, p);

    gpu_sieve_mark_progression(window_bitmap, odd_interval_size, p, pos);
}

static int gpu_sieve_reserve_batch(gpu_sieve_ctx *ctx,
                                   size_t batch_count,
                                   size_t total_bitmap_words) {
    if (!ctx || batch_count == 0 || total_bitmap_words == 0) return 0;
    if (batch_count <= ctx->batch_capacity &&
        total_bitmap_words <= ctx->bitmap_words_capacity) {
        return 1;
    }

    uint64_t *new_base_offsets = NULL;
    uint64_t *new_bitmap = NULL;
    cudaError_t err;

    if (batch_count > ctx->batch_capacity) {
        err = cudaMalloc(&new_base_offsets,
                         batch_count * sizeof(*ctx->d_base_offsets));
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: cudaMalloc(base_offsets): %s\n",
                    cudaGetErrorString(err));
            return 0;
        }
    }

    if (total_bitmap_words > ctx->bitmap_words_capacity) {
        err = cudaMalloc(&new_bitmap,
                         total_bitmap_words * sizeof(*ctx->d_bitmap[0]));
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: cudaMalloc(bitmap reserve): %s\n",
                    cudaGetErrorString(err));
            if (new_base_offsets) cudaFree(new_base_offsets);
            return 0;
        }
    }

    if (new_base_offsets) {
        if (ctx->d_base_offsets) cudaFree(ctx->d_base_offsets);
        ctx->d_base_offsets = new_base_offsets;
        ctx->batch_capacity = batch_count;
    }
    if (new_bitmap) {
        if (ctx->d_bitmap[0]) cudaFree(ctx->d_bitmap[0]);
        ctx->d_bitmap[0] = new_bitmap;
        ctx->bitmap_words_capacity = total_bitmap_words;
    }

    return 1;
}

gpu_sieve_ctx *gpu_sieve_init(int device_id,
                              size_t max_primes,
                              uint64_t max_odd_interval) {
    if (max_primes == 0 || max_odd_interval == 0) return NULL;

    gpu_sieve_ctx *ctx = (gpu_sieve_ctx *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;

    ctx->device_id = device_id;
    ctx->max_primes = max_primes;
    ctx->max_odd_interval = max_odd_interval;
    ctx->max_bitmap_words = (size_t)((max_odd_interval + 63U) >> 6);
    ctx->batch_capacity = 0;
    ctx->bitmap_words_capacity = 0;
    ctx->base_limbs_capacity = 0;
    ctx->primes_uploaded_count = 0;
    ctx->extract_accum = 1;
    /* Candidate-buffer right-sizing: 0 = size it automatically from the
       first measured window (4x headroom); a positive GPU_EXTRACT_CAND_CAP
       pins the initial per-window capacity for experiments. */
    ctx->cand_cap_per_window = 0;
    ctx->cand_cap_limit = 0;
    ctx->cand_cap_pending = 0;
    ctx->cand_cap_measured = 0;
    ctx->cand_cap_calibrated = 0;
    ctx->cand_cap_reported = 0;
    /* WS-B: allow the miner rows path to reuse cached step residues
       (GPU_SIEVE_STEP_CACHE=0 disables -> the old double reduction). */
    ctx->rows_step_cache = 1;
    {
        const char *sc = getenv("GPU_SIEVE_STEP_CACHE");
        if (sc && sc[0] == '0') ctx->rows_step_cache = 0;
    }
    {
        const char *cc = getenv("GPU_EXTRACT_CAND_CAP");
        long v = (cc && *cc) ? strtol(cc, NULL, 10) : 0;
        ctx->cand_cap_env = (v > 0) ? (int)v : 0;
    }
    (void)snprintf(ctx->dev_name, sizeof(ctx->dev_name), "cuda:%d", device_id);

    cudaError_t err = gpu_sieve_ensure_device(device_id);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaSetDevice(%d): %s\n",
                device_id, cudaGetErrorString(err));
        free(ctx);
        return NULL;
    }

    err = cudaMalloc(&ctx->d_primes, max_primes * sizeof(*ctx->d_primes));
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMalloc(primes): %s\n",
                cudaGetErrorString(err));
        gpu_sieve_destroy(ctx);
        return NULL;
    }

    err = cudaMalloc(&ctx->d_base_mod_p,
                     max_primes * sizeof(*ctx->d_base_mod_p));
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMalloc(base_mod_p): %s\n",
                cudaGetErrorString(err));
        gpu_sieve_destroy(ctx);
        return NULL;
    }

    err = cudaMalloc(&ctx->d_step_mod_p,
                     max_primes * sizeof(*ctx->d_step_mod_p));
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMalloc(step_mod_p): %s\n",
                cudaGetErrorString(err));
        gpu_sieve_destroy(ctx);
        return NULL;
    }

    err = cudaMalloc(&ctx->d_inv_p, max_primes * sizeof(*ctx->d_inv_p));
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMalloc(inv_p): %s\n",
                cudaGetErrorString(err));
        gpu_sieve_destroy(ctx);
        return NULL;
    }

    /* Split row-batch mark descriptors (only filled when GPU_MARK_SPLIT). */
    err = cudaMalloc(&ctx->d_mark_pos0, max_primes * sizeof(*ctx->d_mark_pos0));
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMalloc(mark_pos0): %s\n",
                cudaGetErrorString(err));
        gpu_sieve_destroy(ctx);
        return NULL;
    }
    err = cudaMalloc(&ctx->d_mark_pair, max_primes * sizeof(*ctx->d_mark_pair));
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMalloc(mark_pair): %s\n",
                cudaGetErrorString(err));
        gpu_sieve_destroy(ctx);
        return NULL;
    }
    err = cudaMalloc(&ctx->d_mark_firstdec,
                     max_primes * sizeof(*ctx->d_mark_firstdec));
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMalloc(mark_firstdec): %s\n",
                cudaGetErrorString(err));
        gpu_sieve_destroy(ctx);
        return NULL;
    }
    err = cudaMalloc(&ctx->d_mark_pos1, max_primes * sizeof(*ctx->d_mark_pos1));
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMalloc(mark_pos1): %s\n",
                cudaGetErrorString(err));
        gpu_sieve_destroy(ctx);
        return NULL;
    }

    err = cudaMalloc(&ctx->d_base_offsets, sizeof(*ctx->d_base_offsets));
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMalloc(base_offsets): %s\n",
                cudaGetErrorString(err));
        gpu_sieve_destroy(ctx);
        return NULL;
    }
    ctx->batch_capacity = 1;

    err = cudaMalloc(&ctx->d_bitmap[0],
                     ctx->max_bitmap_words * sizeof(*ctx->d_bitmap[0]));
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMalloc(bitmap[0]): %s\n",
                cudaGetErrorString(err));
        gpu_sieve_destroy(ctx);
        return NULL;
    }
    err = cudaMalloc(&ctx->d_bitmap[1],
                     ctx->max_bitmap_words * sizeof(*ctx->d_bitmap[1]));
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMalloc(bitmap[1]): %s\n",
                cudaGetErrorString(err));
        gpu_sieve_destroy(ctx);
        return NULL;
    }
    ctx->bitmap_words_capacity = ctx->max_bitmap_words;

    err = cudaStreamCreate(&ctx->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaStreamCreate: %s\n",
                cudaGetErrorString(err));
        gpu_sieve_destroy(ctx);
        return NULL;
    }

    /* Optional per-stage kernel accounting (GPU_SIEVE_TIMING=1).  The timing
       events are only recorded when the env is set; their elapsed time is read
       after the stream sync that the mark/extract paths already perform, so no
       extra device synchronization is introduced. */
    {
        const char *tv = getenv("GPU_SIEVE_TIMING");
        if (tv && *tv && tv[0] != '0') {
            if (cudaEventCreate(&ctx->t_start) == cudaSuccess &&
                cudaEventCreate(&ctx->t_end) == cudaSuccess &&
                cudaEventCreate(&ctx->t_res_start) == cudaSuccess &&
                cudaEventCreate(&ctx->t_res_end) == cudaSuccess &&
                cudaEventCreate(&ctx->t_def_start) == cudaSuccess &&
                cudaEventCreate(&ctx->t_def_end) == cudaSuccess) {
                ctx->t_inited = 1;
                ctx->timing_on = 1;
            }
        }
    }

    err = cudaMalloc(&ctx->d_base_limbs,
                     GPU_SIEVE_MAX_BASE_LIMBS * sizeof(*ctx->d_base_limbs));
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMalloc(base_limbs): %s\n",
                cudaGetErrorString(err));
        gpu_sieve_destroy(ctx);
        return NULL;
    }
    ctx->base_limbs_capacity = GPU_SIEVE_MAX_BASE_LIMBS;

    return ctx;
}

int gpu_sieve_mark_high_primes_batch(gpu_sieve_ctx *ctx,
                                     uint64_t odd_interval_size,
                                     uint64_t first_odd_offset,
                                     const uint64_t *base_offsets,
                                     size_t batch_count,
                                     const uint64_t *primes,
                                     const uint64_t *base_mod_p,
                                     size_t prime_count,
                                     uint64_t *host_bitmaps,
                                     size_t host_bitmaps_words) {
    uint64_t start_time = gpu_sieve_clock_us();
    if (!ctx || !host_bitmaps) return 0;
    if (odd_interval_size == 0 || batch_count == 0 || prime_count == 0) {
        return 0;
    }
    if (!base_offsets || !primes || !base_mod_p) return 0;
    if (first_odd_offset > 1U) return 0;
    if (prime_count > ctx->max_primes) return 0;

    size_t required_words = (size_t)((odd_interval_size + 63U) >> 6);
    if (required_words == 0 || required_words > ctx->max_bitmap_words) {
        return 0;
    }

    if (required_words > SIZE_MAX / batch_count) return 0;
    size_t total_words = required_words * batch_count;
    if (total_words > host_bitmaps_words) return 0;

    if (batch_count > (size_t)UINT64_MAX ||
        prime_count > (size_t)UINT64_MAX) {
        return 0;
    }
    if (batch_count > 0 && prime_count > (size_t)UINT64_MAX / batch_count) {
        return 0;
    }

    uint64_t batch_count_u64 = (uint64_t)batch_count;
    uint64_t prime_count_u64 = (uint64_t)prime_count;
    uint64_t total_threads = batch_count_u64 * prime_count_u64;
    if (total_threads == 0) return 0;

    memset(host_bitmaps, 0, total_words * sizeof(*host_bitmaps));

    cudaError_t err = gpu_sieve_ensure_device(ctx->device_id);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: ensure_device failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    if (!gpu_sieve_reserve_batch(ctx, batch_count, total_words)) {
        return 0;
    }

    err = cudaMemcpy(ctx->d_primes, primes,
                     prime_count * sizeof(*primes), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: H2D primes failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    err = cudaMemcpy(ctx->d_base_mod_p, base_mod_p,
                     prime_count * sizeof(*base_mod_p), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: H2D base_mod_p failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    err = cudaMemcpy(ctx->d_base_offsets, base_offsets,
                     batch_count * sizeof(*base_offsets),
                     cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: H2D base_offsets failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    err = cudaMemset(ctx->d_bitmap[0], 0, total_words * sizeof(*ctx->d_bitmap[0]));
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMemset(bitmap) failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    const int threads_per_block = 128;
    uint64_t block_count_u64 =
        (total_threads + threads_per_block - 1U) / (uint64_t)threads_per_block;
    if (block_count_u64 > (uint64_t)UINT_MAX) {
        fprintf(stderr, "gpu_sieve: kernel grid too large for batch\n");
        return 0;
    }
    dim3 grid((unsigned int)block_count_u64);
    dim3 block(threads_per_block);
    gpu_sieve_mark_kernel_batch<<<grid, block>>>(ctx->d_bitmap[0],
                                                 (uint64_t)required_words,
                                                 odd_interval_size,
                                                 first_odd_offset,
                                                 ctx->d_base_offsets,
                                                 batch_count_u64,
                                                 ctx->d_primes,
                                                 ctx->d_base_mod_p,
                                                 NULL, NULL, 0,
                                                 prime_count_u64);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: kernel launch failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: kernel execution failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    err = cudaMemcpy(host_bitmaps, ctx->d_bitmap[0],
                     total_words * sizeof(*host_bitmaps),
                     cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: D2H bitmap failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    uint64_t end_time = gpu_sieve_clock_us();
    ctx->last_elapsed_us = end_time >= start_time ? end_time - start_time : 0;
    return 1;
}

uint64_t gpu_sieve_last_elapsed_us(const gpu_sieve_ctx *ctx) {
    return ctx ? ctx->last_elapsed_us : 0;
}

int gpu_sieve_mark_high_primes(gpu_sieve_ctx *ctx,
                               uint64_t odd_interval_size,
                               uint64_t first_odd_offset,
                               uint64_t base_offset,
                               const uint64_t *primes,
                               const uint64_t *base_mod_p,
                               size_t prime_count,
                               uint64_t *host_bitmap,
                               size_t host_bitmap_words) {
    return gpu_sieve_mark_high_primes_batch(ctx,
                                            odd_interval_size,
                                            first_odd_offset,
                                            &base_offset,
                                            1,
                                            primes,
                                            base_mod_p,
                                            prime_count,
                                            host_bitmap,
                                            host_bitmap_words);
}

/* Compute base_mod_p[i] = base mod primes[i] on-device, one thread per prime.
   base_limbs: little-endian 64-bit limbs (Horner over 32-bit chunks).
   inv_p[i] = floor((2^64-1)/p) — Barrett reciprocal, avoids 64-bit division. */
__global__ static void gpu_sieve_residues_kernel(const uint64_t *base_limbs,
                                                 int base_limb_count,
                                                 const uint64_t *primes,
                                                 const uint64_t *inv_p,
                                                 uint64_t *base_mod_p,
                                                 uint64_t prime_count) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                   (uint64_t)threadIdx.x;
    if (idx >= prime_count) return;

    uint64_t p = primes[idx];
    uint64_t inv = inv_p[idx];
    const uint32_t *base32 = (const uint32_t *)base_limbs;
    int chunks = base_limb_count * 2;
    uint64_t r = 0;
    for (int i = chunks - 1; i >= 0; i--) {
        uint64_t v = (r << 32) | base32[i];
        uint64_t q = __umul64hi(v, inv);  /* high 64 bits of v*inv (portable: no __int128 under MSVC) */
        r = v - q * p;
        if (r >= p) r -= p;
    }
    base_mod_p[idx] = r;
}

/* CRT walk residue INCREMENT: base -> base + step.  One add mod p per prime
   (both operands are already reduced, so a single conditional subtract is
   exact).  Requires every prime < 2^62 so r + s cannot overflow 64 bits. */
__global__ static void gpu_sieve_residues_step_kernel(
        const uint64_t *primes,
        const uint64_t *step_mod_p,
        uint64_t *base_mod_p,
        uint64_t prime_count) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                   (uint64_t)threadIdx.x;
    if (idx >= prime_count) return;
    uint64_t p = primes[idx];
    /* p < 3: the even prime; its residue is never read by the mark kernels
       (they skip it) and its Barrett reciprocal is degenerate by design. */
    if (p < 3U) return;
    uint64_t r = base_mod_p[idx] + step_mod_p[idx];
    if (r >= p) r -= p;
    base_mod_p[idx] = r;
}

/* Verification only: count primes whose EFFECTIVE residue for this window
   differs from a freshly recomputed one (gpu_sieve_residues_check) and
   record the first mismatching index.  a_mod_p = full recompute of the
   window's base; b_mod_p = cached anchor; with m_steps > 0 the check mirrors
   the folded-step formula of the mark kernels (cache + m*step mod p). */
__global__ static void gpu_sieve_residues_compare_kernel(
        const uint64_t *a_mod_p,
        const uint64_t *b_mod_p,
        const uint64_t *step_mod_p,
        const uint64_t *inv_p,
        uint64_t m_steps,
        const uint64_t *primes,
        uint64_t prime_count,
        unsigned long long *mismatch_count,
        unsigned long long *first_index) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                   (uint64_t)threadIdx.x;
    if (idx >= prime_count) return;
    /* p < 3: not maintained (step kernel skips it) and not read (mark
       kernels skip it), so it must not count as a desync. */
    uint64_t p = primes[idx];
    if (p < 3U) return;
    uint64_t predicted = gpu_sieve_window_residue(
        b_mod_p[idx], step_mod_p, inv_p, idx, p, m_steps);
    if (a_mod_p[idx] != predicted) {
        atomicAdd(mismatch_count, 1ULL);
        atomicMin(first_index, (unsigned long long)idx);
    }
}

/* Row-batch fused mark (CRT row-walk): compute base mod p AND step mod p
   (step = P, the CRT row stride) in ONE sweep, then mark row_count bitmaps.
   d_base_limbs holds base limbs at [0, base_limb_count) and step limbs at
   [base_limb_count, 2*base_limb_count). */
__global__ static void gpu_sieve_rows_residues_kernel(
    const uint64_t *base_limbs,
    const uint64_t *step_limbs,
    int base_limb_count,
    const uint64_t *primes,
    const uint64_t *inv_p,
    uint64_t *base_mod_p,
    uint64_t *step_mod_p,
    uint64_t prime_count)
{
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                   (uint64_t)threadIdx.x;
    if (idx >= prime_count) return;

    uint64_t p = primes[idx];
    uint64_t inv = inv_p[idx];
    int chunks = base_limb_count * 2;

    const uint32_t *base32 = (const uint32_t *)base_limbs;
    uint64_t r = 0;
    for (int i = chunks - 1; i >= 0; i--) {
        uint64_t v = (r << 32) | base32[i];
        uint64_t q = __umul64hi(v, inv);  /* high 64 bits of v*inv (portable: no __int128 under MSVC) */
        r = v - q * p;
        if (r >= p) r -= p;
    }
    base_mod_p[idx] = r;

    const uint32_t *step32 = (const uint32_t *)step_limbs;
    uint64_t s = 0;
    for (int i = chunks - 1; i >= 0; i--) {
        uint64_t v = (s << 32) | step32[i];
        uint64_t q = __umul64hi(v, inv);  /* high 64 bits of v*inv (portable: no __int128 under MSVC) */
        s = v - q * p;
        if (s >= p) s -= p;
    }
    step_mod_p[idx] = s;
}

/* Base-only half of the row residues pass (WS-B): used when the step
   residues are already cached in d_step_mod_p (the row stride P is fixed
   for the whole run).  Identical Horner reduction to the base half of
   gpu_sieve_rows_residues_kernel. */
__global__ static void gpu_sieve_rows_base_residues_kernel(
    const uint64_t *base_limbs,
    int base_limb_count,
    const uint64_t *primes,
    const uint64_t *inv_p,
    uint64_t *base_mod_p,
    uint64_t prime_count)
{
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                   (uint64_t)threadIdx.x;
    if (idx >= prime_count) return;

    uint64_t p = primes[idx];
    uint64_t inv = inv_p[idx];
    int chunks = base_limb_count * 2;

    const uint32_t *base32 = (const uint32_t *)base_limbs;
    uint64_t r = 0;
    for (int i = chunks - 1; i >= 0; i--) {
        uint64_t v = (r << 32) | base32[i];
        uint64_t q = __umul64hi(v, inv);
        r = v - q * p;
        if (r >= p) r -= p;
    }
    base_mod_p[idx] = r;
}

/* Euclid modulo-event skip (port of Horizon
   mark_composites_combined_euclid / modulo_search_euclid_u32): returns the
   smallest k >= 1 such that (k*a mod p) lies in [l, r], for 0 < a < p and
   1 <= l <= r < p, via Euclidean continued-fraction descent.  All u32. */
__device__ __forceinline__ static uint32_t
gpu_sieve_modulo_event_euclid_u32(uint32_t p, uint32_t a,
                                  uint32_t l, uint32_t r)
{
    uint32_t stack_p[64];
    uint32_t stack_a[64];
    uint32_t stack_l[64];
    uint32_t depth = 0u;
    uint64_t result = 0u;

    while (true) {
        const uint32_t delta = r - l;
        if (a > (p >> 1u)) {
            l += delta;      /* l -> r_old */
            a = p - a;
            l = p - l;       /* -> p - r_old (negated interval lower bound) */
        }
        const uint32_t l_div = (l - 1u) / a;
        const uint32_t l_mod = l - l_div * a;
        const uint32_t r_mod = l_mod + delta;
        if (r_mod >= a) {
            result = (uint64_t)l_div + 1u;
            break;
        }
        stack_p[depth] = p;
        stack_a[depth] = a;
        stack_l[depth] = l;
        ++depth;
        const uint32_t new_a = a - (p % a);
        p = a;
        a = new_a;
        l = l_mod;
        r = r_mod;
    }

    while (depth != 0u) {
        --depth;
        result = (result * stack_p[depth] + stack_l[depth] - 1u) /
                     stack_a[depth] +
                 1u;
    }
    return (uint32_t)result;
}

/* Rows with a FIXED per-row slot decrement: mark every lattice node's row
   bitmap.  a = decrement mod p, 0 < a < p < 2^32; rows are m = k*row_step.

   Two implementations that mark exactly the same slots:
   - Direct walk when n_rows <= GPU_SIEVE_SPARSE_DIRECT_MAX: one decrement per
     row.  At the miner's row-batch geometry (rows=64, so n_rows is 64 for an
     even stride or 32 twice for an odd one) this is ~5 instructions per row
     with no memory traffic.
   - Euclid skip for larger n_rows (gap_hunt runs rows up to 256): jumps over
     whole no-event stretches with one continued-fraction search each, which
     still pays off there.

   Why the split: the Euclid helper needs a 3 x 64-entry backtracking stack,
   which ptxas puts in local memory (STACK:784 B per thread).  ncu on the
   shift-998 miner shape (rows 64, W 20915, 1.74M primes, 2026-12-15) showed
   that kernel doing 244 MB of local loads + 136 MB of local stores against
   46 MB of global loads and 24 MB of atomics, 86.5M warp instructions and only
   10/32 active threads per warp (warp divergence); every sparse prime paid a
   Euclid descent even though at most 64 rows are ever walked. */
#define GPU_SIEVE_SPARSE_DIRECT_MAX 64U

template <bool SELECTED>
__device__ static void gpu_sieve_rows_mark_sparse_lattice(
    uint64_t *row_bitmaps,
    uint64_t bitmap_words,
    uint64_t odd_interval_size,
    uint64_t p,
    uint64_t a,
    uint64_t pos,
    uint32_t n_rows,
    uint32_t row_step,
    uint32_t row_start,
    uint64_t selected_rows)
{
    if (n_rows <= GPU_SIEVE_SPARSE_DIRECT_MAX) {
        /* p > odd_interval_size and p < 2^32 here (the caller only takes this
           branch in that regime), so pa, a and pos all fit in 32 bits.  Doing
           the decrement in uint32 arithmetic instead of the uint64_t form cuts
           the loop's instruction count roughly in half (ncu on the shift-998
           shape: 51.4M warp instructions in the 64-bit form, 944 per warp for
           64 rows); both forms mark the identical slots. */
        const uint32_t p32 = (uint32_t)p;
        const uint32_t a32 = (uint32_t)a;
        const uint32_t w32 = (uint32_t)odd_interval_size;
        uint32_t pos32 = (uint32_t)pos;
        uint64_t *wb = row_bitmaps;
        const size_t wb_step = (size_t)row_step * (size_t)bitmap_words;
        for (uint32_t k = 0; k < n_rows; k++, wb += wb_step) {
            if (pos32 < w32) {
                if (!SELECTED ||
                    (selected_rows & (1ULL << (row_start + k * row_step)))) {
                    atomicOr((unsigned long long *)&wb[pos32 >> 6],
                             (unsigned long long)(1ULL << (pos32 & 63U)));
                }
            }
            pos32 = (pos32 >= a32) ? pos32 - a32 : pos32 - a32 + p32;
        }
        return;
    }
    const uint32_t p32 = (uint32_t)p;
    const uint32_t a32 = (uint32_t)a;
    uint32_t k = 0;
    uint64_t *wb = row_bitmaps;
    while (k < n_rows) {
        if (pos < odd_interval_size) {
            if (!SELECTED || (selected_rows & (1ULL << (row_start + k * row_step))))
                atomicOr((unsigned long long *)&wb[pos >> 6],
                         (unsigned long long)(1ULL << (pos & 63U)));
            pos = (pos >= a) ? pos - a : pos - a + p;
            k++;
            wb += (size_t)row_step * bitmap_words;
            continue;
        }
        /* Next event lattice-node: smallest j >= 1 with
           (j*a mod p) in [pos - odd_interval_size + 1, pos]. */
        uint32_t j = gpu_sieve_modulo_event_euclid_u32(
            p32, a32, (uint32_t)(pos - odd_interval_size + 1U),
            (uint32_t)pos);
        if (j >= n_rows - k) break;
        k += j;
        wb += (size_t)j * (size_t)row_step * bitmap_words;
        uint64_t ks = ((uint64_t)(j % p32) * a) % p;
        pos = (pos >= ks) ? pos - ks : pos - ks + p;
    }
}

/* Dense rows (>= 1 mark per row) or >32-bit primes: plain row walk with
   incremental slot decrements.  dec_m[fo] = decrement when LEAVING a row
   whose current first-odd-offset grid is fo (0/1); row m's grid is
   fo0 ^ (m & 1). */
template <bool SELECTED>
__device__ static void gpu_sieve_rows_mark_dense(
    uint64_t *row_bitmaps,
    uint64_t bitmap_words,
    uint64_t odd_interval_size,
    uint64_t p,
    const uint64_t *dec_m,
    uint64_t fo0,
    uint64_t pos,
    uint32_t row_count,
    uint64_t selected_rows)
{
    uint64_t *wb = row_bitmaps;
    for (uint32_t m = 0; m < row_count; m++, wb += bitmap_words) {
        if (!SELECTED || (selected_rows & (1ULL << m)))
            gpu_sieve_mark_progression(wb, odd_interval_size, p, pos);
        uint64_t d = dec_m[(fo0 ^ (uint64_t)(m & 1U)) & 1U];
        pos = (pos >= d) ? pos - d : pos - d + p;
    }
}

/* Fixed grid: pos0 for even rows, pos1 for odd rows (pos1 == pos0 when the
   stride is even). */
template <bool SELECTED>
__device__ static void gpu_sieve_rows_mark_constant(
    uint64_t *row_bitmaps,
    uint64_t bitmap_words,
    uint64_t odd_interval_size,
    uint64_t p,
    uint64_t pos0,
    uint64_t pos1,
    int use_alt,
    uint32_t row_count,
    uint64_t selected_rows)
{
    uint64_t *wb = row_bitmaps;
    for (uint32_t m = 0; m < row_count; m++, wb += bitmap_words) {
        uint64_t pos = (use_alt && (m & 1U)) ? pos1 : pos0;
        if (!SELECTED || (selected_rows & (1ULL << m)))
            gpu_sieve_mark_progression(wb, odd_interval_size, p, pos);
    }
}

/* ── Split (chunked) dense row-batch marking ────────────────────────────────
   Cost model, measured with tools/bench_mark.cu (2026-09-14): the per-prime
   row walk below (one thread per prime, rows in the inner loop) spends ~73% of
   its time in the marking *loop*, not in the atomic store, and its cost is set
   by the warp with the longest trip count (the p=3..131 warp walks W/3 slots
   per row) -- which is why neither fewer atomics nor fewer primes helped.
   Chunking the (prime, row) lattice into slot ranges with one work item per
   (prime <= W, row, chunk) marks exactly the same slots, was verified
   bit-exact against the row walk (0 differing bits), and is 25-38x faster
   there (21-30 us vs 700-810 us for W=10175, rows=8, 2M primes).

   Semantics reproduced exactly (see gpu_sieve_rows_mark_kernel):
     pos0 = ((p - (base_mod_p + first_odd_offset) mod p) * inv2) mod p
     P even : row decrement is the constant dec; pos_m = pos0 - m*dec
     P odd  : decrements alternate dec0/dec1 (fo flips every row); the row-m
              offset is (m>>1)*(dec0+dec1) + (m&1)*first_dec with
              first_dec = first_odd_offset ? dec1 : dec0.
   Both cases collapse to pos_m = pos0 - (m>>1)*pair - (m&1)*first_dec, with
   pair = dec0+dec1 (P odd) or 2*dec (P even) and first_dec = dec (P even). */
__global__ static void gpu_sieve_rows_mark_prep_kernel(
    const uint64_t *primes,
    const uint64_t *base_mod_p,
    const uint64_t *step_mod_p,
    uint64_t first_odd_offset,
    uint32_t step_odd,
    uint64_t n_small,
    uint64_t *out_pos0,
    uint64_t *out_pair,
    uint64_t *out_first_dec)
{
    uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                 (uint64_t)threadIdx.x;
    if (i >= n_small) return;
    uint64_t p = primes[i];
    if (p < 3U) return;

    uint64_t base = base_mod_p[i];
    uint64_t step = step_mod_p[i];
    const uint64_t inv2 = (p + 1U) >> 1;

    uint64_t rem0 = base + first_odd_offset;
    if (rem0 >= p) rem0 -= p;
    uint64_t pos0 = gpu_sieve_first_slot(rem0, p);

    uint64_t pair, first_dec;
    if (!step_odd) {
        uint64_t dec = (step >> 1) + ((step & 1U) ? inv2 : 0U);
        if (dec >= p) dec -= p;
        pair = (2U * dec) % p;
        first_dec = dec;
    } else {
        uint64_t dec0 = inv2;              /* step == 0 -> (0+1)>>1 == 0 */
        uint64_t dec1 = (p >= inv2) ? (p - inv2) : inv2;   /* -inv2 mod p */
        if (step != 0U) {
            dec0 = ((step + 1U) >> 1) + (((step + 1U) & 1U) ? inv2 : 0U);
            if (dec0 >= p) dec0 -= p;
            dec1 = ((step - 1U) >> 1) + (((step - 1U) & 1U) ? inv2 : 0U);
            if (dec1 >= p) dec1 -= p;
        }
        pair = step;                       /* (dec0 + dec1) mod p */
        first_dec = first_odd_offset ? dec1 : dec0;
    }
    out_pos0[i] = pos0;
    out_pair[i] = pair % p;
    out_first_dec[i] = first_dec % p;
}

template <bool SELECTED>
__global__ static void gpu_sieve_rows_mark_dense_split_kernel(
    uint64_t *row_bitmaps,
    uint64_t bitmap_words,
    uint64_t odd_interval_size,
    const uint64_t *primes,
    const uint64_t *pos0,
    const uint64_t *pair,
    const uint64_t *first_dec,
    const uint64_t *inv_p,
    uint32_t row_items,
    uint32_t row_count,
    uint32_t chunks,
    uint64_t chunk_slots,
    uint64_t selected_rows)
{
    /* Grid: x over (prime, row) pairs, y over chunks.  Keeping the chunk in
       blockIdx.y puts the same prime across a warp, so the per-prime
       descriptors below are broadcast loads, and a power-of-two row_count
       (rows = 64 in the production row batch) needs only a shift and a mask
       instead of 64-bit item divisions.  See the prep-kernel comment for the
       arithmetic; inv_p = floor((2^64-1)/p) replaces the 64-bit divisions
       (ncu on the shift-998 shape: 30.4M warp instructions at 1024 slots,
       ~308 per item, most of them in the divisions). */
    uint64_t flat64 = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                      (uint64_t)threadIdx.x;
    if (flat64 >= (uint64_t)row_items) return;
    const uint32_t flat = (uint32_t)flat64;
    uint32_t m, i;
    if ((row_count & (row_count - 1U)) == 0U) {
        const uint32_t sh = (uint32_t)__ffs((int)row_count) - 1U;
        i = flat >> sh;
        m = flat & (row_count - 1U);
    } else {
        m = flat % row_count;
        i = flat / row_count;
    }
    if (SELECTED && !(selected_rows & (1ULL << m))) return;

    uint64_t p = primes[i];
    if (p < 3U) return;

    uint64_t begin = (uint64_t)blockIdx.y * chunk_slots;
    if (begin >= odd_interval_size) return;
    uint64_t end = begin + chunk_slots;
    if (end > odd_interval_size) end = odd_interval_size;

    /* Row m's lattice start: pos_m = pos0 - (m>>1)*pair - (m&1)*first_dec
       (mod p).  pos0/pair/first_dec are written < p by the prep kernel. */
    const uint64_t inv = inv_p[i];
    uint64_t d = gpu_sieve_fast_mod((uint64_t)(m >> 1) * pair[i] +
                                    (uint64_t)(m & 1U) * first_dec[i], p, inv);
    uint64_t r = pos0[i];
    uint64_t rem = (r >= d) ? (r - d) : (r + p - d);

    /* First marked slot >= begin on this row's lattice. */
    uint64_t first;
    if (begin <= rem) {
        first = rem;
    } else {
        uint64_t k = gpu_sieve_ceil_div(begin - rem, p, inv);
        first = rem + k * p;
    }
    if (first >= end) return;

    uint64_t *wb = row_bitmaps + (size_t)m * bitmap_words;
    for (uint64_t q = first; q < end; q += p) {
        atomicOr((unsigned long long *)&wb[q >> 6],
                 (unsigned long long)(1ULL << (q & 63U)));
    }
}

/* Mark row_count rows: row m marks bitmap row_bitmaps + m*bitmap_words.
   offset flips with the row parity ONLY when the row stride P is odd
   (step_odd = 1); P even keeps the same grid for every row.  Sparse primes
   (p > window) use a Euclid modulo-event skip across rows instead of walking
   every row (Horizon mark_composites_combined_euclid).  Marking math matches
   gpu_sieve_mark_kernel_batch (odd-slot space). */
template <bool SELECTED>
__global__ static void gpu_sieve_rows_mark_kernel(
    uint64_t *row_bitmaps,
    uint64_t bitmap_words,
    uint64_t odd_interval_size,
    uint64_t first_odd_offset,
    uint32_t step_odd,
    const uint64_t *primes,
    const uint64_t *base_mod_p,
    const uint64_t *step_mod_p,
    uint64_t prime_count,
    uint32_t row_count,
    uint64_t selected_rows)
{
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                   (uint64_t)threadIdx.x;
    if (idx >= prime_count) return;

    uint64_t p = primes[idx];
    if (p < 3U) return;

    uint64_t base = base_mod_p[idx];      /* < p */
    uint64_t step = step_mod_p[idx];      /* < p */
    const uint64_t inv2 = (p + 1U) >> 1;

    uint64_t rem0 = base + first_odd_offset;
    if (rem0 >= p) rem0 -= p;
    uint64_t pos0 = gpu_sieve_first_slot(rem0, p);

    if (!step_odd) {
        /* P even: one odd grid for all rows; per-row decrement constant:
           dec = step * inv2 mod p (0 iff p | P). */
        uint64_t dec = (step >> 1) + ((step & 1U) ? inv2 : 0U);
        if (dec >= p) dec -= p;
        if (dec == 0) {
            /* p | P: every row marks the same slots. */
            gpu_sieve_rows_mark_constant<SELECTED>(
                row_bitmaps, bitmap_words, odd_interval_size, p, pos0, pos0,
                0, row_count, selected_rows);
            return;
        }
        if (p <= odd_interval_size || p >= (1ULL << 32)) {
            uint64_t dec_m[2] = {dec, dec};
            gpu_sieve_rows_mark_dense<SELECTED>(
                row_bitmaps, bitmap_words, odd_interval_size, p, dec_m, 0,
                pos0, row_count, selected_rows);
            return;
        }
        gpu_sieve_rows_mark_sparse_lattice<SELECTED>(
            row_bitmaps, bitmap_words, odd_interval_size, p, dec, pos0,
            row_count, 1, 0, selected_rows);
        return;
    }

    /* P odd: fo flips every row.  When p | P (step == 0) the slot value
       depends only on fo, so rows alternate between pos0 and pos_other.
       Otherwise the decrement alternates between dec0 = (step+1)*inv2
       (leaving an fo=0 row) and dec1 = (step-1)*inv2 (leaving an fo=1 row),
       and two interleaved lattices (even/odd rows) share the PAIR
       decrement dec0 + dec1 = step mod p. */
    if (step == 0) {
        uint64_t pos_other = first_odd_offset
                                 ? ((pos0 + inv2 >= p) ? pos0 + inv2 - p
                                                       : pos0 + inv2)
                                 : ((pos0 >= inv2) ? pos0 - inv2
                                                   : pos0 - inv2 + p);
        gpu_sieve_rows_mark_constant<SELECTED>(
            row_bitmaps, bitmap_words, odd_interval_size, p, pos0, pos_other,
            1, row_count, selected_rows);
        return;
    }
    uint64_t dec0 = ((step + 1U) >> 1) + (((step + 1U) & 1U) ? inv2 : 0U);
    if (dec0 >= p) dec0 -= p;
    uint64_t dec1 = ((step - 1U) >> 1) + (((step - 1U) & 1U) ? inv2 : 0U);
    if (dec1 >= p) dec1 -= p;
    uint64_t dec_leave = first_odd_offset ? dec1 : dec0;
    uint64_t pos1 = (pos0 >= dec_leave) ? pos0 - dec_leave
                                        : pos0 - dec_leave + p;
    if (p <= odd_interval_size || p >= (1ULL << 32)) {
        uint64_t dec_m[2] = {dec0, dec1};
        gpu_sieve_rows_mark_dense<SELECTED>(
            row_bitmaps, bitmap_words, odd_interval_size, p, dec_m,
            first_odd_offset, pos0, row_count, selected_rows);
        return;
    }
    gpu_sieve_rows_mark_sparse_lattice<SELECTED>(
        row_bitmaps, bitmap_words, odd_interval_size, p, step, pos0,
        (row_count + 1U) >> 1, 2, 0, selected_rows);
    if (row_count > 1U) {
        gpu_sieve_rows_mark_sparse_lattice<SELECTED>(
            row_bitmaps + bitmap_words, bitmap_words, odd_interval_size,
            p, step, pos1, row_count >> 1, 2, 1, selected_rows);
    }
}

/* Single-window chunked dense marking: the rows == 1 shape of the fused path
   (gpu_sieve_mark_from_base).  Same straggler argument as the row-batch and
   pair splits: one thread per prime means the p=3 thread walks W/3 slots while
   the rest of its warp is idle.  Here the residues are already on the device
   (d_base_mod_p from gpu_sieve_residues_kernel), so each work item derives its
   own lattice start and marks one chunk of the window. */
__global__ static void gpu_sieve_mark_dense_split_kernel(
    uint64_t *bitmap,
    uint64_t odd_interval_size,
    uint64_t first_odd_offset,
    const uint64_t *primes,
    const uint64_t *base_mod_p,
    const uint64_t *step_mod_p,
    const uint64_t *inv_p,
    uint64_t m_steps,
    uint64_t n_small,
    uint32_t chunks,
    uint64_t chunk_slots)
{
    uint64_t item = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                    (uint64_t)threadIdx.x;
    if (item >= n_small * (uint64_t)chunks) return;

    uint32_t c = (uint32_t)(item % chunks);
    uint64_t i = item / chunks;

    uint64_t p = primes[i];
    if (p < 3U) return;

    uint64_t begin = (uint64_t)c * chunk_slots;
    if (begin >= odd_interval_size) return;
    uint64_t end = begin + chunk_slots;
    if (end > odd_interval_size) end = odd_interval_size;

    uint64_t remainder = gpu_sieve_window_residue(
        base_mod_p[i], step_mod_p, inv_p, i, p, m_steps);
    remainder += first_odd_offset;
    if (remainder >= p) remainder -= p;
    uint64_t rem = gpu_sieve_first_slot(remainder, p);

    uint64_t first;
    if (begin <= rem) {
        first = rem;
    } else {
        uint64_t off = begin - rem;
        uint64_t k = (off + p - 1U) / p;
        first = rem + k * p;
    }
    if (first >= odd_interval_size) return;

    for (uint64_t q = first; q < end; q += p) {
        atomicOr((unsigned long long *)&bitmap[q >> 6],
                 (unsigned long long)(1ULL << (q & 63U)));
    }
}

/* Pair-batched fused mark: residues + marking in ONE kernel for TWO windows.
   Each window has its own base (different CRT alignment), so base mod p is
   reduced inline per (window, prime).  Window w ∈ {0,1} marks d_bitmap[w];
   the per-window first_odd_offset is derived from that window's own base
   parity.  Halves the per-window kernel launches and stream syncs of the
   fused pipeline (two windows per mark instead of one). */
__global__ static void gpu_sieve_residues_mark_pair_kernel(
    const uint64_t *base_limbs_pairs, /* 2 × base_limb_count */
    int base_limb_count,
    uint64_t *bitmap0,
    uint64_t *bitmap1,
    uint64_t bitmap_words,
    uint64_t odd_interval_size,
    const uint64_t *primes,
    const uint64_t *inv_p,
    uint64_t prime_count)
{
    uint64_t flat_idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                        (uint64_t)threadIdx.x;
    uint64_t total_threads = 2ULL * prime_count;
    if (flat_idx >= total_threads) return;

    uint64_t window_idx = flat_idx / prime_count;
    uint64_t prime_idx = flat_idx - window_idx * prime_count;

    uint64_t p = primes[prime_idx];
    if (p < 3U) return;

    /* Inline modular reduction base_w mod p (same math as the residues
       kernel, but per window's own base limbs). */
    const uint32_t *base32 = (const uint32_t *)(base_limbs_pairs +
        (size_t)window_idx * (size_t)base_limb_count);
    uint64_t inv = inv_p[prime_idx];
    int chunks = base_limb_count * 2;
    uint64_t r = 0;
    for (int i = chunks - 1; i >= 0; i--) {
        uint64_t v = (r << 32) | base32[i];
        uint64_t q = __umul64hi(v, inv);  /* high 64 bits of v*inv (portable: no __int128 under MSVC) */
        r = v - q * p;
        if (r >= p) r -= p;
    }

    uint64_t *window_bitmap = (window_idx == 0) ? bitmap0 : bitmap1;
    (void)bitmap_words;

    uint64_t first_odd_offset = (base32[0] & 1U) ? 0U : 1U;
    uint64_t remainder = r + (first_odd_offset % p);
    if (remainder >= p) remainder -= p;

    uint64_t pos = gpu_sieve_first_slot(remainder, p);

    gpu_sieve_mark_progression(window_bitmap, odd_interval_size, p, pos);
}

/* ── Split (chunked) pair-batch marking ─────────────────────────────────────
   Same treatment as the row-batch split above, for the rows == 1 path: the
   pair kernel is one thread per (window, prime), so the p=3 thread again walks
   W/3 slots and the kernel runs as long as that straggler.  The dense domain
   (p <= odd_interval_size) is the prefix of the ascending table, so the pair
   kernel keeps handling the suffix while these two kernels take the prefix. */
__global__ static void gpu_sieve_pair_mark_prep_kernel(
    const uint64_t *base_limbs_pairs,   /* 2 × base_limb_count */
    int base_limb_count,
    const uint64_t *primes,
    const uint64_t *inv_p,
    uint64_t n_small,
    uint64_t *out_pos_w0,
    uint64_t *out_pos_w1)
{
    uint64_t flat = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                    (uint64_t)threadIdx.x;
    if (flat >= 2ULL * n_small) return;
    uint64_t window_idx = flat / n_small;
    uint64_t i = flat - window_idx * n_small;

    uint64_t p = primes[i];
    if (p < 3U) return;

    /* Same inline reduction as gpu_sieve_residues_mark_pair_kernel. */
    const uint32_t *base32 = (const uint32_t *)(base_limbs_pairs +
        (size_t)window_idx * (size_t)base_limb_count);
    uint64_t inv = inv_p[i];
    int chunks = base_limb_count * 2;
    uint64_t r = 0;
    for (int k = chunks - 1; k >= 0; k--) {
        uint64_t v = (r << 32) | base32[k];
        uint64_t q = __umul64hi(v, inv);  /* high 64 bits of v*inv (portable: no __int128 under MSVC) */
        r = v - q * p;
        if (r >= p) r -= p;
    }

    uint64_t first_odd_offset = (base32[0] & 1U) ? 0U : 1U;
    uint64_t remainder = r + (first_odd_offset % p);
    if (remainder >= p) remainder -= p;
    uint64_t pos = gpu_sieve_first_slot(remainder, p);

    if (window_idx == 0) out_pos_w0[i] = pos;
    else out_pos_w1[i] = pos;
}

__global__ static void gpu_sieve_pair_mark_dense_split_kernel(
    uint64_t *bitmap0,
    uint64_t *bitmap1,
    uint64_t odd_interval_size,
    const uint64_t *primes,
    const uint64_t *pos_w0,
    const uint64_t *pos_w1,
    uint64_t n_small,
    uint32_t chunks,
    uint64_t chunk_slots)
{
    uint64_t item = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                    (uint64_t)threadIdx.x;
    uint64_t total = 2ULL * n_small * (uint64_t)chunks;
    if (item >= total) return;

    uint32_t c = (uint32_t)(item % chunks);
    uint64_t rest = item / chunks;
    uint32_t w = (uint32_t)(rest % 2ULL);
    uint64_t i = rest / 2ULL;

    uint64_t p = primes[i];
    if (p < 3U) return;

    uint64_t begin = (uint64_t)c * chunk_slots;
    if (begin >= odd_interval_size) return;
    uint64_t end = begin + chunk_slots;
    if (end > odd_interval_size) end = odd_interval_size;

    uint64_t rem = (w == 0) ? pos_w0[i] : pos_w1[i];
    rem %= p;
    uint64_t first;
    if (begin <= rem) {
        first = rem;
    } else {
        uint64_t off = begin - rem;
        uint64_t k = (off + p - 1U) / p;
        first = rem + k * p;
    }
    if (first >= odd_interval_size) return;

    uint64_t *wb = (w == 0) ? bitmap0 : bitmap1;
    for (uint64_t q = first; q < end; q += p) {
        atomicOr((unsigned long long *)&wb[q >> 6],
                 (unsigned long long)(1ULL << (q & 63U)));
    }
}

/* Host side of the pair-batched fused mark.  Marks TWO windows (one into
   each ping-pong bitmap) with ONE kernel launch and ONE stream sync.
   base_limbs_pairs: 2 × base_limb_count little-endian limbs, window 0 →
   d_bitmap[0], window 1 → d_bitmap[1].  Returns 1 on success, 0 fail-closed. */
int gpu_sieve_mark_batch_from_bases(gpu_sieve_ctx *ctx,
                                    uint64_t odd_interval_size,
                                    const uint64_t *base_limbs_pairs,
                                    int base_limb_count,
                                    const uint64_t *primes,
                                    const uint64_t *inv_p,
                                    size_t prime_count)
{
    uint64_t start_time = gpu_sieve_clock_us();
    if (!ctx || !base_limbs_pairs || !primes || !inv_p) return 0;
    if (odd_interval_size == 0 || prime_count == 0) return 0;
    if (base_limb_count < 1 ||
        base_limb_count > ctx->base_limbs_capacity) return 0;
    if (prime_count > ctx->max_primes) return 0;

    size_t required_words = (size_t)((odd_interval_size + 63U) >> 6);
    if (required_words == 0 || required_words > ctx->max_bitmap_words) return 0;

    cudaError_t err = gpu_sieve_ensure_device(ctx->device_id);
    if (err != cudaSuccess) return 0;

    /* The prime table is fixed for the sieve lifetime: upload once. */
    if (ctx->primes_uploaded_count != prime_count) {
        err = cudaMemcpyAsync(ctx->d_primes, primes,
                              prime_count * sizeof(*primes),
                              cudaMemcpyHostToDevice, ctx->stream);
        if (err != cudaSuccess) return 0;
        err = cudaMemcpyAsync(ctx->d_inv_p, inv_p,
                              prime_count * sizeof(*inv_p),
                              cudaMemcpyHostToDevice, ctx->stream);
        if (err != cudaSuccess) return 0;
        ctx->primes_uploaded_count = prime_count;
    }

    /* The pair upload goes through d_base_limbs (capacity is enough: the
       single-window mark uses the same buffer for base_limb_count limbs;
       reserve via d_base_offsets buffer? No — upload both bases into the
       d_base_limbs allocation only when it is large enough. */
    if ((size_t)base_limb_count * 2U >
        (size_t)ctx->base_limbs_capacity) {
        return 0;
    }
    err = cudaMemcpyAsync(ctx->d_base_limbs, base_limbs_pairs,
                          (size_t)base_limb_count * 2U * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, ctx->stream);
    if (err != cudaSuccess) return 0;

    err = cudaMemsetAsync(ctx->d_bitmap[0], 0,
                          required_words * sizeof(*ctx->d_bitmap[0]),
                          ctx->stream);
    if (err != cudaSuccess) return 0;
    err = cudaMemsetAsync(ctx->d_bitmap[1], 0,
                          required_words * sizeof(*ctx->d_bitmap[1]),
                          ctx->stream);
    if (err != cudaSuccess) return 0;

    const int tpb = 128;

    /* Optional split (chunked) dense marking (GPU_MARK_SPLIT, same flag as the
       row path): the dense domain (p <= odd_interval_size) is the PREFIX of
       the ascending table, so the pair kernel below can be launched on the
       remaining suffix unchanged.  Fail-closed: not-ascending table, W >= 2^32
       or grid overflow -> the whole table goes through the pair kernel. */
    uint64_t n_small = 0;
    if (gpu_mark_split_enabled() && odd_interval_size < (1ULL << 32) &&
        gpu_mark_primes_ascending(primes, prime_count)) {
        while (n_small < (uint64_t)prime_count &&
               primes[n_small] <= odd_interval_size) {
            n_small++;
        }
    }
    uint64_t rest_count = (uint64_t)prime_count - n_small;
    uint64_t total_threads = 2ULL * rest_count;
    uint64_t blocks = (total_threads + tpb - 1U) / tpb;
    if (rest_count > 0 && blocks > (uint64_t)UINT_MAX) {
        n_small = 0;   /* fail closed: pair kernel covers the whole table */
        rest_count = (uint64_t)prime_count;
        blocks = (2ULL * rest_count + tpb - 1U) / tpb;
        if (blocks > (uint64_t)UINT_MAX) return 0;
    }

    sieve_timing_begin(ctx, 1);
    if (n_small > 0) {
        uint64_t pblocks = (2ULL * n_small + tpb - 1U) / tpb;
        gpu_sieve_pair_mark_prep_kernel<<<(unsigned)pblocks, tpb, 0,
                                          ctx->stream>>>(
            ctx->d_base_limbs, base_limb_count, ctx->d_primes, ctx->d_inv_p,
            n_small, ctx->d_mark_pos0, ctx->d_mark_pos1);

        uint64_t slots = gpu_mark_split_slots();
        if (slots < 1) slots = 1;
        uint64_t chunks = (odd_interval_size + slots - 1U) / slots;
        if (chunks < 1) chunks = 1;
        if (chunks > 1024U) chunks = 1024U;
        uint64_t items = 2ULL * n_small * chunks;
        uint64_t iblocks = (items + tpb - 1U) / tpb;
        if (iblocks > 0 && iblocks <= (uint64_t)UINT_MAX) {
            gpu_sieve_pair_mark_dense_split_kernel<<<(unsigned)iblocks, tpb, 0,
                                                     ctx->stream>>>(
                ctx->d_bitmap[0], ctx->d_bitmap[1], odd_interval_size,
                ctx->d_primes, ctx->d_mark_pos0, ctx->d_mark_pos1, n_small,
                (uint32_t)chunks, slots);
        } else {
            n_small = 0;
            rest_count = (uint64_t)prime_count;
            blocks = (2ULL * rest_count + tpb - 1U) / tpb;
            if (blocks > (uint64_t)UINT_MAX) return 0;
        }
    }
    if (rest_count > 0) {
        gpu_sieve_residues_mark_pair_kernel<<<(unsigned int)blocks, tpb, 0,
                                              ctx->stream>>>(
            ctx->d_base_limbs, base_limb_count,
            ctx->d_bitmap[0], ctx->d_bitmap[1], (uint64_t)required_words,
            odd_interval_size, ctx->d_primes + n_small,
            ctx->d_inv_p + n_small, rest_count);
    }
    sieve_timing_end(ctx);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: pair mark launch failed: %s\n",
                cudaGetErrorString(err));
        ctx->t_stage = 0;
        return 0;
    }

    err = cudaStreamSynchronize(ctx->stream);
    sieve_timing_drain(ctx);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: pair mark stream sync failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    uint64_t end_time = gpu_sieve_clock_us();
    ctx->last_elapsed_us = end_time >= start_time ? end_time - start_time : 0;
    return 1;
}

/* ── Folded PAIR mark: TWO consecutive windows in one round (2026-10-06) ──
   Motivation (measured with tools/bench_hunt_mark.cu at shift258 geometry,
   2,000,000 sieve primes, W=20574): the suffix mark is a pure table-traffic
   kernel - one thread per prime > W, each reading primes[i], base_mod_p[i],
   step_mod_p[i] (24 B per prime, ~48 MB per window) - while its own marking
   work is at most ONE atomicOr per prime.  Marking two windows SEPARATELY
   reads those tables twice; the pair kernel reads them ONCE and marks both
   bitmaps, and the dense split kernel does the same for p <= W.  The second
   window's residue needs no extra table data: the folded cache makes it
   cache + (m+1)*step, i.e. the SAME cache and step with m+1.

   Contract: window 0 (fold offset m_steps) -> bitmap[0], window 1
   (m_steps + 1) -> bitmap[1]; both bitmaps are zeroed here.  Both windows
   must be the consecutive walk windows k and k+1, which is what makes
   m_steps + 1 the correct fold offset for the second.  Requires the same
   prime table / cached step as mode 2 above (gpu_sieve_set_residue_step) and
   m_steps + 1 <= step_m_limit.  Returns 1 on success, 0 fail-closed. */
/* Per-prime mark indices for the two windows of a pair round: one thread per
   (small) prime, two values.  This is what turns the dense kernel's per-ITEM
   residue math into a per-PRIME computation (the dense kernel has ~65-129
   items per prime; every one of them used to redo the same two multiplies and
   two software divisions). */
__global__ static void gpu_sieve_pair_fold_prep_kernel(
    const uint64_t *primes,
    const uint64_t *base_mod_p,
    const uint64_t *step_mod_p,
    const uint64_t *inv_p,
    uint64_t m0,
    uint64_t n_small,
    uint64_t first_odd_offset0,
    uint64_t first_odd_offset1,
    uint64_t *rem0,
    uint64_t *rem1)
{
    uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                 (uint64_t)threadIdx.x;
    if (i >= n_small) return;
    uint64_t p = primes[i];
    if (p < 3U) {
        rem0[i] = 0;
        rem1[i] = 0;
        return;
    }
    rem0[i] = gpu_sieve_mark_index(base_mod_p[i], step_mod_p, inv_p, i, p,
                                   m0, first_odd_offset0);
    rem1[i] = gpu_sieve_mark_index(base_mod_p[i], step_mod_p, inv_p, i, p,
                                   m0 + 1ULL, first_odd_offset1);
}

__global__ static void gpu_sieve_pair_fold_dense_kernel(
    uint64_t *bitmap0,
    uint64_t *bitmap1,
    uint64_t odd_interval_size0,
    uint64_t odd_interval_size1,
    const uint64_t *primes,
    const uint64_t *inv_p,
    const uint64_t *rem0,
    const uint64_t *rem1,
    uint64_t n_small,
    uint32_t chunks,
    uint64_t chunk_slots)
{
    uint64_t item = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                    (uint64_t)threadIdx.x;
    uint64_t total = n_small * (uint64_t)chunks * 2ULL;
    if (item >= total) return;

    uint32_t w = (uint32_t)(item & 1ULL);        /* window: 0 then 1 */
    uint64_t rest = item >> 1;
    uint32_t c = (uint32_t)(rest % chunks);
    uint64_t i = rest / chunks;

    uint64_t p = primes[i];
    if (p < 3U) return;

    /* Consecutive walk windows differ by the odd CRT step P, so the base
       parity - and with it the odd-slot count - flips between them; each
       window therefore marks with its OWN geometry (the start index itself was
       computed once per prime by the prep kernel). */
    uint64_t W = (w == 0) ? odd_interval_size0 : odd_interval_size1;

    uint64_t begin = (uint64_t)c * chunk_slots;
    if (begin >= W) return;
    uint64_t end = begin + chunk_slots;
    if (end > W) end = W;

    uint64_t rem = (w == 0) ? rem0[i] : rem1[i];

    uint64_t first;
    if (begin <= rem) {
        first = rem;
    } else {
        uint64_t off = begin - rem;
        uint64_t k = gpu_sieve_ceil_div(off, p, inv_p[i]);
        first = rem + k * p;
    }
    if (first >= W) return;

    uint64_t *bitmap = (w == 0) ? bitmap0 : bitmap1;
    for (uint64_t q = first; q < end; q += p) {
        atomicOr((unsigned long long *)&bitmap[q >> 6],
                 (unsigned long long)(1ULL << (q & 63U)));
    }
}

__global__ static void gpu_sieve_pair_fold_suffix_kernel(
    uint64_t *bitmap0,
    uint64_t *bitmap1,
    uint64_t odd_interval_size0,
    uint64_t first_odd_offset0,
    uint64_t odd_interval_size1,
    uint64_t first_odd_offset1,
    uint64_t base_offset,
    const uint64_t *primes,
    const uint64_t *base_mod_p,
    const uint64_t *step_mod_p,
    const uint64_t *inv_p,
    uint64_t m0,
    uint64_t prime_count)
{
    uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                 (uint64_t)threadIdx.x;
    if (i >= prime_count) return;

    uint64_t p = primes[i];
    if (p < 3U) return;

    /* Both windows from the same table entries: only the fold offset and the
       per-window geometry (parity flip) differ.  base_offset is 0 on the walk
       path; when it is not, fold it in with the same reciprocal modulo. */
    uint64_t inv = inv_p[i];
    uint64_t bo = base_offset ? gpu_sieve_fast_mod(base_offset, p, inv) : 0;
    uint64_t pos0 = gpu_sieve_mark_index2(base_mod_p[i], step_mod_p, inv_p, i,
                                          p, m0, first_odd_offset0, bo);
    uint64_t pos1 = gpu_sieve_mark_index2(base_mod_p[i], step_mod_p, inv_p, i,
                                          p, m0 + 1ULL, first_odd_offset1, bo);
    gpu_sieve_mark_progression(bitmap0, odd_interval_size0, p, pos0);
    gpu_sieve_mark_progression(bitmap1, odd_interval_size1, p, pos1);
}

int gpu_sieve_mark_pair_fold(gpu_sieve_ctx *ctx,
                             uint64_t odd_interval_size0,
                             uint64_t first_odd_offset0,
                             uint64_t odd_interval_size1,
                             uint64_t first_odd_offset1,
                             uint64_t m_steps,
                             const uint64_t *primes,
                             const uint64_t *inv_p,
                             size_t prime_count,
                             uint64_t chunk_slots)
{
    uint64_t start_time = gpu_sieve_clock_us();
    if (!ctx || !primes || !inv_p) return 0;
    if (prime_count == 0 || prime_count > ctx->max_primes) return 0;
    if (ctx->step_ready_count != prime_count) return 0;
    if (odd_interval_size0 == 0 || odd_interval_size1 == 0) return 0;
    if (first_odd_offset0 > 1U || first_odd_offset1 > 1U) return 0;
    if (m_steps + 1ULL > ctx->step_m_limit) return 0;

    size_t words0 = (size_t)((odd_interval_size0 + 63U) >> 6);
    size_t words1 = (size_t)((odd_interval_size1 + 63U) >> 6);
    size_t required_words = words0 > words1 ? words0 : words1;
    if (required_words == 0 || required_words > ctx->max_bitmap_words) return 0;

    cudaError_t err = gpu_sieve_ensure_device(ctx->device_id);
    if (err != cudaSuccess) return 0;

    /* Same per-stage accounting as the single-window mark: the deferred event
       pair is drained at the next stream sync (the extract the caller runs
       next), so the pair's kernel time shows up in `stage us/window`. */
    sieve_timing_defer_begin(ctx);

    err = cudaMemsetAsync(ctx->d_bitmap[0], 0,
                          required_words * sizeof(*ctx->d_bitmap[0]),
                          ctx->stream);
    if (err != cudaSuccess) return 0;
    err = cudaMemsetAsync(ctx->d_bitmap[1], 0,
                          required_words * sizeof(*ctx->d_bitmap[1]),
                          ctx->stream);
    if (err != cudaSuccess) return 0;

    const int tpb = 128;
    uint64_t prime_count_u64 = (uint64_t)prime_count;

    /* Dense prefix (p <= W) as chunked work items, both windows per launch. */
    uint64_t n_small = 0;
    uint64_t W_max = odd_interval_size0 > odd_interval_size1
                         ? odd_interval_size0 : odd_interval_size1;
    if (gpu_mark_split_enabled() && W_max < (1ULL << 32) &&
        gpu_mark_primes_ascending(primes, prime_count)) {
        while (n_small < prime_count_u64 && primes[n_small] <= W_max)
            n_small++;
    }
    uint64_t rest_count = prime_count_u64 - n_small;

    if (n_small > 0) {
        /* Mark indices once per prime (two windows) instead of once per
           (prime, chunk) item.  A failed allocation falls back to the
           per-window path rather than marking with stale values. */
        if (ctx->rem_cap < n_small) {
            if (ctx->d_rem[0]) { cudaFree(ctx->d_rem[0]); ctx->d_rem[0] = NULL; }
            if (ctx->d_rem[1]) { cudaFree(ctx->d_rem[1]); ctx->d_rem[1] = NULL; }
            ctx->rem_cap = 0;
            if (cudaMalloc(&ctx->d_rem[0], n_small * sizeof(uint64_t)) !=
                    cudaSuccess ||
                cudaMalloc(&ctx->d_rem[1], n_small * sizeof(uint64_t)) !=
                    cudaSuccess) {
                if (ctx->d_rem[0]) { cudaFree(ctx->d_rem[0]); ctx->d_rem[0] = NULL; }
                if (ctx->d_rem[1]) { cudaFree(ctx->d_rem[1]); ctx->d_rem[1] = NULL; }
                return 0;
            }
            ctx->rem_cap = (size_t)n_small;
        }
        uint64_t pblocks = (n_small + tpb - 1U) / tpb;
        gpu_sieve_pair_fold_prep_kernel<<<(unsigned)pblocks, tpb, 0,
                                          ctx->stream>>>(
            ctx->d_primes, ctx->d_base_mod_p, ctx->d_step_mod_p, ctx->d_inv_p,
            m_steps, n_small, first_odd_offset0, first_odd_offset1,
            ctx->d_rem[0], ctx->d_rem[1]);

        uint64_t slots = chunk_slots ? chunk_slots : gpu_mark_split_slots();
        if (slots < 1) slots = 1;
        uint64_t chunks = (W_max + slots - 1U) / slots;
        if (chunks < 1) chunks = 1;
        if (chunks > 1024U) chunks = 1024U;
        uint64_t items = n_small * chunks * 2ULL;
        uint64_t iblocks = (items + tpb - 1U) / tpb;
        if (iblocks > 0 && iblocks <= (uint64_t)UINT_MAX) {
            gpu_sieve_pair_fold_dense_kernel<<<(unsigned)iblocks, tpb, 0,
                                               ctx->stream>>>(
                ctx->d_bitmap[0], ctx->d_bitmap[1], odd_interval_size0,
                odd_interval_size1, ctx->d_primes, ctx->d_inv_p,
                ctx->d_rem[0], ctx->d_rem[1], n_small, (uint32_t)chunks,
                slots);
        } else {
            /* Fail closed to the per-window path rather than marking less. */
            return 0;
        }
    }
    if (rest_count > 0) {
        uint64_t rblocks = (rest_count + tpb - 1U) / tpb;
        if (rblocks > (uint64_t)UINT_MAX) return 0;
        gpu_sieve_pair_fold_suffix_kernel<<<(unsigned)rblocks, tpb, 0,
                                            ctx->stream>>>(
            ctx->d_bitmap[0], ctx->d_bitmap[1], odd_interval_size0,
            first_odd_offset0, odd_interval_size1, first_odd_offset1, 0,
            ctx->d_primes + n_small, ctx->d_base_mod_p + n_small,
            ctx->d_step_mod_p + n_small, ctx->d_inv_p + n_small, m_steps,
            rest_count);
    }

    sieve_timing_defer_end(ctx);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: pair fold launch failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    uint64_t end_time = gpu_sieve_clock_us();
    ctx->last_elapsed_us = end_time >= start_time ? end_time - start_time : 0;
    return 1;
}

/* Shared implementation of the gpu_sieve_mark_from_base variants: identical
   in every respect except how base_mod_p is obtained for this window.
     residue_mode = 0: upload base_limbs and run the full O(limbs)-per-prime
                       reduction (stateless, the default).
     residue_mode = 1: skip the base upload and advance the cached residues
                       by one stored CRT step (per-window increment kernel).
     residue_mode = 2: leave the cache alone and let the mark kernels fold
                       the step in themselves (residue = cache + m_steps *
                       step, see gpu_sieve_window_residue) - no residue
                       kernel at all; the cache is re-anchored by a full
                       reduction whenever m_steps hits ctx->step_m_limit.
   Modes 1 and 2 require a successful gpu_sieve_set_residue_step() for the
   same prime table; mode 2 additionally requires m_steps <= step_m_limit. */
static int gpu_sieve_mark_from_base_impl(gpu_sieve_ctx *ctx,
                                         uint64_t odd_interval_size,
                                         uint64_t first_odd_offset,
                                         const uint64_t *base_limbs,
                                         int base_limb_count,
                                         int residue_mode,
                                         uint64_t m_steps,
                                         int buf,
                                         const uint64_t *primes,
                                         const uint64_t *inv_p,
                                         size_t prime_count,
                                         uint64_t *host_bitmap,
                                         size_t host_bitmap_words) {
    uint64_t start_time = gpu_sieve_clock_us();
    if (!ctx || !primes || !inv_p) return 0;
    if (residue_mode == 0 &&
        (!base_limbs || base_limb_count < 1 ||
         base_limb_count > ctx->base_limbs_capacity)) {
        return 0;
    }
    if ((residue_mode == 1 || residue_mode == 2) &&
        ctx->step_ready_count != prime_count) {
        return 0;
    }
    if (residue_mode == 2 && m_steps > ctx->step_m_limit) return 0;
    if (odd_interval_size == 0 || prime_count == 0) return 0;
    if (first_odd_offset > 1U) return 0;
    if (prime_count > ctx->max_primes) return 0;

    size_t required_words = (size_t)((odd_interval_size + 63U) >> 6);
    if (required_words == 0 || required_words > ctx->max_bitmap_words) return 0;
    if (host_bitmap && required_words > host_bitmap_words) return 0;

    cudaError_t err = gpu_sieve_ensure_device(ctx->device_id);
    if (err != cudaSuccess) return 0;

    /* The prime table is fixed for the sieve lifetime: upload once. */
    if (ctx->primes_uploaded_count != prime_count) {
        err = cudaMemcpyAsync(ctx->d_primes, primes,
                              prime_count * sizeof(*primes),
                              cudaMemcpyHostToDevice, ctx->stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: H2D primes (from base) failed: %s\n",
                    cudaGetErrorString(err));
            return 0;
        }
        err = cudaMemcpyAsync(ctx->d_inv_p, inv_p,
                              prime_count * sizeof(*inv_p),
                              cudaMemcpyHostToDevice, ctx->stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: H2D inv_p (from base) failed: %s\n",
                    cudaGetErrorString(err));
            return 0;
        }
        ctx->primes_uploaded_count = prime_count;
    }

    if (!residue_mode) {
        err = cudaMemcpyAsync(ctx->d_base_limbs, base_limbs,
                              (size_t)base_limb_count * sizeof(*base_limbs),
                              cudaMemcpyHostToDevice, ctx->stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: H2D base_limbs failed: %s\n",
                    cudaGetErrorString(err));
            return 0;
        }
    }

    uint64_t zero_offset = 0;
    err = cudaMemcpyAsync(ctx->d_base_offsets, &zero_offset,
                          sizeof(zero_offset), cudaMemcpyHostToDevice,
                          ctx->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: H2D base_offsets failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    err = cudaMemsetAsync(ctx->d_bitmap[buf & 1], 0,
                          required_words * sizeof(*ctx->d_bitmap[0]),
                          ctx->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: cudaMemset(bitmap) failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    const int tpb = 128;
    uint64_t prime_count_u64 = (uint64_t)prime_count;
    uint64_t blocks = (prime_count_u64 + tpb - 1U) / tpb;
    if (blocks > (uint64_t)UINT_MAX) return 0;

    if (residue_mode != 2) {
        sieve_res_timing_begin(ctx);
        if (residue_mode == 1) {
            gpu_sieve_residues_step_kernel<<<(unsigned int)blocks, tpb, 0,
                                             ctx->stream>>>(
                ctx->d_primes, ctx->d_step_mod_p, ctx->d_base_mod_p,
                prime_count_u64);
        } else {
            gpu_sieve_residues_kernel<<<(unsigned int)blocks, tpb, 0,
                                        ctx->stream>>>(
                ctx->d_base_limbs, base_limb_count, ctx->d_primes,
                ctx->d_inv_p, ctx->d_base_mod_p, prime_count_u64);
        }
        sieve_res_timing_end(ctx);
    }

    /* Fill-pipeline mode: the caller's next GPU call in this chain is an
       extract on THIS stream and only consumes the mark after that call's own
       sync, so the trailing stream sync here is a pure host round trip
       (measured: one of the two bubbles per window).  Defer it -- but never
       when the caller asked for the bitmap in host memory, because that copy
       is only valid after a sync. */
    const int defer_sync = ctx->fill_pipeline && host_bitmap == NULL;

    if (defer_sync)
        sieve_timing_defer_begin(ctx);
    else
        sieve_timing_begin(ctx, 1);

    /* Optional split (chunked) dense marking (GPU_MARK_SPLIT): the dense
       domain (p <= odd_interval_size) is the PREFIX of the ascending table and
       is marked by chunked work items; the remaining suffix still goes through
       gpu_sieve_mark_kernel_batch unchanged.  Fail-closed: non-ascending
       table, W >= 2^32 or grid overflow -> the whole table as before. */
    uint64_t n_small = 0;
    if (gpu_mark_split_enabled() && odd_interval_size < (1ULL << 32) &&
        gpu_mark_primes_ascending(primes, (size_t)prime_count)) {
        while (n_small < prime_count_u64 &&
               primes[n_small] <= odd_interval_size) {
            n_small++;
        }
    }
    uint64_t rest_count = prime_count_u64 - n_small;
    if (n_small > 0) {
        uint64_t slots = gpu_mark_split_slots();
        if (slots < 1) slots = 1;
        uint64_t chunks = (odd_interval_size + slots - 1U) / slots;
        if (chunks < 1) chunks = 1;
        if (chunks > 1024U) chunks = 1024U;
        uint64_t items = n_small * chunks;
        uint64_t iblocks = (items + tpb - 1U) / tpb;
        if (iblocks > 0 && iblocks <= (uint64_t)UINT_MAX) {
            gpu_sieve_mark_dense_split_kernel<<<(unsigned)iblocks, tpb, 0,
                                                ctx->stream>>>(
                ctx->d_bitmap[buf & 1], odd_interval_size, first_odd_offset,
                ctx->d_primes, ctx->d_base_mod_p, ctx->d_step_mod_p,
                ctx->d_inv_p, m_steps, n_small, (uint32_t)chunks,
                slots);
        } else {
            n_small = 0;
            rest_count = prime_count_u64;
        }
    }
    if (rest_count > 0) {
        uint64_t rblocks = (rest_count + tpb - 1U) / tpb;
        if (rblocks > (uint64_t)UINT_MAX) return 0;
        gpu_sieve_mark_kernel_batch<<<(unsigned int)rblocks, tpb, 0,
                                      ctx->stream>>>(
            ctx->d_bitmap[buf & 1], (uint64_t)required_words,
            odd_interval_size, first_odd_offset, ctx->d_base_offsets, 1,
            ctx->d_primes + n_small, ctx->d_base_mod_p + n_small,
            ctx->d_step_mod_p + n_small, ctx->d_inv_p + n_small, m_steps,
            rest_count);
    }
    if (defer_sync)
        sieve_timing_defer_end(ctx);
    else
        sieve_timing_end(ctx);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: kernel launch (from base) failed: %s\n",
                cudaGetErrorString(err));
        ctx->t_stage = 0;
        ctx->t_res_stage = 0;
        return 0;
    }

    if (host_bitmap) {
        err = cudaMemcpyAsync(host_bitmap, ctx->d_bitmap[buf & 1],
                              required_words * sizeof(*host_bitmap),
                              cudaMemcpyDeviceToHost, ctx->stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: D2H bitmap (from base) failed: %s\n",
                    cudaGetErrorString(err));
            ctx->t_stage = 0;
            ctx->t_res_stage = 0;
            return 0;
        }
    }

    if (defer_sync) {
        /* No sync: the kernels are enqueued in stream order ahead of the
           caller's extract, which is where the (single) round trip is paid.
           Launch errors were already caught above. */
        return 1;
    }

    err = cudaStreamSynchronize(ctx->stream);
    sieve_timing_drain(ctx);
    sieve_timing_drain_deferred(ctx);
    sieve_res_timing_drain(ctx);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: stream sync failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    uint64_t end_time = gpu_sieve_clock_us();
    ctx->last_elapsed_us = end_time >= start_time ? end_time - start_time : 0;
    return 1;
}

/* Stateless window mark (default): base mod p recomputed from the limbs. */
int gpu_sieve_mark_from_base(gpu_sieve_ctx *ctx,
                             uint64_t odd_interval_size,
                             uint64_t first_odd_offset,
                             const uint64_t *base_limbs,
                             int base_limb_count,
                             int buf,
                             const uint64_t *primes,
                             const uint64_t *inv_p,
                             size_t prime_count,
                             uint64_t *host_bitmap,
                             size_t host_bitmap_words) {
    return gpu_sieve_mark_from_base_impl(ctx, odd_interval_size,
                                         first_odd_offset, base_limbs,
                                         base_limb_count, 0, 0, buf, primes,
                                         inv_p, prime_count, host_bitmap,
                                         host_bitmap_words);
}

/* CRT-periodic window mark: advance cached residues by one step, then mark
   (consecutive walk windows differ by exactly the cached step P). */
int gpu_sieve_mark_from_base_incr(gpu_sieve_ctx *ctx,
                                  uint64_t odd_interval_size,
                                  uint64_t first_odd_offset,
                                  int buf,
                                  const uint64_t *primes,
                                  const uint64_t *inv_p,
                                  size_t prime_count,
                                  uint64_t *host_bitmap,
                                  size_t host_bitmap_words) {
    return gpu_sieve_mark_from_base_impl(ctx, odd_interval_size,
                                         first_odd_offset, NULL, 0, 1, 0, buf,
                                         primes, inv_p, prime_count,
                                         host_bitmap, host_bitmap_words);
}

/* Folded-step window mark (WS-A2): the cached residue array stays anchored
   at some earlier window k_anchor and the mark kernels compute
   residue = cache + m_steps * step themselves - no residue kernel at all.
   The caller re-anchors (gpu_sieve_mark_from_base) whenever
   m_steps would exceed gpu_sieve_residue_m_limit(). */
int gpu_sieve_mark_from_base_mw(gpu_sieve_ctx *ctx,
                                uint64_t odd_interval_size,
                                uint64_t first_odd_offset,
                                int buf,
                                uint64_t m_steps,
                                const uint64_t *primes,
                                const uint64_t *inv_p,
                                size_t prime_count,
                                uint64_t *host_bitmap,
                                size_t host_bitmap_words) {
    return gpu_sieve_mark_from_base_impl(ctx, odd_interval_size,
                                         first_odd_offset, NULL, 0, 2,
                                         m_steps, buf, primes, inv_p,
                                         prime_count, host_bitmap,
                                         host_bitmap_words);
}

/* Cache d_step_mod_p = step mod p for every prime (the CRT row stride P).
   One residue sweep per RUN instead of one per window; afterwards every
   window whose base is `previous + step` can be marked with
   gpu_sieve_mark_from_base_incr() (one add mod p per prime).
   Returns 1 on success, 0 fail-closed (caller keeps the full reduction). */
int gpu_sieve_set_residue_step(gpu_sieve_ctx *ctx,
                               const uint64_t *step_limbs,
                               int step_limb_count,
                               const uint64_t *primes,
                               const uint64_t *inv_p,
                               size_t prime_count) {
    if (!ctx || !step_limbs || !primes || !inv_p) return 0;
    if (step_limb_count < 1 ||
        step_limb_count > ctx->base_limbs_capacity) {
        return 0;
    }
    if (prime_count == 0 || prime_count > ctx->max_primes) return 0;

    /* The increment kernel adds two reduced residues in 64-bit: the sum is
       exact only while 2*(p-1) < 2^64.  Real sieve tables stop around 1e9;
       a table that violates this refuses the mode (full path stays).  pmax
       also bounds the folded-step window (step_m_limit) below. */
    uint64_t pmax = 0;
    for (size_t i = 0; i < prime_count; i++) {
        if (primes[i] >= (1ULL << 62)) return 0;
        if (primes[i] > pmax) pmax = primes[i];
    }

    cudaError_t err = gpu_sieve_ensure_device(ctx->device_id);
    if (err != cudaSuccess) return 0;

    /* The prime table is fixed for the sieve lifetime: upload once. */
    if (ctx->primes_uploaded_count != prime_count) {
        err = cudaMemcpyAsync(ctx->d_primes, primes,
                              prime_count * sizeof(*primes),
                              cudaMemcpyHostToDevice, ctx->stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: H2D primes (step) failed: %s\n",
                    cudaGetErrorString(err));
            return 0;
        }
        err = cudaMemcpyAsync(ctx->d_inv_p, inv_p,
                              prime_count * sizeof(*inv_p),
                              cudaMemcpyHostToDevice, ctx->stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: H2D inv_p (step) failed: %s\n",
                    cudaGetErrorString(err));
            return 0;
        }
        ctx->primes_uploaded_count = prime_count;
    }

    err = cudaMemcpyAsync(ctx->d_base_limbs, step_limbs,
                          (size_t)step_limb_count * sizeof(*step_limbs),
                          cudaMemcpyHostToDevice, ctx->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: H2D step_limbs failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    const int tpb = 128;
    uint64_t prime_count_u64 = (uint64_t)prime_count;
    uint64_t blocks = (prime_count_u64 + tpb - 1U) / tpb;
    if (blocks > (uint64_t)UINT_MAX) return 0;

    sieve_res_timing_begin(ctx);
    gpu_sieve_residues_kernel<<<(unsigned int)blocks, tpb, 0, ctx->stream>>>(
        ctx->d_base_limbs, step_limb_count, ctx->d_primes, ctx->d_inv_p,
        ctx->d_step_mod_p, prime_count_u64);
    sieve_res_timing_end(ctx);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: set_residue_step launch failed: %s\n",
                cudaGetErrorString(err));
        ctx->t_res_stage = 0;
        return 0;
    }

    err = cudaStreamSynchronize(ctx->stream);
    sieve_res_timing_drain(ctx);
    if (err != cudaSuccess) return 0;

    ctx->step_ready_count = prime_count;
    memset(ctx->step_limbs_copy, 0, sizeof(ctx->step_limbs_copy));
    memcpy(ctx->step_limbs_copy, step_limbs,
           (size_t)step_limb_count * sizeof(uint64_t));
    ctx->step_limb_count_copy = step_limb_count;
    /* Folded-step window bound (WS-A2): gpu_sieve_window_residue computes
       v = cache + m*step and needs (m + 1) * p < 2^63.  Real tables give a
       limit far beyond any walk span; tiny limits just disable the mode. */
    if (pmax == 0) pmax = 1;
    {
        uint64_t lim = (1ULL << 63) / pmax;
        if (lim > (1ULL << 20)) lim = 1ULL << 20;
        ctx->step_m_limit = lim > 0 ? lim - 1 : 0;
    }
    return 1;
}

/* Verification (debug): recompute base mod p for every prime into scratch
   storage and count how many cached residues differ.  The cached residues
   are NOT touched, so this runs between two incremental windows. */
int gpu_sieve_residues_check(gpu_sieve_ctx *ctx,
                             const uint64_t *base_limbs,
                             int base_limb_count,
                             const uint64_t *primes,
                             const uint64_t *inv_p,
                             size_t prime_count,
                             uint64_t m_steps,
                             uint64_t *mismatch_out) {
    if (mismatch_out) *mismatch_out = 0;
    if (!ctx || !base_limbs || !primes || !inv_p || !mismatch_out) return 0;
    if (base_limb_count < 1 ||
        base_limb_count > ctx->base_limbs_capacity) {
        return 0;
    }
    if (prime_count == 0 || prime_count > ctx->max_primes) return 0;
    if (ctx->step_ready_count != prime_count) return 0;
    if (m_steps > ctx->step_m_limit) return 0;

    cudaError_t err = gpu_sieve_ensure_device(ctx->device_id);
    if (err != cudaSuccess) return 0;

    if (!ctx->d_residues_scratch) {
        err = cudaMalloc(&ctx->d_residues_scratch,
                         ctx->max_primes * sizeof(uint64_t));
        if (err != cudaSuccess) {
            ctx->d_residues_scratch = NULL;
            return 0;
        }
    }
    if (!ctx->d_mismatch) {
        err = cudaMalloc(&ctx->d_mismatch, 2U * sizeof(*ctx->d_mismatch));
        if (err != cudaSuccess) {
            ctx->d_mismatch = NULL;
            return 0;
        }
    }

    err = cudaMemcpyAsync(ctx->d_base_limbs, base_limbs,
                          (size_t)base_limb_count * sizeof(*base_limbs),
                          cudaMemcpyHostToDevice, ctx->stream);
    if (err != cudaSuccess) return 0;

    const int tpb = 128;
    uint64_t prime_count_u64 = (uint64_t)prime_count;
    uint64_t blocks = (prime_count_u64 + tpb - 1U) / tpb;
    if (blocks > (uint64_t)UINT_MAX) return 0;

    unsigned long long init[2];
    init[0] = 0;
    init[1] = ~0ULL;
    err = cudaMemcpyAsync(ctx->d_mismatch, init, sizeof(init),
                          cudaMemcpyHostToDevice, ctx->stream);
    if (err != cudaSuccess) return 0;

    sieve_res_timing_begin(ctx);
    gpu_sieve_residues_kernel<<<(unsigned int)blocks, tpb, 0, ctx->stream>>>(
        ctx->d_base_limbs, base_limb_count, ctx->d_primes, ctx->d_inv_p,
        ctx->d_residues_scratch, prime_count_u64);
    gpu_sieve_residues_compare_kernel<<<(unsigned int)blocks, tpb, 0,
                                        ctx->stream>>>(
        ctx->d_residues_scratch, ctx->d_base_mod_p, ctx->d_step_mod_p,
        ctx->d_inv_p, m_steps, ctx->d_primes, prime_count_u64,
        ctx->d_mismatch, ctx->d_mismatch + 1);
    sieve_res_timing_end(ctx);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: residues_check launch failed: %s\n",
                cudaGetErrorString(err));
        ctx->t_res_stage = 0;
        return 0;
    }

    unsigned long long out[2];
    out[0] = 0;
    out[1] = ~0ULL;
    err = cudaMemcpyAsync(out, ctx->d_mismatch, sizeof(out),
                          cudaMemcpyDeviceToHost, ctx->stream);
    if (err != cudaSuccess) return 0;

    err = cudaStreamSynchronize(ctx->stream);
    sieve_res_timing_drain(ctx);
    if (err != cudaSuccess) return 0;

    if (out[0] != 0 && out[1] < (unsigned long long)prime_count) {
        const char *dbg = getenv("GPU_SIEVE_RESIDUES_DEBUG");
        if (dbg && dbg[0] && dbg[0] != '0') {
            fprintf(stderr,
                    "gpu_sieve: first residue mismatch at prime #%llu "
                    "(p=%llu)\n", out[1],
                    (unsigned long long)primes[out[1]]);
        }
    }

    *mismatch_out = (uint64_t)out[0];
    return 1;
}

/* Host side of the row-batch fused mark: ONE residues pass for the base
   AND the row stride P, then mark row_count bitmaps (rows 0..row_count-1 of
   the row arena).  Amortizes the per-window residue cost over the batch.
   Returns 1 on success, 0 fail-closed. */
static int gpu_sieve_mark_rows_impl(gpu_sieve_ctx *ctx,
                                    uint64_t odd_interval_size,
                                    uint64_t first_odd_offset,
                                    const uint64_t *base_limbs,
                                    const uint64_t *step_limbs,
                                    int base_limb_count,
                                    uint32_t row_count,
                                    const uint64_t *primes,
                                    const uint64_t *inv_p,
                                    size_t prime_count,
                                    const gpu_sieve_ctx *early_ctx,
                                    size_t early_prime_count,
                                    uint64_t selected_rows)
{
    uint64_t start_time = gpu_sieve_clock_us();
    if (!ctx || !base_limbs || !step_limbs || !primes || !inv_p) return 0;
    if (odd_interval_size == 0 || prime_count == 0 || row_count == 0) {
        return 0;
    }
    if (first_odd_offset > 1U) return 0;
    if (base_limb_count < 1 || base_limb_count > GPU_SIEVE_MAX_BASE_LIMBS ||
        (size_t)base_limb_count * 2U > (size_t)ctx->base_limbs_capacity) {
        return 0;
    }
    if (prime_count > ctx->max_primes) return 0;
    if (early_ctx) {
        if (ctx == early_ctx || ctx->device_id != early_ctx->device_id ||
            row_count > 64 || selected_rows == 0 ||
            (row_count < 64 && (selected_rows >> row_count) != 0) ||
            early_prime_count == 0 || early_prime_count >= prime_count ||
            !early_ctx->rows_full_valid ||
            early_ctx->rows_last_count != row_count ||
            early_ctx->rows_last_odd_interval != odd_interval_size ||
            early_ctx->rows_last_first_offset != first_odd_offset ||
            early_ctx->rows_last_prime_count != early_prime_count ||
            early_ctx->rows_last_limb_count != base_limb_count ||
            early_ctx->rows_last_primes != primes ||
            early_ctx->rows_last_inv_p != inv_p ||
            memcmp(early_ctx->rows_last_base, base_limbs,
                   (size_t)base_limb_count * sizeof(uint64_t)) != 0 ||
            memcmp(early_ctx->rows_last_step, step_limbs,
                   (size_t)base_limb_count * sizeof(uint64_t)) != 0)
            return 0;
    }
    ctx->rows_full_valid = 0;

    size_t required_words = (size_t)((odd_interval_size + 63U) >> 6);
    if (required_words == 0 || required_words > ctx->max_bitmap_words) {
        return 0;
    }

    cudaError_t err = gpu_sieve_ensure_device(ctx->device_id);
    if (err != cudaSuccess) return 0;

    /* Grow the row bitmap arena (rows × max_bitmap_words). */
    if (row_count > ctx->row_bitmap_cap) {
        uint64_t *new_rows = NULL;
        err = cudaMalloc(&new_rows,
                         (size_t)row_count * ctx->max_bitmap_words *
                             sizeof(uint64_t));
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: row bitmaps alloc: %s\n",
                    cudaGetErrorString(err));
            return 0;
        }
        if (ctx->d_row_bitmaps) cudaFree(ctx->d_row_bitmaps);
        ctx->d_row_bitmaps = new_rows;
        ctx->row_bitmap_cap = row_count;
    }

    /* The prime table is fixed for the sieve lifetime: upload once. */
    if (ctx->primes_uploaded_count != prime_count) {
        err = cudaMemcpyAsync(ctx->d_primes, primes,
                              prime_count * sizeof(*primes),
                              cudaMemcpyHostToDevice, ctx->stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: row H2D primes failed: %s\n",
                    cudaGetErrorString(err));
            return 0;
        }
        err = cudaMemcpyAsync(ctx->d_inv_p, inv_p,
                              prime_count * sizeof(*inv_p),
                              cudaMemcpyHostToDevice, ctx->stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: row H2D inv_p failed: %s\n",
                    cudaGetErrorString(err));
            return 0;
        }
        ctx->primes_uploaded_count = prime_count;
    }

    /* WS-B step cache: take the base-only fast path when the cached
       step_mod_p belongs to EXACTLY these step limbs (byte compare of the
       host copy).  Any mismatch (or GPU_SIEVE_STEP_CACHE=0) keeps the old
       double reduction and refreshes the cache after a successful sync. */
    int use_cached_step = 0;
    if (ctx->rows_step_cache && ctx->step_ready_count == prime_count &&
        ctx->step_limb_count_copy == base_limb_count &&
        memcmp(ctx->step_limbs_copy, step_limbs,
               (size_t)base_limb_count * sizeof(uint64_t)) == 0) {
        use_cached_step = 1;
    }

    /* base into d_base_limbs[0..n); the step half is uploaded only when the
       step residues are not cached (then step into d_base_limbs[n..2n)). */
    err = cudaMemcpyAsync(ctx->d_base_limbs, base_limbs,
                          (size_t)base_limb_count * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, ctx->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: row H2D base_limbs failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }
    if (!use_cached_step) {
        err = cudaMemcpyAsync(ctx->d_base_limbs + base_limb_count, step_limbs,
                              (size_t)base_limb_count * sizeof(uint64_t),
                              cudaMemcpyHostToDevice, ctx->stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: row H2D step_limbs failed: %s\n",
                    cudaGetErrorString(err));
            return 0;
        }
    }

    if (early_ctx) {
        err = cudaMemcpy2DAsync(ctx->d_row_bitmaps,
                                ctx->max_bitmap_words * sizeof(uint64_t),
                                early_ctx->d_row_bitmaps,
                                early_ctx->max_bitmap_words * sizeof(uint64_t),
                                required_words * sizeof(uint64_t), row_count,
                                cudaMemcpyDeviceToDevice, ctx->stream);
    } else {
        err = cudaMemsetAsync(ctx->d_row_bitmaps, 0,
                              (size_t)row_count * ctx->max_bitmap_words *
                                  sizeof(uint64_t),
                              ctx->stream);
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: row bitmap initialization failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }

    const int tpb = 128;
    uint64_t prime_count_u64 = (uint64_t)prime_count;
    uint64_t blocks = (prime_count_u64 + tpb - 1U) / tpb;
    if (blocks > (uint64_t)UINT_MAX) return 0;

    sieve_res_timing_begin(ctx);
    if (use_cached_step) {
        gpu_sieve_rows_base_residues_kernel<<<(unsigned int)blocks, tpb, 0,
                                              ctx->stream>>>(
            ctx->d_base_limbs, base_limb_count, ctx->d_primes, ctx->d_inv_p,
            ctx->d_base_mod_p, prime_count_u64);
    } else {
        gpu_sieve_rows_residues_kernel<<<(unsigned int)blocks, tpb, 0,
                                         ctx->stream>>>(
            ctx->d_base_limbs, ctx->d_base_limbs + base_limb_count,
            base_limb_count, ctx->d_primes, ctx->d_inv_p, ctx->d_base_mod_p,
            ctx->d_step_mod_p, prime_count_u64);
    }
    sieve_res_timing_end(ctx);

    /* Arena stride: rows are laid out at max_bitmap_words intervals (the
       extractor reads row r at row_bitmaps + r*max_bitmap_words). */
    sieve_timing_begin(ctx, 1);
    uint32_t step_odd = (uint32_t)(step_limbs[0] & 1ULL);

    /* Optional split (chunked) dense marking (GPU_MARK_SPLIT=1).  The dense
       domain (p <= odd_interval_size) is a PREFIX of the sorted prime table,
       so the row walk below can be launched on the remaining suffix without
       changing its semantics at all.  Default on (isolated measurement:
       bit-exact against the row walk and
       25-38x faster, tools/bench_mark.cu). */
    uint64_t first_prime = early_ctx ? (uint64_t)early_prime_count : 0U;
    uint64_t n_small = 0;
    if (gpu_mark_split_enabled() && odd_interval_size < (1ULL << 32) &&
        gpu_mark_primes_ascending(primes, (size_t)prime_count)) {
        while (first_prime + n_small < prime_count_u64 &&
               primes[first_prime + n_small] <= odd_interval_size) {
            n_small++;
        }
    }
    if (n_small > 0) {
        uint64_t pblocks = (n_small + 127U) / 128U;
        gpu_sieve_rows_mark_prep_kernel<<<(unsigned)pblocks, 128, 0,
                                          ctx->stream>>>(
            ctx->d_primes + first_prime, ctx->d_base_mod_p + first_prime,
            ctx->d_step_mod_p + first_prime,
            first_odd_offset, step_odd, n_small, ctx->d_mark_pos0,
            ctx->d_mark_pair, ctx->d_mark_firstdec);

        uint64_t slots = gpu_mark_split_slots();
        if (slots < 1) slots = 1;
        uint64_t chunks = (odd_interval_size + slots - 1U) / slots;
        if (chunks < 1) chunks = 1;
        if (chunks > 1024U) chunks = 1024U;
        /* One work item per (prime, row, chunk); the kernel indexes the
           (prime, row) pair through a 32-bit thread index and the chunk
           through blockIdx.y (grid.x = pair blocks, grid.y = chunks). */
        uint64_t row_items = n_small * (uint64_t)row_count;
        uint64_t iblocks = (row_items + 127U) / 128U;
        if (row_items > 0 && row_items <= 0xFFFFFFFFULL &&
            iblocks <= (uint64_t)UINT_MAX) {
            dim3 grid((unsigned)iblocks, (unsigned)chunks, 1);
            if (early_ctx) {
                gpu_sieve_rows_mark_dense_split_kernel<true>
                    <<<grid, 128, 0, ctx->stream>>>(
                        ctx->d_row_bitmaps, (uint64_t)ctx->max_bitmap_words,
                        odd_interval_size, ctx->d_primes + first_prime,
                        ctx->d_mark_pos0, ctx->d_mark_pair,
                        ctx->d_mark_firstdec, ctx->d_inv_p + first_prime,
                        (uint32_t)row_items, row_count, (uint32_t)chunks,
                        slots, selected_rows);
            } else {
                gpu_sieve_rows_mark_dense_split_kernel<false>
                    <<<grid, 128, 0, ctx->stream>>>(
                        ctx->d_row_bitmaps, (uint64_t)ctx->max_bitmap_words,
                        odd_interval_size, ctx->d_primes,
                        ctx->d_mark_pos0, ctx->d_mark_pair,
                        ctx->d_mark_firstdec, ctx->d_inv_p,
                        (uint32_t)row_items, row_count, (uint32_t)chunks,
                        slots, UINT64_MAX);
            }
        } else {
            n_small = 0;   /* fail closed: row walk covers the whole table */
        }
    }

    uint64_t rest_start = first_prime + n_small;
    uint64_t rest_count = prime_count_u64 - rest_start;
    if (rest_count > 0) {
        uint64_t rblocks = (rest_count + tpb - 1U) / tpb;
        if (early_ctx) {
            gpu_sieve_rows_mark_kernel<true>
                <<<(unsigned int)rblocks, tpb, 0, ctx->stream>>>(
                    ctx->d_row_bitmaps, (uint64_t)ctx->max_bitmap_words,
                    odd_interval_size, first_odd_offset, step_odd,
                    ctx->d_primes + rest_start, ctx->d_base_mod_p + rest_start,
                    ctx->d_step_mod_p + rest_start, rest_count, row_count,
                    selected_rows);
        } else {
            gpu_sieve_rows_mark_kernel<false>
                <<<(unsigned int)rblocks, tpb, 0, ctx->stream>>>(
                    ctx->d_row_bitmaps, (uint64_t)ctx->max_bitmap_words,
                    odd_interval_size, first_odd_offset, step_odd,
                    ctx->d_primes + rest_start, ctx->d_base_mod_p + rest_start,
                    ctx->d_step_mod_p + rest_start, rest_count, row_count,
                    UINT64_MAX);
        }
    }
    sieve_timing_end(ctx);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: row mark kernel launch failed: %s\n",
                cudaGetErrorString(err));
        ctx->t_stage = 0;
        ctx->t_res_stage = 0;
        /* d_step_mod_p state is unknown: never let the cache trust it. */
        ctx->step_ready_count = 0;
        ctx->step_limb_count_copy = 0;
        return 0;
    }

    err = cudaStreamSynchronize(ctx->stream);
    sieve_timing_drain(ctx);
    sieve_res_timing_drain(ctx);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: row mark stream sync failed: %s\n",
                cudaGetErrorString(err));
        ctx->step_ready_count = 0;
        ctx->step_limb_count_copy = 0;
        return 0;
    }
    if (!use_cached_step) {
        /* The double-reduction pass just wrote fresh step residues: refresh
           the host-side cache so later batches with the same step take the
           base-only fast path. */
        memset(ctx->step_limbs_copy, 0, sizeof(ctx->step_limbs_copy));
        memcpy(ctx->step_limbs_copy, step_limbs,
               (size_t)base_limb_count * sizeof(uint64_t));
        ctx->step_limb_count_copy = base_limb_count;
        ctx->step_ready_count = prime_count;
    }
    if (!early_ctx) {
        ctx->rows_last_count = row_count;
        ctx->rows_last_odd_interval = odd_interval_size;
        ctx->rows_last_first_offset = first_odd_offset;
        ctx->rows_last_prime_count = prime_count;
        ctx->rows_last_limb_count = base_limb_count;
        memcpy(ctx->rows_last_base, base_limbs,
               (size_t)base_limb_count * sizeof(uint64_t));
        memcpy(ctx->rows_last_step, step_limbs,
               (size_t)base_limb_count * sizeof(uint64_t));
        ctx->rows_last_primes = primes;
        ctx->rows_last_inv_p = inv_p;
        ctx->rows_full_valid = 1;
    }

    uint64_t end_time = gpu_sieve_clock_us();
    ctx->last_elapsed_us = end_time >= start_time ? end_time - start_time : 0;
    return 1;
}

int gpu_sieve_mark_rows_from_base(gpu_sieve_ctx *ctx,
                                  uint64_t odd_interval_size,
                                  uint64_t first_odd_offset,
                                  const uint64_t *base_limbs,
                                  const uint64_t *step_limbs,
                                  int base_limb_count,
                                  uint32_t row_count,
                                  const uint64_t *primes,
                                  const uint64_t *inv_p,
                                  size_t prime_count)
{
    return gpu_sieve_mark_rows_impl(ctx, odd_interval_size, first_odd_offset,
                                    base_limbs, step_limbs, base_limb_count,
                                    row_count, primes, inv_p, prime_count,
                                    NULL, 0, 0);
}

int gpu_sieve_mark_selected_rows_from_base(
    gpu_sieve_ctx *ctx, const gpu_sieve_ctx *early_ctx,
    uint64_t odd_interval_size, uint64_t first_odd_offset,
    const uint64_t *base_limbs, const uint64_t *step_limbs,
    int base_limb_count, uint32_t row_count, const uint64_t *primes,
    const uint64_t *inv_p, size_t prime_count, size_t early_prime_count,
    uint64_t selected_rows)
{
    if (!early_ctx) return 0;
    return gpu_sieve_mark_rows_impl(ctx, odd_interval_size, first_odd_offset,
                                    base_limbs, step_limbs, base_limb_count,
                                    row_count, primes, inv_p, prime_count,
                                    early_ctx, early_prime_count, selected_rows);
}

int gpu_sieve_copy_row_bitmaps(gpu_sieve_ctx *ctx, uint32_t row_count,
                               uint64_t odd_interval_size,
                               uint64_t *host_bitmaps, size_t host_words)
{
    if (!ctx || !host_bitmaps || !ctx->rows_full_valid ||
        ctx->rows_last_count != row_count ||
        ctx->rows_last_odd_interval != odd_interval_size)
        return 0;
    size_t words = (size_t)((odd_interval_size + 63U) >> 6);
    if (words == 0 || row_count > SIZE_MAX / words ||
        host_words < (size_t)row_count * words)
        return 0;
    cudaError_t err = gpu_sieve_ensure_device(ctx->device_id);
    if (err == cudaSuccess)
        err = cudaMemcpy2DAsync(host_bitmaps, words * sizeof(uint64_t),
                                ctx->d_row_bitmaps,
                                ctx->max_bitmap_words * sizeof(uint64_t),
                                words * sizeof(uint64_t), row_count,
                                cudaMemcpyDeviceToHost, ctx->stream);
    if (err == cudaSuccess)
        err = cudaStreamSynchronize(ctx->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_sieve: row bitmap readback failed: %s\n",
                cudaGetErrorString(err));
        return 0;
    }
    return 1;
}

const char *gpu_sieve_device_name(const gpu_sieve_ctx *ctx) {
    return ctx ? ctx->dev_name : "";
}

/* ═══════════════════════════════════════════════════════════════════
 * Fused pipeline Stage 1: device-side extract + pack (K2).
 *
 * Scans the marked bitmap (bit=1 composite) and for every survivor packs
 *   candidate = base + first_odd_offset + 2*odd_pos
 * into AoS little-endian limbs, recording the full adder offset.  This is the
 * kernel that removes the CPU extraction/packing round-trip.
 *
 * ORDERED stream compaction in ONE block / ONE kernel: each thread owns one
 * bitmap word, counts its survivors, runs a shared-memory exclusive scan, then
 * scatters in ascending offset order (slot = prefix + local rank).  The host
 * then needs no qsort of (offset, is_prime) pairs before gap detection, and
 * there are no extra count/scan kernel launches.  Requires <= 1023 bitmap
 * words (enforced by the host side). */
__global__ static void gpu_sieve_extract_pack_kernel(
        const uint64_t *bitmap,
        uint64_t bitmap_words,
        uint64_t odd_interval_size,
        uint64_t first_odd_offset,
        const uint64_t *base_limbs,
        int active_limbs,
        uint64_t *cands_aos,
        uint64_t *offsets,
        unsigned int *d_count,
        uint32_t max_batch,
        uint64_t lo_odd,
        uint64_t hi_odd,
        uint32_t half_filter,
        uint32_t base_mod60,
        uint64_t class_mask,
        uint64_t region_start,
        uint32_t slot_base)
{
    __shared__ uint32_t sdata[1024];

    uint64_t w_lo = lo_odd >> 6;
    uint64_t w_hi = (hi_odd + 63U) >> 6;
    if (w_hi > bitmap_words) w_hi = bitmap_words;
    uint32_t n = (w_hi > w_lo) ? (uint32_t)(w_hi - w_lo) : 0;
    uint32_t tid = threadIdx.x;

    /* Phase 1: per-word survivor counts. */
    uint32_t cnt = 0;
    if (tid < n) {
        uint64_t w = w_lo + tid;
        uint64_t s = ~bitmap[w];
        if (w == w_lo && (lo_odd & 63U) != 0)
            s &= ~((1ULL << (lo_odd & 63U)) - 1ULL);
        if (w + 1U == w_hi && (hi_odd & 63U) != 0)
            s &= (1ULL << (hi_odd & 63U)) - 1ULL;
        if (half_filter) {
            uint64_t keep = 0;
            uint64_t t = s;
            uint64_t pos = w << 6;
            while (t) {
                unsigned int b = (unsigned int)__ffsll((long long)t) - 1U;
                t &= t - 1ULL;
                uint64_t offset = first_odd_offset + ((pos + b) << 1);
                if (offset < region_start) {
                    keep |= 1ULL << b;
                } else {
                    uint32_t v = (uint32_t)((base_mod60 +
                                             (offset % 60ULL)) % 60ULL);
                    if ((class_mask >> v) & 1U) keep |= 1ULL << b;
                }
            }
            s = keep;
        }
        cnt = (uint32_t)__popcll(s);
    }
    sdata[tid] = cnt;
    __syncthreads();

    /* Phase 2: exclusive scan over the padded 1024-element array. */
    for (uint32_t s = 1; s < 1024; s <<= 1) {
        uint32_t idx = (tid + 1U) * (s << 1) - 1U;
        if (idx < 1024U) sdata[idx] += sdata[idx - s];
        __syncthreads();
    }
    if (tid == 0) sdata[1023] = 0U;
    __syncthreads();
    for (uint32_t s = 512; s > 0; s >>= 1) {
        uint32_t idx = (tid + 1U) * (s << 1) - 1U;
        if (idx < 1024U) {
            uint32_t t = sdata[idx];
            sdata[idx] += sdata[idx - s];
            sdata[idx - s] = t;
        }
        __syncthreads();
    }

    if (tid == 0 && d_count) *d_count = (n > 0) ? sdata[n] : 0;
    __syncthreads();

    /* Phase 3: ordered scatter (slot = prefix + local rank). */
    if (tid < n) {
        uint64_t w = w_lo + tid;
        uint64_t survivors = ~bitmap[w];
        if (w == w_lo && (lo_odd & 63U) != 0)
            survivors &= ~((1ULL << (lo_odd & 63U)) - 1ULL);
        if (w + 1U == w_hi && (hi_odd & 63U) != 0)
            survivors &= (1ULL << (hi_odd & 63U)) - 1ULL;
        if (half_filter) {
            uint64_t keep = 0;
            uint64_t t = survivors;
            uint64_t pos = w << 6;
            while (t) {
                unsigned int b = (unsigned int)__ffsll((long long)t) - 1U;
                t &= t - 1ULL;
                uint64_t offset = first_odd_offset + ((pos + b) << 1);
                if (offset < region_start) {
                    keep |= 1ULL << b;
                } else {
                    uint32_t v = (uint32_t)((base_mod60 +
                                             (offset % 60ULL)) % 60ULL);
                    if ((class_mask >> v) & 1U) keep |= 1ULL << b;
                }
            }
            survivors = keep;
        }

        uint32_t rank = 0;
        while (survivors) {
            unsigned int b = (unsigned int)__ffsll((long long)survivors) - 1U;
            survivors &= survivors - 1ULL;

            uint64_t odd_pos = (w << 6) + (uint64_t)b;
            if (odd_pos < lo_odd || odd_pos >= hi_odd) continue;

            uint32_t slot = sdata[tid] + rank + slot_base;
            rank++;
            /* max_batch is the candidate buffer capacity, NOT the range: a
               survivor that does not fit must never be written (overrun)
               and must never be dropped silently either (a dropped prime
               makes two non-consecutive primes look consecutive = a false
               gap).  Signal it in the HIGH BIT of the count word, which the
               host already reads, so the check costs no extra CUDA call.
               The count itself is < 2^31 (bounded by the bitmap range). */
            if (slot >= max_batch) {
                if (d_count) atomicOr(d_count, 0x80000000U);
                continue;
            }

            uint64_t offset = first_odd_offset + (odd_pos << 1);
            uint64_t *cand = cands_aos + (uint64_t)slot * (uint64_t)active_limbs;
            uint64_t carry = offset;
            for (int i = 0; i < active_limbs; i++) {
                uint64_t bi = base_limbs[i];
                uint64_t sum = bi + carry;
                cand[i] = sum;
                carry = (sum < bi) ? 1ULL : 0ULL;
            }
            offsets[slot] = offset;
        }
    }
}

/* ── Parallel ordered extraction (2026-10-05) ──────────────────────────
   The single-block kernel above is ONE 1024-thread block on ONE SM and owns
   the whole per-window extract; measured at shift258/min-merit 24 it costs
   43 us/window against the mark's 51 us, i.e. it is a co-limiting stage of the
   --gap-hunt fill (and 47 of the 48 SMs are idle while it runs).  This variant
   keeps the EXACT same output contract -- ascending offsets, contiguous
   packing from slot_base, count = total keepers with the high bit as the
   capacity-overflow flag, same candidate values -- but spreads the work over
   many blocks in three deterministic steps:

     K1 count: one item per EXTRACT_ITEM_BITS-wide bit group; block-reduce the
               per-item counts into blk_tot[b]
     K2 scan:  ONE block: exclusive scan of blk_tot[] -> blk_base[b], and the
               flight total into d_count
     K3 write: same items, recomputed, scattered at
               blk_base[b] + within-block prefix + local rank + slot_base

   Determinism is what makes it safe: the output order is (block, item) and
   items map linearly onto ascending odd positions, so the result is bit-exact
   the same as the single-block scan however the blocks get scheduled.
   EXTRACT_MAX_BLOCKS covers 1023 words x 8 items = 8184 items = 32 blocks. */
/* 2026-10-25: item granularity is the extract's PARALLELISM knob, and 8 bits
   left the GPU idle on a hunt window.  Measured at shift720/p98/m30
   (54,122 slots = 846 words): ITEM_BITS=8 gives 6,768 items = 27 blocks of
   256 threads, i.e. 4.7 warps/SM, and the extract stage measured 133 us per
   window while the isolated mark pair costs 38 us -- the fill (181 us/window)
   was extract-bound with 47 of 46+ SMs idle.  MAX_BLOCKS was 64, which also
   capped the MINER's 4,224-word window (270,336 slots) at 64 blocks; it is now
   2048 so neither geometry is capped (the K2 scan is one block of 256 threads
   over par_blocks entries and stays a few us).  Any geometry whose item count
   exceeds MAX_BLOCKS*TPB still falls back to the single-block kernel, so the
   cap must stay well above the largest window. */
#define EXTRACT_ITEM_BITS 2
#define EXTRACT_TPB 256
#define EXTRACT_MAX_BLOCKS 2048
/* Below this many items the three launches cost more than the single block
   saves; small ranges (quarter-mode tail slices) stay on the old kernel. */
#define EXTRACT_PAR_MIN_ITEMS 512

/* Survivor bits of one item: an EXTRACT_ITEM_BITS-wide group of the marked
   bitmap (bit = 1 means composite), clipped to [lo_odd, hi_odd) and
   class-filtered exactly like the single-block kernel.  *pos_base_out gets the
   word-aligned position base the group's bits are relative to. */
__device__ static uint64_t extract_item_survivors(
        const uint64_t *bitmap, uint32_t idx, uint32_t w_lo,
        uint64_t lo_odd, uint64_t hi_odd,
        uint32_t half_filter, uint32_t base_mod60, uint64_t class_mask,
        uint64_t region_start, uint64_t first_odd_offset,
        uint64_t *pos_base_out)
{
    const uint32_t G = 64U / EXTRACT_ITEM_BITS;
    uint32_t widx = w_lo + (idx / G);
    uint32_t bit = (idx % G) * EXTRACT_ITEM_BITS;
    uint64_t pos_base = (uint64_t)widx << 6;
    uint64_t s = (~bitmap[widx]) &
                 (((1ULL << EXTRACT_ITEM_BITS) - 1ULL) << bit);
    /* s keeps the item's bits at their WORD positions [bit, bit+ITEM), so
       both clip masks are absolute bit masks (cut, hi_bit < 64 here). */
    if (lo_odd > pos_base) {                 /* clip the low end of the range */
        uint64_t cut = lo_odd - pos_base;
        if (cut >= (uint64_t)bit + EXTRACT_ITEM_BITS) s = 0;
        else if (cut > (uint64_t)bit) s &= ~((1ULL << cut) - 1ULL);
    }
    uint64_t hi_bit = hi_odd - pos_base;      /* exclusive; always >= 1 here */
    if (hi_bit < (uint64_t)bit + EXTRACT_ITEM_BITS) {
        if (hi_bit <= (uint64_t)bit) s = 0;
        else s &= (1ULL << hi_bit) - 1ULL;
    }
    if (half_filter && s) {
        uint64_t keep = 0;
        uint64_t t = s;
        while (t) {
            unsigned int b = (unsigned int)__ffsll((long long)t) - 1U;
            t &= t - 1ULL;
            uint64_t offset = first_odd_offset + ((pos_base + b) << 1);
            if (offset < region_start) {
                keep |= 1ULL << b;
            } else {
                uint32_t v = (uint32_t)((base_mod60 + (offset % 60ULL)) % 60ULL);
                if ((class_mask >> v) & 1U) keep |= 1ULL << b;
            }
        }
        s = keep;
    }
    *pos_base_out = pos_base;
    return s;
}

/* Exclusive block-wide scan, one value per thread, in lane-major order (the
   same order the items are laid out in).  Returns this thread's exclusive
   prefix and leaves the block total in *sh_total (shared, valid for every
   thread after the final barrier). */
__device__ static uint32_t extract_block_scan(uint32_t v, uint32_t *sh_total) {
    __shared__ uint32_t wsum[EXTRACT_TPB / 32];
    uint32_t lane = threadIdx.x & 31U;
    uint32_t warp = threadIdx.x >> 5U;
    uint32_t nwarps = blockDim.x >> 5U;
    uint32_t orig = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        uint32_t t = __shfl_up_sync(0xffffffffU, v, (uint32_t)o);
        if (lane >= (uint32_t)o) v += t;
    }
    if (lane == 31U) wsum[warp] = v;
    __syncthreads();
    if (warp == 0U) {
        uint32_t w = (lane < nwarps) ? wsum[lane] : 0U;
        uint32_t wo = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            uint32_t t = __shfl_up_sync(0xffffffffU, w, (uint32_t)o);
            if (lane >= (uint32_t)o) w += t;
        }
        if (lane < nwarps) wsum[lane] = w - wo;   /* exclusive warp prefix */
        if (lane == nwarps - 1U) *sh_total = w;   /* last inclusive = total  */
    }
    __syncthreads();
    return (v - orig) + wsum[warp];
}

__global__ static void gpu_sieve_extract_count_kernel(
        const uint64_t *bitmap, uint32_t n_items, uint32_t w_lo,
        uint64_t lo_odd, uint64_t hi_odd,
        uint32_t half_filter, uint32_t base_mod60, uint64_t class_mask,
        uint64_t region_start, uint64_t first_odd_offset,
        uint32_t *blk_tot)
{
    __shared__ uint32_t sh_total;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t cnt = 0;
    if (idx < n_items) {
        uint64_t pos_base = 0;
        uint64_t s = extract_item_survivors(bitmap, idx, w_lo, lo_odd, hi_odd,
                                            half_filter, base_mod60, class_mask,
                                            region_start, first_odd_offset,
                                            &pos_base);
        cnt = (uint32_t)__popcll(s);
    }
    (void)extract_block_scan(cnt, &sh_total);
    if (threadIdx.x == 0) blk_tot[blockIdx.x] = sh_total;
}

__global__ static void gpu_sieve_extract_scan_kernel(
        const uint32_t *blk_tot, uint32_t n_blocks,
        uint32_t *blk_base, unsigned int *d_count)
{
    __shared__ uint32_t sh_total;
    uint32_t v = (threadIdx.x < n_blocks) ? blk_tot[threadIdx.x] : 0U;
    uint32_t pre = extract_block_scan(v, &sh_total);
    if (threadIdx.x < n_blocks) blk_base[threadIdx.x] = pre;
    if (threadIdx.x == 0 && d_count) *d_count = sh_total;
}

__global__ static void gpu_sieve_extract_write_kernel(
        const uint64_t *bitmap, uint32_t n_items, uint32_t w_lo,
        uint64_t lo_odd, uint64_t hi_odd,
        uint32_t half_filter, uint32_t base_mod60, uint64_t class_mask,
        uint64_t region_start, uint64_t first_odd_offset,
        const uint32_t *blk_base,
        uint64_t *cands_aos, uint64_t *offsets, unsigned int *d_count,
        uint32_t max_batch, uint32_t slot_base, int active_limbs,
        const uint64_t *base_limbs)
{
    __shared__ uint32_t sh_total;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t pos_base = 0;
    uint64_t s = 0;
    if (idx < n_items)
        s = extract_item_survivors(bitmap, idx, w_lo, lo_odd, hi_odd,
                                   half_filter, base_mod60, class_mask,
                                   region_start, first_odd_offset, &pos_base);
    uint32_t pre = extract_block_scan((uint32_t)__popcll(s), &sh_total);
    uint32_t base = blk_base[blockIdx.x] + pre + slot_base;
    if (idx >= n_items) return;
    uint32_t rank = 0;
    while (s) {
        unsigned int b = (unsigned int)__ffsll((long long)s) - 1U;
        s &= s - 1ULL;
        uint32_t slot = base + rank;
        rank++;
        /* Same overflow contract as the single-block kernel: never write past
           the capacity, never drop a survivor silently -- flag it in the high
           bit of the count word. */
        if (slot >= max_batch) {
            if (d_count) atomicOr(d_count, 0x80000000U);
            continue;
        }
        uint64_t odd_pos = pos_base + (uint64_t)b;
        uint64_t offset = first_odd_offset + (odd_pos << 1);
        uint64_t *cand = cands_aos + (uint64_t)slot * (uint64_t)active_limbs;
        uint64_t carry = offset;
        for (int i = 0; i < active_limbs; i++) {
            uint64_t bi = base_limbs[i];
            uint64_t sum = bi + carry;
            cand[i] = sum;
            carry = (sum < bi) ? 1ULL : 0ULL;
        }
        offsets[slot] = offset;
    }
}

/* ── Single-launch ordered extract (decoupled lookback, 2026-10-06) ─────
   The three-kernel sweep above pays three launches (~2-3 us each) for a job
   whose total work is a few thousand threads - measured at shift258 the
   extract is ~13 us/window of which the kernels themselves are a small part.
   This variant does count -> block prefix -> write in ONE launch: each block
   computes its local total, publishes it as a PARTIAL aggregate, then walks
   BACKWARDS over its predecessors (the classic decoupled lookback) until it
   reads an INCLUSIVE prefix, which is its base; only then does it write its
   items' survivors.  Ordering is identical to the sweep - the output is the
   concatenation of the blocks in blockIdx order, which is ascending odd
   position - so the result is bit-identical.

   The state word is (epoch << 32) | (flag << 30) | value, written with 64-bit
   atomics: the epoch is what makes a stale state from the PREVIOUS extraction
   distinguishable from "this block has not published yet" (without it the
   walker would sum a previous window's totals - silently wrong bases).  Every
   block publishes before it walks, so the walk always makes progress. */
__global__ static void gpu_sieve_extract_fused_kernel(
        const uint64_t *bitmap, uint32_t n_items, uint32_t w_lo,
        uint64_t lo_odd, uint64_t hi_odd,
        uint32_t half_filter, uint32_t base_mod60, uint64_t class_mask,
        uint64_t region_start, uint64_t first_odd_offset,
        unsigned long long *states, uint32_t epoch,
        uint64_t *cands_aos, uint64_t *offsets, unsigned int *d_count,
        uint32_t max_batch, uint32_t slot_base, int active_limbs,
        const uint64_t *base_limbs)
{
    __shared__ uint32_t sh_total;   /* block total (from the local scan) */
    __shared__ uint32_t sh_base;    /* exclusive block prefix           */

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t pos_base = 0;
    uint64_t s = 0;
    if (idx < n_items)
        s = extract_item_survivors(bitmap, idx, w_lo, lo_odd, hi_odd,
                                   half_filter, base_mod60, class_mask,
                                   region_start, first_odd_offset, &pos_base);
    uint32_t pre = extract_block_scan((uint32_t)__popcll(s), &sh_total);

    if (threadIdx.x == 0) {
        const unsigned long long partial =
            ((unsigned long long)epoch << 32) | (1ULL << 30) |
            (unsigned long long)sh_total;
        /* Publish the partial, then walk back for an inclusive prefix. */
        __threadfence();
        atomicExch(&states[blockIdx.x], partial);
        uint32_t sum = 0;
        for (uint32_t p = blockIdx.x; p > 0; ) {
            p--;
            unsigned long long st;
            uint32_t ep, flag, val;
            do {
                st = atomicAdd(&states[p], 0ULL);
                ep = (uint32_t)(st >> 32);
            } while (ep != epoch);
            flag = (uint32_t)((st >> 30) & 3ULL);
            val = (uint32_t)(st & 0x3FFFFFFFULL);
            sum += val;
            if (flag == 2) break;      /* inclusive: predecessors counted */
        }
        uint32_t incl = sh_total + sum;
        __threadfence();
        atomicExch(&states[blockIdx.x],
                   ((unsigned long long)epoch << 32) | (2ULL << 30) |
                       (unsigned long long)incl);
        sh_base = incl - sh_total;
        /* The highest block's inclusive value IS the window total; only it
           writes the count (d_count is otherwise untouched, exactly like the
           three-kernel sweep's scan kernel). */
        if (blockIdx.x == gridDim.x - 1U && d_count) *d_count = incl;
    }
    __syncthreads();

    if (idx >= n_items) return;
    uint32_t slot = sh_base + pre + slot_base;
    uint32_t rank = 0;
    while (s) {
        unsigned int b = (unsigned int)__ffsll((long long)s) - 1U;
        s &= s - 1ULL;
        if (slot + rank >= max_batch) {
            if (d_count) atomicOr(d_count, 0x80000000U);
            rank++;
            continue;
        }
        uint64_t odd_pos = pos_base + (uint64_t)b;
        uint64_t offset = first_odd_offset + (odd_pos << 1);
        uint64_t slot_i = (uint64_t)(slot + rank);
        uint64_t *cand = cands_aos + slot_i * (uint64_t)active_limbs;
        uint64_t carry = offset;
        for (int i = 0; i < active_limbs; i++) {
            uint64_t bi = base_limbs[i];
            uint64_t sum = bi + carry;
            cand[i] = sum;
            carry = (sum < bi) ? 1ULL : 0ULL;
        }
        offsets[slot_i] = offset;
        rank++;
    }
}

/* Extract survivors + pack candidates from the currently-marked d_bitmap.
   Internal helper: copies count + offsets (and optionally packed candidates)
   back to the host.  host_cands_aos may be NULL to keep candidates on-device
   (the Stage 2/3 fused path).  Only odd positions in [lo_odd, hi_odd) are
   extracted, so the caller can slice the window into head/tail.  Output is in
   ASCENDING offset order (ordered compaction).  cand_buf selects which of the
   two device candidate buffers to write (async ping-pong). */
static int gpu_sieve_extract_pack_impl(gpu_sieve_ctx *ctx,
                                       uint64_t odd_interval_size,
                                       uint64_t first_odd_offset,
                                       uint64_t lo_odd,
                                       uint64_t hi_odd,
                                       const uint64_t *bitmap,
                                       int cand_buf,
                                       const uint64_t *base_limbs,
                                       int active_limbs,
                                       uint64_t *host_cands_aos,
                                       uint64_t *host_offsets,
                                       unsigned int *host_count,
                                       uint32_t base_mod60,
                                       uint64_t class_mask60,
                                       uint64_t region_start,
                                       uint32_t slot_base,
                                       int defer_index)
{
    if (!ctx || !bitmap || !base_limbs || !host_offsets || !host_count) {
        return 0;
    }
    if (odd_interval_size == 0 || active_limbs < 1) return 0;
    if (first_odd_offset > 1U) return 0;
    if (active_limbs > ctx->base_limbs_capacity) return 0;
    if (lo_odd >= hi_odd || hi_odd > odd_interval_size) return 0;

    size_t words = (size_t)((odd_interval_size + 63U) >> 6);
    if (words == 0 || words > ctx->max_bitmap_words) return 0;
    if (words > 1023) return 0;   /* single-block scan capacity */

    cudaError_t err = gpu_sieve_ensure_device(ctx->device_id);
    if (err != cudaSuccess) return 0;

    /* ---- Candidate-buffer RIGHT-SIZING ----------------------------------
       The buffer holds SURVIVORS, a small fraction of the odd slots
       (measured 1,000 of 17,916 per window at shift507 / 2M sieve primes),
       so one slot per odd position - what this used to allocate - is a ~18x
       VRAM over-allocation, and that over-allocation is what capped
       MINING_JUMP2_BATCH (and therefore the MR batch that feeds the GPU).
       Capacity is now: a small initial guess, right-sized after the first
       measured window, and GROWN (never truncated) if a later window needs
       more.  A dropped survivor would make two non-consecutive primes look
       consecutive - i.e. a false gap - so overflow is a hard signal, not a
       silent skip. */
    size_t accum = ctx->extract_accum ? (size_t)ctx->extract_accum : 1;
    /* A pending change is only ever applied when nothing is accumulated
       (slot_base == 0): mid-flight the accumulated layout would be
       invalidated. */
    if (slot_base == 0 && ctx->cand_cap_pending) {
        ctx->cand_cap_per_window = ctx->cand_cap_pending;
        ctx->cand_cap_pending = 0;
        ctx->max_candidates = 0;            /* force the realloc below */
    }
    if (ctx->cand_cap_per_window == 0) {
        ctx->cand_cap_per_window = ctx->cand_cap_env
                                       ? (uint64_t)ctx->cand_cap_env
                                       : gpu_sieve_cand_cap_estimate(
                                             ctx->max_odd_interval);
    }
    if (ctx->cand_cap_per_window > ctx->max_odd_interval)
        ctx->cand_cap_per_window = ctx->max_odd_interval;
    /* Honour the caller's host allocation: the host arrays hold the same
       dense layout, so the device must never be able to hold more. */
    if (ctx->cand_cap_limit) {
        uint64_t max_per_win = ctx->cand_cap_limit / accum;
        if (max_per_win == 0) {
            fprintf(stderr,
                    "gpu_sieve: host candidate capacity %llu slots is smaller "
                    "than one window (K=%u)\n",
                    (unsigned long long)ctx->cand_cap_limit,
                    (unsigned)ctx->extract_accum);
            return 0;
        }
        if (ctx->cand_cap_per_window > max_per_win)
            ctx->cand_cap_per_window = max_per_win;
    }
    size_t cap = (size_t)ctx->cand_cap_per_window * accum;
    if (ctx->cand_cap_limit && cap > (size_t)ctx->cand_cap_limit)
        cap = (size_t)ctx->cand_cap_limit;
    if (cap > (size_t)0xFFFFFFFFu) cap = (size_t)0xFFFFFFFFu;

    uint64_t w_lo = lo_odd >> 6;
    uint64_t w_hi = (hi_odd + 63U) >> 6;
    if (w_hi > (uint64_t)words) w_hi = (uint64_t)words;
    if (w_lo >= w_hi) return 0;

    /* Single-block ordered compaction: one thread per bitmap word. */
    uint32_t half_filter = (class_mask60 != UINT64_MAX) ? 1U : 0U;
    unsigned int cnt = 0;
    unsigned int ovf = 0;
    int attempt = 0;
    /* Where the kernels publish this call's survivor count.  defer_index >= 0
       means "this window's slot of the flight's count array": no host sync is
       taken here, the caller reads the whole array once per flight. */
    if (defer_index >= 0 &&
        (!ctx->d_counts || (size_t)defer_index >= ctx->counts_cap))
        return 0;
    /* Resolved INSIDE the loop below (after the one-time realloc): the realloc
       frees and re-creates ctx->d_count, so a pointer cached here would dangle
       on the first extract of every context (measured: count read back as 0 ->
       a silently truncated window). */
    unsigned int *d_cnt = NULL;

    for (;;) {
        /* (Re)allocate the extract buffers if the capacity or the limb width
           changed.  Allocating the right size ONCE and never moving it is what
           keeps async MR kernels safe: a mid-run realloc would free buffers
           referenced by in-flight CGBN kernels, hence the device sync. */
        if (ctx->max_candidates != cap ||
            ctx->active_limbs_capacity != active_limbs ||
            !ctx->d_cands_aos[0] || !ctx->d_cands_aos[1] ||
            !ctx->d_offsets || !ctx->d_count) {
            cudaDeviceSynchronize();
            if (ctx->d_cands_aos[0]) cudaFree(ctx->d_cands_aos[0]);
            if (ctx->d_cands_aos[1]) cudaFree(ctx->d_cands_aos[1]);
            if (ctx->d_offsets)   cudaFree(ctx->d_offsets);
            if (ctx->d_count)     cudaFree(ctx->d_count);
            ctx->d_cands_aos[0] = NULL;
            ctx->d_cands_aos[1] = NULL;
            ctx->d_offsets = NULL;
            ctx->d_count = NULL;
            ctx->max_candidates = 0;

            err = cudaMalloc(&ctx->d_cands_aos[0],
                             cap * (size_t)active_limbs * sizeof(uint64_t));
            if (err != cudaSuccess) {
                /* Fail-closed is correct here (the worker drops to the CPU
                   sieve), but a bare "out of memory" hides how much was needed
                   and why, and the CPU path is ~600x slower -- print the
                   numbers so an out-of-VRAM run cannot be mistaken for a slow
                   GPU. */
                size_t want = cap * (size_t)active_limbs * sizeof(uint64_t);
                size_t vfree = 0, vtotal = 0;
                cudaMemGetInfo(&vfree, &vtotal);
                fprintf(stderr,
                        "gpu_sieve: cands[0] alloc: %s\n"
                        "gpu_sieve:   needs 2 x %.0f MiB candidate buffers "
                        "(window %llu odd slots, capacity %llu slots/window "
                        "x K=%u x %d limbs); device free %.0f of %.0f MiB\n"
                        "gpu_sieve:   lower MINING_JUMP2_BATCH (now %u) or free VRAM;\n"
                        "gpu_sieve:   otherwise this worker falls back to the CPU "
                        "sieve, which is ~600x slower (measured 19 vs 11751 win/s)\n",
                        cudaGetErrorString(err), (double)want / (1024.0 * 1024.0),
                        (unsigned long long)ctx->max_odd_interval,
                        (unsigned long long)ctx->cand_cap_per_window,
                        (unsigned)ctx->extract_accum, active_limbs,
                        (double)vfree / (1024.0 * 1024.0),
                        (double)vtotal / (1024.0 * 1024.0),
                        (unsigned)ctx->extract_accum);
                return 0;
            }
            err = cudaMalloc(&ctx->d_cands_aos[1],
                             cap * (size_t)active_limbs * sizeof(uint64_t));
            if (err != cudaSuccess) {
                size_t want = cap * (size_t)active_limbs * sizeof(uint64_t);
                size_t vfree = 0, vtotal = 0;
                cudaMemGetInfo(&vfree, &vtotal);
                fprintf(stderr,
                        "gpu_sieve: cands[1] alloc: %s\n"
                        "gpu_sieve:   needs 2 x %.0f MiB candidate buffers "
                        "(window %llu odd slots, capacity %llu slots/window "
                        "x K=%u x %d limbs); device free %.0f of %.0f MiB\n"
                        "gpu_sieve:   lower MINING_JUMP2_BATCH (now %u) or free VRAM;\n"
                        "gpu_sieve:   otherwise this worker falls back to the CPU "
                        "sieve, which is ~600x slower (measured 19 vs 11751 win/s)\n",
                        cudaGetErrorString(err), (double)want / (1024.0 * 1024.0),
                        (unsigned long long)ctx->max_odd_interval,
                        (unsigned long long)ctx->cand_cap_per_window,
                        (unsigned)ctx->extract_accum, active_limbs,
                        (double)vfree / (1024.0 * 1024.0),
                        (double)vtotal / (1024.0 * 1024.0),
                        (unsigned)ctx->extract_accum);
                return 0;
            }
            err = cudaMalloc(&ctx->d_offsets, cap * sizeof(uint64_t));
            if (err != cudaSuccess) { fprintf(stderr, "gpu_sieve: offsets alloc: %s\n",
                                              cudaGetErrorString(err)); return 0; }
            err = cudaMalloc(&ctx->d_count, sizeof(unsigned int));
            if (err != cudaSuccess) { fprintf(stderr, "gpu_sieve: count alloc: %s\n",
                                              cudaGetErrorString(err)); return 0; }
            ctx->max_candidates = cap;
            ctx->active_limbs_capacity = active_limbs;
        }

        /* Where this call's count goes: resolved HERE, after the realloc
           above, so it can never point at a freed buffer. */
        d_cnt = (defer_index >= 0) ? ctx->d_counts + defer_index
                                   : ctx->d_count;
        if (!d_cnt) return 0;

        /* Upload the base (independent of whether mark_from_base already did). */
        err = cudaMemcpyAsync(ctx->d_base_limbs, base_limbs,
                              (size_t)active_limbs * sizeof(*base_limbs),
                              cudaMemcpyHostToDevice, ctx->stream);
        if (err != cudaSuccess) return 0;

        sieve_timing_begin(ctx, 2);
        /* Parallel ordered extraction when the range is wide enough to pay for
           the three launches (see the kernel block above): ORDERS ARE
           IDENTICAL to the single-block scan, so this is a pure throughput
           switch.  Any failure to set it up falls back to the old kernel. */
        uint64_t n_words_sel = w_hi - w_lo;
        uint64_t n_items_sel = n_words_sel * (64U / EXTRACT_ITEM_BITS);
        uint32_t par_blocks = 0;
        if (n_items_sel >= (uint64_t)EXTRACT_PAR_MIN_ITEMS &&
            n_items_sel <= (uint64_t)EXTRACT_MAX_BLOCKS * EXTRACT_TPB) {
            par_blocks = (uint32_t)((n_items_sel + EXTRACT_TPB - 1) / EXTRACT_TPB);
            if (!ctx->d_ext_scan) {
                if (cudaMalloc(&ctx->d_ext_scan,
                               2U * EXTRACT_MAX_BLOCKS * sizeof(uint32_t)) ==
                        cudaSuccess)
                    ctx->ext_scan_ok = 1;
            }
            if (!ctx->d_ext_scan) par_blocks = 0;   /* fall back, fail-safe */
        }
        int fused = 0;
        if (par_blocks > 0 && gpu_extract_fused_enabled()) {
            if (!ctx->d_ext_states &&
                cudaMalloc(&ctx->d_ext_states,
                           EXTRACT_MAX_BLOCKS * sizeof(unsigned long long)) ==
                    cudaSuccess) {
                /* Zero once so the very first extraction cannot read a
                   garbage state whose random high bits happen to match the
                   epoch (the epoch starts at 1). */
                if (cudaMemsetAsync(
                        ctx->d_ext_states, 0,
                        EXTRACT_MAX_BLOCKS * sizeof(unsigned long long),
                        ctx->stream) != cudaSuccess) {
                    cudaFree(ctx->d_ext_states);
                    ctx->d_ext_states = NULL;
                } else {
                    ctx->ext_epoch = 0;
                }
            }
            if (ctx->d_ext_states) fused = 1;
        }
        if (fused) {
            ctx->ext_epoch++;
            gpu_sieve_extract_fused_kernel<<<par_blocks, EXTRACT_TPB, 0,
                                             ctx->stream>>>(
                bitmap, (uint32_t)n_items_sel, (uint32_t)w_lo, lo_odd, hi_odd,
                half_filter, base_mod60, class_mask60, region_start,
                first_odd_offset, ctx->d_ext_states, ctx->ext_epoch,
                ctx->d_cands_aos[cand_buf & 1], ctx->d_offsets, d_cnt,
                (uint32_t)ctx->max_candidates, slot_base, active_limbs,
                ctx->d_base_limbs);
        } else if (par_blocks > 0) {
            uint32_t *d_tot = ctx->d_ext_scan;
            uint32_t *d_base = ctx->d_ext_scan + EXTRACT_MAX_BLOCKS;
            gpu_sieve_extract_count_kernel<<<par_blocks, EXTRACT_TPB, 0,
                                             ctx->stream>>>(
                bitmap, (uint32_t)n_items_sel, (uint32_t)w_lo, lo_odd, hi_odd,
                half_filter, base_mod60, class_mask60, region_start,
                first_odd_offset, d_tot);
            gpu_sieve_extract_scan_kernel<<<1, EXTRACT_TPB, 0, ctx->stream>>>(
                d_tot, par_blocks, d_base, d_cnt);
            gpu_sieve_extract_write_kernel<<<par_blocks, EXTRACT_TPB, 0,
                                             ctx->stream>>>(
                bitmap, (uint32_t)n_items_sel, (uint32_t)w_lo, lo_odd, hi_odd,
                half_filter, base_mod60, class_mask60, region_start,
                first_odd_offset, d_base, ctx->d_cands_aos[cand_buf & 1],
                ctx->d_offsets, d_cnt, (uint32_t)ctx->max_candidates,
                slot_base, active_limbs, ctx->d_base_limbs);
        } else
        gpu_sieve_extract_pack_kernel<<<1, 1024, 0, ctx->stream>>>(
            bitmap, (uint64_t)words, odd_interval_size,
            first_odd_offset, ctx->d_base_limbs, active_limbs,
            ctx->d_cands_aos[cand_buf & 1], ctx->d_offsets, d_cnt,
            (uint32_t)ctx->max_candidates, lo_odd, hi_odd, half_filter,
            base_mod60, class_mask60, region_start, slot_base);
        sieve_timing_end(ctx);

        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: extract_pack launch: %s\n",
                    cudaGetErrorString(err));
            ctx->t_stage = 0;
            return 0;
        }

        if (defer_index >= 0) {
            /* DEFERRED: the count stays in d_counts[defer_index] and the
               offsets copy is issued over the window's WHOLE stride slice (the
               count is not known yet), so it rides in stream order behind the
               kernels.  Slots past the true count hold stale offsets but are
               never read: the scan is bounded by b->count[i].

               A single bulk copy of the flight's offset block at the flight
               boundary was tried and is SLOWER (ABBA 2026-10-25: 5,277.9 vs
               5,595.7 win/s = -5.7%): the 76 MB D2H then sits in the critical
               path before the scan, while per-window copies interleave with
               the GPU work and are free (the host side is hidden either way). */
            size_t stride = (accum && ctx->cand_cap_limit)
                                ? (size_t)(ctx->cand_cap_limit / accum) : 0;
            if (stride == 0 ||
                (uint64_t)slot_base + (uint64_t)stride >
                    (uint64_t)ctx->max_candidates)
                return 0;
            err = cudaMemcpyAsync(host_offsets,
                                  ctx->d_offsets + (size_t)slot_base,
                                  stride * sizeof(uint64_t),
                                  cudaMemcpyDeviceToHost, ctx->stream);
            if (err != cudaSuccess) return 0;
            if (host_count) *host_count = 0;
            return 1;
        }

        /* Read the survivor count first (async + stream sync), then copy only
           the valid entries.  Using a full-buffer copy would transfer ~1 MB of
           dead slots per window; using synchronous cudaMemcpy would insert
           DEVICE-WIDE syncs that serialize concurrent workers' streams.  The
           count's high bit is the capacity-overflow flag (see the kernel).
           This is the ONE stream sync the fill path pays per window in
           fill-pipeline mode (the offset copy below rides in stream order). */
        cnt = 0;
        ovf = 0;
        /* PINNED destination: `&cnt` is a stack (pageable) address, so
           cudaMemcpyAsync from it cannot be a real async DMA -- the driver
           stages it and the round trip costs ~100 us.  The fill path pays this
           readback once per WINDOW, and it was the dominant term of the fill
           (measured 2026-10-25 at shift720/p98/m30, K=2048: the fill is
           181 us/window while the extract kernel itself is ~10 us and the
           mark pair ~24 us; the fill is insensitive to the mark chunk size,
           the prime-table depth 2e5..1e7 and the extract kernel count).
           Copy into ctx-owned pinned memory instead. */
        if (!ctx->h_count_pinned) {
            if (cudaHostAlloc((void **)&ctx->h_count_pinned,
                              sizeof(unsigned int),
                              cudaHostAllocDefault) != cudaSuccess)
                ctx->h_count_pinned = NULL;
        }
        void *h_cnt = ctx->h_count_pinned ? (void *)ctx->h_count_pinned
                                          : (void *)&cnt;
        err = cudaMemcpyAsync(h_cnt, ctx->d_count, sizeof(cnt),
                              cudaMemcpyDeviceToHost, ctx->stream);
        if (err != cudaSuccess) return 0;
        err = cudaStreamSynchronize(ctx->stream);
        sieve_timing_drain_deferred(ctx);
        sieve_timing_drain(ctx);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_sieve: extract_pack count sync: %s\n",
                    cudaGetErrorString(err));
            return 0;
        }
        if (ctx->h_count_pinned)
            cnt = *ctx->h_count_pinned;
        if (cnt & 0x80000000U) {
            ovf = 1;
            cnt &= 0x7FFFFFFFU;
        }
        /* Overflow detection independent of the kernel flag: the highest slot
           a survivor can be assigned in this call is slot_base + cnt - 1, so
           slot_base + cnt > capacity is EXACTLY equivalent to the kernels'
           `slot >= max_batch` test - and unlike the flag it cannot be lost to a
           write order (the single-launch fused extract writes the count from
           its last block while another block may set the flag later, which
           would otherwise drop survivors silently). */
        if (!ovf && (uint64_t)slot_base + (uint64_t)cnt >
                        (uint64_t)ctx->max_candidates)
            ovf = 1;

        if (!ovf) break;

        /* Denser window than the reserved capacity: grow, never truncate. */
        uint64_t need = (uint64_t)cnt + 64U;
        uint64_t by_slot =
            ((uint64_t)slot_base + (uint64_t)cnt + 64U + accum - 1U) / accum;
        if (by_slot > need) need = by_slot;
        uint64_t grown = ctx->cand_cap_per_window * 2U;
        if (grown < need) grown = need;
        if (grown > ctx->max_odd_interval) grown = ctx->max_odd_interval;
        if (ctx->cand_cap_limit) {
            uint64_t max_per_win = ctx->cand_cap_limit / accum;
            if (grown > max_per_win) grown = max_per_win;
        }
        if (!ctx->cand_cap_reported) {
            ctx->cand_cap_reported = 1;
            fprintf(stderr,
                    "gpu_sieve: candidate buffer too small: %u survivors do not "
                    "fit in %llu slots/window x K=%u; raising to %llu "
                    "slots/window (this is the survivor density, not a bug)\n",
                    cnt, (unsigned long long)ctx->cand_cap_per_window,
                    (unsigned)ctx->extract_accum, (unsigned long long)grown);
        }
        if (grown <= ctx->cand_cap_per_window || attempt >= 3) {
            fprintf(stderr,
                    "gpu_sieve: candidate buffer cannot grow further "
                    "(%llu slots/window x K=%u already); failing this "
                    "extraction closed rather than dropping survivors\n",
                    (unsigned long long)ctx->cand_cap_per_window,
                    (unsigned)ctx->extract_accum);
            ctx->cand_cap_pending = 0;
            ctx->max_candidates = 0;
            return 0;
        }
        if (slot_base != 0) {
            /* The accumulated layout of this flight is invalid (a window was
               truncated); apply the new capacity at the next flight boundary
               and fail this call so the caller falls back for this window. */
            ctx->cand_cap_pending = grown;
            ctx->max_candidates = 0;
            return 0;
        }
        ctx->cand_cap_per_window = grown;
        cap = (size_t)ctx->cand_cap_per_window * accum;
        if (cap > (size_t)0xFFFFFFFFu) cap = (size_t)0xFFFFFFFFu;
        ctx->max_candidates = 0;    /* force the realloc in the next round */
        attempt++;
    }

    if ((uint64_t)cnt > (hi_odd - lo_odd)) cnt = (unsigned int)(hi_odd - lo_odd);
    *host_count = cnt;

    if (cnt > 0) {
        err = cudaMemcpyAsync(host_offsets, ctx->d_offsets + (size_t)slot_base,
                              (size_t)cnt * sizeof(uint64_t),
                              cudaMemcpyDeviceToHost, ctx->stream);
        if (err != cudaSuccess) return 0;
        if (host_cands_aos) {
            err = cudaMemcpyAsync(host_cands_aos,
                                  ctx->d_cands_aos[cand_buf & 1] +
                                      (size_t)slot_base * (size_t)active_limbs,
                                  (size_t)cnt * (size_t)active_limbs *
                                      sizeof(uint64_t),
                                  cudaMemcpyDeviceToHost, ctx->stream);
            if (err != cudaSuccess) return 0;
        }
        /* Fill-pipeline mode: leave this copy in flight.  It is ordered ahead
           of the caller's next sieve-stream sync (the next window's count read
           inside this same function, or gpu_sieve_sync_stream() at a flight
           boundary), and the offsets are only ever consumed by the caller after
           that -- so the second round trip per window disappears without
           widening any buffer or moving any data.  Every other caller keeps the
           synchronous behaviour. */
        if (!ctx->fill_pipeline) {
            err = cudaStreamSynchronize(ctx->stream);
            sieve_timing_drain_deferred(ctx);
            if (err != cudaSuccess) {
                fprintf(stderr, "gpu_sieve: extract_pack sync: %s\n",
                        cudaGetErrorString(err));
                return 0;
            }
        }
    }

    /* Right-size after the FIRST measured window: 4x the observed survivors
       plus slack.  The survivor density is a property of the cover and the
       sieve depth, so it is near-constant across windows (measured 1,000.2 +
       -0.3 per window over 380k windows), which makes 4x a wide margin.  The
       change is *pending*: it is applied at the next slot_base == 0 call, so
       the flight being accumulated now is untouched. */
    if (slot_base == 0 && !ctx->cand_cap_calibrated) {
        ctx->cand_cap_calibrated = 1;
        if ((uint64_t)cnt > ctx->cand_cap_measured)
            ctx->cand_cap_measured = cnt;
        uint64_t want = (uint64_t)cnt * 4U + 1024U;
        if (want < (uint64_t)GPU_EXTRACT_CAND_CAP_MIN)
            want = (uint64_t)GPU_EXTRACT_CAND_CAP_MIN;
        if (want < ctx->cand_cap_per_window) {
            ctx->cand_cap_pending = want;
            if (!ctx->cand_cap_reported) {
                ctx->cand_cap_reported = 1;
                fprintf(stderr,
                        "gpu_sieve: candidate buffer right-sized to %llu "
                        "slots/window (%u survivors measured in the first "
                        "window; was %llu = one slot per odd position)\n",
                        (unsigned long long)want, cnt,
                        (unsigned long long)ctx->cand_cap_per_window);
            }
        }
    }
    return 1;
}

/* Stage 1/parity-test entry: extract + pack with a host copy of candidates. */
int gpu_sieve_extract_pack(gpu_sieve_ctx *ctx,
                           uint64_t odd_interval_size,
                           uint64_t first_odd_offset,
                           const uint64_t *base_limbs,
                           int active_limbs,
                           uint64_t *host_cands_aos,
                           uint64_t *host_offsets,
                           unsigned int *host_count,
                           uint32_t base_mod60,
                           uint64_t class_mask60,
                           uint64_t region_start)
{
    return gpu_sieve_extract_pack_impl(ctx, odd_interval_size, first_odd_offset,
                                       0, odd_interval_size,
                                       ctx->d_bitmap[0], 0, base_limbs,
                                       active_limbs, host_cands_aos,
                                       host_offsets, host_count,
                                       base_mod60, class_mask60,
                                       region_start, 0, -1);
}

/* Fused Stage 3: extract + pack keeping candidates on-device (no D→H cand
   copy).  Returns the packed AoS device pointer via *d_cands_out, and still
   copies the survivor offsets + count to the host for gap detection.  The
   output is in ascending offset order. */
int gpu_sieve_extract_pack_device(gpu_sieve_ctx *ctx,
                                  uint64_t odd_interval_size,
                                  uint64_t first_odd_offset,
                                  const uint64_t *base_limbs,
                                  int active_limbs,
                                  uint64_t **d_cands_out,
                                  uint64_t *host_offsets,
                                  unsigned int *host_count,
                                  uint32_t base_mod60,
                                  uint64_t class_mask60,
                                  uint64_t region_start)
{
    if (!d_cands_out) return 0;
    *d_cands_out = NULL;
    if (!gpu_sieve_extract_pack_impl(ctx, odd_interval_size, first_odd_offset,
                                     0, odd_interval_size,
                                     ctx->d_bitmap[0], 0, base_limbs,
                                     active_limbs, NULL, host_offsets,
                                     host_count, base_mod60, class_mask60,
                                     region_start, 0, -1)) {
        return 0;
    }
    *d_cands_out = ctx->d_cands_aos[0];
    return 1;
}

/* Range-limited device extract (fused smart-scan tail-skip).  cand_buf
   selects the device candidate buffer (0/1) for the async ping-pong. */
int gpu_sieve_extract_pack_device_range(gpu_sieve_ctx *ctx,
                                        uint64_t odd_interval_size,
                                        uint64_t first_odd_offset,
                                        uint64_t lo_odd,
                                        uint64_t hi_odd,
                                        int cand_buf,
                                        const uint64_t *base_limbs,
                                        int active_limbs,
                                        uint64_t **d_cands_out,
                                        uint64_t *host_offsets,
                                        unsigned int *host_count,
                                        uint32_t base_mod60,
                                        uint64_t class_mask60,
                                        uint64_t region_start,
                                        uint32_t slot_base)
{
    if (!d_cands_out) return 0;
    *d_cands_out = NULL;
    if (!gpu_sieve_extract_pack_impl(ctx, odd_interval_size, first_odd_offset,
                                     lo_odd, hi_odd,
                                     ctx->d_bitmap[0], cand_buf,
                                     base_limbs,
                                     active_limbs, NULL, host_offsets,
                                     host_count, base_mod60, class_mask60,
                                     region_start, slot_base, -1)) {
        return 0;
    }
    *d_cands_out = ctx->d_cands_aos[cand_buf & 1];
    return 1;
}

/* Accumulation variant (MR batch across K windows): reads the bitmap of
   bitmap_buf but packs candidates into candidate buffer cand_buf at
   slot_base (contiguous packing across windows). */
int gpu_sieve_extract_pack_device_range_ex(gpu_sieve_ctx *ctx,
                                           uint64_t odd_interval_size,
                                           uint64_t first_odd_offset,
                                           uint64_t lo_odd,
                                           uint64_t hi_odd,
                                           int bitmap_buf,
                                           int cand_buf,
                                           const uint64_t *base_limbs,
                                           int active_limbs,
                                           uint64_t **d_cands_out,
                                           uint64_t *host_offsets,
                                           unsigned int *host_count,
                                           uint32_t base_mod60,
                                           uint64_t class_mask60,
                                           uint64_t region_start,
                                           uint32_t slot_base)
{
    if (!d_cands_out) return 0;
    *d_cands_out = NULL;
    if (!gpu_sieve_extract_pack_impl(ctx, odd_interval_size, first_odd_offset,
                                     lo_odd, hi_odd,
                                     ctx->d_bitmap[bitmap_buf & 1], cand_buf,
                                     base_limbs,
                                     active_limbs, NULL, host_offsets,
                                     host_count, base_mod60, class_mask60,
                                     region_start, slot_base, -1)) {
        return 0;
    }
    *d_cands_out = ctx->d_cands_aos[cand_buf & 1] +
                   (size_t)slot_base * (size_t)active_limbs;
    return 1;
}

/* Row-bitmap accumulation variant: like gpu_sieve_extract_pack_device_range_ex
   but reads an explicit device bitmap (a row of the row arena) instead of a
   ping-pong bitmap.  Used by the CRT row-walk fused path. */
int gpu_sieve_extract_pack_device_range_bitmap(
    gpu_sieve_ctx *ctx,
    const uint64_t *bitmap,
    uint64_t odd_interval_size,
    uint64_t first_odd_offset,
    uint64_t lo_odd,
    uint64_t hi_odd,
    int cand_buf,
    const uint64_t *base_limbs,
    int active_limbs,
    uint64_t **d_cands_out,
    uint64_t *host_offsets,
    unsigned int *host_count,
    uint32_t base_mod60,
    uint64_t class_mask60,
    uint64_t region_start,
    uint32_t slot_base)
{
    if (!d_cands_out || !bitmap) return 0;
    *d_cands_out = NULL;
    if (!gpu_sieve_extract_pack_impl(ctx, odd_interval_size, first_odd_offset,
                                     lo_odd, hi_odd, bitmap, cand_buf,
                                     base_limbs,
                                     active_limbs, NULL, host_offsets,
                                     host_count, base_mod60, class_mask60,
                                     region_start, slot_base, -1)) {
        return 0;
    }
    *d_cands_out = ctx->d_cands_aos[cand_buf & 1] +
                   (size_t)slot_base * (size_t)active_limbs;
    return 1;
}

/* ── Deferred per-window survivor counts ────────────────────────────────
   The gap-hunt fill used to pay ONE cudaStreamSynchronize per window just to
   learn that window's survivor count (it needs the count to place the next
   window's survivors in the packed candidate buffer).  Measured 2026-10-25 at
   shift720/p98/m40, K=2048: the fill is 179 us/window of which the isolated
   kernels are ~53 us, and the per-window cost splits as ~147 us fixed +
   0.59 ns/slot -- i.e. 82% of the wall is that fixed, per-window round trip.

   With a FIXED per-window stride the placement is known WITHOUT the count, so:
     gpu_sieve_defer_prepare(ctx, K)     -- count array + pinned mirror, once
     ... gpu_sieve_extract_pack_device_defer(..., defer_index=i) per window
     gpu_sieve_counts_request(ctx, K)    -- one D2H of all K counts
     <caller syncs its stream>            -- e.g. gpu_sieve_sync_stream
     gpu_sieve_counts_host(ctx)          -- K counts, host-visible
   The caller must fail closed if any count exceeds its stride (a window would
   have spilled into the next window's slice). */
int gpu_sieve_defer_prepare(gpu_sieve_ctx *ctx, size_t windows) {
    if (!ctx || windows == 0) return 0;
    if (ctx->counts_cap >= windows && ctx->d_counts && ctx->h_counts_pinned)
        return 1;
    if (ctx->d_counts) { cudaFree(ctx->d_counts); ctx->d_counts = NULL; }
    if (ctx->h_counts_pinned) {
        cudaFreeHost(ctx->h_counts_pinned);
        ctx->h_counts_pinned = NULL;
    }
    ctx->counts_cap = 0;
    if (cudaMalloc(&ctx->d_counts, windows * sizeof(unsigned int)) !=
        cudaSuccess) {
        ctx->d_counts = NULL;
        return 0;
    }
    if (cudaHostAlloc((void **)&ctx->h_counts_pinned,
                      windows * sizeof(unsigned int),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaMemset(ctx->d_counts, 0, windows * sizeof(unsigned int)) !=
            cudaSuccess) {
        if (ctx->h_counts_pinned) {
            cudaFreeHost(ctx->h_counts_pinned);
            ctx->h_counts_pinned = NULL;
        }
        cudaFree(ctx->d_counts);
        ctx->d_counts = NULL;
        return 0;
    }
    ctx->counts_cap = windows;
    return 1;
}

int gpu_sieve_counts_request(gpu_sieve_ctx *ctx, size_t windows) {
    if (!ctx || !ctx->d_counts || !ctx->h_counts_pinned) return 0;
    if (windows == 0 || windows > ctx->counts_cap) return 0;
    return cudaMemcpyAsync(ctx->h_counts_pinned, ctx->d_counts,
                           windows * sizeof(unsigned int),
                           cudaMemcpyDeviceToHost, ctx->stream) == cudaSuccess
               ? 1 : 0;
}

const unsigned int *gpu_sieve_counts_host(gpu_sieve_ctx *ctx) {
    return ctx ? ctx->h_counts_pinned : NULL;
}

/* Extract one window whose survivor count goes to d_counts[defer_index]
   instead of being read back here.  slot_base must be the window's FIXED
   stride base; the offsets are copied over the whole stride slice and are
   valid up to (not including) the count the caller reads back later. */
int gpu_sieve_extract_pack_device_defer(gpu_sieve_ctx *ctx,
                                        uint64_t odd_interval_size,
                                        uint64_t first_odd_offset,
                                        uint64_t lo_odd,
                                        uint64_t hi_odd,
                                        int bitmap_buf,
                                        int cand_buf,
                                        const uint64_t *base_limbs,
                                        int active_limbs,
                                        uint64_t *host_offsets,
                                        uint32_t slot_base,
                                        int defer_index,
                                        uint32_t base_mod60,
                                        uint64_t class_mask60,
                                        uint64_t region_start) {
    unsigned int dummy_count = 0;
    if (defer_index < 0) return 0;
    return gpu_sieve_extract_pack_impl(ctx, odd_interval_size, first_odd_offset,
                                       lo_odd, hi_odd,
                                       ctx->d_bitmap[bitmap_buf & 1], cand_buf,
                                       base_limbs, active_limbs, NULL,
                                       host_offsets, &dummy_count,
                                       base_mod60, class_mask60, region_start,
                                       slot_base, defer_index);
}

/* Deferred-count extract from an explicit device bitmap (a row of the row
   arena written by gpu_sieve_mark_rows_from_base). */
int gpu_sieve_extract_pack_device_defer_bitmap(gpu_sieve_ctx *ctx,
                                               const uint64_t *bitmap,
                                               uint64_t odd_interval_size,
                                               uint64_t first_odd_offset,
                                               uint64_t lo_odd,
                                               uint64_t hi_odd,
                                               int cand_buf,
                                               const uint64_t *base_limbs,
                                               int active_limbs,
                                               uint64_t *host_offsets,
                                               uint32_t slot_base,
                                               int defer_index,
                                               uint32_t base_mod60,
                                               uint64_t class_mask60,
                                               uint64_t region_start) {
    unsigned int dummy_count = 0;
    if (defer_index < 0 || !bitmap) return 0;
    return gpu_sieve_extract_pack_impl(ctx, odd_interval_size, first_odd_offset,
                                       lo_odd, hi_odd, bitmap, cand_buf,
                                       base_limbs, active_limbs, NULL,
                                       host_offsets, &dummy_count,
                                       base_mod60, class_mask60, region_start,
                                       slot_base, defer_index);
}

/* Device pointer of row r in the row bitmap arena (NULL when unavailable). */
uint64_t *gpu_sieve_row_bitmap(gpu_sieve_ctx *ctx, uint32_t row) {
    if (!ctx || !ctx->d_row_bitmaps || row >= ctx->row_bitmap_cap) {
        return NULL;
    }
    return ctx->d_row_bitmaps + (size_t)row * ctx->max_bitmap_words;
}

/* Size the extract candidate buffers for K-window MR batch accumulation.
   Must be called before the first extract when K > 1. */
void gpu_sieve_set_extract_accum(gpu_sieve_ctx *ctx, uint32_t k) {
    if (!ctx) return;
    ctx->extract_accum = k ? k : 1;
}

/* Fix the per-window candidate capacity (= the stride of the deferred-count
   layout).  Callers that use gpu_sieve_extract_pack_device_defer MUST pin it
   so the host and the device agree on the per-window slice; right-sizing is
   skipped in that mode. */
void gpu_sieve_set_cand_cap(gpu_sieve_ctx *ctx, uint64_t per_window) {
    if (!ctx || per_window == 0) return;
    if (ctx->cand_cap_per_window != per_window) {
        ctx->cand_cap_per_window = per_window;
        ctx->cand_cap_pending = 0;
        ctx->max_candidates = 0;      /* forces the one-time realloc */
    }
}

uint64_t gpu_sieve_cand_cap_per_window(const gpu_sieve_ctx *ctx) {
    return ctx ? ctx->cand_cap_per_window : 0;
}

/* Pin a caller-owned host buffer for real async DMA (see the note at the
   hunt's call site).  Returns 1 when pinned. */
int gpu_sieve_pin_host(void *ptr, size_t bytes) {
    if (!ptr || bytes == 0) return 0;
    return cudaHostRegister(ptr, bytes, cudaHostRegisterDefault) == cudaSuccess
               ? 1 : 0;
}

void gpu_sieve_set_cand_cap_limit(gpu_sieve_ctx *ctx, uint64_t slots) {
    if (!ctx) return;
    ctx->cand_cap_limit = slots;
}

/* The capacity the candidate buffers will START with for a given window
   geometry: the same rule gpu_sieve_extract_pack_impl applies at its first
   extract (max(floor, odd_interval/8), never more than the odd interval
   itself).  Used by callers that need to report or budget VRAM up front. */
uint64_t gpu_sieve_cand_cap_estimate(uint64_t max_odd_interval) {
    uint64_t init = max_odd_interval / 8U;
    if (init < (uint64_t)GPU_EXTRACT_CAND_CAP_MIN)
        init = (uint64_t)GPU_EXTRACT_CAND_CAP_MIN;
    if (init > max_odd_interval) init = max_odd_interval;
    return init;
}

int gpu_sieve_mem_info(gpu_sieve_ctx *ctx, size_t *free_bytes,
                       size_t *total_bytes) {
    if (!ctx) return -1;
    if (gpu_sieve_ensure_device(ctx->device_id) != cudaSuccess) return -1;
    size_t vfree = 0, vtotal = 0;
    if (cudaMemGetInfo(&vfree, &vtotal) != cudaSuccess) return -1;
    if (free_bytes) *free_bytes = vfree;
    if (total_bytes) *total_bytes = vtotal;
    return 0;
}

/* Device AoS candidate buffer of ping-pong buf (0/1). */
uint64_t *gpu_sieve_candidate_buffer(gpu_sieve_ctx *ctx, int buf) {
    return ctx ? ctx->d_cands_aos[buf & 1] : NULL;
}

/* Device ping-pong bitmap written by gpu_sieve_mark_from_base /
   gpu_sieve_mark_batch_from_bases (buf 0/1). */
uint64_t *gpu_sieve_pingpong_bitmap(gpu_sieve_ctx *ctx, int buf) {
    return ctx ? ctx->d_bitmap[buf & 1] : NULL;
}

/* Device-side survivor offsets (scratch, see gpu_sieve.h). */
const uint64_t *gpu_sieve_device_offsets(gpu_sieve_ctx *ctx) {
    return ctx ? ctx->d_offsets : NULL;
}

void gpu_sieve_destroy(gpu_sieve_ctx *ctx) {
    if (!ctx) return;

    (void)gpu_sieve_ensure_device(ctx->device_id);
    if (ctx->d_primes) cudaFree(ctx->d_primes);
    if (ctx->d_base_mod_p) cudaFree(ctx->d_base_mod_p);
    if (ctx->d_inv_p) cudaFree(ctx->d_inv_p);
    if (ctx->d_base_offsets) cudaFree(ctx->d_base_offsets);
    if (ctx->d_mark_pos0) cudaFree(ctx->d_mark_pos0);
    if (ctx->d_mark_pair) cudaFree(ctx->d_mark_pair);
    if (ctx->d_mark_firstdec) cudaFree(ctx->d_mark_firstdec);
    if (ctx->d_mark_pos1) cudaFree(ctx->d_mark_pos1);
    if (ctx->d_bitmap[0]) cudaFree(ctx->d_bitmap[0]);
    if (ctx->d_bitmap[1]) cudaFree(ctx->d_bitmap[1]);
    if (ctx->d_base_limbs) cudaFree(ctx->d_base_limbs);
    if (ctx->d_cands_aos[0]) cudaFree(ctx->d_cands_aos[0]);
    if (ctx->d_cands_aos[1]) cudaFree(ctx->d_cands_aos[1]);
    if (ctx->d_offsets) cudaFree(ctx->d_offsets);
    if (ctx->d_count) cudaFree(ctx->d_count);
    if (ctx->h_count_pinned) {
        cudaFreeHost(ctx->h_count_pinned);
        ctx->h_count_pinned = NULL;
    }
    if (ctx->d_counts) cudaFree(ctx->d_counts);
    if (ctx->h_counts_pinned) cudaFreeHost(ctx->h_counts_pinned);
    ctx->d_counts = NULL;
    ctx->h_counts_pinned = NULL;
    ctx->counts_cap = 0;
    if (ctx->d_row_bitmaps) cudaFree(ctx->d_row_bitmaps);
    if (ctx->d_step_mod_p) cudaFree(ctx->d_step_mod_p);
    if (ctx->d_residues_scratch) cudaFree(ctx->d_residues_scratch);
    if (ctx->d_mismatch) cudaFree(ctx->d_mismatch);
    if (ctx->d_ext_scan) cudaFree(ctx->d_ext_scan);
    if (ctx->d_ext_states) cudaFree(ctx->d_ext_states);
    if (ctx->d_rem[0]) cudaFree(ctx->d_rem[0]);
    if (ctx->d_rem[1]) cudaFree(ctx->d_rem[1]);
    if (ctx->t_inited) {
        cudaEventDestroy(ctx->t_start);
        cudaEventDestroy(ctx->t_end);
        cudaEventDestroy(ctx->t_res_start);
        cudaEventDestroy(ctx->t_res_end);
        cudaEventDestroy(ctx->t_def_start);
        cudaEventDestroy(ctx->t_def_end);
    }
    if (ctx->stream) cudaStreamDestroy(ctx->stream);

    free(ctx);
}
