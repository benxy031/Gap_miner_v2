/*
 * Copyright (C) 2026  GapMiner V2 contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * GPU Worker Thread Implementation (Phase 4: Full Mining Pipeline)
 *
 * Per-GPU worker:
 * 1. Get nonce from atomic counter
 * 2. Run CPU sieve to extract probable prime candidates
 * 3. Apply primality filter (BPSW test)
 * 4. Detect prime gap pairs and compute merit
 * 5. Queue gaps above threshold for submission
 */

#define _POSIX_C_SOURCE 200809L

#include "worker_gpu.h"
#include <inttypes.h>
#include "sieve_core.h"
#include "gap_detection.h"
#include "gap_dist.h"
#include "halfclass.h"
#include "primality_euler.h"
#include "primality_bpsw.h"
#include "primality_limbs.h"
#include "gpu_adapter.h"
#include "crt_runtime.h"
#include "crt_row_select.h"
#include "gapcoin_work.h"
#include "pow_q48.h"
#ifdef WITH_CUDA
#include "gpu/gpu_sieve.h"
#include "gpu/gpu_fermat.h"
#endif
#include "record_log.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <gmp.h>
#include <math.h>
#include <time.h>

/* Editor/IntelliSense fallback: GPU_NLIMBS normally arrives from the
   Makefile (-DGPU_NLIMBS=20).  The #ifndef guard is idempotent with the
   command-line define and with gpu_fermat.h's own guard, so compiled
   behavior is unchanged. */
#ifndef GPU_NLIMBS
#define GPU_NLIMBS 16
#endif

/* CPU limb-based Euler–Plumb test with a per-window limb cache.
 *
 * Candidate = base + offset with ascending offsets inside a window, so the
 * candidate limbs are cached and advanced by 64-bit delta increments between
 * consecutive candidates instead of a GMP conversion + mpz_powm per candidate.
 * Falls back to the GMP base-2+3 Euler path when the limb count exceeds
 * PRIMALITY_CPU_MAX_LIMBS (i.e. above shift 1024 in the 2048-bit GPU build;
 * GAPMINER_CPU_LIMBS=1 then silently uses GMP, which is correct but slower). */
struct worker_limb_cache {
    uint64_t limbs[PRIMALITY_CPU_MAX_LIMBS];
    int nlimbs;
    uint64_t last_offset;
    int valid;
};

static void worker_limb_cache_reset(struct worker_limb_cache *cache) {
    cache->valid = 0;
    cache->nlimbs = 0;
    cache->last_offset = 0;
}

static int worker_env_enabled(const char *value) {
    if (!value) return 0;
    while (*value == ' ' || *value == '\t' || *value == '\n' || *value == '\r') {
        value++;
    }
    if (*value == '\0' || *value == '0' || *value == 'n' || *value == 'N' ||
        *value == 'f' || *value == 'F') {
        return 0;
    }
    return 1;
}

static int crt_row_select_mode(void) {
    const char *value = getenv("CRT_ROW_SELECT");
    if (value && strcmp(value, "observe") == 0) return 1;
    if (value && strcmp(value, "select") == 0) return 2;
    return 0;
}

static void crt_row_select_fail(uint32_t worker_id, const char *reason) {
    fprintf(stderr, "[Worker %u] CRT_ROW_SELECT fatal: %s\n", worker_id, reason);
    fflush(stderr);
    exit(EXIT_FAILURE);
}

/* GAPMINER_CPU_LIMBS=1 switches the CPU Euler filter from GMP mpz_powm to the
   ported fixed-limb CIOS Montgomery path (primality_limbs.c).  Measured on the
   dev host (GMP 6.x, modern x86-64): GMP wins at 311/765/1280-bit, so the
   default stays GMP; the limb path is kept for hosts where GMP's tuned asm is
   unavailable or slower. */
static int g_cpu_limbs_checked = 0;
static int g_cpu_limbs_enabled = 0;

static int worker_cpu_limbs_enabled(void) {
    if (!g_cpu_limbs_checked) {
        g_cpu_limbs_checked = 1;
        g_cpu_limbs_enabled = worker_env_enabled(getenv("GAPMINER_CPU_LIMBS"));
        if (g_cpu_limbs_enabled) {
            fprintf(stderr,
                    "[CPU Euler] GAPMINER_CPU_LIMBS=1: fixed-limb Montgomery "
                    "path (ADX compiled=%d, ADX enabled=%d)\n",
                    primality_cpu_adx_compiled(), primality_cpu_adx_enabled());
        }
    }
    return g_cpu_limbs_enabled;
}

static int worker_limb_cache_euler(struct worker_limb_cache *cache,
                                   struct euler_context *euler_context,
                                   mpz_t scratch, const mpz_t base,
                                   uint64_t offset) {
    if (!worker_cpu_limbs_enabled()) {
        mpz_set(scratch, base);
        mpz_add_ui(scratch, scratch, (uint64_t)offset);
        return euler_quick_probable_prime_with_context(euler_context, scratch);
    }
    if (cache->valid && offset >= cache->last_offset) {
        uint64_t delta = offset - cache->last_offset;
        if (delta == 0 ||
            primality_limbs_add_u64(cache->limbs, PRIMALITY_CPU_MAX_LIMBS,
                                    delta)) {
            cache->last_offset = offset;
            cache->nlimbs = primality_limbs_effective_nl(
                cache->limbs, PRIMALITY_CPU_MAX_LIMBS);
            return euler_test_cpu_nlimbs(cache->limbs, cache->nlimbs);
        }
        cache->valid = 0;
    }
    mpz_set(scratch, base);
    mpz_add_ui(scratch, scratch, (uint64_t)offset);
    cache->nlimbs = primality_limbs_export(scratch, cache->limbs,
                                           PRIMALITY_CPU_MAX_LIMBS);
    cache->last_offset = offset;
    cache->valid = 1;
    if (cache->nlimbs <= 0) {
        /* Candidate is wider than PRIMALITY_CPU_MAX_LIMBS limbs: export
           truncated it.  Invalidate the cache, otherwise the NEXT candidate
           would be advanced by a delta on top of the truncated value and
           Euler-tested as a bogus 20-limb number (a false "probable prime").
           Reachable once the shift ceiling exceeds 1024 (256+shift > 1280). */
        cache->valid = 0;
        return euler_quick_probable_prime_with_context(euler_context, scratch);
    }
    return euler_test_cpu_nlimbs(cache->limbs, cache->nlimbs);
}

/* Adaptive halo look-ahead: start small and only grow (re-sieving) to the
   full NON_CRT_LOOKAHEAD_SIZE cap if no closing prime is found. Most windows
   close well within the first tier, so this usually avoids sieving/testing
   most of the fixed 8192-adder halo unconditionally on every window. */
#define NON_CRT_HALO_INITIAL 1024U

/* Global shutdown flag */
static volatile int g_stop_requested = 0;

/* Per-worker statistics */
struct worker_counter_state {
    _Atomic uint64_t nonces_processed;
    _Atomic uint64_t candidates_generated;
    _Atomic uint64_t candidates_tested;
    _Atomic uint64_t euler_passes;
    _Atomic uint64_t euler_pairs;
    _Atomic uint64_t merit_candidates;
    _Atomic uint64_t bpsw_attempts;
    _Atomic uint64_t gaps_found;
    _Atomic uint64_t gaps_submitted;
    _Atomic uint64_t max_gap_length;
    _Atomic uint64_t max_merit_scaled;
    _Atomic uint64_t gpu_euler_skipped;
    _Atomic uint64_t gpu_sieve_calls;
    _Atomic uint64_t gpu_sieve_windows;
    _Atomic uint64_t smart_tail_skipped;
    _Atomic uint64_t q48_certified_skips;
    _Atomic uint64_t gpu_accounted_us;
    _Atomic uint64_t row_screen_groups;
    _Atomic uint64_t row_screen_us;
    _Atomic uint64_t row_selected_processed;
    _Atomic uint64_t row_other_processed;
    _Atomic uint64_t row_selected_gaps;
    _Atomic uint64_t row_other_gaps;
    /* Stage split (FUSED_STAGE_TIMING=1).  Host wall time per fused stage,
       accumulated in microseconds.  The defaults cost one atomic load per
       call site and nothing else; with the env unset every value stays 0. */
    _Atomic uint64_t us_mark;          /* launching the GPU sieve mark */
    _Atomic uint64_t us_extract;       /* launching extract/pack */
    _Atomic uint64_t us_collect;       /* waiting for the async MR batch */
    _Atomic uint64_t us_chain;         /* whole chain flight */
    _Atomic uint64_t us_chain_gather;  /* chain gather kernel calls */
    _Atomic uint64_t us_chain_mr;      /* chain MR submit+collect round trips */
    _Atomic uint64_t chain_rounds;     /* number of chain MR round trips */
    /* Sieve kernel accounting (GPU_SIEVE_TIMING=1). */
    _Atomic uint64_t sieve_mark_us;
    _Atomic uint64_t sieve_extract_us;
    _Atomic uint64_t sieve_resid_us;
} __attribute__((aligned(64)));

static struct worker_counter_state g_worker_stats[WORKER_STATS_MAX] = {0};

/* FUSED_STAGE_TIMING=1 enables the per-stage wall-clock accumulators above. */
static int worker_stage_timing(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("FUSED_STAGE_TIMING");
        /* Unset, empty or "0*" means off; anything else enables the split. */
        cached = (v && *v && v[0] != '0') ? 1 : 0;
    }
    return cached;
}

/* Reset the optional stage-timing accumulators (no-op cost when unused). */
static void worker_stage_reset(uint32_t worker_id) {
    if (worker_id >= WORKER_STATS_MAX) return;
    atomic_store(&g_worker_stats[worker_id].us_mark, 0);
    atomic_store(&g_worker_stats[worker_id].us_extract, 0);
    atomic_store(&g_worker_stats[worker_id].us_collect, 0);
    atomic_store(&g_worker_stats[worker_id].us_chain, 0);
    atomic_store(&g_worker_stats[worker_id].us_chain_gather, 0);
    atomic_store(&g_worker_stats[worker_id].us_chain_mr, 0);
    atomic_store(&g_worker_stats[worker_id].chain_rounds, 0);
    atomic_store(&g_worker_stats[worker_id].sieve_mark_us, 0);
    atomic_store(&g_worker_stats[worker_id].sieve_extract_us, 0);
    atomic_store(&g_worker_stats[worker_id].sieve_resid_us, 0);
}

static inline uint64_t worker_stage_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)(ts.tv_nsec / 1000);
}

/* RAII-free stage bracket: STAGE_T0(name) ... STAGE_ADD(name, worker_id). */
#define STAGE_T0(name) \
    uint64_t name##_t0 = worker_stage_timing() ? worker_stage_now_us() : 0
#define STAGE_ADD(name, wid) \
    do { \
        if (name##_t0) { \
            atomic_fetch_add(&g_worker_stats[wid].us_##name, \
                             worker_stage_now_us() - name##_t0); \
        } \
    } while (0)
#define STAGE_COUNT(field, wid, n) \
    do { \
        if (worker_stage_timing()) \
            atomic_fetch_add(&g_worker_stats[wid].field, (uint64_t)(n)); \
    } while (0)


#define MERIT_STAT_SCALE 1000000.0

static void worker_atomic_max(_Atomic uint64_t *target, uint64_t value) {
    uint64_t current = atomic_load_explicit(target, memory_order_relaxed);
    while (current < value &&
           !atomic_compare_exchange_weak_explicit(target, &current, value,
                                                  memory_order_relaxed,
                                                  memory_order_relaxed)) {
    }
}

static uint64_t worker_scale_merit(double merit) {
    if (merit <= 0.0) return 0;
    if (merit >= (double)UINT64_MAX / MERIT_STAT_SCALE) return UINT64_MAX;
    return (uint64_t)(merit * MERIT_STAT_SCALE + 0.5);
}

/* Thread-safe gap queue for submissions. Pushes are rare (merit-qualified,
   BPSW-verified candidates only), so a plain mutex is used instead of a
   lock-free MPSC scheme to avoid a torn-write race between workers. */
#define MAX_PENDING_GAPS 256

static struct {
    struct gap_queue_entry queue[MAX_PENDING_GAPS];
    uint32_t head;
    uint32_t tail;
} g_gap_queue = {{{0}}, 0, 0};
static pthread_mutex_t g_gap_queue_lock = PTHREAD_MUTEX_INITIALIZER;

/* Disabled by default; main enables it only when the operator opts in. */
static _Atomic int g_submission_enabled = 0;

/*
 * The template's nDifficulty (Gapcoin Q48) for the current work generation,
 * read from the same 80 byte header prefix that gets hashed and submitted.
 * It is the authority for "can this gap reach the target at all" decisions
 * inside the scan (certified interval rejection, see crt_scan_gaps); 0 means
 * unknown and every such decision then fails open to the old behaviour.
 * This is set under work_lock by the snapshots, i.e. it changes only when the
 * worker picks up new work -- never mid-generation.
 */
static _Atomic uint64_t g_q48_target = 0;

void worker_set_submission_enabled(int enabled) {
    atomic_store_explicit(&g_submission_enabled, enabled ? 1 : 0, memory_order_release);
}

/* Disabled by default; main enables it only when built WITH_CUDA and the
   operator opts in via --enable-gpu-fermat. */
static _Atomic int g_gpu_fermat_enabled = 0;

void worker_set_gpu_fermat_enabled(int enabled) {
    atomic_store_explicit(&g_gpu_fermat_enabled, enabled ? 1 : 0, memory_order_release);
}

int worker_gap_set_nadd(struct gap_queue_entry *entry, const mpz_t nadd) {
    if (!entry || !nadd || entry->shift < 14 || mpz_sgn(nadd) < 0)
        return 0;
    size_t bits = mpz_sgn(nadd) ? mpz_sizeinbase(nadd, 2) : 0U;
    if (bits > entry->shift || bits > sizeof(entry->nadd_bytes) * 8U)
        return 0;

    size_t count = 0;
    entry->nadd = mpz_get_ui(nadd);
    if (bits)
        mpz_export(entry->nadd_bytes, &count, -1, 1, 0, 0, nadd);
    else {
        entry->nadd_bytes[0] = 0;
        count = 1;
    }
    entry->nadd_len = (uint32_t)count;
    return 1;
}

static int worker_queue_push(const struct gap_queue_entry *entry) {
    int pushed = 0;
    pthread_mutex_lock(&g_gap_queue_lock);
    uint32_t next = (g_gap_queue.head + 1U) % MAX_PENDING_GAPS;
    if (next != g_gap_queue.tail) {
        g_gap_queue.queue[g_gap_queue.head] = *entry;
        g_gap_queue.head = next;
        pushed = 1;
    }
    pthread_mutex_unlock(&g_gap_queue_lock);
    return pushed;
}

static void worker_wait_for_work(void) {
    const struct timespec delay = {.tv_sec = 0, .tv_nsec = 10000000L};
    nanosleep(&delay, NULL);
}

static int worker_snapshot_work(const struct worker_config *config,
                                uint64_t *generation, uint32_t *height,
                                uint32_t *shift, double *merit_threshold,
                                uint8_t h256[32], uint32_t *header_nonce) {
    if (!config || !config->work_lock || !config->work_generation) return 0;

    pthread_mutex_lock(config->work_lock);
    *generation = atomic_load_explicit(config->work_generation, memory_order_acquire);
    if (*generation == 0) {
        pthread_mutex_unlock(config->work_lock);
        return 0;
    }

    *height = config->height;
    *shift = config->shift;
    *merit_threshold = config->merit_threshold;
    atomic_store_explicit(&g_q48_target,
                          pow_q48_target_from_header(config->hdr80),
                          memory_order_release);
    memcpy(h256, config->h256, 32);
    *header_nonce = config->header_nonce;
    pthread_mutex_unlock(config->work_lock);
    return 1;
}

static void worker_mark_window_complete(const struct worker_config *config,
                                        uint64_t generation) {
    if (!config || !config->work_lock || !config->work_generation ||
        !config->completed_windows) {
        return;
    }

    pthread_mutex_lock(config->work_lock);
    if (atomic_load_explicit(config->work_generation, memory_order_acquire) == generation) {
        atomic_fetch_add_explicit(config->completed_windows, 1, memory_order_release);
    }
    pthread_mutex_unlock(config->work_lock);
}

/* CRT-mode work snapshot: shared 80-byte header prefix + pass nonce. */
static int worker_snapshot_crt_work(const struct worker_config *config,
                                    uint64_t *generation, uint32_t *height,
                                    double *merit_threshold,
                                    uint8_t hdr80[80], uint32_t *pass_nonce) {
    if (!config || !config->work_lock || !config->work_generation) return 0;

    pthread_mutex_lock(config->work_lock);
    *generation = atomic_load_explicit(config->work_generation, memory_order_acquire);
    if (*generation == 0) {
        pthread_mutex_unlock(config->work_lock);
        return 0;
    }

    *height = config->height;
    *merit_threshold = config->merit_threshold;
    atomic_store_explicit(&g_q48_target,
                          pow_q48_target_from_header(config->hdr80),
                          memory_order_release);
    memcpy(hdr80, config->hdr80, 80);
    *pass_nonce = config->pass_nonce;
    pthread_mutex_unlock(config->work_lock);
    return 1;
}

static void worker_set_base(mpz_t base, const uint8_t h256[32],
                            uint32_t shift, uint64_t nadd) {
    mpz_set_ui(base, 0);
    for (size_t i = 0; i < 32; i++) {
        mpz_mul_2exp(base, base, 8);
        mpz_add_ui(base, base, h256[i]);
    }
    mpz_mul_2exp(base, base, shift);
    mpz_add_ui(base, base, (uint64_t)nadd);
}

uint32_t non_crt_owned_window_size(uint32_t shift) {
    /* Larger windows amortize the halo re-sieve and let more sieving primes
       actually land in the window (a prime p > window+halo can never mark).
       For shift <= 26 this grows the window to the 2^20 cap, which is what
       lets the CPU sieve carry more of the load when the GPU Fermat path is
       saturated. */
    uint32_t window_shift = NON_CRT_MIN_WINDOW_SHIFT;
    if (shift > 6U) {
        window_shift = shift - 6U;
    }
    if (window_shift < NON_CRT_MIN_WINDOW_SHIFT) {
        window_shift = NON_CRT_MIN_WINDOW_SHIFT;
    }
    if (window_shift > NON_CRT_MAX_WINDOW_SHIFT) {
        window_shift = NON_CRT_MAX_WINDOW_SHIFT;
    }
    return 1U << window_shift;
}

uint64_t non_crt_windows_per_header(uint32_t shift) {
    if (shift < NON_CRT_MIN_WINDOW_SHIFT || shift >= 64U) return 0;
    return (1ULL << shift) / non_crt_owned_window_size(shift);
}

/* Runs the Euler filter (optionally GPU-pre-filtered) + gap detection + BPSW
   for one window's sieve survivors, and marks the window complete. Factored
   out so the GPU path can defer this until several windows' candidates have
   been batched together (see gpu_pending_flush below). */
static void worker_process_window(uint32_t worker_id, struct worker_config *config,
                                  mpz_t candidate, mpz_t p1, mpz_t p2,
                                  struct euler_context *euler_context, uint8_t *is_prime,
                                  uint32_t height, uint32_t shift, uint32_t header_nonce,
                                  uint64_t generation, double merit_threshold,
                                  const uint8_t h256[32], uint64_t window_start,
                                  uint32_t owned_window_size,
                                  const uint64_t *candidate_offsets, uint32_t candidate_count,
                                  const uint8_t *gpu_prime /* nullable, len=candidate_count */,
                                  int half_class) {
    mpz_t base;
    mpz_init(base);
    worker_set_base(base, h256, shift, window_start);

    struct worker_limb_cache limb_cache;
    worker_limb_cache_reset(&limb_cache);

    uint64_t owned_candidate_count = 0;
    uint64_t euler_pass_count = 0;
    uint32_t euler_candidate_count = candidate_count;

    for (uint32_t i = 0; i < candidate_count; i++) {
        if (gpu_prime) {
            /* The GPU Fermat kernel now tests base 2 AND base 3, so its
               verdict is a "probably prime" result and the CPU Euler filter
               is skipped entirely.  This keeps the modular-exponentiation
               load on the (mostly idle) GPU while the CPU only sieves.
               A real prime always passes both bases, so no gap can be
               missed; a rare base-2+3 pseudoprime is only a false positive,
               which BPSW rejects for any merit-qualified gap endpoint. */
            is_prime[i] = gpu_prime[i];
            if (!gpu_prime[i]) {
                atomic_fetch_add(&g_worker_stats[worker_id].gpu_euler_skipped, 1);
            }
        } else {
            /* Fast path: cached-limb Euler–Plumb test (CIOS Montgomery),
               GMP base-2+3 Euler only as an over-limb fallback. */
            is_prime[i] = (uint8_t)worker_limb_cache_euler(
                &limb_cache, euler_context, candidate, base,
                candidate_offsets[i]);
        }
        if (candidate_offsets[i] < owned_window_size) {
            owned_candidate_count++;
            euler_pass_count += is_prime[i];
        }

        /* The first primality-positive halo endpoint closes every owned gap. */
        if (candidate_offsets[i] >= owned_window_size && is_prime[i]) {
            euler_candidate_count = i + 1;
            break;
        }
    }

    atomic_fetch_add(&g_worker_stats[worker_id].candidates_generated, owned_candidate_count);
    atomic_fetch_add(&g_worker_stats[worker_id].candidates_tested, owned_candidate_count);
    atomic_fetch_add(&g_worker_stats[worker_id].euler_passes, euler_pass_count);

    struct gap_result *gaps = NULL;
    uint32_t gap_count = 0;
    struct gap_scan_stats gap_stats = {0};

    int gap_result = gap_detection_find(
        is_prime, candidate_offsets, euler_candidate_count, shift, base,
        merit_threshold, owned_window_size, &gap_stats, &gaps, &gap_count);

    /* HALF_CLASS mode: every reported gap is a visible-class candidate, not
       necessarily a true gap.  Any true qualifying gap with a visible
       predecessor is contained in some visible qualifying gap (a hidden
       endpoint only enlarges the visible gap), so verifying each candidate's
       interior against the hidden classes and splitting it into true
       consecutive-prime gaps misses nothing.  The true primes BEFORE the
       first visible prime have no visible predecessor at all, so the prefix
       [0, first_visible_prime) is verified explicitly. */
    if (half_class && euler_candidate_count >= 1) {
        struct gap_result *resolved = NULL;
        uint32_t resolved_count = 0;
        uint32_t dropped = 0;

        uint32_t first_vis = UINT32_MAX;
        for (uint32_t i = 0; i < euler_candidate_count; i++) {
            if (is_prime[i]) {
                first_vis = i;
                break;
            }
        }
        if (first_vis != UINT32_MAX && candidate_offsets[first_vis] > 0) {
            struct gap_result *pre = NULL;
            uint32_t pre_count = 0;
            if (!halfclass_verify_prefix(base, candidate_offsets[first_vis],
                                         1, owned_window_size,
                                         merit_threshold, &pre,
                                         &pre_count)) {
                dropped++;
            } else {
                resolved = pre;
                resolved_count = pre_count;
            }
        } else if (euler_candidate_count > 0) {
            /* No visible prime in the whole window (astronomically rare):
               verify the hidden classes up to the last candidate. */
            uint32_t last = euler_candidate_count - 1;
            struct gap_result *pre = NULL;
            uint32_t pre_count = 0;
            if (!halfclass_verify_prefix(base, candidate_offsets[last],
                                         is_prime[last] ? 1 : 0,
                                         owned_window_size, merit_threshold,
                                         &pre, &pre_count)) {
                dropped++;
            } else {
                resolved = pre;
                resolved_count = pre_count;
            }
        }

        for (uint32_t i = 0; i < gap_count; i++) {
            struct gap_result *sub = NULL;
            uint32_t sub_count = 0;
            if (!halfclass_resolve_gap(base, gaps[i].offset_p1,
                                       gaps[i].offset_p2, owned_window_size,
                                       merit_threshold, &sub, &sub_count)) {
                dropped++;
                continue;
            }
            if (sub_count == 0) {
                free(sub);
                continue;
            }
            struct gap_result *grown = (struct gap_result *)realloc(
                resolved,
                (size_t)(resolved_count + sub_count) * sizeof(*grown));
            if (!grown) {
                dropped++;
                free(sub);
                continue;
            }
            resolved = grown;
            memcpy(resolved + resolved_count, sub,
                   (size_t)sub_count * sizeof(*sub));
            resolved_count += sub_count;
            free(sub);
        }
        gap_detection_free_results(gaps);
        gaps = resolved;
        gap_count = resolved_count;
        if (dropped) {
            fprintf(stderr,
                    "[Worker %u] HALF_CLASS verification: %u visible-gap candidate(s) dropped (allocation failure)\n",
                    worker_id, dropped);
        }

        /* The visible-scan maxima are NOT true consecutive-prime gaps in
           HALF_CLASS mode (a visible gap sums several true gaps between
           hidden-class primes), so reporting them would print a bogus
           "Max Euler pair" (e.g. merit 36 while Merit candidates stays 0).
           Recompute the maxima from the resolved true gaps instead; 0 when
           no visible candidate qualified this window. */
        uint32_t true_max_len = 0;
        double true_max_merit = 0.0;
        for (uint32_t i = 0; i < gap_count; i++) {
            if (gaps[i].gap_length > true_max_len) {
                true_max_len = gaps[i].gap_length;
            }
            if (gaps[i].merit > true_max_merit) {
                true_max_merit = gaps[i].merit;
            }
        }
        gap_stats.max_gap_length = true_max_len;
        gap_stats.max_merit = true_max_merit;
    }

    atomic_fetch_add(&g_worker_stats[worker_id].euler_pairs, gap_stats.euler_pairs);
    worker_atomic_max(&g_worker_stats[worker_id].max_gap_length, gap_stats.max_gap_length);
    worker_atomic_max(&g_worker_stats[worker_id].max_merit_scaled,
                      worker_scale_merit(gap_stats.max_merit));

    /* BPSW runs only for gaps that already passed the merit threshold. */
    if (gap_result && gaps && gap_count > 0) {
        atomic_fetch_add(&g_worker_stats[worker_id].merit_candidates, gap_count);
        for (uint32_t i = 0; i < gap_count; i++) {
            mpz_set(p1, base);
            mpz_add_ui(p1, p1, (uint64_t)gaps[i].offset_p1);
            mpz_set(p2, base);
            mpz_add_ui(p2, p2, (uint64_t)gaps[i].offset_p2);

            atomic_fetch_add(&g_worker_stats[worker_id].bpsw_attempts, 1);
            if (baillie_psw_verify_gap_boundaries(p1, p2)) {
                uint64_t nadd = window_start + gaps[i].offset_p1;
                atomic_fetch_add(&g_worker_stats[worker_id].gaps_found, 1);
                if (atomic_load_explicit(&g_submission_enabled, memory_order_acquire)) {
                    struct gap_queue_entry entry = {0};
                    entry.height = height;
                    entry.shift = shift;
                    entry.gap_length = gaps[i].gap_length;
                    entry.merit = gaps[i].merit;
                    entry.generation = generation;
                    entry.header_nonce = header_nonce;
                    entry.nadd = nadd;
                    /* The node's own verdict input: difficulty(p1,p2) in Q48.
                       Main compares it with the nDifficulty in the header it
                       is about to submit, so a gap the node would answer with
                       "high-hash" never costs an RPC. */
                    entry.q48_difficulty = pow_q48_difficulty(p1, p2);
                    int queued = worker_queue_push(&entry);
                    fprintf(stderr,
                            "[Worker %u] BPSW candidate: height=%u nAdd=%llu gap=%u merit=%.2f node_diff=%.4f (%s)\n",
                            worker_id, height, (unsigned long long)nadd,
                            gaps[i].gap_length, gaps[i].merit,
                            pow_q48_readable(entry.q48_difficulty),
                            queued ? "queued for submission" : "submission queue full, dropped");
                    record_log_write(height, shift, header_nonce, nadd, p1,
                                     gaps[i].gap_length, gaps[i].merit,
                                     queued ? "queued" : "queue-full");
                } else {
                    /* Dry-run: no submission, but the operator still wants to
                       see what the node WOULD compute -- node_diff is the same
                       exact Q48 difficulty the submit gate uses. */
                    uint64_t q48_diff = pow_q48_difficulty(p1, p2);
                    fprintf(stderr,
                            "[Worker %u] BPSW candidate: height=%u nAdd=%llu gap=%u merit=%.2f node_diff=%.4f (dry-run)\n",
                            worker_id, height, (unsigned long long)nadd,
                            gaps[i].gap_length, gaps[i].merit,
                            pow_q48_readable(q48_diff));
                    record_log_write(height, shift, header_nonce, nadd, p1,
                                     gaps[i].gap_length, gaps[i].merit, "dry-run");
                }
            }
        }
    }

    gap_detection_free_results(gaps);
    mpz_clear(base);
    worker_mark_window_complete(config, generation);
}

#ifdef WITH_CUDA
/* Accumulates several windows' sieve survivors before one GPU batch call,
   instead of one tiny GPU round-trip per window: at shift 18 a window only
   has ~200-300 survivors, far too few to amortize CUDA kernel-launch/PCIe
   overhead (measured: per-window synchronous GPU calls were ~4-6x SLOWER
   overall than CPU-only Euler). Batching to GPU_ADAPTER_MAX_BATCH candidates
   amortizes that fixed overhead across thousands of candidates instead. */
#define GPU_BATCH_MAX_WINDOWS 256
#define GPU_PENDING_FLUSH_TARGET (GPU_ADAPTER_MAX_BATCH * 2U)

/* GPU bitmap-sieve window batching (separate from Fermat batching). */
#define GPU_SIEVE_WINDOW_BATCH_DEFAULT 1024U
#define GPU_SIEVE_WINDOW_BATCH_MAX 4096U

struct gpu_pending_window {
    uint64_t window_start;
    uint64_t *offsets; /* owned copy: sieve_core reuses its buffer next call */
    uint32_t count;
};

struct gpu_pending_state {
    struct gpu_pending_window windows[GPU_BATCH_MAX_WINDOWS];
    uint32_t n;
    uint64_t total;
    uint8_t h256[32];
    uint32_t shift, height, header_nonce, owned_window_size;
    uint64_t generation;
    double merit_threshold;
    int half_class;
};

struct gpu_sieve_window_state {
    uint64_t window_start;
    uint64_t scan_size;
    uint8_t h256[32];
    uint32_t shift;
    uint32_t height;
    uint32_t header_nonce;
    uint64_t generation;
    double merit_threshold;
};

struct gpu_sieve_batch_state {
    struct gpu_sieve_window_state windows[GPU_SIEVE_WINDOW_BATCH_MAX];
    uint64_t base_offsets[GPU_SIEVE_WINDOW_BATCH_MAX];
    uint64_t *bitmaps;
    size_t bitmap_words_capacity;
    uint32_t target;
    uint32_t count;
    uint64_t odd_interval_size;
    uint64_t odd_words;
    uint64_t first_odd_offset;
    int shape_valid;
};

/* Convert h256 (32 big-endian bytes) to 4 little-endian 64-bit limbs. */
static void h256_to_limbs(const uint8_t h256[32], uint64_t H[4]) {
    for (int i = 0; i < 4; i++) {
        uint64_t v = 0;
        for (int b = 0; b < 8; b++)
            v |= ((uint64_t)h256[31 - (i * 8 + b)]) << (8 * b);
        H[i] = v;
    }
}

/* base = (h256 << shift) + window_start, as `limbs` little-endian 64-bit words. */
static int compute_base_limbs(const uint64_t H[4], uint32_t shift,
                              uint64_t window_start, int limbs, uint64_t *base) {
    uint32_t q = shift >> 6;   /* shift / 64 */
    uint32_t r = shift & 63;   /* shift % 64 */
    memset(base, 0, (size_t)limbs * sizeof(uint64_t));
    for (int i = 0; i < 4; i++) {
        int lo = (int)q + i;
        if (lo >= limbs) {
            if (H[i]) return 0;
            continue;
        }
        base[lo] |= H[i] << r;
        if (r > 0) {
            uint64_t high = H[i] >> (64 - r);
            if (lo + 1 < limbs)
                base[lo + 1] |= high;
            else if (high)
                return 0;
        }
    }
    uint64_t carry = window_start;
    for (int i = 0; i < limbs; i++) {
        uint64_t s = base[i] + carry;
        carry = (s < base[i]) ? 1ULL : 0ULL;
        base[i] = s;
    }
    return carry == 0;
}

static void gpu_pending_flush(uint32_t worker_id, struct worker_config *config,
                              struct gpu_adapter *gpu, struct gpu_pending_state *st,
                              mpz_t candidate, mpz_t p1, mpz_t p2,
                              struct euler_context *euler_context, uint8_t *is_prime) {
    if (st->n == 0) return;

    int limbs = gpu_adapter_get_limbs(gpu);
    uint8_t *gpu_prime = (uint8_t *)malloc((size_t)st->total);
    uint64_t *packed = gpu_prime ?
        (uint64_t *)malloc((size_t)st->total * (size_t)limbs * sizeof(uint64_t)) : NULL;
    int gpu_ok = gpu_prime && packed;
    const char *gpu_error = gpu_ok ? NULL : "batch staging allocation failed";

    if (gpu_ok) {
        /* Pack limbs directly from h256 + shift + window offsets (no GMP). */
        uint64_t H[4];
        h256_to_limbs(st->h256, H);
        uint64_t *out = packed;
        for (uint32_t w = 0; w < st->n && gpu_ok; w++) {
            uint64_t base[GPU_NLIMBS];
            if (!compute_base_limbs(H, st->shift, st->windows[w].window_start,
                                    limbs, base)) {
                gpu_error = "window base exceeds the active GPU width";
                gpu_ok = 0;
                break;
            }
            for (uint32_t i = 0; i < st->windows[w].count; i++) {
                uint64_t carry = st->windows[w].offsets[i];
                for (int j = 0; j < limbs; j++) {
                    uint64_t s = base[j] + carry;
                    carry = (s < base[j]) ? 1ULL : 0ULL;
                    out[j] = s;
                }
                if (carry) {
                    gpu_error = "candidate exceeds the active GPU width";
                    gpu_ok = 0;
                    break;
                }
                out += limbs;
            }
        }

        uint64_t off = 0;
        uint64_t chunk_offset[2] = {0, 0};
        uint32_t chunk_count[2] = {0, 0};
        int inflight_mask = 0;
        int next_slot = 0;
        while (off < st->total && gpu_ok) {
            /* Chunk at the CONTEXT's real cap, not the compile-time macro:
               a stale gpu_adapter.o can carry an older/smaller cap, and a
               batch above it is truncated silently (2026-09-17 incident). */
            uint32_t cap = (uint32_t)gpu_fermat_max_batch(
                gpu_adapter_get_fermat_ctx(gpu));
            if (cap == 0) {
                gpu_error = "GPU batch capacity is zero";
                gpu_ok = 0;
                break;
            }
            uint64_t remaining = st->total - off;
            uint32_t chunk = remaining > cap ? cap : (uint32_t)remaining;
            if (gpu_adapter_async_submit_packed(gpu, next_slot,
                                                packed + off * (size_t)limbs,
                                                chunk) != 0) {
                gpu_error = "GPU batch submission failed";
                gpu_ok = 0;
                break;
            }
            chunk_offset[next_slot] = off;
            chunk_count[next_slot] = chunk;
            inflight_mask |= 1 << next_slot;
            off += chunk;
            next_slot ^= 1;

            /* Keep both CUDA streams full before collecting the oldest slot. */
            if (inflight_mask == 3) {
                int collect_slot = next_slot;
                struct gpu_batch done = {
                    .count = chunk_count[collect_slot],
                    .candidates = NULL,
                    .is_prime = gpu_prime + chunk_offset[collect_slot]
                };
                if (gpu_adapter_async_collect(gpu, collect_slot, &done) != 0) {
                    gpu_error = "GPU batch collection failed";
                    gpu_ok = 0;
                    break;
                }
                inflight_mask &= ~(1 << collect_slot);
            }
        }

        for (int collect_slot = 0; collect_slot < 2; collect_slot++) {
            if (!(inflight_mask & (1 << collect_slot))) continue;
            struct gpu_batch done = {
                .count = chunk_count[collect_slot],
                .candidates = NULL,
                .is_prime = gpu_prime + chunk_offset[collect_slot]
            };
            if (gpu_adapter_async_collect(gpu, collect_slot, &done) != 0) {
                gpu_error = "GPU batch collection failed";
                gpu_ok = 0;
            }
        }

        /* Refresh GPU-accounted MR time (acc/wall metric). */
        struct gpu_fermat_ctx *fc = gpu_adapter_get_fermat_ctx(gpu);
        if (fc) {
            atomic_store(&g_worker_stats[worker_id].gpu_accounted_us,
                         gpu_fermat_accounted_us(fc));
        }
    }
    free(packed);
    if (!gpu_ok) {
        fprintf(stderr, "[Worker %u] %s; using CPU for this batch\n",
                worker_id, gpu_error);
        free(gpu_prime);
        gpu_prime = NULL;
    }

    uint64_t idx = 0;
    for (uint32_t w = 0; w < st->n; w++) {
        const uint8_t *slice = gpu_prime ? gpu_prime + idx : NULL;
        worker_process_window(worker_id, config, candidate, p1, p2,
                              euler_context, is_prime,
                              st->height, st->shift, st->header_nonce,
                              st->generation, st->merit_threshold, st->h256,
                              st->windows[w].window_start,
                              st->owned_window_size,
                              st->windows[w].offsets,
                              st->windows[w].count, slice, st->half_class);
        idx += st->windows[w].count;
        free(st->windows[w].offsets);
    }

    free(gpu_prime);
    st->n = 0;
    st->total = 0;
}

static void worker_dispatch_candidates(uint32_t worker_id,
                                       struct worker_config *config,
                                       struct gpu_adapter *gpu,
                                       struct gpu_pending_state *gpu_pending,
                                       mpz_t candidate, mpz_t p1, mpz_t p2,
                                       struct euler_context *euler_context,
                                       uint8_t *is_prime,
                                       uint32_t height, uint32_t shift,
                                       uint32_t header_nonce,
                                       uint64_t generation,
                                       double merit_threshold,
                                       const uint8_t h256[32],
                                       uint64_t window_start,
                                       uint32_t owned_window_size,
                                       const uint64_t *candidate_offsets,
                                       uint32_t candidate_count,
                                       int half_class) {
    if (gpu && gpu_pending) {
        uint64_t *offsets_copy =
            (uint64_t *)malloc((size_t)candidate_count * sizeof(uint64_t));
        if (offsets_copy) {
            memcpy(offsets_copy, candidate_offsets,
                   (size_t)candidate_count * sizeof(uint64_t));
            if (gpu_pending->n == 0) {
                memcpy(gpu_pending->h256, h256, 32);
                gpu_pending->shift = shift;
                gpu_pending->height = height;
                gpu_pending->header_nonce = header_nonce;
                gpu_pending->generation = generation;
                gpu_pending->merit_threshold = merit_threshold;
                gpu_pending->owned_window_size = owned_window_size;
                gpu_pending->half_class = half_class;
            }
            if (gpu_pending->n < GPU_BATCH_MAX_WINDOWS) {
                gpu_pending->windows[gpu_pending->n].window_start = window_start;
                gpu_pending->windows[gpu_pending->n].offsets = offsets_copy;
                gpu_pending->windows[gpu_pending->n].count = candidate_count;
                gpu_pending->n++;
                gpu_pending->total += candidate_count;
            } else {
                /* Buffer full: flush first so this window isn't dropped. */
                gpu_pending_flush(worker_id, config, gpu, gpu_pending,
                                  candidate, p1, p2,
                                  euler_context, is_prime);
                memcpy(gpu_pending->h256, h256, 32);
                gpu_pending->shift = shift;
                gpu_pending->height = height;
                gpu_pending->header_nonce = header_nonce;
                gpu_pending->generation = generation;
                gpu_pending->merit_threshold = merit_threshold;
                gpu_pending->owned_window_size = owned_window_size;
                gpu_pending->half_class = half_class;
                gpu_pending->windows[0].window_start = window_start;
                gpu_pending->windows[0].offsets = offsets_copy;
                gpu_pending->windows[0].count = candidate_count;
                gpu_pending->n = 1;
                gpu_pending->total = candidate_count;
            }
            if (gpu_pending->total >= GPU_PENDING_FLUSH_TARGET) {
                gpu_pending_flush(worker_id, config, gpu, gpu_pending,
                                  candidate, p1, p2,
                                  euler_context, is_prime);
            }
            return;
        }
    }

    /* Allocation failed or GPU Fermat disabled: process on CPU path now. */
    worker_process_window(worker_id, config, candidate, p1, p2, euler_context,
                          is_prime, height, shift, header_nonce, generation,
                          merit_threshold, h256, window_start,
                          owned_window_size, candidate_offsets,
                          candidate_count, NULL, half_class);
}

static void gpu_sieve_batch_reset(struct gpu_sieve_batch_state *state) {
    if (!state) return;
    state->count = 0;
    state->shape_valid = 0;
    state->odd_interval_size = 0;
    state->odd_words = 0;
    state->first_odd_offset = 0;
}

static uint32_t worker_parse_gpu_sieve_batch_size(const char *value) {
    if (!value || *value == '\0') return GPU_SIEVE_WINDOW_BATCH_DEFAULT;

    char *end = NULL;
    unsigned long parsed = strtoul(value, &end, 10);
    if (end == value) return GPU_SIEVE_WINDOW_BATCH_DEFAULT;
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') {
        end++;
    }
    if (*end != '\0') return GPU_SIEVE_WINDOW_BATCH_DEFAULT;
    if (parsed == 0) return GPU_SIEVE_WINDOW_BATCH_DEFAULT;
    if (parsed > GPU_SIEVE_WINDOW_BATCH_MAX) {
        return GPU_SIEVE_WINDOW_BATCH_MAX;
    }
    return (uint32_t)parsed;
}

static void worker_gpu_sieve_autotune_batch(struct gpu_sieve_batch_state *state,
                                            const struct gpu_sieve_ctx *gpu_sieve) {
    if (!state || !gpu_sieve || state->count == 0) return;

    uint64_t elapsed_us = gpu_sieve_last_elapsed_us(gpu_sieve);
    if (elapsed_us == 0) return;

    /* Target a few milliseconds per launch: enough work for the GPU to be
       visible, but short enough to react quickly to new block generations. */
    if (elapsed_us < 2000U && state->target < GPU_SIEVE_WINDOW_BATCH_MAX) {
        uint32_t increase = state->target / 2U;
        if (increase == 0) increase = 1;
        state->target += increase;
        if (state->target > GPU_SIEVE_WINDOW_BATCH_MAX) {
            state->target = GPU_SIEVE_WINDOW_BATCH_MAX;
        }
    } else if (elapsed_us > 8000U && state->target > 1U) {
        state->target /= 2U;
        if (state->target == 0) state->target = 1;
    }
}

static void gpu_sieve_batch_flush(uint32_t worker_id,
                                  struct worker_config *config,
                                  struct sieve_core *sieve,
                                  struct gpu_sieve_ctx *gpu_sieve,
                                  size_t gpu_sieve_split_index,
                                  int *gpu_sieve_enabled,
                                  int *gpu_sieve_failure_reported,
                                  struct gpu_sieve_batch_state *batch_state,
                                  struct gpu_adapter *gpu,
                                  struct gpu_pending_state *gpu_pending,
                                  mpz_t base, mpz_t candidate, mpz_t p1,
                                  mpz_t p2,
                                  struct euler_context *euler_context,
                                  uint8_t *is_prime,
                                  int half_class,
                                  uint32_t owned_window_size) {
    if (!batch_state || batch_state->count == 0) return;

    int batch_ok = 0;
    size_t prime_count =
        gpu_sieve_split_index < sieve->small_primes_count ?
        sieve->small_primes_count - gpu_sieve_split_index : 0;
    size_t total_words =
        (size_t)batch_state->count * (size_t)batch_state->odd_words;

    if (gpu_sieve && gpu_sieve_enabled && *gpu_sieve_enabled &&
        batch_state->shape_valid && prime_count > 0 &&
        total_words <= batch_state->bitmap_words_capacity) {
        batch_ok = gpu_sieve_mark_high_primes_batch(
            gpu_sieve,
            batch_state->odd_interval_size,
            batch_state->first_odd_offset,
            batch_state->base_offsets,
            batch_state->count,
            sieve->small_primes + gpu_sieve_split_index,
            sieve->base_mod_p + gpu_sieve_split_index,
            prime_count,
            batch_state->bitmaps,
            total_words);
    }

    if (batch_ok) {
        atomic_fetch_add(&g_worker_stats[worker_id].gpu_sieve_calls, 1);
        atomic_fetch_add(&g_worker_stats[worker_id].gpu_sieve_windows,
                         batch_state->count);
        worker_gpu_sieve_autotune_batch(batch_state, gpu_sieve);
    } else if (gpu_sieve_enabled && *gpu_sieve_enabled) {
        if (gpu_sieve_failure_reported && !*gpu_sieve_failure_reported) {
            fprintf(stderr,
                    "[Worker %u] GPU bitmap sieve batch failed; falling back to CPU sieve\n",
                    worker_id);
            *gpu_sieve_failure_reported = 1;
        }
        *gpu_sieve_enabled = 0;
    }

    for (uint32_t i = 0; i < batch_state->count; i++) {
        struct gpu_sieve_window_state *window = &batch_state->windows[i];
        uint64_t *candidate_offsets = NULL;
        uint32_t candidate_count = 0;
        int sieve_ok = 0;

        sieve->interval_size = window->scan_size;
        sieve->bitmap_words = (window->scan_size + 63U) / 64U;

        if (batch_ok) {
            const uint64_t *window_bitmap =
                batch_state->bitmaps + ((size_t)i * (size_t)batch_state->odd_words);
            sieve_ok = sieve_core_run_from_cached_base_hybrid(
                sieve,
                window->window_start,
                window_bitmap,
                batch_state->odd_words,
                gpu_sieve_split_index,
                &candidate_offsets,
                &candidate_count);
        }

        if (!sieve_ok) {
            worker_set_base(base, window->h256, window->shift,
                            window->window_start);
            sieve_ok = sieve_core_run(sieve, base,
                                      &candidate_offsets,
                                      &candidate_count);
        }

        if (!sieve_ok || !candidate_offsets || candidate_count == 0) {
            worker_mark_window_complete(config, window->generation);
            continue;
        }

        if (half_class) {
            uint32_t bm60 = halfclass_base_mod60(
                window->h256, window->shift, window->window_start);
            candidate_count = halfclass_filter_offsets(
                bm60, candidate_offsets, candidate_count);
        }

        worker_dispatch_candidates(worker_id, config, gpu, gpu_pending,
                                   candidate, p1, p2, euler_context, is_prime,
                                   window->height, window->shift,
                                   window->header_nonce, window->generation,
                                   window->merit_threshold, window->h256,
                                   window->window_start, owned_window_size,
                                   candidate_offsets, candidate_count,
                                   half_class);
    }

    gpu_sieve_batch_reset(batch_state);
}

static size_t worker_gpu_sieve_split_index(const struct sieve_core *sieve) {
    if (!sieve || sieve->small_primes_count == 0) return 0;

    size_t by_value = sieve->small_primes_count;
    for (size_t i = 0; i < sieve->small_primes_count; i++) {
        if (sieve->small_primes[i] >= 1000U) {
            by_value = i;
            break;
        }
    }

    /* Keep only the cheap low-prime presieve on CPU. */
    return by_value;
}
#endif /* WITH_CUDA */

void *worker_thread_run(void *arg) {
    struct worker_config *config = (struct worker_config *)arg;
    if (!config) return NULL;
    
    uint32_t worker_id = config->worker_id;
    uint32_t sieve_limit = config->sieve_limit;
    uint32_t owned_window_size = non_crt_owned_window_size(config->shift);
    
    /* Scan a forward halo so gap endpoints may cross the owned range. */
    struct sieve_core sieve = {0};
    if (!sieve_core_init_window(&sieve,
                                owned_window_size + NON_CRT_LOOKAHEAD_SIZE,
                                sieve_limit)) {
        fprintf(stderr, "[Worker %u] Failed to initialize non-CRT sieve\n", worker_id);
        return NULL;
    }
    uint8_t *is_prime = malloc(sieve.interval_size * sizeof(*is_prime));
    if (!is_prime) {
        sieve_core_free(&sieve);
        fprintf(stderr, "[Worker %u] Failed to allocate Euler result buffer\n", worker_id);
        return NULL;
    }
    printf("[Worker %u] Started (CPU thread), merit_threshold=%.2f, sieve_limit=%u, window=%u, sieve=%s\n",
           worker_id, config->merit_threshold, sieve_limit, owned_window_size,
           sieve_core_simd_mode(&sieve));

    /* Initialize GMP for big number arithmetic. */
    mpz_t base, header_base, candidate, p1, p2;
    mpz_init(base);
    mpz_init(header_base);
    mpz_init(candidate);
    mpz_init(p1);
    mpz_init(p2);
    struct euler_context euler_context;
    euler_context_init(&euler_context);

#ifdef WITH_CUDA
    struct gpu_adapter *gpu = NULL;
    struct gpu_sieve_ctx *gpu_sieve = NULL;
    struct gpu_sieve_batch_state gpu_sieve_batch = {0};
    int gpu_sieve_batch_mode = 0;
    size_t gpu_sieve_split_index = 0;
    int gpu_sieve_enabled = 0;
    int gpu_sieve_failure_reported = 0;
    const char *gpu_sieve_env = getenv("GPU_SIEVE");
    const char *gpu_sieve_batch_env = getenv("GPU_SIEVE_BATCH");
    if (atomic_load_explicit(&g_gpu_fermat_enabled, memory_order_acquire)) {
        gpu = gpu_adapter_init((int)config->gpu_device);
        if (!gpu) {
            fprintf(stderr,
                    "[Worker %u] GPU Fermat init failed for device %u; "
                    "using CPU Euler filter only\n",
                    worker_id, config->gpu_device);
        }
    }

    if (gpu && worker_env_enabled(gpu_sieve_env)) {
        gpu_sieve_split_index = worker_gpu_sieve_split_index(&sieve);
        if (gpu_sieve_split_index < sieve.small_primes_count) {
            uint64_t max_odd_interval = (sieve.interval_size + 1U) >> 1;
            uint64_t max_odd_words = (max_odd_interval + 63U) >> 6;
            uint32_t batch_target =
                worker_parse_gpu_sieve_batch_size(gpu_sieve_batch_env);
            size_t bitmap_capacity_words = 0;
            const uint32_t bitmap_batch_capacity = GPU_SIEVE_WINDOW_BATCH_MAX;

            gpu_sieve = gpu_sieve_init((int)config->gpu_device,
                                       sieve.small_primes_count -
                                       gpu_sieve_split_index,
                                       max_odd_interval);

            if (gpu_sieve &&
                max_odd_words > 0 &&
                batch_target > 0 &&
                (size_t)bitmap_batch_capacity <= SIZE_MAX / (size_t)max_odd_words) {
                bitmap_capacity_words =
                    (size_t)bitmap_batch_capacity * (size_t)max_odd_words;
                gpu_sieve_batch.bitmaps =
                    (uint64_t *)calloc(bitmap_capacity_words,
                                       sizeof(*gpu_sieve_batch.bitmaps));
            }

            if (gpu_sieve && gpu_sieve_batch.bitmaps) {
                gpu_sieve_enabled = 1;
                gpu_sieve_batch_mode = 1;
                gpu_sieve_batch.target = batch_target;
                gpu_sieve_batch.bitmap_words_capacity = bitmap_capacity_words;
                gpu_sieve_batch_reset(&gpu_sieve_batch);
                fprintf(stderr,
                        "[Worker %u] GPU bitmap sieve enabled (GPU_SIEVE=%s, split_index=%zu, gpu_primes=%zu, device=%s, batch_target=%u windows)\n",
                        worker_id,
                        gpu_sieve_env,
                        gpu_sieve_split_index,
                        sieve.small_primes_count - gpu_sieve_split_index,
                        gpu_sieve_device_name(gpu_sieve),
                        batch_target);
                fprintf(stderr,
                        "[Worker %u] GPU bitmap sieve batch mode uses full halo windows (adaptive halo growth disabled in GPU_SIEVE mode)\n",
                        worker_id);
            } else {
                fprintf(stderr,
                        "[Worker %u] GPU bitmap sieve init failed; using CPU-only sieve path\n",
                        worker_id);
                if (gpu_sieve) {
                    gpu_sieve_destroy(gpu_sieve);
                    gpu_sieve = NULL;
                }
                free(gpu_sieve_batch.bitmaps);
                gpu_sieve_batch.bitmaps = NULL;
                gpu_sieve_batch.bitmap_words_capacity = 0;
                gpu_sieve_batch.target = 0;
                gpu_sieve_batch_mode = 0;
            }
        } else {
            fprintf(stderr,
                    "[Worker %u] GPU bitmap sieve not used (no eligible high-prime slice)\n",
                    worker_id);
        }
    } else if (worker_env_enabled(gpu_sieve_env) && !gpu) {
        fprintf(stderr,
                "[Worker %u] GPU bitmap sieve requested via GPU_SIEVE but GPU Fermat is unavailable; using CPU-only sieve path\n",
                worker_id);
    }
#endif
    
    /* Reset this worker's counters before it begins scanning. */
    atomic_store(&g_worker_stats[worker_id].nonces_processed, 0);
    atomic_store(&g_worker_stats[worker_id].candidates_generated, 0);
    atomic_store(&g_worker_stats[worker_id].candidates_tested, 0);
    atomic_store(&g_worker_stats[worker_id].euler_passes, 0);
    atomic_store(&g_worker_stats[worker_id].euler_pairs, 0);
    atomic_store(&g_worker_stats[worker_id].merit_candidates, 0);
    atomic_store(&g_worker_stats[worker_id].bpsw_attempts, 0);
    atomic_store(&g_worker_stats[worker_id].gaps_found, 0);
    atomic_store(&g_worker_stats[worker_id].gaps_submitted, 0);
    atomic_store(&g_worker_stats[worker_id].max_gap_length, 0);
    atomic_store(&g_worker_stats[worker_id].max_merit_scaled, 0);
    atomic_store(&g_worker_stats[worker_id].gpu_euler_skipped, 0);
    atomic_store(&g_worker_stats[worker_id].gpu_sieve_calls, 0);
    atomic_store(&g_worker_stats[worker_id].gpu_sieve_windows, 0);
    atomic_store(&g_worker_stats[worker_id].gpu_accounted_us, 0);
    worker_stage_reset(worker_id);
    uint64_t cached_generation = UINT64_MAX;
    uint64_t chunk_generation = UINT64_MAX;
    uint32_t chunk_next = 0;
    uint32_t chunk_end = 0;
#ifdef WITH_CUDA
    struct gpu_pending_state gpu_pending = {0};
#endif

    /* HALF_CLASS two-pass scan (non-CRT): only the visible classes
       {1,7,11,13,17,19,23,29} mod 60 are sieved/scanned/primality-tested;
       the hidden classes are verified on demand when a visible gap exceeds
       the threshold. */
    int half_class = 0;
    if (worker_env_enabled(getenv("HALF_CLASS")) ||
        worker_env_enabled(getenv("QUARTER_CLASS"))) {
        half_class = 1;
        fprintf(stderr,
                "[Worker %u] HALF_CLASS scan: visible classes {1,7,11,13,17,19,23,29} mod 60; hidden classes verified on demand\n",
                worker_id);
    }
    
    /* Process nonces until exhausted or stopped */
    while (!g_stop_requested) {
        uint64_t generation;
        uint32_t height;
        uint32_t shift;
        double merit_threshold;
        uint8_t h256[32];
        uint32_t header_nonce;
        if (!worker_snapshot_work(config, &generation, &height, &shift,
                      &merit_threshold, h256, &header_nonce)) {
            worker_wait_for_work();
            continue;
        }

        if (chunk_generation != generation) {
#ifdef WITH_CUDA
            if (gpu_sieve_batch_mode && gpu_sieve_batch.count > 0 &&
                gpu_sieve_batch.windows[0].generation != generation) {
                gpu_sieve_batch_flush(worker_id, config, &sieve, gpu_sieve,
                                      gpu_sieve_split_index,
                                      &gpu_sieve_enabled,
                                      &gpu_sieve_failure_reported,
                                      &gpu_sieve_batch,
                                      gpu, &gpu_pending,
                                      base, candidate, p1, p2,
                                      &euler_context, is_prime, half_class,
                                      owned_window_size);
            }
            if (gpu_pending.n > 0 && gpu_pending.generation != generation) {
                gpu_pending_flush(worker_id, config, gpu, &gpu_pending, candidate, p1, p2,
                                 &euler_context, is_prime);
            }
            if (gpu) {
                /* Include a guard bit for the end-of-window halo. */
                gpu_adapter_set_candidate_bits(gpu, 257U + shift);
            }
#endif
            chunk_next = 0;
            chunk_end = 0;
            chunk_generation = generation;
        }

        if (cached_generation != generation) {
            worker_set_base(header_base, h256, shift, 0);
            if (sieve_core_prepare_base_mod_p(&sieve, header_base)) {
                cached_generation = generation;
            }
        }

        if (chunk_next == chunk_end) {
            uint64_t windows_per_header = non_crt_windows_per_header(shift);
            uint32_t window_limit = windows_per_header > 0 &&
                                    windows_per_header < UINT32_MAX ?
                                    (uint32_t)windows_per_header :
                                    config->nonce->max_value;
            uint32_t claimed_count = 0;
            chunk_next = atomic_nonce_claim(config->nonce, window_limit,
                                            NON_CRT_WINDOW_CHUNK,
                                            &claimed_count);
            chunk_end = chunk_next + claimed_count;
            if (claimed_count == 0) {
#ifdef WITH_CUDA
                if (gpu_sieve_batch_mode && gpu_sieve_batch.count > 0) {
                    gpu_sieve_batch_flush(worker_id, config, &sieve, gpu_sieve,
                                          gpu_sieve_split_index,
                                          &gpu_sieve_enabled,
                                          &gpu_sieve_failure_reported,
                                          &gpu_sieve_batch,
                                          gpu, &gpu_pending,
                                          base, candidate, p1, p2,
                                          &euler_context, is_prime, half_class,
                                          owned_window_size);
                }
                gpu_pending_flush(worker_id, config, gpu, &gpu_pending, candidate, p1, p2,
                                 &euler_context, is_prime);
#endif
                while (!g_stop_requested &&
                       atomic_load_explicit(config->work_generation,
                                            memory_order_acquire) == generation) {
                    worker_wait_for_work();
                }
                continue;
            }
        }

        uint32_t window_index = chunk_next++;

           uint64_t window_start = (uint64_t)window_index * owned_window_size;
        if (shift < 64 &&
            (window_start >= (1ULL << shift) ||
               owned_window_size > (1ULL << shift) - window_start)) {
            while (!g_stop_requested &&
                   atomic_load_explicit(config->work_generation, memory_order_acquire) == generation) {
                worker_wait_for_work();
            }
            continue;
        }

        worker_set_base(base, h256, shift, window_start);
        atomic_fetch_add(&g_worker_stats[worker_id].nonces_processed, 1);

        uint32_t base_mod60 =
            half_class ? halfclass_base_mod60(h256, shift, window_start) : 0U;

#ifdef WITH_CUDA
        if (gpu_sieve_batch_mode && gpu_sieve_enabled &&
            cached_generation == generation && sieve.base_mod_p_valid &&
            gpu_sieve_split_index < sieve.small_primes_count) {
            uint64_t nadd_remaining = UINT64_MAX;
            uint64_t scan_size = owned_window_size + NON_CRT_LOOKAHEAD_SIZE;
            if (shift < 64) {
                nadd_remaining = (1ULL << shift) - window_start;
                if (scan_size > nadd_remaining) {
                    scan_size = nadd_remaining;
                }
            }

            uint64_t first_odd_offset = (sieve.base_mod_p[0] & 1ULL) ? 0U : 1U;
            if (scan_size <= first_odd_offset) {
                worker_mark_window_complete(config, generation);
                continue;
            }

            uint64_t odd_interval_size =
                (scan_size - first_odd_offset + 1U) >> 1;
            uint64_t odd_words = (odd_interval_size + 63U) >> 6;

            if (!gpu_sieve_batch.shape_valid ||
                gpu_sieve_batch.odd_interval_size != odd_interval_size ||
                gpu_sieve_batch.first_odd_offset != first_odd_offset ||
                gpu_sieve_batch.count >= gpu_sieve_batch.target) {
                if (gpu_sieve_batch.count > 0) {
                    gpu_sieve_batch_flush(worker_id, config, &sieve, gpu_sieve,
                                          gpu_sieve_split_index,
                                          &gpu_sieve_enabled,
                                          &gpu_sieve_failure_reported,
                                          &gpu_sieve_batch,
                                          gpu, &gpu_pending,
                                          base, candidate, p1, p2,
                                          &euler_context, is_prime, half_class,
                                          owned_window_size);
                }
                if (gpu_sieve_enabled) {
                    gpu_sieve_batch.odd_interval_size = odd_interval_size;
                    gpu_sieve_batch.odd_words = odd_words;
                    gpu_sieve_batch.first_odd_offset = first_odd_offset;
                    gpu_sieve_batch.shape_valid = 1;
                }
            }

            if (gpu_sieve_enabled && gpu_sieve_batch.shape_valid &&
                gpu_sieve_batch.count < gpu_sieve_batch.target) {
                struct gpu_sieve_window_state *slot =
                    &gpu_sieve_batch.windows[gpu_sieve_batch.count];
                slot->window_start = window_start;
                slot->scan_size = scan_size;
                memcpy(slot->h256, h256, 32);
                slot->shift = shift;
                slot->height = height;
                slot->header_nonce = header_nonce;
                slot->generation = generation;
                slot->merit_threshold = merit_threshold;
                gpu_sieve_batch.base_offsets[gpu_sieve_batch.count] = window_start;
                gpu_sieve_batch.count++;

                if (gpu_sieve_batch.count >= gpu_sieve_batch.target) {
                    gpu_sieve_batch_flush(worker_id, config, &sieve, gpu_sieve,
                                          gpu_sieve_split_index,
                                          &gpu_sieve_enabled,
                                          &gpu_sieve_failure_reported,
                                          &gpu_sieve_batch,
                                          gpu, &gpu_pending,
                                          base, candidate, p1, p2,
                                          &euler_context, is_prime, half_class,
                                          owned_window_size);
                }
                continue;
            }

            if (!gpu_sieve_enabled) {
                gpu_sieve_batch_mode = 0;
            }
        }
#endif

        /* Adaptive halo: sieve+probe a small look-ahead first, and only grow
           to the full NON_CRT_LOOKAHEAD_SIZE cap if it doesn't close within
           that tier. The probe only tests the halo portion (offset >=
           owned_window_size) with the shared Euler context; it does not
           touch worker stats or gap detection -- those still run exactly
           once below, over whichever tier's final candidate list won, so
           this cannot change which gaps are found, only how much of the
           halo gets sieved/tested to find them. */
        uint64_t *candidate_offsets = NULL;
        uint32_t candidate_count = 0;
        int sieve_ok = 0;
        uint64_t halo_size = NON_CRT_HALO_INITIAL;

        for (;;) {
            uint64_t scan_size = owned_window_size + halo_size;
            uint64_t nadd_remaining = UINT64_MAX;
            if (shift < 64) {
                nadd_remaining = (1ULL << shift) - window_start;
                if (scan_size > nadd_remaining) {
                    scan_size = nadd_remaining;
                }
            }
            sieve.interval_size = scan_size;
            sieve.bitmap_words = (scan_size + 63U) / 64U;

            int visible_extract = half_class && cached_generation == generation &&
                                  (window_start & 1U) == 0;
            if (visible_extract) {
                sieve_ok = sieve_core_run_from_cached_base_visible(
                    &sieve, window_start, base_mod60, halfclass_visible_mask(),
                    &candidate_offsets, &candidate_count);
            } else if (cached_generation == generation) {
                sieve_ok = sieve_core_run_from_cached_base(
                    &sieve, window_start, &candidate_offsets, &candidate_count);
            } else {
                sieve_ok = sieve_core_run(&sieve, base,
                                          &candidate_offsets, &candidate_count);
            }
            if (!sieve_ok || !candidate_offsets) break;

            /* HALF_CLASS: probe only the visible classes so the halo
               closing guarantee is a VISIBLE prime (a hidden closer must
               not keep the halo small and leave the last owned gap
               unclosed). */
            if (half_class && !visible_extract) {
                candidate_count = halfclass_filter_offsets(
                    base_mod60, candidate_offsets, candidate_count);
            }

            int halo_closed = 0;
            {
                struct worker_limb_cache limb_cache;
                worker_limb_cache_reset(&limb_cache);
                for (uint32_t i = 0; i < candidate_count; i++) {
                    if (candidate_offsets[i] < owned_window_size) continue;
                    if (worker_limb_cache_euler(&limb_cache, &euler_context,
                                                candidate, base,
                                                candidate_offsets[i])) {
                        halo_closed = 1;
                        break;
                    }
                }
            }

            int halo_at_range_end = scan_size >= nadd_remaining;
            if (halo_closed || halo_size >= NON_CRT_LOOKAHEAD_SIZE || halo_at_range_end) {
                break;
            }
            halo_size = NON_CRT_LOOKAHEAD_SIZE; /* single growth step to the cap */
        }

        if (!sieve_ok || !candidate_offsets || candidate_count == 0) {
            worker_mark_window_complete(config, generation);
            continue;
        }

#ifdef WITH_CUDA
        worker_dispatch_candidates(worker_id, config, gpu, &gpu_pending,
                                   candidate, p1, p2, &euler_context, is_prime,
                                   height, shift, header_nonce, generation,
                                   merit_threshold, h256, window_start,
                                   owned_window_size,
                                   candidate_offsets, candidate_count,
                                   half_class);
#else
        worker_process_window(worker_id, config, candidate, p1, p2,
                              &euler_context, is_prime, height, shift,
                              header_nonce, generation, merit_threshold,
                              h256, window_start, owned_window_size,
                              candidate_offsets, candidate_count, NULL,
                              half_class);
#endif
    }
    
#ifdef WITH_CUDA
    if (gpu_sieve_batch_mode && gpu_sieve_batch.count > 0) {
        gpu_sieve_batch_flush(worker_id, config, &sieve, gpu_sieve,
                              gpu_sieve_split_index,
                              &gpu_sieve_enabled,
                              &gpu_sieve_failure_reported,
                              &gpu_sieve_batch,
                              gpu, &gpu_pending,
                              base, candidate, p1, p2,
                              &euler_context, is_prime, half_class,
                              owned_window_size);
    }
    gpu_pending_flush(worker_id, config, gpu, &gpu_pending, candidate, p1, p2,
                      &euler_context, is_prime);
#endif

    /* Cleanup */
    free(is_prime);
    sieve_core_free(&sieve);
    mpz_clear(base);
    mpz_clear(header_base);
    mpz_clear(candidate);
    mpz_clear(p1);
    mpz_clear(p2);
    euler_context_clear(&euler_context);
#ifdef WITH_CUDA
    if (gpu_sieve) gpu_sieve_destroy(gpu_sieve);
    free(gpu_sieve_batch.bitmaps);
    if (gpu) gpu_adapter_free(gpu);
#endif
    
    printf("[Worker %u] Stopped (nonces=%" PRIu64 ", candidates=%" PRIu64 ", gaps=%" PRIu64 ", gpu_sieve_calls=%" PRIu64 ", gpu_sieve_windows=%" PRIu64 ")\n",
           worker_id,
            atomic_load(&g_worker_stats[worker_id].nonces_processed),
            atomic_load(&g_worker_stats[worker_id].candidates_tested),
            atomic_load(&g_worker_stats[worker_id].gaps_found),
            atomic_load(&g_worker_stats[worker_id].gpu_sieve_calls),
            atomic_load(&g_worker_stats[worker_id].gpu_sieve_windows));
    
    return NULL;
}

#ifdef WITH_CUDA
/* Batch-test CRT survivors on the GPU Fermat kernel.  window_base is converted
   to `limbs` little-endian 64-bit words once, then each candidate offset is
   added with carry into the packed buffer.  Returns 0 on success, -1 if the
   GPU is unavailable (caller falls back to the CPU Euler filter). */
static int crt_gpu_batch_test(struct gpu_adapter *gpu, int limbs,
                              uint64_t *base_limbs, uint64_t *packed,
                              const mpz_t window_base,
                              const uint64_t *offsets, uint32_t count,
                              uint8_t *is_prime) {
    if (!gpu || !base_limbs || !packed || count == 0) return -1;

    if (!gpu_adapter_window_fits(window_base, 1, limbs)) {
        fprintf(stderr, "[GPUAdapter] CRT base exceeds the %d-limb GPU width; "
                "using CPU for this batch\n", limbs);
        return -1;
    }
    size_t exported = 0;
    memset(base_limbs, 0, (size_t)limbs * sizeof(uint64_t));
    mpz_export(base_limbs, &exported, -1, sizeof(uint64_t), 0, 0, window_base);
    if (exported > (size_t)limbs) return -1;

    uint64_t *out = packed;
    for (uint32_t i = 0; i < count; i++) {
        uint64_t carry = offsets[i];
        for (int j = 0; j < limbs; j++) {
            uint64_t s = base_limbs[j] + carry;
            carry = (s < base_limbs[j]) ? 1ULL : 0ULL;
            out[j] = s;
        }
        if (carry) {
            fprintf(stderr, "[GPUAdapter] CRT candidate exceeds the %d-limb "
                    "GPU width; using CPU for this batch\n", limbs);
            return -1;
        }
        out += limbs;
    }

    uint64_t done = 0;
    int slot = 0;
    /* Same rule as above: chunk at the context's real cap. */
    uint32_t mb_cap = (uint32_t)gpu_fermat_max_batch(
        gpu_adapter_get_fermat_ctx(gpu));
    if (mb_cap == 0) mb_cap = GPU_ADAPTER_MAX_BATCH;
    while (done < count) {
        uint32_t chunk = (count - done) > mb_cap ?
                         mb_cap : (uint32_t)(count - done);
        if (gpu_adapter_async_submit_packed(gpu, slot,
                                            packed + done * (size_t)limbs,
                                            chunk) != 0) {
            return -1;
        }
        struct gpu_batch batch = {
            .count = chunk,
            .candidates = NULL,
            .is_prime = is_prime + done
        };
        if (gpu_adapter_async_collect(gpu, slot, &batch) != 0) {
            return -1;
        }
        done += chunk;
    }
    return 0;
}

/* ── Fused pipeline: async double-buffered window flow ─────────────────
   Two windows are in flight: window i marks+extracts its head into device
   buffer i&1 and submits the MR asynchronously on fermat slot i&1, while the
   GPU is still running window i-1's MR.  Two windows later the host collects
   the results, applies the smart-scan tail-skip (extracting the tail from the
   still-intact bitmap only when no closing prime exists) and runs the gap
   scan.  Extraction is ordered (ascending offsets), so no host qsort is
   needed.  Fail-closed: any CUDA error disables the fused path. */
/* K-window MR batch accumulation (proposal #3): one flight = one accumulated
   MR batch of up to FUSED_MR_BATCH_MAX windows, submitted with ONE
   gpu_fermat_submit_device call.

   Cap RAISED 8 -> 64 on 2026-12-14 (default stays 8, so nothing changes unless
   GPU_MR_BATCH is set).  The MR kernel is measurably faster per candidate when
   the batch is large: at 768 bits (shift 509, AL=12, the shift 1987 of the last
   2000 blocks ran at) the same CGBN TPI=4 kernel measures 0.597 us/candidate at
   an 8000 batch and 0.524 us at 200000, i.e. +14% for free.  One flight is
   ~8 windows x ~1000 survivors ~ 8000 candidates, so the default sits in the
   slow end of that curve; GPU_MR_BATCH=32 or 64 moves it up.  Cost is pipeline
   depth (more windows in flight = later collection), not memory: the flight
   window array is MINING_JUMP2_BATCH_MAX (4096) entries whatever this cap is. */
#define FUSED_MR_BATCH_MAX 64

/* MINING_JUMP2 -- no-test chain (Horizon M19-style certificates) on the
   fused mining path: per-window backward-search chain driven host-side in
   chunked MR rounds shared across the flight's windows (~1.5 MR tests per
   confirmed prime instead of every survivor).  Requires --threads 1 (the
   gather staging buffers are per-ctx) and the full-class fused path.
   Fail-closed: any chain error falls back to a full scan of the same
   flight, and any further error disables the fused path. */
/* Cap 128 -> 256 (2026-09-18).  The 2026-09-17 "K=256 silently corrupts the
   emitted set" verdict was WRONG, and the mistake was in the VERIFIER, not in
   the chain: MINING_JUMP2_VERIFY replays a full scan of the whole flight in
   ONE gpu_fermat_submit_device call, so at K=256 it submits K x candidates-per-
   window (~455k at shift512 p75) which exceeds the MR staging cap (320000).
   The replay was truncated, the later windows compared against an untested
   full scan, and the verifier reported bad_windows/bad_pairs exactly for the
   tail it could not test.  Evidence: the reported bad window count matches the
   clamp point (256 - 320000/1780 ~ 76) and the loud
   "[gpu_fermat] WARNING: batch of ... candidates truncated to ctx max_batch"
   fires on those runs.  The chain's own submits are K x chunk (256 x 32 =
   8192), three orders of magnitude below the cap, so the chain path itself is
   unaffected.  The verifier now replays in cap-sized slices. */
/* Raised 512 -> 1024 (2026-09-19) and 1024 -> 4096 (2026-09-21, together with
the candidate-buffer right-sizing in gpu_sieve.cu).  NOT a new local default:
at the time of the first raise, K=1024 with 2 workers failed the candidate-
buffer cudaMalloc on the 8 GB dev card (2 x ~3.2 GB with one slot per odd
position).  With the buffer now sized from the MEASURED survivor density
(~1,000 of 17,916 slots per window) the same K costs ~8x less VRAM, which is
what makes K in the thousands reachable at all -- that is the point of the
4096 cap.  Keep MINING_JUMP2_BATCH at 512 on 8 GB cards until the larger K has
been measured there; the host-side flight arrays also scale as
candidate_capacity x K (see the loud alloc-failure message below). */
#define MINING_JUMP2_BATCH_MAX 4096
/* Per-window chain chunk.  DEFAULT 12 (was 32 until 2026-09-19).

   The chain tests a whole C-wide survivor slice and keeps only ONE prime
   from it (the first when searching forward, the last when searching
   backward), so a bigger chunk buys fewer rounds but wastes more MR tests
   per anchor, while a smaller chunk trades the other way.  Measured on the
   dev host (RTX 3070, shift509_p74_covermax_m38, live difficulty, fused
   chain, 90 s arms) the waste side now wins, because the per-round fixed
   cost is much smaller than it was:

     chunk        8     12          14     16          20     24     32
     win/s  t=2  10923 11161/11652 11052 10877/11457 11183 10636  9610
     win/s  t=1    --   7298        --     7168        7774   --    7305
     win/s  t=4    --  11680        --    10742         --    --     --
     MR/win      72.8  79.7        83.4   87.1        94.8  103.0 120.2

   The flat region is 12..20 (run-to-run spread is ~4-5%, so the ordering
   inside it is not resolvable); 8 and >=24 are clearly worse.  Chunk 32 --
   the previous default, chosen when the gather round carried a device-wide
   barrier (a 4.5-17.9% share of wall) -- is now 18-21% slower than 12 at two
   or more workers per GPU.  At ONE worker per GPU chunk 12 (7298) matches
   the old default 32 (7305) and beats 16 (7168), so 12 regresses nothing.
   Emitted-set parity vs a full scan is verified at chunk 12/16/24/32
   (bad_windows=0 bad_pairs=0 over ~900 flights each at --merit 16).

   RE-SWEPT 2026-10-06 on the CURRENT build (dev 3070, shift507 p74_lex_m30,
   live difficulty 23.22, fused chain, 4 workers, interleaved arms): the
   table above is stale in the small-chunk direction -- 8 now beats 12 by
   3-8% (5 interleaved batches: 19456 vs 20427 win/s pooled, i.e. +5.0%),
   with MR tests/window 70.2 -> 65.1 (-7.3%) in EVERY batch, and the extra
   rounds are nearly free because the card is 100% busy at this worker
   count.  The chunk window/cost model (measured on the same build: wall per
   window = 22.0 us of mark/extract/resid + 0.44 us x MR tests, i.e. MR is
   58% of the wall and 42% is the per-window sieve floor) is why: a slice
   costs the survivors it contains, so shrinking C removes the average C/2
   survivors of the slice that contains the found prime, while the round
   count only matters on the host side.  4 is worse again (round count) and
   2 collapses.  At ONE worker the per-round host cost IS exposed, and there
   the change is neutral-to-slightly-negative (C=8/W=6 11264 vs C=12/W=6
   11285 win/s) because that configuration is host-bound, not GPU-bound --
   the ROUND count, not the tests, is the lever there.  Parity re-verified
   at the new default (bad_windows=0 bad_pairs=0, see the verifier). */
#define MINING_JUMP2_CHUNK_DEFAULT 8
/* BEACON-style wave start for the mining chain (MINING_JUMP2_WAVE env):
   each window's scan tests chunks w0, 2*w0, 4*w0 ... capped at
   MINING_JUMP2_CHUNK, so small slices are used near the anchor (where the
   searched prime usually sits) and large ones far out (where the round
   count matters).  This is the same mechanism as GAP_HUNT_JUMP2_WAVE; the
   measured hunt defaults are chunk 16 / wave 8 (2026-09-28).  Default here
   follows the mining chunk 12: start 6.  0 or >= the cap = fixed chunk
   (the pre-2026-09-28 behaviour).
   MEASURED 2026-09-28 (dev 3070, shift509_p74_covermax_m38, 1 thread, 90 s
   arms): 8761 win/s (wave 0) vs 8943/8814/8784 (wave 6) = +0.6..1.0%; MR
   tests/window 79.6 -> 76.9 (-3.4%); parity MINING_JUMP2_VERIFY: 2048-
   window full-flight replays all bad_windows=0 bad_pairs=0.  One 2965 win/s
   outlier appeared under external load and did NOT reproduce (repeat 8913)
   -- check before theorizing (the arm's tests/window matched all the rest).
   RE-CHECKED 2026-10-06 with the new chunk default 8 (4 workers, interleaved
   arms): wave 6 19977 vs wave 2 20075 win/s (i.e. 2, which matches the
   hunt's small-slice-shortly-after-the-anchor shape, is within noise of 6
   and wave 2 costs ~2% at ONE worker, where the extra rounds are exposed),
   so the default stays 6 -- at chunk 8 that still means slices 6, 8, 8. */
#define MINING_JUMP2_WAVE_DEFAULT 6
static int g_mj2_wave = MINING_JUMP2_WAVE_DEFAULT;

struct fused_flight_window {
    uint32_t nonce;
    uint32_t count;             /* head candidates MR-tested in the batch */
    int row_class;              /* -1 off, 0 other half, 1 selected half */
    uint32_t row_index;
    uint64_t row_group;
    int split;
    uint32_t base_mod60;
    uint64_t base_limbs[GPU_NLIMBS];  /* snapshot: tail re-mark needs it */
    mpz_t window_base;
    mpz_t nadd0;
};

struct fused_flight {
    int active;                 /* accumulated MR batch submitted, not collected */
    int buf;                    /* accumulation candidate buffer (0/1) */
    int slot;                   /* fermat slot used (0/1) */
    int n_windows;              /* windows appended so far */
    int half_class;
    int limbs;
    uint32_t height;
    uint64_t generation;
    double merit_threshold;
    uint64_t needed_gap;        /* per generation */
    uint64_t owned_rel;         /* owned start range after base (yield trim) */
    uint64_t back_limit;
    uint64_t head_end;
    uint64_t need_off;
    uint64_t interval;
    uint64_t base_window;       /* global window index of wins[0] (parity) */
    uint32_t total_count;       /* sum of head counts = MR batch size */
    int row_mode;               /* row-batch mark active for this flight */
    uint64_t step_limbs[GPU_NLIMBS];  /* row stride P (tail re-mark needs it) */
    struct fused_flight_window wins[MINING_JUMP2_BATCH_MAX];
};

/* Forward declaration: defined after this WITH_CUDA section (it is
   CUDA-independent). */
static void crt_scan_gaps(uint32_t worker_id, uint32_t height, uint32_t nonce,
                          uint64_t generation, double merit_threshold,
                          const struct crt_runtime *rt,
                          mpz_t window_base, mpz_t nadd0,
                          uint64_t back_limit, mpz_t p1, mpz_t p2,
                          mpz_t nadd_full,
                          const uint8_t *is_prime,
                          const uint64_t *candidate_offsets,
                          uint32_t tested_count, uint64_t owned_limit,
                          int half_class,
                          struct gpu_fermat_ctx *resolve_fermat,
                          int resolve_slot, int row_class,
                          uint32_t row_index, uint64_t row_group);

/* Stage 1 (launch side): mark all primes on-device into bitmap buf, extract
   the head (or the full window when the closing range is empty) in ascending
   offset order, and submit the MR kernel asynchronously on fermat slot. */
/* Held window for the pair-batched fused mark: window s-1 is held (mark
   data only — it was already submitted) until window s is ready, then BOTH
   are marked by one GPU kernel (gpu_sieve_mark_batch_from_bases writes the
   two ping-pong bitmaps).  Halves the mark kernel launches and stream
   syncs per window without changing the submit/collect cadence. */
struct fused_pending_state {
    int valid;
    int parity;                 /* bitmap index (0/1) of the held window */
    uint64_t interval;
    uint64_t base_limbs[GPU_NLIMBS];
};

static void fused_pending_clear(struct fused_pending_state *p) {
    p->valid = 0;
}

/* Fused window append: extract the head survivors from the window's bitmap
   (already marked) into the batch's candidate buffer at slot_base, keeping
   candidates contiguous for ONE accumulated MR submission per K windows. */
static int crt_fused_append_window(struct gpu_sieve_ctx *gpu_sieve,
                                   int bitmap_buf,
                                   const uint64_t *row_bitmap,
                                   int cand_buf,
                                   int split,
                                   const uint64_t *base_limbs,
                                   int limbs,
                                   uint64_t interval,
                                   uint64_t head_end,
                                   uint64_t *head_offsets,
                                   uint32_t *head_count_out,
                                   int half_class,
                                   uint32_t base_mod60,
                                   uint64_t region_start,
                                   uint32_t slot_base)
{
    uint64_t first_odd_offset = (base_limbs[0] & 1ULL) ? 0U : 1U;
    if (interval <= first_odd_offset) return 0;
    uint64_t odd_interval_size = (interval - first_odd_offset + 1U) >> 1;
    if (odd_interval_size == 0) return 0;

    /* Only split head/tail when the closing range [need_off, head_end) is
       wide enough that a closing prime is likely (>= 2*logbase): otherwise
       the tail would almost always be needed anyway and the split would just
       fragment the MR into small batches. */
    uint64_t lo = 0;
    uint64_t hi = odd_interval_size;
    if (split) {
        uint64_t head_hi_odd = 0;
        if (head_end > first_odd_offset) {
            head_hi_odd = (head_end - first_odd_offset + 1U) >> 1;
            if (head_hi_odd > odd_interval_size) {
                head_hi_odd = odd_interval_size;
            }
        }
        hi = head_hi_odd;
    }

    uint64_t *d_cands = NULL;
    unsigned int count = 0;
    uint64_t class_mask =
        half_class ? halfclass_visible_mask() : UINT64_MAX;
    int extract_ok = row_bitmap
        ? gpu_sieve_extract_pack_device_range_bitmap(
              gpu_sieve, row_bitmap, odd_interval_size, first_odd_offset,
              lo, hi, cand_buf, base_limbs, limbs, &d_cands,
              head_offsets, &count, base_mod60, class_mask,
              region_start, slot_base)
        : gpu_sieve_extract_pack_device_range_ex(
              gpu_sieve, odd_interval_size, first_odd_offset, lo, hi,
              bitmap_buf, cand_buf, base_limbs, limbs, &d_cands,
              head_offsets, &count, base_mod60, class_mask,
              region_start, slot_base);
    if (!extract_ok) {
        return 0;
    }
    *head_count_out = count;
    return 1;
}

/* Flush a partially-accumulated (not yet submitted) MR batch before the
   header changes or shutdown: submit whatever heads are in the buffer so
   the batch is not lost (it is collected like any active flight). */
static void fused_flush_partial(struct gpu_sieve_ctx *gpu_sieve,
                                struct gpu_fermat_ctx *fermat,
                                struct fused_flight *fl, int slot) {
    if (!gpu_sieve || !fermat || !fl || fl->active) return;
    if (fl->n_windows <= 0 || fl->total_count == 0) {
        fl->n_windows = 0;
        fl->total_count = 0;
        return;
    }
    uint64_t *d_batch = gpu_sieve_candidate_buffer(gpu_sieve, slot);
    if (gpu_fermat_submit_device(fermat, slot, d_batch,
                                 fl->total_count) == 0) {
        fl->active = 1;
    } else {
        fl->n_windows = 0;
        fl->total_count = 0;
    }
}

/* Stage 2 (collect side) for a K-window accumulated batch: collect the async
   MR results, per window apply the smart-scan tail-skip (on-demand bitmap
   re-mark + tail extract + MR only when no closing prime), update stats and
   run the gap scan per window.  Returns 1 on success. */
static int crt_fused_collect_batch(struct gpu_sieve_ctx *gpu_sieve,
                                   struct gpu_fermat_ctx *fermat,
                                   uint32_t worker_id,
                                   const struct crt_runtime *rt,
                                   struct fused_flight *fl,
                                   uint64_t *offsets,
                                   uint8_t *is_prime,
                                   mpz_t p1, mpz_t p2, mpz_t nadd_full,
                                   const uint64_t *primes,
                                   const uint64_t *inv_p,
                                   size_t prime_count)
{
    uint32_t total = fl->total_count;
    STAGE_T0(collect);
    if (total > 0) {
        if (gpu_fermat_collect(fermat, fl->slot, is_prime, total) < 0) {
            return 0;
        }
    }
    STAGE_ADD(collect, worker_id);

    uint64_t *d_batch = gpu_sieve_candidate_buffer(gpu_sieve, fl->buf);

    /* Batch arrays [0, total) hold ONLY the head slices, laid out
       window-major at append time.  Tail re-extracts must NOT be written
       into them (that would overwrite the next windows' head data and
       desynchronize offsets from MR flags — the false-gap bug).  Tails go
       into scratch buffers and each window is scanned through a spliced
       head+tail view. */
    size_t scratch_n = (size_t)fl->interval + 8U;
    uint64_t *tail_off = (uint64_t *)malloc(scratch_n * sizeof(uint64_t));
    uint8_t *tail_ip = (uint8_t *)malloc(scratch_n);
    uint64_t *win_off = (uint64_t *)malloc(scratch_n * sizeof(uint64_t));
    uint8_t *win_ip = (uint8_t *)malloc(scratch_n);
    if (!tail_off || !tail_ip || !win_off || !win_ip) {
        free(tail_off);
        free(tail_ip);
        free(win_off);
        free(win_ip);
        return 0;
    }
    uint64_t class_mask =
        fl->half_class ? halfclass_visible_mask() : UINT64_MAX;

    uint32_t head_cum = 0;
    uint32_t tail_accum = 0;

    for (int j = 0; j < fl->n_windows; j++) {
        struct fused_flight_window *wv = &fl->wins[j];
        uint32_t head_count = wv->count;
        uint32_t tested = head_count;
        int tail_skipped = 0;
        const uint8_t *win_ip_ptr = is_prime + head_cum;
        const uint64_t *win_off_ptr = offsets + head_cum;

        /* Smart-scan tail-skip (only when the head/tail split was used). */
        if (wv->split && tested > 0) {
            int have_closing = 0;
            for (uint32_t i = 0; i < tested; i++) {
                if (offsets[head_cum + i] >= fl->need_off &&
                    is_prime[head_cum + i]) {
                    have_closing = 1;
                    break;
                }
            }
            if (!have_closing) {
                uint64_t first_odd_offset =
                    (wv->base_limbs[0] & 1ULL) ? 0U : 1U;
                uint64_t odd_interval_size =
                    (fl->interval - first_odd_offset + 1U) >> 1;
                uint64_t head_hi_odd = 0;
                if (fl->head_end > first_odd_offset) {
                    head_hi_odd = (fl->head_end - first_odd_offset + 1U) >> 1;
                    if (head_hi_odd > odd_interval_size) {
                        head_hi_odd = odd_interval_size;
                    }
                }
                if (head_hi_odd < odd_interval_size) {
                    /* The window's bitmap was overwritten by later windows;
                       re-mark it on demand (deterministic: same base, same
                       primes — proven by the pair-batch experiment).  In row
                       mode the arena rows are shared across nonces, so the
                       re-mark goes to arena row 0 and the tail extracts from
                       there (row 0 of the arena is scratch at collect time). */
                    int parity =
                        (int)((fl->base_window + (uint64_t)j) & 1ULL);
                    int remark_ok = 0;
                    uint64_t *row_bmp = NULL;
                    if (fl->row_mode) {
                        remark_ok = gpu_sieve_mark_rows_from_base(
                            gpu_sieve, odd_interval_size, first_odd_offset,
                            wv->base_limbs, fl->step_limbs, fl->limbs, 1,
                            primes, inv_p, prime_count);
                        row_bmp = gpu_sieve_row_bitmap(gpu_sieve, 0);
                    } else {
                        remark_ok = gpu_sieve_mark_from_base(
                            gpu_sieve, odd_interval_size, first_odd_offset,
                            wv->base_limbs, fl->limbs, parity,
                            primes, inv_p, prime_count, NULL, 0);
                    }
                    if (!remark_ok || (fl->row_mode && !row_bmp)) {
                        free(tail_off);
                        free(tail_ip);
                        free(win_off);
                        free(win_ip);
                        return 0;
                    }
                    atomic_fetch_add(
                        &g_worker_stats[worker_id].gpu_sieve_calls, 1);
                    atomic_fetch_add(
                        &g_worker_stats[worker_id].gpu_sieve_windows, 1);

                    unsigned int tc = 0;
                    uint64_t *d_tail = NULL;
                    int tail_extract_ok = row_bmp
                        ? gpu_sieve_extract_pack_device_range_bitmap(
                              gpu_sieve, row_bmp, odd_interval_size,
                              first_odd_offset, head_hi_odd, odd_interval_size,
                              fl->buf, wv->base_limbs, fl->limbs, &d_tail,
                              tail_off, &tc,
                              wv->base_mod60, class_mask, fl->back_limit,
                              total + tail_accum)
                        : gpu_sieve_extract_pack_device_range_ex(
                              gpu_sieve, odd_interval_size, first_odd_offset,
                              head_hi_odd, odd_interval_size, parity, fl->buf,
                              wv->base_limbs, fl->limbs, &d_tail,
                              tail_off, &tc,
                              wv->base_mod60, class_mask, fl->back_limit,
                              total + tail_accum);
                    if (!tail_extract_ok) {
                        free(tail_off);
                        free(tail_ip);
                        free(win_off);
                        free(win_ip);
                        return 0;
                    }
                    if (tc > 0) {
                        if (gpu_fermat_submit_device(
                                fermat, fl->slot,
                                d_batch +
                                    (size_t)(total + tail_accum) *
                                        (size_t)fl->limbs,
                                tc) < 0 ||
                            gpu_fermat_collect(fermat, fl->slot,
                                               tail_ip, tc) < 0) {
                            free(tail_off);
                            free(tail_ip);
                            free(win_off);
                            free(win_ip);
                            return 0;
                        }
                        /* Spliced ascending view: heads (all < head_end)
                           followed by the tail. */
                        memcpy(win_off, offsets + head_cum,
                               (size_t)head_count * sizeof(uint64_t));
                        memcpy(win_ip, is_prime + head_cum, head_count);
                        memcpy(win_off + head_count, tail_off,
                               (size_t)tc * sizeof(uint64_t));
                        memcpy(win_ip + head_count, tail_ip, tc);
                        win_off_ptr = win_off;
                        win_ip_ptr = win_ip;
                        tail_accum += tc;
                        tested = head_count + tc;
                    }
                }
            } else {
                tail_skipped = 1;
            }
        }

        uint64_t euler_pass_count = 0;
        for (uint32_t i = 0; i < tested; i++) {
            euler_pass_count += win_ip_ptr[i];
        }
        atomic_fetch_add(&g_worker_stats[worker_id].candidates_generated,
                         tested);
        atomic_fetch_add(&g_worker_stats[worker_id].candidates_tested,
                         tested);
        atomic_fetch_add(&g_worker_stats[worker_id].euler_passes,
                         euler_pass_count);
        if (tail_skipped) {
            atomic_fetch_add(&g_worker_stats[worker_id].smart_tail_skipped, 1);
        }

        uint64_t owned_limit = fl->back_limit + fl->owned_rel;
        crt_scan_gaps(worker_id, fl->height, wv->nonce, fl->generation,
                      fl->merit_threshold, rt, wv->window_base, wv->nadd0,
                      fl->back_limit, p1, p2, nadd_full,
                      win_ip_ptr, win_off_ptr, tested, owned_limit,
                      fl->half_class, fermat, fl->slot, wv->row_class,
                      wv->row_index, wv->row_group);
        head_cum += head_count;
    }
    free(tail_off);
    free(tail_ip);
    free(win_off);
    free(win_ip);
    return 1;
}

/* ── MINING_JUMP2: no-test chain (Horizon M19-style certificates) ─────────
   Host-orchestrated per-window backward-search chain, one chunked MR round
   shared across all flight windows (same semantics as GAP_HUNT_JUMP2).
   Confirmed anchors are written into is_prime (sparse view); crt_scan_gaps
   then sees exactly the consecutive probable-prime pairs a full scan would
   find.  Soundness: a real prime always passes the MR, so it can never hide
   in an untested interior; and any gap inside a certified interval is
   shorter than thr = ceil(merit_threshold * ln(window_base)), so it can
   never pass the merit gate.  Returns 1 on success, 0 on any CUDA error
   (the caller falls back to a full scan of the same flight). */
enum { MJ2_FIND_FIRST = 0, MJ2_JUMP_BACK = 1, MJ2_FIND_END = 2, MJ2_DONE = 3 };

struct mining_chain_state {
    uint32_t lo[MINING_JUMP2_BATCH_MAX];
    uint32_t hi[MINING_JUMP2_BATCH_MAX];
    uint32_t dcum[MINING_JUMP2_BATCH_MAX];
    uint32_t pidx[MINING_JUMP2_BATCH_MAX];
    uint32_t qidx[MINING_JUMP2_BATCH_MAX];
    uint32_t clo[MINING_JUMP2_BATCH_MAX];
    uint32_t chi[MINING_JUMP2_BATCH_MAX];
    uint32_t wcur[MINING_JUMP2_BATCH_MAX];  /* current wave width */
    uint8_t  phase[MINING_JUMP2_BATCH_MAX];
    uint64_t thr[MINING_JUMP2_BATCH_MAX];
    uint32_t cum[MINING_JUMP2_BATCH_MAX + 1];
    uint32_t wtests[MINING_JUMP2_BATCH_MAX];
    uint32_t anchors[MINING_JUMP2_BATCH_MAX];
    uint8_t *flags;             /* per-round MR collect results */
    size_t flags_cap;
};

/* ln(n) via mantissa + exponent: mpz_get_d overflows (>2^1024) to +inf,
   which silently zeroes merit math at high shifts. */
static double worker_log_mpz(const mpz_t n) {
    if (mpz_sgn(n) <= 0)
        return 0.0;
    signed long int e = 0;
    double m = mpz_get_d_2exp(&e, n);
    return log(m) + (double)e * 0.69314718055994530942;
}

/* First index > p whose offset gap from p reaches thr (offsets ascending). */
static uint32_t mj2_find_q(const uint64_t *offs, uint32_t count, uint32_t p,
                           uint64_t thr) {
    uint32_t lo = p + 1, hi = count;
    uint64_t target = offs[p] + thr;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (offs[mid] >= target)
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo < count ? lo : UINT32_MAX;
}

/* Full-scan of an already-extracted flight (ground truth and the fallback
   when the chain fails): one MR submit over all candidates, then the
   regular per-window stats + gap scan.  Returns 1 on success. */
static int crt_fused_fullscan_flight(struct gpu_sieve_ctx *gpu_sieve,
                                     struct gpu_fermat_ctx *fermat,
                                     uint32_t worker_id,
                                     const struct crt_runtime *rt,
                                     struct fused_flight *fl,
                                     uint64_t *offsets,
                                     uint8_t *is_prime,
                                     mpz_t p1, mpz_t p2, mpz_t nadd_full)
{
    uint32_t total = fl->total_count;
    if (total == 0)
        return 1;
    uint64_t *d_batch = gpu_sieve_candidate_buffer(gpu_sieve, fl->buf);
    if (!d_batch)
        return 0;
    if (gpu_fermat_submit_device(fermat, fl->slot, d_batch, total) < 0)
        return 0;
    if (gpu_fermat_collect(fermat, fl->slot, is_prime, total) < 0)
        return 0;

    uint32_t cum = 0;
    uint64_t owned_limit = fl->back_limit + fl->owned_rel;
    for (int i = 0; i < fl->n_windows; i++) {
        uint32_t cnt = fl->wins[i].count;
        uint32_t passes = 0;
        for (uint32_t j = 0; j < cnt; j++)
            passes += is_prime[cum + j];
        atomic_fetch_add(&g_worker_stats[worker_id].candidates_generated,
                         cnt);
        atomic_fetch_add(&g_worker_stats[worker_id].candidates_tested, cnt);
        atomic_fetch_add(&g_worker_stats[worker_id].euler_passes, passes);
        crt_scan_gaps(worker_id, fl->height, fl->wins[i].nonce,
                      fl->generation, fl->merit_threshold, rt,
                      fl->wins[i].window_base, fl->wins[i].nadd0,
                      fl->back_limit, p1, p2, nadd_full,
                      is_prime + cum, offsets + cum, cnt, owned_limit,
                      fl->half_class, fermat, fl->slot,
                      fl->wins[i].row_class, fl->wins[i].row_index,
                      fl->wins[i].row_group);
        cum += cnt;
    }
    atomic_store(&g_worker_stats[worker_id].gpu_accounted_us,
                 gpu_fermat_accounted_us(fermat));
    return 1;
}

/* No-test chain over a completed flight.  See the block comment above. */
static int crt_fused_chain_flight(struct gpu_sieve_ctx *gpu_sieve,
                                  struct gpu_fermat_ctx *fermat,
                                  uint32_t worker_id,
                                  const struct crt_runtime *rt,
                                  struct fused_flight *fl,
                                  uint64_t *offsets,
                                  uint8_t *is_prime,
                                  struct mining_chain_state *cs,
                                  int chunk,
                                  mpz_t p1, mpz_t p2, mpz_t nadd_full)
{
    const uint32_t K = (uint32_t)fl->n_windows;
    const uint32_t C = (uint32_t)chunk;
    /* BEACON-style adaptive wave (MINING_JUMP2_WAVE, file-static): growing
       chunks w0, 2*w0, ... capped at C; w0 >= C restores fixed-chunk
       behaviour exactly. */
    const uint32_t w0 = (g_mj2_wave >= 2 && (uint32_t)g_mj2_wave < C)
                            ? (uint32_t)g_mj2_wave : C;
    const uint32_t total = fl->total_count;
    if (K == 0)
        return 1;
    if (K > MINING_JUMP2_BATCH_MAX)
        return 0;
    if ((size_t)total > cs->flags_cap)
        return 0;

    uint32_t cum = 0;
    for (uint32_t i = 0; i < K; i++) {
        cs->cum[i] = cum;
        cum += fl->wins[i].count;
        cs->wtests[i] = 0;
        cs->anchors[i] = 0;
        cs->pidx[i] = UINT32_MAX;
        cs->qidx[i] = UINT32_MAX;
        cs->phase[i] = MJ2_FIND_FIRST;
        cs->clo[i] = 0;
        cs->chi[i] = fl->wins[i].count < w0 ? fl->wins[i].count : w0;
        cs->wcur[i] = (w0 * 2 < C) ? w0 * 2 : C;
        double t = fl->merit_threshold *
                   worker_log_mpz(fl->wins[i].window_base);
        cs->thr[i] = (uint64_t)ceil(t);
        if (cs->thr[i] < 1)
            cs->thr[i] = 1;
    }
    /* NOTE: a round-admission pool (admit N windows, top up as they finish)
       was implemented and MEASURED on 2026-09-19 -- it is a regression at
       every size, monotonically: chunk 12, 2 workers, win/s = 9216 (pool
       128, rounds/1k 73.3) / 10734 (256, 49.9) / 11547 (384, 42.9) vs
       **11751 with no pool (512, 39.1)**, i.e. the wave already wins.  The
       wave finishes a flight in max(slices-per-window) rounds, a pool in
       sum(slices)/pool >= max, so the pool only ever ADDS rounds while the
       round batch it buys back is worth less than that.  Do not reintroduce
       without a geometry where a window needs ~1 slice. */
    cs->cum[K] = cum;
    if (cum != total)
        return 0;               /* bookkeeping invariant */
    memset(is_prime, 0, (size_t)total);

    if (getenv("MJ2_DEBUG")) {
        fprintf(stderr,
                "[MJ2DBG] flight K=%u total=%u merit=%.4f thr0=%llu cnt0=%u\n",
                K, total, fl->merit_threshold,
                (unsigned long long)cs->thr[0],
                K > 0 ? fl->wins[0].count : 0);
    }

    uint64_t *d_batch = gpu_sieve_candidate_buffer(gpu_sieve, fl->buf);
    if (!d_batch)
        return 0;

    uint32_t rounds = 0;
    uint32_t max_rounds = 2 * total + 4 * K + 16;
    int any_active = 1;
    while (any_active && rounds < max_rounds) {
        uint32_t rtotal = 0;
        for (uint32_t i = 0; i < K; i++) {
            int on = (cs->phase[i] != MJ2_DONE && cs->chi[i] > cs->clo[i]);
            cs->lo[i] = on ? cs->clo[i] : 0;
            cs->hi[i] = on ? cs->chi[i] : 0;
            cs->dcum[i] = rtotal;
            if (on)
                rtotal += cs->chi[i] - cs->clo[i];
        }
        if (rtotal > 0) {
            uint32_t gathered = 0;
            STAGE_T0(chain_gather);
            if (gpu_fermat_gather_run(fermat, fl->slot, d_batch, cs->cum,
                                      cs->lo, cs->hi, cs->dcum, K, fl->limbs,
                                      &gathered) != 0 ||
                gathered != rtotal)
                return 0;
            STAGE_ADD(chain_gather, worker_id);
            STAGE_T0(chain_mr);
            if (gpu_fermat_submit_device(
                    fermat, fl->slot, gpu_fermat_gather_buffer(fermat),
                    (size_t)rtotal) < 0 ||
                gpu_fermat_collect(fermat, fl->slot, cs->flags,
                                   (size_t)rtotal) < 0)
                return 0;
            STAGE_ADD(chain_mr, worker_id);
            STAGE_COUNT(chain_rounds, worker_id, 1);
            /* Kernel-busy accounting for the chain path: the MR context
               accumulates CUDA-event time for every submit/collect pair, so
               publishing it here lets acc/wall separate kernel execution from
               the host round-trip wait. */
            atomic_store(&g_worker_stats[worker_id].gpu_accounted_us,
                         gpu_fermat_accounted_us(fermat));
        }
        rounds++;
        any_active = 0;
        for (uint32_t i = 0; i < K; i++) {
            if (cs->phase[i] == MJ2_DONE)
                continue;
            uint32_t n = (cs->chi[i] > cs->clo[i])
                             ? cs->chi[i] - cs->clo[i]
                             : 0;
            const uint8_t *fla = cs->flags + cs->dcum[i];
            uint32_t base = cs->clo[i];
            const uint64_t *off_i = offsets + cs->cum[i];
            uint32_t cnt_i = fl->wins[i].count;
            cs->wtests[i] += n;

            if (cs->phase[i] == MJ2_FIND_FIRST) {
                uint32_t found = UINT32_MAX;
                for (uint32_t j = 0; j < n; j++)
                    if (fla[j]) { found = base + j; break; }
                if (found != UINT32_MAX) {
                    is_prime[cs->cum[i] + found] = 1;
                    cs->anchors[i]++;
                    cs->pidx[i] = found;
                    cs->qidx[i] = mj2_find_q(off_i, cnt_i, found,
                                             cs->thr[i]);
                    if (cs->qidx[i] == UINT32_MAX) {
                        cs->phase[i] = MJ2_DONE;
                    } else {
                        cs->phase[i] = MJ2_JUMP_BACK;
                        cs->wcur[i] = w0;
                        uint32_t cl = cs->qidx[i] > cs->wcur[i]
                                          ? cs->qidx[i] - cs->wcur[i] : 0;
                        cs->clo[i] = (cl > found + 1) ? cl : found + 1;
                        cs->chi[i] = cs->qidx[i];
                        cs->wcur[i] = (cs->wcur[i] * 2 < C)
                                          ? cs->wcur[i] * 2 : C;
                    }
                } else {
                    cs->clo[i] = cs->chi[i];
                    cs->chi[i] = (cs->chi[i] + cs->wcur[i] < cnt_i)
                                     ? cs->chi[i] + cs->wcur[i] : cnt_i;
                    cs->wcur[i] = (cs->wcur[i] * 2 < C)
                                      ? cs->wcur[i] * 2 : C;
                    if (cs->clo[i] >= cnt_i)
                        cs->phase[i] = MJ2_DONE;
                }
            } else if (cs->phase[i] == MJ2_JUMP_BACK) {
                uint32_t found = UINT32_MAX;
                for (int32_t j = (int32_t)n - 1; j >= 0; j--)
                    if (fla[j]) { found = base + (uint32_t)j; break; }
                if (found != UINT32_MAX) {
                    is_prime[cs->cum[i] + found] = 1;
                    cs->anchors[i]++;
                    cs->pidx[i] = found;
                    cs->qidx[i] = mj2_find_q(off_i, cnt_i, found,
                                             cs->thr[i]);
                    if (cs->qidx[i] == UINT32_MAX) {
                        cs->phase[i] = MJ2_DONE;
                    } else {
                        cs->wcur[i] = w0;
                        uint32_t cl = cs->qidx[i] > cs->wcur[i]
                                          ? cs->qidx[i] - cs->wcur[i] : 0;
                        cs->clo[i] = (cl > found + 1) ? cl : found + 1;
                        cs->chi[i] = cs->qidx[i];
                        cs->wcur[i] = (cs->wcur[i] * 2 < C)
                                          ? cs->wcur[i] * 2 : C;
                    }
                } else {
                    if (base == cs->pidx[i] + 1) {
                        /* (p, q) fully composite: find the true endpoint. */
                        cs->phase[i] = MJ2_FIND_END;
                        cs->wcur[i] = w0;
                        cs->clo[i] = cs->qidx[i];
                        cs->chi[i] = (cs->qidx[i] + cs->wcur[i] < cnt_i)
                                         ? cs->qidx[i] + cs->wcur[i] : cnt_i;
                        cs->wcur[i] = (cs->wcur[i] * 2 < C)
                                          ? cs->wcur[i] * 2 : C;
                        if (cs->chi[i] <= cs->clo[i])
                            cs->phase[i] = MJ2_DONE;
                    } else {
                        uint32_t old_lo = base;
                        uint32_t new_lo =
                            (old_lo > cs->pidx[i] + 1 + cs->wcur[i])
                                ? old_lo - cs->wcur[i] : cs->pidx[i] + 1;
                        cs->chi[i] = old_lo;
                        cs->clo[i] = new_lo;
                        cs->wcur[i] = (cs->wcur[i] * 2 < C)
                                          ? cs->wcur[i] * 2 : C;
                    }
                }
            } else { /* MJ2_FIND_END */
                uint32_t found = UINT32_MAX;
                for (uint32_t j = 0; j < n; j++)
                    if (fla[j]) { found = base + j; break; }
                if (found != UINT32_MAX) {
                    is_prime[cs->cum[i] + found] = 1;
                    cs->anchors[i]++;
                    cs->pidx[i] = found;
                    cs->qidx[i] = mj2_find_q(off_i, cnt_i, found,
                                             cs->thr[i]);
                    if (cs->qidx[i] == UINT32_MAX) {
                        cs->phase[i] = MJ2_DONE;
                    } else {
                        cs->phase[i] = MJ2_JUMP_BACK;
                        cs->wcur[i] = w0;
                        uint32_t cl = cs->qidx[i] > cs->wcur[i]
                                          ? cs->qidx[i] - cs->wcur[i] : 0;
                        cs->clo[i] = (cl > found + 1) ? cl : found + 1;
                        cs->chi[i] = cs->qidx[i];
                        cs->wcur[i] = (cs->wcur[i] * 2 < C)
                                          ? cs->wcur[i] * 2 : C;
                    }
                } else {
                    cs->clo[i] = cs->chi[i];
                    cs->chi[i] = (cs->chi[i] + cs->wcur[i] < cnt_i)
                                     ? cs->chi[i] + cs->wcur[i] : cnt_i;
                    cs->wcur[i] = (cs->wcur[i] * 2 < C)
                                      ? cs->wcur[i] * 2 : C;
                    if (cs->clo[i] >= cnt_i)
                        cs->phase[i] = MJ2_DONE;
                }
            }
            if (getenv("MJ2_DEBUG") && i == 0) {
                fprintf(stderr,
                        "[MJ2DBG] r%u w0 phase=%u n=%u clo=%u chi=%u p=%u "
                        "q=%u anchors=%u wtests=%u\n",
                        rounds, cs->phase[i], n, cs->clo[i], cs->chi[i],
                        cs->pidx[i], cs->qidx[i], cs->anchors[i],
                        cs->wtests[i]);
            }
            if (cs->phase[i] != MJ2_DONE)
                any_active = 1;
        }
    }
    if (rounds >= max_rounds)
        return 0;               /* fail-closed: chain did not terminate */

    uint64_t owned_limit = fl->back_limit + fl->owned_rel;
    for (uint32_t i = 0; i < K; i++) {
        uint32_t cnt = fl->wins[i].count;
        atomic_fetch_add(&g_worker_stats[worker_id].candidates_generated,
                         cnt);
        atomic_fetch_add(&g_worker_stats[worker_id].candidates_tested,
                         cs->wtests[i]);
        atomic_fetch_add(&g_worker_stats[worker_id].euler_passes,
                         cs->anchors[i]);
        crt_scan_gaps(worker_id, fl->height, fl->wins[i].nonce,
                      fl->generation, fl->merit_threshold, rt,
                      fl->wins[i].window_base, fl->wins[i].nadd0,
                      fl->back_limit, p1, p2, nadd_full,
                      is_prime + cs->cum[i], offsets + cs->cum[i], cnt,
                      owned_limit, fl->half_class, fermat, fl->slot,
                      fl->wins[i].row_class, fl->wins[i].row_index,
                      fl->wins[i].row_group);
    }
    atomic_store(&g_worker_stats[worker_id].gpu_accounted_us,
                 gpu_fermat_accounted_us(fermat));
    return 1;
}

/* Drain a partial flight at header change/shutdown: chain mode processes it
   synchronously (with full-scan fallback), batch mode submits it for the
   next collect.  Returns 1 when processed (or nothing to do). */
static int crt_fused_drain_partial(struct gpu_sieve_ctx *gpu_sieve,
                                   struct gpu_fermat_ctx *fermat,
                                   uint32_t worker_id,
                                   const struct crt_runtime *rt,
                                   struct fused_flight *fl, int chain_on,
                                   struct mining_chain_state *chain_cs,
                                   int chain_chunk,
                                   uint64_t *offsets, uint8_t *is_prime,
                                   mpz_t p1, mpz_t p2, mpz_t nadd_full)
{
    if (chain_on) {
        if (fl->n_windows <= 0)
            return 1;
        STAGE_T0(chain);
        if (!crt_fused_chain_flight(gpu_sieve, fermat, worker_id, rt, fl,
                                    offsets, is_prime, chain_cs, chain_chunk,
                                    p1, p2, nadd_full)) {
            if (crt_row_select_mode())
                crt_row_select_fail(worker_id, "partial-flight chain failed");
            if (!crt_fused_fullscan_flight(gpu_sieve, fermat, worker_id, rt, fl,
                                           offsets, is_prime, p1, p2, nadd_full))
                return 0;
        }
        STAGE_ADD(chain, worker_id);
        fl->n_windows = 0;
        fl->total_count = 0;
        return 1;
    }
    fused_flush_partial(gpu_sieve, fermat, fl, fl->slot);
    return 1;
}

/* Dev-only parity check: full-scan the same flight and compare the
   QUALIFYING gap sets per window (MINING_JUMP2_VERIFY=1).  The chain stops
   at the merit frontier by design, so raw prime sets differ; the exact
   mining invariant is the emitted merit-candidate set, which must be
   identical.  tmp may clobber the other slot's result buffer (its contents
   are dead in chain mode). */
static void crt_fused_chain_verify(struct gpu_sieve_ctx *gpu_sieve,
                                   struct gpu_fermat_ctx *fermat,
                                   uint32_t worker_id,
                                   const struct crt_runtime *rt,
                                   struct fused_flight *fl,
                                   uint64_t *offsets,
                                   uint8_t *is_prime, uint8_t *tmp)
{
    uint32_t total = fl->total_count;
    uint64_t *d_batch = gpu_sieve_candidate_buffer(gpu_sieve, fl->buf);
    if (total == 0 || !d_batch)
        return;
    /* Replay the flight's FULL scan into tmp in cap-sized slices.  A single
       submit of a whole flight exceeds the MR context's batch cap on dense
       covers (K x candidates-per-window: 256 x ~1800 at shift512, 256 x ~2676
       at shift1017, vs the 320000 cap), and the resulting truncation made the
       verifier report the very tail it could not test as "bad" - precisely how
       the 2026-09-17 "K=256 corrupts the emitted set" false verdict was
       produced.  Slicing makes the check independent of the flight size. */
    {
        size_t cap = gpu_fermat_max_batch(fermat);
        int limbs = gpu_fermat_get_limbs(fermat);
        if (cap == 0 || limbs <= 0)
            return;
        size_t off = 0;
        while (off < (size_t)total) {
            size_t chunk = (size_t)total - off;
            if (chunk > cap)
                chunk = cap;
            if (gpu_fermat_submit_device(fermat, fl->slot,
                                         d_batch + off * (size_t)limbs,
                                         chunk) < 0 ||
                gpu_fermat_collect(fermat, fl->slot, tmp + off, chunk) < 0) {
                fprintf(stderr,
                        "[Worker %u] MINING_JUMP2 VERIFY: full-scan failed "
                        "(off=%zu chunk=%zu total=%u)\n",
                        worker_id, off, chunk, total);
                return;
            }
            off += chunk;
        }
    }
    uint32_t cum = 0, bad_windows = 0, bad_pairs = 0;
    uint64_t owned_limit = fl->back_limit + fl->owned_rel;
    for (int i = 0; i < fl->n_windows; i++) {
        uint32_t cnt = fl->wins[i].count;
        /* Mirror crt_scan_gaps: the reported pairs are gap_detection_find's
           output on the VISIBLE slice (offsets >= back_limit).  In class
           modes the back region is a prefix chain + terminal resolution,
           not gap_detection input, and the chain walks it only up to the
           first prime by design. */
        uint32_t k = 0;
        while (k < cnt && offsets[cum + k] < fl->back_limit)
            k++;
        struct gap_result *g1 = NULL, *g2 = NULL;
        uint32_t n1 = 0, n2 = 0;
        struct gap_scan_stats s1, s2;
        gap_detection_find(is_prime + cum + k, offsets + cum + k, cnt - k,
                           rt->shift, fl->wins[i].window_base,
                           fl->merit_threshold, owned_limit, &s1, &g1, &n1);
        gap_detection_find(tmp + cum + k, offsets + cum + k, cnt - k,
                           rt->shift, fl->wins[i].window_base,
                           fl->merit_threshold, owned_limit, &s2, &g2, &n2);
        if (n1 != n2) {
            bad_pairs += (n1 > n2) ? n1 - n2 : n2 - n1;
        } else {
            for (uint32_t j = 0; j < n1; j++) {
                if (g1[j].offset_p1 != g2[j].offset_p1 ||
                    g1[j].offset_p2 != g2[j].offset_p2)
                    bad_pairs++;
            }
        }
        if (bad_pairs)
            bad_windows++;
        gap_detection_free_results(g1);
        gap_detection_free_results(g2);
        cum += cnt;
    }
    fprintf(stderr,
            "[Worker %u] MINING_JUMP2 VERIFY: windows=%d bad_windows=%u "
            "bad_pairs=%u\n",
            worker_id, fl->n_windows, bad_windows, bad_pairs);
}
#endif /* WITH_CUDA */

/* GPU-side hidden-class resolution: mini-sieve + template prefilter on the
   host, base-2+3 MR batch on the GPU, BPSW only on the MR survivors.  MR has
   no false negatives (a real prime always passes), so the emitted set is
   identical to the CPU-only path; a composite survivor only wastes one BPSW
   call.  Falls back to the CPU-only resolution on GPU failure. */
#ifdef WITH_CUDA
int crt_gpu_resolve_gap_ex(struct gpu_fermat_ctx *fermat, int slot,
                                  mpz_t window_base, uint64_t off_a,
                                  uint64_t off_b, uint64_t owned_offset_limit,
                                  double merit_threshold,
                                  const struct halfclass_tpl *tpl,
                                  struct gap_result **out, uint32_t *out_count)
{
    *out = NULL;
    *out_count = 0;
    if (!fermat || off_b <= off_a || !window_base) return 1;

    uint64_t interval = off_b - off_a;
    uint32_t base_mod60 = (uint32_t)mpz_fdiv_ui(window_base, 60);
    uint32_t sub_mod60 = (uint32_t)((base_mod60 + (off_a % 60ULL)) % 60ULL);

    mpz_t bsub;
    mpz_init(bsub);
    mpz_set(bsub, window_base);
    mpz_add_ui(bsub, bsub, off_a);

    uint64_t *cand = NULL;
    int64_t nc = halfclass_collect_hidden_candidates(bsub, interval, sub_mod60,
                                                     off_a, tpl, 10000, &cand);
    if (nc < 0) {
        mpz_clear(bsub);
        return 0;
    }

    uint64_t *hid = NULL;
    uint32_t hid_count = 0;
    int ok = 1;
    /* The submit path strides candidates by the context's ACTIVE limb
       count (set per shift), NOT by GPU_NLIMBS.  Using GPU_NLIMBS here
       interleaves garbage into the MR inputs and silently drops interior
       primes — the false-gap bug. */
    int rl = gpu_fermat_get_limbs(fermat);
    if (nc > 0 && (uint64_t)nc > gpu_fermat_max_batch(fermat)) {
        fprintf(stderr, "[GPUAdapter] hidden candidate batch exceeds GPU "
                "capacity; using CPU resolution\n");
        ok = 0;
    }
    if (nc > 0 && ok) {
        uint64_t *limb_buf = NULL;
        uint8_t *flags = NULL;
        if (rl >= 4) {
            limb_buf = (uint64_t *)malloc(
                (size_t)nc * (size_t)rl * sizeof(uint64_t));
            flags = (uint8_t *)malloc((size_t)nc);
        }
        hid = (uint64_t *)malloc((size_t)nc * sizeof(uint64_t));
        mpz_t c;
        mpz_init(c);
        if (!limb_buf || !flags || !hid) {
            fprintf(stderr, "[GPUAdapter] hidden candidate staging failed; "
                    "using CPU resolution\n");
            ok = 0;
        } else {
            for (int64_t i = 0; i < nc; i++) {
                mpz_set(c, bsub);
                mpz_add_ui(c, c, cand[i]);
                if (!gpu_adapter_window_fits(c, 1, rl)) {
                    fprintf(stderr,
                            "[GPUAdapter] hidden candidate exceeds the "
                            "%d-limb GPU width; using CPU resolution\n", rl);
                    ok = 0;
                    break;
                }
                uint64_t *limbs = limb_buf + (size_t)i * (size_t)rl;
                memset(limbs, 0, (size_t)rl * sizeof(uint64_t));
                size_t cnt = 0;
                mpz_export(limbs, &cnt, -1, sizeof(uint64_t), 0, 0, c);
            }
            if (ok &&
                (gpu_fermat_submit(fermat, slot, limb_buf, (size_t)nc) != 0 ||
                 gpu_fermat_collect(fermat, slot, flags, (size_t)nc) < 0)) {
                fprintf(stderr, "[GPUAdapter] hidden candidate GPU test "
                        "failed; using CPU resolution\n");
                ok = 0;
            }
            if (ok) {
                for (int64_t i = 0; i < nc; i++) {
                    if (!flags[i]) continue;
                    mpz_set(c, bsub);
                    mpz_add_ui(c, c, cand[i]);
                    if (mpz_probab_prime_p(c, 15) >= 1) {
                        hid[hid_count++] = cand[i];
                    }
                }
            }
        }
        mpz_clear(c);
        free(limb_buf);
        free(flags);
    }
    if (getenv("GAPDEBUG")) {
        fprintf(stderr,
                "[HIDDBG] gpu resolve interval=%llu abs_delta=%llu tested=%lld found=%u%s\n",
                (unsigned long long)interval,
                (unsigned long long)off_a,
                (long long)nc, hid_count, ok ? "" : " [FALLBACK]");
    }
    free(cand);
    mpz_clear(bsub);

    if (!ok) {
        free(hid);
        return halfclass_resolve_gap_ex(window_base, off_a, off_b,
                                        owned_offset_limit, merit_threshold,
                                        tpl, out, out_count);
    }
    int rc = halfclass_emit_resolved(window_base, off_a, off_b, hid,
                                     (int64_t)hid_count, owned_offset_limit,
                                     merit_threshold, out, out_count);
    free(hid);
    return rc;
}
#endif /* WITH_CUDA */

/* Gap detection + stats + BPSW verification + submission for one CRT window.
   Shared by the per-window and accumulated fused paths, and by the CPU/hybrid
   fallbacks.  candidate_offsets and is_prime must be in matching ascending
   offset order (gap_detection_find walks them in order). */
static void crt_scan_gaps(uint32_t worker_id, uint32_t height, uint32_t nonce,
                          uint64_t generation, double merit_threshold,
                          const struct crt_runtime *rt,
                          mpz_t window_base, mpz_t nadd0,
                          uint64_t back_limit, mpz_t p1, mpz_t p2,
                          mpz_t nadd_full,
                          const uint8_t *is_prime,
                          const uint64_t *candidate_offsets,
                          uint32_t tested_count, uint64_t owned_limit,
                          int half_class,
                          struct gpu_fermat_ctx *resolve_fermat,
                          int resolve_slot, int row_class,
                          uint32_t row_index, uint64_t row_group)
{
    struct gap_result *gaps = NULL;
    uint32_t gap_count = 0;
    struct gap_scan_stats gap_stats = {0};

    /* HALF_CLASS: the back-lookahead [0, back_limit) is scanned in ALL
       classes, so the list partitions naturally: [0, k) are the unfiltered
       back-region candidates (their primes form the prefix chain directly)
       and [k, tested_count) is the ascending visible list. */
    uint32_t k = 0;
    if (half_class) {
        while (k < tested_count && candidate_offsets[k] < back_limit) k++;
    }
    const uint8_t *pre_ip = is_prime;
    const uint64_t *pre_off = candidate_offsets;
    uint32_t pre_n = k;
    const uint8_t *vis_ip = is_prime + k;
    const uint64_t *vis_off = candidate_offsets + k;
    uint32_t vis_count = tested_count - k;

    int gap_result = gap_detection_find(
        vis_ip, vis_off, vis_count, rt->shift, window_base,
        merit_threshold, owned_limit, &gap_stats, &gaps, &gap_count);
    if (!gap_result && row_class >= 0)
        crt_row_select_fail(worker_id, "gap detection failed");
    if (row_class == 1)
        atomic_fetch_add(&g_worker_stats[worker_id].row_selected_processed, 1);
    else if (row_class == 0)
        atomic_fetch_add(&g_worker_stats[worker_id].row_other_processed, 1);

    /* HALF_CLASS two-pass: visible-class gaps are candidates; verify their
       interiors against the hidden classes (the CRT covering template is a
       prefilter on top of the mini-sieve), split into true consecutive-prime
       gaps, and emit the prefix chain from the back-region primes. */
    if (half_class && tested_count >= 1) {
        const struct halfclass_tpl tpl = {
            rt->template, rt->template_words,
            (int64_t)back_limit, rt->window
        };
        struct gap_result *resolved = NULL;
        uint32_t resolved_count = 0;
        uint32_t dropped = 0;

        if (pre_n > 0) {
            /* (1) Gaps among the back-region primes: the back region is
               scanned in all classes, so consecutive back primes are true
               consecutive primes. */
            uint64_t *chain = (uint64_t *)malloc(
                (size_t)(pre_n + 1) * sizeof(uint64_t));
            if (!chain) {
                dropped++;
            } else {
                uint32_t cl = 0;
                for (uint32_t i = 0; i < pre_n; i++) {
                    if (pre_ip[i]) {
                        chain[cl++] = pre_off[i];
                    }
                }
                if (cl > 0) {
                    struct gap_result *pre = NULL;
                    uint32_t pre_count = halfclass_emit_chain(
                        window_base, chain, cl, owned_limit,
                        merit_threshold, &pre);
                    resolved = pre;
                    resolved_count = pre_count;
                }

                /* (2) The terminal pair (last back prime, first visible
                   prime) crosses the covered region: hidden primes may sit
                   inside, so it must be resolved like a visible gap — but
                   ONLY when its own merit can qualify (otherwise every
                   sub-gap is below threshold too, and re-verifying the whole
                   covered region on the host every window would be
                   catastrophically expensive). */
                uint32_t first_vis = UINT32_MAX;
                for (uint32_t i = 0; i < vis_count; i++) {
                    if (vis_ip[i]) {
                        first_vis = i;
                        break;
                    }
                }
                if (cl > 0 && first_vis != UINT32_MAX) {
                    mpz_t gv;
                    mpz_init(gv);
                    mpz_set(gv, window_base);
                    mpz_add_ui(gv, gv, chain[cl - 1]);
                    double term_merit = gap_detection_compute_merit(
                        (uint32_t)(vis_off[first_vis] - chain[cl - 1]), gv);

                    /* Certified interval rejection (Gapcoin Q48): every
                       sub-gap inside this terminal span is shorter than the
                       span itself, so a span that provably cannot reach the
                       template's nDifficulty proves that no hidden interior
                       prime can produce a qualifying gap.  Unlike the
                       merit-only test below, the certificate accounts for the
                       node's rand() refinement, so it never skips a span the
                       node would accept; with no known target it fails open to
                       that test. */
                    uint64_t q48_target = atomic_load_explicit(
                        &g_q48_target, memory_order_acquire);
                    int qualify;
                    if (q48_target != 0) {
                        uint64_t span =
                            (uint64_t)(vis_off[first_vis] - chain[cl - 1]);
                        qualify = pow_q48_span_may_qualify(gv, span, q48_target);
                        if (!qualify) {
                            atomic_fetch_add(
                                &g_worker_stats[worker_id].q48_certified_skips,
                                1);
                        }
                    } else {
                        qualify = (term_merit >= merit_threshold);
                    }
                    mpz_clear(gv);
                    if (qualify) {
                        struct gap_result *sub = NULL;
                        uint32_t sub_count = 0;
                        int sub_rc;
#ifdef WITH_CUDA
                        if (resolve_fermat) {
                            sub_rc = crt_gpu_resolve_gap_ex(
                                resolve_fermat, resolve_slot, window_base,
                                chain[cl - 1], vis_off[first_vis],
                                owned_limit, merit_threshold, &tpl,
                                &sub, &sub_count);
                        } else
#endif
                        {
                            sub_rc = halfclass_resolve_gap_ex(
                                window_base, chain[cl - 1],
                                vis_off[first_vis],
                                owned_limit, merit_threshold, &tpl,
                                &sub, &sub_count);
                        }
                        if (!sub_rc) {
                            dropped++;
                        } else if (sub_count > 0) {
                            struct gap_result *grown =
                                (struct gap_result *)realloc(
                                    resolved,
                                    (size_t)(resolved_count + sub_count) *
                                        sizeof(*grown));
                            if (!grown) {
                                dropped++;
                                free(sub);
                            } else {
                                resolved = grown;
                                memcpy(resolved + resolved_count, sub,
                                       (size_t)sub_count * sizeof(*sub));
                                resolved_count += sub_count;
                                free(sub);
                            }
                        } else {
                            free(sub);
                        }
                    }
                }
                free(chain);
            }
        } else {
            /* No back-region candidates (astronomically rare): host
               verification of [0, first visible prime). */
            uint32_t first_vis = UINT32_MAX;
            for (uint32_t i = 0; i < vis_count; i++) {
                if (vis_ip[i]) {
                    first_vis = i;
                    break;
                }
            }
            if (first_vis != UINT32_MAX && vis_off[first_vis] > 0) {
                struct gap_result *pre = NULL;
                uint32_t pre_count = 0;
                if (!halfclass_verify_prefix_ex(window_base,
                                                vis_off[first_vis], 1,
                                                owned_limit, merit_threshold,
                                                &tpl, &pre, &pre_count)) {
                    dropped++;
                } else {
                    resolved = pre;
                    resolved_count = pre_count;
                }
            }
        }

        for (uint32_t i = 0; i < gap_count; i++) {
            struct gap_result *sub = NULL;
            uint32_t sub_count = 0;
            int sub_rc;
#ifdef WITH_CUDA
            if (resolve_fermat) {
                sub_rc = crt_gpu_resolve_gap_ex(
                    resolve_fermat, resolve_slot, window_base,
                    gaps[i].offset_p1, gaps[i].offset_p2, owned_limit,
                    merit_threshold, &tpl, &sub, &sub_count);
            } else
#endif
            {
                sub_rc = halfclass_resolve_gap_ex(
                    window_base, gaps[i].offset_p1,
                    gaps[i].offset_p2, owned_limit,
                    merit_threshold, &tpl,
                    &sub, &sub_count);
            }
            if (!sub_rc) {
                dropped++;
                continue;
            }
            if (sub_count == 0) {
                free(sub);
                continue;
            }
            struct gap_result *grown = (struct gap_result *)realloc(
                resolved,
                (size_t)(resolved_count + sub_count) * sizeof(*grown));
            if (!grown) {
                dropped++;
                free(sub);
                continue;
            }
            resolved = grown;
            memcpy(resolved + resolved_count, sub,
                   (size_t)sub_count * sizeof(*sub));
            resolved_count += sub_count;
            free(sub);
        }
        gap_detection_free_results(gaps);
        gaps = resolved;
        gap_count = resolved_count;
        if (dropped) {
            fprintf(stderr,
                    "[Worker %u] CRT HALF_CLASS verification: %u candidate(s) dropped (allocation failure)\n",
                    worker_id, dropped);
        }
        /* True maxima from the resolved gaps (visible maxima are sums of
           several true gaps and would print a bogus record-looking merit). */
        uint32_t true_max_len = 0;
        double true_max_merit = 0.0;
        for (uint32_t i = 0; i < gap_count; i++) {
            if (gaps[i].gap_length > true_max_len) {
                true_max_len = gaps[i].gap_length;
            }
            if (gaps[i].merit > true_max_merit) {
                true_max_merit = gaps[i].merit;
            }
        }
        gap_stats.max_gap_length = true_max_len;
        gap_stats.max_merit = true_max_merit;
    }

    atomic_fetch_add(&g_worker_stats[worker_id].euler_pairs, gap_stats.euler_pairs);
    worker_atomic_max(&g_worker_stats[worker_id].max_gap_length, gap_stats.max_gap_length);
    worker_atomic_max(&g_worker_stats[worker_id].max_merit_scaled,
                      worker_scale_merit(gap_stats.max_merit));

    if (gap_result && gaps && gap_count > 0) {
        static int gapdebug = -1;
        if (gapdebug < 0)
            gapdebug = getenv("GAPDEBUG") != NULL;
        if (gapdebug) {
            uint32_t wbm60 = (uint32_t)mpz_fdiv_ui(window_base, 60);
            fprintf(stderr,
                    "[GAPDEBUG] window_base mod60=%u pre_n=%u vis_count=%u\n",
                    wbm60, pre_n, vis_count);
            for (uint32_t i = 0; i < gap_count; i++) {
                uint64_t a = gaps[i].offset_p1, b = gaps[i].offset_p2;
                uint32_t ca = (uint32_t)((wbm60 + a % 60ULL) % 60ULL);
                uint32_t cb = (uint32_t)((wbm60 + b % 60ULL) % 60ULL);
                uint32_t npre = 0, nvis = 0;
                for (uint32_t q = 0; q < pre_n; q++)
                    if (pre_off[q] > a && pre_off[q] < b) npre++;
                for (uint32_t q = 0; q < vis_count; q++)
                    if (vis_off[q] > a && vis_off[q] < b) nvis++;
                char buf[512];
                size_t bl = 0;
                buf[0] = 0;
                uint32_t shown = 0;
                for (uint32_t q = 0; q < vis_count && shown < 12; q++) {
                    if (vis_off[q] > a && vis_off[q] < b) {
                        bl += (size_t)snprintf(buf + bl, sizeof(buf) - bl,
                                               "%llu:%d ",
                                               (unsigned long long)vis_off[q],
                                               vis_ip[q]);
                        shown++;
                    }
                }
                fprintf(stderr,
                        "[GAPDEBUG] gap[%u] off=%llu(cl=%u)..%llu(cl=%u) len=%llu merit=%.2f "
                        "pre_in=%u vis_in=%u vis_inside=[%s]\n",
                        i, (unsigned long long)a, ca, (unsigned long long)b, cb,
                        (unsigned long long)(b - a), gaps[i].merit,
                        npre, nvis, buf);
            }
        }
        atomic_fetch_add(&g_worker_stats[worker_id].merit_candidates, gap_count);
        for (uint32_t i = 0; i < gap_count; i++) {
            mpz_set(p1, window_base);
            mpz_add_ui(p1, p1, (uint64_t)gaps[i].offset_p1);
            mpz_set(p2, window_base);
            mpz_add_ui(p2, p2, (uint64_t)gaps[i].offset_p2);

            atomic_fetch_add(&g_worker_stats[worker_id].bpsw_attempts, 1);
            if (baillie_psw_verify_gap_boundaries(p1, p2)) {
                atomic_fetch_add(&g_worker_stats[worker_id].gaps_found, 1);
                if (row_class >= 0) {
                    if (row_class)
                        atomic_fetch_add(&g_worker_stats[worker_id].row_selected_gaps, 1);
                    else
                        atomic_fetch_add(&g_worker_stats[worker_id].row_other_gaps, 1);
                    fprintf(stderr,
                            "[CRT_ROW_SELECT] candidate worker=%u group=%" PRIu64
                            " row=%u selected=%d gap=%u merit=%.8f\n",
                            worker_id, row_group, row_index, row_class,
                            gaps[i].gap_length, gaps[i].merit);
                }

                /* Full-width adder = nadd0 - adj + position. */
                mpz_set(nadd_full, nadd0);
                if (rt->adj) mpz_sub_ui(nadd_full, nadd_full, rt->adj);
                mpz_add_ui(nadd_full, nadd_full, (uint64_t)gaps[i].offset_p1);
                mpz_sub_ui(nadd_full, nadd_full, (uint64_t)back_limit);
                char *nadd_dec = mpz_get_str(NULL, 10, nadd_full);

                if (atomic_load_explicit(&g_submission_enabled, memory_order_acquire)) {
                    struct gap_queue_entry entry = {0};
                    entry.height = height;
                    entry.shift = rt->shift;
                    entry.gap_length = gaps[i].gap_length;
                    entry.merit = gaps[i].merit;
                    entry.generation = generation;
                    entry.header_nonce = nonce;
                    if (!worker_gap_set_nadd(&entry, nadd_full)) {
                        fprintf(stderr,
                                "[Worker %u] CRT candidate NOT queued: nAdd=%s "
                                "is negative, outside 2^%u, or exceeds %u bytes\n",
                                worker_id, nadd_dec ? nadd_dec : "?",
                                rt->shift, (unsigned)GAP_NADD_MAX_BYTES);
                        record_log_write_big(height, rt->shift, nonce, nadd_dec,
                                             p1, gaps[i].gap_length,
                                             gaps[i].merit, "invalid-nadd");
                        free(nadd_dec);
                        continue;
                    }
                    /* The node's own verdict input: difficulty(p1,p2) in Q48
                       (see the non-CRT site). */
                    entry.q48_difficulty = pow_q48_difficulty(p1, p2);
                    int queued = worker_queue_push(&entry);
                    fprintf(stderr,
                            "[Worker %u] CRT BPSW candidate: height=%u nonce=%u nAdd=%s gap=%u merit=%.2f node_diff=%.4f (%s)\n",
                            worker_id, height, nonce,
                            nadd_dec ? nadd_dec : "?",
                            gaps[i].gap_length, gaps[i].merit,
                            pow_q48_readable(entry.q48_difficulty),
                            queued ? "queued for submission"
                                   : "submission queue full, dropped");
                    record_log_write_big(height, rt->shift, nonce,
                                         nadd_dec, p1,
                                         gaps[i].gap_length,
                                         gaps[i].merit,
                                         queued ? "queued" : "queue-full");
                } else {
                    /* Dry-run: see the non-CRT site -- node_diff is the exact
                       Q48 difficulty the submit gate would compare. */
                    uint64_t q48_diff = pow_q48_difficulty(p1, p2);
                    fprintf(stderr,
                            "[Worker %u] CRT BPSW candidate: height=%u nonce=%u nAdd=%s gap=%u merit=%.2f node_diff=%.4f (dry-run)\n",
                            worker_id, height, nonce,
                            nadd_dec ? nadd_dec : "?",
                            gaps[i].gap_length, gaps[i].merit,
                            pow_q48_readable(q48_diff));
                    record_log_write_big(height, rt->shift, nonce,
                                         nadd_dec, p1,
                                         gaps[i].gap_length,
                                         gaps[i].merit, "dry-run");
                }
                if (nadd_dec) free(nadd_dec);
            }
        }
    }

    gap_detection_free_results(gaps);
    if (row_class >= 0 && crt_row_select_mode() == 1 && row_index == 63)
        fprintf(stderr, "[CRT_ROW_SELECT] complete worker=%u group=%" PRIu64 "\n",
                worker_id, row_group);
}

/* CRT-mode worker: many aligned windows in parallel (one per header nonce).
 *
 * The covering file's offsets o_i make the aligned base satisfy
 * base ≡ -(o_i + adj) (mod p_i), so the template marks the whole
 * [1, gap_target) interior composite.  Mining at a lower live merit than the
 * file's design merit scans a window 2 * needed_gap << gap_target, which sits
 * almost entirely inside the covered interior, so the window is prime-poor
 * and its prime-gap tail is far heavier than the Cramer e^-m model.
 *
 * Each worker hashes an independent strided nonce (pass_nonce+1+worker_id,
 * stride nthreads) — the cpugapminer CRT model — so N workers scan N distinct
 * headers concurrently and overlap their GPU batches with each other's CPU
 * sieves. */
void *worker_thread_run_crt(void *arg) {
    struct worker_config *config = (struct worker_config *)arg;
    if (!config || !config->crt_rt) return NULL;
    struct crt_runtime *rt = config->crt_rt;
    uint32_t worker_id = config->worker_id;
    int row_select = crt_row_select_mode();
#ifndef WITH_CUDA
    if (row_select) crt_row_select_fail(worker_id, "CUDA/CGBN build required");
#endif

    mpz_t base, nadd0, candidate, p1, p2, nadd_full, window_base;
    mpz_t nadd0_row, rowP, rowLimit, rowCount;
    mpz_init(base);
    mpz_init(nadd0);
    mpz_init(candidate);
    mpz_init(p1);
    mpz_init(p2);
    mpz_init(nadd_full);
    mpz_init(window_base);
    mpz_init(nadd0_row);
    mpz_init(rowP);
    mpz_init(rowLimit);
    mpz_init(rowCount);
    struct euler_context euler_context;
    euler_context_init(&euler_context);

    /* Reset this worker's counters before it begins scanning. */
    atomic_store(&g_worker_stats[worker_id].nonces_processed, 0);
    worker_stage_reset(worker_id);
    atomic_store(&g_worker_stats[worker_id].candidates_generated, 0);
    atomic_store(&g_worker_stats[worker_id].candidates_tested, 0);
    atomic_store(&g_worker_stats[worker_id].euler_passes, 0);
    atomic_store(&g_worker_stats[worker_id].euler_pairs, 0);
    atomic_store(&g_worker_stats[worker_id].merit_candidates, 0);
    atomic_store(&g_worker_stats[worker_id].bpsw_attempts, 0);
    atomic_store(&g_worker_stats[worker_id].gaps_found, 0);
    atomic_store(&g_worker_stats[worker_id].gaps_submitted, 0);
    atomic_store(&g_worker_stats[worker_id].max_gap_length, 0);
    atomic_store(&g_worker_stats[worker_id].max_merit_scaled, 0);
    atomic_store(&g_worker_stats[worker_id].gpu_euler_skipped, 0);
    atomic_store(&g_worker_stats[worker_id].gpu_sieve_calls, 0);
    atomic_store(&g_worker_stats[worker_id].gpu_sieve_windows, 0);
    atomic_store(&g_worker_stats[worker_id].smart_tail_skipped, 0);
    atomic_store(&g_worker_stats[worker_id].q48_certified_skips, 0);
    atomic_store(&g_worker_stats[worker_id].gpu_accounted_us, 0);
    atomic_store(&g_worker_stats[worker_id].row_screen_groups, 0);
    atomic_store(&g_worker_stats[worker_id].row_screen_us, 0);
    atomic_store(&g_worker_stats[worker_id].row_selected_processed, 0);
    atomic_store(&g_worker_stats[worker_id].row_other_processed, 0);
    atomic_store(&g_worker_stats[worker_id].row_selected_gaps, 0);
    atomic_store(&g_worker_stats[worker_id].row_other_gaps, 0);

    double logbase = (256.0 + (double)rt->shift) * log(2.0);

    int half_class = 0;
    if (worker_env_enabled(getenv("HALF_CLASS")) ||
        worker_env_enabled(getenv("QUARTER_CLASS"))) {
        half_class = 1;
        printf("[Worker %u] HALF_CLASS scan: visible classes "
               "{1,7,11,13,17,19,23,29} mod 60; hidden classes verified via "
               "CRT template on demand\n", worker_id);
    }
    int quarter_mode = worker_env_enabled(getenv("QUARTER_CLASS"));

    printf("[Worker %u] CRT mode: n_primes=%u shift=%u gap_target=%llu "
           "design_merit=%.2f logbase=%.1f\n",
           worker_id, rt->n_primes, rt->shift,
           (unsigned long long)rt->gap_target, rt->merit, logbase);

    /* Backward look-ahead includes the prime that precedes the covered
       interior: it starts the large gap the covering leaves open. */
    uint64_t back_limit = (uint64_t)ceil(2.0 * logbase);
    if (back_limit < 4096) back_limit = 4096;
    if (back_limit & 1ULL) back_limit++;   /* keep window_base even */

    /* Yield-trimmed CRT window (env CRT_WINDOW_OWNED=<adders>): own gap
       starts [0, U) relative to the aligned base and scan [0, U +
       needed_gap) instead of the legacy owned range [back_limit,
       back_limit + needed_gap) over a [base - back_limit,
       base + 2*needed_gap) scan.  A fixed scan of U + needed_gap can only
       prove starts < U, so U must cover the cover's yield mass (the y24p5
       live-merit mass ends by ~16-18k; U=16000 keeps ~95 % of the legacy
       yield).  Unset keeps the legacy geometry. */
    uint64_t crt_owned_override = 0;
    {
        const char *ow = getenv("CRT_WINDOW_OWNED");
        if (ow && ow[0]) {
            long v = strtol(ow, NULL, 10);
            if (v >= 1024) {
                crt_owned_override = (uint64_t)v;
                back_limit = 0;
            }
        }
    }

    uint64_t max_interval = rt->window + back_limit + 2;
    uint64_t sieve_limit = config->sieve_limit;
    if (sieve_limit < 2) sieve_limit = 2;

    struct sieve_core sieve = {0};
    if (!sieve_core_init_window(&sieve, max_interval, sieve_limit)) {
        if (row_select) crt_row_select_fail(worker_id, "CPU prime-table initialization failed");
        fprintf(stderr, "[Worker %u] Failed to initialize CRT sieve\n", worker_id);
        mpz_clears(base, nadd0, candidate, p1, p2, nadd_full, window_base,
               nadd0_row, rowP, rowLimit, rowCount, NULL);
        euler_context_clear(&euler_context);
        return NULL;
    }
    uint8_t *is_prime = (uint8_t *)malloc(sieve.candidate_capacity * sizeof(*is_prime));
    if (!is_prime) {
        if (row_select) crt_row_select_fail(worker_id, "host candidate allocation failed");
        sieve_core_free(&sieve);
        mpz_clears(base, nadd0, candidate, p1, p2, nadd_full, window_base,
                   nadd0_row, rowP, rowLimit, rowCount, NULL);
        euler_context_clear(&euler_context);
        return NULL;
    }

#ifdef WITH_CUDA
    struct gpu_adapter *gpu = NULL;
    int gpu_limbs = 0;
    uint64_t *gpu_base_limbs = NULL;
    uint64_t *gpu_packed = NULL;
    struct gpu_sieve_ctx *gpu_sieve = NULL;
    size_t gpu_sieve_split_index = 0;
    int gpu_sieve_enabled = 0;
    int gpu_sieve_failure_reported = 0;
    int gpu_width_failure_reported = 0;
    uint64_t *gpu_host_bitmap = NULL;
    if (atomic_load_explicit(&g_gpu_fermat_enabled, memory_order_acquire)) {
        uint32_t candidate_bits =
            gpu_adapter_crt_candidate_bits(rt->shift, rt->primorial,
                                           max_interval);
        /* Bound the alignment, row stride and whole window before sizing
           staging. Keep the full batch capacity for accumulated flights. */
        gpu = gpu_adapter_init_limbs((int)config->gpu_device,
                                     GPU_ADAPTER_MAX_BATCH,
                                     gpu_fermat_limbs_for_bits(candidate_bits));
        if (gpu) {
            gpu_adapter_set_candidate_bits(gpu, candidate_bits);
            gpu_limbs = gpu_adapter_get_limbs(gpu);
            gpu_base_limbs = (uint64_t *)calloc((size_t)gpu_limbs,
                                                sizeof(uint64_t));
            if (gpu_limbs > 0 && gpu_base_limbs &&
                (size_t)sieve.candidate_capacity <=
                    SIZE_MAX / ((size_t)gpu_limbs * sizeof(uint64_t))) {
                gpu_packed = (uint64_t *)malloc((size_t)sieve.candidate_capacity *
                                                (size_t)gpu_limbs *
                                                sizeof(uint64_t));
            }
            if (!gpu_base_limbs || !gpu_packed) {
                gpu_adapter_free(gpu);
                gpu = NULL;
                free(gpu_base_limbs);
                gpu_base_limbs = NULL;
                free(gpu_packed);
                gpu_packed = NULL;
                fprintf(stderr,
                        "[Worker %u] CRT GPU Fermat buffers failed; using CPU Euler filter\n",
                        worker_id);
            } else {
                fprintf(stderr,
                        "[Worker %u] CRT GPU Fermat enabled (device=%d, %d limbs, %u-bit candidates)\n",
                        worker_id, config->gpu_device, gpu_limbs,
                        256U + rt->shift);
            }
        } else {
            fprintf(stderr,
                    "[Worker %u] CRT GPU Fermat init failed for device %u; using CPU Euler filter\n",
                    worker_id, config->gpu_device);
        }
    }

    /* GPU bitmap sieve (residues computed on-device): CPU presieves primes
       < split_index, the GPU marks [split_index, sieve_limit) from the raw
       base.  Fail-closed: any CUDA error falls back to the CPU sieve.
       FUSED_GPU implies GPU_SIEVE and additionally needs the FULL prime table
       uploaded on-device (max_primes = small_primes_count). */
    const char *gpu_sieve_env = getenv("GPU_SIEVE");
    const char *fused_env = getenv("FUSED_GPU");
    if (gpu && (worker_env_enabled(gpu_sieve_env) || worker_env_enabled(fused_env))) {
        gpu_sieve_split_index = worker_gpu_sieve_split_index(&sieve);
        if (gpu_sieve_split_index < sieve.small_primes_count) {
            uint64_t max_odd_interval = (max_interval + 1U) >> 1;
            size_t gpu_sieve_max_primes = worker_env_enabled(fused_env)
                ? sieve.small_primes_count
                : sieve.small_primes_count - gpu_sieve_split_index;
            gpu_sieve = gpu_sieve_init((int)config->gpu_device,
                                       gpu_sieve_max_primes,
                                       max_odd_interval);
            if (gpu_sieve) {
                uint64_t max_odd_words = (max_odd_interval + 63U) >> 6;
                gpu_host_bitmap = (uint64_t *)calloc(max_odd_words,
                                                     sizeof(uint64_t));
                if (gpu_host_bitmap) {
                    gpu_sieve_enabled = 1;
                    fprintf(stderr,
                            "[Worker %u] CRT GPU bitmap sieve enabled (split_index=%zu, gpu_primes=%zu, device=%s)\n",
                            worker_id, gpu_sieve_split_index,
                            sieve.small_primes_count - gpu_sieve_split_index,
                            gpu_sieve_device_name(gpu_sieve));
                } else {
                    gpu_sieve_destroy(gpu_sieve);
                    gpu_sieve = NULL;
                    fprintf(stderr,
                            "[Worker %u] CRT GPU bitmap sieve alloc failed; using CPU-only sieve\n",
                            worker_id);
                }
            }
        }
    }

    /* Fused GPU pipeline (async double-buffered): device-resident sieve +
       extract + MR with two windows in flight. */
    int fused_enabled = 0;
    uint64_t fused_seq = 0;
    struct gpu_fermat_ctx *fused_fermat = NULL;
    uint64_t *fused_slot_offsets = NULL;
    uint64_t *fused_sorted_offsets = NULL;
    /* Heap, not stack: at MINING_JUMP2_BATCH_MAX = 4096 this is ~1.8 MB of
       per-flight state (2 windows x 4096 windows x 2 mpz_t + limbs), which is
       too much to put on a worker thread's stack. */
    struct fused_flight *fused_fl =
        (struct fused_flight *)calloc(2, sizeof(*fused_fl));
    uint8_t *fused_is_prime[2] = { NULL, NULL };
    uint64_t *fused_offsets[2] = { NULL, NULL };
    if (!fused_fl) {
        if (row_select) crt_row_select_fail(worker_id, "flight allocation failed");
        fprintf(stderr, "[Worker %u] fused flight state alloc failed\n",
                worker_id);
        return NULL;
    }
    for (int f = 0; f < 2; f++) {
        for (int w = 0; w < MINING_JUMP2_BATCH_MAX; w++) {
            mpz_init(fused_fl[f].wins[w].window_base);
            mpz_init(fused_fl[f].wins[w].nadd0);
        }
    }
    struct fused_pending_state fused_pending;
    memset(&fused_pending, 0, sizeof(fused_pending));
    int fused_pair_enabled =
        worker_env_enabled(getenv("GPU_SIEVE_PAIR"));
    int fused_mr_batch = 8;
    {
        const char *mrb = getenv("GPU_MR_BATCH");
        if (mrb && *mrb) {
            long v = strtol(mrb, NULL, 10);
            if (v >= 1 && v <= FUSED_MR_BATCH_MAX) fused_mr_batch = (int)v;
        }
    }
    /* MINING_JUMP2: no-test chain (Horizon M19-style certificates).  Each
       worker owns its gpu_adapter + gpu_fermat context (no singleton), so
       the jump2 gather staging buffers are per-worker and N workers can
       chain concurrently; with the round-robin device assignment
       (farm->workers[i].gpu_device = i % gpu_count) N workers map to N
       GPUs.  Class modes (HALF_CLASS/QUARTER_CLASS) are supported: the
       chain walks the class-filtered survivor list and the reported visible
       pairs are identical to the full scan's (every skipped interior pair
       has span < thr and can never qualify; a qualifying consecutive pair
       is found by the FIND_END phase).

       DEFAULT ON (2026-09-15): measured +70-76% windows/s with 5.2x fewer
       expensive MR tests per window (620.7 -> 120.3 at both shift512 and
       shift507, fused chain, RTX 3070, order swapped).  MINING_JUMP2=0
       restores the full scan.  Still inert without FUSED_GPU=1. */
    const char *mj2_env = getenv("MINING_JUMP2");
    int mining_jump2 = (mj2_env && mj2_env[0] == '0') ? 0 : 1;
    /* Default 512 (was 128 until 2026-09-18; 128 was raised from 64 on
       2026-09-17).  Measured on the quiet dev GPU, 1 thread, fused chain,
       chunk 32, 45 s runs: shift512 5264 (K=128) -> 6113 (K=256) -> 6725
       win/s (K=512); shift1017 1498 -> 1788 -> 2014 win/s.  Re-measured
       2026-09-19 at the current chunk 12, shift507 p74_lex_m30, 2 workers,
       100 s arms: 7053 (K=128) -> 9773 (K=256) -> 11192 win/s (K=512) at an
       UNCHANGED 79.6 MR tests/window -- K grows the MR batch at no extra MR
       cost, and batch fullness (not the per-round latency) is what feeds the
       GPU: 1 worker at K=1024 (8434) beats 2 workers at K=128 (7053).  Each
       step is parity-verified with the sliced verifier (K=256: 214/67
       flights; K=512: 123 flights at shift512; all bad_windows=0
       bad_pairs=0).
       VRAM: the sieve sizes its candidate buffers as 2 x odd_interval_size x K
       x limbs x 8 B, so the flight batch costs device memory linearly --
       shift512 K=512 ~1.6 GB, shift1017 K=512 ~4.6 GB (measured 5.6/8 GB used
       with the adapter), shift509 K=512 with 2 workers 4.9 GB.  K=1024 with 2
       workers therefore fails cudaMalloc even at shift507 on an 8 GB card and
       the worker fails closed to the CPU sieve (~19 win/s), which is why the
       cap below is only raised for 12 GB cards; lower MINING_JUMP2_BATCH
       (256 -> ~2.3 GB at shift1017) on cards without that much free memory.
       An oversize K is never a correctness risk, only a throughput one.

       DEFAULT 2048 since 2026-09-21 (was 512): with the candidate buffers
       right-sized to the measured survivor density (GPU_EXTRACT_CAND_CAP)
       K=2048 measured **+7.9%** over K=512 (12,398 vs 11,490 win/s, ABBA,
       shift507 p74_lex_m30, 2 workers, chunk 12) and K=4096 is saturated
       (11,963/11,623).  The clamp below then sizes it down to the card. */
    int mining_jump2_batch = 2048;
    {
        const char *mb = getenv("MINING_JUMP2_BATCH");
        if (mb && *mb) {
            long v = strtol(mb, NULL, 10);
            if (v >= 1 && v <= MINING_JUMP2_BATCH_MAX)
                mining_jump2_batch = (int)v;
        }
    }
    int mining_jump2_chunk = MINING_JUMP2_CHUNK_DEFAULT;
    {
        const char *mc = getenv("MINING_JUMP2_CHUNK");
        if (mc && *mc) {
            long v = strtol(mc, NULL, 10);
            if (v >= 8 && v <= 512) mining_jump2_chunk = (int)v;
        }
    }
    {
        const char *mw = getenv("MINING_JUMP2_WAVE");
        if (mw && *mw) {
            long v = strtol(mw, NULL, 10);
            if (v >= 0 && v <= 512) g_mj2_wave = (int)v;
        }
    }
    int mining_jump2_verify = worker_env_enabled(getenv("MINING_JUMP2_VERIFY"));
    int chain_on = 0;
    int chain_fail_reported = 0;
    int flight_batch = fused_mr_batch;
    struct mining_chain_state *chain_cs = NULL;
    if (gpu && gpu_sieve && worker_env_enabled(fused_env)) {
        fused_fermat = gpu_adapter_get_fermat_ctx(gpu);
        if (fused_fermat) {
            /* Per-window capacity for the HOST candidate arrays: the same
               survivor-density rule the device buffers use.  They used to be
               sized `candidate_capacity x K` = one entry per ADDER per window,
               ~36x more than the ~1,000 survivors a window actually has at
               shift507 (1.3 GB/worker at K=2048 where ~40 MB is needed).  The
               sieve's capacity is pinned to this allocation below, so host and
               device cannot disagree: an extraction that does not fit fails
               closed instead of overrunning the host array. */
            uint64_t fused_host_per_win = gpu_sieve_cand_cap_estimate(
                ((uint64_t)max_interval + 1U) >> 1);
            /* Size K to the CARD, not to a constant.  The candidate buffers
               dominate VRAM and their need is known exactly before the first
               allocation: 2 x cap x K x limbs x 8 B (AoS ping-pong) +
               cap x K x 8 B (offsets), with cap from the same density rule
               the sieve will apply.  An oversize K is not a correctness risk
               but a throughput one (cudaMalloc fails and the worker falls
               closed to the CPU sieve, ~600x slower), so halve until it fits
               and say so instead of letting the default break on a smaller
               card or a higher shift. */
            if (mining_jump2 && gpu_limbs > 0) {
                uint64_t mj2_oi = ((uint64_t)max_interval + 1U) >> 1;
                uint64_t cap_est = gpu_sieve_cand_cap_estimate(mj2_oi);
                /* GPU_EXTRACT_CAND_CAP pins the sieve's initial per-window
                   capacity; size the flight from it too, or a deliberately
                   smaller cap would still be counted at the estimate here and
                   K halved back (same rule as the hunt's fit). */
                const char *cc_env = getenv("GPU_EXTRACT_CAND_CAP");
                int cap_pinned_by_env = 0;
                if (cc_env && cc_env[0]) {
                    long cv = strtol(cc_env, NULL, 10);
                    if (cv > 0 && (uint64_t)cv < cap_est) {
                        cap_est = (uint64_t)cv;
                        cap_pinned_by_env = 1;
                    }
                }
                uint64_t per_slot =
                    2U * (uint64_t)gpu_limbs * 8U + 8U;
                uint64_t per_k = cap_est * per_slot;
                size_t vfree = 0;
                size_t reserve = (size_t)256U << 20;
                if (per_k > 0 &&
                    gpu_sieve_mem_info(gpu_sieve, &vfree, NULL) == 0 &&
                    vfree > reserve) {
                    /* Each worker plans for its SHARE of the card: the big
                       allocations happen later (at the first extract), so
                       every peer sees the same free number at init and would
                       otherwise each plan for all of it.  Round-robin device
                       assignment (worker i -> device i % gpu_count) makes the
                       peer count ceil(nthreads / gpu_count). */
                    int ndev = gpu_adapter_device_count();
                    if (ndev < 1) ndev = 1;
                    uint32_t peers = (config->nthreads + (uint32_t)ndev - 1) /
                                     (uint32_t)ndev;
                    if (peers < 1) peers = 1;
                    size_t avail = (vfree - reserve) / (size_t)peers;
                    int fit = mining_jump2_batch;
                    uint64_t cap_traded = 0;
                    if ((uint64_t)fit > avail / per_k && !cap_pinned_by_env) {
                        /* Trade per-window candidate capacity for K before
                           halving K.  The estimate budgets an eighth of the
                           DESIGN window's odd slots, while the measured
                           survivor density is 917 per 19,433 odd slots at
                           shift 998 (28M sieve, merit 20) and 1,130 per
                           22,278 at live merit 23.3, and it is stable to
                           +-0.3 per window over 380k windows.  A floor of
                           odd_max/18 still holds ~1.2x the survivors a
                           design-merit window would produce and ~2x the live
                           one; it lets K=2048 fit the 4-worker share of an
                           8 GB card at shift 998 (where the full estimate
                           halves K to 512/1024, measured +30% for keeping K,
                           and K=4096 at 2 workers is +8.8%). */
                        uint64_t cap_floor = mj2_oi / 18U;
                        if (cap_floor < 1024U) cap_floor = 1024U;
                        uint64_t cap_fit =
                            avail / ((uint64_t)fit * per_slot);
                        if (cap_fit > cap_est) cap_fit = cap_est;
                        if (cap_fit >= cap_floor) cap_traded = cap_fit;
                    }
                    if (cap_traded) {
                        gpu_sieve_set_cand_cap(gpu_sieve, cap_traded);
                        fprintf(stderr,
                                "[Worker %u] MINING_JUMP2_BATCH kept at %d: "
                                "candidate capacity %llu -> %llu slots/window "
                                "(candidate buffers %.0f MiB, %.0f MiB free)\n",
                                worker_id, mining_jump2_batch,
                                (unsigned long long)cap_est,
                                (unsigned long long)cap_traded,
                                (double)(cap_traded * per_slot *
                                         (uint64_t)mining_jump2_batch) /
                                    (1024.0 * 1024.0),
                                (double)vfree / (1024.0 * 1024.0));
                    } else {
                        while (fit > 256 && (uint64_t)fit > avail / per_k)
                            fit /= 2;
                        if (fit != mining_jump2_batch) {
                            fprintf(stderr,
                                    "[Worker %u] MINING_JUMP2_BATCH %d -> %d "
                                    "(candidate buffers need %.0f MiB at K=%d "
                                    "but only %.0f MiB is free); free VRAM or "
                                    "use a card with more memory for the larger "
                                    "batch\n",
                                    worker_id, mining_jump2_batch, fit,
                                    (double)(per_k *
                                             (uint64_t)mining_jump2_batch) /
                                        (1024.0 * 1024.0),
                                    mining_jump2_batch,
                                    (double)vfree / (1024.0 * 1024.0));
                            mining_jump2_batch = fit;
                        }
                    }
                }
            }
            if (mining_jump2 &&
                gpu_fermat_gather_alloc(
                    fused_fermat, (uint32_t)mining_jump2_batch,
                    (uint32_t)mining_jump2_chunk, gpu_limbs) != 0) {
                fprintf(stderr,
                        "[Worker %u] MINING_JUMP2 disabled (gather alloc "
                        "failed)\n",
                        worker_id);
            } else if (mining_jump2) {
                chain_cs = (struct mining_chain_state *)
                    calloc(1, sizeof(struct mining_chain_state));
                if (!chain_cs) {
                    fprintf(stderr,
                            "[Worker %u] MINING_JUMP2 disabled (chain state "
                            "alloc failed)\n",
                            worker_id);
                } else {
                    chain_cs->flags_cap =
                        (size_t)fused_host_per_win *
                        (size_t)mining_jump2_batch;
                    chain_cs->flags =
                        (uint8_t *)malloc(chain_cs->flags_cap);
                    if (!chain_cs->flags) {
                        free(chain_cs);
                        chain_cs = NULL;
                        fprintf(stderr,
                                "[Worker %u] MINING_JUMP2 disabled (flags "
                                "alloc failed)\n",
                                worker_id);
                    } else {
                        chain_on = 1;
                        flight_batch = mining_jump2_batch;
                        fused_pair_enabled = 0;
                        /* The chain stops at the merit frontier by design
                           (only the prefix needed to certify every
                           qualifying gap is walked), so the pair set is not
                           the full consecutive-prime set.  Disable the
                           gap-dist health histogram like HALF_CLASS does:
                           it compares small-gap frequencies, which the
                           frontier cut would distort into a false alarm.
                           Single worker here, so the global switch is
                           race-free. */
                        gap_dist_set_enabled(0);
                    }
                }
            }
            size_t cap = (size_t)fused_host_per_win *
                         (size_t)flight_batch;
            gpu_sieve_set_cand_cap_limit(gpu_sieve, (uint64_t)cap);
            fused_slot_offsets = (uint64_t *)malloc(cap * sizeof(uint64_t));
            fused_sorted_offsets = (uint64_t *)malloc(cap * sizeof(uint64_t));
            fused_is_prime[0] = (uint8_t *)malloc(cap * sizeof(uint8_t));
            fused_is_prime[1] = (uint8_t *)malloc(cap * sizeof(uint8_t));
            if (fused_slot_offsets && fused_sorted_offsets &&
                fused_is_prime[0] && fused_is_prime[1]) {
                fused_offsets[0] = fused_slot_offsets;
                fused_offsets[1] = fused_sorted_offsets;
                fused_enabled = 1;
                gpu_sieve_set_extract_accum(gpu_sieve,
                                            (uint32_t)flight_batch);
                fprintf(stderr,
                        "[Worker %u] Fused GPU pipeline enabled (FUSED_GPU=1): "
                        "async double-buffered, ordered extraction%s%s%s\n",
                        worker_id,
                        flight_batch > 1 ? " (GPU_MR_BATCH: K-window MR accumulation)" : "",
                        fused_pair_enabled
                            ? " (GPU_SIEVE_PAIR=1: 2-window pair-batched mark)"
                            : "",
                        chain_on
                            ? " (MINING_JUMP2: no-test chain)"
                            : "");
                if (chain_on) {
                    fprintf(stderr,
                            "[Worker %u] MINING_JUMP2 no-test chain: "
                            "K=%d windows, chunk=%d, verify=%s\n",
                            worker_id, mining_jump2_batch,
                            mining_jump2_chunk,
                            mining_jump2_verify ? "on" : "off");
                }
            } else {
                fprintf(stderr,
                        "[Worker %u] Fused GPU pipeline disabled: host flight "
                        "arrays for K=%d windows need %.0f MiB (candidate "
                        "capacity %llu x K); lower MINING_JUMP2_BATCH or free "
                        "RAM.  Falling back to the non-fused path (much "
                        "slower)\n",
                        worker_id, flight_batch,
                        (double)(cap * (sizeof(uint64_t) * 2 + 2)) /
                            (1024.0 * 1024.0),
                        (unsigned long long)sieve.candidate_capacity);
                free(fused_slot_offsets);
                free(fused_sorted_offsets);
                free(fused_is_prime[0]);
                free(fused_is_prime[1]);
                fused_slot_offsets = NULL;
                fused_sorted_offsets = NULL;
                fused_is_prime[0] = NULL;
                fused_is_prime[1] = NULL;
                fprintf(stderr,
                        "[Worker %u] Fused GPU pipeline alloc failed; using hybrid path\n",
                        worker_id);
            }
        }
    }
#endif

    uint32_t nthreads = config->nthreads > 0 ? config->nthreads : 1;

    /* CRT row-walk (Horizon-style): one header nonce yields many aligned
       bases base + m·P — the CRT template is P-periodic, so the per-window
       SHA256 + CRT-alignment cost is amortized over a batch of rows.
       CRT_ROWS_BATCH (default 64, 0 = off) caps rows per nonce; the
       remaining nonce space bounds them too. */
    uint64_t crt_rows_batch = 64;
    {
        const char *rb = getenv("CRT_ROWS_BATCH");
        if (rb && *rb) {
            long v = strtol(rb, NULL, 10);
            if (v >= 0 && v <= 1024) crt_rows_batch = (uint64_t)v;
        }
    }
    mpz_set(rowP, rt->primorial);

#ifdef WITH_CUDA
    /* Row stride P exported once: it is fixed for the whole CRT run. */
    int rowP_limbs_valid = 0;
    uint64_t rowP_limbs[GPU_NLIMBS];
    memset(rowP_limbs, 0, sizeof(rowP_limbs));
    {
        if (mpz_sgn(rowP) > 0 &&
            mpz_sizeinbase(rowP, 2) <= (size_t)gpu_limbs * 64U) {
            size_t step_exported = 0;
            mpz_export(rowP_limbs, &step_exported, -1, sizeof(uint64_t), 0, 0,
                       rowP);
            rowP_limbs_valid = step_exported > 0;
        } else if (gpu) {
            fprintf(stderr, "[Worker %u] CRT row stride exceeds the "
                    "%d-limb GPU width; disabling row-batch marking\n",
                    worker_id, gpu_limbs);
        }
    }

    /* WS-B: cache step_mod_p = P mod p ONCE per run (P is the fixed row
       stride), so every later row batch only reduces the base limbs.  The
       rows path falls back to the old double reduction automatically when
       the cache is absent or a different step is passed; a failure here is
       non-fatal and only loses the savings. */
    if (gpu_sieve && rowP_limbs_valid &&
        !gpu_sieve_set_residue_step(gpu_sieve, rowP_limbs, gpu_limbs,
                                    sieve.small_primes, sieve.inv_p,
                                    sieve.small_primes_count)) {
        if (row_select) crt_row_select_fail(worker_id, "full-sieve step cache failed");
        fprintf(stderr,
                "[worker %u] row step cache disabled "
                "(gpu_sieve_set_residue_step failed)\n",
                (unsigned)worker_id);
    }

    struct gpu_sieve_ctx *row_early = NULL;
    uint64_t *row_bitmaps = NULL;
    uint32_t *row_prefix = NULL;
    double *row_powers = NULL;
    size_t row_early_count = 0;
    size_t row_max_words = 0;
    size_t row_max_odd = 0;
    double row_rate = 0.0;
    uint64_t row_group_counter = 0;
    if (row_select) {
        if (!gpu || !gpu_sieve || !fused_enabled || !fused_fermat ||
            !chain_on || !rowP_limbs_valid || mpz_odd_p(rowP) ||
            !gpu_fermat_cgbn_supports_limbs(gpu_limbs))
            crt_row_select_fail(worker_id, "CUDA/CGBN fused chain unavailable");
        while (row_early_count < sieve.small_primes_count &&
               sieve.small_primes[row_early_count] <= 10000U)
            row_early_count++;
        if (row_early_count == 0 || row_early_count >= sieve.small_primes_count)
            crt_row_select_fail(worker_id, "invalid early/full prime tables");

        double survival = 1.0;
        for (size_t i = 0; i < row_early_count; i++)
            survival *= 1.0 - 1.0 / (double)sieve.small_primes[i];
        row_rate = 1.0 / (logbase * survival);
        row_max_odd = (size_t)((max_interval + 1U) >> 1);
        row_max_words = (row_max_odd + 63U) >> 6;
        if (row_max_odd == 0 || row_max_odd > UINT32_MAX ||
            row_max_words > SIZE_MAX / (64U * sizeof(uint64_t)) ||
            row_max_odd >= SIZE_MAX / sizeof(double))
            crt_row_select_fail(worker_id, "row geometry exceeds scoring capacity");
        row_bitmaps = (uint64_t *)malloc(64U * row_max_words * sizeof(uint64_t));
        row_prefix = (uint32_t *)malloc((row_max_words + 1U) * sizeof(uint32_t));
        row_powers = (double *)malloc((row_max_odd + 1U) * sizeof(double));
        row_early = gpu_sieve_init((int)config->gpu_device, row_early_count,
                                   (uint64_t)row_max_odd);
        if (!row_bitmaps || !row_prefix || !row_powers || !row_early ||
            !crt_row_score_prepare(row_powers, row_max_odd + 1U, row_rate) ||
            !gpu_sieve_set_residue_step(row_early, rowP_limbs, gpu_limbs,
                                        sieve.small_primes, sieve.inv_p,
                                        row_early_count))
            crt_row_select_fail(worker_id, "early sieve or score initialization failed");
        fprintf(stderr,
                "[Worker %u] CRT_ROW_SELECT=%s early_primes=%zu conditional_rate=%.12g\n",
                worker_id, row_select == 1 ? "observe" : "select",
                row_early_count, row_rate);
    }
#endif

    while (!g_stop_requested) {
        uint64_t generation;
        uint32_t height;
        double merit_threshold;
        uint8_t hdr80[80];
        uint32_t pass_nonce;
        if (!worker_snapshot_crt_work(config, &generation, &height,
                                      &merit_threshold, hdr80, &pass_nonce)) {
            worker_wait_for_work();
            continue;
        }

        /* Strided nonce space (the cpugapminer CRT model): this worker hashes
           pass_nonce+1+worker_id, then advances by nthreads each step. Every
           nonce is an independent header — its own h256, its own CRT
           alignment, its own scan window — so N workers scan N headers in
           parallel with no shared state and no contention. */
        uint32_t nonce = pass_nonce + 1U + worker_id;

        for (;;) {
            if (g_stop_requested) {
#ifdef WITH_CUDA
                fused_pending_clear(&fused_pending);
                if (fused_enabled && fused_fermat && gpu_sieve) {
                    uint64_t b0 = fused_seq / (uint64_t)flight_batch;
                    if (!crt_fused_drain_partial(
                            gpu_sieve, fused_fermat, worker_id, rt,
                            &fused_fl[b0 & 1ULL], chain_on, chain_cs,
                            mining_jump2_chunk,
                            fused_offsets[b0 & 1ULL],
                            fused_is_prime[b0 & 1ULL], p1, p2, nadd_full) &&
                        !gpu_sieve_failure_reported) {
                        gpu_sieve_failure_reported = 1;
                        gpu_sieve_enabled = 0;
                        fused_enabled = 0;
                        chain_on = 0;
                        fprintf(stderr,
                                "[Worker %u] CRT fused GPU pipeline failed; falling back to CPU sieve\n",
                                worker_id);
                    }
                }
#endif
                break;
            }
            if (atomic_load_explicit(config->work_generation,
                                     memory_order_acquire) != generation) {
#ifdef WITH_CUDA
                fused_pending_clear(&fused_pending);
                if (fused_enabled && fused_fermat && gpu_sieve) {
                    uint64_t b0 = fused_seq / (uint64_t)flight_batch;
                    if (!crt_fused_drain_partial(
                            gpu_sieve, fused_fermat, worker_id, rt,
                            &fused_fl[b0 & 1ULL], chain_on, chain_cs,
                            mining_jump2_chunk,
                            fused_offsets[b0 & 1ULL],
                            fused_is_prime[b0 & 1ULL], p1, p2, nadd_full) &&
                        !gpu_sieve_failure_reported) {
                        gpu_sieve_failure_reported = 1;
                        gpu_sieve_enabled = 0;
                        fused_enabled = 0;
                        chain_on = 0;
                        fprintf(stderr,
                                "[Worker %u] CRT fused GPU pipeline failed; falling back to CPU sieve\n",
                                worker_id);
                    }
                    /* Align to the next batch boundary so the new header's
                       first window starts a fresh flight. */
                    fused_seq = ((fused_seq + (uint64_t)flight_batch - 1U) /
                                 (uint64_t)flight_batch) *
                                (uint64_t)flight_batch;
                }
#endif
                break;   /* new block: re-snapshot */
            }

            uint8_t h256[32];
            if (gapcoin_gbt_hash_nonce(hdr80, nonce, h256) == 0) {
                /* Scan window = 2 * needed_gap at the live (mining) merit,
                   or owned_rel + needed_gap in the yield-trimmed geometry. */
                uint64_t needed_gap = (uint64_t)ceil(merit_threshold * logbase);
                if (needed_gap < 2) needed_gap = 2;
                uint64_t owned_rel = needed_gap;
                uint64_t scan_window;
                if (crt_owned_override) {
                    owned_rel = crt_owned_override;
                    scan_window = owned_rel + needed_gap;
                    if (scan_window > rt->window) {
                        scan_window = rt->window;
                        owned_rel = scan_window > needed_gap
                                        ? scan_window - needed_gap : 0;
                    }
                } else {
                    scan_window = 2 * needed_gap;
                    if (scan_window > rt->window) scan_window = rt->window;
                }
                if (scan_window < 2) scan_window = 2;

                /* Solve the CRT alignment for this header. */
                if (crt_runtime_align(nadd0, h256, rt->shift, rt) == 0) {
                    /* Row-walk: how many translates fit in the nonce space? */
                    uint64_t rows = 1;
                    if (crt_rows_batch > 1) {
                        mpz_set_ui(rowLimit, 1);
                        mpz_mul_2exp(rowLimit, rowLimit, rt->shift);
                        mpz_sub(rowLimit, rowLimit, nadd0);
                        mpz_fdiv_q(rowCount, rowLimit, rowP);
                        rows = mpz_fits_ulong_p(rowCount)
                                   ? mpz_get_ui(rowCount)
                                   : 0;
                        if (rows > crt_rows_batch) rows = crt_rows_batch;
                        if (rows < 1) rows = 1;
                    }
#ifdef WITH_CUDA
                    int row_batch_marked = 0;
                    uint64_t row_selected = UINT64_MAX;
                    uint64_t row_group = 0;
#endif
                    if (row_select && rows != 64)
                        crt_row_select_fail(worker_id, "aligned header has fewer than 64 rows");
                    for (uint64_t row_m = 0; row_m < rows; row_m++) {
#ifdef WITH_CUDA
                        if (row_select == 2 && row_m > 0 &&
                            !(row_selected & (1ULL << row_m)))
                            continue;
#endif
                        mpz_set(nadd0_row, nadd0);
                        if (row_m)
                            mpz_addmul_ui(nadd0_row, rowP, row_m);
                    /* base = (h256 << shift) + nadd0 - adj (even-aligned). */
                    worker_set_base(base, h256, rt->shift, 0);
                    mpz_add(base, base, nadd0_row);
                    if (rt->adj) mpz_sub_ui(base, base, rt->adj);

                    /* Sieve [base - back_limit, base + scan_window) so the
                       preceding prime lands inside the window and gap
                       detection sees it. */
                    mpz_sub_ui(window_base, base, (uint64_t)back_limit);
                    uint32_t base_mod60 =
                        half_class ? (uint32_t)mpz_fdiv_ui(window_base, 60)
                                   : 0U;
                    uint64_t interval = back_limit + scan_window;
                    sieve.interval_size = interval;
                    sieve.bitmap_words = (interval + 63U) / 64U;

                    uint64_t *candidate_offsets = NULL;
                    uint32_t candidate_count = 0;
                    int sieve_ok = 0;
                    int fused_async = 0;

#ifdef WITH_CUDA
                    int gpu_window_fits = gpu && gpu_limbs > 0 &&
                        gpu_adapter_window_fits(window_base, interval,
                                                gpu_limbs);
                    if (row_select && !gpu_window_fits)
                        crt_row_select_fail(worker_id, "CRT window does not fit GPU width");
                    if (gpu && !gpu_window_fits) {
                        fused_pending_clear(&fused_pending);
                        if (!gpu_width_failure_reported) {
                            fprintf(stderr,
                                    "[Worker %u] CRT window is negative or "
                                    "exceeds the %d-limb GPU width; using CPU "
                                    "for affected windows\n",
                                    worker_id, gpu_limbs);
                            gpu_width_failure_reported = 1;
                        }
                    }
                    if (gpu_window_fits && fused_enabled &&
                        fused_fermat && gpu_base_limbs) {
                        /* Async fused pipeline with K-window MR batch
                           accumulation: collect the flight from two batches
                           ago, then mark + extract the head of THIS window
                           into the batch's accumulation buffer; submit ONE
                           MR per K windows. */
                        uint64_t w_idx = fused_seq;
                        uint64_t batch = w_idx / (uint64_t)flight_batch;
                        int w_in = (int)(w_idx % (uint64_t)flight_batch);
                        int slot = (int)(batch & 1ULL);
                        struct fused_flight *fl = &fused_fl[slot];
                        int f = (int)(w_idx & 1ULL);   /* bitmap parity */

                        if (w_in == 0 && fl->active) {
                            if (!crt_fused_collect_batch(
                                    gpu_sieve, fused_fermat, worker_id, rt,
                                    fl, fused_offsets[slot],
                                    fused_is_prime[slot],
                                    p1, p2, nadd_full,
                                    sieve.small_primes, sieve.inv_p,
                                    sieve.small_primes_count) &&
                                !gpu_sieve_failure_reported) {
                                gpu_sieve_failure_reported = 1;
                                gpu_sieve_enabled = 0;
                                fused_enabled = 0;
                                fprintf(stderr,
                                        "[Worker %u] CRT fused GPU pipeline failed; falling back to CPU sieve\n",
                                        worker_id);
                            }
                            fl->active = 0;
                            fl->n_windows = 0;
                            fl->total_count = 0;
                        }

                        if (fused_enabled) {
                            size_t exported = 0;
                            memset(gpu_base_limbs, 0,
                                   (size_t)gpu_limbs * sizeof(uint64_t));
                            mpz_export(gpu_base_limbs, &exported, -1,
                                       sizeof(uint64_t), 0, 0, window_base);
                            uint64_t head_end_v =
                                back_limit + rt->gap_target;
                            /* QUARTER_CLASS: visible primes are ~2x rarer,
                               so the closing range [need_off, head_end) must
                               be ~2.5 visible spacings longer or the tail
                               re-mark would run on ~1/3 of windows. */
                            if (quarter_mode) {
                                head_end_v += (uint64_t)(12.0 * logbase);
                            }
                            uint64_t need_off_v =
                                back_limit + owned_rel;
                            int split_v = chain_on ? 0 :
                                (need_off_v < head_end_v) &&
                                (head_end_v - need_off_v >=
                                 (uint64_t)(2.0 * logbase));
                            uint64_t first_odd_offset =
                                (gpu_base_limbs[0] & 1ULL) ? 0U : 1U;
                            uint64_t odd_interval_size =
                                (interval > first_odd_offset)
                                    ? (interval - first_odd_offset + 1U) >> 1
                                    : 0;

                            /* Pair-batched mark (launches halved): when the
                               previous window is held, re-mark it together
                               with THIS window in one kernel — each into its
                               own ping-pong bitmap.  Re-marking the previous
                               window is content-identical to its first mark
                               (same base, same primes), so the smart-scan
                               tail extract at its collect still reads an
                               intact bitmap.  Submission cadence stays
                               per-window and unchanged: extract + MR submit
                               for THIS window only, right after its mark. */
                            STAGE_T0(mark);
                            int mark_ok = 0;
                            int row_mode = (rows > 1) && rowP_limbs_valid;
                            if (exported <= (size_t)gpu_limbs &&
                                odd_interval_size > 0) {
                                if (row_mode) {
                                    /* Row-batch mark: residues for base + P
                                       once, then mark all rows.  row_m == 0
                                       runs the batch mark; later rows are
                                       already marked (bitmaps stay valid
                                       until the NEXT nonce's batch). */
                                    fused_pending_clear(&fused_pending);
                                    if (row_m == 0) {
                                        if (row_select) {
                                            uint64_t screen_t0 = worker_stage_now_us();
                                            size_t words = (size_t)((odd_interval_size + 63U) >> 6);
                                            double scores[64];
                                            if (words > row_max_words ||
                                                odd_interval_size > row_max_odd ||
                                                !gpu_sieve_mark_rows_from_base(
                                                    row_early, odd_interval_size,
                                                    first_odd_offset, gpu_base_limbs,
                                                    rowP_limbs, gpu_limbs, 64,
                                                    sieve.small_primes, sieve.inv_p,
                                                    row_early_count) ||
                                                !gpu_sieve_copy_row_bitmaps(
                                                    row_early, 64, odd_interval_size,
                                                    row_bitmaps, 64U * row_max_words))
                                                crt_row_select_fail(worker_id, "early GPU sieve/readback failed");
                                            for (uint32_t r = 0; r < 64; r++) {
                                                if (!crt_row_score_bitmap(
                                                        row_bitmaps + (size_t)r * words,
                                                        odd_interval_size, first_odd_offset,
                                                        needed_gap, back_limit + needed_gap,
                                                        row_rate, row_powers, row_max_odd + 1U,
                                                        row_prefix, row_max_words + 1U,
                                                        &scores[r]))
                                                    crt_row_select_fail(worker_id, "row scoring failed");
                                            }
                                            if (!crt_row_select_best(scores, 64, 32, &row_selected))
                                                crt_row_select_fail(worker_id, "row ranking failed");
                                            row_group = ++row_group_counter;
                                            atomic_fetch_add(
                                                &g_worker_stats[worker_id].row_screen_groups, 1);
                                            atomic_fetch_add(
                                                &g_worker_stats[worker_id].row_screen_us,
                                                worker_stage_now_us() - screen_t0);
                                        }
                                        if (row_select == 2) {
                                            mark_ok = gpu_sieve_mark_selected_rows_from_base(
                                                gpu_sieve, row_early, odd_interval_size,
                                                first_odd_offset, gpu_base_limbs,
                                                rowP_limbs, gpu_limbs, (uint32_t)rows,
                                                sieve.small_primes, sieve.inv_p,
                                                sieve.small_primes_count, row_early_count,
                                                row_selected);
                                        } else {
                                            mark_ok = gpu_sieve_mark_rows_from_base(
                                                gpu_sieve,
                                                odd_interval_size,
                                                first_odd_offset,
                                                gpu_base_limbs,
                                                rowP_limbs,
                                                gpu_limbs,
                                                (uint32_t)rows,
                                                sieve.small_primes,
                                                sieve.inv_p,
                                                sieve.small_primes_count);
                                        }
                                        row_batch_marked = mark_ok;
                                        if (mark_ok) {
                                            atomic_fetch_add(
                                                &g_worker_stats[worker_id].gpu_sieve_calls, 1);
                                            atomic_fetch_add(
                                                &g_worker_stats[worker_id].gpu_sieve_windows,
                                                row_select == 2 ? 32U : (uint64_t)rows);
                                        }
                                    } else {
                                        mark_ok = row_batch_marked;
                                    }
                                } else if (fused_pending.valid && fused_pair_enabled) {
                                    uint64_t pair_limbs[2][GPU_NLIMBS];
                                    const uint64_t *p0, *p1;
                                    if (fused_pending.parity == 0) {
                                        p0 = fused_pending.base_limbs;
                                        p1 = gpu_base_limbs;
                                    } else {
                                        p0 = gpu_base_limbs;
                                        p1 = fused_pending.base_limbs;
                                    }
                                    memcpy(pair_limbs[0], p0,
                                           (size_t)gpu_limbs * sizeof(uint64_t));
                                    memcpy(pair_limbs[1], p1,
                                           (size_t)gpu_limbs * sizeof(uint64_t));
                                    mark_ok = gpu_sieve_mark_batch_from_bases(
                                        gpu_sieve, odd_interval_size,
                                        &pair_limbs[0][0], gpu_limbs,
                                        sieve.small_primes, sieve.inv_p,
                                        sieve.small_primes_count);
                                    if (mark_ok) {
                                        atomic_fetch_add(
                                            &g_worker_stats[worker_id].gpu_sieve_calls, 1);
                                        atomic_fetch_add(
                                            &g_worker_stats[worker_id].gpu_sieve_windows, 2);
                                    }
                                } else {
                                    mark_ok = gpu_sieve_mark_from_base(
                                        gpu_sieve, odd_interval_size,
                                        first_odd_offset, gpu_base_limbs,
                                        gpu_limbs, f,
                                        sieve.small_primes, sieve.inv_p,
                                        sieve.small_primes_count, NULL, 0);
                                    if (mark_ok) {
                                        atomic_fetch_add(
                                            &g_worker_stats[worker_id].gpu_sieve_calls, 1);
                                        atomic_fetch_add(
                                            &g_worker_stats[worker_id].gpu_sieve_windows, 1);
                                    }
                                }
                            }
                            STAGE_ADD(mark, worker_id);
                            if (row_select && !mark_ok)
                                crt_row_select_fail(worker_id, "GPU row mark failed");
                            if (row_select == 2 &&
                                !(row_selected & (1ULL << row_m)))
                                continue;

                            uint32_t head_count = 0;
                            if (mark_ok) {
                                if (w_in == 0) {
                                    fl->height = height;
                                    fl->generation = generation;
                                    fl->merit_threshold = merit_threshold;
                                    fl->needed_gap = needed_gap;
                                    fl->owned_rel = owned_rel;
                                    fl->back_limit = back_limit;
                                    fl->head_end = head_end_v;
                                    fl->need_off = need_off_v;
                                    fl->interval = interval;
                                    fl->half_class = half_class;
                                    fl->limbs = gpu_limbs;
                                    fl->buf = slot;
                                    fl->slot = slot;
                                    fl->base_window = w_idx;
                                    fl->n_windows = 0;
                                    fl->total_count = 0;
                                    fl->row_mode = row_mode;
                                    memcpy(fl->step_limbs, rowP_limbs,
                                           sizeof(fl->step_limbs));
                                }
                            }
                            STAGE_T0(extract);
                            if (mark_ok &&
                                crt_fused_append_window(
                                    gpu_sieve, f,
                                    row_mode
                                        ? gpu_sieve_row_bitmap(
                                              gpu_sieve, (uint32_t)row_m)
                                        : NULL,
                                    slot,
                                    split_v, gpu_base_limbs, gpu_limbs,
                                    interval, head_end_v,
                                    fused_offsets[slot] + fl->total_count,
                                    &head_count,
                                    half_class, base_mod60, back_limit,
                                    fl->total_count)) {
                                STAGE_ADD(extract, worker_id);
                                /* Publish the CUDA-event kernel accounting of
                                   the sieve stages (no-op unless the sieve was
                                   initialised with GPU_SIEVE_TIMING=1). */
                                atomic_store(
                                    &g_worker_stats[worker_id].sieve_mark_us,
                                    gpu_sieve_accounted_mark_us(gpu_sieve));
                                atomic_store(
                                    &g_worker_stats[worker_id].sieve_extract_us,
                                    gpu_sieve_accounted_extract_us(gpu_sieve));
                                atomic_store(
                                    &g_worker_stats[worker_id].sieve_resid_us,
                                    gpu_sieve_accounted_residues_us(gpu_sieve));
                                struct fused_flight_window *wv =
                                    &fl->wins[w_in];
                                wv->nonce = nonce;
                                wv->count = head_count;
                                wv->row_class = row_select
                                    ? !!(row_selected & (1ULL << row_m)) : -1;
                                wv->row_index = (uint32_t)row_m;
                                wv->row_group = row_group;
                                wv->split = split_v;
                                wv->base_mod60 = base_mod60;
                                memcpy(wv->base_limbs, gpu_base_limbs,
                                       (size_t)gpu_limbs * sizeof(uint64_t));
                                mpz_set(wv->window_base, window_base);
                                mpz_set(wv->nadd0, nadd0_row);
                                fl->total_count += head_count;
                                fl->n_windows++;
                                atomic_fetch_add(
                                    &g_worker_stats[worker_id].nonces_processed, 1);
                                sieve_ok = 1;
                                fused_async = 1;
                                fused_seq++;

                                if (chain_on) {
                                    /* No-test chain over the completed
                                       flight; a full scan of the same flight
                                       is the exact fallback. */
                                    if (w_in == flight_batch - 1) {
                                        STAGE_T0(chain);
                                        if (!crt_fused_chain_flight(
                                                gpu_sieve, fused_fermat,
                                                worker_id, rt, fl,
                                                fused_offsets[slot],
                                                fused_is_prime[slot],
                                                chain_cs, mining_jump2_chunk,
                                                p1, p2, nadd_full)) {
                                            if (row_select)
                                                crt_row_select_fail(worker_id, "GPU chain failed");
                                            if (!crt_fused_fullscan_flight(
                                                    gpu_sieve, fused_fermat,
                                                    worker_id, rt, fl,
                                                    fused_offsets[slot],
                                                    fused_is_prime[slot],
                                                    p1, p2, nadd_full)) {
                                                if (!gpu_sieve_failure_reported) {
                                                    gpu_sieve_failure_reported = 1;
                                                    gpu_sieve_enabled = 0;
                                                    fused_enabled = 0;
                                                    chain_on = 0;
                                                    fprintf(stderr,
                                                            "[Worker %u] CRT fused GPU pipeline failed; falling back to CPU sieve\n",
                                                            worker_id);
                                                }
                                            } else if (!chain_fail_reported) {
                                                chain_fail_reported = 1;
                                                fprintf(stderr,
                                                        "[Worker %u] MINING_JUMP2 chain failed once; full-scan fallback for this flight\n",
                                                        worker_id);
                                            }
                                        } else if (mining_jump2_verify) {
                                            crt_fused_chain_verify(
                                                gpu_sieve, fused_fermat,
                                                worker_id, rt, fl,
                                                fused_offsets[slot],
                                                fused_is_prime[slot],
                                                fused_is_prime[slot ^ 1]);
                                        }
                                        fl->n_windows = 0;
                                        fl->total_count = 0;
                                        STAGE_ADD(chain, worker_id);
                                    }
                                } else if (w_in == flight_batch - 1) {
                                    uint64_t *d_batch =
                                        gpu_sieve_candidate_buffer(gpu_sieve,
                                                                   slot);
                                    if (fl->total_count > 0 &&
                                        gpu_fermat_submit_device(
                                            fused_fermat, slot, d_batch,
                                            fl->total_count) < 0) {
                                        fl->n_windows = 0;
                                        fl->total_count = 0;
                                        if (!gpu_sieve_failure_reported) {
                                            gpu_sieve_failure_reported = 1;
                                            gpu_sieve_enabled = 0;
                                            fused_enabled = 0;
                                            fprintf(stderr,
                                                    "[Worker %u] CRT fused GPU pipeline failed; falling back to CPU sieve\n",
                                                    worker_id);
                                        }
                                    } else {
                                        fl->active = 1;
                                    }
                                    atomic_store(
                                        &g_worker_stats[worker_id].gpu_accounted_us,
                                        gpu_fermat_accounted_us(fused_fermat));
                                }

                                /* Hold this window for the next pair mark
                                   (mark only — it was already appended). */
                                if (fused_pair_enabled) {
                                    fused_pending.valid = 1;
                                    fused_pending.parity = f;
                                    fused_pending.interval = interval;
                                    memcpy(fused_pending.base_limbs,
                                           gpu_base_limbs,
                                           (size_t)gpu_limbs * sizeof(uint64_t));
                                } else {
                                    fused_pending_clear(&fused_pending);
                                }
                            } else if (row_select) {
                                crt_row_select_fail(worker_id, "GPU extraction failed");
                            } else if (!gpu_sieve_failure_reported) {
                                fused_pending_clear(&fused_pending);
                                gpu_sieve_failure_reported = 1;
                                gpu_sieve_enabled = 0;
                                fused_enabled = 0;
                                fprintf(stderr,
                                        "[Worker %u] CRT fused GPU pipeline failed; falling back to CPU sieve\n",
                                        worker_id);
                            } else {
                                fused_pending_clear(&fused_pending);
                            }
                        }
                    }

                    if (row_select && !sieve_ok)
                        crt_row_select_fail(worker_id, "fused GPU pipeline did not process row");
                    if (!sieve_ok && gpu_window_fits &&
                        gpu_sieve_enabled && gpu_sieve &&
                        gpu_base_limbs && gpu_host_bitmap) {
                        /* Export the window base limbs for the on-device
                           residue kernel. */
                        size_t exported = 0;
                        memset(gpu_base_limbs, 0,
                               (size_t)gpu_limbs * sizeof(uint64_t));
                        mpz_export(gpu_base_limbs, &exported, -1,
                                   sizeof(uint64_t), 0, 0, window_base);
                        if (exported <= (size_t)gpu_limbs) {
                            uint64_t first_odd_offset =
                                (gpu_base_limbs[0] & 1ULL) ? 0U : 1U;
                            if (interval > first_odd_offset) {
                                uint64_t odd_interval_size =
                                    (interval - first_odd_offset + 1U) >> 1;
                                uint64_t odd_words =
                                    (odd_interval_size + 63U) >> 6;
                                if (odd_words > 0 &&
                                    gpu_sieve_mark_from_base(
                                        gpu_sieve, odd_interval_size,
                                        first_odd_offset, gpu_base_limbs,
                                        gpu_limbs, 0,
                                        sieve.small_primes +
                                            gpu_sieve_split_index,
                                        sieve.inv_p + gpu_sieve_split_index,
                                        sieve.small_primes_count -
                                            gpu_sieve_split_index,
                                        gpu_host_bitmap, odd_words) &&
                                    sieve_core_prepare_base_mod_p_range(
                                        &sieve, window_base, 0,
                                        gpu_sieve_split_index)) {
                                    atomic_fetch_add(
                                        &g_worker_stats[worker_id].gpu_sieve_calls, 1);
                                    atomic_fetch_add(
                                        &g_worker_stats[worker_id].gpu_sieve_windows, 1);
                                    sieve_ok = sieve_core_run_from_cached_base_hybrid(
                                        &sieve, 0, gpu_host_bitmap, odd_words,
                                        gpu_sieve_split_index,
                                        &candidate_offsets, &candidate_count);
                                }
                            }
                        }
                        if (!sieve_ok && !gpu_sieve_failure_reported) {
                            gpu_sieve_failure_reported = 1;
                            gpu_sieve_enabled = 0;
                            fprintf(stderr,
                                    "[Worker %u] CRT GPU sieve failed; falling back to CPU sieve\n",
                                    worker_id);
                        }
                    }
#endif

                    if (!sieve_ok) {
                        sieve_ok = sieve_core_run(&sieve, window_base,
                                                  &candidate_offsets,
                                                  &candidate_count);
                    }

                    if (sieve_ok && half_class) {
                        /* Only the covered region is class-filtered; the
                           back-lookahead [0, back_limit) is scanned in all
                           classes, so its primes are already in the list
                           and the prefix chain is built from the scan
                           itself (zero extra verification cost). */
                        candidate_count = halfclass_filter_offsets_region(
                            base_mod60, candidate_offsets, candidate_count,
                            back_limit);
                    }

                    if (sieve_ok && !fused_async) {
                        atomic_fetch_add(&g_worker_stats[worker_id].nonces_processed, 1);

                        /* Smart-scan (adaptive): the covering protects
                           [1, gap_target), so the tail [gap_target,
                           2*needed_gap) is only needed when no closing prime
                           was found inside [needed_gap, gap_target).  Test the
                           head first; skip the tail when a closing prime
                           exists (the common case). */
                        uint64_t head_end = back_limit + rt->gap_target;
                        uint32_t head_count = 0;
                        while (head_count < candidate_count &&
                               candidate_offsets[head_count] < head_end) {
                            head_count++;
                        }

                        uint32_t tested_count = head_count;
                        uint64_t euler_pass_count = 0;
                        int gpu_tested = 0;
#ifdef WITH_CUDA
                        if (gpu_window_fits && gpu_packed &&
                            crt_gpu_batch_test(gpu, gpu_limbs, gpu_base_limbs,
                                               gpu_packed, window_base,
                                               candidate_offsets, head_count,
                                               is_prime) == 0) {
                            gpu_tested = 1;
                            for (uint32_t i = 0; i < head_count; i++) {
                                euler_pass_count += is_prime[i];
                            }
                        }
#else
                        (void)0;
#endif
                        if (!gpu_tested) {
                            struct worker_limb_cache limb_cache;
                            worker_limb_cache_reset(&limb_cache);
                            for (uint32_t i = 0; i < head_count; i++) {
                                is_prime[i] =
                                    (uint8_t)worker_limb_cache_euler(
                                        &limb_cache, &euler_context,
                                        candidate, window_base,
                                        candidate_offsets[i]);
                                euler_pass_count += is_prime[i];
                            }
                        }

                        /* A prime at >= needed_gap and < gap_target closes
                           every owned gap inside the covering, so the
                           uncovered tail can be skipped entirely. */
                        uint64_t need_off = back_limit + owned_rel;
                        int have_closing = 0;
                        for (uint32_t i = 0; i < head_count; i++) {
                            if (candidate_offsets[i] >= need_off && is_prime[i]) {
                                have_closing = 1;
                                break;
                            }
                        }

                        if (!have_closing && head_count < candidate_count) {
                            gpu_tested = 0;
#ifdef WITH_CUDA
                            uint32_t tail_count = candidate_count - head_count;
                            if (gpu_window_fits && gpu_packed &&
                                crt_gpu_batch_test(gpu, gpu_limbs,
                                                   gpu_base_limbs, gpu_packed,
                                                   window_base,
                                                   candidate_offsets + head_count,
                                                   tail_count,
                                                   is_prime + head_count) == 0) {
                                gpu_tested = 1;
                                for (uint32_t i = 0; i < tail_count; i++) {
                                    euler_pass_count += is_prime[head_count + i];
                                }
                            }
#endif
                            if (!gpu_tested) {
                                /* Offsets continue ascending past head_count;
                                   reuse one cache reset at the tail start. */
                                struct worker_limb_cache limb_cache;
                                worker_limb_cache_reset(&limb_cache);
                                for (uint32_t i = head_count; i < candidate_count; i++) {
                                    is_prime[i] =
                                        (uint8_t)worker_limb_cache_euler(
                                            &limb_cache, &euler_context,
                                            candidate, window_base,
                                            candidate_offsets[i]);
                                    euler_pass_count += is_prime[i];
                                }
                            }
                            tested_count = candidate_count;
                        } else if (head_count < candidate_count) {
                            atomic_fetch_add(&g_worker_stats[worker_id].smart_tail_skipped, 1);
                        }

                        atomic_fetch_add(&g_worker_stats[worker_id].candidates_generated,
                                         candidate_count);
                        atomic_fetch_add(&g_worker_stats[worker_id].candidates_tested,
                                         tested_count);
                        atomic_fetch_add(&g_worker_stats[worker_id].euler_passes,
                                         euler_pass_count);
#ifdef WITH_CUDA
                        /* Refresh GPU-accounted MR time for the hybrid path
                           (crt_gpu_batch_test) as well; the fused branch
                           already updated it inline. */
                        if (fused_fermat) {
                            atomic_store(&g_worker_stats[worker_id].gpu_accounted_us,
                                         gpu_fermat_accounted_us(fused_fermat));
                        }
#endif

                        /* A gap is owned when its first prime lies below
                           owned_rel relative to the aligned base. */
                        uint64_t owned_limit = back_limit + owned_rel;

                        crt_scan_gaps(worker_id, height, nonce, generation,
                                      merit_threshold, rt, window_base, nadd0_row,
                                      back_limit, p1, p2, nadd_full,
                                      is_prime, candidate_offsets, tested_count,
                                      owned_limit, half_class, NULL, 0, -1, 0, 0);
                    }
                    } /* row_m */
                }
            }

            uint32_t next = nonce + nthreads;
            if (next < nonce) break;   /* nonce space wrapped */
            nonce = next;
        }
    }

    /* Drain the async fused flights before shutdown (collects any batch
       whose MR was still in flight). */
#ifdef WITH_CUDA
    for (int f = 0; f < 2; f++) {
        if (chain_on && fused_fl[f].n_windows > 0) {
            crt_fused_drain_partial(gpu_sieve, fused_fermat, worker_id, rt,
                                    &fused_fl[f], chain_on, chain_cs,
                                    mining_jump2_chunk, fused_offsets[f],
                                    fused_is_prime[f], p1, p2, nadd_full);
        }
        if (!fused_fl[f].active) continue;
        crt_fused_collect_batch(gpu_sieve, fused_fermat, worker_id, rt,
                                &fused_fl[f], fused_offsets[f],
                                fused_is_prime[f], p1, p2, nadd_full,
                                sieve.small_primes, sieve.inv_p,
                                sieve.small_primes_count);
        fused_fl[f].active = 0;
    }
#endif

    if (row_select) {
        fprintf(stderr,
                "[CRT_ROW_SELECT] summary worker=%u groups=%" PRIu64
                " screen_us=%" PRIu64 " selected_rows=%" PRIu64
                " other_rows=%" PRIu64 " selected_gaps=%" PRIu64
                " other_gaps=%" PRIu64 "\n",
                worker_id,
                atomic_load(&g_worker_stats[worker_id].row_screen_groups),
                atomic_load(&g_worker_stats[worker_id].row_screen_us),
                atomic_load(&g_worker_stats[worker_id].row_selected_processed),
                atomic_load(&g_worker_stats[worker_id].row_other_processed),
                atomic_load(&g_worker_stats[worker_id].row_selected_gaps),
                atomic_load(&g_worker_stats[worker_id].row_other_gaps));
    }
    free(is_prime);
    sieve_core_free(&sieve);
#ifdef WITH_CUDA
    if (row_early) gpu_sieve_destroy(row_early);
    free(row_bitmaps);
    free(row_prefix);
    free(row_powers);
    if (gpu_sieve) gpu_sieve_destroy(gpu_sieve);
    free(gpu_host_bitmap);
    free(gpu_base_limbs);
    free(gpu_packed);
    free(fused_slot_offsets);
    free(fused_sorted_offsets);
    free(fused_is_prime[0]);
    free(fused_is_prime[1]);
    if (chain_cs) {
        free(chain_cs->flags);
        free(chain_cs);
    }
    for (int f = 0; f < 2; f++) {
        for (int w = 0; w < MINING_JUMP2_BATCH_MAX; w++) {
            mpz_clear(fused_fl[f].wins[w].window_base);
            mpz_clear(fused_fl[f].wins[w].nadd0);
        }
    }
    free(fused_fl);
    if (gpu) gpu_adapter_free(gpu);
#endif
    mpz_clears(base, nadd0, candidate, p1, p2, nadd_full, window_base,
               nadd0_row, rowP, rowLimit, rowCount, NULL);
    euler_context_clear(&euler_context);

    printf("[Worker %u] CRT stopped (scans=%" PRIu64 ", candidates=%" PRIu64 ", gaps=%" PRIu64 ", gpu_sieve_windows=%" PRIu64 ")\n",
           worker_id,
           atomic_load(&g_worker_stats[worker_id].nonces_processed),
           atomic_load(&g_worker_stats[worker_id].candidates_tested),
           atomic_load(&g_worker_stats[worker_id].gaps_found),
           atomic_load(&g_worker_stats[worker_id].gpu_sieve_windows));
    return NULL;
}

void worker_stop_requested(void) {
    g_stop_requested = 1;
}

void worker_get_stats(uint32_t worker_id, struct worker_stats *stats) {
    if (!stats || worker_id >= WORKER_STATS_MAX) return;
    stats->nonces_processed = atomic_load(&g_worker_stats[worker_id].nonces_processed);
    stats->candidates_generated = atomic_load(&g_worker_stats[worker_id].candidates_generated);
    stats->candidates_tested = atomic_load(&g_worker_stats[worker_id].candidates_tested);
    stats->euler_passes = atomic_load(&g_worker_stats[worker_id].euler_passes);
    stats->euler_pairs = atomic_load(&g_worker_stats[worker_id].euler_pairs);
    stats->merit_candidates = atomic_load(&g_worker_stats[worker_id].merit_candidates);
    stats->bpsw_attempts = atomic_load(&g_worker_stats[worker_id].bpsw_attempts);
    stats->gaps_found = atomic_load(&g_worker_stats[worker_id].gaps_found);
    stats->gaps_submitted = atomic_load(&g_worker_stats[worker_id].gaps_submitted);
    stats->max_gap_length = (uint32_t)atomic_load(&g_worker_stats[worker_id].max_gap_length);
    stats->max_merit = (double)atomic_load(&g_worker_stats[worker_id].max_merit_scaled) /
                        MERIT_STAT_SCALE;
    stats->gpu_euler_skipped = atomic_load(&g_worker_stats[worker_id].gpu_euler_skipped);
    stats->gpu_sieve_calls = atomic_load(&g_worker_stats[worker_id].gpu_sieve_calls);
    stats->gpu_sieve_windows = atomic_load(&g_worker_stats[worker_id].gpu_sieve_windows);
    stats->smart_tail_skipped = atomic_load(&g_worker_stats[worker_id].smart_tail_skipped);
    stats->q48_certified_skips = atomic_load(&g_worker_stats[worker_id].q48_certified_skips);
    stats->gpu_accounted_us = atomic_load(&g_worker_stats[worker_id].gpu_accounted_us);
    stats->us_mark = atomic_load(&g_worker_stats[worker_id].us_mark);
    stats->us_extract = atomic_load(&g_worker_stats[worker_id].us_extract);
    stats->us_collect = atomic_load(&g_worker_stats[worker_id].us_collect);
    stats->us_chain = atomic_load(&g_worker_stats[worker_id].us_chain);
    stats->us_chain_gather = atomic_load(&g_worker_stats[worker_id].us_chain_gather);
    stats->us_chain_mr = atomic_load(&g_worker_stats[worker_id].us_chain_mr);
    stats->chain_rounds = atomic_load(&g_worker_stats[worker_id].chain_rounds);
    stats->sieve_mark_us = atomic_load(&g_worker_stats[worker_id].sieve_mark_us);
    stats->sieve_extract_us = atomic_load(&g_worker_stats[worker_id].sieve_extract_us);
    stats->sieve_resid_us = atomic_load(&g_worker_stats[worker_id].sieve_resid_us);
}

/* Get pending gap from queue (thread-safe) */
int worker_get_pending_gap(struct gap_queue_entry *gap_out) {
    if (!gap_out) return 0;

    int found = 0;
    pthread_mutex_lock(&g_gap_queue_lock);
    if (g_gap_queue.tail != g_gap_queue.head) {
        *gap_out = g_gap_queue.queue[g_gap_queue.tail];
        g_gap_queue.tail = (g_gap_queue.tail + 1U) % MAX_PENDING_GAPS;
        found = 1;
    }
    pthread_mutex_unlock(&g_gap_queue_lock);
    return found;
}

/* Flush all gaps from queue */
uint32_t worker_flush_gaps(void) {
    uint32_t count = 0;
    struct gap_queue_entry gap;
    while (worker_get_pending_gap(&gap)) {
        count++;
    }
    return count;
}
