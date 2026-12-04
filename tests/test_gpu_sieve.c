/*
 * Copyright (C) 2026  GapMiner V2 contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Parity test for the fused-pipeline Stage 1 GPU extract+pack kernel. *
 * The GPU path (gpu_sieve_mark_from_base + gpu_sieve_extract_pack) must
 * produce the exact same survivor set as a CPU reference that uses the
 * identical arithmetic (GMP for base mod p, then odd-slot marking and
 * extraction).  Three levels are compared per window:
 *
 *   1. the marked bitmap itself (fail-closed intermediate check),
 *   2. the multiset of survivor offsets (sorted memcmp),
 *   3. every packed candidate limb == (base + offset) computed with GMP.
 *
 * Any extra survivor (spurious candidate) is the dangerous direction: the
 * trailing-word mask in both the CPU and GPU extractors must agree exactly,
 * otherwise the GPU would feed composites to the Miller-Rabin kernel.
 *
 * Built and linked unconditionally, but self-skips at runtime when built
 * without WITH_CUDA=1 (there is no GPU kernel to exercise).
 */

/* setenv/unsetenv need the POSIX 2008 feature macro under -std=c99. */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <gmp.h>

#ifdef WITH_CUDA
#include <cuda_runtime.h>
#endif

#include "../new_src/gpu/gpu_sieve.h"

#ifdef WITH_CUDA

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

/* Eratosthenes sieve, includes prime 2 at index 0 (mirrors sieve_core). */
static size_t gen_primes(uint64_t limit, uint64_t *primes, size_t cap) {
    if (limit < 2U) return 0;
    unsigned char *is = (unsigned char *)calloc((size_t)limit + 1U, 1);
    if (!is) return 0;
    size_t count = 0;
    for (uint64_t i = 2; i <= limit && count < cap; i++) {
        if (!is[i]) {
            primes[count++] = i;
            for (uint64_t j = i * i; j <= limit; j += i) is[j] = 1U;
        }
    }
    free(is);
    return count;
}

/* Convert mpz to little-endian 64-bit limbs; zero-fills up to max_limbs.
   Returns the number of non-zero limbs written. */
static size_t mpz_to_limbs(const mpz_t v, uint64_t *limbs, size_t max_limbs) {
    memset(limbs, 0, max_limbs * sizeof(*limbs));
    size_t n = 0;
    mpz_export(limbs, &n, -1, sizeof(uint64_t), 0, 0, v);
    return n;
}

/* CPU reference: mark odd-slot composites exactly like the GPU mark kernel.
   base_mod_p[i] is already base mod p; base_offset is always 0 here. */
static void cpu_mark_odd(const uint64_t *primes, size_t prime_count,
                         const uint64_t *base_mod_p,
                         uint64_t odd_count, uint64_t first_odd_offset,
                         uint64_t *bitmap) {
    for (size_t i = 0; i < prime_count; i++) {
        uint64_t p = primes[i];
        if (p < 3U) continue;

        uint64_t remainder = base_mod_p[i];
        remainder += first_odd_offset % p;
        if (remainder >= p) remainder -= p;

        uint64_t inverse_two = (p + 1U) >> 1;
        uint64_t t = (remainder == 0U) ? 0U : (p - remainder);
        uint64_t pos = (t * inverse_two) % p; /* product < 2^63, no overflow */

        for (; pos < odd_count; pos += p) {
            bitmap[pos >> 6] |= 1ULL << (pos & 63U);
        }
    }
}

/* CPU reference: extract survivors as full adder offsets. */
static size_t cpu_extract(const uint64_t *bitmap, uint64_t bitmap_words,
                          uint64_t odd_count, uint64_t first_odd_offset,
                          uint64_t *offsets) {
    size_t count = 0;
    for (uint64_t w = 0; w < bitmap_words; w++) {
        uint64_t survivors = ~bitmap[w];
        if (w + 1U == bitmap_words && (odd_count & 63U) != 0) {
            survivors &= (1ULL << (odd_count & 63U)) - 1ULL;
        }
        while (survivors) {
            unsigned int b = (unsigned int)__builtin_ctzll(survivors);
            offsets[count++] = first_odd_offset + (((w << 6) + b) << 1);
            survivors &= survivors - 1ULL;
        }
    }
    return count;
}

/* Verify every packed AoS candidate equals base + offset (GMP ground truth). */
static int verify_candidates(const mpz_t base, int active_limbs,
                             const uint64_t *cands_aos,
                             const uint64_t *offsets, unsigned int count) {
    mpz_t c, off;
    uint64_t limb[32];
    mpz_init(c);
    mpz_init(off);

    for (unsigned int s = 0; s < count; s++) {
        mpz_set_ui(off, offsets[s]);
        mpz_add(c, base, off);

        size_t n = 0;
        mpz_export(limb, &n, -1, sizeof(uint64_t), 0, 0, c);
        if (n > (size_t)active_limbs) n = (size_t)active_limbs;

        for (int i = 0; i < active_limbs; i++) {
            uint64_t expected = (i < (int)n) ? limb[i] : 0ULL;
            if (cands_aos[(size_t)s * (size_t)active_limbs + (size_t)i] !=
                expected) {
                fprintf(stderr,
                        "  FAIL: candidate slot %u limb %d mismatch: "
                        "got 0x%016llx expected 0x%016llx (base + offset %llu)\n",
                        s, i,
                        (unsigned long long)cands_aos[(size_t)s *
                                                          (size_t)active_limbs +
                                                      (size_t)i],
                        (unsigned long long)expected,
                        (unsigned long long)offsets[s]);
                mpz_clear(c);
                mpz_clear(off);
                return 0;
            }
        }
    }

    mpz_clear(c);
    mpz_clear(off);
    return 1;
}

static int run_one_window(gpu_sieve_ctx *ctx, const mpz_t base, int limbs,
                          uint64_t interval_size, uint64_t first_odd_offset,
                          const uint64_t *primes, size_t prime_count,
                          const uint64_t *inv_p, const char *label) {
    uint64_t odd_count = (interval_size - first_odd_offset + 1U) >> 1;
    uint64_t bitmap_words = (odd_count + 63U) >> 6;

    uint64_t base_limbs[32];
    mpz_to_limbs(base, base_limbs, 32);

    uint64_t *base_mod_p = (uint64_t *)malloc(prime_count * sizeof(uint64_t));
    uint64_t *cpu_bitmap =
        (uint64_t *)calloc(bitmap_words ? bitmap_words : 1, sizeof(uint64_t));
    uint64_t *gpu_bitmap =
        (uint64_t *)calloc(bitmap_words ? bitmap_words : 1, sizeof(uint64_t));
    uint64_t *cpu_offsets = (uint64_t *)malloc(odd_count * sizeof(uint64_t));
    uint64_t *gpu_offsets = (uint64_t *)malloc(odd_count * sizeof(uint64_t));
    uint64_t *gpu_cands =
        (uint64_t *)malloc((size_t)odd_count * (size_t)limbs * sizeof(uint64_t));
    if (!base_mod_p || !cpu_bitmap || !gpu_bitmap || !cpu_offsets ||
        !gpu_offsets || !gpu_cands) {
        fprintf(stderr, "  FAIL: out of memory (%s)\n", label);
        free(base_mod_p); free(cpu_bitmap); free(gpu_bitmap);
        free(cpu_offsets); free(gpu_offsets); free(gpu_cands);
        return 0;
    }

    for (size_t i = 0; i < prime_count; i++) {
        base_mod_p[i] = mpz_fdiv_ui(base, primes[i]);
    }

    /* CPU reference. */
    cpu_mark_odd(primes, prime_count, base_mod_p, odd_count, first_odd_offset,
                 cpu_bitmap);
    size_t cpu_count = cpu_extract(cpu_bitmap, bitmap_words, odd_count,
                                   first_odd_offset, cpu_offsets);

    /* GPU: mark from base (device bitmap), then extract+pack. */
    int ok = gpu_sieve_mark_from_base(ctx, odd_count, first_odd_offset,
                                      base_limbs, limbs, 0, primes, inv_p,
                                      prime_count, gpu_bitmap,
                                      (size_t)bitmap_words);
    if (!ok) {
        fprintf(stderr, "  FAIL: gpu_sieve_mark_from_base returned 0 (%s)\n",
                label);
        goto fail;
    }

    unsigned int gpu_count = 0;
    ok = gpu_sieve_extract_pack(ctx, odd_count, first_odd_offset, base_limbs,
                                limbs, gpu_cands, gpu_offsets, &gpu_count,
                                0, UINT64_MAX, 0);
    if (!ok) {
        fprintf(stderr, "  FAIL: gpu_sieve_extract_pack returned 0 (%s)\n",
                label);
        goto fail;
    }

    /* Level 1: bitmap equality. */
    if (memcmp(cpu_bitmap, gpu_bitmap,
               (size_t)bitmap_words * sizeof(uint64_t)) != 0) {
        fprintf(stderr, "  FAIL: bitmap mismatch (%s)\n", label);
        for (uint64_t w = 0; w < bitmap_words; w++) {
            if (cpu_bitmap[w] != gpu_bitmap[w]) {
                fprintf(stderr, "        first diff word %llu: cpu=0x%016llx "
                                "gpu=0x%016llx\n",
                        (unsigned long long)w,
                        (unsigned long long)cpu_bitmap[w],
                        (unsigned long long)gpu_bitmap[w]);
                break;
            }
        }
        goto fail;
    }

    /* Level 2: survivor count + multiset equality. */
    if (gpu_count != (unsigned int)cpu_count) {
        fprintf(stderr, "  FAIL: survivor count mismatch (%s): gpu=%u cpu=%zu\n",
                label, gpu_count, cpu_count);
        goto fail;
    }

    /* Level 3: packed candidates == base + offset.  Must run BEFORE gpu_offsets
       is sorted, because candidate slot s corresponds to gpu_offsets[s] in the
       original (atomicAdd) slot order. */
    if (!verify_candidates(base, limbs, gpu_cands, gpu_offsets, gpu_count)) {
        fprintf(stderr, "        (candidate packing mismatch, %s)\n", label);
        goto fail;
    }

    qsort(cpu_offsets, cpu_count, sizeof(uint64_t), cmp_u64);
    qsort(gpu_offsets, gpu_count, sizeof(uint64_t), cmp_u64);
    if (memcmp(cpu_offsets, gpu_offsets,
               cpu_count * sizeof(uint64_t)) != 0) {
        fprintf(stderr, "  FAIL: survivor offset mismatch (%s)\n", label);
        goto fail;
    }

    printf("  OK  %s: %zu survivors, bitmap+offsets+candidates match\n", label,
           cpu_count);

    free(base_mod_p); free(cpu_bitmap); free(gpu_bitmap);
    free(cpu_offsets); free(gpu_offsets); free(gpu_cands);
    return 1;

fail:
    free(base_mod_p); free(cpu_bitmap); free(gpu_bitmap);
    free(cpu_offsets); free(gpu_offsets); free(gpu_cands);
    return 0;
}

/* Row-batch parity: gpu_sieve_mark_rows_from_base marks rows
   base + m*step for m in [0, row_count); compare each row's survivors
   against the CPU reference for that row's own base.  Exercises the
   iterated-residue mark kernel AND the row-arena stride of the extractor. */
static int run_one_row_batch(gpu_sieve_ctx *ctx, const mpz_t base,
                             const mpz_t step, int limbs,
                             uint64_t interval_size, uint32_t row_count,
                             const uint64_t *primes, size_t prime_count,
                             const uint64_t *inv_p, const char *label) {
    uint64_t first_odd_offset = mpz_tstbit(base, 0) ? 0U : 1U;
    uint64_t odd_count = (interval_size - first_odd_offset + 1U) >> 1;
    /* An odd stride flips the parity every row; with an odd interval the
       rows then alternate between two odd sizes, and (like the hunt's row
       fill) ONE mark covers the larger size; each row extracts its own. */
    if (row_count > 1 && mpz_odd_p(step) &&
        ((interval_size + 1U) >> 1) > odd_count)
        odd_count = (interval_size + 1U) >> 1;
    uint64_t bitmap_words = (odd_count + 63U) >> 6;

    uint64_t base_limbs[32];
    uint64_t step_limbs[32];
    mpz_to_limbs(base, base_limbs, 32);
    mpz_to_limbs(step, step_limbs, 32);

    uint64_t *base_mod_p = (uint64_t *)malloc(prime_count * sizeof(uint64_t));
    uint64_t *cpu_bitmap =
        (uint64_t *)calloc(bitmap_words ? bitmap_words : 1, sizeof(uint64_t));
    uint64_t *cpu_offsets = (uint64_t *)malloc(odd_count * sizeof(uint64_t));
    uint64_t *gpu_offsets = (uint64_t *)malloc(odd_count * sizeof(uint64_t));
    if (!base_mod_p || !cpu_bitmap || !cpu_offsets || !gpu_offsets) {
        fprintf(stderr, "  FAIL: out of memory (%s, rows)\n", label);
        free(base_mod_p); free(cpu_bitmap);
        free(cpu_offsets); free(gpu_offsets);
        return 0;
    }

    int ok = gpu_sieve_mark_rows_from_base(ctx, odd_count, first_odd_offset,
                                           base_limbs, step_limbs, limbs,
                                           row_count, primes, inv_p,
                                           prime_count);
    if (!ok) {
        fprintf(stderr, "  FAIL: gpu_sieve_mark_rows_from_base returned 0 (%s)\n",
                label);
        free(base_mod_p); free(cpu_bitmap);
        free(cpu_offsets); free(gpu_offsets);
        return 0;
    }

    mpz_t base_m;
    mpz_init(base_m);
    int pass = 1;
    for (uint32_t m = 0; m < row_count && pass; m++) {
        mpz_set(base_m, base);
        if (m) mpz_addmul_ui(base_m, step, m);
        uint64_t fo_m = mpz_tstbit(base_m, 0) ? 0U : 1U;
        uint64_t odd_count_m = (interval_size - fo_m + 1U) >> 1;
        uint64_t words_m = (odd_count_m + 63U) >> 6;

        for (size_t i = 0; i < prime_count; i++) {
            base_mod_p[i] = mpz_fdiv_ui(base_m, primes[i]);
        }
        memset(cpu_bitmap, 0,
               (size_t)bitmap_words * sizeof(*cpu_bitmap));
        cpu_mark_odd(primes, prime_count, base_mod_p, odd_count_m, fo_m,
                     cpu_bitmap);
        size_t cpu_count = cpu_extract(cpu_bitmap, words_m, odd_count_m, fo_m,
                                       cpu_offsets);

        uint64_t base_limbs_m[32];
        mpz_to_limbs(base_m, base_limbs_m, 32);

        unsigned int gpu_count = 0;
        uint64_t *d_cands = NULL;
        uint64_t *row_bmp = gpu_sieve_row_bitmap(ctx, m);
        if (!row_bmp) {
            fprintf(stderr, "  FAIL: row bitmap %u unavailable (%s)\n", m,
                    label);
            pass = 0;
            break;
        }
        ok = gpu_sieve_extract_pack_device_range_bitmap(
            ctx, row_bmp, odd_count_m, fo_m, 0, odd_count_m, 0,
            base_limbs_m, limbs, &d_cands, gpu_offsets, &gpu_count, 0,
            UINT64_MAX, 0, 0);
        if (!ok) {
            fprintf(stderr,
                    "  FAIL: row %u extract_pack_device_range_bitmap (%s)\n",
                    m, label);
            pass = 0;
            break;
        }
        if (gpu_count != (unsigned int)cpu_count) {
            fprintf(stderr,
                    "  FAIL: row %u survivor count mismatch (%s): gpu=%u cpu=%zu\n",
                    m, label, gpu_count, cpu_count);
            pass = 0;
            break;
        }
        qsort(cpu_offsets, cpu_count, sizeof(uint64_t), cmp_u64);
        qsort(gpu_offsets, gpu_count, sizeof(uint64_t), cmp_u64);
        if (memcmp(cpu_offsets, gpu_offsets,
                   cpu_count * sizeof(uint64_t)) != 0) {
            fprintf(stderr,
                    "  FAIL: row %u survivor offset mismatch (%s)\n", m,
                    label);
            pass = 0;
            break;
        }
    }

    if (pass) {
        printf("  OK  %s: %u rows, survivors match per row\n", label,
               row_count);
    }
    mpz_clear(base_m);
    free(base_mod_p); free(cpu_bitmap);
    free(cpu_offsets); free(gpu_offsets);
    return pass;
}

static int run_selected_rows(gpu_sieve_ctx *ctx, gpu_sieve_ctx *early_ctx,
                             const mpz_t base, const mpz_t step,
                             const uint64_t *primes, const uint64_t *inv_p,
                             size_t prime_count, size_t early_count,
                             uint32_t rows, uint64_t selected,
                             const char *label) {
    const uint64_t odd_count = 8192;
    const size_t words = (size_t)((odd_count + 63U) >> 6);
    uint64_t base_limbs[32], step_limbs[32];
    mpz_to_limbs(base, base_limbs, 32);
    mpz_to_limbs(step, step_limbs, 32);
    uint64_t first = mpz_tstbit(base, 0) ? 0U : 1U;
    uint64_t *early = calloc((size_t)rows * words, sizeof(uint64_t));
    uint64_t *actual = calloc(words, sizeof(uint64_t));
    uint64_t *expected = calloc(words, sizeof(uint64_t));
    uint64_t *mods = malloc(prime_count * sizeof(uint64_t));
    if (!early || !actual || !expected || !mods) {
        fprintf(stderr, "  FAIL: selected rows allocation (%s)\n", label);
        free(early); free(actual); free(expected); free(mods);
        return 0;
    }

    int pass = gpu_sieve_mark_rows_from_base(
        early_ctx, odd_count, first, base_limbs, step_limbs, 5, rows,
        primes, inv_p, early_count);
    if (pass)
        pass = gpu_sieve_copy_row_bitmaps(early_ctx, rows, odd_count, early,
                                          (size_t)rows * words);
    if (pass && (gpu_sieve_copy_row_bitmaps(
                     early_ctx, rows, odd_count, early,
                     (size_t)rows * words - 1U) ||
                 gpu_sieve_mark_selected_rows_from_base(
                     ctx, early_ctx, odd_count, first, base_limbs, step_limbs,
                     5, rows, primes, inv_p, prime_count, early_count, 0) ||
                 gpu_sieve_mark_selected_rows_from_base(
                     ctx, early_ctx, odd_count, first, base_limbs, step_limbs,
                     5, rows, primes, inv_p, prime_count, early_count - 1U,
                     selected) ||
                 (rows < 64 && gpu_sieve_mark_selected_rows_from_base(
                     ctx, early_ctx, odd_count, first, base_limbs, step_limbs,
                     5, rows, primes, inv_p, prime_count, early_count,
                     selected | (1ULL << rows))))) {
        fprintf(stderr, "  FAIL: selected rows accepted invalid inputs\n");
        pass = 0;
    }
    uint64_t bad_base[32];
    memcpy(bad_base, base_limbs, sizeof(bad_base));
    bad_base[0] ^= 2U;
    if (pass && gpu_sieve_mark_selected_rows_from_base(
            ctx, early_ctx, odd_count, first, bad_base, step_limbs, 5, rows,
            primes, inv_p, prime_count, early_count, selected)) {
        fprintf(stderr, "  FAIL: selected rows accepted a different base\n");
        pass = 0;
    }
    if (pass)
        pass = gpu_sieve_mark_selected_rows_from_base(
            ctx, early_ctx, odd_count, first, base_limbs, step_limbs, 5, rows,
            primes, inv_p, prime_count, early_count, selected);

    mpz_t row_base;
    mpz_init(row_base);
    for (uint32_t m = 0; m < rows && pass; m++) {
        mpz_set(row_base, base);
        if (m) mpz_addmul_ui(row_base, step, m);
        uint64_t row_first = mpz_tstbit(row_base, 0) ? 0U : 1U;
        size_t active = (selected & (1ULL << m)) ? prime_count : early_count;
        for (size_t i = 0; i < prime_count; i++)
            mods[i] = mpz_fdiv_ui(row_base, primes[i]);
        memset(expected, 0, words * sizeof(uint64_t));
        cpu_mark_odd(primes, early_count, mods, odd_count, row_first, expected);
        if (memcmp(expected, early + (size_t)m * words,
                   words * sizeof(uint64_t)) != 0) {
            fprintf(stderr, "  FAIL: early bitmap row %u (%s)\n", m, label);
            pass = 0;
            break;
        }
        memset(expected, 0, words * sizeof(uint64_t));
        cpu_mark_odd(primes, active, mods, odd_count, row_first, expected);
        uint64_t *device_bitmap = gpu_sieve_row_bitmap(ctx, m);
        if (!device_bitmap ||
            cudaMemcpy(actual, device_bitmap, words * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess ||
            memcmp(actual, expected, words * sizeof(uint64_t)) != 0) {
            fprintf(stderr, "  FAIL: continued bitmap row %u (%s)\n", m, label);
            pass = 0;
        }
    }
    mpz_clear(row_base);
    free(early); free(actual); free(expected); free(mods);
    if (pass) printf("  OK  selected rows and early bitmap reuse (%s)\n", label);
    else fprintf(stderr, "  FAIL: selected row API (%s)\n", label);
    return pass;
}

/* Pair-batch parity (the rows == 1 path): gpu_sieve_mark_batch_from_bases
   marks TWO windows (bases of the SAME parity, so both share one
   odd_interval_size) into the two ping-pong device bitmaps.  Verified per
   window against the CPU reference: device bitmap equality AND survivor
   offsets.  This path is where GPU_MARK_SPLIT's pair variant runs (dense
   domain = p <= window), so the caller runs it with the split off and on. */
static int run_one_pair_batch(gpu_sieve_ctx *ctx, const mpz_t base0,
                              const mpz_t base1, int limbs,
                              uint64_t interval_size, const uint64_t *primes,
                              size_t prime_count, const uint64_t *inv_p,
                              const char *label) {
    if (mpz_tstbit(base0, 0) != mpz_tstbit(base1, 0)) {
        fprintf(stderr, "  FAIL: pair bases must share parity (%s)\n", label);
        return 0;
    }
    uint64_t first_odd_offset = mpz_tstbit(base0, 0) ? 0U : 1U;
    uint64_t odd_count = (interval_size - first_odd_offset + 1U) >> 1;
    uint64_t bitmap_words = (odd_count + 63U) >> 6;

    uint64_t base_limbs_pairs[64];
    mpz_to_limbs(base0, base_limbs_pairs, (size_t)limbs);
    mpz_to_limbs(base1, base_limbs_pairs + limbs, (size_t)limbs);

    uint64_t *base_mod_p = (uint64_t *)malloc(prime_count * sizeof(uint64_t));
    uint64_t *cpu_bitmap =
        (uint64_t *)calloc(bitmap_words ? bitmap_words : 1, sizeof(uint64_t));
    uint64_t *gpu_bitmap =
        (uint64_t *)calloc(bitmap_words ? bitmap_words : 1, sizeof(uint64_t));
    uint64_t *cpu_offsets = (uint64_t *)malloc(odd_count * sizeof(uint64_t));
    uint64_t *gpu_offsets = (uint64_t *)malloc(odd_count * sizeof(uint64_t));
    if (!base_mod_p || !cpu_bitmap || !gpu_bitmap || !cpu_offsets ||
        !gpu_offsets) {
        fprintf(stderr, "  FAIL: out of memory (%s)\n", label);
        free(base_mod_p); free(cpu_bitmap); free(gpu_bitmap);
        free(cpu_offsets); free(gpu_offsets);
        return 0;
    }

    int ok = gpu_sieve_mark_batch_from_bases(ctx, odd_count, base_limbs_pairs,
                                             limbs, primes, inv_p, prime_count);
    if (!ok) {
        fprintf(stderr, "  FAIL: gpu_sieve_mark_batch_from_bases returned 0 "
                        "(%s)\n", label);
        free(base_mod_p); free(cpu_bitmap); free(gpu_bitmap);
        free(cpu_offsets); free(gpu_offsets);
        return 0;
    }

    mpz_t bm;
    mpz_init(bm);
    int pass = 1;
    for (int w = 0; w < 2 && pass; w++) {
        mpz_set(bm, w == 0 ? base0 : base1);
        for (size_t i = 0; i < prime_count; i++) {
            base_mod_p[i] = mpz_fdiv_ui(bm, primes[i]);
        }
        memset(cpu_bitmap, 0, (size_t)bitmap_words * sizeof(*cpu_bitmap));
        cpu_mark_odd(primes, prime_count, base_mod_p, odd_count,
                     first_odd_offset, cpu_bitmap);
        size_t cpu_count = cpu_extract(cpu_bitmap, bitmap_words, odd_count,
                                       first_odd_offset, cpu_offsets);

        uint64_t *d_bmp = gpu_sieve_pingpong_bitmap(ctx, w);
        if (!d_bmp) {
            fprintf(stderr, "  FAIL: ping-pong bitmap %d unavailable (%s)\n", w,
                    label);
            pass = 0;
            break;
        }
        if (cudaMemcpy(gpu_bitmap, d_bmp,
                       (size_t)bitmap_words * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            fprintf(stderr, "  FAIL: bitmap D2H copy (%s, window %d)\n", label,
                    w);
            pass = 0;
            break;
        }
        if (memcmp(cpu_bitmap, gpu_bitmap,
                   (size_t)bitmap_words * sizeof(uint64_t)) != 0) {
            fprintf(stderr, "  FAIL: pair bitmap mismatch (%s, window %d)\n",
                    label, w);
            for (uint64_t k = 0; k < bitmap_words; k++) {
                if (cpu_bitmap[k] != gpu_bitmap[k]) {
                    fprintf(stderr, "        first diff word %llu: "
                                    "cpu=0x%016llx gpu=0x%016llx\n",
                            (unsigned long long)k,
                            (unsigned long long)cpu_bitmap[k],
                            (unsigned long long)gpu_bitmap[k]);
                    break;
                }
            }
            pass = 0;
            break;
        }

        uint64_t limbs_m[32];
        mpz_to_limbs(bm, limbs_m, 32);
        unsigned int gpu_count = 0;
        uint64_t *d_cands = NULL;
        ok = gpu_sieve_extract_pack_device_range_bitmap(
            ctx, d_bmp, odd_count, first_odd_offset, 0, odd_count, 0,
            limbs_m, limbs, &d_cands, gpu_offsets, &gpu_count, 0,
            UINT64_MAX, 0, 0);
        if (!ok || gpu_count != (unsigned int)cpu_count) {
            fprintf(stderr, "  FAIL: pair survivors (%s, window %d): "
                            "gpu=%u cpu=%zu\n", label, w, gpu_count, cpu_count);
            pass = 0;
            break;
        }
        qsort(cpu_offsets, cpu_count, sizeof(uint64_t), cmp_u64);
        qsort(gpu_offsets, gpu_count, sizeof(uint64_t), cmp_u64);
        if (memcmp(cpu_offsets, gpu_offsets,
                   cpu_count * sizeof(uint64_t)) != 0) {
            fprintf(stderr, "  FAIL: pair survivor offsets (%s, window %d)\n",
                    label, w);
            pass = 0;
            break;
        }
    }

    if (pass) {
        printf("  OK  %s: 2 windows, bitmap+survivors match\n", label);
    }
    mpz_clear(bm);
    free(base_mod_p); free(cpu_bitmap); free(gpu_bitmap);
    free(cpu_offsets); free(gpu_offsets);
    return pass;
}

/* Incremental CRT residue amortization (GAP_HUNT_RESIDUE_INCR / plan WS-A):
   marking the NEXT window base (b + P) through gpu_sieve_mark_from_base_incr
   (one add mod p per prime) must reproduce the FULL per-window reduction
   bit-for-bit, across several consecutive steps and both step parities, and
   gpu_sieve_residues_check must agree (0 mismatches).  The negative control
   proves the checker can actually fail. */
static int run_residue_incr_test(gpu_sieve_ctx *ctx) {
    printf("[TEST] GPU sieve incremental CRT residues (WS-A)...\n");

    const uint64_t prime_limit = 20000U;
    const size_t prime_cap = 4096;
    uint64_t *primes = (uint64_t *)malloc(prime_cap * sizeof(uint64_t));
    uint64_t *inv_p = (uint64_t *)malloc(prime_cap * sizeof(uint64_t));
    if (!primes || !inv_p) {
        fprintf(stderr, "  FAIL: out of memory\n");
        free(primes); free(inv_p);
        return 0;
    }
    size_t prime_count = gen_primes(prime_limit, primes, prime_cap);
    for (size_t i = 0; i < prime_count; i++) {
        inv_p[i] = (primes[i] >= 3U) ? (UINT64_MAX / primes[i]) : 0U;
    }

    const int limbs = 12;
    const uint64_t interval = 32768U;
    enum { STEPS = 4 };
    size_t words = ((interval / 2U + 1U + 63U) >> 6);
    uint64_t *full[STEPS + 1];
    uint64_t *incr[STEPS + 1];
    for (int k = 0; k <= STEPS; k++) { full[k] = NULL; incr[k] = NULL; }
    uint64_t *zero = (uint64_t *)calloc(words ? words : 1,
                                        sizeof(uint64_t));
    int pass = 1;

    mpz_t step, b0, bk;
    mpz_init(step); mpz_init(b0); mpz_init(bk);

    static const unsigned step_factors[] = {3U, 5U, 7U, 11U, 13U, 17U, 19U,
                                            23U, 29U, 31U, 37U, 41U, 43U,
                                            47U, 53U};
    for (int sp = 0; sp < 2 && pass; sp++) {
        /* Step: product of small odd primes -> odd (the usual cover),
           doubled -> even (a cover prime dividing 2 keeps one odd grid). */
        mpz_set_ui(step, 1U);
        for (size_t f = 0;
             f < sizeof(step_factors) / sizeof(step_factors[0]); f++) {
            mpz_mul_ui(step, step, step_factors[f]);
        }
        if (sp == 1) mpz_mul_ui(step, step, 2U);

        /* Deterministic base with plenty of headroom in `limbs` limbs. */
        mpz_set_ui(b0, 1U);
        mpz_mul_2exp(b0, b0, (mp_bitcnt_t)(64 * limbs - 40));
        mpz_add_ui(b0, b0, 12345U);
        if (sp == 0) mpz_setbit(b0, 0); else mpz_clrbit(b0, 0);

        /* Fail-closed guard: both amortized paths must refuse without a
           cached step (step_ready_count starts at 0). */
        if (sp == 0) {
            if (gpu_sieve_mark_from_base_incr(ctx, interval / 2U, 0U, 1,
                                              primes, inv_p, prime_count,
                                              zero, words)) {
                fprintf(stderr, "  FAIL: incr mark without cached step "
                        "returned success\n");
                pass = 0;
            }
            if (gpu_sieve_mark_from_base_mw(ctx, interval / 2U, 0U, 1, 1ULL,
                                            primes, inv_p, prime_count,
                                            zero, words)) {
                fprintf(stderr, "  FAIL: folded mark without cached step "
                        "returned success\n");
                pass = 0;
            }
        }

        /* Full-path reference bitmaps for k = 0..STEPS. */
        for (int k = 0; k <= STEPS && pass; k++) {
            mpz_set(bk, b0);
            if (k > 0) mpz_addmul_ui(bk, step, (unsigned long)k);
            uint64_t first_odd = mpz_tstbit(bk, 0) ? 0U : 1U;
            uint64_t odd_count = (interval - first_odd + 1U) >> 1;
            uint64_t base_limbs[64];
            mpz_to_limbs(bk, base_limbs, (size_t)limbs);
            full[k] = (uint64_t *)calloc(words ? words : 1,
                                         sizeof(uint64_t));
            if (!full[k] ||
                !gpu_sieve_mark_from_base(ctx, odd_count, first_odd,
                                          base_limbs, limbs, 0, primes,
                                          inv_p, prime_count, full[k],
                                          words)) {
                fprintf(stderr, "  FAIL: full mark (sp=%d k=%d)\n", sp, k);
                pass = 0;
            }
        }

        if (pass) {
            uint64_t step_limbs[64];
            mpz_to_limbs(step, step_limbs, (size_t)limbs);
            if (!gpu_sieve_set_residue_step(ctx, step_limbs, limbs, primes,
                                            inv_p, prime_count)) {
                fprintf(stderr, "  FAIL: set_residue_step (sp=%d)\n", sp);
                pass = 0;
            }
        }

        /* Re-seed the cache with a FULL mark at b0, then walk STEPS windows
           through the incremental path. */
        if (pass) {
            uint64_t first_odd = mpz_tstbit(b0, 0) ? 0U : 1U;
            uint64_t odd_count = (interval - first_odd + 1U) >> 1;
            uint64_t base_limbs[64];
            mpz_to_limbs(b0, base_limbs, (size_t)limbs);
            if (!gpu_sieve_mark_from_base(ctx, odd_count, first_odd,
                                          base_limbs, limbs, 1, primes,
                                          inv_p, prime_count, zero,
                                          words)) {
                fprintf(stderr, "  FAIL: reseed mark (sp=%d)\n", sp);
                pass = 0;
            }
        }
        for (int k = 1; k <= STEPS && pass; k++) {
            mpz_set(bk, b0);
            mpz_addmul_ui(bk, step, (unsigned long)k);
            uint64_t first_odd = mpz_tstbit(bk, 0) ? 0U : 1U;
            uint64_t odd_count = (interval - first_odd + 1U) >> 1;
            incr[k] = (uint64_t *)calloc(words ? words : 1,
                                         sizeof(uint64_t));
            if (!incr[k] ||
                !gpu_sieve_mark_from_base_incr(ctx, odd_count, first_odd, 0,
                                               primes, inv_p, prime_count,
                                               incr[k], words)) {
                fprintf(stderr, "  FAIL: incr mark (sp=%d k=%d)\n", sp, k);
                pass = 0;
                break;
            }
            if (memcmp(incr[k], full[k], words * sizeof(uint64_t)) != 0) {
                fprintf(stderr, "  FAIL: bitmap mismatch (sp=%d k=%d)\n",
                        sp, k);
                pass = 0;
                break;
            }
            uint64_t mism = 99;
            uint64_t base_limbs[64];
            mpz_to_limbs(bk, base_limbs, (size_t)limbs);
            if (!gpu_sieve_residues_check(ctx, base_limbs, limbs, primes,
                                          inv_p, prime_count, 0, &mism) ||
                mism != 0) {
                fprintf(stderr, "  FAIL: residues_check mism=%llu "
                        "(sp=%d k=%d)\n", (unsigned long long)mism,
                        sp, k);
                pass = 0;
                break;
            }
        }

        /* Negative control: with the cache at b0 + STEPS*step, checking the
           ORIGINAL base must report mismatches (checker not vacuous). */
        if (pass) {
            uint64_t mism = 0;
            uint64_t base_limbs[64];
            mpz_to_limbs(b0, base_limbs, (size_t)limbs);
            if (!gpu_sieve_residues_check(ctx, base_limbs, limbs, primes,
                                          inv_p, prime_count, 0, &mism) ||
                mism == 0) {
                fprintf(stderr, "  FAIL: negative control mism=%llu "
                        "(sp=%d)\n", (unsigned long long)mism, sp);
                pass = 0;
            }
        }

        /* WS-A2 folded-step scenario: the cache stays anchored at b0 while
           the mark kernels fold m*step in themselves. */
        if (pass) {
            uint64_t first_odd = mpz_tstbit(b0, 0) ? 0U : 1U;
            uint64_t odd_count = (interval - first_odd + 1U) >> 1;
            uint64_t base_limbs[64];
            mpz_to_limbs(b0, base_limbs, (size_t)limbs);
            if (!gpu_sieve_mark_from_base(ctx, odd_count, first_odd,
                                          base_limbs, limbs, 1, primes,
                                          inv_p, prime_count, zero, words)) {
                fprintf(stderr, "  FAIL: folded reseed mark (sp=%d)\n",
                        sp);
                pass = 0;
            }
        }
        for (int k = 1; k <= STEPS && pass; k++) {
            mpz_set(bk, b0);
            mpz_addmul_ui(bk, step, (unsigned long)k);
            uint64_t first_odd = mpz_tstbit(bk, 0) ? 0U : 1U;
            uint64_t odd_count = (interval - first_odd + 1U) >> 1;
            if (!gpu_sieve_mark_from_base_mw(ctx, odd_count, first_odd, 0,
                                             (uint64_t)k, primes, inv_p,
                                             prime_count, incr[k], words)) {
                fprintf(stderr, "  FAIL: folded mark (sp=%d k=%d)\n",
                        sp, k);
                pass = 0;
                break;
            }
            if (memcmp(incr[k], full[k], words * sizeof(uint64_t)) != 0) {
                fprintf(stderr, "  FAIL: folded bitmap mismatch "
                        "(sp=%d k=%d)\n", sp, k);
                pass = 0;
                break;
            }
            uint64_t mism = 99;
            uint64_t base_limbs[64];
            mpz_to_limbs(bk, base_limbs, (size_t)limbs);
            if (!gpu_sieve_residues_check(ctx, base_limbs, limbs, primes,
                                          inv_p, prime_count, (uint64_t)k,
                                          &mism) || mism != 0) {
                fprintf(stderr, "  FAIL: folded residues_check mism=%llu "
                        "(sp=%d k=%d)\n", (unsigned long long)mism,
                        sp, k);
                pass = 0;
                break;
            }
        }
        /* Folded negative control: a WRONG m must be detected. */
        if (pass) {
            uint64_t mism = 0;
            uint64_t base_limbs[64];
            mpz_set(bk, b0);
            mpz_addmul_ui(bk, step, (unsigned long)STEPS);
            mpz_to_limbs(bk, base_limbs, (size_t)limbs);
            if (!gpu_sieve_residues_check(ctx, base_limbs, limbs, primes,
                                          inv_p, prime_count,
                                          (uint64_t)STEPS + 1ULL, &mism) ||
                mism == 0) {
                fprintf(stderr, "  FAIL: folded negative control "
                        "mism=%llu (sp=%d)\n",
                        (unsigned long long)mism, sp);
                pass = 0;
            }
        }
        /* Folded boundary: m beyond the device limit must be refused. */
        if (pass) {
            uint64_t lim = gpu_sieve_residue_m_limit(ctx);
            if (lim == 0 ||
                gpu_sieve_mark_from_base_mw(ctx, interval / 2U, 0U, 0,
                                            lim + 1ULL, primes, inv_p,
                                            prime_count, zero, words)) {
                fprintf(stderr, "  FAIL: folded m beyond limit accepted "
                        "(lim=%llu, sp=%d)\n",
                        (unsigned long long)lim, sp);
                pass = 0;
            }
        }
    }

    for (int k = 0; k <= STEPS; k++) { free(full[k]); free(incr[k]); }
    free(zero);
    free(primes);
    free(inv_p);
    mpz_clear(step); mpz_clear(b0); mpz_clear(bk);

    if (pass) {
        printf("  OK  incremental residues: %d steps x 2 parities, "
               "step + folded modes identical, checker clean\n",
               (int)STEPS);
    }
    return pass;
}

static int run_gpu_sieve_parity_test(void) {
    printf("[TEST] GPU sieve extract+pack parity vs CPU reference...\n");

    int device_id = 0;
    gpu_sieve_ctx *ctx = gpu_sieve_init(device_id, 12000, 1U << 16);
    if (!ctx) {
        fprintf(stderr, "  SKIP: no CUDA device available or init failed\n");
        return 1;
    }
    printf("  using device: %s\n", gpu_sieve_device_name(ctx));

    /* Fixed prime table shared by all windows (uploaded once on-device). */
    const uint64_t prime_limit = 20000U;
    const size_t prime_cap = 4096;
    uint64_t *primes = (uint64_t *)malloc(prime_cap * sizeof(uint64_t));
    uint64_t *inv_p = (uint64_t *)malloc(prime_cap * sizeof(uint64_t));
    if (!primes || !inv_p) {
        fprintf(stderr, "  FAIL: out of memory\n");
        gpu_sieve_destroy(ctx);
        free(primes); free(inv_p);
        return 0;
    }
    size_t prime_count = gen_primes(prime_limit, primes, prime_cap);
    for (size_t i = 0; i < prime_count; i++) {
        inv_p[i] = (primes[i] >= 3U) ? (UINT64_MAX / primes[i]) : 0U;
    }
    printf("  prime table: %zu primes up to %llu\n", prime_count,
           (unsigned long long)prime_limit);

    gmp_randstate_t rng;
    gmp_randinit_mt(rng);
    gmp_randseed_ui(rng, 0x5EED5EEDu);

    mpz_t base;
    mpz_init(base);

    int pass = 1;
    char label[64];

    /* The incremental/folded residue tests run FIRST: their fail-closed
       guards ("refuses without a cached step") require an EMPTY step cache,
       and the row-batch tests below intentionally leave valid cache entries
       behind (WS-B). */
    if (pass) pass = run_residue_incr_test(ctx);

    static const int limb_cases[] = {1, 2, 5, 6, 10, 12, 20};
    static const uint64_t interval_cases[] = {16384U, 1U << 16};

    for (size_t li = 0; li < sizeof(limb_cases) / sizeof(limb_cases[0]); li++) {
        int limbs = limb_cases[li];
        for (int parity = 0; parity < 2; parity++) {
            uint64_t interval = interval_cases[li % 2];
            /* Random base with headroom: top limb limited to 32 bits so
               base + offset never overflows `limbs` limbs. */
            mpz_urandomb(base, rng, (unsigned long)64 * (unsigned long)limbs - 32UL);
            if (limbs > 1) mpz_setbit(base, (unsigned long)64 * (unsigned long)(limbs - 1) - 1UL);
            if (parity) mpz_setbit(base, 0); else mpz_clrbit(base, 0);

            uint64_t first_odd_offset = mpz_tstbit(base, 0) ? 0U : 1U;
            snprintf(label, sizeof(label),
                     "limbs=%d parity=%s window=%llu",
                     limbs, parity ? "odd" : "even",
                     (unsigned long long)interval);

            if (!run_one_window(ctx, base, limbs, interval, first_odd_offset,
                                primes, prime_count, inv_p, label)) {
                pass = 0;
                break;
            }
        }
        if (!pass) break;
    }

    /* Row-batch mark parity (CRT row-walk): rows base + m*step with an odd
       step (the row stride P), per-row survivors must match the CPU ref. */
    {
        mpz_t step;
        mpz_init(step);
        static const int row_limb_cases[] = {5, 6, 10};
        for (size_t li = 0;
             li < sizeof(row_limb_cases) / sizeof(row_limb_cases[0]) && pass;
             li++) {
            int limbs = row_limb_cases[li];
            for (int parity = 0; parity < 2 && pass; parity++) {
                /* An odd step makes row parity alternate. */
                mpz_urandomb(step, rng, 64UL * (unsigned long)limbs - 40UL);
                mpz_setbit(step, 0);
                mpz_urandomb(base, rng, 64UL * (unsigned long)limbs - 32UL);
                if (parity) mpz_setbit(base, 0); else mpz_clrbit(base, 0);
                snprintf(label, sizeof(label), "rows limbs=%d parity=%s",
                         limbs, parity ? "odd" : "even");
                if (!run_one_row_batch(ctx, base, step, limbs, 16384U, 4,
                                       primes, prime_count, inv_p, label)) {
                    pass = 0;
                }
            }
        }
        mpz_clear(step);
    }

    /* WS-B: step-cached row batches.  After gpu_sieve_set_residue_step()
       with the SAME step, run_one_row_batch must still match the CPU
       reference (base-only fast path); a different step must fall back to
       the double reduction and also match. */
    {
        mpz_t step, step2;
        mpz_init(step);
        mpz_init(step2);
        mpz_urandomb(step, rng, 506UL);
        mpz_setbit(step, 0);
        mpz_urandomb(step2, rng, 506UL);
        mpz_setbit(step2, 0);
        mpz_urandomb(base, rng, 64UL * 20UL - 32UL);
        mpz_clrbit(base, 0);
        uint64_t step_limbs[64];
        mpz_to_limbs(step, step_limbs, 20);
        if (!gpu_sieve_set_residue_step(ctx, step_limbs, 20, primes,
                                        inv_p, prime_count)) {
            fprintf(stderr, "  FAIL: set_residue_step (rows cache)\n");
            pass = 0;
        }
        if (pass &&
            !run_one_row_batch(ctx, base, step, 20, 32768U, 4, primes,
                               prime_count, inv_p,
                               "cached-rows same step")) {
            pass = 0;
        }
        if (pass &&
            !run_one_row_batch(ctx, base, step2, 20, 32768U, 4, primes,
                               prime_count, inv_p,
                               "cached-rows other step (fallback)")) {
            pass = 0;
        }
        mpz_clear(step);
        mpz_clear(step2);
    }

    /* Production-like geometry: 20-limb base (CRT window ~2^762), step like
       the real row stride P (~506 bits), full rows walk of 4.  Both step
       parities are covered: some CRT covers have an EVEN primorial P (a
       cover prime divides 2), which keeps ONE odd grid for all rows. */
    {
        mpz_t step;
        mpz_init(step);
        for (int step_parity = 0; step_parity < 2 && pass; step_parity++) {
            for (int parity = 0; parity < 2 && pass; parity++) {
                mpz_urandomb(step, rng, 506UL);
                if (step_parity) mpz_setbit(step, 0);
                else mpz_clrbit(step, 0);
                mpz_urandomb(base, rng, 64UL * 20UL - 32UL);
                if (parity) mpz_setbit(base, 0); else mpz_clrbit(base, 0);
                snprintf(label, sizeof(label),
                         "prod-rows parity=%s step=%s",
                         parity ? "odd" : "even",
                         step_parity ? "odd" : "even");
                if (!run_one_row_batch(ctx, base, step, 20, 32768U, 4,
                                       primes, prime_count, inv_p, label)) {
                    pass = 0;
                }
            }
        }
        mpz_clear(step);
    }

    /* Euclid skip regime: sparse-heavy prime table (up to 100k) against a
       16k window — ~5/6 of primes have at most one mark per row, so the
       modulo-event skip must match the CPU reference.  Covers both stride
       parities and strides divisible by small cover primes (p | P => fixed
       grid rows, step=0 branch). */
    {
        const uint64_t prime_limit2 = 100000U;
        const size_t prime_cap2 = 12000;
        uint64_t *primes2 = (uint64_t *)malloc(prime_cap2 * sizeof(uint64_t));
        uint64_t *inv_p2 = (uint64_t *)malloc(prime_cap2 * sizeof(uint64_t));
        if (!primes2 || !inv_p2) {
            fprintf(stderr, "  FAIL: out of memory (euclid table)\n");
            free(primes2); free(inv_p2);
            pass = 0;
        } else {
            size_t prime_count2 = gen_primes(prime_limit2, primes2, prime_cap2);
            for (size_t i = 0; i < prime_count2; i++) {
                inv_p2[i] = (primes2[i] >= 3U) ? (UINT64_MAX / primes2[i]) : 0U;
            }
            mpz_t step;
            mpz_init(step);
            for (int step_parity = 0; step_parity < 2 && pass; step_parity++) {
                mpz_urandomb(step, rng, 506UL);
                if (step_parity) mpz_setbit(step, 0);
                else mpz_clrbit(step, 0);
                mpz_urandomb(base, rng, 64UL * 20UL - 32UL);
                if (step_parity) mpz_setbit(base, 0); else mpz_clrbit(base, 0);
                snprintf(label, sizeof(label),
                         "euclid-rows step=%s window=16384 rows=16",
                         step_parity ? "odd" : "even");
                if (!run_one_row_batch(ctx, base, step, 20, 16384U, 16,
                                       primes2, prime_count2, inv_p2, label)) {
                    pass = 0;
                }
            }
            /* Fixed-grid cases: stride divisible by small cover primes. */
            mpz_set_ui(step, 30030U);   /* even: 2*3*5*7*11*13 */
            mpz_urandomb(base, rng, 64UL * 20UL - 32UL);
            mpz_clrbit(base, 0);
            if (!run_one_row_batch(ctx, base, step, 20, 16384U, 16,
                                   primes2, prime_count2, inv_p2,
                                   "euclid-rows step=30030 even")) {
                pass = 0;
            }
            mpz_set_ui(step, 255255U);  /* odd: 3*5*7*11*13*17 */
            mpz_urandomb(base, rng, 64UL * 20UL - 32UL);
            mpz_setbit(base, 0);
            if (!run_one_row_batch(ctx, base, step, 20, 16384U, 16,
                                   primes2, prime_count2, inv_p2,
                                   "euclid-rows step=255255 odd")) {
                pass = 0;
            }

            /* Hunt row fill geometry (GAP_HUNT_ROWS): ODD interval 27579
               with an odd ~442-bit stride, so the rows alternate between
               13790 and 13789 odd slots under one 13790-slot mark, 64 rows
               on the cached step (as gh_fill_rows_step runs it). */
            for (int parity = 0; parity < 2 && pass; parity++) {
                uint64_t hunt_step_limbs[64];
                mpz_urandomb(step, rng, 442UL);
                mpz_setbit(step, 441UL);
                mpz_setbit(step, 0);
                mpz_to_limbs(step, hunt_step_limbs, 12);
                mpz_urandomb(base, rng, 700UL);
                if (parity) mpz_setbit(base, 0); else mpz_clrbit(base, 0);
                if (!gpu_sieve_set_residue_step(ctx, hunt_step_limbs, 12,
                                                primes2, inv_p2,
                                                prime_count2)) {
                    fprintf(stderr, "  FAIL: set_residue_step (hunt rows)\n");
                    pass = 0;
                    break;
                }
                snprintf(label, sizeof(label),
                         "hunt-rows parity=%s window=27579 rows=64",
                         parity ? "odd" : "even");
                if (!run_one_row_batch(ctx, base, step, 12, 27579U, 64,
                                       primes2, prime_count2, inv_p2, label)) {
                    pass = 0;
                }
            }

            /* Range clipping inside a 2-bit extract item: an all-survivor
               row (base 1, one prime far above every value, so nothing is
               marked) must yield exactly hi - lo survivors for EVERY lo/hi
               parity.  The parallel extractor used to clip relative to bit 0
               of the item and dropped the last slot when hi was odd (the
               hunt's fo=1 windows) or kept one below an odd lo. */
            if (pass) {
                const uint64_t big_p = 4294967291ULL;
                const uint64_t big_inv = UINT64_MAX / big_p;
                const uint64_t odd_w = 13790U;
                uint64_t one_limbs[2] = {1U, 0U};
                uint64_t one_step[2] = {2U, 0U};
                uint64_t *offs =
                    (uint64_t *)malloc(odd_w * sizeof(uint64_t));
                if (!offs ||
                    !gpu_sieve_mark_rows_from_base(ctx, odd_w, 0, one_limbs,
                                                   one_step, 1, 1, &big_p,
                                                   &big_inv, 1)) {
                    fprintf(stderr, "  FAIL: clip test setup\n");
                    pass = 0;
                }
                static const uint64_t los[] = {0, 1, 2, 3, 63, 64, 65, 6001};
                static const uint64_t his[] = {13789, 13790, 13788, 13787,
                                               13761, 13760, 13759, 6003};
                for (size_t li = 0; pass && li < 8; li++) {
                    for (size_t hj = 0; pass && hj < 8; hj++) {
                        uint64_t lo = los[li], hi = his[hj];
                        if (lo >= hi) continue;
                        unsigned int cnt = 0;
                        uint64_t *d_c = NULL;
                        if (!gpu_sieve_extract_pack_device_range_bitmap(
                                ctx, gpu_sieve_row_bitmap(ctx, 0), odd_w, 0,
                                lo, hi, 0, one_limbs, 1, &d_c, offs, &cnt, 0,
                                UINT64_MAX, 0, 0) ||
                            cnt != hi - lo || offs[0] != 2U * lo ||
                            offs[cnt - 1] != 2U * (hi - 1U)) {
                            fprintf(stderr,
                                    "  FAIL: extract clip lo=%llu hi=%llu: "
                                    "count %u (want %llu)\n",
                                    (unsigned long long)lo,
                                    (unsigned long long)hi, cnt,
                                    (unsigned long long)(hi - lo));
                            pass = 0;
                        }
                    }
                }
                free(offs);
                if (pass)
                    printf("  OK  extract range clip: 64 lo/hi pairs incl. "
                           "odd bounds inside a 2-bit item\n");
            }

            /* Split (chunked) dense marking: GPU_MARK_SPLIT=1 replaces the
               per-prime row walk for p <= window by work items over
               (prime, row, chunk).  Same slot sets must come out.  This
               table (primes up to 100k) with a 16k window covers BOTH sides:
               the split prefix (p <= 16384) and the untouched sparse suffix
               (p > 16384) in the same call. */
            setenv("GPU_MARK_SPLIT", "1", 1);
            for (int step_parity = 0; step_parity < 2 && pass;
                 step_parity++) {
                mpz_urandomb(step, rng, 506UL);
                if (step_parity) mpz_setbit(step, 0);
                else mpz_clrbit(step, 0);
                mpz_urandomb(base, rng, 64UL * 20UL - 32UL);
                if (step_parity) mpz_setbit(base, 0); else mpz_clrbit(base, 0);
                snprintf(label, sizeof(label),
                         "split-rows step=%s window=16384 rows=16",
                         step_parity ? "odd" : "even");
                if (!run_one_row_batch(ctx, base, step, 20, 16384U, 16,
                                       primes2, prime_count2, inv_p2, label)) {
                    pass = 0;
                }
            }
            /* Split-only domain: every prime in the table is <= the window. */
            setenv("GPU_MARK_SPLIT_SLOTS", "64", 1);
            for (int parity = 0; parity < 2 && pass; parity++) {
                mpz_urandomb(step, rng, 506UL);
                mpz_setbit(step, 0);
                mpz_urandomb(base, rng, 64UL * 20UL - 32UL);
                if (parity) mpz_setbit(base, 0); else mpz_clrbit(base, 0);
                snprintf(label, sizeof(label),
                         "split-rows parity=%s slots=64",
                         parity ? "odd" : "even");
                if (!run_one_row_batch(ctx, base, step, 20, 32768U, 4,
                                       primes, prime_count, inv_p, label)) {
                    pass = 0;
                }
            }
            unsetenv("GPU_MARK_SPLIT_SLOTS");
            unsetenv("GPU_MARK_SPLIT");

            size_t early_count = 0;
            while (early_count < prime_count2 && primes2[early_count] <= 1000U)
                early_count++;
            gpu_sieve_ctx *early_ctx =
                gpu_sieve_init(device_id, early_count, 1U << 16);
            if (!early_ctx) {
                fprintf(stderr, "  FAIL: selected rows early context\n");
                pass = 0;
            }
            static const uint64_t selections[] = {
                0x8000000000000001ULL, 0xaaaaaaaa55555555ULL, UINT64_MAX
            };
            for (int split = 0; split < 2 && pass; split++) {
                setenv("GPU_MARK_SPLIT", split ? "1" : "0", 1);
                for (int odd = 0; odd < 2 && pass; odd++) {
                    mpz_set_ui(step, odd ? 255255U : 30030U);
                    for (int parity = 0; parity < 2 && pass; parity++) {
                        mpz_urandomb(base, rng, 64UL * 5UL - 32UL);
                        if (parity) mpz_setbit(base, 0); else mpz_clrbit(base, 0);
                        for (size_t si = 0;
                             si < sizeof(selections) / sizeof(selections[0]) && pass;
                             si++) {
                            snprintf(label, sizeof(label),
                                     "split=%d step=%s base=%s selection=%zu",
                                     split, odd ? "odd" : "even",
                                     parity ? "odd" : "even", si);
                            pass = run_selected_rows(
                                ctx, early_ctx, base, step, primes2, inv_p2,
                                prime_count2, early_count, 64, selections[si],
                                label);
                        }
                        snprintf(label, sizeof(label),
                                 "split=%d step=%s base=%s 7 rows",
                                 split, odd ? "odd" : "even",
                                 parity ? "odd" : "even");
                        if (pass)
                            pass = run_selected_rows(
                                ctx, early_ctx, base, step, primes2, inv_p2,
                                prime_count2, early_count, 7, 0x55U, label);
                    }
                }
            }
            unsetenv("GPU_MARK_SPLIT");
            gpu_sieve_destroy(early_ctx);
            mpz_clear(step);
            free(primes2);
            free(inv_p2);
        }
    }

    /* Pair-batch path (rows == 1): two windows marked by ONE kernel into the
       ping-pong bitmaps.  Run with GPU_MARK_SPLIT off (per-prime straggler
       walk) and on (chunked work items) — both must produce the CPU bitmap
       exactly.  Two window sizes: 16384 (table reaches past the window, so
       the split prefix and the sparse suffix are exercised together) and
       32768 (whole table below the window = pure split domain). */
    {
        mpz_t b0, b1;
        mpz_init(b0);
        mpz_init(b1);
        static const uint64_t pair_intervals[] = {16384U, 32768U};
        for (int split = 0; split < 2 && pass; split++) {
            setenv("GPU_MARK_SPLIT", split ? "1" : "0", 1);
            for (size_t ci = 0;
                 ci < sizeof(pair_intervals) / sizeof(pair_intervals[0]) &&
                 pass;
                 ci++) {
                for (int parity = 0; parity < 2 && pass; parity++) {
                    mpz_urandomb(b0, rng, 64UL * 20UL - 32UL);
                    mpz_urandomb(b1, rng, 64UL * 20UL - 32UL);
                    if (parity) {
                        mpz_setbit(b0, 0);
                        mpz_setbit(b1, 0);
                    } else {
                        mpz_clrbit(b0, 0);
                        mpz_clrbit(b1, 0);
                    }
                    snprintf(label, sizeof(label),
                             "pair rows1 parity=%s window=%llu split=%d",
                             parity ? "odd" : "even",
                             (unsigned long long)pair_intervals[ci], split);
                    if (!run_one_pair_batch(ctx, b0, b1, 20,
                                            pair_intervals[ci], primes,
                                            prime_count, inv_p, label)) {
                        pass = 0;
                    }
                }
            }
        }
        unsetenv("GPU_MARK_SPLIT");
        mpz_clear(b0);
        mpz_clear(b1);
    }

    mpz_clear(base);
    gmp_randclear(rng);
    gpu_sieve_destroy(ctx);
    free(primes);
    free(inv_p);

    return pass;
}
#endif /* WITH_CUDA */

#ifdef WITH_CUDA
static int run_wide_prime_mark_test(void) {
    const uint64_t p = (1ULL << 61) - 1ULL;
    gpu_sieve_ctx *ctx = gpu_sieve_init(0, 1, 64);
    if (!ctx) {
        fprintf(stderr, "  FAIL: wide-prime sieve context\n");
        return 0;
    }
    int pass = 1;
    for (unsigned fo = 0; fo < 2 && pass; ++fo) {
        for (unsigned distance = 0; distance < 128 && pass; ++distance) {
            const uint64_t residue = distance ? p - distance : 0;
            uint64_t expected = 0;
            for (unsigned slot = 0; slot < 64; ++slot)
                if ((residue + fo + 2ULL * slot) % p == 0)
                    expected |= 1ULL << slot;
            uint64_t bitmap = 0;
            if (!gpu_sieve_mark_high_primes(ctx, 64, fo, 0, &p, &residue,
                                            1, &bitmap, 1) ||
                bitmap != expected) {
                fprintf(stderr, "  FAIL: wide-prime first hit fo=%u distance=%u bitmap=%llx\n",
                        fo, distance, (unsigned long long)bitmap);
                pass = 0;
            }
        }
    }
    gpu_sieve_destroy(ctx);
    if (pass) printf("  OK  61-bit prime: 256 residue/parity cases, including empty bitmaps\n");
    return pass;
}
#endif

int main(void) {
#ifndef WITH_CUDA
    printf("[TEST] GPU sieve extract+pack parity: SKIP (built without WITH_CUDA)\n");
    return 0;
#else
    return run_wide_prime_mark_test() && run_gpu_sieve_parity_test() ? 0 : 1;
#endif
}
