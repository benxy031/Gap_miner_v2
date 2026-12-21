/*
 * Copyright (C) 2026  GapMiner V2 contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CRT runtime test: generate a covering, write a CRT file, load it, verify the
 * template coverage and the CRT alignment, and confirm the aligned window is
 * prime-poor relative to the natural density (the covering effect).
 */

#include "../new_src/covering.h"
#include "../new_src/crt_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <gmp.h>

#define MAX_PRIMES 128

static uint64_t primes[MAX_PRIMES];
static size_t prime_count = 0;

static void gen_primes(void) {
    int limit = 1200;
    char *comp = (char *)calloc((size_t)limit, 1);
    for (int f = 2; f * f < limit; f++)
        if (!comp[f])
            for (int m = f * f; m < limit; m += f)
                comp[m] = 1;
    for (int v = 2; v < limit && prime_count < MAX_PRIMES; v++)
        if (!comp[v])
            primes[prime_count++] = (uint64_t)v;
    free(comp);
}

static double primorial_log2(size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; i++)
        acc += log2((double)primes[i]);
    return acc;
}

/* The GAP_HUNT yield model (covering_hunt_yield) must score exactly the
   pattern the walker marks: with a 1-offset gap every uncovered odd t in
   [1, window) contributes q, so Y/q must equal the template's survivors. */
static int yield_matches_template(const struct crt_runtime *r) {
    uint64_t res[MAX_PRIMES * 2], ps[MAX_PRIMES * 2];
    if (r->n_primes > MAX_PRIMES * 2)
        return 0;
    double mert = 1.0;
    size_t k = 0;
    for (uint32_t i = 0; i < r->n_primes; i++) {
        uint64_t p = r->primes[i];
        if (r->offsets[i] % p == 0)
            continue;   /* offset-0 rows are excluded by the runtime */
        ps[k] = p;
        res[k++] = (p - (r->offsets[i] % p)) % p;
        mert *= (double)p / (double)(p - 1);
    }
    struct covering_yield_config yc;
    memset(&yc, 0, sizeof(yc));
    double m = 1e-7, y = 0.0;
    yc.span_lo = 0;
    yc.span_hi = (int64_t)r->window + 1;
    yc.logn = 1e6;
    yc.merits = &m;
    yc.n_targets = 1;
    if (covering_hunt_yield(ps, res, k, &yc, &y) != 0)
        return 0;
    double count = y / (mert / yc.logn);
    printf("  yield model survivors=%.1f template survivors=%llu\n", count,
           (unsigned long long)r->n_survivors);
    return fabs(count - (double)r->n_survivors) < 0.5;
}

/* The exact-gap yield (covering_yield_config.gaps, the record objective) must
   equal a direct pairwise sum over the cover's uncovered odd slots:
       E(g) = q^2 * SUM_{a, a+g uncovered} (1-q)^(#uncovered strictly between)
   Small synthetic geometry with a brute-force reference independent of
   yld_eval. */
static int yield_exact_matches_definition(void) {
    static const uint64_t ps[4] = {2, 3, 5, 7};
    static const uint64_t offs[4] = {1, 2, 4, 1};
    uint64_t res[4];
    for (int i = 0; i < 4; i++)
        res[i] = (ps[i] - offs[i] % ps[i]) % ps[i];
    struct covering_yield_config yc;
    memset(&yc, 0, sizeof(yc));
    yc.span_lo = -64;
    yc.span_hi = 64;
    yc.logn = 100.0;
    uint64_t gaps[2] = {12, 20};
    yc.gaps = gaps;
    yc.n_targets = 2;
    double y[2] = {0.0, 0.0};
    if (covering_hunt_yield(ps, res, 4, &yc, y) != 0) {
        printf("FAIL: exact-gap yield returned an error\n");
        return 1;
    }
    int64_t t0 = yc.span_lo + ((yc.span_lo % 2 == 0) ? 1 : 0);
    uint32_t ns = (uint32_t)((yc.span_hi - t0 + 1) / 2);
    double mert = 1.0;
    for (int i = 0; i < 4; i++)
        mert *= (double)ps[i] / (double)(ps[i] - 1);
    double q = mert / yc.logn;
    int fail = 0;
    for (int t = 0; t < 2; t++) {
        uint32_t h = (uint32_t)(gaps[t] / 2);
        double acc = 0.0;
        for (uint32_t a = 0; a + h < ns; a++) {
            int64_t ta = t0 + 2 * (int64_t)a;
            int cov_a = 0, cov_b = 0;
            for (int i = 1; i < 4; i++) {
                uint64_t p = ps[i];
                if ((ta - (int64_t)(offs[i] + 1)) % (int64_t)p == 0)
                    cov_a = 1;
                if ((ta + (int64_t)gaps[t] - (int64_t)(offs[i] + 1)) %
                        (int64_t)p == 0)
                    cov_b = 1;
            }
            if (cov_a || cov_b)
                continue;
            int between = 0;
            for (uint32_t b = a + 1; b < a + h; b++) {
                int64_t tx = t0 + 2 * (int64_t)b;
                int cov = 0;
                for (int i = 1; i < 4; i++)
                    if ((tx - (int64_t)(offs[i] + 1)) % (int64_t)ps[i] == 0)
                        cov = 1;
                if (!cov)
                    between++;
            }
            acc += q * q * pow(1.0 - q, (double)between);
        }
        double tol = 1e-12 * (acc > 0.0 ? acc : 1.0) + 1e-15;
        if (fabs(acc - y[t]) > tol) {
            printf("FAIL: exact yield g=%llu: model %.12e vs brute %.12e\n",
                   (unsigned long long)gaps[t], y[t], acc);
            fail = 1;
        } else {
            printf("OK: exact yield g=%llu matches brute force (%.6e)\n",
                   (unsigned long long)gaps[t], y[t]);
        }
    }
    return fail;
}

int main(int argc, char **argv) {
    gen_primes();

    int failures = 0;
    size_t n = 98;               /* 98 primes: 2..521 (shift-720 design) */
    double merit = 39.0;
    int ctr_bits = 8;
    int shift = (int)ceil(primorial_log2(n)) + ctr_bits;
    uint64_t gap_target = (uint64_t)ceil(merit * (256.0 + shift) * log(2.0));

    uint64_t residues[MAX_PRIMES];
    struct covering_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.strength = 8;
    cfg.local_sweeps = 8;
    cfg.ils_rounds = 0;
    cfg.pair_search = 0;
    cfg.seed = 20260823;

    uint64_t candidates = covering_optimize(primes, n, gap_target, residues, &cfg);

    /* Write a temp CRT file in the gen_crt text format. */
    const char *tmp = "/tmp/test_crt_runtime_crt.txt";
    FILE *f = fopen(tmp, "w");
    if (!f) {
        printf("FAIL: cannot open temp file\n");
        return 1;
    }
    fprintf(f, "# test crt file\n");
    fprintf(f, "n_primes %zu\n", n);
    fprintf(f, "merit %.2f\n", merit);
    fprintf(f, "shift %d\n", shift);
    fprintf(f, "gap_target %llu\n", (unsigned long long)gap_target);
    fprintf(f, "n_candidates %llu\n", (unsigned long long)candidates);
    for (size_t i = 0; i < n; i++) {
        uint64_t p = primes[i];
        uint64_t off = (p - residues[i]) % p;
        fprintf(f, "%llu %llu\n", (unsigned long long)p, (unsigned long long)off);
    }
    fclose(f);

    struct crt_runtime rt;
    if (!crt_runtime_load(&rt, tmp)) {
        printf("FAIL: crt_runtime_load\n");
        return 1;
    }

    printf("n_primes=%u shift=%u gap_target=%llu window=%llu\n",
           rt.n_primes, rt.shift, (unsigned long long)rt.gap_target,
           (unsigned long long)rt.window);
    printf("file n_candidates=%llu  template survivors=%llu\n",
           (unsigned long long)candidates, (unsigned long long)rt.n_survivors);

    /* Mining scans a window of 2 * needed_gap at the MINING merit (lower than
     * the file's design merit).  The covering concentrates coverage inside
     * [1, gap_target), so the prime-poor effect only shows at that width. */
    {
        double logbase = (256.0 + shift) * log(2.0);
        uint64_t needed_gap = (uint64_t)ceil(22.0 * logbase);
        uint64_t scan_window = 2 * needed_gap;
        if (!crt_runtime_set_window(&rt, scan_window)) {
            printf("FAIL: crt_runtime_set_window\n");
            failures++;
        }
        printf("mining window=%llu (needed_gap=%llu, merit 22)\n",
               (unsigned long long)scan_window, (unsigned long long)needed_gap);
    }

    if (!yield_matches_template(&rt)) {
        printf("FAIL: yield model pattern != walker template\n");
        failures++;
    } else {
        printf("OK: yield model scores the walker template\n");
    }

    failures += yield_exact_matches_definition();

    /* The template survivors in [1, gap_target) must match n_candidates. */
    {
        uint64_t *surv0 = (uint64_t *)malloc((rt.window + 1) * sizeof(uint64_t));
        uint64_t ns0 = crt_runtime_survivors(&rt, surv0);
        uint64_t in_gap = 0;
        for (uint64_t k = 0; k < ns0; k++)
            if (surv0[k] < rt.gap_target)
                in_gap++;
        free(surv0);

        printf("  survivors in [1, gap_target) = %llu (file says %llu)\n",
               (unsigned long long)in_gap, (unsigned long long)candidates);
        if (in_gap > candidates + 2 || in_gap + 2 < candidates) {
            printf("FAIL: gap-range survivors %llu vs candidates %llu\n",
                   (unsigned long long)in_gap,
                   (unsigned long long)candidates);
            failures++;
        } else {
            printf("OK: gap-range survivors match n_candidates\n");
        }
    }

    /* Check many headers so the cached cover residue is validated across
       different H values, including all-zero and all-one-bit patterns. */
    uint8_t h256[32];
    mpz_t nadd0, base0, cand;
    mpz_inits(nadd0, base0, cand, NULL);
    int aligned = 1;
    for (int sample = 0; sample < 128 && aligned; sample++) {
        for (int i = 0; i < 32; i++) {
            if (sample == 0)
                h256[i] = 0;
            else if (sample == 1)
                h256[i] = 0xff;
            else
                h256[i] = (uint8_t)(sample * 37 + i * 53);
        }
        if (crt_runtime_align(nadd0, h256, (uint32_t)shift, &rt) != 0) {
            aligned = 0;
            break;
        }
        mpz_import(base0, 32, 1, 1, 0, 0, h256);
        mpz_mul_2exp(base0, base0, (unsigned long)shift);
        mpz_add(cand, base0, nadd0);
        if (mpz_odd_p(cand))
            mpz_sub_ui(cand, cand, 1);   /* parity adjustment (rt.adj) */

        if (mpz_sgn(nadd0) < 0 || mpz_cmp(nadd0, rt.primorial) >= 0) {
            aligned = 0;
            break;
        }
        for (uint32_t i = 0; i < rt.n_primes; i++) {
            if (rt.offsets[i] == 0)
                continue;
            uint64_t p = rt.primes[i];
            uint64_t expect = (p - ((rt.offsets[i] + rt.adj) % p)) % p;
            if (mpz_fdiv_ui(cand, p) != expect) {
                aligned = 0;
                break;
            }
        }
    }
    if (!aligned) {
        printf("FAIL: CRT alignment violated across header samples\n");
        failures++;
    } else {
        printf("OK: CRT alignment correct across 128 headers\n");
    }

    /* Count primes in the aligned window (odd offsets) vs natural density. */
    for (int i = 0; i < 32; i++)
        h256[i] = (uint8_t)(i * 37 + 11);
    if (crt_runtime_align(nadd0, h256, (uint32_t)shift, &rt) != 0) {
        printf("FAIL: crt_runtime_align for prime-count sample\n");
        failures++;
    }
    mpz_import(base0, 32, 1, 1, 0, 0, h256);
    mpz_mul_2exp(base0, base0, (unsigned long)shift);
    uint64_t *surv = (uint64_t *)malloc((rt.window + 1) * sizeof(uint64_t));
    uint64_t ns = crt_runtime_survivors(&rt, surv);
    uint64_t prime_count_window = 0;
    for (uint64_t k = 0; k < ns; k++) {
        mpz_set(cand, base0);
        mpz_add(cand, cand, nadd0);
        if (mpz_odd_p(cand))
            mpz_sub_ui(cand, cand, 1);
        mpz_add_ui(cand, cand, (uint64_t)surv[k]);
        if (mpz_probab_prime_p(cand, 12) > 0)
            prime_count_window++;
    }

    double logbase = (256.0 + shift) * log(2.0);
    double natural = (double)rt.window / logbase;
    printf("window primes=%llu  natural~%.1f  ratio=%.2f\n",
           (unsigned long long)prime_count_window, natural,
           natural > 0.0 ? (double)prime_count_window / natural : 0.0);

    if (natural > 4.0 && (double)prime_count_window > natural * 0.9) {
        printf("FAIL: window is NOT prime-poor (>= 90%% of natural density)\n");
        failures++;
    } else {
        printf("OK: aligned window is prime-poor (covering effect)\n");
    }

    free(surv);
    mpz_clears(nadd0, base0, cand, NULL);
    crt_runtime_free(&rt);
    remove(tmp);

    /* Per-file load check (mining fleet sanity): load every file passed on
       the command line and verify it parses + window/template build. */
    for (int a = 1; a < argc; a++) {
        struct crt_runtime frt;
        memset(&frt, 0, sizeof(frt));
        if (!crt_runtime_load(&frt, argv[a])) {
            printf("FAIL: load %s\n", argv[a]);
            failures++;
            continue;
        }
        printf("load OK: %s  n_primes=%u shift=%u gap_target=%llu "
               "window=%llu survivors=%llu\n",
               argv[a], frt.n_primes, frt.shift,
               (unsigned long long)frt.gap_target,
               (unsigned long long)frt.window,
               (unsigned long long)frt.n_survivors);
        if (!yield_matches_template(&frt)) {
            printf("FAIL: yield model pattern != walker template for %s\n",
                   argv[a]);
            failures++;
        }
        crt_runtime_free(&frt);
    }

    if (failures == 0) {
        printf("\nALL TESTS PASSED\n");
        return 0;
    }
    printf("\n%d TEST(S) FAILED\n", failures);
    return 1;
}
