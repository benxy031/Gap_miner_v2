/*
 * Copyright (C) 2026  GapMiner V2 contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Covering-system residue optimizer (see covering.h).
 */

#include "covering.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t g_rng_state;

/* Objective mode shared by both optimizers: 0 = minimize survivors
   (classic), 1 = maximize the longest contiguous covered run, 2 =
   lexicographic (minimize survivors first, then maximize the run),
   3 = expected blocks for a difficulty D (see covering.h). */
static int g_run_mode = 0;
static int g_lex_mode = 0;
static int g_blocks_mode = 0;
static double g_blocks_D = 0.0;
static double g_blocks_logbase = 1.0;

static uint64_t rng_next(void) {
    uint64_t x = g_rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_rng_state = x;
    return x;
}

/* First covered offset for residue r of prime p: j ≡ -r (mod p), j in (0,p]. */
static inline uint64_t first_hit(uint64_t p, uint64_t r) {
    uint64_t f = (p - (r % p)) % p;
    return f ? f : p;
}

/* Number of currently-uncovered offsets that residue r of prime p covers. */
static uint64_t count_cover(const uint8_t *covered, uint64_t gap_target,
                            uint64_t p, uint64_t r) {
    uint64_t c = 0;
    for (uint64_t j = first_hit(p, r); j < gap_target; j += p) {
        if (!covered[j])
            c++;
    }
    return c;
}

static void mark_cover(uint8_t *covered, uint64_t gap_target,
                       uint64_t p, uint64_t r) {
    for (uint64_t j = first_hit(p, r); j < gap_target; j += p)
        covered[j] = 1;
}

static uint64_t count_survivors(const uint8_t *covered, uint64_t gap_target) {
    uint64_t s = 0;
    for (uint64_t j = 1; j < gap_target; j++)
        if (!covered[j])
            s++;
    return s;
}

/* Longest contiguous covered run + survivor count of a bitmap. */
static void covered_stats(const uint8_t *covered, uint64_t gap_target,
                          uint64_t *longest_out, uint64_t *survivors_out) {
    uint64_t longest = 0, surv = 0;
    uint64_t j = 1;
    while (j < gap_target) {
        if (!covered[j]) {
            surv++;
            j++;
            continue;
        }
        uint64_t s = j;
        while (j < gap_target && covered[j])
            j++;
        uint64_t len = j - s;
        if (len > longest)
            longest = len;
    }
    *longest_out = longest;
    *survivors_out = surv;
}

/* Encoded solution score: lower is better.  Run-mode ranks the longest
 * covered run first and survivor count second; lex-mode ranks survivors
 * first and the run second; classic ranks survivors only.
 * gap_target is < 2^32 in all supported configurations. */
static uint64_t encode_score(uint64_t longest, uint64_t survivors,
                             uint64_t gap_target) {
    if (g_run_mode)
        return ((gap_target - longest) << 32) | survivors;
    if (g_lex_mode)
        return (survivors << 32) | (gap_target - longest);
    return survivors;
}

/* Expected-blocks cost over the bitmap: for every survivor, its forward
   covered run r; cost = SUM (1 - P(gap >= D)) scaled by 2^20, where
   P ~ exp(-max(0, D - r)/logbase).  A survivor whose run already reaches D
   costs nothing.  Total O(gap_target). */
static uint64_t blocks_cost(const uint8_t *covered, uint64_t gap_target) {
    double d_abs = g_blocks_D * g_blocks_logbase;
    double scale = 1048576.0;
    uint64_t cost = 0;
    uint64_t j = 1;
    while (j < gap_target) {
        if (!covered[j]) {
            uint64_t r = 0;
            uint64_t t = j + 1;
            while (t < gap_target && covered[t]) {
                t++;
                r++;
            }
            double pen;
            if ((double)r >= d_abs)
                pen = 0.0;
            else
                pen = 1.0 - exp(-(d_abs - (double)r) / g_blocks_logbase);
            cost += (uint64_t)(pen * scale + 0.5);
            j++;
            continue;
        }
        j++;
    }
    return cost;
}

/* Full evaluation of a residue set (builds its bitmap). */
static uint64_t eval_solution(const uint64_t *primes, const uint64_t *residues,
                              size_t n_primes, uint64_t gap_target,
                              uint64_t *longest_out, uint64_t *survivors_out) {
    uint8_t *covered = (uint8_t *)calloc(gap_target, 1);
    if (!covered) {
        if (longest_out) *longest_out = 0;
        if (survivors_out) *survivors_out = UINT64_MAX;
        return UINT64_MAX;
    }
    for (size_t i = 0; i < n_primes; i++)
        mark_cover(covered, gap_target, primes[i], residues[i]);
    uint64_t longest, surv;
    covered_stats(covered, gap_target, &longest, &surv);
    uint64_t score;
    if (g_blocks_mode) {
        uint64_t cost = blocks_cost(covered, gap_target);
        score = (cost << 32) | surv;
    } else {
        score = encode_score(longest, surv, gap_target);
    }
    free(covered);
    if (longest_out) *longest_out = longest;
    if (survivors_out) *survivors_out = surv;
    return score;
}

uint64_t covering_longest_run(const uint64_t *primes, const uint64_t *residues,
                              size_t n_primes, uint64_t gap_target) {
    if (!primes || !residues || n_primes == 0 || gap_target < 2)
        return 0;
    uint64_t longest, surv;
    eval_solution(primes, residues, n_primes, gap_target, &longest, &surv);
    return longest;
}

/* One-pass per-prime refinement targeting the longest covered run: for
 * each prime, rebuild the cover without it and pick the residue whose
 * marks merge covered runs into the longest run (tie-break: most newly
 * covered positions).  O(n_primes * gap_target). */
static void run_polish(const uint64_t *primes, size_t n_primes,
                       uint64_t gap_target, uint64_t *residues) {
    uint8_t *covered = (uint8_t *)malloc(gap_target);
    uint64_t *left = (uint64_t *)malloc(gap_target * sizeof(uint64_t));
    uint64_t *right = (uint64_t *)malloc(gap_target * sizeof(uint64_t));
    if (!covered || !left || !right) {
        free(covered);
        free(left);
        free(right);
        return;
    }

    for (size_t i = 0; i < n_primes; i++) {
        uint64_t p = primes[i];
        memset(covered, 0, gap_target);
        for (size_t k = 0; k < n_primes; k++) {
            if (k != i)
                mark_cover(covered, gap_target, primes[k], residues[k]);
        }

        /* Run boundaries of the bitmap without prime i. */
        uint64_t base_run = 0;
        uint64_t base_surv = 0;
        for (uint64_t j = 1; j < gap_target; ) {
            if (!covered[j]) {
                base_surv++;
                j++;
                continue;
            }
            uint64_t s = j;
            while (j < gap_target && covered[j])
                j++;
            uint64_t e = j - 1;
            if (e - s + 1 > base_run)
                base_run = e - s + 1;
            for (uint64_t t = s; t <= e; t++) {
                left[t] = s;
                right[t] = e;
            }
        }

        uint64_t best_r = residues[i];
        uint64_t best_run = 0, best_cov = 0, best_surv = base_surv;
        int first = 1;
        for (uint64_t r = 1; r < p; r++) {
            uint64_t run = base_run;
            uint64_t ncov = 0;
            for (uint64_t j = first_hit(p, r); j < gap_target; j += p) {
                if (covered[j])
                    continue;
                ncov++;
                uint64_t len = 1;
                if (j >= 1 && covered[j - 1])
                    len += right[j - 1] - left[j - 1] + 1;
                if (j + 1 < gap_target && covered[j + 1])
                    len += right[j + 1] - left[j + 1] + 1;
                if (len > run)
                    run = len;
            }
            int better;
            if (g_lex_mode) {
                uint64_t surv = base_surv - ncov;
                better = first || surv < best_surv ||
                         (surv == best_surv && run > best_run) ||
                         (surv == best_surv && run == best_run &&
                          ncov > best_cov);
                if (surv < best_surv)
                    best_surv = surv;
            } else {
                better = first || run > best_run ||
                         (run == best_run && ncov > best_cov);
            }
            if (better) {
                best_r = r;
                best_run = run;
                best_cov = ncov;
                first = 0;
            }
        }
        residues[i] = best_r;
    }

    free(covered);
    free(left);
    free(right);
}

/* Greedy pass: process primes in the given order, picking for each the
 * residue that covers the most currently-uncovered offsets (random tie-break
 * via the RNG).  Writes residues[] at the permuted indices. */
static void greedy_pass(const uint64_t *primes, size_t n_primes,
                        uint64_t gap_target, uint64_t *residues,
                        uint8_t *covered, const int *order) {
    memset(covered, 0, gap_target);
    for (size_t k = 0; k < n_primes; k++) {
        uint64_t p = primes[order[k]];
        uint64_t best_r = 1;
        uint64_t best_c = 0;
        for (uint64_t r = 1; r < p; r++) {
            uint64_t c = count_cover(covered, gap_target, p, r);
            if (c > best_c || (c == best_c && (rng_next() & 1u))) {
                best_c = c;
                best_r = r;
            }
        }
        residues[order[k]] = best_r;
        mark_cover(covered, gap_target, p, best_r);
    }
}

/* Single-prime local search: for each prime, rebuild the coverage without it
 * and re-pick the residue that covers the most. */
static void local_sweep(const uint64_t *primes, size_t n_primes,
                        uint64_t gap_target, uint64_t *residues) {
    uint8_t *covered = (uint8_t *)malloc(gap_target);
    if (!covered)
        return;

    for (size_t i = 0; i < n_primes; i++) {
        uint64_t p = primes[i];
        memset(covered, 0, gap_target);
        for (size_t k = 0; k < n_primes; k++) {
            if (k != i)
                mark_cover(covered, gap_target, primes[k], residues[k]);
        }
        uint64_t best_r = residues[i];
        uint64_t best_c = count_cover(covered, gap_target, p, best_r);
        for (uint64_t r = 1; r < p; r++) {
            uint64_t c = count_cover(covered, gap_target, p, r);
            if (c > best_c) {
                best_c = c;
                best_r = r;
            }
        }
        residues[i] = best_r;
    }

    free(covered);
}

uint64_t covering_count_survivors(const uint64_t *primes,
                                  const uint64_t *residues,
                                  size_t n_primes, uint64_t gap_target) {
    if (!primes || !residues || n_primes == 0 || gap_target < 2)
        return 0;
    uint8_t *covered = (uint8_t *)calloc(gap_target, 1);
    if (!covered)
        return 0;
    for (size_t i = 0; i < n_primes; i++)
        mark_cover(covered, gap_target, primes[i], residues[i]);
    uint64_t s = count_survivors(covered, gap_target);
    free(covered);
    return s;
}

uint64_t covering_survivors(const uint64_t *primes, const uint64_t *residues,
                            size_t n_primes, uint64_t gap_target,
                            uint64_t *survivors_out) {
    if (!primes || !residues || n_primes == 0 || gap_target < 2 || !survivors_out)
        return 0;
    uint8_t *covered = (uint8_t *)calloc(gap_target, 1);
    if (!covered)
        return 0;
    for (size_t i = 0; i < n_primes; i++)
        mark_cover(covered, gap_target, primes[i], residues[i]);
    uint64_t n = 0;
    for (uint64_t j = 1; j < gap_target; j++) {
        if (!covered[j])
            survivors_out[n++] = j;
    }
    free(covered);
    return n;
}

uint64_t covering_optimize(const uint64_t *primes, size_t n_primes,
                           uint64_t gap_target,
                           uint64_t *residues_out,
                           const struct covering_config *cfg) {
    if (!primes || !residues_out || n_primes == 0 || gap_target < 2 || !cfg)
        return 0;

    g_run_mode = cfg->run_objective != 0;
    g_lex_mode = cfg->lex_objective != 0;
    g_blocks_mode = cfg->blocks_objective != 0;
    g_blocks_D = cfg->difficulty_merit;
    g_blocks_logbase = cfg->logbase > 0.0 ? cfg->logbase : 1.0;
    g_rng_state = cfg->seed ? cfg->seed : 0x9e3779b97f4a7c15ULL;

    uint8_t *covered = (uint8_t *)malloc(gap_target);
    uint64_t *best_res = (uint64_t *)malloc(n_primes * sizeof(uint64_t));
    int *order = (int *)malloc(n_primes * sizeof(int));
    if (!covered || !best_res || !order) {
        free(covered);
        free(best_res);
        free(order);
        return 0;
    }

    uint32_t strength = cfg->strength ? cfg->strength : 1;
    uint32_t sweeps = cfg->local_sweeps;
    uint64_t best_score = UINT64_MAX;

    for (uint32_t s = 0; s < strength; s++) {
        /* Randomize prime order (Fisher-Yates) for diverse greedy restarts. */
        for (size_t i = 0; i < n_primes; i++)
            order[i] = (int)i;
        for (size_t i = n_primes - 1; i > 0; i--) {
            size_t j = (size_t)(rng_next() % (uint64_t)(i + 1));
            int t = order[i];
            order[i] = order[j];
            order[j] = t;
        }

        greedy_pass(primes, n_primes, gap_target, residues_out, covered, order);

        for (uint32_t sw = 0; sw < sweeps; sw++)
            local_sweep(primes, n_primes, gap_target, residues_out);

        uint64_t sc = eval_solution(primes, residues_out, n_primes,
                                    gap_target, NULL, NULL);
        if (sc < best_score) {
            best_score = sc;
            memcpy(best_res, residues_out, n_primes * sizeof(uint64_t));
        }
    }

    memcpy(residues_out, best_res, n_primes * sizeof(uint64_t));
    if (g_run_mode || g_lex_mode)
        run_polish(primes, n_primes, gap_target, residues_out);

    free(covered);
    free(best_res);
    free(order);
    return covering_count_survivors(primes, residues_out, n_primes,
                                    gap_target);
}

/* ── Evolutionary optimizer (GapMiner gen_crt --ctr-evolution semantics) ── */

/* Sweep primes in [fixed, n_primes), leaving the first `fixed` untouched. */
static void local_sweep_fixed(const uint64_t *primes, size_t n_primes,
                              uint64_t gap_target, uint64_t *residues,
                              size_t fixed) {
    uint8_t *covered = (uint8_t *)malloc(gap_target);
    if (!covered)
        return;
    for (size_t i = fixed; i < n_primes; i++) {
        uint64_t p = primes[i];
        memset(covered, 0, gap_target);
        for (size_t k = 0; k < n_primes; k++) {
            if (k != i)
                mark_cover(covered, gap_target, primes[k], residues[k]);
        }
        uint64_t best_r = residues[i];
        uint64_t best_c = count_cover(covered, gap_target, p, best_r);
        for (uint64_t r = 1; r < p; r++) {
            uint64_t c = count_cover(covered, gap_target, p, r);
            if (c > best_c) {
                best_c = c;
                best_r = r;
            }
        }
        residues[i] = best_r;
    }
    free(covered);
}

static size_t tournament_select(const uint64_t *score, uint32_t pop_size) {
    size_t a = (size_t)(rng_next() % pop_size);
    size_t b = (size_t)(rng_next() % pop_size);
    return (score[a] <= score[b]) ? a : b;   /* lower survivor count wins */
}

uint64_t covering_optimize_evolution(const uint64_t *primes, size_t n_primes,
                                     uint64_t gap_target,
                                     uint64_t *residues_out,
                                     const struct covering_evo_config *cfg) {
    if (!primes || !residues_out || n_primes == 0 || gap_target < 2 || !cfg)
        return 0;

    g_run_mode = cfg->run_objective != 0;
    g_lex_mode = cfg->lex_objective != 0;
    g_blocks_mode = cfg->blocks_objective != 0;
    g_blocks_D = cfg->difficulty_merit;
    g_blocks_logbase = cfg->logbase > 0.0 ? cfg->logbase : 1.0;
    g_rng_state = cfg->seed ? cfg->seed : 0x9e3779b97f4a7c15ULL;

    uint32_t pop_size = cfg->population ? cfg->population : 20;
    uint32_t strength = cfg->strength ? cfg->strength : 8;
    uint32_t sweeps = cfg->local_sweeps ? cfg->local_sweeps : 4;
    size_t fixed = cfg->fixed;
    if (fixed > n_primes)
        fixed = n_primes;

    uint8_t *covered = (uint8_t *)malloc(gap_target);
    int *order = (int *)malloc(n_primes * sizeof(int));
    uint64_t **pop = (uint64_t **)malloc((size_t)pop_size * sizeof(uint64_t *));
    uint64_t *score = (uint64_t *)malloc((size_t)pop_size * sizeof(uint64_t));
    uint64_t *child = (uint64_t *)malloc(n_primes * sizeof(uint64_t));
    if (!covered || !order || !pop || !score || !child) {
        free(covered);
        free(order);
        free(pop);
        free(score);
        free(child);
        return 0;
    }
    for (uint32_t i = 0; i < pop_size; i++)
        pop[i] = (uint64_t *)malloc(n_primes * sizeof(uint64_t));

    /* Initial population: `strength` diverse greedy solutions, the rest
     * random residues (all refined by a local sweep). */
    for (uint32_t i = 0; i < pop_size; i++) {
        if (pop[i] == NULL) {
            score[i] = UINT64_MAX;
            continue;
        }
        if (i < strength) {
            for (size_t k = 0; k < n_primes; k++)
                order[k] = (int)k;
            for (size_t k = n_primes - 1; k > 0; k--) {
                size_t j = (size_t)(rng_next() % (uint64_t)(k + 1));
                int t = order[k];
                order[k] = order[j];
                order[j] = t;
            }
            greedy_pass(primes, n_primes, gap_target, pop[i], covered, order);
        } else {
            for (size_t k = 0; k < n_primes; k++)
                pop[i][k] = 1 + (uint64_t)(rng_next() % (primes[k] - 1));
        }
        for (uint32_t s = 0; s < sweeps; s++)
            local_sweep_fixed(primes, n_primes, gap_target, pop[i], fixed);
        score[i] = eval_solution(primes, pop[i], n_primes, gap_target,
                                 NULL, NULL);
    }

    /* Evolution: tournament selection + crossover + mutation + local search,
     * replacing the worst individual when the child is better. */
    for (uint32_t gen = 0; gen < cfg->generations; gen++) {
        size_t a = tournament_select(score, pop_size);
        size_t b = tournament_select(score, pop_size);
        for (size_t k = 0; k < n_primes; k++)
            child[k] = (rng_next() & 1u) ? pop[a][k] : pop[b][k];

        /* Mutate non-fixed primes at a ~20% rate. */
        if (fixed < n_primes) {
            for (size_t k = fixed; k < n_primes; k++) {
                if ((rng_next() % 100u) < 20u)
                    child[k] = 1 + (uint64_t)(rng_next() % (primes[k] - 1));
            }
        }

        for (uint32_t s = 0; s < sweeps; s++)
            local_sweep_fixed(primes, n_primes, gap_target, child, fixed);

        uint64_t child_score = eval_solution(primes, child, n_primes,
                                             gap_target, NULL, NULL);
        size_t worst = 0;
        for (uint32_t i = 1; i < pop_size; i++)
            if (score[i] > score[worst])
                worst = i;
        if (child_score < score[worst]) {
            memcpy(pop[worst], child, n_primes * sizeof(uint64_t));
            score[worst] = child_score;
        }
    }

    size_t best = 0;
    for (uint32_t i = 1; i < pop_size; i++)
        if (score[i] < score[best])
            best = i;
    memcpy(residues_out, pop[best], n_primes * sizeof(uint64_t));

    /* Iterated local search: perturb 3-5 residues, re-sweep, keep if better. */
    for (uint32_t r = 0; r < cfg->ils_rounds; r++) {
        memcpy(child, residues_out, n_primes * sizeof(uint64_t));
        if (fixed < n_primes) {
            int k = 3 + (int)(rng_next() % 3u);
            for (int t = 0; t < k; t++) {
                size_t j = fixed + (size_t)(rng_next() % (uint64_t)(n_primes - fixed));
                child[j] = 1 + (uint64_t)(rng_next() % (primes[j] - 1));
            }
        }
        for (uint32_t s = 0; s < sweeps; s++)
            local_sweep_fixed(primes, n_primes, gap_target, child, fixed);
        uint64_t cs = eval_solution(primes, child, n_primes, gap_target,
                                    NULL, NULL);
        if (cs < score[best]) {
            memcpy(residues_out, child, n_primes * sizeof(uint64_t));
            score[best] = cs;
        }
    }

    if (g_run_mode || g_lex_mode)
        run_polish(primes, n_primes, gap_target, residues_out);

    uint64_t final = covering_count_survivors(primes, residues_out, n_primes,
                                              gap_target);

    for (uint32_t i = 0; i < pop_size; i++)
        free(pop[i]);
    free(covered);
    free(order);
    free(pop);
    free(score);
    free(child);
    return final;
}

uint64_t covering_survivors_run_ge(const uint64_t *primes,
                                  const uint64_t *residues,
                                  size_t n_primes, uint64_t window,
                                  uint64_t min_run) {
    if (!primes || !residues || n_primes == 0 || window < 2 || min_run == 0)
        return 0;
    uint8_t *covered = (uint8_t *)calloc(window, 1);
    if (!covered)
        return 0;
    for (size_t i = 0; i < n_primes; i++)
        mark_cover(covered, window, primes[i], residues[i]);

    uint64_t n = 0;
    uint64_t j = 1;
    while (j < window) {
        if (!covered[j]) {
            uint64_t r = 0;
            uint64_t t = j + 1;
            while (t < window && covered[t]) {
                t++;
                r++;
            }
            if (r >= min_run)
                n++;
            j++;
            continue;
        }
        j++;
    }
    free(covered);
    return n;
}

/* ── Incremental simulated annealing (covering_optimize_anneal) ──
 *
 * State per position j in [1, gap_target): cnt[j] = number of cover primes
 * hitting j, xr[j] = XOR of their indices (so the single coverer of a cnt==1
 * position is xr[j] in O(1)).  Per prime i: cls[i] = covered class
 * (j == cls[i] mod p_i, cls in [1,p)), U[i] = offsets covered only by i,
 * Z[i][c] = uncovered offsets in class c mod p_i.  Moving i to c' changes
 * the survivor count by exactly U[i] - Z[i][c'] (the classes are disjoint),
 * so a proposal costs O(1); only accepted moves touch the tables. */

struct ann_state {
    size_t n;
    uint64_t G;
    uint32_t *p;
    uint64_t *fm;      /* fastmod multipliers */
    uint32_t *cls;
    uint16_t *cnt;
    uint16_t *xr;
    uint32_t *zoff;
    uint32_t *Z;
    uint32_t *U;
    uint64_t surv;
};

static inline uint32_t ann_mod(uint32_t a, uint64_t m, uint32_t d) {
#if defined(__SIZEOF_INT128__)
    uint64_t low = m * a;
    return (uint32_t)(((unsigned __int128)low * d) >> 64);
#else
    (void)m;
    return a % d;
#endif
}

static void ann_free(struct ann_state *s) {
    free(s->p); free(s->fm); free(s->cls); free(s->cnt); free(s->xr);
    free(s->zoff); free(s->Z); free(s->U);
    memset(s, 0, sizeof(*s));
}

static int ann_alloc(struct ann_state *s, const uint64_t *primes, size_t n,
                     uint64_t G) {
    memset(s, 0, sizeof(*s));
    s->n = n;
    s->G = G;
    s->p = (uint32_t *)malloc(n * sizeof(uint32_t));
    s->fm = (uint64_t *)malloc(n * sizeof(uint64_t));
    s->cls = (uint32_t *)malloc(n * sizeof(uint32_t));
    s->cnt = (uint16_t *)malloc(G * sizeof(uint16_t));
    s->xr = (uint16_t *)malloc(G * sizeof(uint16_t));
    s->zoff = (uint32_t *)malloc((n + 1) * sizeof(uint32_t));
    s->U = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (!s->p || !s->fm || !s->cls || !s->cnt || !s->xr || !s->zoff || !s->U) {
        ann_free(s);
        return 0;
    }
    uint64_t tot = 0;
    for (size_t i = 0; i < n; i++) {
        s->p[i] = (uint32_t)primes[i];
        s->fm[i] = UINT64_C(0xFFFFFFFFFFFFFFFF) / s->p[i] + 1;
        s->zoff[i] = (uint32_t)tot;
        tot += primes[i];
    }
    s->zoff[n] = (uint32_t)tot;
    s->Z = (uint32_t *)malloc(tot * sizeof(uint32_t));
    if (!s->Z) {
        ann_free(s);
        return 0;
    }
    return 1;
}

/* Rebuild every table from cls[]. */
static void ann_rebuild(struct ann_state *s) {
    uint64_t G = s->G;
    memset(s->cnt, 0, G * sizeof(uint16_t));
    memset(s->xr, 0, G * sizeof(uint16_t));
    memset(s->Z, 0, (size_t)s->zoff[s->n] * sizeof(uint32_t));
    memset(s->U, 0, s->n * sizeof(uint32_t));
    for (size_t i = 0; i < s->n; i++) {
        uint32_t p = s->p[i];
        for (uint64_t j = s->cls[i]; j < G; j += p) {
            s->cnt[j]++;
            s->xr[j] ^= (uint16_t)i;
        }
    }
    s->surv = 0;
    for (uint64_t j = 1; j < G; j++) {
        if (s->cnt[j] == 0) {
            s->surv++;
            for (size_t k = 0; k < s->n; k++)
                s->Z[s->zoff[k] + ann_mod((uint32_t)j, s->fm[k], s->p[k])]++;
        } else if (s->cnt[j] == 1) {
            s->U[s->xr[j]]++;
        }
    }
}

static void ann_apply(struct ann_state *s, size_t i, uint32_t cnew) {
    uint32_t p = s->p[i];
    uint64_t G = s->G;
    size_t n = s->n;
    for (uint64_t j = s->cls[i]; j < G; j += p) {
        uint16_t c = --s->cnt[j];
        s->xr[j] ^= (uint16_t)i;
        if (c == 0) {
            s->surv++;
            for (size_t k = 0; k < n; k++)
                s->Z[s->zoff[k] + ann_mod((uint32_t)j, s->fm[k], s->p[k])]++;
        } else if (c == 1) {
            s->U[s->xr[j]]++;
        }
    }
    uint32_t u = 0;
    for (uint64_t j = cnew; j < G; j += p) {
        uint16_t c = s->cnt[j];
        if (c == 0) {
            s->surv--;
            u++;
            for (size_t k = 0; k < n; k++)
                s->Z[s->zoff[k] + ann_mod((uint32_t)j, s->fm[k], s->p[k])]--;
        } else if (c == 1) {
            s->U[s->xr[j]]--;
        }
        s->cnt[j] = (uint16_t)(c + 1);
        s->xr[j] ^= (uint16_t)i;
    }
    s->U[i] = u;
    s->cls[i] = cnew;
}

static uint64_t ann_rng(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * UINT64_C(0x2545F4914F6CDD1D);
}

uint64_t covering_optimize_anneal(const uint64_t *primes, size_t n_primes,
                                  uint64_t gap_target,
                                  uint64_t *residues_inout,
                                  const struct covering_anneal_config *cfg) {
    if (!primes || !residues_inout || n_primes == 0 || n_primes > 65535 ||
        gap_target < 2 || gap_target > UINT32_MAX || !cfg)
        return 0;

    uint64_t moves = cfg->moves ? cfg->moves : 20000000ULL;
    uint32_t rounds = cfg->rounds ? cfg->rounds : 4;
    double t0 = cfg->t_start > 0.0 ? cfg->t_start : 1.5;
    double t1 = cfg->t_end > 0.0 ? cfg->t_end : 0.08;
    if (t1 > t0)
        t1 = t0;
    uint64_t rs = cfg->seed ? cfg->seed : 0x9e3779b97f4a7c15ULL;
    size_t fixed = cfg->fixed < n_primes ? cfg->fixed : n_primes;

    if (!cfg->use_init) {
        uint8_t *covered = (uint8_t *)malloc(gap_target);
        int *order = (int *)malloc(n_primes * sizeof(int));
        if (!covered || !order) {
            free(covered);
            free(order);
            return 0;
        }
        g_rng_state = rs;
        g_run_mode = g_lex_mode = g_blocks_mode = 0;
        for (size_t k = 0; k < n_primes; k++)
            order[k] = (int)k;
        for (size_t k = n_primes - 1; k > 0; k--) {
            size_t j = (size_t)(rng_next() % (uint64_t)(k + 1));
            int t = order[k];
            order[k] = order[j];
            order[j] = t;
        }
        greedy_pass(primes, n_primes, gap_target, residues_inout, covered,
                    order);
        local_sweep(primes, n_primes, gap_target, residues_inout);
        free(covered);
        free(order);
    }

    struct ann_state s;
    if (!ann_alloc(&s, primes, n_primes, gap_target))
        return 0;
    size_t *mov = (size_t *)malloc(n_primes * sizeof(size_t));
    uint32_t *best_cls = (uint32_t *)malloc(n_primes * sizeof(uint32_t));
    if (!mov || !best_cls) {
        free(mov);
        free(best_cls);
        ann_free(&s);
        return 0;
    }
    size_t n_mov = 0;
    for (size_t i = 0; i < n_primes; i++) {
        uint64_t p = primes[i];
        uint64_t r = residues_inout[i] % p;
        if (r == 0)
            r = 1;   /* class 0 would cover the anchor; not a legal residue */
        s.cls[i] = (uint32_t)((p - r) % p);
        if (i >= fixed && p > 2)
            mov[n_mov++] = i;
    }
    ann_rebuild(&s);
    uint64_t best = s.surv;
    memcpy(best_cls, s.cls, n_primes * sizeof(uint32_t));

    /* Acceptance thresholds for an uphill step of d survivors, refreshed
       every 4096 proposals as the temperature falls geometrically. */
    enum { ANN_DMAX = 64, ANN_TICK = 4096 };
    uint32_t thr[ANN_DMAX + 1];

    for (uint32_t round = 0; n_mov > 0 && round < rounds; round++) {
        if (round > 0) {
            memcpy(s.cls, best_cls, n_primes * sizeof(uint32_t));
            ann_rebuild(&s);
        }
        uint64_t ticks = (moves + ANN_TICK - 1) / ANN_TICK;
        double decay = ticks > 1 ? pow(t1 / t0, 1.0 / (double)(ticks - 1))
                                 : 1.0;
        double T = t0;
        for (uint64_t t = 0; t < ticks; t++, T *= decay) {
            thr[0] = UINT32_MAX;
            for (int d = 1; d <= ANN_DMAX; d++)
                thr[d] = (uint32_t)(exp(-(double)d / T) * 4294967295.0);
            for (uint32_t m = 0; m < ANN_TICK; m++) {
                uint64_t x = ann_rng(&rs);
                size_t i = mov[(uint32_t)x % (uint32_t)n_mov];
                uint32_t p = s.p[i];
                uint32_t c = 1 + (uint32_t)((x >> 32) % (uint64_t)(p - 1));
                if (c == s.cls[i])
                    continue;
                int64_t d = (int64_t)s.U[i] - (int64_t)s.Z[s.zoff[i] + c];
                if (d > 0) {
                    if (d > ANN_DMAX)
                        continue;
                    if ((uint32_t)ann_rng(&rs) >= thr[d])
                        continue;
                }
                ann_apply(&s, i, c);
                if (s.surv < best) {
                    best = s.surv;
                    memcpy(best_cls, s.cls, n_primes * sizeof(uint32_t));
                }
            }
        }
    }

    for (size_t i = 0; i < n_primes; i++) {
        uint64_t p = primes[i];
        residues_inout[i] = (p - best_cls[i]) % p;
    }
    free(mov);
    free(best_cls);
    ann_free(&s);

    if (cfg->lex_polish) {
        g_run_mode = 0;
        g_blocks_mode = 0;
        g_lex_mode = 1;
        run_polish(primes, n_primes, gap_target, residues_inout);
        g_lex_mode = 0;
    }
    return covering_count_survivors(primes, residues_inout, n_primes,
                                    gap_target);
}

/* ── GAP_HUNT yield model / optimizer (see covering.h) ──
 *
 * Works on the walker's odd offsets only: slot s <-> t = t0 + 2s with t0 the
 * first odd offset >= span_lo.  Cover prime p (odd) marks t == c+1 (mod p),
 * i.e. slots s == (c+1-t0)/2 (mod p). */

struct yld_state {
    size_t n;
    uint32_t *p;
    uint32_t *inv2;
    uint32_t *cls;
    uint16_t *cnt;
    uint32_t *pre;
    uint32_t ns;
    int64_t t0;
    int64_t span_hi;
    double q;
    double *powt;
    size_t nt;
    uint32_t *h;
    int64_t *amax;     /* last valid start slot per target, -1 = none */
    double *w;
    double *y;
    int exact;         /* targets are exact gap lengths (cfg->gaps) */
};

static void yld_free(struct yld_state *s) {
    free(s->p); free(s->inv2); free(s->cls); free(s->cnt); free(s->pre);
    free(s->powt); free(s->h); free(s->amax); free(s->w); free(s->y);
    memset(s, 0, sizeof(*s));
}

static uint32_t yld_s0(const struct yld_state *s, size_t i, uint32_t c) {
    int64_t p = s->p[i];
    int64_t d = ((int64_t)c + 1 - s->t0) % p;
    if (d < 0)
        d += p;
    return (uint32_t)(((uint64_t)d * s->inv2[i]) % (uint64_t)p);
}

static void yld_mark(struct yld_state *s, size_t i, uint32_t c, int delta) {
    uint32_t p = s->p[i];
    if (p == 2)
        return;   /* prime 2 is the odd-offset restriction itself */
    for (uint32_t k = yld_s0(s, i, c); k < s->ns; k += p)
        s->cnt[k] = (uint16_t)(s->cnt[k] + delta);
}

/* Returns -SUM w_k ln Y_k and fills s->y. */
static double yld_eval(struct yld_state *s) {
    uint32_t ns = s->ns;
    s->pre[0] = 0;
    for (uint32_t k = 0; k < ns; k++)
        s->pre[k + 1] = s->pre[k] + (s->cnt[k] == 0);
    double e = 0.0;
    for (size_t t = 0; t < s->nt; t++) {
        double sum = 0.0;
        uint32_t h = s->h[t];
        for (int64_t a = 0; a <= s->amax[t]; a++) {
            if (s->cnt[a])
                continue;
            uint64_t end = (uint64_t)a + h;
            if (end >= ns)
                end = ns - 1;
            if (s->exact) {
                /* both fences prime: endpoint must be uncovered too */
                if (s->cnt[end])
                    continue;
                sum += s->powt[s->pre[end] - s->pre[a + 1]];
            } else {
                sum += s->powt[s->pre[end + 1] - s->pre[a + 1]];
            }
        }
        s->y[t] = (s->exact ? s->q * s->q : s->q) * sum;
        e -= s->w[t] * log(s->y[t] > 1e-300 ? s->y[t] : 1e-300);
    }
    return e;
}

static int yld_init(struct yld_state *s, const uint64_t *primes,
                    const uint64_t *residues, size_t n,
                    const struct covering_yield_config *cfg) {
    memset(s, 0, sizeof(*s));
    if (!primes || !residues || !cfg || n == 0 || n > 65535 ||
        cfg->n_targets == 0 || (!cfg->merits && !cfg->gaps) ||
        cfg->logn <= 0.0 || cfg->span_hi <= cfg->span_lo + 2)
        return -1;
    int have_two = 0;
    for (size_t i = 0; i < n; i++)
        if (primes[i] == 2 && residues[i] % 2 == 1)
            have_two = 1;
    if (!have_two)
        return -1;
    s->n = n;
    s->exact = cfg->gaps != NULL;
    s->t0 = cfg->span_lo + ((cfg->span_lo % 2 == 0) ? 1 : 0);
    s->span_hi = cfg->span_hi;
    s->ns = (uint32_t)((cfg->span_hi - s->t0 + 1) / 2);
    s->nt = cfg->n_targets;
    s->p = (uint32_t *)malloc(n * sizeof(uint32_t));
    s->inv2 = (uint32_t *)malloc(n * sizeof(uint32_t));
    s->cls = (uint32_t *)malloc(n * sizeof(uint32_t));
    s->cnt = (uint16_t *)calloc(s->ns, sizeof(uint16_t));
    s->pre = (uint32_t *)malloc((s->ns + 1) * sizeof(uint32_t));
    s->powt = (double *)malloc((s->ns + 1) * sizeof(double));
    s->h = (uint32_t *)malloc(s->nt * sizeof(uint32_t));
    s->amax = (int64_t *)malloc(s->nt * sizeof(int64_t));
    s->w = (double *)malloc(s->nt * sizeof(double));
    s->y = (double *)malloc(s->nt * sizeof(double));
    if (!s->p || !s->inv2 || !s->cls || !s->cnt || !s->pre || !s->powt ||
        !s->h || !s->amax || !s->w || !s->y) {
        yld_free(s);
        return -2;
    }
    double mert = 1.0;
    for (size_t i = 0; i < n; i++) {
        uint64_t p = primes[i];
        s->p[i] = (uint32_t)p;
        s->inv2[i] = (uint32_t)((p + 1) / 2);
        uint64_t r = residues[i] % p;
        if (r == 0)
            r = 1;
        s->cls[i] = (uint32_t)((p - r) % p);
        mert *= (double)p / (double)(p - 1);
    }
    s->q = mert / cfg->logn;
    for (uint32_t k = 0; k <= s->ns; k++)
        s->powt[k] = pow(1.0 - s->q, (double)k);
    for (size_t t = 0; t < s->nt; t++) {
        int64_t g;
        if (s->exact) {
            uint64_t gg = cfg->gaps[t];
            if (gg < 2) {
                yld_free(s);
                return -1;
            }
            if (gg & 1ULL)
                gg++;
            g = (int64_t)gg;
            s->h[t] = (uint32_t)(g / 2);
        } else {
            g = (int64_t)ceil(cfg->merits[t] * cfg->logn);
            s->h[t] = (uint32_t)((g - 1) / 2);
        }
        /* start slot a qualifies iff t0 + 2a + g < span_hi */
        int64_t lim = cfg->span_hi - g - s->t0 - 1;
        s->amax[t] = lim < 0 ? -1 : lim / 2;
        if (s->amax[t] >= (int64_t)s->ns)
            s->amax[t] = (int64_t)s->ns - 1;
        s->w[t] = cfg->weights ? cfg->weights[t] : 1.0;
    }
    for (size_t i = 0; i < n; i++)
        yld_mark(s, i, s->cls[i], +1);
    return 0;
}

void covering_hunt_geometry(uint32_t shift, uint64_t gap_target,
                            double min_merit,
                            struct covering_yield_config *cfg) {
    double logbase = (256.0 + (double)shift) * log(2.0);
    uint64_t back = (uint64_t)ceil(2.0 * logbase);
    if (back < 4096)
        back = 4096;
    if (back & 1ULL)
        back++;
    uint64_t scan = gap_target + (uint64_t)ceil(18.0 * logbase);
    uint64_t need = (uint64_t)ceil(min_merit * logbase) +
                    (uint64_t)ceil(2.0 * logbase);
    if (need > scan)
        scan = need;
    cfg->span_lo = -(int64_t)back;
    cfg->span_hi = (int64_t)scan;
    cfg->logn = (255.0 + (double)shift) * log(2.0);
}

int covering_hunt_yield(const uint64_t *primes, const uint64_t *residues,
                        size_t n_primes,
                        const struct covering_yield_config *cfg,
                        double *yield_out) {
    struct yld_state s;
    if (yld_init(&s, primes, residues, n_primes, cfg) != 0)
        return -1;
    yld_eval(&s);
    if (yield_out)
        memcpy(yield_out, s.y, s.nt * sizeof(double));
    yld_free(&s);
    return 0;
}

uint64_t covering_optimize_yield(const uint64_t *primes, size_t n_primes,
                                 uint64_t gap_target,
                                 uint64_t *residues_inout,
                                 const struct covering_yield_config *cfg,
                                 double *yield_out) {
    struct yld_state s;
    if (yld_init(&s, primes, residues_inout, n_primes, cfg) != 0)
        return 0;
    uint64_t moves = cfg->moves ? cfg->moves : 2000000ULL;
    uint32_t rounds = cfg->rounds ? cfg->rounds : 4;
    double t0 = cfg->t_start > 0.0 ? cfg->t_start : 0.02;
    double t1 = cfg->t_end > 0.0 ? cfg->t_end : 0.0005;
    if (t1 > t0)
        t1 = t0;
    uint64_t rs = cfg->seed ? cfg->seed : 0x9e3779b97f4a7c15ULL;
    size_t fixed = cfg->fixed < n_primes ? cfg->fixed : n_primes;

    size_t *mov = (size_t *)malloc(n_primes * sizeof(size_t));
    uint32_t *best_cls = (uint32_t *)malloc(n_primes * sizeof(uint32_t));
    if (!mov || !best_cls) {
        free(mov);
        free(best_cls);
        yld_free(&s);
        return 0;
    }
    size_t n_mov = 0;
    for (size_t i = fixed; i < n_primes; i++)
        if (s.p[i] > 2)
            mov[n_mov++] = i;

    double e = yld_eval(&s);
    double best = e;
    memcpy(best_cls, s.cls, n_primes * sizeof(uint32_t));

    for (uint32_t round = 0; n_mov > 0 && round < rounds; round++) {
        if (round > 0) {
            for (size_t i = 0; i < n_primes; i++) {
                if (s.cls[i] != best_cls[i]) {
                    yld_mark(&s, i, s.cls[i], -1);
                    s.cls[i] = best_cls[i];
                    yld_mark(&s, i, s.cls[i], +1);
                }
            }
            e = yld_eval(&s);
        }
        double decay = moves > 1 ? pow(t1 / t0, 1.0 / (double)(moves - 1))
                                 : 1.0;
        double T = t0;
        for (uint64_t m = 0; m < moves; m++, T *= decay) {
            uint64_t x = ann_rng(&rs);
            size_t i = mov[(uint32_t)x % (uint32_t)n_mov];
            uint32_t p = s.p[i];
            uint32_t c = 1 + (uint32_t)((x >> 32) % (uint64_t)(p - 1));
            uint32_t old = s.cls[i];
            if (c == old)
                continue;
            yld_mark(&s, i, old, -1);
            yld_mark(&s, i, c, +1);
            double e2 = yld_eval(&s);
            double d = e2 - e;
            if (d <= 0.0 ||
                (double)(ann_rng(&rs) >> 11) * (1.0 / 9007199254740992.0) <
                    exp(-d / T)) {
                s.cls[i] = c;
                e = e2;
                if (e < best) {
                    best = e;
                    memcpy(best_cls, s.cls, n_primes * sizeof(uint32_t));
                }
            } else {
                yld_mark(&s, i, c, -1);
                yld_mark(&s, i, old, +1);
            }
        }
    }

    for (size_t i = 0; i < n_primes; i++) {
        if (s.cls[i] != best_cls[i]) {
            yld_mark(&s, i, s.cls[i], -1);
            s.cls[i] = best_cls[i];
            yld_mark(&s, i, s.cls[i], +1);
        }
        uint64_t p = primes[i];
        residues_inout[i] = (p - best_cls[i]) % p;
    }
    yld_eval(&s);
    if (yield_out)
        memcpy(yield_out, s.y, s.nt * sizeof(double));
    free(mov);
    free(best_cls);
    yld_free(&s);
    return covering_count_survivors(primes, residues_inout, n_primes,
                                    gap_target);
}
