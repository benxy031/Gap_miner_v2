/*
 * Copyright (C) 2026  GapMiner V2 contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Covering-system residue optimizer.
 *
 * The CRT offset optimization is the engine behind the "CRT pre-selection
 * boost": choose residues r_p (1 <= r_p < p) so that the interior offsets
 * j in [1, gap_target) are covered (forced composite) by as many primes as
 * possible.  Position j is covered iff (r_p + j) % p == 0 for some prime p.
 *
 * This is NOT a plain sieve: it concentrates composite coverage inside the
 * target gap window.  At a design merit well above the mining merit, the
 * covering forces long composite runs, making the mined prime sequence
 * sparser and its gap tail heavier than the Cramer e^-m model.
 */

#ifndef COVERING_H
#define COVERING_H

#include <stdint.h>
#include <stddef.h>

struct covering_config {
    uint32_t strength;      /* greedy restarts (randomized prime order) */
    uint32_t local_sweeps;  /* single-prime local-search passes after greedy */
    uint32_t ils_rounds;    /* iterated-local-search perturbation rounds */
    int pair_search;        /* reserved: pair local search (unused for now) */
    int run_objective;      /* 1 = maximize longest covered run (tie-break
                               by survivor count), 0 = minimize survivors */
    int lex_objective;      /* 1 = LEXICOGRAPHIC: minimize survivors first,
                               then maximize longest covered run.  This is
                               the mining-safe arrangement objective (the
                               run-first variant was measured worse). */
    int blocks_objective;   /* 1 = expected-blocks objective: minimize
                               SUM over survivors of 1 - P(gap >= D), with
                               P ~ exp(-max(0,D-run)/logbase).  Reduces to
                               min-survivors when D <= the guaranteed run.
                               Uses difficulty_merit + logbase. */
    double difficulty_merit; /* D for the blocks objective (merit units) */
    double logbase;          /* absolute log base (256+shift)*ln2 */
    uint64_t seed;          /* deterministic seed (0 = fixed default) */
};

/* Evolutionary covering config (GapMiner gen_crt --ctr-* semantics). */
struct covering_evo_config {
    uint32_t strength;      /* greedy restarts feeding the initial population */
    uint32_t population;    /* --ctr-ivs: individuals kept alive */
    uint32_t generations;   /* evolution rounds (tournament+crossover+mutation) */
    uint32_t local_sweeps;  /* single-prime local-search passes per refinement */
    uint32_t fixed;         /* --ctr-fixed: first N primes frozen (2,3,5,7..) */
    uint32_t ils_rounds;    /* perturbation rounds after evolution */
    int run_objective;      /* same as covering_config.run_objective */
    int lex_objective;      /* same as covering_config.lex_objective */
    int blocks_objective;   /* same as covering_config.blocks_objective */
    double difficulty_merit; /* D for the blocks objective (merit units) */
    double logbase;          /* absolute log base (256+shift)*ln2 */
    uint64_t seed;
};

/* Incremental simulated-annealing covering config.  Minimizes survivors
 * (uncovered offsets in [1, gap_target)).  Each proposal "move prime i to
 * class c'" is priced in O(1) from two maintained tables:
 *   U[i]     = offsets covered ONLY by prime i,
 *   Z[i][c'] = uncovered offsets j with j == c' (mod p_i),
 * so the survivor change is U[i] - Z[i][c'] exactly. */
struct covering_anneal_config {
    uint64_t moves;      /* proposals per round (0 = 20,000,000) */
    uint32_t rounds;     /* rounds; every round after the first restarts
                            (reheats) from the best solution so far (0 = 4) */
    double t_start;      /* start temperature in survivor units (<=0: 1.5) */
    double t_end;        /* end temperature (<=0: 0.08) */
    int use_init;        /* 1 = start from residues_inout (each in [1,p)),
                            0 = start from a randomized greedy + sweep */
    uint32_t fixed;      /* first `fixed` primes never move */
    int lex_polish;      /* 1 = finish with the lex run polish (survivors
                            never increase; longest covered run tie-break) */
    uint64_t seed;       /* deterministic seed (0 = fixed default) */
};

/* Annealing optimizer.  Returns the survivor count of residues_inout as
 * recounted by covering_count_survivors (0 on allocation failure). */
uint64_t covering_optimize_anneal(const uint64_t *primes, size_t n_primes,
                                  uint64_t gap_target,
                                  uint64_t *residues_inout,
                                  const struct covering_anneal_config *cfg);

/* GAP_HUNT yield model and optimizer.
 *
 * The walker scans t in [span_lo, span_hi) around each window base b_k and
 * tests only odd t; cover prime p makes b_k + t composite iff
 * t == c_p + 1 (mod p), where c_p = (p - r_p) mod p is this file's covered
 * class (the +1 is crt_runtime's adj for a cover that holds "2 1").  Each
 * uncovered odd t is prime with probability q = prod_p p/(p-1) / logn
 * (Mertens over the cover primes; the deep sieve only removes composites),
 * so the expected number of emitted gaps of length >= g per window is
 *     Y(g) = q * SUM_{a uncovered, a+g < span_hi} (1-q)^S(a, a+g)
 * with S(a, a+g) the uncovered odd offsets strictly between a and a+g.
 * Measured against the GPU walk (2026-12-09, gen_crt.md "GAP_HUNT yield
 * model"): within a few % at m10-m14 and within Poisson noise at m16-m20 for
 * shift450 p67/p90 covers, and 29.06 vs 29.07 gaps/1000 windows for the
 * shift1017 covermax file over 1.47M legacy-geometry windows. */
struct covering_yield_config {
    int64_t span_lo;        /* first scanned offset t (the walker's
                               -back_limit) */
    int64_t span_hi;        /* one past the last scanned offset */
    double logn;            /* ln of the walked numbers ((255+shift)*ln2 for
                               the default anchor 2^(255+shift)) */
    const double *merits;   /* target merits (gap >= ceil(m*logn)) */
    /* Alternative targets: exact gap lengths in adders (even; odd rounded
       up).  When gaps != NULL it replaces merits and Y_k is the expected
       number of emitted gaps of EXACTLY that length per window:
           E(g) = q^2 * SUM_{a, a+g uncovered} (1-q)^S(a, a+g)
       (both fences prime, every uncovered offset strictly between composite).
       This is the record objective: a world-record first occurrence needs
       an exact length, not a threshold.  n_targets is the number of gaps. */
    const uint64_t *gaps;
    const double *weights;  /* objective = -SUM w_k ln Y_k (NULL = all 1) */
    size_t n_targets;
    uint64_t moves;         /* proposals per round (0 = 2,000,000) */
    uint32_t rounds;        /* rounds; later rounds reheat from the best
                               solution (0 = 4) */
    double t_start;         /* temperature in ln(yield) units (<=0: 0.02) */
    double t_end;           /* (<=0: 0.0005) */
    uint32_t fixed;         /* first `fixed` primes never move */
    uint64_t seed;
};

/* Fill span_lo/span_hi/logn with the walker's default scan geometry for a
 * cover of this shift and gap_target at report threshold min_merit (mirrors
 * gap_hunt.c: back_limit = max(4096, ceil(2*logbase)) rounded even, scan =
 * max(gap_target + ceil(18*logbase), ceil(min_merit*logbase) +
 * ceil(2*logbase)), logbase = (256+shift)*ln2, logn = (255+shift)*ln2). */
void covering_hunt_geometry(uint32_t shift, uint64_t gap_target,
                            double min_merit,
                            struct covering_yield_config *cfg);

/* Expected emitted gaps per window for each target (yield_out[n_targets]).
 * Returns 0 on success, -1 on bad input (the cover must contain "2 1"). */
int covering_hunt_yield(const uint64_t *primes, const uint64_t *residues,
                        size_t n_primes,
                        const struct covering_yield_config *cfg,
                        double *yield_out);

/* Maximize the hunt yield objective starting from residues_inout (each in
 * [1,p)).  Returns the survivor count in [1, gap_target) of the result
 * (0 on failure); yield_out (may be NULL) receives the final Y_k. */
uint64_t covering_optimize_yield(const uint64_t *primes, size_t n_primes,
                                 uint64_t gap_target,
                                 uint64_t *residues_inout,
                                 const struct covering_yield_config *cfg,
                                 double *yield_out);

/* Greedy + evolutionary + ILS covering optimization.
 * Returns survivor count; fills residues_out (n_primes entries). */
uint64_t covering_optimize_evolution(const uint64_t *primes, size_t n_primes,
                                     uint64_t gap_target,
                                     uint64_t *residues_out,
                                     const struct covering_evo_config *cfg);

/* Optimize residues r_p (0 < r_p < p).  Returns survivor count
 * (uncovered offsets in [1, gap_target)), or 0 on allocation failure.
 * residues_out must hold n_primes entries. */
uint64_t covering_optimize(const uint64_t *primes, size_t n_primes,
                           uint64_t gap_target,
                           uint64_t *residues_out,
                           const struct covering_config *cfg);

/* Build the survivor offset list for a fixed residue set.
 * survivors_out must hold gap_target entries (worst case); returns the
 * number of survivors written.  Survivor offsets are ascending in [1,
 * gap_target). */
uint64_t covering_survivors(const uint64_t *primes, const uint64_t *residues,
                            size_t n_primes, uint64_t gap_target,
                            uint64_t *survivors_out);

/* Count survivors for a fixed residue set (no list output). */
uint64_t covering_count_survivors(const uint64_t *primes,
                                  const uint64_t *residues,
                                  size_t n_primes, uint64_t gap_target);

/* Length of the longest contiguous covered run in [1, gap_target) for a
 * fixed residue set (0 if allocation fails). */
uint64_t covering_longest_run(const uint64_t *primes,
                              const uint64_t *residues,
                              size_t n_primes, uint64_t gap_target);

/* Count survivors (in [1, window)) whose forward covered run reaches at
 * least min_run positions.  Used to compare the run-length "constellation"
 * of candidate files: higher is better when the difficulty exceeds the
 * guaranteed gap target. */
uint64_t covering_survivors_run_ge(const uint64_t *primes,
                                  const uint64_t *residues,
                                  size_t n_primes, uint64_t window,
                                  uint64_t min_run);

#endif /* COVERING_H */
