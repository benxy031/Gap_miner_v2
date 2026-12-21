/*
 * Copyright (C) 2026  GapMiner V2 contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * gen_crt — CRT (Chinese Remainder Theorem) gap-solver offset generator.
 *
 * Two-phase algorithm compatible with GapMiner --calc-ctr parameters:
 *   Phase 1 (greedy):  for each prime pick the offset covering the most
 *                       uncovered positions in [1, gap_target].
 *   Phase 2 (evolution): tournament selection + crossover + mutation +
 *                       local search on non-fixed primes (--ctr-fixed).
 *   Phase 3 (anneal, --ctr-anneal): incremental simulated annealing with
 *                       O(1) priced single-prime moves (covering.c).
 *
 * --ctr-hunt-shift decouples the header shift from the primorial for
 * GAP_HUNT covers: the walk b_k = b0 + k*P has no nAdd < 2^shift budget, so
 * the cover may use every prime with log2(P) <= shift + 191.
 *
 * Output: text CRT file (n_primes / merit / shift / gap_target /
 * n_candidates header followed by "prime offset" lines) that the miner
 * loads for CRT-aligned sieving.
 */

#include "covering.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <getopt.h>

/* Raised 200 -> 256 (Aug 2026): shift 1792 (h256+shift = 2048 bits, the widest
   CGBN TPI=8 width) needs ~207 primes, and 200 capped the generator at shift
   ~1703.  NOTE: the file's shift is DERIVED as ceil(log2(primorial)) + ctr-bits,
   so n_primes > 208 produces shift > 1792 (2052+ bits, AL > 32), which the
   shipped GPU_BITS=2048 build cannot run - check the shift in the output. */
#define MAX_PRIMES 256

static uint64_t g_primes[MAX_PRIMES];
static int g_prime_count = 0;

static void gen_primes(void) {
    const int limit = 2000;
    char *comp = (char *)calloc((size_t)limit, 1);
    if (!comp) return;
    for (int f = 2; f * f < limit; f++) {
        if (comp[f]) continue;
        for (int m = f * f; m < limit; m += f) comp[m] = 1;
    }
    for (int v = 2; v < limit && g_prime_count < MAX_PRIMES; v++) {
        if (!comp[v]) g_primes[g_prime_count++] = (uint64_t)v;
    }
    free(comp);
}

static double primorial_log2(int n) {
    double acc = 0.0;
    for (int i = 0; i < n; i++)
        acc += log2((double)g_primes[i]);
    return acc;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --calc-ctr --ctr-primes N --ctr-file FILE [options]\n"
        "\n"
        "  --calc-ctr            Calculate a CRT file (accepted for compat)\n"
        "  --ctr-primes N        Number of CRT primes (2..%d)\n"
        "  --ctr-merit  M        Target merit (default 22.0)\n"
        "  --ctr-bits   B        Extra bits: shift - log2(primorial) (default 0)\n"
        "  --ctr-strength S      Greedy restarts / quality (default 50)\n"
        "  --ctr-evolution       Enable evolutionary refinement\n"
        "  --ctr-run-objective   Maximize longest covered run (tie-break:\n"
        "                        survivors) instead of minimizing survivors\n"
        "  --ctr-lex-objective   Lexicographic: minimize survivors first, then\n"
        "                        maximize longest covered run (mining-safe)\n"
        "  --ctr-blocks-objective Expected-blocks objective: minimize the sum\n"
        "                        of 1-P(gap>=D) over survivors (insurance for\n"
        "                        difficulties above the target merit)\n"
        "  --ctr-difficulty D    D (merit units) for --ctr-blocks-objective\n"
        "                        (default: the --ctr-merit value)\n"
        "  --ctr-fixed  F        Primes frozen during evolution (default 8)\n"
        "  --ctr-ivs    I        Population size for evolution (default 10)\n"
        "  --ctr-range  R        Percent deviation from --ctr-primes (default 0)\n"
        "  --ctr-anneal          Incremental simulated annealing (minimizes\n"
        "                        survivors; after --ctr-evolution when both\n"
        "                        are given, otherwise from a greedy start)\n"
        "  --ctr-anneal-moves N  Proposals per annealing round (default\n"
        "                        20000000; 8 rounds, each reheating from the\n"
        "                        best solution)\n"
        "  --ctr-hunt-shift S    GAP_HUNT-only geometry: header shift = S and\n"
        "                        gap_target = merit*(256+S)*ln2, independent\n"
        "                        of the primorial.  Requires\n"
        "                        log2(primorial) <= S + 191 (keeps every walk\n"
        "                        window k < 2^64 inside 256+S bits).  A file\n"
        "                        whose primorial exceeds 2^(S-ctr-bits) is\n"
        "                        refused by the miner (mining needs the\n"
        "                        nAdd < 2^shift budget)\n"
        "  --ctr-yield-merits L  GAP_HUNT yield objective: after the other\n"
        "                        phases, anneal for -SUM ln Y(m) over the\n"
        "                        comma-separated merits L, Y = the expected\n"
        "                        emitted gaps per window over the walker's\n"
        "                        scan (covering.h).  Hunt covers only\n"
        "  --ctr-yield-gaps G    exact-gap record objective: anneal for\n"
        "                        -SUM ln E(g) over comma-separated exact gap\n"
        "                        lengths G (adders), E(g) = expected emitted\n"
        "                        gaps of exactly g per window.  Use instead\n"
        "                        of --ctr-yield-merits\n"
        "  --ctr-yield-min-merit M  walk report threshold that sizes the scan\n"
        "                        (default: the smallest yield merit)\n"
        "  --ctr-yield-moves N   proposals per yield round (default 200000;\n"
        "                        12 rounds, each reheating from the best)\n"
        "  --ctr-seed   N        RNG seed (default: time-based)\n"
        "  --ctr-file   FILE     Output CRT file (required)\n"
        "\n"
        "--ctr-primes max picks the largest N allowed by --ctr-hunt-shift.\n"
        "Minimum shift = ceil(log2(p1*p2*...*pN)) + ctr-bits.\n"
        "Tip: the original GapMiner docs recommend ctr-merit = target_merit - 1.\n",
        prog, MAX_PRIMES);
}

int main(int argc, char **argv) {
    int ctr_primes = 0;
    double ctr_merit = 22.0;
    int ctr_bits = 0;
    int ctr_strength = 50;
    int ctr_evolution = 0;
    int ctr_run_objective = 0;
    int ctr_lex_objective = 0;
    int ctr_blocks_objective = 0;
    double ctr_difficulty = 0.0;
    int ctr_fixed = 8;
    int ctr_ivs = 10;
    int ctr_range = 0;
    int ctr_anneal = 0;
    unsigned long long ctr_anneal_moves = 20000000ULL;
    int ctr_hunt_shift = 0;
    int ctr_primes_max = 0;
    int have_seed = 0;
    unsigned long long ctr_seed = 0;
    double ymerits[16];
    size_t n_ymerits = 0;
    uint64_t ygaps[16];
    size_t n_ygaps = 0;
    double ymin = 0.0;
    unsigned long long ymoves = 200000ULL;
    const char *ctr_file = NULL;

    static const struct option long_opts[] = {
        {"calc-ctr",       no_argument,       NULL, 'C'},
        {"ctr-primes",     required_argument, NULL, 'p'},
        {"ctr-merit",      required_argument, NULL, 'm'},
        {"ctr-bits",       required_argument, NULL, 'b'},
        {"ctr-strength",   required_argument, NULL, 's'},
        {"ctr-evolution",  no_argument,       NULL, 'e'},
        {"ctr-run-objective", no_argument,     NULL, 'R'},
        {"ctr-lex-objective", no_argument,     NULL, 'L'},
        {"ctr-blocks-objective", no_argument,  NULL, 'B'},
        {"ctr-difficulty", required_argument,  NULL, 'd'},
        {"ctr-fixed",      required_argument, NULL, 'f'},
        {"ctr-ivs",        required_argument, NULL, 'i'},
        {"ctr-range",      required_argument, NULL, 'r'},
        {"ctr-anneal",     no_argument,       NULL, 'A'},
        {"ctr-anneal-moves", required_argument, NULL, 'M'},
        {"ctr-hunt-shift", required_argument, NULL, 'H'},
        {"ctr-seed",       required_argument, NULL, 'S'},
        {"ctr-yield-merits", required_argument, NULL, 'Y'},
        {"ctr-yield-gaps", required_argument, NULL, 'G'},
        {"ctr-yield-min-merit", required_argument, NULL, 'y'},
        {"ctr-yield-moves", required_argument, NULL, 'Z'},
        {"ctr-file",       required_argument, NULL, 'o'},
        {"help",           no_argument,       NULL, 'h'},
        {NULL, 0, NULL, 0}
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "Cp:m:b:s:eRLBd:f:i:r:AM:H:S:Y:G:y:Z:o:h", long_opts, NULL)) != -1) {
        switch (opt) {
        case 'C': break;
        case 'p':
            if (strcmp(optarg, "max") == 0)
                ctr_primes_max = 1;
            else
                ctr_primes = atoi(optarg);
            break;
        case 'm': ctr_merit = atof(optarg); break;
        case 'b': ctr_bits = atoi(optarg); break;
        case 's': ctr_strength = atoi(optarg); break;
        case 'e': ctr_evolution = 1; break;
        case 'R': ctr_run_objective = 1; break;
        case 'L': ctr_lex_objective = 1; break;
        case 'B': ctr_blocks_objective = 1; break;
        case 'd': ctr_difficulty = atof(optarg); break;
        case 'f': ctr_fixed = atoi(optarg); break;
        case 'i': ctr_ivs = atoi(optarg); break;
        case 'r': ctr_range = atoi(optarg); break;
        case 'A': ctr_anneal = 1; break;
        case 'M': ctr_anneal_moves = strtoull(optarg, NULL, 10); break;
        case 'H': ctr_hunt_shift = atoi(optarg); break;
        case 'S': ctr_seed = strtoull(optarg, NULL, 10); have_seed = 1; break;
        case 'Y': {
            char *tok = optarg;
            n_ymerits = 0;
            while (*tok && n_ymerits < 16) {
                double v = strtod(tok, &tok);
                if (v <= 0.0) {
                    fprintf(stderr, "error: bad --ctr-yield-merits list\n");
                    return 1;
                }
                ymerits[n_ymerits++] = v;
                if (*tok == ',')
                    tok++;
                else if (*tok) {
                    fprintf(stderr, "error: bad --ctr-yield-merits list\n");
                    return 1;
                }
            }
            break;
        }
        case 'G': {
            char *tok = optarg;
            n_ygaps = 0;
            while (*tok && n_ygaps < 16) {
                unsigned long long v = strtoull(tok, &tok, 10);
                if (v < 2) {
                    fprintf(stderr, "error: bad --ctr-yield-gaps list\n");
                    return 1;
                }
                ygaps[n_ygaps++] = (uint64_t)v;
                if (*tok == ',')
                    tok++;
                else if (*tok) {
                    fprintf(stderr, "error: bad --ctr-yield-gaps list\n");
                    return 1;
                }
            }
            break;
        }
        case 'y': ymin = atof(optarg); break;
        case 'Z': ymoves = strtoull(optarg, NULL, 10); break;
        case 'o': ctr_file = optarg; break;
        case 'h': usage(argv[0]); return 0;
        default:  usage(argv[0]); return 1;
        }
    }

    if (!ctr_file) {
        fprintf(stderr, "error: --ctr-file is required\n\n");
        usage(argv[0]);
        return 1;
    }
    if (ctr_primes_max && ctr_hunt_shift <= 0) {
        fprintf(stderr, "error: --ctr-primes max needs --ctr-hunt-shift\n");
        return 1;
    }
    if (ctr_hunt_shift < 0 || (ctr_hunt_shift > 0 && ctr_hunt_shift < 14)) {
        fprintf(stderr, "error: --ctr-hunt-shift must be >= 14\n");
        return 1;
    }
    if (ctr_anneal && (ctr_run_objective || ctr_blocks_objective)) {
        fprintf(stderr, "error: --ctr-anneal minimizes survivors; it cannot be "
                        "combined with --ctr-run-objective or "
                        "--ctr-blocks-objective\n");
        return 1;
    }
    gen_primes();
    if (ctr_primes_max) {
        ctr_primes = 0;
        for (int n = 2; n <= MAX_PRIMES; n++)
            if (primorial_log2(n) <= (double)ctr_hunt_shift + 191.0)
                ctr_primes = n;
    }
    if (ctr_primes < 2 || ctr_primes > MAX_PRIMES) {
        fprintf(stderr, "error: --ctr-primes must be 2..%d\n", MAX_PRIMES);
        return 1;
    }
    if (ctr_merit <= 0.0) {
        fprintf(stderr, "error: --ctr-merit must be > 0\n");
        return 1;
    }
    if (ctr_fixed < 0) ctr_fixed = 0;
    if (ctr_fixed > ctr_primes) ctr_fixed = ctr_primes;
    if (ctr_ivs < 2) ctr_ivs = 2;
    if (ctr_strength < 1) ctr_strength = 1;
    if (ctr_range < 0) ctr_range = 0;
    if (ctr_blocks_objective && ctr_difficulty <= 0.0)
        ctr_difficulty = ctr_merit;

    /* Prime-count search range (--ctr-range lets the tool try nearby
     * counts and keep the one with the fewest candidates). */
    int lo = ctr_primes, hi = ctr_primes;
    if (ctr_range > 0) {
        lo = (int)((double)ctr_primes * (1.0 - (double)ctr_range / 100.0));
        hi = (int)((double)ctr_primes * (1.0 + (double)ctr_range / 100.0));
        if (lo < 2) lo = 2;
        if (hi > MAX_PRIMES) hi = MAX_PRIMES;
    }

    uint64_t best_res[MAX_PRIMES];
    uint64_t best_cand = UINT64_MAX;
    double best_obj = HUGE_VAL;
    int best_n = 0, best_shift = 0;
    uint64_t best_gap = 0;

    for (int n = lo; n <= hi; n++) {
        double pb = primorial_log2(n);
        int shift = (int)ceil(pb) + ctr_bits;
        if (ctr_hunt_shift > 0) {
            if (pb > (double)ctr_hunt_shift + 191.0) {
                fprintf(stderr, "skip n=%d: log2(primorial)=%.1f exceeds "
                                "--ctr-hunt-shift %d + 191\n",
                        n, pb, ctr_hunt_shift);
                continue;
            }
            shift = ctr_hunt_shift;
        }
        uint64_t seed = have_seed ? (uint64_t)ctr_seed ^ (uint64_t)n
                                  : (uint64_t)time(NULL) ^ (uint64_t)n;
        uint64_t gap_size = (uint64_t)ceil(ctr_merit * (256.0 + (double)shift) * log(2.0));

        uint64_t residues[MAX_PRIMES];
        uint64_t cand;
        double obj = 0.0;
        if (ctr_evolution) {
            struct covering_evo_config cfg;
            cfg.strength = (uint32_t)ctr_strength;
            cfg.population = (uint32_t)ctr_ivs;
            cfg.generations = (uint32_t)(ctr_strength / 2);
            cfg.local_sweeps = 4;
            cfg.fixed = (uint32_t)ctr_fixed;
            cfg.ils_rounds = 8;
            cfg.run_objective = ctr_run_objective;
            cfg.lex_objective = ctr_lex_objective;
            cfg.blocks_objective = ctr_blocks_objective;
            cfg.difficulty_merit = ctr_difficulty;
            cfg.logbase = (256.0 + (double)shift) * log(2.0);
            cfg.seed = seed;
            cand = covering_optimize_evolution(g_primes, (size_t)n, gap_size,
                                               residues, &cfg);
        } else if (!ctr_anneal) {
            struct covering_config cfg;
            cfg.strength = (uint32_t)ctr_strength;
            cfg.local_sweeps = 8;
            cfg.ils_rounds = 0;
            cfg.pair_search = 0;
            cfg.run_objective = ctr_run_objective;
            cfg.lex_objective = ctr_lex_objective;
            cfg.blocks_objective = ctr_blocks_objective;
            cfg.difficulty_merit = ctr_difficulty;
            cfg.logbase = (256.0 + (double)shift) * log(2.0);
            cfg.seed = seed;
            cand = covering_optimize(g_primes, (size_t)n, gap_size, residues,
                                     &cfg);
        }
        if (ctr_anneal) {
            struct covering_anneal_config acfg;
            memset(&acfg, 0, sizeof(acfg));
            acfg.moves = (uint64_t)ctr_anneal_moves;
            acfg.rounds = 8;
            acfg.use_init = ctr_evolution;
            acfg.lex_polish = ctr_lex_objective;
            acfg.seed = seed * 0x9E3779B97F4A7C15ULL + 1;
            cand = covering_optimize_anneal(g_primes, (size_t)n, gap_size,
                                            residues, &acfg);
        }
        if (cand != 0 && (n_ymerits || n_ygaps)) {
            struct covering_yield_config ycfg;
            memset(&ycfg, 0, sizeof(ycfg));
            size_t n_yt = n_ymerits ? n_ymerits : n_ygaps;
            double mmin;
            if (n_ymerits) {
                mmin = ymerits[0];
                for (size_t k = 1; k < n_ymerits; k++)
                    if (ymerits[k] < mmin)
                        mmin = ymerits[k];
            } else {
                uint64_t gmin = ygaps[0];
                for (size_t k = 1; k < n_ygaps; k++)
                    if (ygaps[k] < gmin)
                        gmin = ygaps[k];
                mmin = (double)gmin / ((256.0 + (double)shift) * log(2.0));
            }
            covering_hunt_geometry((uint32_t)shift, gap_size,
                                   ymin > 0.0 ? ymin : mmin, &ycfg);
            ycfg.merits = n_ymerits ? ymerits : NULL;
            ycfg.gaps = n_ygaps ? ygaps : NULL;
            ycfg.n_targets = n_yt;
            ycfg.moves = (uint64_t)ymoves;
            ycfg.rounds = 12;
            ycfg.seed = seed * 0xD1B54A32D192ED03ULL + 7;
            double y0[16], y1[16];
            if (covering_hunt_yield(g_primes, residues, (size_t)n, &ycfg,
                                    y0) != 0) {
                fprintf(stderr, "error: yield model needs prime 2 in the "
                                "cover\n");
                return 1;
            }
            cand = covering_optimize_yield(g_primes, (size_t)n, gap_size,
                                           residues, &ycfg, y1);
            for (size_t k = 0; k < n_yt; k++)
                obj -= log(y1[k]);
            for (size_t k = 0; k < n_yt; k++) {
                if (n_ygaps)
                    fprintf(stderr,
                            "n=%d yield gap %llu: %.4e -> %.4e gaps/window "
                            "(x%.3f)\n", n,
                            (unsigned long long)ygaps[k], y0[k], y1[k],
                            y1[k] / y0[k]);
                else
                    fprintf(stderr,
                            "n=%d yield m>=%.2f: %.4e -> %.4e gaps/window "
                            "(x%.3f)\n", n, ymerits[k], y0[k], y1[k],
                            y1[k] / y0[k]);
            }
        }
        if (cand == 0)
            continue;
        if (!n_ymerits && !n_ygaps)
            obj = (double)cand;

        if (obj < best_obj) {
            best_obj = obj;
            best_cand = cand;
            best_n = n;
            best_shift = shift;
            best_gap = gap_size;
            memcpy(best_res, residues, (size_t)n * sizeof(uint64_t));
        }
    }

    if (best_cand == UINT64_MAX) {
        fprintf(stderr, "error: no prime count in range produced a cover\n");
        return 1;
    }
    double best_pb = primorial_log2(best_n);
    if (ctr_hunt_shift > 0 && (int)ceil(best_pb) + ctr_bits > best_shift)
        fprintf(stderr, "note: HUNT-ONLY cover - primorial %.1f bits exceeds "
                        "shift %d - ctr-bits %d; use it with --gap-hunt (the "
                        "miner refuses it)\n",
                best_pb, best_shift, ctr_bits);

    FILE *f = fopen(ctr_file, "w");
    if (!f) {
        perror(ctr_file);
        return 1;
    }
    fprintf(f, "# CRT sieve file generated by gapminer gen_crt\n");
    fprintf(f, "n_primes %d\n", best_n);
    fprintf(f, "merit %.2f\n", ctr_merit);
    fprintf(f, "shift %d\n", best_shift);
    fprintf(f, "gap_target %llu\n", (unsigned long long)best_gap);
    fprintf(f, "n_candidates %llu\n", (unsigned long long)best_cand);
    for (int i = 0; i < best_n; i++) {
        uint64_t p = g_primes[i];
        uint64_t r = best_res[i];
        uint64_t off = (p - r) % p;   /* offset o_i: d ≡ o_i (mod p) covered */
        fprintf(f, "%llu %llu\n", (unsigned long long)p, (unsigned long long)off);
    }
    fclose(f);

    uint64_t best_run = covering_longest_run(g_primes, best_res,
                                             (size_t)best_n, best_gap);
    uint64_t run_ge_d = covering_survivors_run_ge(
        g_primes, best_res, (size_t)best_n, 2 * best_gap,
        (uint64_t)ceil(ctr_difficulty * (256.0 + (double)best_shift) *
                       log(2.0)));
    fprintf(stderr, "wrote %s  (%d primes, %llu candidates, shift=%d, "
                    "gap_target=%llu, longest_run=%llu, run_ge_D=%llu%s)\n",
            ctr_file, best_n, (unsigned long long)best_cand,
            best_shift, (unsigned long long)best_gap,
            (unsigned long long)best_run,
            (unsigned long long)run_ge_d,
            ctr_blocks_objective ? " (blocks objective)"
                : (ctr_run_objective ? " (run objective)"
                                     : (ctr_lex_objective ? " (lex objective)"
                                                          : "")));
    if (ctr_anneal)
        fprintf(stderr, "anneal: %llu proposals x 8 rounds%s\n",
                ctr_anneal_moves,
                ctr_evolution ? " (started from the evolution result)" : "");
    return 0;
}
