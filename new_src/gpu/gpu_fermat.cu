/*
 * Copyright (C) 2026  GapMiner V2 contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

/* gpu_fermat.cu — CUDA batch Fermat primality testing for Gapcoin
 *
 * Each CUDA thread tests one candidate n:
 *   1. Compute Montgomery parameters (n_inv, R mod n)
 *   2. Binary exponentiation: 2^(n-1) mod n  (in Montgomery form)
 *   3. If result == 1 → probably prime, else composite
 *
 * Arithmetic width is GPU_NLIMBS × 64 bits (little-endian).
 * Default: 16 limbs = 1024 bits → shift ≤ 768.
 * Override GPU_NLIMBS at compile time for larger shifts.
 */

#include "gpu_fermat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
/* On MSVC (nvcc DLL build) use CRITICAL_SECTION shim; elsewhere use winpthreads / glibc. */
#ifdef _MSC_VER
#  include "compat_win32.h"
#else
#  include <pthread.h>
#endif
#include <cuda_runtime.h>

#define NL GPU_NLIMBS   /* shorthand for loop bounds */

/* SOS Montgomery kernel (tools/gen-sos.py -> new_src/gpu/sos40_generated.cuh).
   Unlike CGBN it needs no external headers, so it is part of every CUDA build
   that is wide enough to hold its 40 limbs (AL=20, 1280 bits).  The kernel
   itself lives in gpu_sos_mr.cu: its generated core makes ptxas take minutes,
   so only that one translation unit pays for it. */
#if (GPU_NLIMBS >= 20)
#  define SOS_FERMAT_AVAILABLE 1
extern "C" cudaError_t gp_sos_launch_fermat(const uint64_t *d_cands,
                                            const uint64_t *d_cands_soa,
                                            uint8_t *d_results,
                                            uint32_t count,
                                            int use_soa_layout,
                                            cudaStream_t stream);
#endif

/* ═══════════════════════════════════════════════════════════════════
 *  Device helpers: 384-bit unsigned integer arithmetic
 * ═══════════════════════════════════════════════════════════════════ */

/* Multiply-accumulate: *acc += a × b + carry_in.  Returns carry out.
   Uses PTX add.cc.u64 / addc.u64 carry chains on all CUDA architectures
   (sm_20+) — saves ~4 instructions vs the C setp+selp path per call.
   "+&l" early-clobber prevents nvcc from aliasing *acc's register with
   'lo' or 'carry' inputs.
   sm>=700 (Volta+): nvcc correctly respects the "+&l" early-clobber
   and never aliases the carry input register with the acc read-write
   register, so PTX add.cc/addc carry chains give correct results.
   sm<700 (Pascal/Maxwell/Kepler): nvcc WITHOUT "+&" CAN alias the
   carry input with the acc register, producing "add.cc acc,acc,acc"
   (doubling) instead of "add.cc acc,acc,carry" — confirmed in the
   generated PTX for sm_61.  Use the C fallback on these arches;
   the compiler lowers it to integer arithmetic that is always correct. */
__device__ static __forceinline__
uint64_t mac(uint64_t *acc, uint64_t a, uint64_t b, uint64_t carry)
{
    uint64_t lo = a * b;
    uint64_t hi = __umul64hi(a, b);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    /* Volta+ (sm_70+): "+&l" early-clobber accepted; no aliasing. */
    asm volatile(
        "add.cc.u64  %0, %0, %2;\n\t"   /* acc += lo,     CF1          */
        "addc.u64    %1, %1,  0;\n\t"   /* hi  += CF1                  */
        "add.cc.u64  %0, %0, %3;\n\t"   /* acc += carry,  CF2          */
        "addc.u64    %1, %1,  0;"       /* hi  += CF2  (carry-out)     */
        : "+&l"(*acc), "+&l"(hi)
        : "l"(lo), "l"(carry)
    );
#else
    /* sm<700 or host: plain C — correct and avoids ptxas aliasing bug. */
    uint64_t sum = *acc + lo;
    uint64_t c1  = (sum < lo);
    *acc = sum + carry;
    uint64_t c2  = (*acc < carry);
    hi += c1 + c2;
#endif
    return hi;
}

/* ═══════════════════════════════════════════════════════════════════
 *  Templated device helpers: AL-limb unsigned integer arithmetic
 *
 *  AL = "arithmetic limbs" — the actual number of 64-bit words needed
 *  for the candidate.  At shift 43, candidates are ~299 bits → AL=5.
 *  At shift 512, candidates are ~768 bits → AL=12.
 *
 *  Montgomery multiplication is O(AL²), so using AL=5 instead of
 *  NL=16 gives (16/5)² ≈ 10× speedup.  The compiler fully unrolls
 *  inner loops for each template instantiation, optimizing register
 *  allocation and instruction scheduling per size.
 * ═══════════════════════════════════════════════════════════════════ */

/* a ≥ b  (AL limbs) ? */
template<int AL>
__device__ static __forceinline__
int gte_t(const uint64_t *a, const uint64_t *b)
{
    for (int i = AL - 1; i >= 0; i--) {
        if (a[i] > b[i]) return 1;
        if (a[i] < b[i]) return 0;
    }
    return 1;  /* equal → a ≥ b */
}

/* a == b  (AL limbs) ? */
template<int AL>
__device__ static __forceinline__
int eq_t(const uint64_t *a, const uint64_t *b)
{
    for (int i = 0; i < AL; i++)
        if (a[i] != b[i]) return 0;
    return 1;
}

/* r = a − b  (AL limbs, unsigned wrap-around) */
template<int AL>
__device__ static __forceinline__
void sub_t(uint64_t *r, const uint64_t *a, const uint64_t *b)
{
    uint64_t borrow = 0;
    for (int i = 0; i < AL; i++) {
        uint64_t ai = a[i], bi = b[i];
        uint64_t d  = ai - bi;
        uint64_t b1 = (ai < bi);
        uint64_t d2 = d - borrow;
        uint64_t b2 = (d < borrow);
        r[i]   = d2;
        borrow = b1 + b2;
    }
}

/* a = 2a mod n  (modular doubling) */
template<int AL>
__device__ static __forceinline__
void moddbl_t(uint64_t *a, const uint64_t *n)
{
    uint64_t carry = 0;
    for (int i = 0; i < AL; i++) {
        uint64_t v = a[i];
        a[i]  = (v << 1) | carry;
        carry = v >> 63;
    }
    if (carry || gte_t<AL>(a, n))
        sub_t<AL>(a, a, n);
}

/* ═══════════════════════════════════════════════════════════════════
 *  Montgomery multiplication (templated)
 * ═══════════════════════════════════════════════════════════════════ */

/* Compute −n⁻¹ mod 2⁶⁴  (Newton's method on the lowest limb).
   Requires n odd.  Independent of limb count. */
__device__ static __forceinline__
uint64_t compute_ninv(uint64_t n0)
{
    uint64_t x = 1;
    for (int i = 0; i < 6; i++)
        x *= 2 - n0 * x;
    return ~x + 1;
}

/* r = R mod n,  where R = 2^(64×AL).
   Fast top-down computation: we start from r = 2^topbit, where topbit is
   the index of the highest set bit of n.  Because n has bit topbit set and
   n is odd, n > 2^topbit, so 2^topbit < n and is already a valid reduced
   value in [0, n).  We then double r exactly (64*AL - topbit) times (taking
   mod n at each step) to reach R = 2^(64*AL) mod n.
   Total doublings = 64*AL - topbit.  For 976-bit n in 1024-bit R this saves
   ~48 doublings (~5%) versus starting from 2^0 = 1. */
template<int AL>
__device__ static __forceinline__
void compute_rmodn_t(uint64_t *r, const uint64_t *n)
{
    /* Find topbit = floor(log2(n)). */
    int top_limb = AL - 1;
    while (top_limb > 0 && n[top_limb] == 0) top_limb--;
    int top_bit_in_limb = 63 - __clzll(n[top_limb]);
    int topbit = top_limb * 64 + top_bit_in_limb;

    /* r = 2^topbit.  Because topbit is the MSB position of n,
       we have 2^topbit < n (n has bit topbit set plus at least the
       odd low bit), so r is already a valid reduced value in [0,n).
       Do NOT subtract n here — that would underflow and corrupt r.
       Double r (64*AL - topbit) times to reach 2^(64*AL) mod n = R mod n. */
    for (int i = 0; i < AL; i++) r[i] = 0;
    r[top_limb] = 1ULL << top_bit_in_limb;

    int remaining = 64 * AL - topbit;
    #pragma unroll 1
    for (int i = 0; i < remaining; i++)
        moddbl_t<AL>(r, n);
}

/* Montgomery multiplication:  r = a · b · R⁻¹ mod n
   CIOS (Coarsely Integrated Operand Scanning) form.
   Requires n odd, 0 ≤ a,b < n < R. */
template<int AL>
__device__ static __forceinline__
void montmul_t(uint64_t *      __restrict__ r,
               const uint64_t * __restrict__ a,
               const uint64_t * __restrict__ b,
               const uint64_t * __restrict__ n,
               uint64_t ninv)
{
    uint64_t tbuf[2 * AL + 4];
    for (int i = 0; i < 2 * AL + 4; i++) tbuf[i] = 0;
    uint64_t *t = tbuf;

    for (int i = 0; i < AL; i++) {
        uint64_t c = 0;
        for (int j = 0; j < AL; j++)
            c = mac(&t[j], a[i], b[j], c);
        uint64_t old = t[AL];
        t[AL] += c;
        t[AL + 1] += (t[AL] < old);

        uint64_t m = t[0] * ninv;
        c = 0;
        for (int j = 0; j < AL; j++)
            c = mac(&t[j], m, n[j], c);
        old = t[AL];
        t[AL] += c;
        t[AL + 1] += (t[AL] < old);

        /* Logical left-shift by one limb without AL+1 copies. */
        t++;
        t[AL + 1] = 0;
    }

    if (t[AL] || gte_t<AL>(t, n))
        sub_t<AL>(r, t, n);
    else
        for (int i = 0; i < AL; i++) r[i] = t[i];
}

/* ═══════════════════════════════════════════════════════════════════
 *  Montgomery squaring: r = a² · R⁻¹ mod n  (SOS shortcut)
 *
 *  Uses Separated Operand Scanning to skip duplicate cross-products.
 *  Saves AL(AL-1)/2 mac() calls vs montmul_t(r,a,a,...):
 *    AL=5:  10 saved  (~13%)    AL=8:  28 saved  (~22%)
 *    AL=10: 45 saved  (~23%)    AL=12: 66 saved  (~25%)
 *
 *  Algorithm (4 phases):
 *    1. Upper-triangle: tbuf[i+j] += a[i]*a[j] for i < j
 *    2. Double tbuf (each off-diagonal product appears twice in a²)
 *    3. Diagonal: tbuf[2i] += a[i]²  (only AL products vs AL² total)
 *    4. CIOS reduction: identical to montmul_t's reduction pass
 *
 *  Invariant: a < n < R → a² < n² < R·n → CIOS reduction stays in [0,2n).
 *  Phase 4 uses absolute indexing (no t++ trick) to avoid clobbering
 *  carry words set by Phase 3.
 * ═══════════════════════════════════════════════════════════════════
 * NOTE (GPU): montsqr_t is verified correct (passes 116/116 tests) but
 * is NOT called from fermat_expmod.  On GPU, the 2*AL intermediate
 * buffer (tbuf[2*AL+4]) is accessed in a scattered pattern across all
 * 4 phases, which forces the compiler to spill it to local memory
 * (LMEM), incurring ~30× end-to-end throughput regression vs
 * montmul_t(r,a,a,...).  montmul_t uses a sliding-window t++ trick
 * that keeps only AL+2 live values at a time, fits in registers with
 * zero spill, and the L1-cached sequential access pattern dominates.
 * A future CIOS-style squaring that preserves the sliding window would
 * be needed to regain the arithmetic savings on GPU.
 * ═══════════════════════════════════════════════════════════════════ */
template<int AL>
__device__ static __forceinline__
void montsqr_t(uint64_t * __restrict__ r,
               const uint64_t * __restrict__ a,
               const uint64_t * __restrict__ n,
               uint64_t ninv)
{
    uint64_t tbuf[2 * AL + 4];
    for (int i = 0; i < 2 * AL + 4; i++) tbuf[i] = 0;

    /* Phase 1: upper-triangle cross-products.
       Row i accumulates a[i]·a[j] (j > i) into tbuf[i+j], carry → tbuf[i+AL]. */
    for (int i = 0; i < AL - 1; i++) {
        uint64_t c = 0;
        for (int j = i + 1; j < AL; j++)
            c = mac(&tbuf[i + j], a[i], a[j], c);
        uint64_t old = tbuf[i + AL];
        tbuf[i + AL] += c;
        tbuf[i + AL + 1] += (tbuf[i + AL] < old);
    }

    /* Phase 2: double the accumulator (each cross-product a[i]·a[j]
       appears once; doubling accounts for the symmetric a[j]·a[i] term). */
    uint64_t carry = 0;
    #pragma unroll
    for (int i = 0; i < 2 * AL; i++) {
        uint64_t v = tbuf[i];
        tbuf[i] = (v << 1) | carry;
        carry = v >> 63;
    }
    tbuf[2 * AL] += carry;   /* at most 1; a²<R·n guarantees no further overflow */

    /* Phase 3: add diagonal a[i]² at positions (2i, 2i+1).
       mac(&tbuf[2i], a[i], a[i], 0) returns hi(a[i]²) + carry_from_add.
       3-level carry propagation mirrors primality_utils.c SOS squaring. */
    for (int i = 0; i < AL; i++) {
        uint64_t c1 = mac(&tbuf[2 * i], a[i], a[i], 0);
        uint64_t old = tbuf[2 * i + 1];
        tbuf[2 * i + 1] += c1;
        if (tbuf[2 * i + 1] < old) {          /* carry into 2i+2 */
            if (++tbuf[2 * i + 2] == 0)        /* carry into 2i+3 */
                tbuf[2 * i + 3]++;             /* (very rare; terminates here) */
        }
    }

    /* Phase 4: CIOS reduction using absolute indexing (no t++ / zeroing trick,
       which would clobber Phase-3 carry words in the upper half of tbuf). */
    for (int i = 0; i < AL; i++) {
        uint64_t m = tbuf[i] * ninv;
        uint64_t c = 0;
        for (int j = 0; j < AL; j++)
            c = mac(&tbuf[i + j], m, n[j], c);
        uint64_t old = tbuf[i + AL];
        tbuf[i + AL] += c;
        tbuf[i + AL + 1] += (tbuf[i + AL] < old);
    }

    /* Result is at tbuf[AL..2*AL-1]; overflow word at tbuf[2*AL]. */
    uint64_t *t = &tbuf[AL];
    if (tbuf[2 * AL] || gte_t<AL>(t, n))
        sub_t<AL>(r, t, n);
    else
        for (int i = 0; i < AL; i++) r[i] = t[i];
}

/* ═══════════════════════════════════════════════════════════════════
 *  Sliding-window modular exponentiation: res = base^(n-1) mod n
 *
 *  WIN_BITS selects the precomputed table size vs squaring trade-off:
 *    WIN_BITS=4  →  8 odd powers  (win[8*AL]) — low AL, low reg pressure
 *    WIN_BITS=3  →  4 odd powers  (win[4*AL]) — high AL, avoids spilling
 *                   the win[] table to GPU local memory (e.g. at AL=10
 *                   this saves 40 uint64 = 320 bytes per thread).
 *
 *  __forceinline__ is critical: it lets the compiler see all montmul
 *  calls together and keep every intermediate value in registers across
 *  the full exponentiation rather than spilling at call boundaries.
 * ═══════════════════════════════════════════════════════════════════ */
template<int AL, int WIN_BITS>
__device__ static __forceinline__
void fermat_expmod_mont(uint64_t * __restrict__ res,
                        const uint64_t * __restrict__ e,
                        int msb_e,
                        const uint64_t * __restrict__ n,
                        uint64_t ninv,
                        const uint64_t * __restrict__ base_m)
{
    constexpr int WIN_SIZE = 1 << (WIN_BITS - 1);    /* 4-bit→8, 3-bit→4 */
    constexpr uint32_t WIN_MASK = (1u << WIN_BITS) - 1u;

    /* Precompute odd Montgomery powers: win[k] = base_m^(2k+1) */
    uint64_t win[WIN_SIZE * AL];
    uint64_t tmp[AL];
    for (int i = 0; i < AL; i++) win[i] = base_m[i];   /* win[0] = base^1 */
    montmul_t<AL>(tmp, base_m, base_m, n, ninv);         /* tmp    = base^2  */
    for (int k = 1; k < WIN_SIZE; k++)
        montmul_t<AL>(&win[k * AL], &win[(k-1) * AL], tmp, n, ninv);

    /* Seed result with the leading 1-bit: res = base_m */
    for (int i = 0; i < AL; i++) res[i] = base_m[i];

    /* Left-to-right WIN_BITS-bit sliding-window scan */
    int bit = msb_e - 1;
    while (bit >= 0) {
        if (bit < WIN_BITS - 1) {
            /* Tail: fewer than WIN_BITS bits remain — binary sq-and-mul */
            montmul_t<AL>(res, res, res, n, ninv);
            if ((e[bit >> 6] >> (bit & 63)) & 1)
                montmul_t<AL>(res, res, base_m, n, ninv);
            bit--;
        } else {
            /* Extract WIN_BITS-bit window: bits [bit-(WIN_BITS-1) .. bit] */
            int lo  = bit - (WIN_BITS - 1);
            int lm  = lo >> 6;
            int off = lo & 63;
            uint32_t w = (uint32_t)(e[lm] >> off) & WIN_MASK;
            if (off > 64 - WIN_BITS && lm + 1 < AL)
                w |= (uint32_t)(e[lm + 1] << (64 - off)) & WIN_MASK;
            if (w == 0) {
                for (int s = 0; s < WIN_BITS; s++)
                    montmul_t<AL>(res, res, res, n, ninv);
            } else {
                int z  = __ffs((int)w) - 1;   /* trailing zeros of w */
                int sq = WIN_BITS - z;
                for (int s = 0; s < sq; s++)
                    montmul_t<AL>(res, res, res, n, ninv);
                montmul_t<AL>(res, res, &win[((w >> z) >> 1) * AL], n, ninv);
                for (int s = 0; s < z; s++)
                    montmul_t<AL>(res, res, res, n, ninv);
            }
            bit -= WIN_BITS;
        }
    }

    /* Result stays in Montgomery form (res = base^e · R mod n); the caller
       decides when to convert back via montmul_t(res, res, one, n, ninv). */
}

/* Miller-Rabin strong probable-prime test, base 2.
   Replaces the old base-2 AND base-3 Fermat pair: one exponentiation plus
   s <= trailing-zeros(n-1) squarings, so it is roughly half the GPU work of
   two Fermat exponentiations while being a strictly stronger test (base-2
   strong pseudoprimes are far rarer than base-2 Fermat pseudoprimes).
   A real prime always passes (no false negatives), so no gap is missed; a
   rare strong pseudoprime is only a false positive that the CPU BPSW check
   rejects for any merit-qualified gap. */
template<int AL>
__device__ static __forceinline__
int miller_rabin_base2(const uint64_t * __restrict__ n, uint64_t ninv,
                       const uint64_t * __restrict__ e, int msb_e)
{
    /* n-1 = d · 2^s  (d odd) */
    uint64_t d[AL];
    int s = 0;
    for (int i = 0; i < AL; i++) d[i] = e[i];
    while ((d[0] & 1ULL) == 0ULL) {
        for (int i = 0; i < AL - 1; i++)
            d[i] = (d[i] >> 1) | (d[i + 1] << 63);
        d[AL - 1] >>= 1;
        s++;
    }
    int msb_d = msb_e - s;
    if (msb_d < 0) msb_d = 0;

    uint64_t R_mod_n[AL];
    compute_rmodn_t<AL>(R_mod_n, n);
    uint64_t base_m[AL];
    for (int i = 0; i < AL; i++) base_m[i] = R_mod_n[i];
    moddbl_t<AL>(base_m, n);                       /* base_m = Mont(2) */

    /* x = 2^d mod n, kept in Montgomery form */
    uint64_t x[AL];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    fermat_expmod_mont<AL, 3>(x, d, msb_d, n, ninv, base_m);
#else
    if constexpr (AL <= 7)
        fermat_expmod_mont<AL, 4>(x, d, msb_d, n, ninv, base_m);
    else
        fermat_expmod_mont<AL, 3>(x, d, msb_d, n, ninv, base_m);
#endif

    /* Mont(1) = R mod n ; Mont(n-1) = -R mod n = n - (R mod n) */
    uint64_t mont_nm1[AL];
    sub_t<AL>(mont_nm1, n, R_mod_n);

    if (eq_t<AL>(x, R_mod_n) || eq_t<AL>(x, mont_nm1))
        return 1;
    for (int i = 1; i < s; i++) {
        montmul_t<AL>(x, x, x, n, ninv);           /* x = x² (Mont) */
        if (eq_t<AL>(x, mont_nm1))
            return 1;
    }
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════
 *  Templated Fermat test kernel
 *  AL = arithmetic width (limbs actually used).
 *  Storage width per candidate is compile-time NL (= GPU_NLIMBS).
 * ═══════════════════════════════════════════════════════════════════ */

template<int AL>
__global__ void fermat_kernel_t(const uint64_t * __restrict__ cands,
                                uint8_t        * __restrict__ results,
                                uint32_t count)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    uint64_t n[AL];
    const uint64_t *src = &cands[(size_t)idx * (size_t)AL];
    /* __ldg() routes through the read-only cache (texture path), which is
       independent of L1 and improves bandwidth when many threads access
       different candidates (non-coalesced or scattered global reads). */
    for (int i = 0; i < AL; i++) n[i] = __ldg(&src[i]);

    if ((n[0] & 1) == 0) { results[idx] = 0; return; }

    uint64_t ninv = compute_ninv(n[0]);

    int top = AL - 1;
    while (top > 0 && n[top] == 0) top--;

    /* Exponent e = n-1  (n is odd, so e[0] = n[0]-1, no borrow) */
    uint64_t e[AL];
    for (int i = 0; i < AL; i++) e[i] = n[i];
    e[0]--;
    int msb_e = top * 64 + (63 - __clzll(e[top]));

    results[idx] = (uint8_t)miller_rabin_base2<AL>(n, ninv, e, msb_e);
}

/* SoA-specialized scalar kernel for generic AL.
   Layout: cands_soa[(limb * count) + idx]. */
template<int AL>
__global__ void fermat_kernel_soa_t(const uint64_t * __restrict__ cands_soa,
                                    uint8_t        * __restrict__ results,
                                    uint32_t count)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    uint64_t n[AL];
    for (int i = 0; i < AL; i++)
        n[i] = __ldg(&cands_soa[(size_t)i * (size_t)count + idx]);

    if ((n[0] & 1) == 0) { results[idx] = 0; return; }

    uint64_t ninv = compute_ninv(n[0]);

    int top = AL - 1;
    while (top > 0 && n[top] == 0) top--;

    uint64_t e[AL];
    for (int i = 0; i < AL; i++) e[i] = n[i];
    e[0]--;
    int msb_e = top * 64 + (63 - __clzll(e[top]));

    results[idx] = (uint8_t)miller_rabin_base2<AL>(n, ninv, e, msb_e);
}

/* ═══════════════════════════════════════════════════════════════════
 *  CIOS 32-bit-limb Miller-Rabin kernel — GPU_MR_KERNEL=cios
 *
 *  Shape: ONE THREAD PER CANDIDATE, all limbs in registers, no shuffles, no
 *  barriers, no shared memory.  A warp therefore carries 32 independent
 *  candidates in lockstep instead of CGBN TPI=8's 4, and occupancy (registers
 *  only) sets how many chains are in flight.
 *
 *  Measured on the RTX 3070 (standalone harness tools/bench_cios_mr.cu,
 *  GMP-validated on primes, composites and top-bit-clear 762-bit candidates):
 *  1.73M cand/s at 768-bit vs CGBN TPI=8's 1.39M (~1.25x), and CGBN loses more
 *  at the small batches the chain actually uses (0.96M at a 2048 batch).
 *
 *  Registered widths: 2*AL for AL in {5,6,12,16,32} (320..2048-bit).  The
 *  original shape kept 6*N32 words live (n, one, neg, y, dsh, nm1), which is
 *  exactly why 24 x 32-bit limbs (768-bit) was the ceiling.  The current shape
 *  recomputes Mont(1) after the loop and reads the exponent bits straight out
 *  of n, leaving n[N32] + y[N32] + the (N32+2)-word accumulator live, so 32
 *  and 64 limbs fit at 4 / 2 blocks per SM.  COMPILE CONSTRAINT: the outer
 *  multiply loop must stay `#pragma unroll 1` -- fully unrolling the N32^2
 *  nest segfaults nvcc 12.4 at 64 limbs (see the note in cios_mont_mul).
 *
 *  GEOMETRY NOTE (measured 2026-09-22, see the README GPU_MR_KERNEL row): CIOS
 *  wins the standalone large-batch stream (+25%) but LOSES end-to-end on the
 *  fused chain (-8..-35%), because that path submits only a few hundred to ~2k
 *  candidates per MR launch while 1 thread/candidate needs >=4k in flight.
 *  The --gap-hunt walk batches ~1.8-2.2M candidates per MR flight (K windows x
 *  ~355 tests/window), which is the geometry the standalone win came from; the
 *  16/32-limb instantiations exist for that path (shifts 720 / 1784).
 *
 *  CORRECTNESS TRAP (the one real one): Mont(1) = R mod n = 2^(32*N32) mod n
 *  must NOT be computed as 2^(32*N32) - n.  That shortcut only holds when
 *  n >= 2^(32*N32 - 1); production candidates at shift 507 are 763-bit inside
 *  a 768-bit stride (top limb partly zero), where it is simply wrong.  Exact
 *  route: b = bitlength(n); R0 = 2^b - n (limb-wise subtract, no borrow
 *  ambiguity); then (32*N32 - b) doublings -> 5 doublings in production.
 * ═══════════════════════════════════════════════════════════════════ */

/* r = a * b * R^-1 mod n  (CIOS, Coarsely Integrated Operand Scanning).
   r may alias a and/or b: it is written only at the end. */
template<int N32>
__device__ static __forceinline__
void cios_mont_mul(uint32_t *__restrict__ r, const uint32_t *__restrict__ a,
                   const uint32_t *__restrict__ b,
                   const uint32_t *__restrict__ n, uint32_t n0inv)
{
    uint32_t t[N32 + 2];
#pragma unroll
    for (int i = 0; i < N32 + 2; i++) t[i] = 0U;

    /* The OUTER loop stays rolled ON PURPOSE.  Fully unrolling this nest
       (outer x inner = N32^2 mul-adds) makes nvcc 12.4 (V12.4.131) crash on
       the 64-limb instantiation -- "cicc: Segmentation fault (core dumped)"
       after ~2 min, no diagnostic -- and take minutes on the smaller ones;
       with this single directive every width 10..64 compiles in seconds.
       The inner loop is still fully unrolled, so each outer iteration still
       presents N32 independent mul-adds to the scheduler, and the CIOS
       reduction chain is serial anyway (m depends on t[0] of the previous
       iteration), so the branch costs ~2% rather than ~2x. */
#pragma unroll 1
    for (int i = 0; i < N32; i++) {
        uint64_t c = 0;
        const uint64_t bi = (uint64_t)b[i];
#pragma unroll
        for (int j = 0; j < N32; j++) {
            uint64_t p = (uint64_t)a[j] * bi + (uint64_t)t[j] + c;
            t[j] = (uint32_t)p;
            c = p >> 32;
        }
        uint64_t s  = (uint64_t)t[N32] + c;
        uint64_t s2 = (uint64_t)t[N32 + 1] + (s >> 32);
        t[N32]     = (uint32_t)s;
        t[N32 + 1] = (uint32_t)s2;

        uint32_t m = t[0] * n0inv;                 /* mod 2^32 by truncation */
        c = ((uint64_t)t[0] + (uint64_t)m * (uint64_t)n[0]) >> 32;
#pragma unroll
        for (int j = 1; j < N32; j++) {
            uint64_t p = (uint64_t)m * (uint64_t)n[j] + (uint64_t)t[j] + c;
            t[j - 1] = (uint32_t)p;
            c = p >> 32;
        }
        uint64_t s3 = (uint64_t)t[N32] + c;
        t[N32 - 1] = (uint32_t)s3;
        t[N32]     = (uint32_t)((uint64_t)t[N32 + 1] + (s3 >> 32));
        t[N32 + 1] = 0U;
    }

    /* result may be in [n, 2n): one conditional subtraction.  Done on t in
       place (compare first, subtract only if needed) so no N32-word scratch
       array is live -- that array is what used to cap the usable width. */
    uint32_t borrow = 0;
#pragma unroll
    for (int j = 0; j < N32; j++) {
        uint64_t d = (uint64_t)t[j] - (uint64_t)n[j] - (uint64_t)borrow;
        borrow = (uint32_t)((d >> 32) & 1ULL);
    }
    if (t[N32] != 0U || borrow == 0U) {
        borrow = 0;
#pragma unroll
        for (int j = 0; j < N32; j++) {
            uint64_t d = (uint64_t)t[j] - (uint64_t)n[j] - (uint64_t)borrow;
            t[j] = (uint32_t)d;
            borrow = (uint32_t)((d >> 32) & 1ULL);
        }
    }
#pragma unroll
    for (int j = 0; j < N32; j++) r[j] = t[j];
}

/* r = 2*r mod n, in place (one shift + one conditional subtract).  No N32-word
   scratch array: r is doubled in place, then compared against n, and only then
   subtracted -- the sum's carry-out and the compare's borrow-out together say
   whether 2r >= n. */
template<int N32>
__device__ static __forceinline__
void cios_dbl_mod(uint32_t *__restrict__ r, const uint32_t *__restrict__ n)
{
    uint32_t c = 0;
#pragma unroll
    for (int j = 0; j < N32; j++) {
        uint64_t s = ((uint64_t)r[j] << 1) | (uint64_t)c;
        r[j] = (uint32_t)s;
        c = (uint32_t)(s >> 32);
    }
    uint32_t borrow = 0;
#pragma unroll
    for (int j = 0; j < N32; j++) {
        uint64_t d = (uint64_t)r[j] - (uint64_t)n[j] - (uint64_t)borrow;
        borrow = (uint32_t)((d >> 32) & 1ULL);
    }
    if (c != 0U || borrow == 0U) {
        borrow = 0;
#pragma unroll
        for (int j = 0; j < N32; j++) {
            uint64_t d = (uint64_t)r[j] - (uint64_t)n[j] - (uint64_t)borrow;
            r[j] = (uint32_t)d;
            borrow = (uint32_t)((d >> 32) & 1ULL);
        }
    }
}

/* one = R mod n = 2^(32*N32) mod n for odd n (exact for every n < 2^(32*N32)).
   Start from 2^b - n (b = bitlength(n)) and double (32*N32 - b) times -- the
   R - n shortcut is only valid for n >= 2^(32*N32 - 1), which production
   candidates are not (763-bit candidates inside a 768-bit stride). */
template<int N32>
__device__ static __forceinline__
void cios_mont_one(uint32_t *__restrict__ one, const uint32_t *__restrict__ n)
{
    int b = 0;
#pragma unroll
    for (int j = N32 - 1; j >= 0; j--) {
        if (b == 0 && n[j] != 0U) b = j * 32 + (32 - __clz(n[j]));
    }
    uint32_t borrow = 0;
#pragma unroll
    for (int j = 0; j < N32; j++) {
        uint32_t v = (b < N32 * 32 && j == (b >> 5)) ? (1U << (b & 31)) : 0U;
        uint64_t d = (uint64_t)v - (uint64_t)n[j] - (uint64_t)borrow;
        one[j] = (uint32_t)d;
        borrow = (uint32_t)((d >> 32) & 1ULL);
    }
#pragma unroll 1
    for (int i = b; i < N32 * 32; i++) cios_dbl_mod<N32>(one, n);
}

/* Bit `pos` (0 = LSB) of n-1 for odd n: n-1 is n with word 0 decremented and
   no borrow out of word 0, so no nm1/ shifted-exponent array has to be kept
   live across the squaring loop. */
template<int N32>
__device__ static __forceinline__
uint32_t cios_nm1_bit(const uint32_t *__restrict__ n, int pos)
{
    const int w = pos >> 5;
    if (w >= N32) return 0U;
    return ((n[w] - (w == 0 ? 1U : 0U)) >> (pos & 31)) & 1U;
}

/* Base-2 strong probable-prime test.  1 = probable prime, 0 = composite.
   n-1 = 2^s * d; y = 2^d in Montgomery form; then up to s-1 squarings looking
   for -1.  Multiplication by the base 2 is a doubling in Montgomery form, so
   the set exponent bits cost an add instead of a full Montgomery multiply. */
template<int N32>
__device__ static __forceinline__
int cios_mr_base2(const uint32_t *__restrict__ nin)
{
    /* Live registers through the squaring loop: n[N32], y[N32] and the
       N32+2-word accumulator inside cios_mont_mul.  Mont(1) is recomputed
       after the loop and the exponent bits are read out of n directly, so
       neither one[] nor the (nm1[], dsh[]) pair is live here. */
    uint32_t n[N32], one[N32], y[N32];
    uint32_t n0inv = 1U;
#pragma unroll
    for (int k = 0; k < 5; k++) n0inv = n0inv * (2U - nin[0] * n0inv);
    n0inv = (uint32_t)(0U - n0inv);              /* n0inv = -n^-1 mod 2^32 */
#pragma unroll
    for (int j = 0; j < N32; j++) n[j] = nin[j];

    cios_mont_one<N32>(y, n);                    /* y = R mod n = Mont(1) */
    cios_dbl_mod<N32>(y, n);                     /* y = Mont(2) */

    /* s = trailing zero bits of n-1 (odd n => word 0 is n[0] - 1) */
    int s = 0;
    {
        int j = 0;
        while (j < N32) {
            uint32_t w = n[j] - (j == 0 ? 1U : 0U);
            if (w != 0U) { while ((w & 1U) == 0U) { w >>= 1; s++; } break; }
            s += 32;
            j++;
        }
    }
    int dbits = N32 * 32 - s;
    while (dbits > 0 && cios_nm1_bit<N32>(n, dbits - 1 + s) == 0U)
        dbits--;

    for (int bit = dbits - 2; bit >= 0; bit--) {
        cios_mont_mul<N32>(y, y, y, n, n0inv);   /* square (in place) */
        if (cios_nm1_bit<N32>(n, bit + s))       /* bit `bit` of d = bit+s of n-1 */
            cios_dbl_mod<N32>(y, n);             /* x Mont(2) == x*2 */
    }

    cios_mont_one<N32>(one, n);                  /* Mont(1), recomputed */
    int is_one = 1, is_neg = 1;
    uint32_t carry = 0U;
#pragma unroll
    for (int j = 0; j < N32; j++) {
        if (y[j] != one[j]) is_one = 0;
        /* Mont(-1) test without materialising n - one: y + one == n */
        uint64_t sum = (uint64_t)y[j] + (uint64_t)one[j] + (uint64_t)carry;
        carry = (uint32_t)(sum >> 32);
        if ((uint32_t)sum != n[j]) is_neg = 0;
    }
    if (carry != 0U) is_neg = 0;
    if (is_one || is_neg) return 1;
    for (int i = 1; i < s; i++) {
        cios_mont_mul<N32>(y, y, y, n, n0inv);
        int got_neg = 1, got_one = 1;
        uint32_t c2 = 0U;
#pragma unroll
        for (int j = 0; j < N32; j++) {
            if (y[j] != one[j]) got_one = 0;
            uint64_t sum = (uint64_t)y[j] + (uint64_t)one[j] + (uint64_t)c2;
            c2 = (uint32_t)(sum >> 32);
            if ((uint32_t)sum != n[j]) got_neg = 0;
        }
        if (c2 != 0U) got_neg = 0;
        if (got_neg) return 1;
        if (got_one) return 0;
    }
    return 0;
}

/* SOA: cands_soa[(word * count) + idx]; AoS: cands[idx * words + word].
   64-bit words hold two little-endian 32-bit limbs. */
/* Register budget per thread scales with N32: the 320/384/768-bit widths keep
   the original 8 blocks/SM (128-reg) target, 1024-bit gets 4 blocks/SM and
   1536/2048-bit 2 blocks/SM (256-reg cap), because the slimmed live set needs
   ~3*N32 + 4 registers and forcing 128 regs at 64 limbs would spill the
   modulus. */
template<int N32, bool SOA>
__global__ void __launch_bounds__(64, (N32 <= 24) ? 8 : ((N32 <= 32) ? 4 : 2))
cios_fermat_kernel(const uint64_t *__restrict__ cands,
                   const uint64_t *__restrict__ cands_soa,
                   uint8_t *__restrict__ results,
                   uint32_t count)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const int words = N32 / 2;
    uint32_t n[N32];
    if (SOA) {
        for (int i = 0; i < words; i++) {
            uint64_t w = __ldg(&cands_soa[(size_t)i * (size_t)count + idx]);
            n[2 * i]     = (uint32_t)w;
            n[2 * i + 1] = (uint32_t)(w >> 32);
        }
    } else {
        const uint64_t *src = &cands[(size_t)idx * (size_t)words];
        for (int i = 0; i < words; i++) {
            uint64_t w = __ldg(&src[i]);
            n[2 * i]     = (uint32_t)w;
            n[2 * i + 1] = (uint32_t)(w >> 32);
        }
    }
    if ((n[0] & 1U) == 0U) { results[idx] = 0; return; }
    results[idx] = (uint8_t)cios_mr_base2<N32>(n);
}

/* ═══════════════════════════════════════════════════════════════════
 *  CGBN-based Fermat kernel: template<BITS, TPI> covers the listed ALs.
 *
 *  Enabled with: make WITH_CGBN_FERMAT=1 ...
 *
 *  TPI selection per AL (per-width defaults since 2026-09-29; launch_fermat
 *  and gpu_fermat_kernel_label share this rule, so the banner never lies):
 *    AL=2  → TPI=4  (128-bit)      AL=4  → TPI=8  (256-bit)
 *    AL=5  → TPI=2  (320-bit; fixed, unpadded Montgomery radix)
 *    AL=6  → TPI=4  (384-bit; TPI=8 via GPU_FERMAT_TPI=8)
 *    AL=8  → TPI=8  (512-bit; TPI=4 via GPU_FERMAT_TPI=4)
 *    AL=10 → TPI=4  (640-bit; fixed, unpadded Montgomery radix)
 *    AL=12/16/20 → TPI=4  (768/1024/1280-bit): the throughput regime favours
 *      the extra threads per candidate — measured 2026-09-29, numbers at the
 *      CGBN_DISP_WIDE call sites below: batch 40000 +20/+25/+14 %, batch 2048
 *      −26/−27/−4.5 %, fused mining chain +8.6/+8.8 % at shifts 507/720;
 *      TPI=8/16/32 via GPU_FERMAT_TPI
 *    AL=24/28 → scalar (CGBN AoS is not reliable at these widths)
 *    AL=32 → TPI=8 (2048-bit; TPI=4/16/32 via env)
 *    other AL → no CGBN, scalar fermat_kernel_t fallback.
 *  (The old "largest power-of-2 dividing 2×AL, capped at 8" rule described
 *  the pre-2026-09-29 policy where TPI=8 was the only wide-AL option; the
 *  jump-scan kernel below still has its own JUMP_LAUNCH table: AL=20 → 8.)
 *
 *  Correctness fix baked in: CGBN fwmont_mul uses lazy reduction —
 *  mont_sqr can return r ∈ [N, 2N).  Explicit reduce after every
 *  squaring brings r into [0, N) before the add+cond-sub double.
 * ═══════════════════════════════════════════════════════════════════ */
#if defined(WITH_CGBN_FERMAT)
/* cgbn.h checks __CUDA_ARCH__ (not __CUDACC__) for its device path;
   the host-compilation phase of nvcc falls through to cgbn_cpu.h (#error)
   unless __GMP_H__ is defined first.  Including gmp.h routes it to
   cgbn_mpz.h instead, which provides cgbn_mem_t<BITS> for host code. */
#include <gmp.h>
#include "cgbn/cgbn.h"

/* Params struct parameterised on TPI; everything else fixed. */
template<uint32_t TPI_VAL>
struct CgbnFermatParams {
    static const uint32_t TPB           = 128;   /* threads/block       */
    static const uint32_t MAX_ROTATION  = 4;
    static const uint32_t SHM_LIMIT     = 0;
    static const bool     CONSTANT_TIME = false;
    static const uint32_t TPI           = TPI_VAL;
};

/* Montgomery constants WITHOUT cgbn_bn2mont (which needs CGBN's division path).
   Division-free, mathematically identical:
     np0     = -N^{-1} mod 2^32   (5 Newton steps on the low 32 bits)
     Mont(1) = R mod N            = 2^b - N with (BITS-b) doublings
               (full-width N >= R/2:  R - N == (0 - N) mod R)
     Mont(2) = 2*Mont(1) mod N
   Why it exists: cgbn_bn2mont -> rem_wide -> dlimbs_algs_multi, which NVIDIA
   never implemented, so every LIMBS>TPI config (e.g. 768-bit TPI=4, LIMBS=6)
   failed to COMPILE.  With no division in the kernel's call graph that class
   is never instantiated.  It is also cheaper than bn2mont's wide division at
   every TPI (one subtract + <=BITS/64 doublings per candidate). */
template<uint32_t BITS, typename env_t>
__device__ static __forceinline__
void cgbn_mont_constants(env_t &env, typename env_t::cgbn_t &mont_one,
                         typename env_t::cgbn_t &mont_two,
                         const typename env_t::cgbn_t &N, uint32_t &np0)
{
    typedef typename env_t::cgbn_t bn_t;
    bn_t t;

    uint32_t n0 = cgbn_extract_bits_ui32(env, N, 0, 32);
    uint32_t inv = 1u;
    #pragma unroll
    for (int k = 0; k < 5; k++) inv *= (2u - n0 * inv);
    np0 = 0u - inv;

    uint32_t clz = cgbn_clz(env, N);
    if (clz == 0) {
        cgbn_set_ui32(env, t, 0);
        cgbn_sub(env, mont_one, t, N);          /* R - N */
    } else {
        uint32_t b = (uint32_t)BITS - clz;      /* bitlength(N), in (0,BITS) */
        cgbn_set_ui32(env, t, 1);
        cgbn_shift_left(env, mont_one, t, b);   /* 2^b */
        cgbn_sub(env, mont_one, mont_one, N);   /* 2^b - N */
        for (uint32_t i = b; i < (uint32_t)BITS; i++) {
            uint32_t carry = cgbn_add(env, t, mont_one, mont_one);
            if (carry || cgbn_compare(env, t, N) >= 0)
                cgbn_sub(env, mont_one, t, N);
            else
                cgbn_set(env, mont_one, t);
        }
    }
    {
        uint32_t carry = cgbn_add(env, t, mont_one, mont_one);
        if (carry || cgbn_compare(env, t, N) >= 0)
            cgbn_sub(env, mont_two, t, N);
        else
            cgbn_set(env, mont_two, t);
    }
}

/* Miller-Rabin base 2 on an already-loaded odd N.  Returns 1 = probable
   prime, 0 = composite.  Shared by the batch kernel and the jump-scan walk
   kernel (Kehrig-style serial chains) so both paths use IDENTICAL math. */
template<uint32_t BITS, uint32_t TPI_VAL, typename env_t>
__device__ static __forceinline__
uint8_t cgbn_mr2(env_t &env, typename env_t::cgbn_t &N)
{
    typename env_t::cgbn_t e, d, r, t, mont_one, mont_nm1;
    uint32_t np0;
    int32_t  pos;

    cgbn_sub_ui32(env, e,    N, 1);              /* e = n-1 */

    /* Miller-Rabin base 2: n-1 = d · 2^s, d odd */
    uint32_t s = cgbn_ctz(env, e);
    cgbn_shift_right(env, d, e, s);              /* d = (n-1) >> s */

    cgbn_mont_constants<BITS>(env, mont_one, r, N, np0);   /* r = Mont(2) */
    pos = (int32_t)(BITS - 1) - (int32_t)cgbn_clz(env, d) - 1;
    while (pos >= 0) {
        cgbn_mont_sqr(env, r, r, N, np0);
        /* fwmont_mul lazy-reduces to [0,2N); add+cond_sub requires [0,N). */
        if (cgbn_compare(env, r, N) >= 0)
            cgbn_sub(env, r, r, N);
        if (cgbn_extract_bits_ui32(env, d, (uint32_t)pos, 1)) {
            uint32_t carry = cgbn_add(env, t, r, r);   /* r = 2·r (base 2) */
            if (carry || cgbn_compare(env, t, N) >= 0)
                cgbn_sub(env, r, t, N);
            else
                cgbn_set(env, r, t);
        }
        pos--;
    }
    /* r = Mont(2^d).  Mont(1) = R mod n (from cgbn_mont_constants);
       Mont(n-1) = -R ≡ n - Mont(1). */
    cgbn_sub(env, mont_nm1, N, mont_one);

    uint8_t ok = (cgbn_compare(env, r, mont_one) == 0 ||
                  cgbn_compare(env, r, mont_nm1) == 0) ? 1 : 0;
    for (uint32_t i = 1; i < s; i++) {
        cgbn_mont_sqr(env, r, r, N, np0);
        if (cgbn_compare(env, r, N) >= 0)
            cgbn_sub(env, r, r, N);
        if (!ok && cgbn_compare(env, r, mont_nm1) == 0)
            ok = 1;
    }
    return ok;
}

/* Single kernel template: instantiated for each (BITS, TPI) pair.
   uint64_t[BITS/64] and cgbn_mem_t<BITS> share the same little-endian
   uint32_t layout, so reinterpret_cast between them is safe.           */

template<uint32_t BITS, uint32_t TPI_VAL>
__global__ static
void cgbn_fermat_kernel_t(cgbn_mem_t<BITS> *cands,
                          uint8_t * __restrict__ results,
                          uint32_t n)
{
    int32_t id = (int32_t)((blockIdx.x * blockDim.x + threadIdx.x) / TPI_VAL);
    if ((uint32_t)id >= n) return;

    typedef cgbn_context_t<TPI_VAL, CgbnFermatParams<TPI_VAL>> ctx_t;
    typedef cgbn_env_t<ctx_t, BITS>                             env_t;
    typedef typename env_t::cgbn_t                              bn_t;

    ctx_t    ctx(cgbn_no_checks);
    env_t    env(ctx);
    bn_t     N;

    cgbn_load    (env, N,    cands + id);
    if ((cgbn_extract_bits_ui32(env, N, 0, 1) & 1u) == 0u) {
        results[id] = 0;
        return;
    }
    results[id] = cgbn_mr2<BITS, TPI_VAL>(env, N);
}

/* SoA variant for CGBN path.
   Input layout: cands_soa[(limb * n) + id], limb is uint64 limb index.
   We repack one candidate into local cgbn_mem_t<BITS> before cgbn_load(). */
template<uint32_t BITS, uint32_t TPI_VAL>
__global__ static
void cgbn_fermat_kernel_soa_t(const uint64_t * __restrict__ cands_soa,
                              uint8_t * __restrict__ results,
                              uint32_t n)
{
    int32_t id = (int32_t)((blockIdx.x * blockDim.x + threadIdx.x) / TPI_VAL);
    if ((uint32_t)id >= n) return;

    typedef cgbn_context_t<TPI_VAL, CgbnFermatParams<TPI_VAL>> ctx_t;
    typedef cgbn_env_t<ctx_t, BITS>                             env_t;
    typedef typename env_t::cgbn_t                              bn_t;

    ctx_t    ctx(cgbn_no_checks);
    env_t    env(ctx);
    bn_t     N, e, d, r, t, mont_one, mont_nm1;
    uint32_t np0;
    int32_t  pos;

    constexpr int AL_BITS = (int)(BITS / 64u);
    constexpr int INSTANCES_PER_BLOCK = (int)(CgbnFermatParams<TPI_VAL>::TPB / TPI_VAL);
    __shared__ cgbn_mem_t<BITS> sh_n_mem[INSTANCES_PER_BLOCK];
    const int lane = (int)(threadIdx.x & (TPI_VAL - 1));
    const int local_instance = (int)(threadIdx.x / TPI_VAL);

    /* Cooperative load: each lane loads a subset of limbs into shared memory
       so we avoid TPIx redundant per-candidate loads from global SoA storage. */
    uint64_t *n64 = reinterpret_cast<uint64_t *>(&sh_n_mem[local_instance]);
#pragma unroll
    for (int i = lane; i < AL_BITS; i += (int)TPI_VAL)
        n64[i] = __ldg(&cands_soa[(size_t)i * (size_t)n + (uint32_t)id]);

    __syncwarp();
    cgbn_load    (env, N,    &sh_n_mem[local_instance]);
    if ((cgbn_extract_bits_ui32(env, N, 0, 1) & 1u) == 0u) {
        results[id] = 0;
        return;
    }
    cgbn_sub_ui32(env, e,    N, 1);              /* e = n-1 */

    /* Miller-Rabin base 2: n-1 = d · 2^s, d odd */
    uint32_t s = cgbn_ctz(env, e);
    cgbn_shift_right(env, d, e, s);              /* d = (n-1) >> s */

    cgbn_mont_constants<BITS>(env, mont_one, r, N, np0);   /* r = Mont(2) */
    pos = (int32_t)(BITS - 1) - (int32_t)cgbn_clz(env, d) - 1;
    while (pos >= 0) {
        cgbn_mont_sqr(env, r, r, N, np0);
        if (cgbn_compare(env, r, N) >= 0)
            cgbn_sub(env, r, r, N);
        if (cgbn_extract_bits_ui32(env, d, (uint32_t)pos, 1)) {
            uint32_t carry = cgbn_add(env, t, r, r);   /* r = 2·r (base 2) */
            if (carry || cgbn_compare(env, t, N) >= 0)
                cgbn_sub(env, r, t, N);
            else
                cgbn_set(env, r, t);
        }
        pos--;
    }

    /* r = Mont(2^d).  Mont(1) = R mod n (from cgbn_mont_constants);
       Mont(n-1) = -R ≡ n - Mont(1).
       No early return here — that would break CGBN's warp-uniform sync. */
    cgbn_sub(env, mont_nm1, N, mont_one);

    uint8_t ok = (cgbn_compare(env, r, mont_one) == 0 ||
                  cgbn_compare(env, r, mont_nm1) == 0) ? 1 : 0;
    for (uint32_t i = 1; i < s; i++) {
        cgbn_mont_sqr(env, r, r, N, np0);
        if (cgbn_compare(env, r, N) >= 0)
            cgbn_sub(env, r, r, N);
        if (!ok && cgbn_compare(env, r, mont_nm1) == 0)
            ok = 1;
    }
    results[id] = ok;
}

/* ═══════════════════════════════════════════════════════════════════
 *  Jump-scan walk kernel (Kehrig-style gap finding)
 *
 *  One thread block per window runs a SERIAL Miller-Rabin chain over the
 *  window's survivors: confirm the first prime, then jump forward by the
 *  gap threshold and walk backward until a prime is found.  If the walk
 *  reaches the chain prime itself, the gap is >= threshold — the true
 *  upper endpoint is found by a forward scan and the pair is recorded.
 *  This tests ~1.5 survivors per prime instead of ALL survivors; windows
 *  are independent, so many windows run in parallel across SMs.
 *
 *  Output per window: packed (start_off << 32 | end_off) pairs and a
 *  count.  A count of max_gaps_per_window+1 is the fail-closed overflow
 *  sentinel (the host rejects the batch).
 * ═══════════════════════════════════════════════════════════════════ */
template<uint32_t BITS, uint32_t TPI_VAL>
__global__ static
void cgbn_jump_scan_kernel_t(const uint64_t * __restrict__ cands_aos,
                             const uint64_t * __restrict__ offs,
                             const uint32_t * __restrict__ counts,
                             const uint32_t * __restrict__ cums,
                             const uint64_t * __restrict__ thresholds,
                             uint32_t active_limbs,
                             uint32_t max_gaps_per_window,
                             uint64_t * __restrict__ out_gaps,
                             uint32_t * __restrict__ out_counts)
{
    uint32_t w = blockIdx.x;

    typedef cgbn_context_t<TPI_VAL, CgbnFermatParams<TPI_VAL>> ctx_t;
    typedef cgbn_env_t<ctx_t, BITS>                             env_t;
    typedef typename env_t::cgbn_t                              bn_t;

    ctx_t    ctx(cgbn_no_checks);
    env_t    env(ctx);
    bn_t     N;

    uint32_t base_idx = cums[w];
    uint32_t nc       = counts[w];
    const uint64_t *cand = cands_aos + (size_t)base_idx * (size_t)active_limbs;
    const uint64_t *woff = offs + base_idx;
    uint64_t thresh = thresholds[w];

    uint32_t out = 0;
    uint32_t overflow = 0;

    /* First prime in the window: its predecessor is unknown (windows are
       the primorial P apart), so no gap can end at it — same semantics as
       the batch-path host chaining. */
    uint32_t p = 0;
    int found = 0;
    for (uint32_t i = 0; i < nc; i++) {
        const cgbn_mem_t<BITS> *cp =
            reinterpret_cast<const cgbn_mem_t<BITS> *>(
                cand + (size_t)i * (size_t)active_limbs);
        cgbn_load(env, N, const_cast<cgbn_mem_t<BITS> *>(cp));
        if ((cgbn_extract_bits_ui32(env, N, 0, 1) & 1u) != 0u &&
            cgbn_mr2<BITS, TPI_VAL>(env, N)) {
            p = i;
            found = 1;
            break;
        }
    }
    if (!found) {
        out_counts[w] = 0;
        return;
    }

    while (1) {
        uint32_t q = p + 1;
        while (q < nc && (woff[q] - woff[p]) < thresh)
            q++;
        if (q >= nc)
            break;

        /* Walk backward from q-1 down to p+1; the first prime found is the
           chain's next link (everything above it is composite). */
        uint32_t r = 0;
        int have_r = 0;
        for (uint32_t j = q - 1; j > p; j--) {
            const cgbn_mem_t<BITS> *cp =
                reinterpret_cast<const cgbn_mem_t<BITS> *>(
                    cand + (size_t)j * (size_t)active_limbs);
            cgbn_load(env, N, const_cast<cgbn_mem_t<BITS> *>(cp));
            if ((cgbn_extract_bits_ui32(env, N, 0, 1) & 1u) != 0u &&
                cgbn_mr2<BITS, TPI_VAL>(env, N)) {
                r = j;
                have_r = 1;
                break;
            }
        }
        if (have_r) {
            p = r;
            continue;
        }

        /* Backward walk hit p: all of (p, q) is composite, so the gap
           p -> next-prime is >= threshold.  Find the true upper endpoint. */
        uint32_t u = q;
        int have_u = 0;
        for (; u < nc; u++) {
            const cgbn_mem_t<BITS> *cp =
                reinterpret_cast<const cgbn_mem_t<BITS> *>(
                    cand + (size_t)u * (size_t)active_limbs);
            cgbn_load(env, N, const_cast<cgbn_mem_t<BITS> *>(cp));
            if ((cgbn_extract_bits_ui32(env, N, 0, 1) & 1u) != 0u &&
                cgbn_mr2<BITS, TPI_VAL>(env, N)) {
                have_u = 1;
                break;
            }
        }
        if (!have_u)
            break;   /* window cut — same semantics as the batch path */

        if (out < max_gaps_per_window)
            out_gaps[(size_t)w * (size_t)max_gaps_per_window + out] =
                ((uint64_t)(uint32_t)woff[p] << 32) | (uint32_t)woff[u];
        else
            overflow = 1;
        out++;
        p = u;
    }
    out_counts[w] = overflow ? (max_gaps_per_window + 1) : out;
}

#define CGBN_FERMAT_AVAILABLE 1
#endif /* WITH_CGBN_FERMAT */

static __host__ __forceinline__ int gpu_fermat_cgbn_soa_enabled()
{
    static int initialized = 0;
    static int enabled = 1;
    if (!initialized) {
        const char *env = getenv("GPU_FERMAT_CGBN_SOA");
        if (env && *env) {
            while (*env && isspace((unsigned char)*env)) env++;
            enabled = !(*env == '0' || *env == 'n' || *env == 'N' ||
                        *env == 'f' || *env == 'F');
        }
        initialized = 1;
    }
    return enabled;
}

/* Measurement hook (documented in the README env table): GPU_FERMAT_NO_CGBN=1
   forces the SCALAR Montgomery path even where CGBN is available, so the two
   arithmetic backends can be A/B'd at the same size from the same binary.
   They are not comparable by limb count alone: the CGBN path runs TPI threads
   per candidate (8 at AL=12..20, i.e. 1-3 limbs per thread plus inter-thread
   carries) while the scalar path keeps all AL limbs in one thread's registers.
   This is the only way to settle "is CGBN the right backend" with a number
   instead of an assumption.  Default off. */
static __host__ __forceinline__ int gpu_fermat_no_cgbn(void)
{
    static int initialized = 0;
    static int disabled = 0;
    if (!initialized) {
        const char *env = getenv("GPU_FERMAT_NO_CGBN");
        if (env && *env && *env != '0' && *env != 'n' && *env != 'N' &&
            *env != 'f' && *env != 'F') {
            disabled = 1;
            fprintf(stderr, "GPU Fermat: CGBN DISABLED by GPU_FERMAT_NO_CGBN "
                            "-> scalar Montgomery path (measurement only)\n");
        }
        initialized = 1;
    }
    return disabled;
}

/* ── Kernel dispatch: launch the narrowest specialization that fits ──
   Candidates are stored at active_limbs stride, and the kernel
   operates on AL limbs.  Speedup ≈ (NL/AL)² from Montgomery mul.

   Specializations: every integer from 5 to 20 (and NL as fallback).
   IMPORTANT: stride == active_limbs, so every possible AL value must
   have an exact dispatch entry.  A gap (e.g. AL=7 dispatching to
   template<8>) would read past each candidate into the next one's data.
   E.g. shift 43 → AL=5 → montmul does 5²=25 ops vs 16²=256.       */
static __host__ __forceinline__
int fermat_block_size_for_al(int al)
{
    /* AL-aware launch tuning hook:
       narrower arithmetic uses fewer registers/thread, so we can run
       larger blocks for better occupancy. Keep conservative defaults. */
    if (al <= 6)  return 256;
    if (al <= 10) return 192;
    return 128;
}

template<int AL, bool SOA>
static __host__ __forceinline__
int fermat_block_size_for_kernel()
{
    enum { MAX_CACHE_DEVS = 32 };
    static int cached[MAX_CACHE_DEVS] = {0};

    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess || dev < 0 || dev >= MAX_CACHE_DEVS)
        return fermat_block_size_for_al(AL);

    if (cached[dev] > 0) return cached[dev];

    int min_grid = 0;
    int block = 0;
    if constexpr (SOA) {
        err = cudaOccupancyMaxPotentialBlockSize(
            &min_grid, &block, fermat_kernel_soa_t<AL>, 0, 0);
    } else {
        err = cudaOccupancyMaxPotentialBlockSize(
            &min_grid, &block, fermat_kernel_t<AL>, 0, 0);
    }

    if (err == cudaSuccess && block > 0) {
        /* Keep launch shape warp-aligned and conservative for heavy kernels. */
        block = (block / 32) * 32;
        if (block < 64)  block = 64;
        if (block > 256) block = 256;
        cached[dev] = block;
    } else {
        cached[dev] = fermat_block_size_for_al(AL);
    }

    return cached[dev];
}

static __host__ __forceinline__ int cgbn_supports_al(int al)
{
#if defined(CGBN_FERMAT_AVAILABLE)
    switch (al) {
    #if NL >= 2
    case 2:
    #endif
    #if NL >= 4
    case 4:
    #endif
    #if NL >= 5
    case 5:
    #endif
    #if NL >= 6
    case 6:
    #endif
    #if NL >= 8
    case 8:
    #endif
    #if NL >= 10
    case 10:
    #endif
    #if NL >= 12
    case 12:
    #endif
    #if NL >= 16
    case 16:
    #endif
    #if NL >= 20
    case 20:
    #endif
    #if NL >= 32
    case 32:
    #endif
    /* Wide widths added 2026-12-01 for the prime-gap-list audit (interior
       scans at 1,000+ digits need 3,300+ bits).  Fixed TPI=8 in the dispatch
       below: for AL >= 32 CGBN's per-width defaults are un-A/B'd anyway, and
       restricting the new widths to one TPI keeps nvcc's compile time and
       register pressure bounded. */
    #if NL >= 40
    case 40:   /* 2560-bit (771 digits) */
    #endif
    #if NL >= 48
    case 48:   /* 3072-bit (925 digits) */
    #endif
    #if NL >= 64
    case 64:   /* 4096-bit (1233 digits) */
    #endif
    #if NL >= 96
    case 96:   /* 6144-bit (1850 digits) */
    #endif
    #if NL >= 128
    case 128:  /* 8192-bit (2466 digits) */
    #endif
    /* AL=24 (1536-bit) and AL=28 (1792-bit) are DELIBERATELY absent: the CGBN
       kernel is wrong at exactly those two widths.  Measured 2026-10-25 with
       tests/test_gpu_fermat: the H2D path (which uses cgbn_fermat_kernel_soa_t)
       matches the CPU reference at AL=24/28 (150 boundary patterns each, 0
       mismatches, 0 false negatives), while the device-pointer path (which
       forces the AoS cgbn_fermat_kernel_t) disagrees with it on 9 and 12 of
       4096 random candidates IN BOTH DIRECTIONS -- i.e. the AoS CGBN kernel
       returns wrong verdicts there, not just a truncated batch.  AL=20 and
       AL=32 are correct on both paths, and the failure is identical with
       GPU_FERMAT_TPI=4 and =8, so it is not the TPI choice.  Both widths now
       fall through to the SCALAR Montgomery path, which the same reference
       test validates at EVERY width; that keeps verdicts correct at shift
       >= 1280 (AL=24) and >= 1536 (AL=28) instead of silently emitting false
       gaps.  No production geometry uses them (the fleet runs AL=16, the hunt
       AL=16/20/32); re-enabling needs the AoS CGBN kernel fixed first, and
       this capability list must be changed together with the dispatch in
       launch_fermat or the layout choice and the banner would lie. */
        return 1;
    default:
        return 0;
    }
#else
    (void)al;
    return 0;
#endif
}

/* Measurement hook (documented in the README env table):
   GPU_MR_KERNEL=cgbn forces the CGBN kernel, =cios the 32-bit CIOS
   single-thread-per-candidate kernel, =sos the SOS kernel (Euler-Jacobi base 2)
   at AL=20.  Unset keeps the production defaults, which is CGBN everywhere
   except AL=20, where SOS is the default because it measures faster there. */
enum { GPU_MR_KERNEL_DEFAULT = 0, GPU_MR_KERNEL_CIOS = 1,
       GPU_MR_KERNEL_SOS = 2, GPU_MR_KERNEL_CGBN = 3 };

static __host__ __forceinline__ int gpu_fermat_mr_kernel(void)
{
    static int cached = -1;
    if (cached >= 0) return cached;
    int v = GPU_MR_KERNEL_DEFAULT;
    const char *env = getenv("GPU_MR_KERNEL");
    if (env && (env[0] == 'c' || env[0] == 'C')) {
        if (env[1] == 'i' || env[1] == 'I') v = GPU_MR_KERNEL_CIOS;
        else if (env[1] == 'g' || env[1] == 'G') v = GPU_MR_KERNEL_CGBN;
    }
    else if (env && (env[0] == 's' || env[0] == 'S'))
        v = GPU_MR_KERNEL_SOS;
    cached = v;
    return v;
}

/* When AL=20 should run the SOS kernel instead of CGBN.

   Both kernels quantise badly on a 46-SM card: each SM holds 5 CGBN blocks
   of 32 candidates (a 7360-candidate wave) or 3 SOS blocks of 128 candidates
   (a 5888-candidate block layer, 17664 per full wave), and a launch that is
   just past a layer boundary spends a second, mostly empty layer on a few
   SMs.  Measured on the RTX 3070, 2026-12-15, bin/bench_fermat 20 <batch> 15
   (candidates/s, CGBN -> SOS):
     4000   352k -> 342k  CGBN        5888   452k -> 489k  SOS
     4400   434k -> 377k  CGBN        6000   383k -> 348k  CGBN
     4500   316k -> 386k  SOS         7000   442k -> 404k  CGBN
     5000   392k -> 427k  SOS         7360   465k -> 427k  CGBN
     5500   430k -> 466k  SOS         7380   401k -> 426k  SOS
                                      8000   431k -> 460k  SOS
                                      11776  472k -> 661k  SOS
                                      32000  478k -> 594k  SOS
                                      160000 487k -> 660k SOS
   So SOS wins when CGBN has just spilled past its 3-block layer while SOS
   still fits its first (count in (4416, 5888]), and for every count above
   CGBN's full 5-block wave (count > 7360).  Below 4416 CGBN still wins (its
   blocks are shorter), and in (5888, 7360] CGBN's fuller occupancy wins; both
   stay on CGBN.  An explicit GPU_MR_KERNEL=sos bypasses this and forces the
   kernel at any batch. */
static __host__ __forceinline__ int gpu_fermat_sos_preferred(uint32_t count)
{
    if (count > 7360u) return 1;
    if (count > 4416u && count <= 5888u) return 1;
    return 0;
}

/* Nonzero when AL=20 should run on the SOS kernel: explicitly requested, or
   the production default.  Only an explicit "cgbn" turns it off, so the
   rollback for the 1280-bit path is one environment variable. */
static __host__ __forceinline__ int gpu_fermat_sos_selected(void)
{
    const int k = gpu_fermat_mr_kernel();
    return k == GPU_MR_KERNEL_SOS || k == GPU_MR_KERNEL_DEFAULT;
}

/* An explicit GPU_MR_KERNEL=sos is a measurement override and skips the batch
   gate; the default honours it so no caller regresses. */
static __host__ __forceinline__ int gpu_fermat_sos_forced(void)
{
    return gpu_fermat_mr_kernel() == GPU_MR_KERNEL_SOS;
}

/* AL=20 (1280 bits) is the only width the vendored 40-limb SOS core covers.
   Measured on the fused-mine geometry (one flight ~ 8 windows x ~1000
   survivors = ~8000 candidates per submit), 2026-12-14, RTX 3070:
   SOS 2.11 us/test against CGBN TPI=4 2.27 (+7.8%), and at a 32000 batch
   1.72 against 2.02 (+17.8%); both 0 mismatches against GMP.  AL=12/16 stay
   on CGBN: there the same core is 1.4-2.0x SLOWER, because at 24/32 limbs the
   per-thread accumulator no longer amortises and CGBN's TPI=4 has more
   threads in flight. */
static __host__ __forceinline__ int sos_supports_al(int al)
{
#if defined(SOS_FERMAT_AVAILABLE)
    return al == 20;
#else
    (void)al;
    return 0;
#endif
}

/* AL values with a cios_fermat_kernel instantiation (N32 = 2*AL limbs of
   32 bits).  AL=20 (1280-bit) needs 40 limbs and does not fit the register
   budget, so it stays on CGBN. */
static __host__ __forceinline__ int cios_supports_al(int al)
{
    switch (al) {
    case 5:  /* 320-bit  -> 10 x 32-bit limbs */
    case 6:  /* 384-bit  -> 12 x 32-bit limbs */
    case 12: /* 768-bit  -> 24 x 32-bit limbs */
    case 16: /* 1024-bit -> 32 x 32-bit limbs (hunt shift ~720)  */
    case 32: /* 2048-bit -> 64 x 32-bit limbs (hunt shift ~1784) */
        return 1;
    default:
        return 0;
    }
}

/* Parsed once per process: GPU_FERMAT_TPI ∈ {4,8,16,32}; -1 = unset/ignored.
   Shared by launch_fermat (picks the kernel) and gpu_fermat_kernel_label()
   so the two can never disagree — the label used to hardcode TPI=8 and
   misreported a whole A/B until the kernel banner exposed it. */
static int gpu_fermat_tpi_override(void)
{
    static int tpi_override = -2;  /* -2 unparsed, -1 none, else 4/8/16/32 */
    if (tpi_override == -2) {
        const char *env = getenv("GPU_FERMAT_TPI");
        tpi_override = -1;
        if (env && *env) {
            int v = atoi(env);
            if (v == 4 || v == 8 || v == 16 || v == 32)
                tpi_override = v;
        }
    }
    return tpi_override;
}

static cudaError_t launch_fermat(int al, cudaStream_t stream,
                                 const uint64_t *d_cands,
                                 const uint64_t *d_cands_soa,
                                 uint8_t *d_results,
                                 uint32_t count,
                                 int use_soa_layout)
{
    /* CIOS 32-bit kernel (opt-in, AL 5/6/12): one thread per candidate, no
       shuffles/barriers.  Any other AL falls through to CGBN/scalar below,
       so this cannot regress shifts whose width has no instantiation. */
    if (gpu_fermat_mr_kernel() == GPU_MR_KERNEL_CIOS && cios_supports_al(al)) {
        static int cios_logged = 0;
        #define CIOS_LAUNCH(N32_VAL) \
            do { \
                const int tpb = 64; \
                int grid = (int)((count + (uint32_t)tpb - 1u) / (uint32_t)tpb); \
                if (!__atomic_exchange_n(&cios_logged, 1, __ATOMIC_RELAXED)) \
                    fprintf(stderr, "GPU Fermat: CIOS kernel active " \
                            "(AL=%d, %d-bit, %d x 32-bit limbs, " \
                            "1 thread/candidate)\n", \
                            (al), (al) * 64, (N32_VAL)); \
                if (use_soa_layout) \
                    cios_fermat_kernel<(N32_VAL), true><<<grid, tpb, 0, stream>>>( \
                        NULL, d_cands_soa, d_results, count); \
                else \
                    cios_fermat_kernel<(N32_VAL), false><<<grid, tpb, 0, stream>>>( \
                        d_cands, NULL, d_results, count); \
                return cudaPeekAtLastError(); \
            } while (0)
        switch (al) {
        case 5:  CIOS_LAUNCH(10); break;
        case 6:  CIOS_LAUNCH(12); break;
        case 12: CIOS_LAUNCH(24); break;
        case 16: CIOS_LAUNCH(32); break;
        case 32: CIOS_LAUNCH(64); break;
        default: break;   /* unreachable: guarded by cios_supports_al */
        }
        #undef CIOS_LAUNCH
    }
    /* SOS kernel: the default at AL=20, where CGBN has no room left (a 40-limb
       one-thread-per-candidate CIOS does not fit the register budget).  Only
       for the batch bands where SOS wins; see gpu_fermat_sos_preferred(). */
#if defined(SOS_FERMAT_AVAILABLE)
    if (sos_supports_al(al) && gpu_fermat_sos_selected() &&
        (gpu_fermat_sos_forced() || gpu_fermat_sos_preferred(count))) {
        static int sos_logged = 0;
        if (!__atomic_exchange_n(&sos_logged, 1, __ATOMIC_RELAXED))
            fprintf(stderr, "GPU Fermat: SOS kernel active (AL=%d, %d-bit, "
                            "40 x 32-bit limbs, Euler-Jacobi base 2, "
                            "1 thread/candidate)\n", al, al * 64);
        return gp_sos_launch_fermat(d_cands, d_cands_soa, d_results, count,
                                    use_soa_layout, stream);
    }
    /* The gate above is silent by default: say once why AL=20 fell through to
       CGBN, or the banner ("SOS-EJ ...") and the runtime line ("CGBN kernel
       active") look like a contradiction. */
    if (sos_supports_al(al) && gpu_fermat_sos_selected() &&
        !gpu_fermat_sos_forced() && !gpu_fermat_sos_preferred(count)) {
        static int sos_gate_logged = 0;
        if (!__atomic_exchange_n(&sos_gate_logged, 1, __ATOMIC_RELAXED))
            fprintf(stderr, "GPU Fermat: AL=%d batch %u is in a CGBN-favoured "
                            "band -> CGBN (SOS is preferred above 7360 or in "
                            "(4416,5888])\n", al, (unsigned)count);
    }
#endif
#if defined(CGBN_FERMAT_AVAILABLE)
    /* CGBN dispatch for the instantiated AL values.
       Auto rule: TPI=8 for AL%4==0, TPI=4 for AL%2==0 (largest power-of-2 ≤ 8
       dividing 2×AL).  AL=12/16 replace that auto rule with a measured TPI=4
       default (see CGBN_DISP_WIDE just below); GPU_FERMAT_TPI overrides both.
       AL=5 and AL=10 use fixed unpadded TPI values; the other odd widths
       fall through to the scalar FERMAT_DISPATCH macros below.
       All template instantiations share the same kernel body; nvcc compiles
       only those actually referenced in the switch cases guarded by #if NL>=. */
    {
        static int cgbn_logged = 0;

        if (!gpu_fermat_no_cgbn()) {
        const int tpi_override = gpu_fermat_tpi_override();

        #define CGBN_LAUNCH(AL_VAL, TPI_VAL) \
            do { \
                const int tpb  = (int)CgbnFermatParams<TPI_VAL>::TPB; \
                const int ipb  = tpb / (int)(TPI_VAL); \
                int grid = (int)((count + (uint32_t)ipb - 1u) / (uint32_t)ipb); \
                if (!__atomic_exchange_n(&cgbn_logged, 1, __ATOMIC_RELAXED)) \
                    fprintf(stderr, "GPU Fermat: CGBN kernel active " \
                            "(AL=%d, %d-bit, TPI=%d)\n", \
                            (AL_VAL), (AL_VAL) * 64, (TPI_VAL)); \
                if (use_soa_layout) { \
                    cgbn_fermat_kernel_soa_t<(AL_VAL)*64u, (TPI_VAL)><<<grid, tpb, 0, stream>>>( \
                        d_cands_soa, d_results, count); \
                } else { \
                    cgbn_fermat_kernel_t<(AL_VAL)*64u, (TPI_VAL)><<<grid, tpb, 0, stream>>>( \
                        reinterpret_cast<cgbn_mem_t<(AL_VAL)*64u>*>( \
                            const_cast<uint64_t*>(d_cands)), \
                        d_results, count); \
                } \
                return cudaPeekAtLastError(); \
            } while (0)

        /* Wide ALs (768-bit+): TPI 4/8/16/32 all compile and run — the MR
           kernel no longer calls cgbn_bn2mont, so CGBN's unimplemented
           dlimbs_algs_multi (the old blocker for TPI=4 at these widths) is
           never instantiated.  TPI=4 trades fewer broadcast rounds for 2x the
           threads per candidate, so it wins only when the MR batch fills the
           SMs: measured 2026-09-29 — bench batch 40000 +20% (768-bit) / +25%
           (1024-bit) / +14% (1280-bit) / +6% (2048-bit), batch 2048 -26%/-27%
           /-4.5%/-9% (latency regime); the fused mining chain gains +8.6%
           (shift507) / +8.8% (shift720, the fleet cover); the jump2 hunt walker
           gains +4.7% windows (shift998/AL=20, K=1024) but is a WASH at
           shift1784/AL=32 (-2.2%, within spread).  DEF_TPI is the per-width
           default: 4 for AL=12/16/20 (measured production geometries), 8 for
           AL>=24 until each is A/B'd.  GPU_FERMAT_TPI (4/8/16/32) overrides. */
        #define CGBN_DISP_WIDE(AL_VAL, DEF_TPI) \
            case AL_VAL: { \
                int tpi = (tpi_override >= 4) ? tpi_override : DEF_TPI; \
                switch (tpi) { \
                    case 4:  CGBN_LAUNCH(AL_VAL,  4); break; \
                    case 16: CGBN_LAUNCH(AL_VAL, 16); break; \
                    case 32: CGBN_LAUNCH(AL_VAL, 32); break; \
                    default: CGBN_LAUNCH(AL_VAL,  8); break; \
                } \
            }
        switch (al) {
            #if NL >= 2
            case 2:  CGBN_LAUNCH( 2, 4);  break;   /* 128-bit  */
            #endif
            #if NL >= 4
            case 4:  CGBN_LAUNCH( 4, 8);  break;   /* 256-bit  */
            #endif
            #if NL >= 5
            case 5:  CGBN_LAUNCH( 5, 2);  break;   /* 320-bit, unpadded */
            #endif
            #if NL >= 6
            case 6: {  /* 384-bit: default TPI=4 (LIMBS=3); TPI=8 (LIMBS=2) via env.
                          A/B for the "limbs per lane" trend (see TPI<8 project notes). */
                if (tpi_override == 8) CGBN_LAUNCH( 6, 8); else CGBN_LAUNCH( 6, 4);
            } break;
            #endif
            #if NL >= 8
            case 8: {  /* 512-bit: default TPI=8 (LIMBS=2); TPI=4 (LIMBS=4) via env */
                if (tpi_override == 4) CGBN_LAUNCH( 8, 4); else CGBN_LAUNCH( 8, 8);
            } break;
            #endif
            #if NL >= 10
            case 10: CGBN_LAUNCH(10, 4);  break;   /* 640-bit, unpadded */
            #endif
            #if NL >= 12
            CGBN_DISP_WIDE(12, 4)                    /* 768-bit  (default TPI=4) */
            #endif
            #if NL >= 16
            CGBN_DISP_WIDE(16, 4)                    /* 1024-bit (default TPI=4) */
            #endif
            #if NL >= 20
            CGBN_DISP_WIDE(20, 4)                    /* 1280-bit (default TPI=4) */
            #endif
            /* AL=24/28 (1536/1792-bit): NO CGBN case -- see the long note in
               cgbn_supports_al(): the AoS CGBN kernel is wrong at exactly these
               two widths, so they take the scalar path below.  This switch and
               that capability list must stay consistent. */
            #if NL >= 32
            CGBN_DISP_WIDE(32, 8)                    /* 2048-bit */
            #endif
            /* 2560/3072/4096-bit (2026-12-01, prime-gap-list audit): fixed
               TPI=8 rather than CGBN_DISP_WIDE, so only one instantiation
               per width is compiled.  GPU_FERMAT_TPI does not apply here. */
            #if NL >= 40
            case 40: CGBN_LAUNCH(40, 8); break;      /* 2560-bit */
            #endif
            #if NL >= 48
            case 48: CGBN_LAUNCH(48, 8); break;      /* 3072-bit */
            #endif
            #if NL >= 64
            case 64: CGBN_LAUNCH(64, 8); break;      /* 4096-bit */
            #endif
            #if NL >= 96
            case 96:  CGBN_LAUNCH(96, 8); break;     /* 6144-bit */
            #endif
            #if NL >= 128
            case 128: CGBN_LAUNCH(128, 8); break;    /* 8192-bit */
            #endif
            /* All other AL: scalar fermat_kernel_t */
            default: break;
        }
        #undef CGBN_DISP_WIDE
        #undef CGBN_LAUNCH
        }   /* end if (!gpu_fermat_no_cgbn()) */
    }
#endif

    /* Make the scalar fallback visible.  A binary built without
       WITH_CGBN_FERMAT runs every width here at ~6.5x lower hunt throughput
       (measured 2026-10-30, RTX 3070, AL=12: 1060 vs 8141 win/s) with no other
       symptom, so say so once on stderr. */
    {
        static int scalar_logged = 0;
        if (!__atomic_exchange_n(&scalar_logged, 1, __ATOMIC_RELAXED)) {
#if defined(CGBN_FERMAT_AVAILABLE)
            fprintf(stderr, "GPU Fermat: scalar kernel active (AL=%d, %d-bit; "
                    "no CGBN case for this width%s)\n", al, al * 64,
                    gpu_fermat_no_cgbn() ? " or GPU_FERMAT_NO_CGBN set" : "");
#else
            fprintf(stderr, "GPU Fermat: WARNING scalar kernel active (AL=%d, "
                    "%d-bit): binary built WITHOUT WITH_CGBN_FERMAT=1, MR runs "
                    "several times slower; rebuild with "
                    "make WITH_CUDA=1 WITH_CGBN_FERMAT=1\n", al, al * 64);
#endif
        }
    }

#define FERMAT_DISPATCH(W) \
    do { \
        int block = use_soa_layout \
            ? fermat_block_size_for_kernel<W, true>() \
            : fermat_block_size_for_kernel<W, false>(); \
        int grid  = (int)((count + (uint32_t)block - 1u) / (uint32_t)block); \
        if (use_soa_layout) \
            fermat_kernel_soa_t<W><<<grid, block, 0, stream>>>(d_cands_soa, d_results, count); \
        else \
            fermat_kernel_t<W><<<grid, block, 0, stream>>>(d_cands, d_results, count); \
    } while (0); \
    return cudaPeekAtLastError()

/* IMPORTANT: stride == active_limbs.  Every AL value from 1 to NL must have
   an exact dispatch entry so the kernel reads exactly AL limbs per candidate.
   A gap (e.g. al=4 dispatching to template<5>) would read past the end of
   each candidate's data into the next candidate's first limb, corrupting the
   modulus and producing incorrect Fermat results. */
#if NL >= 1
    if (al <= 1)  { FERMAT_DISPATCH(1);  }
#endif
#if NL >= 2
    if (al <= 2)  { FERMAT_DISPATCH(2);  }
#endif
#if NL >= 3
    if (al <= 3)  { FERMAT_DISPATCH(3);  }
#endif
#if NL >= 4
    if (al <= 4)  { FERMAT_DISPATCH(4);  }
#endif
#if NL >= 5
    if (al <= 5)  { FERMAT_DISPATCH(5);  }
#endif
#if NL >= 6
    if (al <= 6)  { FERMAT_DISPATCH(6);  }
#endif
#if NL >= 7
    if (al <= 7)  { FERMAT_DISPATCH(7);  }
#endif
#if NL >= 8
    if (al <= 8)  { FERMAT_DISPATCH(8);  }
#endif
#if NL >= 9
    if (al <= 9)  { FERMAT_DISPATCH(9);  }
#endif
#if NL >= 10
    if (al <= 10) { FERMAT_DISPATCH(10); }
#endif
#if NL >= 11
    if (al <= 11) { FERMAT_DISPATCH(11); }
#endif
#if NL >= 12
    if (al <= 12) { FERMAT_DISPATCH(12); }
#endif
#if NL >= 13
    if (al <= 13) { FERMAT_DISPATCH(13); }
#endif
#if NL >= 14
    if (al <= 14) { FERMAT_DISPATCH(14); }
#endif
#if NL >= 15
    if (al <= 15) { FERMAT_DISPATCH(15); }
#endif
#if NL >= 16
    if (al <= 16) { FERMAT_DISPATCH(16); }
#endif
#if NL >= 17
    if (al <= 17) { FERMAT_DISPATCH(17); }
#endif
#if NL >= 18
    if (al <= 18) { FERMAT_DISPATCH(18); }
#endif
#if NL >= 19
    if (al <= 19) { FERMAT_DISPATCH(19); }
#endif
#if NL >= 20
    if (al <= 20) { FERMAT_DISPATCH(20); }
#endif
#if NL >= 21
    if (al <= 21) { FERMAT_DISPATCH(21); }
#endif
#if NL >= 22
    if (al <= 22) { FERMAT_DISPATCH(22); }
#endif
#if NL >= 23
    if (al <= 23) { FERMAT_DISPATCH(23); }
#endif
#if NL >= 24
    if (al <= 24) { FERMAT_DISPATCH(24); }
#endif
#if NL >= 25
    if (al <= 25) { FERMAT_DISPATCH(25); }
#endif
#if NL >= 26
    if (al <= 26) { FERMAT_DISPATCH(26); }
#endif
#if NL >= 27
    if (al <= 27) { FERMAT_DISPATCH(27); }
#endif
#if NL >= 28
    if (al <= 28) { FERMAT_DISPATCH(28); }
#endif
#if NL >= 29
    if (al <= 29) { FERMAT_DISPATCH(29); }
#endif
#if NL >= 30
    if (al <= 30) { FERMAT_DISPATCH(30); }
#endif
#if NL >= 31
    if (al <= 31) { FERMAT_DISPATCH(31); }
#endif
#if NL >= 32
    if (al <= 32) { FERMAT_DISPATCH(32); }
#endif
    /* Fallback: compile-time maximum.  Reached only when NL exceeds the last
       entry above; the chain MUST cover every AL the scalar path can see,
       because the kernel reads exactly W limbs per candidate (stride ==
       active_limbs) and a mismatch silently corrupts the modulus.  Entries
       21..31 were missing until 2026-10-25, so any AL in 21..31 dispatched to
       W = NL and produced wrong verdicts on the scalar path. */
    FERMAT_DISPATCH(NL);

#undef FERMAT_DISPATCH
}

/* ═══════════════════════════════════════════════════════════════════
 *  Host API
 * ═══════════════════════════════════════════════════════════════════ */

struct gpu_fermat_ctx {
    int       device_id;
    size_t    max_batch;
    int       active_limbs;    /* arithmetic width (≤ NL); 0 = use NL  */
    int       limb_cap;        /* width the buffers were ALLOCATED for   */
    /* Double-buffered async pipeline: 2 slots for overlap */
    cudaStream_t stream[2];
    uint64_t *d_cands[2];      /* device candidate buffers  */
    uint64_t *d_cands_soa[2];  /* device SoA cands for scalar AL */
    uint8_t  *d_results[2];    /* device result buffers     */
    uint64_t *h_cands[2];      /* pinned host staging cands */
    uint64_t *h_cands_soa[2];  /* pinned host SoA scalar AL */
    uint8_t  *h_results[2];    /* pinned host staging res   */
    size_t    pending[2];      /* candidates in-flight per slot (0=idle) */
    char      dev_name[256];
    /* Per-slot mutexes avoid cross-slot contention while preserving safety. */
    pthread_mutex_t slot_mu[2];
    int       slot_mu_inited[2];

    /* Per-slot completion events and condition vars for slot reuse */
    cudaEvent_t event[2];
    int         event_inited[2];
    pthread_cond_t slot_cv[2];
    int         slot_cv_inited[2];

    /* Per-slot timing events for the GPU-accounted time metric (acc/wall).
       Unlike the completion events, timing is ENABLED here because
       cudaEventElapsedTime needs event timestamps.  Overhead is ~1 us per
       record, negligible at the MR batch rate, and the elapsed time is read
       back only once per batch in gpu_fermat_collect() (after the stream is
       already synchronized), so no extra device sync is introduced. */
    cudaEvent_t time_start[2];
    cudaEvent_t time_end[2];
    int         time_inited[2];
    /* Cumulative pure MR-kernel execution time, in microseconds.  This is
       the sum of cudaEventElapsedTime(start, end) over every batch, i.e.
       GPU-busy time excluding host launch/sync gaps. */
    uint64_t    accounted_us;

    /* Jump-scan walk buffers (GAP_HUNT jump mode, Kehrig-style chains) */
    uint64_t *d_jump_gaps;
    uint32_t *d_jump_counts;
    uint32_t *d_jump_counts_in;   /* per-window nc upload       */
    uint32_t *d_jump_cums_in;     /* per-window cum upload      */
    uint64_t *d_jump_thresh_in;   /* per-window gap thresholds  */
    uint32_t  jump_windows_cap;
    uint32_t  jump_gap_cap;

    /* Jump2 chunk-parallel gather buffers (host-orchestrated jump).
       The four per-window parameter vectors (lo, hi, src_cum, dst_cum) live
       in ONE contiguous device block fed from ONE pinned host block, so a
       chain round costs a single async upload on the context's own stream
       instead of four pageable copies on the legacy default stream (which
       implicitly serializes against every blocking stream in the process). */
    uint64_t *d_gather_buf;       /* contiguous round staging (AoS) */
    uint32_t *d_gather_params;    /* [lo | hi | src_cum | dst_cum], n each */
    uint32_t *h_gather_params;    /* pinned staging, same layout */
    uint32_t  gather_windows_cap;
    uint32_t  gather_chunk_cap;
    int       gather_limbs;
};

static __host__ __forceinline__ cudaError_t ensure_device(int device_id)
{
    int cur = -1;
    cudaError_t err = cudaGetDevice(&cur);
    if (err != cudaSuccess) return err;
    if (cur == device_id) return cudaSuccess;
    return cudaSetDevice(device_id);
}

int gpu_fermat_device_count(void)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

gpu_fermat_ctx *gpu_fermat_init(int device_id, size_t max_batch)
{
    return gpu_fermat_init_limbs(device_id, max_batch, NL);
}

gpu_fermat_ctx *gpu_fermat_init_limbs(int device_id, size_t max_batch,
                                      int limbs_in)
{
    gpu_fermat_ctx *ctx = (gpu_fermat_ctx *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    /* Allocate for the width THIS geometry needs, not for the compiled
       maximum.  The miner's CRT path runs shift 738 (994-bit candidates -> 16
       limbs) while GPU_NLIMBS is 32, so every staging buffer was twice the
       size it needed to be: 4 buffers x 2 slots x max_batch x limbs x 8 B
       = 655 MB per worker thread at max_batch=320,000, NL=32 versus 328 MB at
       16 limbs.  That is the whole reason a --threads 8 miner sits at ~5 GB
       (and ~10 GB as two dual-GPU processes) while the hunt, which uses ONE
       context in total, looks small.  The cap is recorded so set_limbs() can
       never widen past what was allocated. */
    int limbs = (limbs_in > 0 && limbs_in <= NL) ? limbs_in : NL;

    for (int s = 0; s < 2; s++) {
        if (pthread_mutex_init(&ctx->slot_mu[s], NULL) != 0) {
            for (int i = 0; i < s; i++) {
                pthread_mutex_destroy(&ctx->slot_mu[i]);
                ctx->slot_mu_inited[i] = 0;
            }
            free(ctx);
            return NULL;
        }
        ctx->slot_mu_inited[s] = 1;
    }

    cudaError_t err = ensure_device(device_id);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_fermat: cudaSetDevice(%d): %s\n",
                device_id, cudaGetErrorString(err));
        for (int s = 0; s < 2; s++) {
            if (ctx->slot_mu_inited[s]) {
                pthread_mutex_destroy(&ctx->slot_mu[s]);
                ctx->slot_mu_inited[s] = 0;
            }
        }
        free(ctx);
        return NULL;
    }

    /* Keep init compatible with older CUDA runtimes that may lack
       cudaGetDeviceProperties_v2 at link time. */
    (void)snprintf(ctx->dev_name, sizeof(ctx->dev_name), "cuda:%d", device_id);

    ctx->device_id = device_id;
    ctx->max_batch = max_batch;
    ctx->active_limbs = limbs;   /* default: full width; call set_limbs() to narrow */
    ctx->limb_cap = limbs;

    /* Allocate double-buffered device + pinned host memory */
    for (int s = 0; s < 2; s++) {
        err = cudaStreamCreate(&ctx->stream[s]);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_fermat: cudaStreamCreate[%d]: %s\n",
                    s, cudaGetErrorString(err));
            goto fail;
        }

        err = cudaMalloc(&ctx->d_cands[s], max_batch * (size_t)limbs * sizeof(uint64_t));
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_fermat: cudaMalloc cands[%d] (%zu B): %s\n",
                    s, max_batch * (size_t)limbs * 8, cudaGetErrorString(err));
            goto fail;
        }

        err = cudaMalloc(&ctx->d_results[s], max_batch);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_fermat: cudaMalloc results[%d]: %s\n",
                    s, cudaGetErrorString(err));
            goto fail;
        }

        err = cudaMallocHost(&ctx->h_cands[s], max_batch * (size_t)limbs * sizeof(uint64_t));
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_fermat: cudaMallocHost cands[%d]: %s\n",
                    s, cudaGetErrorString(err));
            goto fail;
        }

        err = cudaMallocHost(&ctx->h_results[s], max_batch);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_fermat: cudaMallocHost results[%d]: %s\n",
                    s, cudaGetErrorString(err));
            goto fail;
        }

        err = cudaMalloc(&ctx->d_cands_soa[s], max_batch * (size_t)limbs * sizeof(uint64_t));
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_fermat: cudaMalloc cands_soa[%d] (%zu B): %s\n",
                s, max_batch * (size_t)limbs * sizeof(uint64_t), cudaGetErrorString(err));
            goto fail;
        }

        err = cudaMallocHost(&ctx->h_cands_soa[s], max_batch * (size_t)limbs * sizeof(uint64_t));
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_fermat: cudaMallocHost cands_soa[%d]: %s\n",
                s, cudaGetErrorString(err));
            goto fail;
        }

        ctx->pending[s] = 0;
        ctx->event_inited[s] = 0;
        ctx->slot_cv_inited[s] = 0;
        ctx->time_inited[s] = 0;

        /* Create completion event (disable timing to reduce overhead) */
        err = cudaEventCreateWithFlags(&ctx->event[s], cudaEventDisableTiming);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_fermat: cudaEventCreate[%d]: %s\n",
                    s, cudaGetErrorString(err));
            goto fail;
        }
        ctx->event_inited[s] = 1;

        /* Timing events for the acc/wall metric (timing enabled). */
        err = cudaEventCreate(&ctx->time_start[s]);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_fermat: cudaEventCreate time_start[%d]: %s\n",
                    s, cudaGetErrorString(err));
            goto fail;
        }
        err = cudaEventCreate(&ctx->time_end[s]);
        if (err != cudaSuccess) {
            fprintf(stderr, "gpu_fermat: cudaEventCreate time_end[%d]: %s\n",
                    s, cudaGetErrorString(err));
            goto fail;
        }
        ctx->time_inited[s] = 1;

        if (pthread_cond_init(&ctx->slot_cv[s], NULL) != 0) {
            fprintf(stderr, "gpu_fermat: pthread_cond_init[%d] failed\n", s);
            goto fail;
        }
        ctx->slot_cv_inited[s] = 1;
    }

    return ctx;

fail:
    gpu_fermat_destroy(ctx);
    return NULL;
}

/* ═══════════════════════════════════════════════════════════════════
 *  Async double-buffered pipeline
 * ═══════════════════════════════════════════════════════════════════ */

static int gpu_fermat_submit_locked(gpu_fermat_ctx *ctx, int slot,
                                    const uint64_t *candidates,
                                    size_t count)
{
    cudaError_t err = ensure_device(ctx->device_id);
    if (err != cudaSuccess) return -1;

    int active_limbs = __atomic_load_n(&ctx->active_limbs, __ATOMIC_RELAXED);
    int cgbn_path = gpu_fermat_no_cgbn() ? 0 : cgbn_supports_al(active_limbs);
    int use_soa_scalar = !cgbn_path;
    int use_soa_cgbn = cgbn_path && gpu_fermat_cgbn_soa_enabled();
    int use_soa_layout = use_soa_scalar || use_soa_cgbn;

    if (use_soa_layout) {
        uint64_t *dst = ctx->h_cands_soa[slot];
        const uint64_t *src = candidates;
        int stride = active_limbs;
        for (size_t i = 0; i < count; i++) {
            size_t b = i * (size_t)stride;
            for (int limb = 0; limb < stride; limb++)
                dst[(size_t)limb * count + i] = src[b + (size_t)limb];
        }

        size_t soa_bytes = count * (size_t)stride * sizeof(uint64_t);
        err = cudaMemcpyAsync(ctx->d_cands_soa[slot], ctx->h_cands_soa[slot],
                              soa_bytes,
                              cudaMemcpyHostToDevice, ctx->stream[slot]);
        if (err != cudaSuccess) return -1;
    } else {
        int stride = active_limbs;
        size_t bytes = count * (size_t)stride * sizeof(uint64_t);

        memcpy(ctx->h_cands[slot], candidates, bytes);

        err = cudaMemcpyAsync(ctx->d_cands[slot], ctx->h_cands[slot],
                              bytes,
                              cudaMemcpyHostToDevice, ctx->stream[slot]);
        if (err != cudaSuccess) return -1;
    }

    if (ctx->time_inited[slot])
        cudaEventRecord(ctx->time_start[slot], ctx->stream[slot]);

    err = launch_fermat(active_limbs, ctx->stream[slot],
                        ctx->d_cands[slot], ctx->d_cands_soa[slot],
                        ctx->d_results[slot], (uint32_t)count,
                        use_soa_layout);
    if (err != cudaSuccess) return -1;

    if (ctx->time_inited[slot])
        cudaEventRecord(ctx->time_end[slot], ctx->stream[slot]);

    err = cudaMemcpyAsync(ctx->h_results[slot], ctx->d_results[slot],
                          count, cudaMemcpyDeviceToHost,
                          ctx->stream[slot]);
    if (err != cudaSuccess) return -1;

    err = cudaEventRecord(ctx->event[slot], ctx->stream[slot]);
    if (err != cudaSuccess) return -1;

    ctx->pending[slot] = count;
    return 0;
}

/* Real per-call candidate cap of a context (see header). */
size_t gpu_fermat_max_batch(const gpu_fermat_ctx *ctx)
{
    return ctx ? ctx->max_batch : 0;
}

/* Loud clamp.  The silent version of this line cost the GAP_HUNT wipe-out of
   2026-09-17: a stale gpu_adapter.o (built 2026-09-04, before
   GPU_ADAPTER_MAX_BATCH was raised 160000 -> 320000 in gpu_adapter.h) created
   the context with max_batch = 160000 while every freshly built caller
   verified its batch size against the 320000 macro.  Every submit was then
   truncated to its first 160000 candidates WITHOUT a word, the tail windows'
   MR results stayed zero, and their gaps vanished from the full-scan output.
   Callers that must not lose candidates must size batches from
   gpu_fermat_max_batch(ctx); this function only guarantees that if one ever
   overshoots, it is visible. */
static size_t gpu_fermat_clamp(gpu_fermat_ctx *ctx, size_t count)
{
    if (count <= ctx->max_batch)
        return count;
    static int warned = 0;
    if (!warned) {
        warned = 1;
        fprintf(stderr, "[gpu_fermat] WARNING: batch of %zu candidates "
                        "truncated to ctx max_batch=%zu -- %zu candidates NOT "
                        "tested (stale object / macro mismatch?)\n",
                count, ctx->max_batch, count - ctx->max_batch);
    }
    return ctx->max_batch;
}

/* Non-blocking variant: returns -1 immediately if the slot is still busy.
   See header for full contract. */
int gpu_fermat_submit_try(gpu_fermat_ctx *ctx, int slot,
                          const uint64_t *candidates, size_t count)
{
    if (!ctx || !candidates || count == 0) return -1;
    if (slot < 0 || slot > 1) return -1;
    count = gpu_fermat_clamp(ctx, count);

    pthread_mutex_lock(&ctx->slot_mu[slot]);
    if (ctx->pending[slot] != 0) {
        pthread_mutex_unlock(&ctx->slot_mu[slot]);
        return -1;  /* slot busy — return without blocking */
    }
    if (gpu_fermat_submit_locked(ctx, slot, candidates, count) < 0) {
        pthread_mutex_unlock(&ctx->slot_mu[slot]);
        return -1;
    }
    pthread_mutex_unlock(&ctx->slot_mu[slot]);
    return 0;
}

int gpu_fermat_submit(gpu_fermat_ctx *ctx, int slot,
                      const uint64_t *candidates, size_t count)
{
    if (!ctx || !candidates || count == 0) return -1;
    if (slot < 0 || slot > 1) return -1;
    count = gpu_fermat_clamp(ctx, count);

    pthread_mutex_lock(&ctx->slot_mu[slot]);
        /* Block until the slot is free — collect() broadcasts slot_cv
             when it drains a slot, so this wait is bounded by GPU
       kernel latency (~5-15 ms).  Never skips candidates. */
    while (ctx->pending[slot] != 0)
        pthread_cond_wait(&ctx->slot_cv[slot], &ctx->slot_mu[slot]);
    if (gpu_fermat_submit_locked(ctx, slot, candidates, count) < 0) {
        pthread_mutex_unlock(&ctx->slot_mu[slot]);
        return -1;
    }
    pthread_mutex_unlock(&ctx->slot_mu[slot]);
    return 0;
}

int gpu_fermat_collect(gpu_fermat_ctx *ctx, int slot,
                       uint8_t *results, size_t count)
{
    if (!ctx || !results) return -1;
    if (slot < 0 || slot > 1) return -1;

    pthread_mutex_lock(&ctx->slot_mu[slot]);
    if (ctx->pending[slot] == 0) {
        pthread_mutex_unlock(&ctx->slot_mu[slot]);
        return 0;
    }

    size_t n = ctx->pending[slot];
    if (count < n) n = count;

    cudaError_t err = ensure_device(ctx->device_id);
    if (err != cudaSuccess) {
        pthread_mutex_unlock(&ctx->slot_mu[slot]);
        return -1;
    }
    err = cudaEventSynchronize(ctx->event[slot]);
    if (err != cudaSuccess) {
        pthread_mutex_unlock(&ctx->slot_mu[slot]);
        return -1;
    }

    /* Accumulate GPU-accounted MR kernel time.  The stream is synchronized
       above, so both timing events are complete; cudaEventElapsedTime adds
       no extra device sync. */
    if (ctx->time_inited[slot]) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ctx->time_start[slot],
                                 ctx->time_end[slot]) == cudaSuccess &&
            ms > 0.0f) {
            uint64_t us = (uint64_t)(ms * 1000.0f + 0.5f);
            __atomic_fetch_add(&ctx->accounted_us, us, __ATOMIC_RELAXED);
        }
    }

    /* Results are already in pinned host buffer — copy to user */
    memcpy(results, ctx->h_results[slot], n);

    int primes = 0;
    for (size_t i = 0; i < n; i++)
        primes += results[i];

    ctx->pending[slot] = 0;
    /* Wake any thread blocked in gpu_fermat_submit waiting for this slot. */
    pthread_cond_broadcast(&ctx->slot_cv[slot]);
    pthread_mutex_unlock(&ctx->slot_mu[slot]);
    return primes;
}

/* Synchronous wrapper (backward compatible) */
int gpu_fermat_test_batch(gpu_fermat_ctx *ctx,
                          const uint64_t *candidates,
                          uint8_t *results,
                          size_t count)
{
    if (!ctx || !candidates || !results || count == 0) return 0;
    count = gpu_fermat_clamp(ctx, count);

    if (gpu_fermat_submit(ctx, 0, candidates, count) < 0)
        return -1;
    return gpu_fermat_collect(ctx, 0, results, count);
}

/* Fused-pipeline Stage 2: launch the MR kernel directly on a device-resident
   candidate buffer (AoS, active_limbs stride), skipping the H→D copy.  The
   kernel reads from d_candidates in place; only the results D→H copy remains.
   Force the AoS layout regardless of the SoA env override: the fused-pipeline
   producer (gpu_sieve_extract_pack) always writes AoS. */
int gpu_fermat_submit_device(gpu_fermat_ctx *ctx, int slot,
                             const uint64_t *d_candidates, size_t count)
{
    if (!ctx || !d_candidates || count == 0) return -1;
    if (slot < 0 || slot > 1) return -1;
    count = gpu_fermat_clamp(ctx, count);

    pthread_mutex_lock(&ctx->slot_mu[slot]);
    while (ctx->pending[slot] != 0)
        pthread_cond_wait(&ctx->slot_cv[slot], &ctx->slot_mu[slot]);

    cudaError_t err = ensure_device(ctx->device_id);
    if (err != cudaSuccess) {
        pthread_mutex_unlock(&ctx->slot_mu[slot]);
        return -1;
    }

    int active_limbs = __atomic_load_n(&ctx->active_limbs, __ATOMIC_RELAXED);

    /* Bounded diagnostics (GHDBG_SUBMIT=1): print the first large device
       submit so the caller's staging limits can be checked against the real
       count and max_batch.  One line per process, never a stream. */
    if (count > 100000 && getenv("GHDBG_SUBMIT")) {
        static int ghdbg_once = 0;
        if (!ghdbg_once) {
            ghdbg_once = 1;
            fprintf(stderr, "[GHDBG] submit_device count=%zu max_batch=%zu "
                            "limbs=%d\n", count, ctx->max_batch, active_limbs);
        }
    }

    /* AoS only: d_candidates is the AoS buffer from gpu_sieve_extract_pack. */
    if (ctx->time_inited[slot])
        cudaEventRecord(ctx->time_start[slot], ctx->stream[slot]);

    err = launch_fermat(active_limbs, ctx->stream[slot],
                        d_candidates, NULL,
                        ctx->d_results[slot], (uint32_t)count,
                        0 /* AoS layout */);
    if (err != cudaSuccess) {
        pthread_mutex_unlock(&ctx->slot_mu[slot]);
        return -1;
    }

    if (ctx->time_inited[slot])
        cudaEventRecord(ctx->time_end[slot], ctx->stream[slot]);

    err = cudaMemcpyAsync(ctx->h_results[slot], ctx->d_results[slot],
                          count, cudaMemcpyDeviceToHost,
                          ctx->stream[slot]);
    if (err != cudaSuccess) {
        pthread_mutex_unlock(&ctx->slot_mu[slot]);
        return -1;
    }

    err = cudaEventRecord(ctx->event[slot], ctx->stream[slot]);
    if (err != cudaSuccess) {
        pthread_mutex_unlock(&ctx->slot_mu[slot]);
        return -1;
    }

    ctx->pending[slot] = count;
    pthread_mutex_unlock(&ctx->slot_mu[slot]);
    return 0;
}

/* Synchronous device-pointer variant (Stage 2 verification + simple callers). */
int gpu_fermat_test_device(gpu_fermat_ctx *ctx,
                           const uint64_t *d_candidates,
                           uint8_t *results,
                           size_t count)
{
    if (!ctx || !d_candidates || !results || count == 0) return 0;
    count = gpu_fermat_clamp(ctx, count);

    if (gpu_fermat_submit_device(ctx, 0, d_candidates, count) < 0)
        return -1;
    return gpu_fermat_collect(ctx, 0, results, count);
}

const char *gpu_fermat_device_name(gpu_fermat_ctx *ctx)
{
    return ctx ? ctx->dev_name : "";
}

void gpu_fermat_set_limbs(gpu_fermat_ctx *ctx, int limbs)
{
    if (!ctx) return;
    int cap = ctx->limb_cap > 0 ? ctx->limb_cap : NL;
    if (limbs < 1)  limbs = cap;
    if (limbs > cap) limbs = cap;   /* never past what was allocated */
    __atomic_store_n(&ctx->active_limbs, limbs, __ATOMIC_RELAXED);
}

int gpu_fermat_get_limbs(gpu_fermat_ctx *ctx)
{
    if (!ctx) return NL;
    int al = __atomic_load_n(&ctx->active_limbs, __ATOMIC_RELAXED);
    return (al >= 1 && al <= NL) ? al : NL;
}

/* Cumulative GPU-accounted MR kernel time in microseconds (acc/wall metric).
   Returns 0 if the context is NULL.  Monotonic over the context lifetime. */
uint64_t gpu_fermat_accounted_us(gpu_fermat_ctx *ctx)
{
    if (!ctx) return 0;
    return __atomic_load_n(&ctx->accounted_us, __ATOMIC_RELAXED);
}

int gpu_fermat_limbs_for_bits(uint32_t bits)
{
    if (bits >= (uint32_t)NL * 64U) return NL;
    int limbs = (int)((bits + 63U) / 64U);
    if (limbs < 1) limbs = 1;
#if defined(CGBN_FERMAT_AVAILABLE)
    const char *narrow_env = getenv("GPU_FERMAT_NARROW_WIDTHS");
    int narrow = !(narrow_env && narrow_env[0] == '0') &&
                 !gpu_fermat_no_cgbn() &&
                 gpu_fermat_mr_kernel() != GPU_MR_KERNEL_CIOS;    /* AL=5/TPI=2 and AL=10/TPI=4 are unpadded. Other TPIs at these
       widths would change CGBN's Montgomery radix and are not valid here. */
    if (limbs <= 6) {
        if (limbs <= 2) limbs = 2;
        else if (limbs <= 4) limbs = 4;
        else if (limbs <= 5 && narrow) limbs = 5;
        else limbs = 6;
    } else if (limbs <= 8) {
        limbs = 8;
    } else if (limbs <= 10 && narrow) {
        limbs = 10;
    } else if (limbs <= 12) {
        limbs = 12;
    } else if (limbs <= 16) {
        limbs = 16;
    } else if (limbs <= 20) {
        limbs = 20;
    } else if (limbs <= 24) {
        limbs = 24;
    } else if (limbs <= 28) {
        limbs = 28;
    } else if (limbs <= 32) {
        limbs = 32;
    } else {
        /* Wider than any instantiated CGBN case: round UP to a multiple of
           four so the value is never truncated below the true width, then let
           the NL clamp below apply (callers guard 256+shift <= NL*64). */
        limbs = ((limbs + 3) / 4) * 4;
    }
    if (limbs > NL) limbs = NL;
#else
    /* Round odd widths up to even so they land on CGBN's fast path; a width
       of exactly NL must not be rounded up past the compiled maximum. */
    if ((limbs & 1) != 0 && limbs < NL) limbs++;
    if (limbs > NL) limbs = NL;
#endif
    return limbs;
}

int gpu_fermat_cgbn_supports_limbs(int limbs)
{
    return cgbn_supports_al(limbs);
}

const char *gpu_fermat_kernel_label(int limbs)
{
    if (limbs < 1 || limbs > NL) return "";
    if (sos_supports_al(limbs) && gpu_fermat_sos_selected()) {
        static char sos_buf[128];
        snprintf(sos_buf, sizeof(sos_buf),
                 "SOS-EJ 32-bit (%d-bit, 40 x 32-bit limbs, 1 thread/cand; "
                 "batch>7360 or (4416,5888] else CGBN)", limbs * 64);
        return sos_buf;
    }
    if (gpu_fermat_mr_kernel() == GPU_MR_KERNEL_CIOS && cios_supports_al(limbs)) {
        static char cios_buf[96];
        snprintf(cios_buf, sizeof(cios_buf),
                 "CIOS 32-bit (%d-bit, %d x 32-bit limbs, 1 thread/cand)",
                 limbs * 64, limbs * 2);
        return cios_buf;
    }
    if (!gpu_fermat_no_cgbn() && cgbn_supports_al(limbs)) {
        /* Report the TPI the launcher will actually pick for this width:
           per-width default (4 at AL=12/16/20, else the auto rule) with the
           GPU_FERMAT_TPI override on top.  Keep in sync with the
           CGBN_DISP_WIDE call sites in launch_fermat. */
        int def = (limbs == 12 || limbs == 16 || limbs == 20) ? 4 : ((limbs % 4) == 0 ? 8 : 4);
        int ov  = gpu_fermat_tpi_override();
        int tpi = (ov >= 4) ? ov : def;
        switch (limbs) {
        case 2:  return "CGBN (128-bit, TPI=4)";
        case 4:  return "CGBN (256-bit, TPI=8)";
        case 5:  return "CGBN (320-bit, TPI=2)";
        case 6:  return (ov == 8) ? "CGBN (384-bit, TPI=8)" : "CGBN (384-bit, TPI=4)";
        case 8:  return (ov == 4) ? "CGBN (512-bit, TPI=4)" : "CGBN (512-bit, TPI=8)";
        case 10: return "CGBN (640-bit, TPI=4)";
        default: {
            static char buf[64];
            snprintf(buf, sizeof(buf), "CGBN (%d-bit, TPI=%d)", limbs * 64, tpi);
            return buf;
        }
        }
    }
    static char scalar_buf[64];
    snprintf(scalar_buf, sizeof(scalar_buf), "scalar (%d-bit)", limbs * 64);
    return scalar_buf;
}

/* ═══════════════════════════════════════════════════════════════════
 *  Jump-scan walk API (GAP_HUNT jump mode)
 * ═══════════════════════════════════════════════════════════════════ */

/* Allocate the jump-scan device buffers (once per context). */
/* ── Jump2 chunk-parallel gather (host-orchestrated backward search) ───────
   Copies per-window candidate slices [lo,hi) from the packed AoS buffer into
   a contiguous round staging buffer so each round's MR batch is one tight
   submit.  One thread block per window, linear element-wise copy.

   params packs the four per-window vectors: lo at [0], hi at [n_windows],
   src_cum at [2*n_windows], dst_cum at [3*n_windows]. */
__global__ static void gather_ranges_kernel_t(const uint64_t * __restrict__ src,
                                              uint64_t * __restrict__ dst,
                                              const uint32_t * __restrict__ params,
                                              uint32_t n_windows,
                                              uint32_t active_limbs)
{
    uint32_t w = blockIdx.x;
    if (w >= n_windows) return;
    uint32_t lo = params[w];
    uint32_t hi = params[n_windows + w];
    uint32_t n = hi - lo;
    if (n == 0) return;
    uint64_t sbase =
        (uint64_t)(params[2 * (size_t)n_windows + w] + lo) *
        (uint64_t)active_limbs;
    uint64_t dbase =
        (uint64_t)params[3 * (size_t)n_windows + w] * (uint64_t)active_limbs;
    uint64_t total = (uint64_t)n * (uint64_t)active_limbs;
    for (uint64_t t = threadIdx.x; t < total; t += blockDim.x)
        dst[dbase + t] = src[sbase + t];
}

int gpu_fermat_gather_alloc(gpu_fermat_ctx *ctx, uint32_t n_windows,
                            uint32_t chunk_cap, int active_limbs)
{
    if (!ctx || n_windows == 0 || chunk_cap == 0 || active_limbs <= 0)
        return -1;
    if (ctx->d_gather_buf && ctx->gather_windows_cap >= n_windows &&
        ctx->gather_chunk_cap >= chunk_cap &&
        ctx->gather_limbs == active_limbs)
        return 0;   /* already sized */

    cudaError_t err = ensure_device(ctx->device_id);
    if (err != cudaSuccess)
        return -1;

    if (ctx->d_gather_buf)      cudaFree(ctx->d_gather_buf);
    if (ctx->d_gather_params)   cudaFree(ctx->d_gather_params);
    if (ctx->h_gather_params)   cudaFreeHost(ctx->h_gather_params);
    ctx->d_gather_buf = NULL;
    ctx->d_gather_params = NULL;
    ctx->h_gather_params = NULL;
    ctx->gather_windows_cap = 0;
    ctx->gather_chunk_cap = 0;
    ctx->gather_limbs = 0;

    size_t cap = (size_t)n_windows * chunk_cap * (size_t)active_limbs;
    if (cudaMalloc(&ctx->d_gather_buf,
                   cap * sizeof(uint64_t)) != cudaSuccess)
        return -1;
    /* One contiguous parameter block + its pinned twin.  Pinned staging is
       what makes the per-round upload asynchronous: a pageable source would
       force a synchronizing staging copy inside the driver. */
    size_t pbytes = 4 * (size_t)n_windows * sizeof(uint32_t);
    if (cudaMalloc(&ctx->d_gather_params, pbytes) != cudaSuccess)
        return -1;
    if (cudaHostAlloc(&ctx->h_gather_params, pbytes,
                      cudaHostAllocDefault) != cudaSuccess)
        return -1;

    ctx->gather_windows_cap = n_windows;
    ctx->gather_chunk_cap = chunk_cap;
    ctx->gather_limbs = active_limbs;
    return 0;
}

/* Gather one round's per-window slices into the contiguous staging buffer.
   h_dst_cum[i] is the host-computed destination prefix (sum of round sizes
   for windows < i); the round total is returned in *total_out.

   ASYNCHRONOUS on the caller's slot stream: the upload and the staging kernel
   are enqueued on ctx->stream[slot], the same stream that the subsequent
   gpu_fermat_submit_device() launches the MR kernel on, so plain stream order
   is what makes d_gather_buf complete before it is read.  There is
   deliberately NO cudaDeviceSynchronize() here (and nothing on the legacy
   default stream): that barrier is device-wide, so with N workers it stalled
   every other worker's in-flight mark/extract/MR kernels once per chain
   round.  *total_out is derived from the host parameter vectors, so it is
   valid without any device synchronization. */
int gpu_fermat_gather_run(gpu_fermat_ctx *ctx, int slot,
                          const uint64_t *d_src,
                          const uint32_t *h_src_cum,
                          const uint32_t *h_lo, const uint32_t *h_hi,
                          const uint32_t *h_dst_cum,
                          uint32_t n_windows, int active_limbs,
                          uint32_t *total_out)
{
    if (!ctx || !d_src || !h_src_cum || !h_lo || !h_hi || !h_dst_cum ||
        !total_out || n_windows == 0)
        return -1;
    if (slot < 0 || slot > 1)
        return -1;
    if (!ctx->d_gather_buf || !ctx->d_gather_params ||
        !ctx->h_gather_params || ctx->gather_windows_cap < n_windows)
        return -1;

    cudaError_t err = ensure_device(ctx->device_id);
    if (err != cudaSuccess)
        return -1;

    /* Pack the four vectors into the pinned block with plain host memcpys
       (no CUDA call), then upload them with ONE async copy.  Reusing the
       staging block is safe: the caller's previous round ended in
       gpu_fermat_collect(), which synchronizes this stream, so no earlier
       upload can still be pending. */
    size_t vec = (size_t)n_windows * sizeof(uint32_t);
    uint32_t *hp = ctx->h_gather_params;
    memcpy(hp, h_lo, vec);
    memcpy(hp + n_windows, h_hi, vec);
    memcpy(hp + 2 * (size_t)n_windows, h_src_cum, vec);
    memcpy(hp + 3 * (size_t)n_windows, h_dst_cum, vec);

    err = cudaMemcpyAsync(ctx->d_gather_params, hp, 4 * vec,
                          cudaMemcpyHostToDevice, ctx->stream[slot]);
    if (err != cudaSuccess) return -1;

    gather_ranges_kernel_t<<<(unsigned)n_windows, 256, 0,
                             ctx->stream[slot]>>>(
        d_src, ctx->d_gather_buf, ctx->d_gather_params,
        (uint32_t)n_windows, (uint32_t)active_limbs);
    err = cudaGetLastError();
    if (err != cudaSuccess) return -1;

    *total_out = h_dst_cum[n_windows - 1] +
                 (h_hi[n_windows - 1] - h_lo[n_windows - 1]);
    return 0;
}

uint64_t *gpu_fermat_gather_buffer(gpu_fermat_ctx *ctx)
{
    return ctx ? ctx->d_gather_buf : NULL;
}

int gpu_fermat_jump_alloc(gpu_fermat_ctx *ctx, uint32_t n_windows,
                          uint32_t max_gaps_per_window)
{
    if (!ctx || n_windows == 0 || max_gaps_per_window == 0)
        return -1;
    if (ctx->d_jump_gaps &&
        ctx->jump_windows_cap >= n_windows &&
        ctx->jump_gap_cap == max_gaps_per_window)
        return 0;   /* already sized */

    cudaError_t err = ensure_device(ctx->device_id);
    if (err != cudaSuccess)
        return -1;

    if (ctx->d_jump_gaps)       cudaFree(ctx->d_jump_gaps);
    if (ctx->d_jump_counts)     cudaFree(ctx->d_jump_counts);
    if (ctx->d_jump_counts_in)  cudaFree(ctx->d_jump_counts_in);
    if (ctx->d_jump_cums_in)    cudaFree(ctx->d_jump_cums_in);
    if (ctx->d_jump_thresh_in)  cudaFree(ctx->d_jump_thresh_in);
    ctx->d_jump_gaps = NULL;
    ctx->d_jump_counts = NULL;
    ctx->d_jump_counts_in = NULL;
    ctx->d_jump_cums_in = NULL;
    ctx->d_jump_thresh_in = NULL;
    ctx->jump_windows_cap = 0;
    ctx->jump_gap_cap = 0;

    if (cudaMalloc(&ctx->d_jump_gaps,
                   (size_t)n_windows * max_gaps_per_window *
                       sizeof(uint64_t)) != cudaSuccess)
        return -1;
    if (cudaMalloc(&ctx->d_jump_counts,
                   (size_t)n_windows * sizeof(uint32_t)) != cudaSuccess)
        return -1;
    if (cudaMalloc(&ctx->d_jump_counts_in,
                   (size_t)n_windows * sizeof(uint32_t)) != cudaSuccess)
        return -1;
    if (cudaMalloc(&ctx->d_jump_cums_in,
                   (size_t)n_windows * sizeof(uint32_t)) != cudaSuccess)
        return -1;
    if (cudaMalloc(&ctx->d_jump_thresh_in,
                   (size_t)n_windows * sizeof(uint64_t)) != cudaSuccess)
        return -1;

    ctx->jump_windows_cap = n_windows;
    ctx->jump_gap_cap = max_gaps_per_window;
    return 0;
}

/* Synchronous jump-scan over n_windows windows.  Uploads the per-window
   counts/cums/thresholds, runs one thread block per window, and downloads
   the packed (start_off<<32 | end_off) gap pairs + per-window counts.
   Returns 0 on success, -1 on error (or fail-closed overflow sentinel:
   out_counts[i] == max_gaps_per_window + 1). */
int gpu_fermat_jump_scan(gpu_fermat_ctx *ctx,
                         const uint64_t *d_cands,
                         const uint64_t *d_offsets,
                         const uint32_t *h_counts,
                         const uint32_t *h_cums,
                         const uint64_t *h_thresholds,
                         int active_limbs,
                         uint32_t n_windows,
                         uint64_t *h_gaps,
                         uint32_t *h_counts_out)
{
    if (!ctx || !d_cands || !d_offsets || !h_counts || !h_cums ||
        !h_thresholds || !h_gaps || !h_counts_out || n_windows == 0)
        return -1;
    if (!ctx->d_jump_gaps || ctx->jump_windows_cap < n_windows)
        return -1;
    const uint32_t cap = ctx->jump_gap_cap;
    if (cap == 0)
        return -1;

    cudaError_t err = ensure_device(ctx->device_id);
    if (err != cudaSuccess)
        return -1;

    err = cudaMemcpy(ctx->d_jump_counts_in, h_counts,
                     (size_t)n_windows * sizeof(uint32_t),
                     cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return -1;
    err = cudaMemcpy(ctx->d_jump_cums_in, h_cums,
                     (size_t)n_windows * sizeof(uint32_t),
                     cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return -1;
    err = cudaMemcpy(ctx->d_jump_thresh_in, h_thresholds,
                     (size_t)n_windows * sizeof(uint64_t),
                     cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return -1;

    if (cudaMemsetAsync(ctx->d_jump_counts, 0,
                        (size_t)n_windows * sizeof(uint32_t),
                        ctx->stream[0]) != cudaSuccess)
        return -1;

#if defined(CGBN_FERMAT_AVAILABLE)
    /* Same (BITS, TPI) instantiation set as launch_fermat's CGBN switch. */
    #define JUMP_LAUNCH(AL_VAL, TPI_VAL) \
        do { \
            cgbn_jump_scan_kernel_t<(AL_VAL)*64u, (TPI_VAL)> \
                <<<(unsigned int)n_windows, (unsigned int)(TPI_VAL), 0, \
                   ctx->stream[0]>>>( \
                    d_cands, d_offsets, \
                    ctx->d_jump_counts_in, ctx->d_jump_cums_in, \
                    ctx->d_jump_thresh_in, (uint32_t)active_limbs, cap, \
                    ctx->d_jump_gaps, ctx->d_jump_counts); \
            err = cudaGetLastError(); \
        } while (0)

    switch (active_limbs) {
        #if NL >= 2
        case 2:  JUMP_LAUNCH( 2, 4);  break;
        #endif
        #if NL >= 4
        case 4:  JUMP_LAUNCH( 4, 8);  break;
        #endif
        #if NL >= 5
        case 5:  JUMP_LAUNCH( 5, 2);  break;
        #endif
        #if NL >= 6
        case 6:  JUMP_LAUNCH( 6, 4);  break;
        #endif
        #if NL >= 8
        case 8:  JUMP_LAUNCH( 8, 8);  break;
        #endif
        #if NL >= 10
        case 10: JUMP_LAUNCH(10, 4);  break;
        #endif
        #if NL >= 12
        case 12: JUMP_LAUNCH(12, 8);  break;
        #endif
        #if NL >= 16
        case 16: JUMP_LAUNCH(16, 8);  break;
        #endif
        #if NL >= 20
        case 20: JUMP_LAUNCH(20, 8);  break;
        #endif
        default:
            return -1;
    }
    #undef JUMP_LAUNCH
    if (err != cudaSuccess)
        return -1;
#else
    (void)active_limbs;
    return -1;
#endif

    err = cudaStreamSynchronize(ctx->stream[0]);
    if (err != cudaSuccess)
        return -1;
    err = cudaMemcpy(h_counts_out, ctx->d_jump_counts,
                     (size_t)n_windows * sizeof(uint32_t),
                     cudaMemcpyDeviceToHost);
    if (err != cudaSuccess)
        return -1;
    for (uint32_t w = 0; w < n_windows; w++) {
        if (h_counts_out[w] > cap)
            return -1;   /* overflow sentinel: fail-closed */
    }
    err = cudaMemcpy(h_gaps, ctx->d_jump_gaps,
                     (size_t)n_windows * cap * sizeof(uint64_t),
                     cudaMemcpyDeviceToHost);
    if (err != cudaSuccess)
        return -1;
    return 0;
}

void gpu_fermat_destroy(gpu_fermat_ctx *ctx)
{
    if (!ctx) return;

    for (int s = 0; s < 2; s++) {
        if (ctx->slot_mu_inited[s]) pthread_mutex_lock(&ctx->slot_mu[s]);
    }
    ensure_device(ctx->device_id);
    for (int s = 0; s < 2; s++) {
        if (ctx->pending[s] && ctx->stream[s])
            cudaStreamSynchronize(ctx->stream[s]);
        if (ctx->d_cands[s])   cudaFree(ctx->d_cands[s]);
        if (ctx->d_cands_soa[s]) cudaFree(ctx->d_cands_soa[s]);
        if (ctx->d_results[s]) cudaFree(ctx->d_results[s]);
        if (ctx->h_cands[s])   cudaFreeHost(ctx->h_cands[s]);
        if (ctx->h_cands_soa[s]) cudaFreeHost(ctx->h_cands_soa[s]);
        if (ctx->h_results[s]) cudaFreeHost(ctx->h_results[s]);
        if (ctx->stream[s])    cudaStreamDestroy(ctx->stream[s]);
    }
    for (int s = 0; s < 2; s++) {
        if (ctx->slot_mu_inited[s]) {
            pthread_mutex_unlock(&ctx->slot_mu[s]);
            if (ctx->slot_cv_inited[s]) pthread_cond_destroy(&ctx->slot_cv[s]);
            if (ctx->event_inited[s]) cudaEventDestroy(ctx->event[s]);
            if (ctx->time_inited[s]) {
                cudaEventDestroy(ctx->time_start[s]);
                cudaEventDestroy(ctx->time_end[s]);
            }
            pthread_mutex_destroy(&ctx->slot_mu[s]);
        }
    }
    if (ctx->d_jump_gaps)       cudaFree(ctx->d_jump_gaps);
    if (ctx->d_jump_counts)     cudaFree(ctx->d_jump_counts);
    if (ctx->d_jump_counts_in)  cudaFree(ctx->d_jump_counts_in);
    if (ctx->d_jump_cums_in)    cudaFree(ctx->d_jump_cums_in);
    if (ctx->d_jump_thresh_in)  cudaFree(ctx->d_jump_thresh_in);
    if (ctx->d_gather_buf)      cudaFree(ctx->d_gather_buf);
    if (ctx->d_gather_params)   cudaFree(ctx->d_gather_params);
    if (ctx->h_gather_params)   cudaFreeHost(ctx->h_gather_params);
    free(ctx);
}
