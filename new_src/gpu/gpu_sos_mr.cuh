/* gpu_sos_mr.cuh — SOS Montgomery primality kernel for the miner's widest
 * active width (40 x 32-bit limbs = 1280 bits, i.e. AL=20, shifts 769-1024).
 *
 * Why a third MR kernel next to CGBN and CIOS:
 *   - CGBN spreads ONE candidate over TPI=4 lanes.  At the fused-mine geometry
 *     (one flight = up to 8 windows x ~1000 survivors = ~8000 candidates per
 *     submit) that is 32k threads, and its measured rate there is 2.27 us/test
 *     at 1280 bits.
 *   - CIOS (one thread/candidate, 32-bit limbs) needs 40 limbs at this width
 *     and does not fit the register budget: measured 255 regs + 576 B stack,
 *     which is why cios_supports_al() stops at AL=16.
 *   - SOS (separated operand scanning, the generator in tools/gen-sos.py) keeps
 *     the accumulator in registers at 40 limbs (168 regs) and squares with the
 *     upper triangle only -- 820 products instead of 1600.  At the fused-mine
 *     geometry it measures 2.11 us/test, 1.08x faster than CGBN.
 *
 * Test semantics: Euler-Jacobi base 2, i.e. 2^((n-1)/2) mod n must equal the
 * Jacobi symbol (2|n): +1 for n = +-1 (mod 8), -1 for n = +-3 (mod 8).  It costs
 * exactly what Fermat base 2 costs and is STRICTLY STRONGER (a passing
 * Euler-Jacobi liar is also a Fermat liar, never the reverse), so the set of
 * candidates that reach the BPSW confirmation can only shrink.  The reason it
 * is not a base-2 Miller-Rabin: MR keeps Mont(1) live through the whole ladder,
 * which at 40 limbs costs 40 more live registers and pushed this kernel from
 * 464 B to 816 B of stack (measured) before the Euler-Jacobi form replaced it.
 *
 * Generated arithmetic: new_src/gpu/sos40_generated.cuh, produced by
 *   python3 tools/gen-sos.py new_src/gpu/sos40_generated.cuh 40
 * Do not hand-edit that file.  Verify after any regeneration with
 *   make WITH_CUDA=1 WITH_CGBN_FERMAT=1 bin/test_gpu_fermat
 * which checks this path against GMP on random, prime and adversarial inputs.
 */
#pragma once

#include <stdint.h>
#include "sos40_generated.cuh"

namespace gp_sos {

/* Blocks per SM to ask ptxas for at 40 limbs: 3 keeps 12 warps resident at 168
   registers.  Capping lower is worse (the 172 word P/Q accumulator spills), so
   this mirrors the value Stella measured for the same core. */
#ifndef GP_SOS_BLOCKS
#define GP_SOS_BLOCKS 3
#endif
#ifndef GP_SOS_TPB
#define GP_SOS_TPB 128
#endif

constexpr int LIMBS = 40;

__device__ __forceinline__ uint32_t bit_length(const uint32_t *a)
{
    for (int i = LIMBS - 1; i >= 0; --i)
        if (a[i] != 0) return (uint32_t)(i * 32 + (32 - __clz(a[i])));
    return 0;
}

__device__ __forceinline__ int compare(const uint32_t *a, const uint32_t *b)
{
    for (int i = LIMBS - 1; i >= 0; --i) {
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
    }
    return 0;
}

/* -n^-1 mod 2^32 by Newton inversion of the low limb */
__device__ __forceinline__ uint32_t inverse_odd(uint32_t x)
{
    uint32_t inv = x;
    inv *= 2u - x * inv;
    inv *= 2u - x * inv;
    inv *= 2u - x * inv;
    inv *= 2u - x * inv;
    inv *= 2u - x * inv;
    return inv;
}

/* x = 2x mod n, keeping x below n */
__device__ __forceinline__ void double_mod(uint32_t *x, const uint32_t *n)
{
    uint32_t carry = 0;
    #pragma unroll
    for (int i = 0; i < LIMBS; ++i) {
        const uint32_t top = x[i] >> 31;
        x[i] = (x[i] << 1) | carry;
        carry = top;
    }
    if (carry != 0 || compare(x, n) >= 0) {
        uint32_t borrow = 0;
        #pragma unroll
        for (int i = 0; i < LIMBS; ++i) {
            const uint64_t s = (uint64_t)x[i] - n[i] - borrow;
            x[i] = (uint32_t)s;
            borrow = (uint32_t)((s >> 63) & 1u);
        }
    }
}

/* one conditional subtraction: x < 2n in, canonical out */
__device__ __forceinline__ void canonicalize(uint32_t *x, const uint32_t *n)
{
    if (compare(x, n) >= 0) {
        uint32_t borrow = 0;
        #pragma unroll
        for (int i = 0; i < LIMBS; ++i) {
            const uint64_t s = (uint64_t)x[i] - n[i] - borrow;
            x[i] = (uint32_t)s;
            borrow = (uint32_t)((s >> 63) & 1u);
        }
    }
}

/* Euler-Jacobi base 2: 1 = probable prime, 0 = composite.
   n must be odd and at least 3 bits. */
__device__ __forceinline__ int test(const uint32_t *cand)
{
    uint32_t n[LIMBS], y[LIMBS];
    #pragma unroll
    for (int i = 0; i < LIMBS; ++i) n[i] = cand[i];
    if ((n[0] & 1u) == 0) return 0;
    const uint32_t bits = bit_length(n);
    if (bits < 3) return 0;
    const uint32_t np0 = 0u - inverse_odd(n[0]);

    /* R mod n = 2^(32*LIMBS) mod n: start at 2^(bits-1), which is below n, and double the rest */
    {
        const uint32_t hop = bits - 1u, words = hop >> 5, bit = hop & 31u;
        #pragma unroll
        for (int i = 0; i < LIMBS; ++i) y[i] = 0;
        y[words] = 1u << bit;
    }
    for (uint32_t i = 0; i < 32u * (uint32_t)LIMBS - (bits - 1u); ++i)
        double_mod(y, n);

    /* Binary ladder over the exponent (n-1)/2, whose bit `at` is bit `at+1` of n.
       Multiplying by the base 2 in Montgomery space is a doubling, so the digit is
       applied as one branchless left shift instead of a Montgomery multiply.

       The unreduced shift is only bounded while 2y < n*R, i.e. while the candidate
       has at least 2 bits of headroom below 2^(32*LIMBS); a candidate within two
       bits of R (shift 1024 in a 1280-bit stride) applies the digit as an exact
       modular doubling instead.  Both variants live in ONE loop on purpose: the
       generated square is ~700 inline-PTX instructions and emitting the loop twice
       doubled this file's compile time for a branch that is predictable per run. */
    const int shift_ok = (32u * (uint32_t)LIMBS - bits) >= 2u;
    for (int at = (int)bits - 2; at >= 0; --at) {
        sos40_square(y, y, n, np0);
        const uint32_t b = (uint32_t)at + 1u;
        const uint32_t digit = (n[b >> 5] >> (b & 31u)) & 1u;
        if (shift_ok) sos40_shift(y, digit);
        else if (digit != 0u) double_mod(y, n);
    }
    if (shift_ok) canonicalize(y, n);

    /* out of the Montgomery domain, then the Euler-Jacobi comparison */
    sos40_normal(y, y, n, np0);
    const uint32_t mod8 = n[0] & 7u;
    if (mod8 == 1u || mod8 == 7u) {
        for (int i = 0; i < LIMBS; ++i)
            if (y[i] != (i == 0 ? 1u : 0u)) return 0;
        return 1;
    }
    /* y must be n - 1: y + 1 == n with no carry out of the top word */
    uint32_t carry = 1u;
    for (int i = 0; i < LIMBS; ++i) {
        const uint32_t sum = y[i] + carry;
        carry = (carry != 0u && sum == 0u) ? 1u : 0u;
        if (sum != n[i]) return 0;
    }
    return carry == 0u ? 1 : 0;
}

/* The 20 uint64 limbs of a candidate are the 40 uint32 limbs in little-endian
   order, so the buffer is reinterpreted rather than converted. */
__global__ void __launch_bounds__(GP_SOS_TPB, GP_SOS_BLOCKS)
sos_fermat_kernel_aos(const uint64_t * __restrict__ cands,
                      uint8_t * __restrict__ results,
                      uint32_t count)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const uint64_t *src = cands + (size_t)idx * (LIMBS / 2);
    results[idx] = (uint8_t)test(reinterpret_cast<const uint32_t *>(src));
}

/* SoA: cands_soa[(limb * count) + idx], limb is a uint64 limb index; the two
   32-bit halves land in the same little-endian order, so the pair is copied
   into a local 40-word candidate once. */
__global__ void __launch_bounds__(GP_SOS_TPB, GP_SOS_BLOCKS)
sos_fermat_kernel_soa(const uint64_t * __restrict__ cands_soa,
                      uint8_t * __restrict__ results,
                      uint32_t count)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    uint32_t n[LIMBS];
    #pragma unroll
    for (int w = 0; w < LIMBS / 2; ++w) {
        const uint64_t v = __ldg(&cands_soa[(size_t)w * (size_t)count + idx]);
        n[2 * w] = (uint32_t)v;
        n[2 * w + 1] = (uint32_t)(v >> 32);
    }
    results[idx] = (uint8_t)test(n);
}

}  // namespace gp_sos

/* Launch helper, called by the extern "C" wrapper in gpu_sos_mr.cu */
static inline cudaError_t gp_sos_launch_impl(const uint64_t *d_cands,
                                               const uint64_t *d_cands_soa,
                                               uint8_t *d_results,
                                               uint32_t count,
                                               int use_soa_layout,
                                               cudaStream_t stream)
{
    const int tpb = GP_SOS_TPB;
    const int grid = (int)((count + (uint32_t)tpb - 1u) / (uint32_t)tpb);
    if (use_soa_layout)
        gp_sos::sos_fermat_kernel_soa<<<grid, tpb, 0, stream>>>(
            d_cands_soa, d_results, count);
    else
        gp_sos::sos_fermat_kernel_aos<<<grid, tpb, 0, stream>>>(
            d_cands, d_results, count);
    return cudaPeekAtLastError();
}
