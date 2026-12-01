/*
 * GpuVerify - CIOS Montgomery arithmetic on 32-bit limbs.
 * Fresh implementation of HAC algorithm 14.36; cross-checked against GMP
 * by tests/test_mont (thousands of random cases at several sizes).
 */
#pragma once

#include <stdint.h>

/*
 * r = a * b * 2^(-32*limbs) mod n, n odd, np0 = -n^(-1) mod 2^32.
 * Arrays have capacity N32; only the first limbs are used. a, b must be
 * < n. r may alias a or b. The result is fully reduced (< n).
 */
template <int N32>
__device__ __forceinline__ void mont_mul(uint32_t *r, const uint32_t *a,
                                         const uint32_t *b, const uint32_t *n,
                                         uint32_t np0, int limbs = N32)
{
    uint32_t t[N32 + 2];
#pragma unroll 4
    for (int i = 0; i < limbs + 2; i++)
        t[i] = 0;

    /* OUTER loop stays rolled ON PURPOSE: fully unrolling the N32^2 nest
     * segfaults nvcc 12.4 (cicc) at large limb counts. */
#pragma unroll 1
    for (int i = 0; i < limbs; i++) {
        uint32_t ai = a[i];
        uint64_t carry = 0;
#pragma unroll 4
        for (int j = 0; j < limbs; j++) {
            uint64_t cur = (uint64_t)t[j] + (uint64_t)ai * (uint64_t)b[j] + carry;
            t[j] = (uint32_t)cur;
            carry = cur >> 32;
        }
        uint64_t cur = (uint64_t)t[limbs] + carry;
        t[limbs] = (uint32_t)cur;
        carry = cur >> 32;
        t[limbs + 1] = (uint32_t)((uint64_t)t[limbs + 1] + carry);

        uint32_t q = t[0] * np0; /* t[0] * (-n^-1) makes t+ q*n divisible by 2^32 */

        uint64_t cur2 = 0;
#pragma unroll 4
        for (int j = 0; j < limbs; j++) {
            uint64_t c = (uint64_t)t[j] + (uint64_t)q * (uint64_t)n[j] + cur2;
            t[j] = (uint32_t)c;
            cur2 = c >> 32;
        }
        cur2 = (uint64_t)t[limbs] + cur2;
        t[limbs] = (uint32_t)cur2;
        cur2 >>= 32;
        cur2 = (uint64_t)t[limbs + 1] + cur2;
        t[limbs + 1] = (uint32_t)cur2;

        /* shift right by one limb */
#pragma unroll 4
        for (int j = 0; j <= limbs; j++)
            t[j] = t[j + 1];
        t[limbs + 1] = 0;
    }

    /* conditional subtraction: t < 2n here, so at most two subtractions */
#pragma unroll 1
    for (int rep = 0; rep < 2; rep++) {
        bool ge = (t[limbs] | t[limbs + 1]) != 0;
        if (!ge) {
            ge = true;
#pragma unroll 1
            for (int j = limbs - 1; j >= 0; j--) {
                if (t[j] != n[j]) {
                    ge = t[j] > n[j];
                    break;
                }
            }
        }
        if (!ge)
            break;
        uint64_t borrow = 0;
#pragma unroll 4
        for (int j = 0; j < limbs; j++) {
            uint64_t sub = (uint64_t)n[j] + borrow;
            uint64_t v = (uint64_t)t[j];
            t[j] = (uint32_t)(v - sub);
            borrow = (v < sub) ? 1 : 0;
        }
        uint64_t v = (uint64_t)t[limbs] | ((uint64_t)t[limbs + 1] << 32);
        v -= borrow;
        t[limbs] = (uint32_t)v;
        t[limbs + 1] = (uint32_t)(v >> 32);
    }

#pragma unroll 4
    for (int j = 0; j < limbs; j++)
        r[j] = t[j];
}

template <int N32>
__device__ __forceinline__ void mont_sqr(uint32_t *r, const uint32_t *a,
                                         const uint32_t *n, uint32_t np0,
                                         int limbs = N32)
{
    mont_mul<N32>(r, a, a, n, np0, limbs);
}

/* In Montgomery form, multiplying by 2 is ordinary modular doubling. */
template <int N32>
__device__ __forceinline__ void mont_double(uint32_t *a, const uint32_t *n,
                                            int limbs = N32)
{
    uint32_t carry = 0;
    for (int i = 0; i < limbs; i++) {
        uint32_t next = a[i] >> 31;
        a[i] = (a[i] << 1) | carry;
        carry = next;
    }

    bool ge = carry != 0;
    if (!ge) {
        for (int i = limbs - 1; i >= 0; i--) {
            if (a[i] != n[i]) {
                ge = a[i] > n[i];
                break;
            }
            if (i == 0) ge = true;
        }
    }
    if (ge) {
        uint64_t borrow = 0;
        for (int i = 0; i < limbs; i++) {
            uint64_t sub = (uint64_t)n[i] + borrow;
            uint64_t value = a[i];
            a[i] = (uint32_t)(value - sub);
            borrow = value < sub;
        }
    }
}

template <int N32>
__device__ __forceinline__ bool limb_eq(const uint32_t *a, const uint32_t *b,
                                        int limbs = N32)
{
    uint32_t x = 0;
#pragma unroll 4
    for (int i = 0; i < limbs; i++)
        x |= a[i] ^ b[i];
    return x == 0;
}
