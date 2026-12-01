/* Direct cross-check of the CIOS Montgomery layer against GMP. */
#include "mont.cuh"
#include "gv.h"

#include <gmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include <cuda_runtime.h>

template <int N32>
__global__ void double_test_kernel(uint32_t *a, const uint32_t *n, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t x[N32], mod[N32];
    for (int j = 0; j < N32; j++) {
        x[j] = a[(size_t)i * N32 + j];
        mod[j] = n[(size_t)i * N32 + j];
    }
    mont_double<N32>(x, mod);
    for (int j = 0; j < N32; j++)
        a[(size_t)i * N32 + j] = x[j];
}

template <int N32>
static int run_double_case(int count)
{
    size_t words = (size_t)count * N32;
    size_t bytes = words * sizeof(uint32_t);
    std::vector<uint32_t> a(words), n(words), expected(words);
    gmp_randstate_t rng;
    gmp_randinit_mt(rng);
    gmp_randseed_ui(rng, 7501 + N32);
    mpz_t A, N, E;
    mpz_inits(A, N, E, NULL);
    for (int i = 0; i < count; i++) {
        int bits = ((i / 4) & 1) ? N32 * 32 : N32 * 16;
        mpz_urandomb(N, rng, bits);
        mpz_setbit(N, bits - 1);
        mpz_setbit(N, 0);
        switch (i % 4) {
        case 0: mpz_set_ui(A, 0); break;
        case 1: mpz_sub_ui(A, N, 1); break;
        case 2: mpz_fdiv_q_2exp(A, N, 1); break;
        default: mpz_urandomm(A, rng, N); break;
        }
        mpz_mul_2exp(E, A, 1);
        mpz_mod(E, E, N);
        size_t used;
        mpz_export(a.data() + (size_t)i * N32, &used, -1, 4, 0, 0, A);
        mpz_export(n.data() + (size_t)i * N32, &used, -1, 4, 0, 0, N);
        mpz_export(expected.data() + (size_t)i * N32, &used, -1, 4, 0, 0, E);
    }
    mpz_clears(A, N, E, NULL);
    gmp_randclear(rng);

    uint32_t *d_a = NULL, *d_n = NULL;
    cudaError_t err = cudaMalloc(&d_a, bytes);
    if (err == cudaSuccess) err = cudaMalloc(&d_n, bytes);
    if (err == cudaSuccess) err = cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_n, n.data(), bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        double_test_kernel<N32><<<(count + 255) / 256, 256>>>(d_a, d_n, count);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaMemcpy(a.data(), d_a, bytes, cudaMemcpyDeviceToHost);
    if (d_a) cudaFree(d_a);
    if (d_n) cudaFree(d_n);
    if (err != cudaSuccess) {
        fprintf(stderr, "DOUBLE N32=%d CUDA error: %s\n", N32, cudaGetErrorString(err));
        return 1;
    }
    int bad = 0;
    for (int i = 0; i < count; i++) {
        if (memcmp(a.data() + (size_t)i * N32,
                   expected.data() + (size_t)i * N32,
                   N32 * sizeof(uint32_t)) != 0) bad++;
    }
    printf("DOUBLE N32=%d: %d cases, %d mismatches\n", N32, count, bad);
    return bad != 0;
}

template <int N32>
__global__ void mont_test_kernel(const uint32_t *__restrict__ g_a,
                                 const uint32_t *__restrict__ g_b,
                                 const uint32_t *__restrict__ g_n,
                                 const uint32_t *__restrict__ g_np0,
                                 uint32_t *__restrict__ g_r, int count, int limbs)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count)
        return;
    uint32_t a[N32], b[N32], n[N32], r[N32];
#pragma unroll 4
    for (int i = 0; i < N32; i++) {
        a[i] = g_a[(size_t)t * N32 + i];
        b[i] = g_b[(size_t)t * N32 + i];
        n[i] = g_n[(size_t)t * N32 + i];
        r[i] = 0;
    }
    mont_mul<N32>(r, a, b, n, g_np0[t], limbs);
#pragma unroll 4
    for (int i = 0; i < N32; i++)
        g_r[(size_t)t * N32 + i] = r[i];
}

template <int N32>
static int run_case(int count, int seed, int limbs = N32)
{
    uint32_t *a = (uint32_t *)calloc((size_t)count * N32, 4);
    uint32_t *b = (uint32_t *)calloc((size_t)count * N32, 4);
    uint32_t *n = (uint32_t *)calloc((size_t)count * N32, 4);
    uint32_t *np0 = (uint32_t *)malloc((size_t)count * 4);
    uint32_t *r = (uint32_t *)malloc((size_t)count * N32 * 4);
    if (!a || !b || !n || !np0 || !r) {
        fprintf(stderr, "MONT N32=%d: allocation failed\n", N32);
        free(a); free(b); free(n); free(np0); free(r);
        return 1;
    }

    mpz_t A, B, N, T, R, RINV, MOD, EXPECT, GOT;
    mpz_init(A);
    mpz_init(B);
    mpz_init(N);
    mpz_init(T);
    mpz_init(R);
    mpz_init(RINV);
    mpz_init(MOD);
    mpz_init(EXPECT);
    mpz_init(GOT);
    mpz_setbit(MOD, 32);
    gmp_randstate_t rng;
    gmp_randinit_mt(rng);
    gmp_randseed_ui(rng, (unsigned long)seed);

    int bad = 0;
    mpz_setbit(R, 32 * limbs);
    for (int i = 0; i < count; i++) {
        int bits = 32 * limbs - 1;
        /* random odd modulus with the top bit set */
        mpz_urandomb(N, rng, bits);
        mpz_setbit(N, bits);
        mpz_setbit(N, 0);
        /* random a, b < N */
        mpz_urandomm(A, rng, N);
        mpz_urandomm(B, rng, N);
        if (i == 0) mpz_set_ui(A, 0);
        if (i == 1) mpz_sub_ui(B, N, 1);
        if (i == 2) {
            mpz_urandomb(B, rng, bits - 1);
            mpz_setbit(B, bits - 2);
            mpz_setbit(B, 0);
            mpz_set_ui(A, 3);
            mpz_mul_ui(N, B, 3);
        }

        /* expected: A*B*R^-1 mod N with R = 2^(32*N32) */
        mpz_invert(RINV, R, N);
        mpz_mul(EXPECT, A, B);
        mpz_mul(EXPECT, EXPECT, RINV);
        mpz_mod(EXPECT, EXPECT, N);

        /* np0 = -N^-1 mod 2^32 */
        mpz_set_ui(T, mpz_get_ui(N));
        mpz_invert(T, T, MOD);
        np0[i] = (uint32_t)(0 - mpz_get_ui(T));

        size_t cnt;
        mpz_export(a + (size_t)i * N32, &cnt, -1, 4, 0, 0, A);
        mpz_export(b + (size_t)i * N32, &cnt, -1, 4, 0, 0, B);
        mpz_export(n + (size_t)i * N32, &cnt, -1, 4, 0, 0, N);
    }

    uint32_t *d_a = NULL, *d_b = NULL, *d_n = NULL, *d_np0 = NULL, *d_r = NULL;
    size_t bytes = (size_t)count * N32 * 4;
    cudaError_t err = cudaMalloc(&d_a, bytes);
    if (err == cudaSuccess) err = cudaMalloc(&d_b, bytes);
    if (err == cudaSuccess) err = cudaMalloc(&d_n, bytes);
    if (err == cudaSuccess) err = cudaMalloc(&d_np0, (size_t)count * 4);
    if (err == cudaSuccess) err = cudaMalloc(&d_r, bytes);
    if (err == cudaSuccess) err = cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_n, n, bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_np0, np0, (size_t)count * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        mont_test_kernel<N32><<<(count + 255) / 256, 256>>>(d_a, d_b, d_n, d_np0,
                                                           d_r, count, limbs);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaMemcpy(r, d_r, bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "MONT N32=%d CUDA error: %s\n", N32, cudaGetErrorString(err));
        bad = 1;
    }

    for (int i = 0; err == cudaSuccess && i < count && bad < 3; i++) {
        /* rebuild A, B, N from the host copies and recompute the
         * expectation (EXPECT above held only the last iteration) */
        mpz_import(A, N32, -1, 4, 0, 0, a + (size_t)i * N32);
        mpz_import(B, N32, -1, 4, 0, 0, b + (size_t)i * N32);
        mpz_import(N, N32, -1, 4, 0, 0, n + (size_t)i * N32);
        mpz_invert(RINV, R, N);
        mpz_mul(EXPECT, A, B);
        mpz_mul(EXPECT, EXPECT, RINV);
        mpz_mod(EXPECT, EXPECT, N);
        mpz_import(GOT, N32, -1, 4, 0, 0, r + (size_t)i * N32);
        if (mpz_cmp(GOT, EXPECT) != 0) {
            bad++;
            gmp_printf("MONT MISMATCH N32=%d i=%d\n  A=%Zx\n  B=%Zx\n  N=%Zx\n  got=%Zx\n  exp=%Zx\n",
                       N32, i, A, B, N, GOT, EXPECT);
        }
    }
    printf("N32=%d active=%d: %d cases, %d mismatches\n", N32, limbs, count, bad);

    gmp_randclear(rng);
    mpz_clear(A);
    mpz_clear(B);
    mpz_clear(N);
    mpz_clear(T);
    mpz_clear(R);
    mpz_clear(RINV);
    mpz_clear(MOD);
    mpz_clear(EXPECT);
    mpz_clear(GOT);
    free(a);
    free(b);
    free(n);
    free(np0);
    free(r);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_n);
    cudaFree(d_np0);
    cudaFree(d_r);
    return bad;
}

int main(void)
{
    int bad = 0;
    bad += run_double_case<16>(256);
    bad += run_double_case<32>(256);
    bad += run_double_case<64>(256);
    bad += run_double_case<128>(256);
    bad += run_double_case<256>(256);
    bad += run_double_case<512>(256);
    bad += run_double_case<1024>(256);
    bad += run_case<16>(2000, 1);
    bad += run_case<32>(2000, 2);
    bad += run_case<64>(2000, 3);
    bad += run_case<128>(1000, 4);
    bad += run_case<256>(500, 5);
    bad += run_case<512>(100, 6);
    bad += run_case<1024>(50, 7);
    bad += run_case<256>(100, 8, 129);
    bad += run_case<512>(50, 9, 257);
    bad += run_case<1024>(25, 10, 513);
    bad += run_case<256>(50, 11, 255);
    bad += run_case<512>(25, 12, 511);
    bad += run_case<1024>(10, 13, 1023);
    printf(bad ? "MONT TEST: %d FAILURES\n" : "MONT TEST: all passed\n", bad);
    return bad != 0;
}
