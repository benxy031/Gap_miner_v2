/* Compare GPU strong base-2 PRP decisions with an independent GMP reference. */
#include "host.h"

#include <stdio.h>

static int check_size(int bits)
{
    enum { COUNT = 4 };
    mpz_t nums[COUNT];
    gmp_randstate_t rng;
    gmp_randinit_mt(rng);
    gmp_randseed_ui(rng, (unsigned long)bits);
    for (int i = 0; i < COUNT; i++) {
        mpz_init(nums[i]);
        mpz_urandomb(nums[i], rng, bits);
        mpz_setbit(nums[i], bits - 1);
        mpz_setbit(nums[i], 0);
    }
    /* Mersenne primes exercise GPU passers as well as random composites. */
    if (bits == 1279 || bits == 2203 || bits == 4253 || bits == 8191) {
        mpz_set_ui(nums[0], 0);
        mpz_setbit(nums[0], bits);
        mpz_sub_ui(nums[0], nums[0], 1);
    }
    uint8_t pass[COUNT];
    int bad = 0;
    if (gv_gpu_prp_batch(nums, COUNT, pass) != 0) {
        fprintf(stderr, "PRP %d-bit GPU batch failed\n", bits);
        bad = 1;
    } else {
        for (int i = 0; i < COUNT; i++) {
            int expected = gv_ref_strong_prp2(nums[i]);
            if (pass[i] != expected) {
                fprintf(stderr, "PRP %d-bit case %d: GPU=%u GMP=%d\n",
                        bits, i, pass[i], expected);
                bad = 1;
            }
        }
    }
    for (int i = 0; i < COUNT; i++) mpz_clear(nums[i]);
    gmp_randclear(rng);
    printf("PRP %d-bit: %s\n", bits, bad ? "FAIL" : "PASS");
    return bad;
}

int main(void)
{
    int bad = 0;
    bad |= check_size(1279);
    bad |= check_size(2203);
    bad |= check_size(4097);
    bad |= check_size(4253);
    bad |= check_size(8191);
    bad |= check_size(8192);
    bad |= check_size(8193);
    return bad;
}
