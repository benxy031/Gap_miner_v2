/*
 * Copyright (C) 2026  GapMiner V2 contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CRT submission test: verify that gapcoin_gbt_work_build_submission_bytes
 * correctly serializes an arbitrary-length (>64-bit) nAdd and that the nAdd
 * bytes round-trip through the assembled block hex.
 */

#include "../new_src/gapcoin_work.h"
#include "../new_src/gapcoin_rpc.h"
#include "../new_src/worker_gpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Decode a hex char pair. */
static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static size_t decode_hex_bytes(const char *hex, uint8_t *out, size_t cap) {
    size_t n = 0;
    for (size_t i = 0; hex[i] && hex[i + 1] && n < cap; i += 2) {
        int hi = hexval(hex[i]);
        int lo = hexval(hex[i + 1]);
        if (hi < 0 || lo < 0) break;
        out[n++] = (uint8_t)((hi << 4) | lo);
    }
    return n;
}

static int test_nadd_bounds(const uint8_t nadd[90]) {
    struct gap_queue_entry entry;
    mpz_t value;
    int failures = 0;
    memset(&entry, 0, sizeof(entry));
    mpz_init(value);
    entry.shift = 720;

    if (!worker_gap_set_nadd(&entry, value) ||
        entry.nadd_len != 1 || entry.nadd_bytes[0] != 0) {
        printf("FAIL: zero nAdd encoding\n");
        failures++;
    }

    mpz_import(value, 90, -1, 1, 0, 0, nadd);
    if (!worker_gap_set_nadd(&entry, value) || entry.nadd_len != 90 ||
        memcmp(entry.nadd_bytes, nadd, 90) != 0) {
        printf("FAIL: 90-byte nAdd encoding\n");
        failures++;
    }

    mpz_set_ui(value, 0);
    mpz_setbit(value, 720);
    mpz_sub_ui(value, value, 1);
    if (!worker_gap_set_nadd(&entry, value) || entry.nadd_len != 90 ||
        entry.nadd_bytes[89] != 0xff) {
        printf("FAIL: nAdd just below 2^shift\n");
        failures++;
    }
    mpz_add_ui(value, value, 1);
    if (worker_gap_set_nadd(&entry, value)) {
        printf("FAIL: nAdd equal to 2^shift accepted\n");
        failures++;
    }
    mpz_set_si(value, -1);
    if (worker_gap_set_nadd(&entry, value)) {
        printf("FAIL: negative nAdd accepted\n");
        failures++;
    }

    entry.shift = 2048;
    mpz_set_ui(value, 0);
    mpz_setbit(value, 2048);
    mpz_sub_ui(value, value, 1);
    if (!worker_gap_set_nadd(&entry, value) ||
        entry.nadd_len != GAP_NADD_MAX_BYTES ||
        entry.nadd_bytes[GAP_NADD_MAX_BYTES - 1] != 0xff) {
        printf("FAIL: maximum-width nAdd encoding\n");
        failures++;
    }
    entry.shift = 2049;
    mpz_add_ui(value, value, 1);
    entry.q48_difficulty = UINT64_C(0x5a5a5a5a5a5a5a5a);
    if (worker_gap_set_nadd(&entry, value) ||
        entry.nadd_len != GAP_NADD_MAX_BYTES ||
        entry.q48_difficulty != UINT64_C(0x5a5a5a5a5a5a5a5a)) {
        printf("FAIL: oversized nAdd accepted or entry overwritten\n");
        failures++;
    }
    entry.shift = 13;
    mpz_set_ui(value, 1);
    if (worker_gap_set_nadd(&entry, value)) {
        printf("FAIL: invalid shift accepted\n");
        failures++;
    }

    mpz_clear(value);
    if (!failures)
        printf("PASS: nAdd sign, range, encoding, and capacity boundaries\n");
    return failures;
}

static int block_contains(const uint8_t *hay, size_t hay_len,
                          const uint8_t *needle, size_t needle_len) {
    if (needle_len == 0 || hay_len < needle_len) return 0;
    for (size_t i = 0; i + needle_len <= hay_len; i++) {
        if (memcmp(hay + i, needle, needle_len) == 0) return 1;
    }
    return 0;
}

/* Helper: return the offset of the tx-count CompactSize in a serialized
   block (after header_prefix 80 + nonce 4 + shift 2 + nAdd CompactSize+nAdd). */
static size_t block_tx_count_offset(const uint8_t *block, size_t block_len) {
    size_t pos = 86;
    if (pos >= block_len) return 0;
    size_t nadd_len = 0;
    if (block[pos] < 0xfd) {
        nadd_len = block[pos];
        pos += 1;
    } else if (block[pos] == 0xfd) {
        if (pos + 3 > block_len) return 0;
        nadd_len = (size_t)block[pos + 1] | ((size_t)block[pos + 2] << 8);
        pos += 3;
    } else if (block[pos] == 0xfe) {
        if (pos + 5 > block_len) return 0;
        nadd_len = (size_t)block[pos + 1] | ((size_t)block[pos + 2] << 8) |
                   ((size_t)block[pos + 3] << 16) |
                   ((size_t)block[pos + 4] << 24);
        pos += 5;
    } else {
        if (pos + 9 > block_len) return 0;
        nadd_len = 0;
        for (int i = 0; i < 8; i++)
            nadd_len |= (size_t)block[pos + 1 + i] << (8 * i);
        pos += 9;
    }
    if (nadd_len > block_len - pos) return 0;
    pos += nadd_len;
    return pos <= block_len ? pos : 0;
}

/* ---- Witness template regression (2026-12-24) ---------------------------
   A mempool taproot transaction made the miner hash raw tx data (the wtxid)
   into the block merkle root and omit the BIP141 witness commitment, so
   submitblock rejected the block with bad-txnmrklroot. The expected values
   below come from an independent Python oracle for this synthetic template
   (legacy tx + witness tx); the txids are what a node reports for them. */
static int test_witness_template(void) {
    int failures = 0;
    static char prevhash[] =
        "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
    static char tx_legacy[] =
        "0100000001111111111111111111111111111111111111111111111111111111"
        "1111111111000000000151ffffffff01e803000000000000015100000000";
    static char tx_witness[] =
        "020000000001012222222222222222222222222222222222222222222222"
        "2222222222222222220100000000ffffffff01d007000000000000225120"
        "333333333333333333333333333333333333333333333333333333333333"
        "333301204444444444444444444444444444444444444444444444444444"
        "44444444444400000000";
    static char txid_legacy[] =
        "08a2581964e3cf993e4bc919b3437bb364e6a13b7f6d1a0d4cc3f95d2f2c7736";
    static char txid_witness[] =
        "b7b160fb24576a83dc01b50a9d1f8e8a1895e468af790940e4eb09a39fa6b191";
    static char commitment_hex[] =
        "6a24aa21a9edae29a5d33ac07a6fe9c5a8d218dd70a5ec26a9eaa7ab847cd6efe9651c5b77b1";
    static const uint8_t expected_merkle[32] = {
        0x10, 0x29, 0x3a, 0x4d, 0x5f, 0xe7, 0xed, 0x3d,
        0xdb, 0xbb, 0x4a, 0xac, 0x84, 0xfb, 0x2f, 0xce,
        0xbf, 0x2d, 0xf9, 0xda, 0xc2, 0x12, 0x73, 0x08,
        0x8b, 0x48, 0xf8, 0xc7, 0xd8, 0x88, 0xd7, 0x83,
    };
    static const uint8_t expected_merkle_legacy[32] = {
        0x81, 0x6d, 0xd1, 0x99, 0xf1, 0x74, 0x73, 0xed,
        0xd3, 0x38, 0xe3, 0x2b, 0x95, 0xae, 0xfb, 0x63,
        0x8d, 0xff, 0xdf, 0x05, 0xa9, 0xc8, 0x99, 0x08,
        0x02, 0xba, 0x4b, 0xe8, 0x6c, 0x77, 0x16, 0xd6,
    };

    struct block_template tmpl;
    memset(&tmpl, 0, sizeof(tmpl));
    char *hashes[2] = {txid_legacy, txid_witness};
    char *datas[2] = {tx_legacy, tx_witness};
    tmpl.previousblockhash = prevhash;
    tmpl.height = 2586798;
    tmpl.curtime = 1798133659;
    tmpl.version = 0x20000000;
    tmpl.difficulty = 0x00185b935f47ab01ULL;
    tmpl.coinbasevalue = 38146342;
    tmpl.transaction_count = 2;
    tmpl.transaction_hashes = hashes;
    tmpl.transaction_data = datas;
    tmpl.default_witness_commitment = commitment_hex;

    gapcoin_work_set_payout_script_hex(
        "5120b33c77c31add965fe2f8b9d710e149e44edb45ea23f5485e62110abd6364d692");

    struct gapcoin_gbt_work work;
    if (gapcoin_gbt_work_init(&work, &tmpl) != 0) {
        printf("FAIL: witness template work init failed\n");
        gapcoin_work_set_payout_script_hex(NULL);
        return 1;
    }
    if (memcmp(work.header_prefix + 36, expected_merkle, 32) != 0) {
        printf("FAIL: witness template merkle root is not the txid-based root\n");
        failures++;
    } else {
        printf("PASS: witness template merkle root uses txids\n");
    }

    char *hex = (char *)malloc(GAPCOIN_SUBMIT_HEX_CAP);
    uint8_t nadd[16];
    memset(nadd, 0x11, sizeof(nadd));
    nadd[15] = 0;
    uint8_t *block = NULL;
    size_t block_len = 0;
    if (!hex || gapcoin_gbt_work_build_submission_bytes(
                    work.header_prefix, work.nonce, &tmpl, 998, nadd, 16,
                    hex, GAPCOIN_SUBMIT_HEX_CAP) != 0) {
        printf("FAIL: witness template block assembly failed\n");
        failures++;
    } else {
        size_t hex_len = strlen(hex);
        block = (uint8_t *)malloc(hex_len / 2 + 1);
        block_len = block ? decode_hex_bytes(hex, block, hex_len / 2 + 1) : 0;
        if (!block || block_len == 0) {
            printf("FAIL: cannot decode assembled witness block\n");
            failures++;
        } else {
            size_t commit_bytes = strlen(commitment_hex) / 2;
            uint8_t commitment[38];
            decode_hex_bytes(commitment_hex, commitment, sizeof(commitment));
            if (memcmp(block + 36, expected_merkle, 32) != 0) {
                printf("FAIL: assembled block header merkle root mismatch\n");
                failures++;
            }
            if (!block_contains(block, block_len, commitment, commit_bytes)) {
                printf("FAIL: coinbase lacks the witness commitment output\n");
                failures++;
            }
            size_t cb_off = block_tx_count_offset(block, block_len);
            if (cb_off != 0) cb_off += 1; /* skip the 1-byte tx count */
            if (cb_off == 0 || cb_off + 6 > block_len ||
                block[cb_off + 4] != 0x00 || block[cb_off + 5] != 0x01) {
                printf("FAIL: coinbase is not serialized with witness data\n");
                failures++;
            }
            if (failures == 0) {
                printf("PASS: witness block carries commitment output and coinbase witness stack\n");
            }
        }
    }
    free(block);
    free(hex);

    /* A legacy-only template must keep the old shape: txid-based root, no
       witness commitment output, coinbase without witness marker. */
    tmpl.transaction_count = 1;
    tmpl.default_witness_commitment = NULL;
    if (gapcoin_gbt_work_init(&work, &tmpl) != 0) {
        printf("FAIL: legacy template work init failed\n");
        failures++;
    } else if (memcmp(work.header_prefix + 36, expected_merkle_legacy, 32) != 0) {
        printf("FAIL: legacy template merkle root mismatch\n");
        failures++;
    } else {
        char *hex2 = (char *)malloc(GAPCOIN_SUBMIT_HEX_CAP);
        uint8_t zero_nadd = 0;
        if (!hex2 || gapcoin_gbt_work_build_submission_bytes(
                         work.header_prefix, work.nonce, &tmpl, 26,
                         &zero_nadd, 1, hex2, GAPCOIN_SUBMIT_HEX_CAP) != 0) {
            printf("FAIL: legacy template block assembly failed\n");
            failures++;
        } else {
            size_t l = strlen(hex2);
            uint8_t *b2 = (uint8_t *)malloc(l / 2 + 1);
            size_t n2 = b2 ? decode_hex_bytes(hex2, b2, l / 2 + 1) : 0;
            size_t off = n2 ? block_tx_count_offset(b2, n2) : 0;
            if (off != 0) off += 1; /* skip the 1-byte tx count */
            uint8_t commitment[38];
            decode_hex_bytes(commitment_hex, commitment, sizeof(commitment));
            if (!n2 || off == 0 || off + 6 > n2 || b2[off + 4] != 0x01 ||
                block_contains(b2, n2, commitment, sizeof(commitment))) {
                printf("FAIL: legacy block unexpectedly carries witness data\n");
                failures++;
            } else {
                printf("PASS: legacy template keeps non-witness coinbase\n");
            }
            free(b2);
        }
        free(hex2);
    }

    gapcoin_work_set_payout_script_hex(NULL);
    return failures;
}

int main(void) {
    int failures = 0;

    struct block_template tmpl;
    memset(&tmpl, 0, sizeof(tmpl));
    tmpl.height = 2514084;
    tmpl.curtime = 1692000000;
    tmpl.transaction_count = 0;
    tmpl.transaction_data = NULL;
    tmpl.transaction_hashes = NULL;

    uint8_t header_prefix[80];
    for (int i = 0; i < 80; i++) header_prefix[i] = (uint8_t)(i * 7 + 3);

    uint32_t shift = 720;
    uint32_t header_nonce = 12345;

    /* 90-byte nAdd (720-bit CRT alignment offset). */
    uint8_t nadd[90];
    for (int i = 0; i < 90; i++) nadd[i] = (uint8_t)((i * 13 + 5) & 0xff);
    nadd[89] = 0x01;  /* most-significant byte nonzero */
    failures += test_nadd_bounds(nadd);
    failures += test_witness_template();

    char hex[GAPCOIN_SUBMIT_HEX_CAP];
    int rc = gapcoin_gbt_work_build_submission_bytes(
        header_prefix, header_nonce, &tmpl, shift, nadd, 90, hex,
        sizeof(hex));
    if (rc != 0) {
        printf("FAIL: build_submission_bytes returned %d\n", rc);
        failures++;
    }

    /* Decode and locate the nAdd field: 80 (prefix) + 4 (nonce) + 2 (shift)
       + CompactSize. The nAdd bytes follow. */
    size_t hex_len = strlen(hex);
    uint8_t *block = (uint8_t *)malloc(hex_len / 2 + 1);
    size_t block_len = decode_hex_bytes(hex, block, hex_len / 2 + 1);
    if (block_len < 80 + 4 + 2 + 1) {
        printf("FAIL: block too short (%zu bytes)\n", block_len);
        failures++;
        free(block);
        return failures ? 1 : 0;
    }

    /* Verify prefix + nonce + shift. */
    if (memcmp(block, header_prefix, 80) != 0) {
        printf("FAIL: header prefix mismatch\n");
        failures++;
    }
    if (block[80] != (uint8_t)header_nonce || block[81] != (uint8_t)(header_nonce >> 8) ||
        block[82] != (uint8_t)(header_nonce >> 16) || block[83] != (uint8_t)(header_nonce >> 24)) {
        printf("FAIL: header nonce mismatch\n");
        failures++;
    }
    if (block[84] != (uint8_t)shift || block[85] != (uint8_t)(shift >> 8)) {
        printf("FAIL: shift mismatch\n");
        failures++;
    }

    /* Parse CompactSize at offset 86. */
    size_t pos = 86;
    size_t nadd_len = 0;
    if (block[pos] < 0xfd) {
        nadd_len = block[pos];
        pos += 1;
    } else if (block[pos] == 0xfd) {
        nadd_len = block[pos + 1] | (block[pos + 2] << 8);
        pos += 3;
    } else if (block[pos] == 0xfe) {
        nadd_len = (size_t)block[pos + 1] | ((size_t)block[pos + 2] << 8) |
                   ((size_t)block[pos + 3] << 16) | ((size_t)block[pos + 4] << 24);
        pos += 5;
    } else {
        printf("FAIL: unsupported CompactSize prefix 0x%02x\n", block[pos]);
        failures++;
        free(block);
        return 1;
    }

    if (nadd_len != 90) {
        printf("FAIL: nAdd length %zu != 90\n", nadd_len);
        failures++;
    }
    if (pos + nadd_len > block_len) {
        printf("FAIL: nAdd overruns block\n");
        failures++;
    } else if (memcmp(block + pos, nadd, 90) != 0) {
        printf("FAIL: nAdd bytes mismatch\n");
        failures++;
    }

    printf("nAdd round-trip: %zu bytes, block %zu bytes\n", nadd_len, block_len);
    free(block);

    /* A 256-byte nAdd needs CompactSize 0xfd 0x00 0x01. */
    {
        uint8_t wide[GAP_NADD_MAX_BYTES];
        uint8_t encoded[2048];
        for (size_t i = 0; i < sizeof(wide); i++)
            wide[i] = (uint8_t)(i | 1U);
        rc = gapcoin_gbt_work_build_submission_bytes(
            header_prefix, header_nonce, &tmpl, 2048, wide, sizeof(wide),
            hex, sizeof(hex));
        size_t encoded_len = rc == 0
            ? decode_hex_bytes(hex, encoded, sizeof(encoded)) : 0;
        if (encoded_len < 89U + sizeof(wide) ||
            encoded[86] != 0xfd || encoded[87] != 0x00 ||
            encoded[88] != 0x01 ||
            memcmp(encoded + 89, wide, sizeof(wide)) != 0) {
            printf("FAIL: 256-byte block nAdd CompactSize/round-trip\n");
            failures++;
        } else {
            printf("PASS: 256-byte block nAdd CompactSize/round-trip\n");
        }
    }

    /* ---- Large-template case (2026-09-18 incident) -------------------------
       A node whose mempool holds large transactions hands out a template far
       bigger than GAPCOIN_SUBMIT_HEX_CAP (the 128 KiB floor). Assembly MUST
       succeed when the caller sizes its buffer from
       gapcoin_gbt_submission_hex_need(), and the old fixed-size buffer MUST be
       rejected -- that rejection is exactly what silently dropped 6 real gaps
       (and was mis-counted as "stale"). */
    {
        const size_t tx_bytes = 150000U; /* > the old 128 KiB block floor */
        char *tx_hex = (char *)malloc(tx_bytes * 2U + 1U);
        if (!tx_hex) {
            printf("FAIL: cannot allocate tx hex\n");
            failures++;
        } else {
            for (size_t i = 0; i < tx_bytes * 2U; i++) {
                tx_hex[i] = "0123456789abcdef"[i & 15U];
            }
            tx_hex[tx_bytes * 2U] = '\0';

            struct block_template big;
            memset(&big, 0, sizeof(big));
            big.height = 2534329U;
            big.curtime = 1692000000;
            big.coinbasevalue = 38824970;
            char *tx_ptrs[1];
            tx_ptrs[0] = tx_hex;
            big.transaction_count = 1;
            big.transaction_data = tx_ptrs;

            size_t need = gapcoin_gbt_submission_hex_need(&big, 90);
            printf("large template: tx=%zu B -> need=%zu hex chars (floor=%u)\n",
                   tx_bytes, need, (unsigned)GAPCOIN_SUBMIT_HEX_CAP);
            if (need <= GAPCOIN_SUBMIT_HEX_CAP) {
                printf("FAIL: helper does not see the oversized template\n");
                failures++;
            }

            char *small = (char *)malloc(GAPCOIN_SUBMIT_HEX_CAP);
            if (!small || gapcoin_gbt_work_build_submission_bytes(
                              header_prefix, header_nonce, &big, shift, nadd, 90,
                              small, GAPCOIN_SUBMIT_HEX_CAP) == 0) {
                printf("FAIL: oversized template assembled into the old floor "
                       "buffer (the silent-drop bug)\n");
                failures++;
            }
            free(small);

            char *large = (char *)malloc(need);
            int big_rc = large ? gapcoin_gbt_work_build_submission_bytes(
                                     header_prefix, header_nonce, &big, shift,
                                     nadd, 90, large, need)
                               : -1;
            if (big_rc != 0) {
                printf("FAIL: correctly sized buffer still failed (%d)\n", big_rc);
                failures++;
            } else if (strlen(large) + 1U > need) {
                printf("FAIL: helper under-estimated (%zu > %zu)\n",
                       strlen(large) + 1U, need);
                failures++;
            } else if (!strstr(large, tx_hex)) {
                printf("FAIL: template tx not found in assembled block\n");
                failures++;
            } else {
                printf("large template: assembled %zu hex chars (helper said %zu)\n",
                       strlen(large), need);
            }
            free(large);
            free(tx_hex);
        }
    }

    if (failures == 0) {
        printf("PASS: big-nAdd block assembly + oversized-template sizing\n");
    }
    return failures ? 1 : 0;
}
