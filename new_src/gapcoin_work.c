/*
 * Gapcoin GBT Work Materialization
 */

#define _POSIX_C_SOURCE 200809L

#include "gapcoin_work.h"
#include <openssl/sha.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* Real payout scriptPubKey (hex); NULL falls back to OP_TRUE. */
static char *g_payout_script_hex = NULL;

void gapcoin_work_set_payout_script_hex(const char *script_hex) {
    free(g_payout_script_hex);
    g_payout_script_hex = (script_hex && script_hex[0]) ? strdup(script_hex) : NULL;
}

static void write_le32(uint8_t *output, uint32_t value) {
    output[0] = (uint8_t)value;
    output[1] = (uint8_t)(value >> 8);
    output[2] = (uint8_t)(value >> 16);
    output[3] = (uint8_t)(value >> 24);
}

static void write_le64(uint8_t *output, uint64_t value) {
    for (size_t index = 0; index < 8; index++) {
        output[index] = (uint8_t)(value >> (index * 8));
    }
}

static int hex_nibble(char value) {
    if (value >= '0' && value <= '9') return value - '0';
    if (value >= 'a' && value <= 'f') return value - 'a' + 10;
    if (value >= 'A' && value <= 'F') return value - 'A' + 10;
    return -1;
}

static int decode_hex(const char *hex, uint8_t *output, size_t output_size,
                      int reverse) {
    if (!hex || strlen(hex) != output_size * 2U) return -1;

    for (size_t index = 0; index < output_size; index++) {
        int high = hex_nibble(hex[index * 2U]);
        int low = hex_nibble(hex[index * 2U + 1U]);
        if (high < 0 || low < 0) return -1;
        size_t output_index = reverse ? output_size - 1U - index : index;
        output[output_index] = (uint8_t)((high << 4) | low);
    }
    return 0;
}

static void double_sha256(const uint8_t *data, size_t data_size,
                          uint8_t hash[32]) {
    uint8_t intermediate[SHA256_DIGEST_LENGTH];
    SHA256(data, data_size, intermediate);
    SHA256(intermediate, sizeof(intermediate), hash);
}

static size_t encode_height(uint32_t height, uint8_t output[5]) {
    size_t size = 0;
    do {
        output[size++] = (uint8_t)height;
        height >>= 8;
    } while (height != 0);

    if (output[size - 1U] & 0x80U) {
        output[size++] = 0;
    }
    return size;
}

static size_t write_compact_size(uint8_t *out, uint64_t value) {
    if (value < 0xfdULL) {
        out[0] = (uint8_t)value;
        return 1;
    } else if (value <= 0xffffULL) {
        out[0] = 0xfd;
        out[1] = (uint8_t)value;
        out[2] = (uint8_t)(value >> 8);
        return 3;
    } else if (value <= 0xffffffffULL) {
        out[0] = 0xfe;
        write_le32(out + 1, (uint32_t)value);
        return 5;
    }
    out[0] = 0xff;
    write_le64(out + 1, value);
    return 9;
}

static void bytes_to_hex(const uint8_t *data, size_t len, char *out_hex) {
    static const char digits[] = "0123456789abcdef";
    for (size_t index = 0; index < len; index++) {
        out_hex[index * 2U] = digits[data[index] >> 4];
        out_hex[index * 2U + 1U] = digits[data[index] & 0x0FU];
    }
    out_hex[len * 2U] = '\0';
}

/* Compute the txids (no witness) and wtxids (with witness) of all template
   transactions. The block merkle root hashes txids; the BIP141 witness
   commitment hashes wtxids. getblocktemplate gives both for every
   transaction ("txid" and "data"); a transaction has witness data exactly
   when SHA256d(data) differs from its txid. The witness commitment is
   cross-checked against the template's default_witness_commitment, so a
   misclassification fails loudly instead of submitting an invalid block. */
static int template_tx_hashes(const struct block_template *tmpl,
                              uint8_t **out_txids, uint8_t **out_wtxids,
                              int *out_has_witness) {
    size_t count = tmpl->transaction_count;
    uint8_t *txids = NULL;
    uint8_t *wtxids = NULL;
    int has_witness = 0;

    if (count > 0) {
        txids = calloc(count, 32U);
        wtxids = calloc(count, 32U);
        if (!txids || !wtxids) {
            free(txids);
            free(wtxids);
            return -1;
        }
    }

    for (size_t index = 0; index < count; index++) {
        const char *hex = tmpl->transaction_data ? tmpl->transaction_data[index] : NULL;
        if (!hex || hex[0] == '\0' || strlen(hex) % 2U != 0) {
            fprintf(stderr,
                    "[gapcoin_work] template tx %zu/%zu has invalid hex data\n",
                    index + 1U, count);
            free(txids);
            free(wtxids);
            return -1;
        }
        size_t tx_len = strlen(hex) / 2U;
        uint8_t *raw = malloc(tx_len);
        if (!raw || decode_hex(hex, raw, tx_len, 0) != 0) {
            fprintf(stderr,
                    "[gapcoin_work] template tx %zu/%zu cannot be decoded "
                    "(%zu bytes)\n",
                    index + 1U, count, tx_len);
            free(raw);
            free(txids);
            free(wtxids);
            return -1;
        }
        uint8_t raw_hash[32];
        double_sha256(raw, tx_len, raw_hash);
        free(raw);
        memcpy(wtxids + index * 32U, raw_hash, 32U);

        if (tmpl->transaction_hashes && tmpl->transaction_hashes[index]) {
            if (decode_hex(tmpl->transaction_hashes[index],
                           txids + index * 32U, 32U, 1) != 0) {
                fprintf(stderr,
                        "[gapcoin_work] template tx %zu/%zu has an invalid "
                        "txid string\n",
                        index + 1U, count);
                free(txids);
                free(wtxids);
                return -1;
            }
            if (memcmp(txids + index * 32U, raw_hash, 32U) != 0) {
                has_witness = 1; /* txid (no witness) != hash of data (wtxid) */
            }
        } else {
            /* No txid supplied (not a getblocktemplate response): treat the
               data hash as the txid, preserving the pre-witness behaviour. */
            memcpy(txids + index * 32U, raw_hash, 32U);
        }
    }

    *out_txids = txids;
    *out_wtxids = wtxids;
    *out_has_witness = has_witness;
    return 0;
}

/* In-place merkle tree over count >= 1 32-byte leaves (odd tails duplicate). */
static void merkle_root_in_place(uint8_t *hashes, size_t count,
                                 uint8_t root[32]) {
    while (count > 1U) {
        for (size_t index = 0; index < count; index += 2U) {
            size_t right = index + 1U < count ? index + 1U : index;
            uint8_t pair[64];
            memcpy(pair, hashes + index * 32U, 32U);
            memcpy(pair + 32U, hashes + right * 32U, 32U);
            double_sha256(pair, sizeof(pair), hashes + (index / 2U) * 32U);
        }
        count = (count + 1U) / 2U;
    }
    memcpy(root, hashes, 32U);
}

/* BIP141 witness commitment scriptPubKey:
   OP_RETURN <0x24> aa21a9ed SHA256d(witness_merkle_root || reserved).
   Leaf 0 of the witness tree is a zero hash for the coinbase; the reserved
   value in the coinbase witness stack is 32 zero bytes. */
static int build_witness_commitment(const struct block_template *tmpl,
                                    const uint8_t *wtxids,
                                    uint8_t out_script[38]) {
    size_t leaf_count = tmpl->transaction_count + 1U;
    uint8_t *leaves = calloc(leaf_count, 32U);
    if (!leaves) return -1;
    if (tmpl->transaction_count > 0) {
        memcpy(leaves + 32U, wtxids, tmpl->transaction_count * 32U);
    }
    uint8_t root[32];
    merkle_root_in_place(leaves, leaf_count, root);
    free(leaves);

    uint8_t preimage[64];
    memcpy(preimage, root, 32U);
    memset(preimage + 32U, 0, 32U);
    uint8_t commitment[32];
    double_sha256(preimage, sizeof(preimage), commitment);

    static const uint8_t prefix[6] = {0x6a, 0x24, 0xaa, 0x21, 0xa9, 0xed};
    memcpy(out_script, prefix, sizeof(prefix));
    memcpy(out_script + 6U, commitment, 32U);

    if (tmpl->default_witness_commitment) {
        uint8_t expected[38];
        if (decode_hex(tmpl->default_witness_commitment, expected,
                       sizeof(expected), 0) != 0 ||
            memcmp(expected, out_script, sizeof(expected)) != 0) {
            char computed_hex[77];
            bytes_to_hex(out_script, 38U, computed_hex);
            fprintf(stderr,
                    "[gapcoin_work] witness commitment mismatch: computed %s "
                    "but template default_witness_commitment is %s\n",
                    computed_hex, tmpl->default_witness_commitment);
            return -1;
        }
    }
    return 0;
}

/* Serialize the coinbase transaction. with_witness adds the zero-value
   witness commitment output and the 32-byte zero reserved value in the
   coinbase witness stack. The TX_NO_WITNESS form (txid_ser) is returned
   separately because the block merkle root hashes that form, while the block
   body carries the witness serialization (block_ser). Both are allocated. */
static int build_coinbase_tx(const struct block_template *tmpl,
                             const char *payout_script_hex,
                             int with_witness,
                             const uint8_t commitment_script[38],
                             uint8_t **out_txid_ser, size_t *out_txid_len,
                             uint8_t **out_block_ser, size_t *out_block_len) {
    uint8_t script[128];
    uint8_t height[5];
    size_t script_size = 0;
    size_t height_size = encode_height(tmpl->height, height);

    script[script_size++] = (uint8_t)height_size;
    memcpy(script + script_size, height, height_size);
    script_size += height_size;
    script[script_size++] = 0x00; /* OP_0, matching CreateNewBlock(). */

    if (tmpl->coinbaseaux) {
        size_t flags_size = strlen(tmpl->coinbaseaux) / 2U;
        if (strlen(tmpl->coinbaseaux) % 2U != 0 ||
            script_size + flags_size > sizeof(script) ||
            decode_hex(tmpl->coinbaseaux, script + script_size,
                       flags_size, 0) != 0) {
            return -1;
        }
        script_size += flags_size;
    }

    if (script_size < 2 || script_size > 100) return -1;

    uint8_t payout[512];
    size_t payout_size;
    if (payout_script_hex && payout_script_hex[0]) {
        size_t hex_len = strlen(payout_script_hex);
        payout_size = hex_len / 2U;
        if (hex_len % 2U != 0 || payout_size == 0 ||
            payout_size > sizeof(payout) ||
            decode_hex(payout_script_hex, payout, payout_size, 0) != 0) {
            return -1;
        }
    } else {
        payout[0] = 0x51; /* OP_TRUE anyone-can-spend placeholder. */
        payout_size = 1;
    }
    if (with_witness && !commitment_script) return -1;

    size_t capacity = 1024U + script_size + payout_size;
    uint8_t *txid_ser = malloc(capacity);
    if (!txid_ser) return -1;
    size_t size = 0;

    write_le32(txid_ser + size, 1);
    size += 4;
    txid_ser[size++] = 1; /* One coinbase input. */
    memset(txid_ser + size, 0, 32);
    size += 32;
    write_le32(txid_ser + size, UINT32_MAX);
    size += 4;
    txid_ser[size++] = (uint8_t)script_size;
    memcpy(txid_ser + size, script, script_size);
    size += script_size;
    write_le32(txid_ser + size, UINT32_MAX);
    size += 4;
    txid_ser[size++] = with_witness ? 2 : 1; /* payout [+ witness commitment] */
    write_le64(txid_ser + size, tmpl->coinbasevalue);
    size += 8;
    size += write_compact_size(txid_ser + size, (uint64_t)payout_size);
    memcpy(txid_ser + size, payout, payout_size);
    size += payout_size;
    if (with_witness) {
        write_le64(txid_ser + size, 0);
        size += 8;
        size += write_compact_size(txid_ser + size, 38U);
        memcpy(txid_ser + size, commitment_script, 38U);
        size += 38U;
    }
    write_le32(txid_ser + size, 0);
    size += 4;

    uint8_t *block_ser = NULL;
    size_t block_size = 0;
    if (with_witness) {
        /* version(4) + marker/flag(2) + vin..vout + witness stack + locktime(4) */
        block_size = size + 36U;
        block_ser = malloc(block_size);
        if (!block_ser) {
            free(txid_ser);
            return -1;
        }
        memcpy(block_ser, txid_ser, 4U);
        block_ser[4] = 0x00;
        block_ser[5] = 0x01;
        size_t body_len = size - 8U; /* without version and locktime */
        memcpy(block_ser + 6U, txid_ser + 4U, body_len);
        size_t pos = 6U + body_len;
        block_ser[pos++] = 0x01; /* one witness stack item */
        block_ser[pos++] = 0x20; /* 32 bytes */
        memset(block_ser + pos, 0, 32U);
        pos += 32U;
        memcpy(block_ser + pos, txid_ser + size - 4U, 4U);
        pos += 4U;
    } else {
        block_size = size;
        block_ser = malloc(block_size);
        if (!block_ser) {
            free(txid_ser);
            return -1;
        }
        memcpy(block_ser, txid_ser, block_size);
    }

    *out_txid_ser = txid_ser;
    *out_txid_len = size;
    *out_block_ser = block_ser;
    *out_block_len = block_size;
    return 0;
}

static int build_merkle_root(const struct block_template *tmpl,
                             uint8_t merkle_root[32]) {
    uint8_t *txids = NULL;
    uint8_t *wtxids = NULL;
    int has_witness = 0;
    uint8_t commitment[38];
    if (template_tx_hashes(tmpl, &txids, &wtxids, &has_witness) != 0) {
        return -1;
    }
    if (has_witness && build_witness_commitment(tmpl, wtxids, commitment) != 0) {
        free(txids);
        free(wtxids);
        return -1;
    }

    size_t hash_count = tmpl->transaction_count + 1U;
    uint8_t *hashes = calloc(hash_count, 32U);
    uint8_t *coinbase_txid_ser = NULL;
    uint8_t *coinbase_block_ser = NULL;
    size_t coinbase_txid_len = 0;
    size_t coinbase_block_len = 0;
    if (!hashes ||
        build_coinbase_tx(tmpl, g_payout_script_hex, has_witness, commitment,
                          &coinbase_txid_ser, &coinbase_txid_len,
                          &coinbase_block_ser, &coinbase_block_len) != 0) {
        fprintf(stderr,
                "[gapcoin_work] coinbase build failed: height=%u flags=%s "
                "payout=%s\n",
                tmpl->height, tmpl->coinbaseaux ? tmpl->coinbaseaux : "(none)",
                g_payout_script_hex ? g_payout_script_hex : "(OP_TRUE)");
        free(hashes);
        free(txids);
        free(wtxids);
        free(coinbase_txid_ser);
        free(coinbase_block_ser);
        return -1;
    }

    double_sha256(coinbase_txid_ser, coinbase_txid_len, hashes);
    if (tmpl->transaction_count > 0) {
        memcpy(hashes + 32U, txids, tmpl->transaction_count * 32U);
    }
    merkle_root_in_place(hashes, hash_count, merkle_root);

    free(hashes);
    free(txids);
    free(wtxids);
    free(coinbase_txid_ser);
    free(coinbase_block_ser);
    return 0;
}

int gapcoin_gbt_work_init(struct gapcoin_gbt_work *work,
                          const struct block_template *tmpl) {
    uint8_t merkle_root[32];
    if (!work || !tmpl || !tmpl->previousblockhash || tmpl->difficulty == 0 ||
        build_merkle_root(tmpl, merkle_root) != 0) {
        return -1;
    }

    memset(work, 0, sizeof(*work));
    write_le32(work->header_prefix, tmpl->version);
    if (decode_hex(tmpl->previousblockhash, work->header_prefix + 4, 32, 1) != 0) {
        return -1;
    }
    memcpy(work->header_prefix + 36, merkle_root, sizeof(merkle_root));
    write_le32(work->header_prefix + 68, tmpl->curtime);
    write_le64(work->header_prefix + 72, tmpl->difficulty);
    work->nonce = 0;
    return 0;
}

int gapcoin_gbt_work_hash(struct gapcoin_gbt_work *work, uint8_t h256[32]) {
    uint8_t header[GAPCOIN_HASHED_HEADER_SIZE];
    uint8_t raw_hash[32];
    if (!work || !h256) return -1;

    for (;;) {
        memcpy(header, work->header_prefix, sizeof(work->header_prefix));
        write_le32(header + 80, work->nonce);
        double_sha256(header, sizeof(header), raw_hash);

        /* Core's PoW imports uint256 little-endian and requires 256 bits. */
        if (raw_hash[31] & 0x80U) {
            for (size_t index = 0; index < sizeof(raw_hash); index++) {
                h256[index] = raw_hash[sizeof(raw_hash) - 1U - index];
            }
            return 0;
        }

        if (work->nonce == UINT32_MAX) return -1;
        work->nonce++;
    }
}

int gapcoin_gbt_hash_nonce(const uint8_t hdr80[80], uint32_t nonce,
                           uint8_t h256[32]) {
    uint8_t header[GAPCOIN_HASHED_HEADER_SIZE];
    uint8_t raw_hash[32];
    if (!hdr80 || !h256) return -1;

    memcpy(header, hdr80, 80);
    write_le32(header + 80, nonce);
    double_sha256(header, sizeof(header), raw_hash);

    /* Core's PoW imports uint256 little-endian and requires 256 bits. */
    if (!(raw_hash[31] & 0x80U)) {
        return -1;
    }
    for (size_t index = 0; index < sizeof(raw_hash); index++) {
        h256[index] = raw_hash[sizeof(raw_hash) - 1U - index];
    }
    return 0;
}

int gapcoin_gbt_work_next_hash(struct gapcoin_gbt_work *work,
                               uint8_t h256[32]) {
    if (!work || work->nonce == UINT32_MAX) return -1;
    work->nonce++;
    return gapcoin_gbt_work_hash(work, h256);
}

/* Upper bound on the serialized coinbase transaction built by
   build_coinbase_tx(): version(4) + vin count(1) + prevout(32) + index(4) +
   script len(1) + script(<=100, the builder's own guard) + sequence(4) +
   vout count(1) + value(8) + payout len(1) + payout(<=512) + locktime(4)
   = 672 bytes; with a witness commitment output (8 + 1 + 38) and the 32-byte
   coinbase witness stack plus marker/flag it can reach ~760 bytes, so round
   up to keep the arithmetic headroom obvious. */
#define GAPCOIN_COINBASE_TX_MAX 1024U

size_t gapcoin_gbt_submission_hex_need(const struct block_template *tmpl,
                                       size_t nadd_len) {
    if (!tmpl) return 0;
    if (nadd_len == 0) nadd_len = 1;

    size_t bytes = 80U + 4U + 2U + 9U + nadd_len; /* header + CompactSize cap */
    bytes += 9U;                                  /* tx count, worst case 0xff */
    bytes += GAPCOIN_COINBASE_TX_MAX;
    for (size_t index = 0; index < tmpl->transaction_count; index++) {
        const char *hex = tmpl->transaction_data
                              ? tmpl->transaction_data[index]
                              : NULL;
        if (!hex) continue;
        bytes += strlen(hex) / 2U;
    }
    return bytes * 2U + 1U;
}

int gapcoin_gbt_work_build_submission_bytes(const uint8_t header_prefix[80],
                                            uint32_t header_nonce,
                                            const struct block_template *tmpl,
                                            uint32_t shift,
                                            const uint8_t *nadd,
                                            size_t nadd_len,
                                            char *out_hex, size_t out_hex_cap) {
    if (!header_prefix || !tmpl || !out_hex || out_hex_cap == 0) return -1;
    /* nAdd: raw little-endian bytes, minimum one zero byte. */
    if (!nadd || nadd_len == 0) {
        static const uint8_t zero = 0;
        nadd = &zero;
        nadd_len = 1;
    }
    /* Strip redundant leading (most-significant) zero bytes, keep >= 1. */
    while (nadd_len > 1 && nadd[nadd_len - 1] == 0) {
        nadd_len--;
    }

    uint8_t *header = (uint8_t *)malloc(80U + 4U + 2U + 9U + nadd_len);
    if (!header) return -1;
    size_t header_len = 0;
    memcpy(header, header_prefix, 80);
    header_len += 80;
    write_le32(header + header_len, header_nonce);
    header_len += 4;
    header[header_len] = (uint8_t)shift;
    header[header_len + 1U] = (uint8_t)(shift >> 8);
    header_len += 2;
    header_len += write_compact_size(header + header_len, (uint64_t)nadd_len);
    memcpy(header + header_len, nadd, nadd_len);
    header_len += nadd_len;

    uint8_t *txids = NULL;
    uint8_t *wtxids = NULL;
    int has_witness = 0;
    uint8_t commitment[38];
    uint8_t *coinbase_txid_ser = NULL;
    uint8_t *coinbase_tx = NULL;
    size_t coinbase_txid_len = 0;
    size_t coinbase_len = 0;
    if (template_tx_hashes(tmpl, &txids, &wtxids, &has_witness) != 0 ||
        (has_witness &&
         build_witness_commitment(tmpl, wtxids, commitment) != 0) ||
        build_coinbase_tx(tmpl, g_payout_script_hex, has_witness, commitment,
                          &coinbase_txid_ser, &coinbase_txid_len,
                          &coinbase_tx, &coinbase_len) != 0) {
        fprintf(stderr,
                "[gapcoin_work] coinbase build failed: height=%u flags=%s "
                "payout=%s\n",
                tmpl->height, tmpl->coinbaseaux ? tmpl->coinbaseaux : "(none)",
                g_payout_script_hex ? g_payout_script_hex : "(OP_TRUE)");
        free(txids);
        free(wtxids);
        free(coinbase_txid_ser);
        free(coinbase_tx);
        free(header);
        return -1;
    }
    free(txids);
    free(wtxids);
    free(coinbase_txid_ser);

    size_t total_txs = 1U + tmpl->transaction_count;
    uint8_t **tx_bytes = calloc(total_txs, sizeof(*tx_bytes));
    size_t *tx_lens = calloc(total_txs, sizeof(*tx_lens));
    if (!tx_bytes || !tx_lens) {
        free(coinbase_tx);
        free(tx_bytes);
        free(tx_lens);
        free(header);
        return -1;
    }
    tx_bytes[0] = coinbase_tx;
    tx_lens[0] = coinbase_len;

    int ok = 1;
    for (size_t index = 0; ok && index < tmpl->transaction_count; index++) {
        const char *hex = tmpl->transaction_data ? tmpl->transaction_data[index] : NULL;
        size_t len = hex ? strlen(hex) / 2U : 0U;
        uint8_t *bytes = (hex && len > 0U) ? malloc(len) : NULL;
        if (!hex || len == 0U || strlen(hex) % 2U != 0U || !bytes ||
            decode_hex(hex, bytes, len, 0) != 0) {
            fprintf(stderr,
                    "[gapcoin_work] template tx %zu/%zu unusable: %s (len=%zu "
                    "chars)%s\n",
                    index + 1U, tmpl->transaction_count,
                    hex ? "not valid hex" : "missing raw data",
                    hex ? strlen(hex) : 0U,
                    bytes ? "" : " (no memory for it)");
            free(bytes);
            ok = 0;
            break;
        }
        tx_bytes[index + 1U] = bytes;
        tx_lens[index + 1U] = len;
    }

    size_t total_len = 0;
    if (ok) {
        total_len = header_len + 9U;
        for (size_t index = 0; index < total_txs; index++) {
            total_len += tx_lens[index];
        }
        if (total_len * 2U + 1U > out_hex_cap) {
            /* Never silent. This is the 2026-09-18 failure mode: a node whose
               mempool holds large transactions hands out a template bigger than
               the caller's buffer, and every candidate is then dropped with no
               submitblock attempt at all. The caller must size its buffer from
               gapcoin_gbt_submission_hex_need(). */
            fprintf(stderr,
                    "[gapcoin_work] block assembly needs %zu hex chars but the "
                    "buffer holds %zu: block=%zu B (header %zu + 9 + %zu txs, "
                    "coinbase %zu), nadd=%zu B, shift=%u\n",
                    total_len * 2U + 1U, out_hex_cap, total_len, header_len,
                    total_txs, coinbase_len, nadd_len, shift);
            ok = 0;
        }
    }

    if (ok) {
        uint8_t *block = malloc(total_len);
        if (!block) {
            ok = 0;
        } else {
            size_t offset = 0;
            memcpy(block + offset, header, header_len);
            offset += header_len;
            offset += write_compact_size(block + offset, (uint64_t)total_txs);
            for (size_t index = 0; index < total_txs; index++) {
                memcpy(block + offset, tx_bytes[index], tx_lens[index]);
                offset += tx_lens[index];
            }
            bytes_to_hex(block, offset, out_hex);
            free(block);
        }
    }

    for (size_t index = 0; index < total_txs; index++) {
        free(tx_bytes[index]);
    }
    free(tx_bytes);
    free(tx_lens);
    free(header);
    return ok ? 0 : -1;
}

int gapcoin_gbt_work_build_submission(const uint8_t header_prefix[80],
                                      uint32_t header_nonce,
                                      const struct block_template *tmpl,
                                      uint32_t shift, uint64_t nadd,
                                      char *out_hex, size_t out_hex_cap) {
    if (!header_prefix || !tmpl || !out_hex || out_hex_cap == 0) return -1;

    fprintf(stderr, "[gapcoin_work] build_submission: height=%u shift=%u nadd=%llu tx_count=%zu\n",
            tmpl->height, shift, (unsigned long long)nadd, tmpl->transaction_count);

    uint8_t nadd_bytes[8];
    size_t nadd_len = 0;
    uint64_t remaining = nadd;
    if (remaining == 0) {
        nadd_bytes[0] = 0;
        nadd_len = 1;
    } else {
        while (remaining > 0) {
            nadd_bytes[nadd_len++] = (uint8_t)(remaining & 0xffU);
            remaining >>= 8;
        }
    }

    return gapcoin_gbt_work_build_submission_bytes(
        header_prefix, header_nonce, tmpl, shift, nadd_bytes, nadd_len,
        out_hex, out_hex_cap);
}