/*
 * Copyright (C) 2026  GapMiner V2 contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef GPU_SIEVE_H
#define GPU_SIEVE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque CUDA bitmap-sieve context. */
typedef struct gpu_sieve_ctx gpu_sieve_ctx;

/* Initialize per-worker GPU bitmap-sieve resources.
   max_primes: upper bound for prime_count passed to gpu_sieve_mark_high_primes.
   max_odd_interval: upper bound for odd interval size (number of odd slots).
   Returns NULL on any CUDA/host allocation error. */
gpu_sieve_ctx *gpu_sieve_init(int device_id,
                              size_t max_primes,
                              uint64_t max_odd_interval);

/* Mark composites for the provided high-prime slice into host_bitmap.
   odd_interval_size: number of odd slots represented by the bitmap.
   first_odd_offset: 0 or 1 offset used by the odd-only sieve representation.
   base_offset: cached-base window offset used to derive current residues.
   primes/base_mod_p: slices for the high-prime range [split_index, end).
   host_bitmap_words must be >= ceil(odd_interval_size / 64).
   Returns 1 on success, 0 on any CUDA or validation error (fail-closed). */
int gpu_sieve_mark_high_primes(gpu_sieve_ctx *ctx,
                               uint64_t odd_interval_size,
                               uint64_t first_odd_offset,
                               uint64_t base_offset,
                               const uint64_t *primes,
                               const uint64_t *base_mod_p,
                               size_t prime_count,
                               uint64_t *host_bitmap,
                               size_t host_bitmap_words);

/* Mark high-prime composites straight from the raw base, computing
   base mod p for every prime ON THE DEVICE (no host residue pass).  This is
   the CRT path: the base changes every nonce, so residues cannot be amortised
   on the host, but the device computes them in parallel across primes.
   base_limbs: little-endian 64-bit limbs of the window base (top limbs may be
   zero), base_limb_count limbs.  primes: high-prime slice [split_index, end);
   the prime table is uploaded once and cached by prime_count.
   buf (0/1) selects one of two ping-pong device bitmaps (async fused
   pipeline: window i marks buf i&1 while window i-1 is still in flight).
   Returns 1 on success, 0 on any CUDA or validation error (fail-closed). */
int gpu_sieve_mark_from_base(gpu_sieve_ctx *ctx,
                             uint64_t odd_interval_size,
                             uint64_t first_odd_offset,
                             const uint64_t *base_limbs,
                             int base_limb_count,
                             int buf,
                             const uint64_t *primes,
                             const uint64_t *inv_p,
                             size_t prime_count,
                             uint64_t *host_bitmap,
                             size_t host_bitmap_words);

/* CRT walk residue amortization (b_{k+1} = b_k + P): cache
   step_mod_p = P mod p for every prime ONCE per run, then mark every window
   whose base is `previous + P` with gpu_sieve_mark_from_base_incr() (one
   add mod p per prime per window) instead of recomputing base mod p from
   limbs (O(limbs) per prime).  Returns 1 on success; 0 fail-closed, in
   which case the caller keeps using gpu_sieve_mark_from_base.  Requires
   every prime < 2^62 and step_limb_count <= the base-limbs capacity. */
int gpu_sieve_set_residue_step(gpu_sieve_ctx *ctx,
                               const uint64_t *step_limbs,
                               int step_limb_count,
                               const uint64_t *primes,
                               const uint64_t *inv_p,
                               size_t prime_count);

/* mark_from_base variant for the NEXT CRT window: advances the cached
   residues by one stored step and marks, skipping the per-prime base
   reduction.  Requires a successful gpu_sieve_set_residue_step() for the
   same prime table and cached residues that currently correspond to
   base - P.  Same fail-closed contract as gpu_sieve_mark_from_base. */
int gpu_sieve_mark_from_base_incr(gpu_sieve_ctx *ctx,
                                  uint64_t odd_interval_size,
                                  uint64_t first_odd_offset,
                                  int buf,
                                  const uint64_t *primes,
                                  const uint64_t *inv_p,
                                  size_t prime_count,
                                  uint64_t *host_bitmap,
                                  size_t host_bitmap_words);

/* Folded-step window mark (WS-A2): marks the window ``m_steps CRT steps``
   after the cached anchor WITHOUT touching the cache - the mark kernels
   compute residue = cache + m_steps * step mod p themselves, so no residue
   kernel runs per window.  The caller re-anchors with a full
   gpu_sieve_mark_from_base() whenever m_steps would exceed
   gpu_sieve_residue_m_limit().  Requires gpu_sieve_set_residue_step() for
   the same prime table.  Same fail-closed contract as the other variants. */
int gpu_sieve_mark_from_base_mw(gpu_sieve_ctx *ctx,
                                uint64_t odd_interval_size,
                                uint64_t first_odd_offset,
                                int buf,
                                uint64_t m_steps,
                                const uint64_t *primes,
                                const uint64_t *inv_p,
                                size_t prime_count,
                                uint64_t *host_bitmap,
                                size_t host_bitmap_words);

/* Largest m_steps accepted by gpu_sieve_mark_from_base_mw (0 while no
   residue step is cached; bounded by (2^63 / p_max) - 1 so the folded sum
   cannot overflow). */
uint64_t gpu_sieve_residue_m_limit(const gpu_sieve_ctx *ctx);

/* Verification (debug only): recompute base mod p for every prime and count
   how many EFFECTIVE residues differ (0 = consistent).  Does not modify the
   cache.  m_steps mirrors gpu_sieve_mark_from_base_mw: 0 compares the cached
   anchor directly, > 0 compares cache + m_steps*step against the recompute.
   Primes < 3 are skipped: the even prime's Barrett reciprocal is degenerate
   by design and no mark kernel reads it, so it is neither maintained nor
   compared.  GPU_SIEVE_RESIDUES_DEBUG=1 additionally prints the first
   mismatching prime.  Returns 1 on success (count in *mismatch_out), 0 on
   any CUDA/validation error. */
int gpu_sieve_residues_check(gpu_sieve_ctx *ctx,
                             const uint64_t *base_limbs,
                             int base_limb_count,
                             const uint64_t *primes,
                             const uint64_t *inv_p,
                             size_t prime_count,
                             uint64_t m_steps,
                             uint64_t *mismatch_out);

/* Pair-batched fused mark: residues + marking for TWO windows in ONE kernel
   launch and ONE stream sync.  base_limbs_pairs: 2 × base_limb_count
   little-endian limbs; window 0 marks d_bitmap[0], window 1 d_bitmap[1].
   The per-window first odd offset is derived from each window's own base
   parity.  Requires the same odd_interval_size for both windows.
   Returns 1 on success, 0 on any CUDA or validation error (fail-closed). */
int gpu_sieve_mark_batch_from_bases(gpu_sieve_ctx *ctx,
                                    uint64_t odd_interval_size,
                                    const uint64_t *base_limbs_pairs,
                                    int base_limb_count,
                                    const uint64_t *primes,
                                    const uint64_t *inv_p,
                                    size_t prime_count);

/* Row-batch fused mark (CRT row-walk): computes base mod p AND step mod p
   (step_limbs = P, the row stride) in ONE residue sweep, then marks
   row_count bitmaps in the row arena (rows 0..row_count-1).  Row m covers
   base + m*P; the per-row first odd offset flips with the row parity only
   when P is odd (P even keeps one grid for all rows).  Amortizes the
   per-window residue cost over the batch.

   STEP CACHE (WS-B, 2026-10-03): when gpu_sieve_set_residue_step() has
   cached step_mod_p for this prime table AND the passed step_limbs equal the
   cached ones (byte compare of host limbs), only the BASE residue is reduced
   per call - the step half of the sweep is skipped, because the stride P is
   fixed for a whole CRT run.  Any mismatch (or GPU_SIEVE_STEP_CACHE=0) falls
   back to the full double reduction and refreshes the cache from the
   caller's limbs, so mixing strides stays correct.  Output is identical
   either way (see tests/test_gpu_sieve.c cached-rows cases).
   base_limbs/step_limbs: little-endian limbs, base_limb_count each.
   Returns 1 on success, 0 on any CUDA or validation error (fail-closed). */
int gpu_sieve_mark_rows_from_base(gpu_sieve_ctx *ctx,
                                  uint64_t odd_interval_size,
                                  uint64_t first_odd_offset,
                                  const uint64_t *base_limbs,
                                  const uint64_t *step_limbs,
                                  int base_limb_count,
                                  uint32_t row_count,
                                  const uint64_t *primes,
                                  const uint64_t *inv_p,
                                  size_t prime_count);

/* Copy a completed, unselected row batch into a packed host bitmap array. */
int gpu_sieve_copy_row_bitmaps(gpu_sieve_ctx *ctx, uint32_t row_count,
                               uint64_t odd_interval_size,
                               uint64_t *host_bitmaps, size_t host_words);

/* Continue a previously marked prefix of the same prime table, base, stride,
   geometry and row batch in another context on the same GPU.  Only the set
   bits in selected_rows receive suffix marks; other rows retain the early
   bitmap and must not be used as fully sieved rows.  The early and full calls
   must use the same host prime and inverse arrays.  Up to 64 rows. */
int gpu_sieve_mark_selected_rows_from_base(
    gpu_sieve_ctx *ctx, const gpu_sieve_ctx *early_ctx,
    uint64_t odd_interval_size, uint64_t first_odd_offset,
    const uint64_t *base_limbs, const uint64_t *step_limbs,
    int base_limb_count, uint32_t row_count, const uint64_t *primes,
    const uint64_t *inv_p, size_t prime_count, size_t early_prime_count,
    uint64_t selected_rows);

/* HALF_CLASS extraction filter: offsets with value (base + offset) mod 60
   whose bit is set in class_mask60 are extracted.  Offsets BELOW
   region_start are never filtered (the CRT back-lookahead must be scanned
   in all classes).  class_mask60 = UINT64_MAX extracts everything. */

/* Fused-pipeline Stage 1: after gpu_sieve_mark_from_base() has marked the
   device bitmap, extract survivors and pack each candidate
   (base + first_odd_offset + 2*odd_pos) into AoS little-endian limbs.
   Copies survivor count, full adder offsets, and (optionally) packed limbs
   back to the host.  Stage 2 will keep them on-device and feed the MR kernel.
   base_mod60/class_mask60/region_start: optional HALF_CLASS residue filter
   (class_mask60 = UINT64_MAX disables it).
   Returns 1 on success, 0 on any CUDA or validation error (fail-closed). */
int gpu_sieve_extract_pack(gpu_sieve_ctx *ctx,
                           uint64_t odd_interval_size,
                           uint64_t first_odd_offset,
                           const uint64_t *base_limbs,
                           int active_limbs,
                           uint64_t *host_cands_aos,
                           uint64_t *host_offsets,
                           unsigned int *host_count,
                           uint32_t base_mod60,
                           uint64_t class_mask60,
                           uint64_t region_start);

/* Fused Stage 3: extract survivors and pack candidates into device AoS,
   keeping the candidates ON THE DEVICE (no D→H candidate copy).  Returns the
   device candidate pointer via *d_cands_out (valid until the next
   gpu_sieve_extract_pack* / gpu_sieve_mark_from_base call on this ctx).
   host_offsets + host_count are still copied back for host gap detection.
   Returns 1 on success, 0 on any CUDA or validation error (fail-closed). */
int gpu_sieve_extract_pack_device(gpu_sieve_ctx *ctx,
                                  uint64_t odd_interval_size,
                                  uint64_t first_odd_offset,
                                  const uint64_t *base_limbs,
                                  int active_limbs,
                                  uint64_t **d_cands_out,
                                  uint64_t *host_offsets,
                                  unsigned int *host_count,
                                  uint32_t base_mod60,
                                  uint64_t class_mask60,
                                  uint64_t region_start);

/* Range-limited fused extract: like gpu_sieve_extract_pack_device, but only
   extracts odd positions in [lo_odd, hi_odd) (inclusive/exclusive).  Used by
   the fused smart-scan tail-skip to extract the covered "head" first, then the
   uncovered "tail" only when no closing prime is found in the head.  Output
   offsets are ASCENDING (ordered compaction, no host qsort needed).
   cand_buf (0/1) selects one of two device candidate buffers so consecutive
   windows can be in flight without overwriting each other's candidates. */
int gpu_sieve_extract_pack_device_range(gpu_sieve_ctx *ctx,
                                        uint64_t odd_interval_size,
                                        uint64_t first_odd_offset,
                                        uint64_t lo_odd,
                                        uint64_t hi_odd,
                                        int cand_buf,
                                        const uint64_t *base_limbs,
                                        int active_limbs,
                                        uint64_t **d_cands_out,
                                        uint64_t *host_offsets,
                                        unsigned int *host_count,
                                        uint32_t base_mod60,
                                        uint64_t class_mask60,
                                        uint64_t region_start,
                                        uint32_t slot_base);

/* Accumulation variant (MR batch across K windows): reads bitmap bitmap_buf,
   packs into candidate buffer cand_buf at slot_base (contiguous). */
int gpu_sieve_extract_pack_device_range_ex(gpu_sieve_ctx *ctx,
                                           uint64_t odd_interval_size,
                                           uint64_t first_odd_offset,
                                           uint64_t lo_odd,
                                           uint64_t hi_odd,
                                           int bitmap_buf,
                                           int cand_buf,
                                           const uint64_t *base_limbs,
                                           int active_limbs,
                                           uint64_t **d_cands_out,
                                           uint64_t *host_offsets,
                                           unsigned int *host_count,
                                           uint32_t base_mod60,
                                           uint64_t class_mask60,
                                           uint64_t region_start,
                                           uint32_t slot_base);

/* Row-bitmap accumulation variant: identical to the _ex accumulation
   extractor but reads an explicit device bitmap (a row of the row arena
   written by gpu_sieve_mark_rows_from_base) instead of a ping-pong bitmap. */
int gpu_sieve_extract_pack_device_range_bitmap(
    gpu_sieve_ctx *ctx,
    const uint64_t *bitmap,
    uint64_t odd_interval_size,
    uint64_t first_odd_offset,
    uint64_t lo_odd,
    uint64_t hi_odd,
    int cand_buf,
    const uint64_t *base_limbs,
    int active_limbs,
    uint64_t **d_cands_out,
    uint64_t *host_offsets,
    unsigned int *host_count,
    uint32_t base_mod60,
    uint64_t class_mask60,
    uint64_t region_start,
    uint32_t slot_base);

/* Device pointer of row r in the row bitmap arena (NULL when unavailable). */
uint64_t *gpu_sieve_row_bitmap(gpu_sieve_ctx *ctx, uint32_t row);

/* Device ping-pong bitmap (buf 0/1) written by gpu_sieve_mark_from_base and
   gpu_sieve_mark_batch_from_bases; used by tests to compare the GPU bitmap
   against a CPU reference. */
uint64_t *gpu_sieve_pingpong_bitmap(gpu_sieve_ctx *ctx, int buf);

/* Size the extract candidate buffers for K-window MR batch accumulation. */
void gpu_sieve_set_extract_accum(gpu_sieve_ctx *ctx, uint32_t k);

/* Fixed per-window candidate capacity = stride of the deferred-count layout. */
void gpu_sieve_set_cand_cap(gpu_sieve_ctx *ctx, uint64_t per_window);
uint64_t gpu_sieve_cand_cap_per_window(const gpu_sieve_ctx *ctx);

/* Deferred per-window survivor counts: see the block comment above
   gpu_sieve_defer_prepare in gpu_sieve.cu.  One D2H + one stream sync per
   FLIGHT instead of per window. */
int gpu_sieve_defer_prepare(gpu_sieve_ctx *ctx, size_t windows);
int gpu_sieve_counts_request(gpu_sieve_ctx *ctx, size_t windows);
const unsigned int *gpu_sieve_counts_host(gpu_sieve_ctx *ctx);
int gpu_sieve_extract_pack_device_defer(gpu_sieve_ctx *ctx,
                                        uint64_t odd_interval_size,
                                        uint64_t first_odd_offset,
                                        uint64_t lo_odd,
                                        uint64_t hi_odd,
                                        int bitmap_buf,
                                        int cand_buf,
                                        const uint64_t *base_limbs,
                                        int active_limbs,
                                        uint64_t *host_offsets,
                                        uint32_t slot_base,
                                        int defer_index,
                                        uint32_t base_mod60,
                                        uint64_t class_mask60,
                                        uint64_t region_start);
/* Same, but reads an explicit device bitmap (a row-arena row from
   gpu_sieve_mark_rows_from_base) instead of a ping-pong bitmap. */
int gpu_sieve_extract_pack_device_defer_bitmap(gpu_sieve_ctx *ctx,
                                               const uint64_t *bitmap,
                                               uint64_t odd_interval_size,
                                               uint64_t first_odd_offset,
                                               uint64_t lo_odd,
                                               uint64_t hi_odd,
                                               int cand_buf,
                                               const uint64_t *base_limbs,
                                               int active_limbs,
                                               uint64_t *host_offsets,
                                               uint32_t slot_base,
                                               int defer_index,
                                               uint32_t base_mod60,
                                               uint64_t class_mask60,
                                               uint64_t region_start);

/* Pin a caller-owned host buffer for real async DMA (1 = pinned).  The gap-hunt
   fill copies survivor OFFSETS to host memory once per window and, in
   fill-pipeline mode, leaves those copies in flight; a pageable destination
   serialises them through the driver's staging path.  Costs `bytes` of
   non-pageable RAM, so it is a knob (GAP_HUNT_PIN_OFFSETS). */
int gpu_sieve_pin_host(void *ptr, size_t bytes);

/* Pin the candidate capacity to the caller's host-side allocation (total
   slots, i.e. per-window capacity x K; 0 = no limit).  The host candidate
   arrays are written by the same dense layout the device buffers use, so
   sizing both from one rule and pinning the device side to it makes an
   oversize extraction fail closed instead of overrunning the host array. */
void gpu_sieve_set_cand_cap_limit(gpu_sieve_ctx *ctx, uint64_t slots);

/* Fill-pipeline mode (opt-in, default off): the caller walks windows in a
   chain on this context's stream, marking window i and extracting it right
   after, and consumes results only at a flight boundary.  In this mode the
   mark call does NOT synchronize (its trailing stream sync is a pure host
   round trip in a chain) and the extract pays ONE stream sync per window
   instead of two (the offset copy stays in flight until the next sync), which
   measured as the two dominant bubbles of the --gap-hunt fill.  Requires:
   the caller's next GPU call is on this same stream, and a
   gpu_sieve_sync_stream() at every flight boundary before the host reads
   offsets/counts.  Every other caller keeps the synchronizing default. */
int gpu_sieve_set_fill_pipeline(gpu_sieve_ctx *ctx, int on);

/* Drain the sieve stream (deferred mark work and offset copies).  Mandatory at
   a fill-pipeline flight boundary. */
int gpu_sieve_sync_stream(gpu_sieve_ctx *ctx);

/* Folded PAIR mark: mark TWO consecutive walk windows in one round (window 0
   with fold offset `m_steps` into d_bitmap[0], window 1 with `m_steps + 1`
   into d_bitmap[1]), zeroing both bitmaps.  Each window carries its OWN
   geometry (odd_interval_sizeN / first_odd_offsetN): consecutive walk windows
   differ by the odd CRT step, so the base parity - and with it the offset and
   the odd-slot count - flips between them.  The residue/step tables are read
   ONCE per prime for both windows, which is what makes the --gap-hunt fill's
   two-window staging round cheaper than two single marks; it needs the same
   cached step table as the folded single-window mark (`m_steps + 1` must be
   within the fold limit).  Returns 1 on success, 0 fail-closed. */
int gpu_sieve_mark_pair_fold(gpu_sieve_ctx *ctx,
                             uint64_t odd_interval_size0,
                             uint64_t first_odd_offset0,
                             uint64_t odd_interval_size1,
                             uint64_t first_odd_offset1,
                             uint64_t m_steps,
                             const uint64_t *primes,
                             const uint64_t *inv_p,
                             size_t prime_count,
                             uint64_t chunk_slots);

/* Per-window candidate capacity the extract buffers start with for a given
   window geometry (max(4096, odd_interval/8), capped at the odd interval).
   The buffers hold SURVIVORS, not one slot per odd position, and the capacity
   is right-sized/grown at run time - use this only to budget or report VRAM
   up front.  Overridable with GPU_EXTRACT_CAND_CAP. */
uint64_t gpu_sieve_cand_cap_estimate(uint64_t max_odd_interval);

/* Free/total device memory in bytes on the context's device (0 on success,
   -1 on failure).  Used to size GPU_MR_BATCH/MINING_JUMP2_BATCH/GAP_HUNT_BATCH
   to the card at start-up instead of trusting a constant. */
int gpu_sieve_mem_info(gpu_sieve_ctx *ctx, size_t *free_bytes,
                       size_t *total_bytes);

/* Device AoS candidate buffer of ping-pong buf (0/1). */
uint64_t *gpu_sieve_candidate_buffer(gpu_sieve_ctx *ctx, int buf);

/* Device-side survivor offsets buffer (all extracted windows packed
   contiguously at their slot_base).  GAP_HUNT jump mode reads it directly
   on the GPU.  Scratch semantics: valid until the next extract into the
   same buffer. */
const uint64_t *gpu_sieve_device_offsets(gpu_sieve_ctx *ctx);

/* Batched variant for multiple windows that share odd interval geometry.
   base_offsets: array of per-window base offsets (window starts), length=batch_count.
   host_bitmaps: contiguous output buffer packed as [batch_count][bitmap_words],
                 where bitmap_words = ceil(odd_interval_size / 64).
   host_bitmaps_words is total host buffer capacity in 64-bit words and must be
                 >= batch_count * bitmap_words.
   Returns 1 on success, 0 on any CUDA or validation error (fail-closed). */
int gpu_sieve_mark_high_primes_batch(gpu_sieve_ctx *ctx,
                                     uint64_t odd_interval_size,
                                     uint64_t first_odd_offset,
                                     const uint64_t *base_offsets,
                                     size_t batch_count,
                                     const uint64_t *primes,
                                     const uint64_t *base_mod_p,
                                     size_t prime_count,
                                     uint64_t *host_bitmaps,
                                     size_t host_bitmaps_words);

/* Wall time of the last completed batch, including CUDA transfers and sync. */
uint64_t gpu_sieve_last_elapsed_us(const gpu_sieve_ctx *ctx);
/* Cumulative pure-kernel time of the mark and extract launches, measured with
   CUDA events and drained after the stream syncs those paths already perform.
   Non-zero only when GPU_SIEVE_TIMING=1 was set before gpu_sieve_init(). */
uint64_t gpu_sieve_accounted_mark_us(gpu_sieve_ctx *ctx);
uint64_t gpu_sieve_accounted_extract_us(gpu_sieve_ctx *ctx);
/* Cumulative time of the residue-preparation kernels (full base-mod-p
   reduction, one-step CRT increment and verification checks). */
uint64_t gpu_sieve_accounted_residues_us(gpu_sieve_ctx *ctx);
/* Device name for logging, empty string when unavailable. */
const char *gpu_sieve_device_name(const gpu_sieve_ctx *ctx);

/* Free GPU/host resources. Safe on NULL. */
void gpu_sieve_destroy(gpu_sieve_ctx *ctx);

#ifdef __cplusplus
}
#endif

#endif /* GPU_SIEVE_H */
