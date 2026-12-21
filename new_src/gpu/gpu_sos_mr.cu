/*
 * Copyright (C) 2026  GapMiner V2 contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

/* gpu_sos_mr.cu — translation unit for the SOS MR kernel.
 *
 * Its own file so the generated core (new_src/gpu/sos40_generated.cuh, 17,790
 * inline PTX instructions) is compiled exactly once, independently of the CGBN
 * templates in gpu_fermat.cu: this unit builds in ~3.5 s on its own, so an
 * ordinary edit to the CGBN MR kernel or to the miner never re-runs it, and the
 * SOS core can be regenerated without touching anything else (measured
 * 2026-12-14 on the dev host with nvcc 12.4).
 *
 * Everything arithmetic lives in gpu_sos_mr.cuh; do not add second copies of it
 * here.  Regenerate the core with
 *   python3 tools/gen-sos.py new_src/gpu/sos40_generated.cuh 40
 * and re-verify with ./bin/test_gpu_fermat before deploying.
 */

#include <cuda_runtime.h>
#include <stdint.h>

#include "gpu_sos_mr.cuh"

extern "C" cudaError_t gp_sos_launch_fermat(const uint64_t *d_cands,
                                            const uint64_t *d_cands_soa,
                                            uint8_t *d_results,
                                            uint32_t count,
                                            int use_soa_layout,
                                            cudaStream_t stream)
{
    return gp_sos_launch_impl(d_cands, d_cands_soa, d_results, count,
                              use_soa_layout, stream);
}
