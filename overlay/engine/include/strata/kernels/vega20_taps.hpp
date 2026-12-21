// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime_api.h>
#include <cstddef>

namespace strata::kernels {
// dst points at the first owned tap, not necessarily the beginning of a row.
// The caller owns both allocations, peer enablement and stream dependencies.
hipError_t vega20_forward_taps(float* dst, const float* src, size_t width,
                               size_t stride, int rows, hipStream_t stream);
}  // namespace strata::kernels
