// SPDX-License-Identifier: MIT
#include "strata/kernels/vega20_taps.hpp"
#include <hip/hip_runtime.h>

namespace strata::kernels {
namespace {
// Send the first stage's contiguous slice of every draft row in a single
// dispatch. Do not touch the other stage's slots or assume vector alignment.
__global__ void vega20_taps_w64(float* __restrict__ dst, const float* __restrict__ src,
                                size_t width, size_t stride) {
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col < width) {
        const size_t row = blockIdx.y;
        __builtin_memcpy(dst + row * stride + col, src + row * width + col, sizeof(float));
        __threadfence_system();
    }
}
}  // namespace

hipError_t vega20_forward_taps(float* dst, const float* src, size_t width,
                               size_t stride, int rows, hipStream_t stream) {
    if (!dst || !src || !width || width > stride || stride > (1u << 24) || rows < 1 || rows > 16)
        return hipErrorInvalidValue;
    constexpr unsigned threads = 256;
    const dim3 grid(unsigned((width + threads - 1) / threads), unsigned(rows));
    void* args[] = {&dst, &src, &width, &stride};
    return hipLaunchKernel(reinterpret_cast<const void*>(vega20_taps_w64), grid, dim3(threads), args, 0, stream);
}
}  // namespace strata::kernels
