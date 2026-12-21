// SPDX-License-Identifier: MIT
// Vega 20, ordinary HIP backend. GGUF Q8_0 weights x the engine's Q8_1 columns.
#include "vega20_mmvq.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "strata/hip_compat/intrinsics.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if !defined(STRATA_VEGA20_HIP) || !defined(__HIP_PLATFORM_AMD__)
#error Vega20 MMVQ is only built by the dedicated HIP target
#endif
#if defined(__HIP_DEVICE_COMPILE__) && (!defined(__gfx906__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 64))
#error Vega20 MMVQ requires a native gfx906 Wave64 code object
#endif

namespace strata::kernels::vega20 {
namespace {
constexpr int Wave = 64, Waves = 4;
struct Weight { __half d; int8_t qs[32]; };
struct Input { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(Weight) == 34 && alignof(Weight) == 2);
static_assert(sizeof(Input) == 36 && alignof(Input) == 4);

// Successive GGUF weight blocks alternate between offsets 0 and 2 mod 4.
// Do not turn the scale or the payload into a misaligned int*.
__device__ __forceinline__ int word(const int8_t* p) {
    int v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

template<int Cols>
__device__ __forceinline__ void add_block(const Weight* __restrict__ w, const Input* __restrict__ x,
                                            int block, int off, int stride, float (&sum)[Cols]) {
    const int a = word(w[block].qs + off), b = word(w[block].qs + off + 4);
    const float scale = __half2float(w[block].d);
#pragma unroll
    for (int j = 0; j < Cols; ++j) {
        const Input& q = x[j * stride + block];
        int dot = hip_compat::dp4a(a, word(q.qs + off), 0);
        dot = hip_compat::dp4a(b, word(q.qs + off + 4), dot);
        sum[j] += scale * __low2float(q.ds) * float(dot);
    }
}

// A single physical wave owns a row. Keep the two 64-lane banks separate:
// the generic exact kernel has 128 logical accumulators, NOT 64. Folding
// them before the block loop finishes would change FP32 round-off.
template<int Cols>
__global__ void __launch_bounds__(Wave * Waves) vega20_q8_w64(
    const Weight* __restrict__ w, const Input* __restrict__ x, float* __restrict__ y,
    int blocks, int rows) {
    const int row = int(blockIdx.x) * Waves + int(threadIdx.x) / Wave;
    if (row >= rows) return; // uniform for all 64 lanes, including the last partial CTA
    const int lane = int(threadIdx.x) % Wave, off = 8 * (lane & 3);
    w += std::size_t(row) * blocks;
    float lo[Cols] = {}, hi[Cols] = {};
    for (int b = lane / 4; b < blocks; b += 32) {
        add_block(w, x, b, off, blocks, lo);
        if (b + 16 < blocks) add_block(w, x, b + 16, off, blocks, hi);
    }
#pragma unroll
    for (int j = 0; j < Cols; ++j) {
        // lane i < 32 combines (((i + i+32) + i+64) + i+96), in that order.
        float s = lo[j] + __shfl_xor(lo[j], 32, Wave);
        s += hi[j];
        s += __shfl_xor(hi[j], 32, Wave);
#pragma unroll
        for (int d = 16; d; d >>= 1) s += __shfl_xor(s, d, Wave);
        if (!lane) y[std::size_t(j) * rows + row] = s;
    }
}

bool supported(int k, int rows, int cols) {
    return rows > 0 && (k == 640 || k == 2560 || k == 6144) && cols >= 1 && cols <= 8;
}

enum class Mode { Off, Tuned, All };
Mode mode() {
    const char* master = std::getenv("STRATA_VEGA20_W64");
    if (master && !std::strcmp(master, "0")) return Mode::Off;
    const char* q8 = std::getenv("STRATA_W64_Q8");
    if (q8 && !std::strcmp(q8, "1")) return Mode::All; // explicit benchmarking only
    if (q8 && std::strcmp(q8, "auto")) return Mode::Off;
    const char* tsum = std::getenv("STRATA_TSUM");
    return tsum && !std::strcmp(tsum, "1") ? Mode::Tuned : Mode::Off;
}

// Conservative table for Flash-Next. Only routes with >5% margin on BOTH
// cards across three sweeps against the exact STRATA_TSUM=1 implementation.
// No extrapolation to the vocabulary head, other models' shapes or wide prefill.
bool tuned(int k, int rows, int cols) {
    if (k == 640 && rows == 2560) return cols <= 3;
    if (k == 6144 && rows == 2560) return cols == 3 || cols == 5 || cols >= 7;
    if (k != 2560 || (rows != 512 && rows != 640 && rows != 6144 && rows != 10240 && rows != 12288))
        return false;
    return cols == 3 || cols == 5 || (cols == 6 && rows != 512) || cols >= 7;
}
} // namespace

bool q8_enabled(int k, int rows, int cols) {
    static const Mode policy = mode();
    return policy != Mode::Off && supported(k, rows, cols) && (policy == Mode::All || tuned(k, rows, cols));
}

void q8_mmvq(const void* w, const void* x, float* y, int k, int rows, int cols, void* stream) {
    if (!supported(k, rows, cols)) throw std::invalid_argument("unsupported Vega20 Q8 MMVQ shape");
    static const bool traced = [=] {
        const char* trace = std::getenv("STRATA_VEGA20_TRACE");
        if (trace && !std::strcmp(trace, "1"))
            std::fprintf(stderr, "strata gfx906: Wave64 Q8_0 MMVQ first dispatch K=%d rows=%d cols=%d\n", k, rows, cols);
        return true;
    }();
    (void)traced;
    const unsigned grid = (unsigned(rows) + Waves - 1) / Waves;
    const auto s = static_cast<hipStream_t>(stream);
#define Q8_CASE(N) case N: vega20_q8_w64<N><<<grid, Wave * Waves, 0, s>>>( \
    static_cast<const Weight*>(w), static_cast<const Input*>(x), y, k / 32, rows); break
    switch (cols) {
        Q8_CASE(1); Q8_CASE(2); Q8_CASE(3); Q8_CASE(4);
        Q8_CASE(5); Q8_CASE(6); Q8_CASE(7); Q8_CASE(8);
    }
#undef Q8_CASE
}
} // namespace strata::kernels::vega20
