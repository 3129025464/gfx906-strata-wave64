// SPDX-License-Identifier: MIT
// gfx906: independent 64-lane kernels for the regular Strata HIP backend.
// The softmax rounding contract is from Strata's router_top10.cu (see LICENSE).
#include "vega20_native.hpp"
#include "strata/kernels/dflash2.hpp"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if !defined(STRATA_VEGA20_HIP) || !defined(__HIP_PLATFORM_AMD__)
#error This translation unit is only for the Vega20 HIP build
#endif
#if defined(__HIP_DEVICE_COMPILE__) && (!defined(__gfx906__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 64))
#error Vega20 selection kernels require a native gfx906 Wave64 code object
#endif

namespace strata::kernels::vega20 {
namespace {
constexpr int W = 64;
constexpr int K = kDf2TopK;
static_assert(kDf2TopBlocks == W && K == 16);
constexpr int none = 0x7fffffff;
struct Pick { float value; int index; };

__device__ __forceinline__ Pick best(Pick a, Pick b) {
    return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}
// All 64 lanes participate, including tail lanes. The first XOR exchanges
// candidates between the low and high halves of the *same* physical wave.
__device__ __forceinline__ Pick winner(Pick p) {
#pragma unroll
    for (int d = W / 2; d; d >>= 1) {
        Pick q{__shfl_xor(p.value, d, W), __shfl_xor(p.index, d, W)};
        p = best(p, q);
    }
    return p;
}

// Flash-Next and Qwen 3.6 use a different FP32 contract (native_router.cu,
// derived from ggml; see NOTICE). Preserve its 32 ordered accumulators:
// lane i and i+32 supply even and odd terms respectively. Exchange before
// each addition, NOT after accumulating the two subsequences. Both halves
// then have identical copies. Selection operates on all 64 distinct lanes.
__device__ __forceinline__ float fold_paired(float sum) {
#pragma unroll
    for (int d=16; d; d>>=1) sum += __shfl_xor(sum, d, W);
    return sum;
}
template<int Experts, int Top>
__global__ void __launch_bounds__(64) vega20_pinned_w64(const float* logits, int* ids, float* weights) {
    constexpr int Count = Experts / W;
    const int lane = threadIdx.x;
    logits += size_t(blockIdx.x) * Experts;
    ids += size_t(blockIdx.x) * Top;
    weights += size_t(blockIdx.x) * Top;
    float v[Count], mx = -INFINITY;
#pragma unroll
    for (int j=0; j<Count; ++j) {
        v[j] = logits[lane + W*j];
        mx = fmaxf(mx, v[j]);
    }
#pragma unroll
    for (int d=32; d; d>>=1) mx = fmaxf(mx, __shfl_xor(mx, d, W));
    float sum = 0.0f;
#pragma unroll
    for (int j=0; j<Count; ++j) {
        v[j] = expf(v[j] - mx);
        const float partner = __shfl_xor(v[j], 32, W);
        sum += lane < 32 ? v[j] : partner;
        sum += lane < 32 ? partner : v[j];
    }
    const float inv = 1.0f / fold_paired(sum);
#pragma unroll
    for (int j=0; j<Count; ++j) {
        v[j] *= inv;
        if (isnan(v[j])) v[j] = -FLT_MAX;
    }
    float selected = 0, subtotal = 0;
    int id = 0;
    for (int r=0; r<Top; ++r) {
        Pick p{v[0], lane};
#pragma unroll
        for (int j=1; j<Count; ++j) if (v[j] > p.value) p = {v[j], lane + W*j};
        p = winner(p);
        // The denominator groups by original expert modulo 32, not by rank.
        if ((lane & 31) == (p.index & 31)) subtotal += p.value;
        if (r == lane) { selected = p.value; id = p.index; }
#pragma unroll
        for (int j=0; j<Count; ++j) if (p.index == lane + W*j) v[j] = -INFINITY;
    }
    const float scale = 1.0f / fmaxf(fold_paired(subtotal), 0x1p-14f);
    if (lane < Top) { ids[lane] = id; weights[lane] = selected * scale; }
}

// One token per physical wave. Each lane owns at most eight experts. The
// positive sum's bracket is conservative for <=512 terms (as in S6). If its
// endpoints round differently, repeat the exact ascending FP64 sum in LDS.
template<bool Serial>
__global__ void __launch_bounds__(64) vega20_router_w64(const float* logits, int experts, int k, int* ids, float* weights) {
    __shared__ double ordered[512];
    const int lane = threadIdx.x;
    logits += size_t(blockIdx.x) * experts;
    ids += size_t(blockIdx.x) * k;
    weights += size_t(blockIdx.x) * k;
    float v[8], mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i = lane + W * j;
        v[j] = i < experts ? logits[i] : -INFINITY;
        mx = fmaxf(mx, v[j]);
    }
#pragma unroll
    for (int d = 32; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d, W));
    double e[8], sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        e[j] = lane + j * W < experts ? exp(double(v[j]) - double(mx)) : 0.0;
        sum += e[j];
    }
#pragma unroll
    for (int d = 32; d; d >>= 1) sum += __shfl_xor(sum, d, W);
    float inv = float(1.0 / (sum * (1.0 + 0x1p-40)));
    const float upper = float(1.0 / (sum * (1.0 - 0x1p-40)));
    if (Serial || !(sum >= 1.0 && sum < 1e300 && inv == upper)) {
#pragma unroll
        for (int j = 0; j < 8; ++j) ordered[lane + j * W] = e[j];
        __syncthreads();
        if (lane == 0) {
            double exact = 0.0;
            for (int i = 0; i < experts; ++i) exact += ordered[i];
            inv = float(1.0 / exact);
        }
        inv = __shfl(inv, 0, W);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = lane + j * W < experts ? float(e[j] * inv) : -INFINITY;
    Pick mine{0, none};
    double scale = 0;
    for (int r = 0; r < k; ++r) {
        Pick p{-INFINITY, none};
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (v[j] > p.value) p = {v[j], lane + W * j};
        p = winner(p);
        // A NaN softmax leaves the id slots untouched. The portable path
        // still normalizes their pre-existing weights in ascending rank order.
        if (p.index == none) p.value = weights[r];
        if (r == lane) mine = p;
        scale += double(p.value);
#pragma unroll
        for (int j = 0; j < 8; ++j) if (p.index == lane + W * j) v[j] = -INFINITY;
    }
    if (lane < k) {
        if (mine.index != none) ids[lane] = mine.index;
        weights[lane] = float(double(mine.value) / fmax(scale, 0x1p-14));
    }
}

// Transpose the scratch layout to [row, rank, chunk], without changing the
// caller's allocation. A wave selects each sorted list, no block barriers.
template<int Items>
__global__ void __launch_bounds__(64) vega20_draft_part_w64(const float* logits, int n, float* values, int* indices) {
    const int lane = threadIdx.x, chunk = blockIdx.x, row = blockIdx.y;
    const int span = (n + W - 1) / W, start = chunk * span;
    const int count = min(span, n - start);
    float v[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = lane + j * W;
        v[j] = i < count ? logits[size_t(row) * n + start + i] : -INFINITY;
    }
    Pick mine{-INFINITY, none};
    for (int r = 0; r < K; ++r) {
        Pick p{-INFINITY, none};
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (v[j] > p.value) p = {v[j], lane + W * j};
        p = winner(p);
        if (lane == r) mine = p;
#pragma unroll
        for (int j = 0; j < Items; ++j) if (p.index == lane + W * j) v[j] = -INFINITY;
    }
    if (lane < K) {
        const size_t off = (size_t(row) * K + lane) * W + chunk;
        values[off] = mine.value;
        indices[off] = mine.index == none ? -1 : start + mine.index;
    }
}

// Each lane owns a sorted list. Only the previous winner must advance.
// Break ties on the original vocabulary index, never the remapped token.
__global__ void __launch_bounds__(64) vega20_draft_merge_w64(const float* values, const int* indices, const int* map,
                                       float* output, int* tokens) {
    const int lane = threadIdx.x;
    const size_t base = size_t(blockIdx.x) * K * W + lane;
    Pick list[K];
#pragma unroll
    for (int j = 0; j < K; ++j) list[j] = {values[base + j * W], indices[base + j * W]};
    Pick mine{-INFINITY, -1};
    for (int r = 0; r < K; ++r) {
        const Pick p = winner(list[0]);
        if (lane == r) mine = p;
        const bool pop = list[0].index == p.index;
#pragma unroll
        for (int j = 0; j < K - 1; ++j) if (pop) list[j] = list[j + 1];
        if (pop) list[K - 1] = {-INFINITY, -1};
    }
    if (lane < K) {
        const size_t off = size_t(blockIdx.x) * K + lane;
        output[off] = mine.value;
        tokens[off] = mine.index < 0 ? 0 : (map ? map[mine.index] : mine.index);
    }
}

// Penalty-free greedy rows. Four independent loads per thread, then only
// one pair per wave in shared memory. No additional graph or scratch state.
__global__ void vega20_greedy_w64(const float* logits, int n, int* ids) {
    constexpr int threads = 1024;
    __shared__ Pick partial[threads / W];
    const int tid = threadIdx.x, lane = tid & 63;
    logits += size_t(blockIdx.x) * n;
    Pick p{-INFINITY, none};
    for (int base = tid; base < n; base += 4 * threads) {
        float a[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = base + threads*j < n ? logits[base + threads*j] : -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) if (a[j] > p.value) p = {a[j], base + threads*j};
    }
    p = winner(p);
    if (!lane) partial[tid / W] = p;
    __syncthreads();
    if (tid < W) {
        p = winner(lane < threads/W ? partial[lane] : Pick{-INFINITY, none});
        if (!lane) ids[blockIdx.x] = p.index == none ? 0 : p.index;
    }
}

bool flag(const char* name, bool fallback = true) {
    const char* s = std::getenv(name);
    return s ? std::strcmp(s, "1") == 0 : fallback;
}
void trace(const char* op) {
    if (flag("STRATA_VEGA20_TRACE", false))
        std::fprintf(stderr, "Vega20 native Wave64 dispatch: %s\n", op);
}
} // namespace

bool router_enabled() {
    static const bool on = flag("STRATA_VEGA20_W64") && flag("STRATA_W64_ROUTER");
    return on;
}
bool draft_enabled() {
    static const bool on = flag("STRATA_VEGA20_W64") && flag("STRATA_W64_DF2");
    return on;
}
bool greedy_enabled() {
    static const bool on = flag("STRATA_VEGA20_W64") && flag("STRATA_W64_GREEDY");
    return on;
}
void pinned(const float* logits, int rows, int experts, int* ids, float* weights, void* stream) {
    [[maybe_unused]] static const int once = (trace("pinned-router-fp32"), 0);
    if (experts == 512) vega20_pinned_w64<512,10><<<rows, W, 0, (hipStream_t)stream>>>(logits, ids, weights);
    else vega20_pinned_w64<256,8><<<rows, W, 0, (hipStream_t)stream>>>(logits, ids, weights);
}
void router(const float* logits, int rows, int experts, int k, int* ids, float* weights, void* stream, bool serial) {
    [[maybe_unused]] static const int once = (trace("router"), 0);
    if (serial) vega20_router_w64<true><<<rows, W, 0, (hipStream_t)stream>>>(logits, experts, k, ids, weights);
    else vega20_router_w64<false><<<rows, W, 0, (hipStream_t)stream>>>(logits, experts, k, ids, weights);
}
void draft(const float* logits, int n, const int32_t* map, int rows, uint32_t* scratch,
           float* values, int32_t* tokens, void* stream) {
    [[maybe_unused]] static const int once = (trace("df2-part+merge"), 0);
    auto cv = reinterpret_cast<float*>(scratch);
    auto ci = reinterpret_cast<int*>(scratch + size_t(rows) * W * K);
    const dim3 grid(W, rows);
    if (n <= 65536) vega20_draft_part_w64<16><<<grid, W, 0, (hipStream_t)stream>>>(logits, n, cv, ci);
    else vega20_draft_part_w64<32><<<grid, W, 0, (hipStream_t)stream>>>(logits, n, cv, ci);
    vega20_draft_merge_w64<<<rows, W, 0, (hipStream_t)stream>>>(cv, ci, map, values, tokens);
}
void greedy(const float* logits, int rows, int n, int* ids, void* stream) {
    [[maybe_unused]] static const int once = (trace("greedy"), 0);
    vega20_greedy_w64<<<rows, 1024, 0, (hipStream_t)stream>>>(logits, n, ids);
}
} // namespace strata::kernels::vega20
