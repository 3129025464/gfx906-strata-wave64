// SPDX-License-Identifier: MIT
// Destructive only to this process's private HIP allocations. Needs two GPUs.
#include "strata/kernels/vega20_taps.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(expr) do { auto rc = (expr); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #expr, hipGetErrorString(rc)); std::exit(1); } } while (0)

static int direction(int from, int to) {
    int allowed = 0;
    CHECK(hipDeviceCanAccessPeer(&allowed, from, to));
    if (!allowed) { std::fprintf(stderr, "peer %d -> %d unavailable\n", from, to); return 1; }
    CHECK(hipSetDevice(from));
    CHECK(hipDeviceEnablePeerAccess(to, 0));
    hipStream_t tx, rx;
    hipEvent_t done;
    CHECK(hipStreamCreateWithFlags(&tx, hipStreamNonBlocking));
    CHECK(hipEventCreateWithFlags(&done, hipEventDisableTiming));
    CHECK(hipSetDevice(to));
    CHECK(hipStreamCreateWithFlags(&rx, hipStreamNonBlocking));
    std::mt19937 gen(906);
    int cases = 0;
    for (int rows : {1, 2, 3, 4, 6, 8, 16}) for (int width : {1, 63, 257, 3072, 5120, 6144, 12288}) {
        const size_t skip = width == 5120 ? 0 : width == 257 ? 3 : 32;
        const size_t stride = width == 5120 ? 12800 : 2 * width + 64;
        std::vector<uint32_t> in(rows * width), out(rows * stride), ref(rows * stride, 0xa5a5a5a5u);
        for (auto& x : in) x = gen();  // arbitrary bit patterns including NaNs
        for (int r = 0; r < rows; ++r) std::copy_n(in.begin() + r * width, width, ref.begin() + r * stride + skip);
        float *src, *dst;
        CHECK(hipSetDevice(to));
        CHECK(hipMalloc(reinterpret_cast<void**>(&dst), out.size() * 4));
        CHECK(hipMemsetAsync(dst, 0xa5, out.size() * 4, rx));
        CHECK(hipStreamSynchronize(rx));
        CHECK(hipSetDevice(from));
        CHECK(hipMalloc(reinterpret_cast<void**>(&src), in.size() * 4));
        CHECK(hipMemcpyAsync(src, in.data(), in.size() * 4, hipMemcpyHostToDevice, tx));
        auto send = [&](bool fused) {
            if (fused) {
                CHECK(strata::kernels::vega20_forward_taps(dst + skip, src, width, stride, rows, tx));
            } else {
                for (int r = 0; r < rows; ++r)
                    CHECK(hipMemcpyPeerAsync(dst + skip + r * stride, to, src + r * width, from, width * 4, tx));
            }
        };
        if (strata::kernels::vega20_forward_taps(dst, src, width, width-1, rows, tx) != hipErrorInvalidValue) return 1;
        send(true);
        CHECK(hipEventRecord(done, tx));
        CHECK(hipSetDevice(to));
        CHECK(hipStreamWaitEvent(rx, done, 0));
        CHECK(hipMemcpyAsync(out.data(), dst, out.size() * 4, hipMemcpyDeviceToHost, rx));
        CHECK(hipStreamSynchronize(rx));
        if (ref != out) { std::fprintf(stderr, "mismatch: %d -> %d width=%d rows=%d\n", from,to,width,rows); return 1; }
        ++cases;
        CHECK(hipSetDevice(from));
        if (width == 5120 && (rows == 2 || rows == 4 || rows == 6 || rows == 8)) {
            std::array<double,5> us[2];
            for (int b = 0; b < 5; ++b) for (int pass = 0; pass < 2; ++pass) {
                int mode = (b + pass) % 2;
                for (int i = 0; i < 10; ++i) send(mode);
                CHECK(hipStreamSynchronize(tx));
                auto t = std::chrono::steady_clock::now();
                for (int i = 0; i < 100; ++i) send(mode);
                CHECK(hipStreamSynchronize(tx));
                us[mode][b] = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now() - t).count()/100;
            }
            for (auto& v : us) std::sort(v.begin(), v.end());
            std::printf("%d -> %d rows=%d width=%d copy=%.3f fused=%.3f us\n",from,to,rows,width,us[0][2],us[1][2]);
        }
        CHECK(hipFree(src));
        CHECK(hipSetDevice(to));
        CHECK(hipFree(dst));
    }
    CHECK(hipStreamDestroy(rx));
    CHECK(hipSetDevice(from));
    CHECK(hipEventDestroy(done));
    CHECK(hipStreamDestroy(tx));
    CHECK(hipDeviceDisablePeerAccess(to));
    std::printf("%d -> %d: %d bitwise cases passed\n", from,to,cases);
    return 0;
}
int main() {
    int count = 0;
    CHECK(hipGetDeviceCount(&count));
    if (count != 2) { std::fprintf(stderr, "Select two cards with HIP_VISIBLE_DEVICES\n"); return 2; }
    return direction(0, 1) || direction(1, 0);
}
