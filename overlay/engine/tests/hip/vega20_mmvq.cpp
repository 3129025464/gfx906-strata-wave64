// SPDX-License-Identifier: MIT
// Compare to the regular exact HIP entry, with no model, repacking or host BLAS.
#include "vega20_mmvq.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace w = k::vega20;
#define HIP(call) do { auto rc = (call); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(rc)); std::exit(2); } } while (0)

namespace {
hipStream_t stream;
std::mt19937 rng(906);
struct Buf {
    unsigned char* p = nullptr;
    explicit Buf(size_t n) { HIP(hipMalloc((void**)&p, n)); }
    Buf(const Buf&) = delete;
    ~Buf() { HIP(hipFree(p)); }
    void fill(int bytes, size_t n, int skew) {
        std::vector<unsigned char> h(bytes * n);
        for (auto& b : h) b = static_cast<unsigned char>(rng());
        for (size_t i = 0; i < n; ++i) {
            // Nontrivial finite half scales with both signs. Q8_1.ds.y is not used.
            const unsigned short scale = (rng() & 0x8000) | (0x1800 + (rng() % 0x2000));
            std::memcpy(h.data() + bytes * i, &scale, 2);
        }
        HIP(hipMemcpy(p + skew, h.data(), h.size(), hipMemcpyHostToDevice));
    }
};

void test(int width, int rows, int cols, int skew, bool bench) {
    const size_t nw = size_t(width / 32) * rows, nx = size_t(width / 32) * cols;
    const size_t n = size_t(rows) * cols + 2;
    Buf weights(nw * 34 + skew), x(nx * 36), ref(n * 4), out(n * 4);
    weights.fill(34, nw, skew);
    // The public entry requires a four-byte-aligned base. Keep a second
    // aligned copy for its reference on the half-aligned stress cases.
    Buf aligned(skew ? nw * 34 : 4);
    if (skew) HIP(hipMemcpy(aligned.p, weights.p + skew, nw * 34, hipMemcpyDeviceToDevice));
    x.fill(36, nx, 0);
    HIP(hipMemsetAsync(ref.p, 0xa5, n * 4, stream));
    HIP(hipMemsetAsync(out.p, 0xa5, n * 4, stream));
    const auto launch = [&](bool native) {
        auto f = native ? w::q8_mmvq : k::native_q8_0_mmvq;
        f(!native && skew ? aligned.p : weights.p + skew, x.p, reinterpret_cast<float*>(native ? out.p : ref.p) + 1,
          width, rows, cols, stream);
    };
    launch(false); launch(true);
    HIP(hipGetLastError()); HIP(hipStreamSynchronize(stream));
    std::vector<unsigned> a(n), b(n);
    HIP(hipMemcpy(a.data(), ref.p, n * 4, hipMemcpyDeviceToHost));
    HIP(hipMemcpy(b.data(), out.p, n * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) {
        const bool guard = i == 0 || i + 1 == n;
        if (a[i] != b[i] || (guard ? b[i] != 0xa5a5a5a5u : b[i] == 0xa5a5a5a5u)) {
            std::fprintf(stderr,"FAIL %dx%d c=%d skew=%d i=%zu %08x != %08x\n",width,rows,cols,skew,i,a[i],b[i]);
            std::exit(1);
        }
    }
    if (!bench) return;
    hipEvent_t start, stop;
    HIP(hipEventCreate(&start)); HIP(hipEventCreate(&stop));
    const auto time_us = [&](bool native) {
        for (int i = 0; i < 10; ++i) launch(native);
        HIP(hipEventRecord(start, stream));
        for (int i = 0; i < 100; ++i) launch(native);
        HIP(hipEventRecord(stop, stream)); HIP(hipEventSynchronize(stop));
        float ms; HIP(hipEventElapsedTime(&ms, start, stop));
        return ms * 10.f;
    };
    std::array<float, 7> t[2];
    for (int i = 0; i < 7; ++i) for (int j : {i & 1, 1 - (i & 1)}) t[j][i] = time_us(j);
    for (auto& v : t) std::sort(v.begin(), v.end());
    std::printf("Q8 %dx%d c=%d generic=%.2fus wave64=%.2fus ratio=%.3fx\n",width,rows,cols,t[0][3],t[1][3],t[0][3]/t[1][3]);
    HIP(hipEventDestroy(start)); HIP(hipEventDestroy(stop));
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--dispatch")) {
        setenv("STRATA_TSUM", "1", 1);
        setenv("STRATA_W64_Q8", "auto", 1);
        setenv("STRATA_VEGA20_W64", "1", 1);
        if (!w::q8_enabled(640, 2560, 1) || !w::q8_enabled(2560, 640, 5) ||
            !w::q8_enabled(6144, 2560, 3) || w::q8_enabled(2560, 248320, 3) ||
            w::q8_enabled(640, 2560, 4) || w::q8_enabled(6144, 2560, 6) ||
            w::q8_enabled(2560, 640, 9) || w::q8_enabled(2560, 640, 0) ||
            w::q8_enabled(1024, 2560, 3)) return 1;
        std::puts("PASS gfx906 tuned dispatch and fallback");
        return 0;
    }
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    if (argc != 1 && !bench) return 2;
    setenv("STRATA_W64_Q8", "0", 1); // ensure the reference never calls the candidate
    HIP(hipSetDevice(0)); HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    k::native_mmvq_set_multi_exact(true);
    if (w::q8_enabled(2560, 640, 1)) return 1;
    for (int width : {640, 2560, 6144}) for (int cols = 1; cols <= 8; ++cols)
        for (int skew : {0, 2}) test(width, skew ? 67 : 8, cols, skew, false);
    if (bench) for (int cols = 1; cols <= 8; ++cols) {
        for (int rows : {512, 640, 6144, 10240, 12288}) test(2560, rows, cols, 0, true);
        for (int width : {640, 6144}) test(width, 2560, cols, 0, true);
    }
    HIP(hipStreamDestroy(stream));
    std::puts("PASS gfx906 Q8_0 x Q8_1 Wave64: 48 bitwise comparisons + output guards");
}
