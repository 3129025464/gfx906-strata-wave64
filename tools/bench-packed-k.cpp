// Synthetic Q3_K experts with Q5_0 and Q5_1 down projections. Pipe binary output to sha256sum.
// Use the same seed, shapes and inputs on both builds. Timing values in us are p2/7, median, p6/7.
#include "strata/kernels/iq_kernels.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include <unistd.h>

namespace k = strata::kernels;
namespace {
constexpr int H = 2560, FF = 640, batch = 32, cols = 4;
[[noreturn]] void fail(const char* why) {
    std::fprintf(stderr, "Synthetic Q3_K check failed: %s\n", why);
    std::exit(1);
}
void ck(hipError_t e) { if (e != hipSuccess) fail(hipGetErrorString(e)); }

template<class T> struct Gpu {
    T* p = nullptr;
    size_t size;
    explicit Gpu(size_t n) : size(n * sizeof(T)) {
        ck(hipMalloc(reinterpret_cast<void**>(&p), size + 256));
        ck(hipMemset(p, 0, size + 256));
    }
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;
    ~Gpu() { ck(hipFree(p)); }
    void copy(const T* src) { ck(hipMemcpy(p, src, size, hipMemcpyHostToDevice)); }
};

void run_case(int down, std::mt19937& rng, bool mixed) {
    constexpr int gu=11;
    if (!k::native_expert_supported(gu,down,H,FF)) fail("unsupported Q3_K layout");
    const auto layout = k::native_expert_layout(gu, down, H, FF);
    const size_t bytes = layout.bytes;
    if (!bytes || bytes > (8u << 20) || !layout.up_off ||
        layout.down_off != layout.up_off * 2 || layout.down_off >= bytes || layout.tail_off ||
        layout.gu_nib || layout.had_block || layout.up_off % 110 ||
        (bytes - layout.down_off) % (down == 6 ? 22 : 24)) fail("unsupported expert layout");

    std::vector<uint8_t> host(bytes * batch);
    Gpu<uint8_t> blobs(host.size()), quant(cols * (H / 32) * 36);
    Gpu<unsigned long long> address(batch);
    Gpu<int32_t> begin(batch + 1), count(1), dst(batch * cols), token(batch * cols);
    Gpu<float> input(H * cols);
    std::vector<unsigned long long> pointers(batch);
    for (int g = 0; g < batch; ++g) pointers[g] = reinterpret_cast<uintptr_t>(blobs.p + g * bytes);
    address.copy(pointers.data());
    std::vector<float> x(H * cols);
    for (float& v : x) v = (static_cast<int>(rng() & 0xffff) - 32768) / 32768.0f;
    input.copy(x.data());
    k::quantize_q8_1_rows(input.p, cols, H, quant.p, nullptr);
    ck(hipGetLastError());
    Gpu<uint8_t> scratch(k::native_expert_scratch_bytes(batch * cols, FF));
    Gpu<float> out((batch * cols + 1) * H);
    std::vector<int32_t> starts(batch + 1), indices(batch * cols), tokens(batch * cols);
    std::iota(indices.begin(), indices.end(), 0);
    dst.copy(indices.data());
    {
        for(auto& q:host) q=static_cast<uint8_t>(rng());
        auto scale = [&](size_t i) {
            const uint16_t v = uint16_t((rng() & 0x83ffu) | 0x1800u);
            std::memcpy(&host[i],&v,2);
        };
        for(int g=0;g<batch;g++) {
            size_t begin=g*bytes;
            for(size_t i=0; i<layout.down_off; i+=110) scale(begin+i+108);
            for(size_t i=layout.down_off;i<bytes;i+=(down==6 ? 22:24)) {
                scale(begin+i);
                if (down==7) scale(begin+i+2);
            }
        }
        blobs.copy(host.data());
        for (int width : {1, 2, 3, cols}) {
            // Top-10 fixture: four shared experts and six private ones per token.
            // The overlap is synthetic, not a claim about runtime routing.
            const int32_t groups = mixed ? 4 + 6 * width : batch;
            count.copy(&groups);
            for (int g = 0; g <= groups; ++g)
                starts[g] = mixed && g > 4 ? 4 * width + g - 4 : g * width;
            begin.copy(starts.data());
            for (size_t j = 0; j < tokens.size(); ++j) tokens[j] = j % width;
            token.copy(tokens.data());
            const int n = starts[groups];
            ck(hipMemset(out.p, 0xff, out.size));
            ck(hipMemset(scratch.p, 0, scratch.size));
            auto launch = [&] {
                k::native_expert_grouped(layout, address.p, begin.p, count.p, dst.p, token.p, groups, n,
                                         quant.p, scratch.p, out.p, nullptr);
                ck(hipGetLastError());
            };
            for(int i=0;i<20;++i) launch();
            hipEvent_t e0,e1;
            ck(hipEventCreate(&e0)); ck(hipEventCreate(&e1));
            constexpr int iters=128;
            std::vector<float> us;
            for(int k=0;k<7;++k) {
                ck(hipEventRecord(e0,nullptr));
                for(int i=0;i<iters;++i) launch();
                ck(hipEventRecord(e1,nullptr));
                ck(hipEventSynchronize(e1));
                float ms=0;ck(hipEventElapsedTime(&ms,e0,e1));
                us.push_back(1000*ms/iters);
            }
            ck(hipEventDestroy(e0));ck(hipEventDestroy(e1));
            std::sort(us.begin(),us.end());
            std::fprintf(stderr,"q3_%d_w%d %.3f %.3f %.3f\n",down,width,us[1],us[3],us[5]);
            ck(hipDeviceSynchronize());
            std::vector<float> result((n + 1) * H);
            ck(hipMemcpy(result.data(), out.p, result.size() * sizeof(float), hipMemcpyDeviceToHost));
            const auto end = result.begin() + n * H;
            if (!std::all_of(result.begin(), end, [](float v) { return std::isfinite(v); })) fail("missing or non-finite result");
            const auto* guard = reinterpret_cast<const uint8_t*>(result.data() + n * H);
            if (!std::all_of(guard, guard + H * sizeof(float), [](uint8_t b) { return b == 0xff; })) fail("guard row modified");
            if (std::fwrite(result.data(), sizeof(float), n * H, stdout) != size_t(n * H)) fail("write");
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool mixed = argc == 2 && !std::strcmp(argv[1], "--mixed");
    if (argc != 1 && !mixed) fail("usage: bench-packed-k [--mixed] | sha256sum");
    if (isatty(STDOUT_FILENO)) fail("pipe output to sha256sum");
    ck(hipSetDevice(0));
    k::native_expert_set_mode(8, 0);
    k::native_expert_set_expdec(0);
    std::mt19937 rng(906);
    for(int down:{6,7}) run_case(down,rng,mixed);
    return std::fflush(stdout)!=0;
}
