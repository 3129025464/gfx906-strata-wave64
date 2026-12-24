// No model load, no GPU context. stdin: tools/sample-experts.py output.
// Default: check grouped and invariant rows against one-token calls, and
// emit all checked floats on stdout for cross-binary comparison. --bench:
// timings only (ns across 48 experts, excludes quantization and fixture I/O).
// --pool: sampled FP32 outputs on stdout, median and p95 ns on stderr.
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::kernels::cpu;
using Clock = std::chrono::steady_clock;
constexpr int D = 2560, F = 640, T = 5;
static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

struct Expert {
    NativeFmt fmt;
    std::vector<uint8_t> weights;
};

// Like the server, use the real worker pool. Shapes below model different
// amounts of sharing, not a recorded routing trace. Time the pool only.
// The inputs are from 45 different layers with the same Q3_K / Q5_0 layout.
static void pool_test(const std::array<Expert, 48>& layers) {
    constexpr int N = 8, Steps = 64;
    std::vector<const Expert*> e;
    for (const auto& item : layers) if (item.fmt.d_type == 6) e.push_back(&item);
    const auto& fmt = e.front()->fmt;
    std::mt19937 rng(172);
    alignas(64) uint8_t x[4][kNativeActBytes];
    std::vector<float> output(N * 4 * D);
    for (auto& a : x) {
        float input[D];
        for (float& v : input) v = float(int(rng() % 16385) - 8192) / 8192.f;
        native_quant_act(fmt, input, a);
    }
    ExpertPool pool(16, true, true);
    constexpr int loads[3][N] = {{1,1,1,1}, {1,1,1,1,1,2,2,3}, {1,1,1,1,2,2,3,4}};
    for (int phase = 0; phase < 3; ++phase) {
        ExpertJobMulti jobs[N]{};
        int nj = 0;
        for (int width : loads[phase]) {
            if (!width) break;
            auto& j = jobs[nj];
            j.nt = width;
            for (int t = 0; t < width; ++t) {
                j.nact[t] = x[(nj + t) % 4];
                j.out[t] = output.data() + (nj * 4 + t) * D;
            }
            ++nj;
        }
        std::vector<long long> times;
        for (int step = -8; step < Steps; ++step) {
            for (int j = 0; j < nj; ++j) jobs[j].blob = e[((step + 8) * nj + j) % e.size()]->weights.data();
            const auto start = Clock::now();
            pool.run_split_multi_native(fmt, jobs, nj, NativeArithmetic::WindowInvariant);
            const auto stop = Clock::now();
            if (step >= 0) times.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count());
            if (step % 16 == 0) {
                for (int j = 0; j < nj; ++j)
                    for (int t = 0; t < jobs[j].nt; ++t) {
                        const float* y = jobs[j].out[t];
                        for (int k = 0; k < D; ++k) check(std::isfinite(y[k]), "non-finite pool output");
                        check(std::fwrite(y, sizeof(float), D, stdout) == D, "pool write failed");
                    }
            }
        }
        std::sort(times.begin(), times.end());
        std::fprintf(stderr, "POOL %d %lld %lld\n", phase, (times[31] + times[32]) / 2, times[60]);
    }
    check(std::fflush(stdout) == 0, "pool flush failed");
}

int main(int argc, char** argv) {
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    const bool pool = argc == 2 && !std::strcmp(argv[1], "--pool");
    check(argc == 1 || bench || pool, "usage: check-expert-batch [--bench|--pool] < fixture");
    check(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
          __builtin_cpu_supports("f16c"), "AVX2 + FMA + F16C required");
    std::array<Expert, 48> layers;
    int q50 = 0;
    for (auto& e : layers) {
        int kind = std::getchar();
        check(kind == 6 || kind == 7, "missing or invalid down type");
        q50 += kind == 6;
        std::string err;
        if (!native_fmt(11, kind, D, F, e.fmt, err)) check(false, err.c_str());
        e.weights.resize(e.fmt.bytes);
        check(std::fread(e.weights.data(), 1, e.weights.size(), stdin) == e.weights.size(), "truncated expert");
    }
    check(q50 == 45 && std::getchar() == EOF && !std::ferror(stdin), "expected 45 Q5_0 + 3 Q5_1 layers");
    if (pool) { pool_test(layers); return 0; }
    std::mt19937 rng(20261223);
    size_t values = 0;
    for (int nt = 1; nt <= (bench ? 4 : T); ++nt) {
        long long gu_ns = 0, down_ns = 0;
        for (auto& e : layers) {
            const auto& f = e.fmt;
            const auto* w = e.weights.data();
            alignas(64) uint8_t x[T][kNativeActBytes], h[T][kNativeHBytes];
            float ff[T][F], out[T][D], want_ff[T][F], want_out[T][D];
            float* fp[T]; float* op[T];
            const void* xp[T]; const void* hp[T];
            for (int t = 0; t < nt; ++t) {
                float input[D];
                for (float& v : input) v = float(int(rng() % 16385) - 8192) / 8192.f;
                native_quant_act(f, input, x[t]);
                xp[t] = x[t]; hp[t] = h[t]; fp[t] = ff[t]; op[t] = out[t];
            }
            if (bench) {
                const auto start = Clock::now();
                native_gu_rows(f, w, xp, nt, fp, 0, F);
                const auto middle = Clock::now();
                for (int t = 0; t < nt; ++t) native_quant_h(f, ff[t], h[t]);
                const auto down = Clock::now();
                native_down_rows(f, w, hp, nt, op, 0, D);
                const auto stop = Clock::now();
                gu_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(middle - start).count();
                down_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(stop - down).count();
                continue;
            }
            for (int t = 0; t < nt; ++t) {
                float* g = want_ff[t]; float* o = want_out[t];
                native_gu_rows(f, w, xp + t, 1, &g, 0, F);
                native_quant_h(f, g, h[t]);
                native_down_rows(f, w, hp + t, 1, &o, 0, D);
            }
            for (bool invariant : {false, true}) {
                const auto gu = invariant ? native_gu_rows_invariant : native_gu_rows;
                const auto dn = invariant ? native_down_rows_invariant : native_down_rows;
                std::memset(ff, 0xff, sizeof ff);
                std::memset(out, 0xff, sizeof out);
                // Uneven task boundaries, as used by the CPU pool.
                gu(f, w, xp, nt, fp, 13, F);
                gu(f, w, xp, nt, fp, 0, 13);
                for (int t = 0; t < nt; ++t) {
                    check(!std::memcmp(ff[t], want_ff[t], sizeof ff[t]), "gate/up changed");
                    native_quant_h(f, ff[t], h[t]);
                }
                dn(f, w, hp, nt, op, 0, D - 7);
                dn(f, w, hp, nt, op, D - 7, D);
                for (int t = 0; t < nt; ++t) {
                    check(!std::memcmp(out[t], want_out[t], sizeof out[t]), "down changed");
                    for (float v : ff[t]) check(std::isfinite(v), "non-finite hidden");
                    for (float v : out[t]) check(std::isfinite(v), "non-finite output");
                    check(std::fwrite(ff[t], sizeof(float), F, stdout) == F &&
                          std::fwrite(out[t], sizeof(float), D, stdout) == D, "write failed");
                    values += F + D;
                }
            }
        }
        if (bench) std::printf("%d %lld %lld\n", nt, gu_ns, down_ns);
    }
    check(std::fflush(stdout) == 0, "flush failed");
    if (!bench) std::fprintf(stderr, "PASS: 48 experts, nt=1..5, normal + invariant, %zu floats\n", values);
}
