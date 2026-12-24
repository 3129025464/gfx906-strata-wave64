// Link the Release library itself: both the original dot and its optimized
// counterpart live in dot_avx2.cpp. Exercise signed extremes on cache misses.
#include "internal.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace strata::quant::avx2 {
void dot_q3_K_q8_K(int, float*, const void*, const void*);
void dot_q3_K_q8_K_opt(int, float*, const void*, const void*);
}

int main() {
    using namespace strata::quant;
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c")) {
        std::fputs("AVX2, FMA and F16C required\n", stderr);
        return 2;
    }
    std::mt19937 rng(145);
    constexpr int rows = 8192;
    for (int n : {256, 512, 1536, 2048, 2560, 4096}) {
        std::vector<block_q3_K> weights(n / QK_K);
        std::vector<block_q8_K> acts(n / QK_K);
        for (int r = 0; r < rows; ++r) {
            for (auto& w : weights) {
                for (auto& v : w.hmask) v = r < 2 ? 255 * r : rng();
                for (auto& v : w.qs) v = rng();
                for (auto& v : w.scales) v = r < 2 ? 255 * r : rng();
                w.d = (rng() % 0x7c00u) | (rng() & 0x8000u);
            }
            for (auto& a : acts) {
                a.d = float(int(rng() % 12344) - 6000) / 8192;
                for (auto& v : a.qs) v = int(rng() % 256) - 128;
                a.qs[r % QK_K] = -128;
                for (int g = 0; g < QK_K / 16; ++g) {
                    int sum = 0;
                    for (int i = 0; i < 16; ++i) sum += a.qs[16*g + i];
                    a.bsums[g] = sum;
                }
            }
            float a = 0, b = 0;
            avx2::dot_q3_K_q8_K(n, &a, weights.data(), acts.data());
            avx2::dot_q3_K_q8_K_opt(n, &b, weights.data(), acts.data());
            if (!std::isfinite(a) || std::bit_cast<uint32_t>(a) != std::bit_cast<uint32_t>(b)) {
                std::fprintf(stderr, "Mismatch n=%d row=%d: %a != %a\n", n, r, a, b);
                return 1;
            }
        }
        std::printf("PASS Q3_K host: %d columns, %d rows\n", n, rows);
    }
}
