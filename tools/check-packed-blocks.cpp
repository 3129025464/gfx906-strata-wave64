// CPU only, stdin: the same private sample as check-expert-batch.cpp.
// Independent scalar bit extraction; no AVX intrinsics or dequantizer tables.
// (1) One nonzero activation per block with the actual weight scale and min.
// (2) Dense activations with unit scales on a *copy*, so all sums fit exactly
// in FP32. This tests packed codes without a tolerance for numerical drift.
#include "internal.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <type_traits>

namespace strata::quant::avx2 {
void dot_q3_K_q8_K_opt(int, float*, const void*, const void*);
void dot_q5_0_q8_0(int, float*, const void*, const void*);
void dot_q5_1_q8_1(int, float*, const void*, const void*);
}

namespace {
using namespace strata::quant::avx2;
constexpr unsigned one = 0x3c00;
constexpr unsigned minus_one = 0xbc00;
constexpr int elems = 2560 * 640;
static_assert(QK_K == 256 && QK5_0 == 32 && QK5_1 == 32);

[[noreturn]] void fail(const char* message) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(1);
}
template<typename Block> Block read_block() {
    Block x;
    if (std::fread(&x, sizeof x, 1, stdin) != 1) fail("truncated block");
    return x;
}
float half_value(unsigned v) {
    const int e = (v >> 10) & 31;
    if (e == 31) fail("non-finite weight metadata");
    const int m = (v & 1023) + (e ? 1024 : 0);
    return std::ldexp(float((v & 32768) ? -m : m), e ? e - 25 : -24);
}
void check(float actual, float expected, int layer, int block, const char* type, bool dense) {
    if (!std::isfinite(actual) || actual != expected) {
        std::fprintf(stderr, "FAIL: %s layer=%d block=%d dense=%d got=%a expected=%a\n",
                     type, layer, block, int(dense), actual, expected);
        std::exit(1);
    }
}

void gate(int layer, int b) {
    auto x = read_block<block_q3_K>();
    const float scale = half_value(x.d);
    for (bool dense : {false, true}) {
        block_q8_K y{};
        y.d = 1.f;
        if (dense) x.d = one;
        int sum = 0;
        for (int i = 0; i < 256; ++i) {
            const int k = i / 16;
            const int lo = (x.scales[k % 8] >> (4 * (k / 8))) & 15;
            const int hi = (x.scales[8 + k % 4] >> (2 * (k / 4))) & 3;
            const int s = lo + 16 * hi - 32;
            const int bits = (x.qs[32 * (i / 128) + i % 32] >> (2 * ((i / 32) % 4))) & 3;
            const int q = bits - (((x.hmask[i % 32] >> (i / 32)) & 1) ? 0 : 4);
            const int a = dense ? ((73 * i + b) & 255) - 128 : (i == b % 256 ? -128 : 0);
            y.qs[i] = a;
            y.bsums[k] += a;
            sum += s * q * a;
        }
        float got = 0;
        dot_q3_K_q8_K_opt(256, &got, &x, &y);
        check(got, (dense ? 1.f : scale) * sum, layer, b, "Q3_K", dense);
    }
}

template<typename W, typename A>
void down(int layer, int b) {
    constexpr bool affine = std::is_same_v<W, block_q5_1>;
    auto x = read_block<W>();
    const float scale = half_value(x.d);
    float offset = 0.f;
    if constexpr (affine) offset = half_value(x.m);
    for (bool dense : {false, true}) {
        A y{};
        y.d = one;
        if (dense) {
            x.d = one;
            if constexpr (affine) x.m = minus_one;
        }
        int sum = 0, bias = 0;
        for (int i = 0; i < 32; ++i) {
            const int low = (x.qs[i % 16] >> (4 * (i / 16))) & 15;
            const int high = (x.qh[i / 8] >> (i % 8)) & 1;
            const int q = low + 16 * high - (affine ? 0 : 16);
            // Opposite pairs, except +127 and -126: y.s is exactly one.
            const int mag = 1 + ((b + 29 * (i / 2)) % 127);
            const int pair = i == 30 ? 127 : (i == 31 ? -126 : (i % 2 ? -mag : mag));
            const int a = dense ? pair : int(i == b % 32);
            y.qs[i] = a;
            sum += q * a;
            bias += a;
        }
        if (bias != 1) fail("invalid activation sum");
        float got = 0;
        if constexpr (affine) {
            y.s = one;
            dot_q5_1_q8_1(32, &got, &x, &y);
        } else {
            dot_q5_0_q8_0(32, &got, &x, &y);
        }
        const float expected = dense ? float(sum - int(affine)) : scale * sum + offset;
        check(got, expected, layer, b, affine ? "Q5_1" : "Q5_0", dense);
    }
}
} // namespace

int main() {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c")) fail("AVX2 + FMA + F16C required");
    int q50 = 0;
    for (int layer = 0; layer < 48; ++layer) {
        const int type = std::getchar();
        if (type != 6 && type != 7) fail("missing or invalid down type");
        q50 += type == 6;
        for (int b = 0; b < 2 * elems / 256; ++b) gate(layer, b);
        for (int b = 0; b < elems / 32; ++b) {
            if (type == 6) down<block_q5_0, block_q8_0>(layer, b);
            else down<block_q5_1, block_q8_1>(layer, b);
        }
    }
    if (q50 != 45 || std::getchar() != EOF || std::ferror(stdin)) fail("invalid fixture");
    std::printf("PASS scalar reference: Q3_K=%d Q5_0=%d Q5_1=%d blocks; sparse + dense\n",
                48 * 2 * elems / 256, q50 * elems / 32, (48 - q50) * elems / 32);
}
