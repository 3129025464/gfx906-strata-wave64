// Included inside strata::quant::avx2, with the same flags as the single-row
// dots. Each output lane belongs to one token; never reorder its FP32 FMAs.
namespace vega20_batch {
template<int T>
inline void q3_dot(const block_q3_K* x, int blocks, const void* const* act, float* dst) {
    __m256 acc[T]{};
    for (int i = 0; i < blocks; ++i) {
        const auto* sc = x[i].scales;
        const __m128i l = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc));
        const __m128i lo = _mm_and_si128(_mm_unpacklo_epi64(l, _mm_srli_epi16(l, 4)), _mm_set1_epi8(15));
        const __m128i h = _mm_set1_epi32((int)d2_::ld32(sc + 8));
        const __m128i hi = _mm_and_si128(_mm_srlv_epi32(h, _mm_setr_epi32(0, 2, 4, 6)), _mm_set1_epi8(3));
        const __m128i scales = _mm_sub_epi8(_mm_or_si128(lo, _mm_slli_epi16(hi, 4)), _mm_set1_epi8(32));
        const __m256i a = _mm256_cvtepi8_epi16(scales);
        const __m256i b = d2_::ld256(x[i].hmask);
        // At most 32 * 4 * 128 * 32 per lane; no signed 32-bit overflow.
        __m256i sums[T]{};
        D2_UNROLL8
        for (int g = 0; g < 8; ++g) {
            const __m256i q = d2_::ld256(x[i].qs + (g / 4) * 32);
            const __m256i low = _mm256_and_si256(_mm256_srli_epi16(q, (g % 4) * 2), _mm256_set1_epi8(3));
            const __m256i top = g <= 2 ? _mm256_slli_epi16(b, 2 - g) : _mm256_srli_epi16(b, g - 2);
            const __m256i high = _mm256_andnot_si256(top, _mm256_set1_epi8(4));
            const __m256i rep = g < 4 ? _mm256_permute2x128_si256(a, a, 0x00) : _mm256_permute2x128_si256(a, a, 0x11);
            const __m256i scale = _mm256_shuffle_epi8(rep, get_scale_shuffle_q3k(g % 4));
            for (int t = 0; t < T; ++t) {
                const auto& y = static_cast<const block_q8_K*>(act[t])[i];
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.qs + g * 32));
                // Subtract products, not signs: Q8_K legitimately contains -128.
                const __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(low, v), _mm256_maddubs_epi16(high, v));
                sums[t] = _mm256_add_epi32(sums[t], _mm256_madd_epi16(p, scale));
            }
        }
        for (int t = 0; t < T; ++t) {
            const auto& y = static_cast<const block_q8_K*>(act[t])[i];
            acc[t] = d2_::acc_step(acc[t], y.d * h2f(x[i].d), sums[t]);
        }
    }
    for (int t = 0; t < T; ++t) dst[t] = d2_::tree8(acc[t]);
}

template<int T>
void gu(const uint8_t* w, size_t stride, size_t up, int n, const void* const* a,
        float* const* ff, int begin, int end) {
    for (int r = begin; r < end; ++r) {
        const auto* row = w + size_t(r) * stride;
        float g[T], u[T];
        q3_dot<T>(reinterpret_cast<const block_q3_K*>(row), n / QK_K, a, g);
        q3_dot<T>(reinterpret_cast<const block_q3_K*>(row + up), n / QK_K, a, u);
        for (int t = 0; t < T; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template<int T>
void down(const uint8_t* w, size_t stride, const void* const* h,
          float* const* out, int begin, int end) {
    // 20 FP16 scales per Q8_0 activation row; convert once per tile.
    constexpr int blocks = 640 / QK5_0;
    float ds[T][blocks];
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < blocks; ++i)
            ds[t][i] = h2f(static_cast<const block_q8_0*>(h[t])[i].d);
    for (int r = begin; r < end; ++r) {
        const auto* x = reinterpret_cast<const block_q5_0*>(w + size_t(r) * stride);
        __m256 acc[T]{};
        for (int i = 0; i < blocks; ++i) {
            const __m256i lo = bytes_from_nibbles_32(x[i].qs);
            const __m256i sign = _mm256_andnot_si256(bytes_from_bits_32(x[i].qh), _mm256_set1_epi8(-16));
            const __m256i q = _mm256_or_si256(lo, sign);
            const float d = h2f(x[i].d);
            for (int t = 0; t < T; ++t) {
                const auto& y = static_cast<const block_q8_0*>(h[t])[i];
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.qs));
                const __m256 scale = _mm256_set1_ps(d * ds[t][i]);
                acc[t] = _mm256_fmadd_ps(scale, mul_sum_i8_pairs_float(q, v), acc[t]);
            }
        }
        for (int t = 0; t < T; ++t) out[t][r] = hsum_float_8(acc[t]);
    }
}
} // namespace vega20_batch

bool vega20_q3_gu(const uint8_t* w, size_t stride, size_t up, int n, const void* const* a,
                  int nt, float* const* ff, int begin, int end) {
    switch (nt) {
        case 2: vega20_batch::gu<2>(w, stride, up, n, a, ff, begin, end); break;
        case 3: vega20_batch::gu<3>(w, stride, up, n, a, ff, begin, end); break;
        case 4: vega20_batch::gu<4>(w, stride, up, n, a, ff, begin, end); break;
        default: return false;
    }
    return true;
}

bool vega20_q50_down(const uint8_t* w, size_t stride, int n, const void* const* h,
                     int nt, float* const* out, int begin, int end) {
    if (n != 640) return false;
    switch (nt) {
        case 1: vega20_batch::down<1>(w, stride, h, out, begin, end); break;
        case 2: vega20_batch::down<2>(w, stride, h, out, begin, end); break;
        case 3: vega20_batch::down<3>(w, stride, h, out, begin, end); break;
        case 4: vega20_batch::down<4>(w, stride, h, out, begin, end); break;
        default: return false;
    }
    return true;
}
