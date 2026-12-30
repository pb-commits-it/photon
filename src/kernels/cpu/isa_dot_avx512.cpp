// src/kernels/cpu/isa_dot_avx512.cpp - AVX-512 VNNI + VBMI + FMA dot-product kernels.
//
// Compiled with -std=c++20 -O3 -Wall -Wextra -Werror -mavx512f -mavx512bw -mavx512vl
// -mavx512dq -mavx512vnni -mavx512vbmi -mbmi2 -mf16c -mfma -ffp-contract=off.
// Internal linkage for all helpers, zero STL/templates, zero .init_array, zero weak symbols;
// bit-exact 0.000 ULP vs Scalar, AVX2, and production zen5_glm_iq.

#include "src/kernels/cpu/isa_dot_kernels.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace photon::kernels {
namespace {

uint16_t u16_unaligned(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint32_t u32_unaligned(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint64_t u64_unaligned(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

float f32_unaligned(const uint8_t* p) noexcept {
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

int16_t i16_unaligned(const uint8_t* p) noexcept {
    int16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

float h2f_avx512(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

float fmadd_ss_avx512(float a, float b, float c) noexcept {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

int32_t hsum_i32_256(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__m256 fold_i32_512_to_ps(__m512i a) noexcept {
    return _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1)));
}

float hsum_ggml_avx512(__m256 x) noexcept {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

void unpack_q4k_sm(int j, const uint8_t scales[12], uint8_t& sc, uint8_t& mn) noexcept {
    if (j < 4) {
        sc = static_cast<uint8_t>(scales[j] & 63u);
        mn = static_cast<uint8_t>(scales[j + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

void decode_iq_block_avx512(int ggml_type, const uint8_t* blk, const photon::quant::IqCodebooks* cb,
                            uint8_t g[4][64], uint64_t m[4], int16_t s[4][32], float& d_w) noexcept {
    d_w = h2f_avx512(u16_unaligned(blk));
    m[0] = m[1] = m[2] = m[3] = 0ULL;

    if (ggml_type == photon::quant::kGgmlTypeIQ2_XXS) {
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t* grp = blk + 2 + 8 * ib32;
            const uint32_t aux32 = u32_unaligned(grp + 4);
            const int16_t ls = static_cast<int16_t>(2u * (aux32 >> 28) + 1u);
            const int j = ib32 >> 1;
            const int half = ib32 & 1;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&s[j][half * 16]), _mm256_set1_epi16(ls));
            for (int l = 0; l < 4; ++l) {
                const uint64_t grid = cb->iq2xxs_grid[grp[l]];
                std::memcpy(&g[j][half * 32 + 8 * l], &grid, 8);
                const uint8_t sb = cb->ksigns_iq2xs[(aux32 >> (7 * l)) & 0x7Fu];
                m[j] |= static_cast<uint64_t>(sb) << ((half * 4 + l) * 8);
            }
        }
    } else if (ggml_type == photon::quant::kGgmlTypeIQ2_S) {
        const uint64_t qh = u64_unaligned(blk + 66);
        for (int j = 0; j < 4; ++j) m[j] = u64_unaligned(blk + 34 + 8 * j);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t scb = blk[74 + ib32];
            const int16_t sc_lo = static_cast<int16_t>(2u * (scb & 0x0Fu) + 1u);
            const int16_t sc_hi = static_cast<int16_t>(2u * (scb >> 4) + 1u);
            const int j = ib32 >> 1;
            const int half = ib32 & 1;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(&s[j][half * 16 + 0]), _mm_set1_epi16(sc_lo));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(&s[j][half * 16 + 8]), _mm_set1_epi16(sc_hi));
            for (int l = 0; l < 4; ++l) {
                const int sub = 4 * ib32 + l;
                const uint32_t gidx = static_cast<uint32_t>(blk[2 + sub]) |
                                      (static_cast<uint32_t>((qh >> (2 * sub)) & 3ULL) << 8);
                const uint64_t grid = cb->iq2s_grid[gidx];
                std::memcpy(&g[j][half * 32 + 8 * l], &grid, 8);
            }
        }
    } else if (ggml_type == photon::quant::kGgmlTypeIQ3_XXS) {
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux32 = u32_unaligned(blk + 66 + 4 * ib32);
            const int16_t ls = static_cast<int16_t>(2u * (aux32 >> 28) + 1u);
            const int j = ib32 >> 1;
            const int half = ib32 & 1;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&s[j][half * 16]), _mm256_set1_epi16(ls));
            for (int l = 0; l < 4; ++l) {
                const uint32_t g0 = cb->iq3xxs_grid[blk[2 + 8 * ib32 + 2 * l + 0]];
                const uint32_t g1 = cb->iq3xxs_grid[blk[2 + 8 * ib32 + 2 * l + 1]];
                std::memcpy(&g[j][half * 32 + 8 * l + 0], &g0, 4);
                std::memcpy(&g[j][half * 32 + 8 * l + 4], &g1, 4);
                const uint8_t sb = cb->ksigns_iq2xs[(aux32 >> (7 * l)) & 0x7Fu];
                m[j] |= static_cast<uint64_t>(sb) << ((half * 4 + l) * 8);
            }
        }
    } else if (ggml_type == photon::quant::kGgmlTypeIQ3_S) {
        const uint64_t qh = u64_unaligned(blk + 66);
        for (int j = 0; j < 4; ++j) m[j] = u64_unaligned(blk + 74 + 8 * j);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t scb = blk[106 + (ib32 >> 1)];
            const uint32_t sc4 = (ib32 & 1) ? static_cast<uint32_t>(scb >> 4) : static_cast<uint32_t>(scb & 0x0Fu);
            const int16_t ls = static_cast<int16_t>(2u * sc4 + 1u);
            const int j = ib32 >> 1;
            const int half = ib32 & 1;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&s[j][half * 16]), _mm256_set1_epi16(ls));
            for (int l = 0; l < 4; ++l) {
                const int qi0 = 8 * ib32 + 2 * l + 0;
                const int qi1 = qi0 + 1;
                const uint32_t g0 = cb->iq3s_grid[static_cast<uint32_t>(blk[2 + qi0]) |
                                                  (static_cast<uint32_t>((qh >> qi0) & 1ULL) << 8)];
                const uint32_t g1 = cb->iq3s_grid[static_cast<uint32_t>(blk[2 + qi1]) |
                                                  (static_cast<uint32_t>((qh >> qi1) & 1ULL) << 8)];
                std::memcpy(&g[j][half * 32 + 8 * l + 0], &g0, 4);
                std::memcpy(&g[j][half * 32 + 8 * l + 4], &g1, 4);
            }
        }
    }
}

}  // namespace

void maddubs_dpwssd_avx512(const uint8_t* a, const int8_t* b, const int16_t* sc,
                           int n_chunks64, int32_t out16[16]) noexcept {
    __m512i acc = _mm512_setzero_si512();
    const auto* scb = reinterpret_cast<const uint8_t*>(sc);
    for (int c = 0; c < n_chunks64; ++c) {
        const __m512i av = _mm512_loadu_si512(a + static_cast<size_t>(c) * 64u);
        const __m512i bv = _mm512_loadu_si512(b + static_cast<size_t>(c) * 64u);
        const __m512i sv = _mm512_loadu_si512(scb + static_cast<size_t>(c) * 64u);
        acc = _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(av, bv), sv);
    }
    _mm512_storeu_si512(out16, acc);
}

float dot_q4_0_q8_0_avx512(const photon::quant::BlockQ4_0* x, const photon::quant::BlockQ8_0* y, int nb) noexcept {
    const auto* xb = reinterpret_cast<const uint8_t*>(x);
    const auto* yb = reinterpret_cast<const uint8_t*>(y);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i all8 = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float sum = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* xp = xb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ4_0);
        const uint8_t* yp = yb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_0);
        const float dx = h2f_avx512(u16_unaligned(xp));
        const float dy = h2f_avx512(u16_unaligned(yp));

        const __m128i qraw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 2));
        const __m128i qlo = _mm_and_si128(qraw, m0f);
        const __m128i qhi = _mm_and_si128(_mm_srli_epi16(qraw, 4), m0f);
        const __m256i u32 = _mm256_inserti128_si256(_mm256_castsi128_si256(qlo), qhi, 1);
        const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yp + 2));

        const __m256i diff = _mm256_sub_epi16(_mm256_maddubs_epi16(u32, yv), _mm256_maddubs_epi16(all8, yv));
        const __m256i dp = _mm256_dpwssd_epi32(_mm256_setzero_si256(), diff, ones16);
        const int32_t dot = hsum_i32_256(dp);
        sum = fmadd_ss_avx512(dx * dy, static_cast<float>(dot), sum);
    }
    return sum;
}

float dot_q8_0_q8_0_avx512(const photon::quant::BlockQ8_0* x, const photon::quant::BlockQ8_0* y, int nb) noexcept {
    const auto* xb = reinterpret_cast<const uint8_t*>(x);
    const auto* yb = reinterpret_cast<const uint8_t*>(y);
    float sum = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* xp = xb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_0);
        const uint8_t* yp = yb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_0);
        const float dx = h2f_avx512(u16_unaligned(xp));
        const float dy = h2f_avx512(u16_unaligned(yp));

        const __m512i xv = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 2)));
        const __m512i yv = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(yp + 2)));
        const __m512i dp = _mm512_dpwssd_epi32(_mm512_setzero_si512(), xv, yv);
        const __m256i folded = _mm256_add_epi32(_mm512_castsi512_si256(dp), _mm512_extracti64x4_epi64(dp, 1));
        const int32_t dot = hsum_i32_256(folded);
        sum = fmadd_ss_avx512(dx * dy, static_cast<float>(dot), sum);
    }
    return sum;
}

float dot_q4_k_q8_k_avx512(const photon::quant::BlockQ4_K* x, const photon::quant::BlockQ8_K* y, int nb) noexcept {
    const auto* xb = reinterpret_cast<const uint8_t*>(x);
    const auto* yb = reinterpret_cast<const uint8_t*>(y);
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    float sum = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* xp = xb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ4_K);
        const uint8_t* yp = yb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_K);
        const float dw = h2f_avx512(u16_unaligned(xp + 0));
        const float dmin = h2f_avx512(u16_unaligned(xp + 2));
        const uint8_t* scales = xp + 4;
        const uint8_t* qs = xp + 16;
        const float dy = f32_unaligned(yp + 0);
        const uint8_t* qy = yp + 4;
        const uint8_t* bsums_bytes = yp + 260;

        __m512i acc_q = _mm512_setzero_si512();
        int32_t sum_m = 0;
        for (int c = 0; c < 4; ++c) {
            uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
            unpack_q4k_sm(2 * c, scales, sc0, mn0);
            unpack_q4k_sm(2 * c + 1, scales, sc1, mn1);

            const int32_t bs0 = static_cast<int32_t>(i16_unaligned(bsums_bytes + 4 * (2 * c) + 0)) +
                                static_cast<int32_t>(i16_unaligned(bsums_bytes + 4 * (2 * c) + 2));
            const int32_t bs1 = static_cast<int32_t>(i16_unaligned(bsums_bytes + 4 * (2 * c + 1) + 0)) +
                                static_cast<int32_t>(i16_unaligned(bsums_bytes + 4 * (2 * c + 1) + 2));
            sum_m += static_cast<int32_t>(mn0) * bs0 + static_cast<int32_t>(mn1) * bs1;

            const __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * c));
            const __m256i q0 = _mm256_and_si256(qb, m0f);
            const __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f);
            const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
            const __m512i y64 = _mm512_loadu_si512(qy + 64 * c);
            const __m512i sc64 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi16(static_cast<int16_t>(sc0))),
                _mm256_set1_epi16(static_cast<int16_t>(sc1)),
                1);
            acc_q = _mm512_dpwssd_epi32(acc_q, _mm512_maddubs_epi16(q64, y64), sc64);
        }

        const __m256i folded = _mm256_add_epi32(_mm512_castsi512_si256(acc_q), _mm512_extracti64x4_epi64(acc_q, 1));
        const int32_t sum_q = hsum_i32_256(folded);
        sum = fmadd_ss_avx512(dw * dy, static_cast<float>(sum_q), sum);
        sum = fmadd_ss_avx512(-(dmin * dy), static_cast<float>(sum_m), sum);
    }
    return sum;
}

float dot_iq_q8_k_avx512(int ggml_type, const uint8_t* w_row, const photon::quant::BlockQ8_K* y,
                         int nb, const photon::quant::IqCodebooks* cb) noexcept {
    size_t bb = 0;
    float K = 0.0f;
    switch (ggml_type) {
        case photon::quant::kGgmlTypeIQ2_XXS: bb = 66;  K = 0.125f; break;
        case photon::quant::kGgmlTypeIQ2_S:   bb = 82;  K = 0.125f; break;
        case photon::quant::kGgmlTypeIQ3_XXS: bb = 98;  K = 0.25f;  break;
        case photon::quant::kGgmlTypeIQ3_S:   bb = 110; K = 1.0f;   break;
        default: return 0.0f;
    }

    const auto* yb = reinterpret_cast<const uint8_t*>(y);
    const __m512i zero = _mm512_setzero_si512();
    __m256 acc8 = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * bb;
        const uint8_t* yp = yb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_K);
        const float dy = f32_unaligned(yp);
        const uint8_t* qy = yp + 4;

        uint8_t g[4][64];
        uint64_t m[4];
        int16_t s[4][32];
        float dw = 0.0f;
        decode_iq_block_avx512(ggml_type, blk, cb, g, m, s, dw);

        __m512i acc16 = zero;
        for (int j = 0; j < 4; ++j) {
            const __mmask64 mk = _cvtu64_mask64(m[j]);
            const __m512i yv = _mm512_loadu_si512(qy + 64 * j);
            const __m512i yn = _mm512_sub_epi8(zero, yv);
            const __m512i ys = _mm512_mask_blend_epi8(mk, yv, yn);
            const __m512i gv = _mm512_loadu_si512(&g[j][0]);
            const __m512i sv = _mm512_loadu_si512(&s[j][0]);
            acc16 = _mm512_dpwssd_epi32(acc16, _mm512_maddubs_epi16(gv, ys), sv);
        }

        acc8 = _mm256_fmadd_ps(_mm256_set1_ps(dw * dy), fold_i32_512_to_ps(acc16), acc8);
    }

    return K * hsum_ggml_avx512(acc8);
}

}  // namespace photon::kernels
