// src/kernels/cpu/isa_dot_avx2.cpp - AVX2 + FMA + F16C dot-product kernels.
//
// Compiled with -std=c++20 -O3 -Wall -Wextra -Werror -mavx2 -mfma -mf16c -mno-avx512f -ffp-contract=off.
// Internal linkage for all helpers, zero STL/templates, zero .init_array, zero weak symbols,
// zero zmm registers, zero EVEX instructions; bit-exact 0.000 ULP vs Scalar & AVX-512.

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

float h2f_avx2(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

float fmadd_ss_avx2(float a, float b, float c) noexcept {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

int32_t hsum_i32_avx2(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

float hsum_ggml_avx2(__m256 x) noexcept {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

__m256i expand_mask32_avx2(uint32_t m) noexcept {
    const __m256i v = _mm256_set1_epi32(static_cast<int>(m));
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const __m256i bytes = _mm256_shuffle_epi8(v, shuf);
    return _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit), bit);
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

void decode_iq_block_avx2(int ggml_type, const uint8_t* blk, const photon::quant::IqCodebooks* cb,
                          uint8_t g[4][64], uint64_t m[4], int16_t s[4][32], float& d_w) noexcept {
    d_w = h2f_avx2(u16_unaligned(blk));
    m[0] = m[1] = m[2] = m[3] = 0ULL;

    if (ggml_type == photon::quant::kGgmlTypeIQ2_XXS) {
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t* grp = blk + 2 + 8 * ib32;
            const uint32_t aux32 = u32_unaligned(grp + 4);
            const int16_t ls = static_cast<int16_t>(2u * (aux32 >> 28) + 1u);
            const int j = ib32 >> 1;
            const int half = ib32 & 1;
            const __m256i sv = _mm256_set1_epi16(ls);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&s[j][half * 16]), sv);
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

void maddubs_dpwssd_avx2(const uint8_t* a, const int8_t* b, const int16_t* sc,
                         int n_chunks64, int32_t out16[16]) noexcept {
    __m256i acc_lo = _mm256_setzero_si256();
    __m256i acc_hi = _mm256_setzero_si256();
    const auto* scb = reinterpret_cast<const uint8_t*>(sc);
    for (int c = 0; c < n_chunks64; ++c) {
        const uint8_t* ac = a + static_cast<size_t>(c) * 64u;
        const int8_t* bc = b + static_cast<size_t>(c) * 64u;
        const uint8_t* scc = scb + static_cast<size_t>(c) * 64u;

        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ac + 0));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bc + 0));
        const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scc + 0));
        acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(a0, b0), s0));

        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ac + 32));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bc + 32));
        const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scc + 32));
        acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_maddubs_epi16(a1, b1), s1));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out16 + 0), acc_lo);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out16 + 8), acc_hi);
}

float dot_q4_0_q8_0_avx2(const photon::quant::BlockQ4_0* x, const photon::quant::BlockQ8_0* y, int nb) noexcept {
    const auto* xb = reinterpret_cast<const uint8_t*>(x);
    const auto* yb = reinterpret_cast<const uint8_t*>(y);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i all8 = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float sum = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* xp = xb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ4_0);
        const uint8_t* yp = yb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_0);
        const float dx = h2f_avx2(u16_unaligned(xp));
        const float dy = h2f_avx2(u16_unaligned(yp));

        const __m128i qraw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 2));
        const __m128i qlo = _mm_and_si128(qraw, m0f);
        const __m128i qhi = _mm_and_si128(_mm_srli_epi16(qraw, 4), m0f);
        const __m256i u32 = _mm256_inserti128_si256(_mm256_castsi128_si256(qlo), qhi, 1);
        const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yp + 2));

        const __m256i mu = _mm256_maddubs_epi16(u32, yv);
        const __m256i m8 = _mm256_maddubs_epi16(all8, yv);
        const __m256i dp = _mm256_madd_epi16(_mm256_sub_epi16(mu, m8), ones16);
        const int32_t dot = hsum_i32_avx2(dp);
        sum = fmadd_ss_avx2(dx * dy, static_cast<float>(dot), sum);
    }
    return sum;
}

float dot_q8_0_q8_0_avx2(const photon::quant::BlockQ8_0* x, const photon::quant::BlockQ8_0* y, int nb) noexcept {
    const auto* xb = reinterpret_cast<const uint8_t*>(x);
    const auto* yb = reinterpret_cast<const uint8_t*>(y);
    float sum = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* xp = xb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_0);
        const uint8_t* yp = yb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_0);
        const float dx = h2f_avx2(u16_unaligned(xp));
        const float dy = h2f_avx2(u16_unaligned(yp));

        const __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 2)));
        const __m256i y0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yp + 2)));
        const __m256i x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 18)));
        const __m256i y1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yp + 18)));
        const __m256i dp = _mm256_add_epi32(_mm256_madd_epi16(x0, y0), _mm256_madd_epi16(x1, y1));
        const int32_t dot = hsum_i32_avx2(dp);
        sum = fmadd_ss_avx2(dx * dy, static_cast<float>(dot), sum);
    }
    return sum;
}

float dot_q4_k_q8_k_avx2(const photon::quant::BlockQ4_K* x, const photon::quant::BlockQ8_K* y, int nb) noexcept {
    const auto* xb = reinterpret_cast<const uint8_t*>(x);
    const auto* yb = reinterpret_cast<const uint8_t*>(y);
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    float sum = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* xp = xb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ4_K);
        const uint8_t* yp = yb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_K);
        const float dw = h2f_avx2(u16_unaligned(xp + 0));
        const float dmin = h2f_avx2(u16_unaligned(xp + 2));
        const uint8_t* scales = xp + 4;
        const uint8_t* qs = xp + 16;
        const float dy = f32_unaligned(yp + 0);
        const uint8_t* qy = yp + 4;
        const uint8_t* bsums_bytes = yp + 260;

        __m256i acc_q = _mm256_setzero_si256();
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
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qy + 64 * c));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qy + 64 * c + 32));

            const __m256i dp0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, y0), _mm256_set1_epi16(static_cast<int16_t>(sc0)));
            const __m256i dp1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, y1), _mm256_set1_epi16(static_cast<int16_t>(sc1)));
            acc_q = _mm256_add_epi32(acc_q, _mm256_add_epi32(dp0, dp1));
        }

        const int32_t sum_q = hsum_i32_avx2(acc_q);
        sum = fmadd_ss_avx2(dw * dy, static_cast<float>(sum_q), sum);
        sum = fmadd_ss_avx2(-(dmin * dy), static_cast<float>(sum_m), sum);
    }
    return sum;
}

float dot_iq_q8_k_avx2(int ggml_type, const uint8_t* w_row, const photon::quant::BlockQ8_K* y,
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
    const __m256i zero = _mm256_setzero_si256();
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
        decode_iq_block_avx2(ggml_type, blk, cb, g, m, s, dw);

        __m256i acc_lo = zero;
        __m256i acc_hi = zero;
        for (int j = 0; j < 4; ++j) {
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qy + 64 * j + 0));
            const __m256i yn0 = _mm256_sub_epi8(zero, y0);
            const __m256i ys0 = _mm256_blendv_epi8(y0, yn0, expand_mask32_avx2(static_cast<uint32_t>(m[j] & 0xFFFFFFFFu)));
            const __m256i g0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&g[j][0]));
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&s[j][0]));
            acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(g0, ys0), s0));

            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qy + 64 * j + 32));
            const __m256i yn1 = _mm256_sub_epi8(zero, y1);
            const __m256i ys1 = _mm256_blendv_epi8(y1, yn1, expand_mask32_avx2(static_cast<uint32_t>(m[j] >> 32)));
            const __m256i g1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&g[j][32]));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&s[j][16]));
            acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_maddubs_epi16(g1, ys1), s1));
        }

        const __m256i folded = _mm256_add_epi32(acc_lo, acc_hi);
        acc8 = _mm256_fmadd_ps(_mm256_set1_ps(dw * dy), _mm256_cvtepi32_ps(folded), acc8);
    }

    return K * hsum_ggml_avx2(acc8);
}

}  // namespace photon::kernels
