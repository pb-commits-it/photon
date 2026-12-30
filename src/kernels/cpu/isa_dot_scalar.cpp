// src/kernels/cpu/isa_dot_scalar.cpp - Pure scalar reference dot-product kernels.
//
// Compiled with -std=c++20 -O2 -Wall -Wextra -Werror -mno-avx -mno-avx2 -mno-avx512f -ffp-contract=off.
// Internal linkage for all helpers, zero STL/templates, zero .init_array, zero weak symbols,
// zero ymm/zmm registers, zero VEX/EVEX instructions.

#include "src/kernels/cpu/isa_dot_kernels.hpp"

#include <cmath>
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

float h2f_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = (mant == 0u) ? (sign | 0x7F800000u) : (sign | 0x7FC00000u | (mant << 13));
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

int16_t sat_i16(int32_t v) noexcept {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return static_cast<int16_t>(v);
}

float hsum_ggml_scalar(const float x[8]) noexcept {
    const float r0 = x[4] + x[0];
    const float r1 = x[5] + x[1];
    const float r2 = x[6] + x[2];
    const float r3 = x[7] + x[3];
    const float t0 = r0 + r2;
    const float t1 = r1 + r3;
    return t0 + t1;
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

void decode_iq_block_scalar(int ggml_type, const uint8_t* blk, const photon::quant::IqCodebooks* cb,
                            uint8_t g[4][64], uint64_t m[4], int16_t s[4][32], float& d_w) noexcept {
    d_w = h2f_scalar(u16_unaligned(blk));
    m[0] = m[1] = m[2] = m[3] = 0ULL;

    if (ggml_type == photon::quant::kGgmlTypeIQ2_XXS) {
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t* grp = blk + 2 + 8 * ib32;
            const uint32_t aux32 = u32_unaligned(grp + 4);
            const int16_t ls = static_cast<int16_t>(2u * (aux32 >> 28) + 1u);
            const int j = ib32 >> 1;
            const int half = ib32 & 1;
            for (int w = 0; w < 16; ++w) s[j][half * 16 + w] = ls;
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
            for (int w = 0; w < 8; ++w) {
                s[j][half * 16 + w] = sc_lo;
                s[j][half * 16 + 8 + w] = sc_hi;
            }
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
            for (int w = 0; w < 16; ++w) s[j][half * 16 + w] = ls;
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
            for (int w = 0; w < 16; ++w) s[j][half * 16 + w] = ls;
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

void maddubs_dpwssd_scalar(const uint8_t* a, const int8_t* b, const int16_t* sc,
                           int n_chunks64, int32_t out16[16]) noexcept {
    int32_t acc[16] = {};
    for (int c = 0; c < n_chunks64; ++c) {
        const uint8_t* ac = a + static_cast<size_t>(c) * 64u;
        const int8_t* bc = b + static_cast<size_t>(c) * 64u;
        const uint8_t* scc = reinterpret_cast<const uint8_t*>(sc) + static_cast<size_t>(c) * 64u;
        int16_t mad[32];
        for (int w = 0; w < 32; ++w) {
            const int32_t p = static_cast<int32_t>(ac[2 * w]) * static_cast<int32_t>(bc[2 * w]) +
                              static_cast<int32_t>(ac[2 * w + 1]) * static_cast<int32_t>(bc[2 * w + 1]);
            mad[w] = sat_i16(p);
        }
        for (int lane = 0; lane < 16; ++lane) {
            const int32_t s0 = static_cast<int32_t>(i16_unaligned(scc + 4 * lane));
            const int32_t s1 = static_cast<int32_t>(i16_unaligned(scc + 4 * lane + 2));
            const int32_t dp = static_cast<int32_t>(
                static_cast<uint32_t>(static_cast<int32_t>(mad[2 * lane]) * s0) +
                static_cast<uint32_t>(static_cast<int32_t>(mad[2 * lane + 1]) * s1));
            acc[lane] = static_cast<int32_t>(static_cast<uint32_t>(acc[lane]) + static_cast<uint32_t>(dp));
        }
    }
    for (int lane = 0; lane < 16; ++lane) out16[lane] = acc[lane];
}

float dot_q4_0_q8_0_scalar(const photon::quant::BlockQ4_0* x, const photon::quant::BlockQ8_0* y, int nb) noexcept {
    const auto* xb = reinterpret_cast<const uint8_t*>(x);
    const auto* yb = reinterpret_cast<const uint8_t*>(y);
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* xp = xb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ4_0);
        const uint8_t* yp = yb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_0);
        const float dx = h2f_scalar(u16_unaligned(xp));
        const float dy = h2f_scalar(u16_unaligned(yp));
        const uint8_t* qx = xp + 2;
        const auto* qy = reinterpret_cast<const int8_t*>(yp + 2);
        int32_t dot = 0;
        for (int j = 0; j < 16; ++j) {
            const int32_t q0 = static_cast<int32_t>(qx[j] & 0x0Fu) - 8;
            const int32_t q1 = static_cast<int32_t>(qx[j] >> 4) - 8;
            dot += q0 * static_cast<int32_t>(qy[j]) + q1 * static_cast<int32_t>(qy[j + 16]);
        }
        sum = std::fmaf(dx * dy, static_cast<float>(dot), sum);
    }
    return sum;
}

float dot_q8_0_q8_0_scalar(const photon::quant::BlockQ8_0* x, const photon::quant::BlockQ8_0* y, int nb) noexcept {
    const auto* xb = reinterpret_cast<const uint8_t*>(x);
    const auto* yb = reinterpret_cast<const uint8_t*>(y);
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* xp = xb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_0);
        const uint8_t* yp = yb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_0);
        const float dx = h2f_scalar(u16_unaligned(xp));
        const float dy = h2f_scalar(u16_unaligned(yp));
        const auto* qx = reinterpret_cast<const int8_t*>(xp + 2);
        const auto* qy = reinterpret_cast<const int8_t*>(yp + 2);
        int32_t dot = 0;
        for (int i = 0; i < 32; ++i) {
            dot += static_cast<int32_t>(qx[i]) * static_cast<int32_t>(qy[i]);
        }
        sum = std::fmaf(dx * dy, static_cast<float>(dot), sum);
    }
    return sum;
}

float dot_q4_k_q8_k_scalar(const photon::quant::BlockQ4_K* x, const photon::quant::BlockQ8_K* y, int nb) noexcept {
    const auto* xb = reinterpret_cast<const uint8_t*>(x);
    const auto* yb = reinterpret_cast<const uint8_t*>(y);
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* xp = xb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ4_K);
        const uint8_t* yp = yb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_K);
        const float dw = h2f_scalar(u16_unaligned(xp + 0));
        const float dmin = h2f_scalar(u16_unaligned(xp + 2));
        const uint8_t* scales = xp + 4;
        const uint8_t* qs = xp + 16;
        const float dy = f32_unaligned(yp + 0);
        const auto* qy = reinterpret_cast<const int8_t*>(yp + 4);
        const uint8_t* bsums_bytes = yp + 260;

        int32_t sum_q = 0;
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

            int32_t p0 = 0;
            int32_t p1 = 0;
            for (int l = 0; l < 32; ++l) {
                const uint8_t byte = qs[32 * c + l];
                p0 += static_cast<int32_t>(byte & 0x0Fu) * static_cast<int32_t>(qy[64 * c + l]);
                p1 += static_cast<int32_t>(byte >> 4) * static_cast<int32_t>(qy[64 * c + 32 + l]);
            }
            sum_q += static_cast<int32_t>(sc0) * p0 + static_cast<int32_t>(sc1) * p1;
        }
        sum = std::fmaf(dw * dy, static_cast<float>(sum_q), sum);
        sum = std::fmaf(-(dmin * dy), static_cast<float>(sum_m), sum);
    }
    return sum;
}

float dot_iq_q8_k_scalar(int ggml_type, const uint8_t* w_row, const photon::quant::BlockQ8_K* y,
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
    float acc8[8] = {};

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * bb;
        const uint8_t* yp = yb + static_cast<size_t>(b) * sizeof(photon::quant::BlockQ8_K);
        const float dy = f32_unaligned(yp);
        const auto* qy = reinterpret_cast<const int8_t*>(yp + 4);

        uint8_t g[4][64];
        uint64_t m[4];
        int16_t s[4][32];
        float dw = 0.0f;
        decode_iq_block_scalar(ggml_type, blk, cb, g, m, s, dw);

        int32_t acc16[16] = {};
        for (int j = 0; j < 4; ++j) {
            const uint64_t mask = m[j];
            int16_t mad[32];
            for (int w = 0; w < 32; ++w) {
                const int k0 = 2 * w;
                const int k1 = k0 + 1;
                const int8_t raw0 = qy[64 * j + k0];
                const int8_t raw1 = qy[64 * j + k1];
                const int8_t neg0 = static_cast<int8_t>(static_cast<uint8_t>(0u - static_cast<uint8_t>(raw0)));
                const int8_t neg1 = static_cast<int8_t>(static_cast<uint8_t>(0u - static_cast<uint8_t>(raw1)));
                const int8_t ys0 = ((mask >> k0) & 1ULL) ? neg0 : raw0;
                const int8_t ys1 = ((mask >> k1) & 1ULL) ? neg1 : raw1;
                const int32_t prod = static_cast<int32_t>(g[j][k0]) * static_cast<int32_t>(ys0) +
                                     static_cast<int32_t>(g[j][k1]) * static_cast<int32_t>(ys1);
                mad[w] = sat_i16(prod);
            }
            for (int lane = 0; lane < 16; ++lane) {
                const int32_t dp = static_cast<int32_t>(mad[2 * lane]) * static_cast<int32_t>(s[j][2 * lane]) +
                                   static_cast<int32_t>(mad[2 * lane + 1]) * static_cast<int32_t>(s[j][2 * lane + 1]);
                acc16[lane] = static_cast<int32_t>(static_cast<uint32_t>(acc16[lane]) + static_cast<uint32_t>(dp));
            }
        }

        const float d_prod = dw * dy;
        for (int lane = 0; lane < 8; ++lane) {
            const int32_t folded = static_cast<int32_t>(
                static_cast<uint32_t>(acc16[lane]) + static_cast<uint32_t>(acc16[lane + 8]));
            acc8[lane] = std::fmaf(d_prod, static_cast<float>(folded), acc8[lane]);
        }
    }

    return K * hsum_ggml_scalar(acc8);
}

}  // namespace photon::kernels
