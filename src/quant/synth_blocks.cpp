// src/quant/synth_blocks.cpp - Deterministic in-memory synthetic quantized block generator.
//
// Compiled once with -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off (no -m ISA flags).
// Produces zero .init_array constructors (all codebook tables are consteval -> constinit .rodata).

#include "src/quant/synth_blocks.hpp"

#include <cmath>
#include <cstring>

namespace photon::quant {
namespace {

consteval uint8_t make_ksign_byte(uint8_t idx7) noexcept {
    int pop = 0;
    for (int b = 0; b < 7; ++b) {
        pop += (idx7 >> b) & 1u;
    }
    return static_cast<uint8_t>(idx7 | ((pop & 1) << 7));
}

consteval std::array<uint8_t, 128> build_ksigns_iq2xs() noexcept {
    std::array<uint8_t, 128> out{};
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = make_ksign_byte(static_cast<uint8_t>(i));
    }
    return out;
}

template <size_t N>
consteval std::array<uint64_t, N> build_d8_grid(uint64_t seed) noexcept {
    constexpr uint8_t kD8[3] = {0x08u, 0x19u, 0x2bu};
    std::array<uint64_t, N> out{};
    SplitMix64 rng(seed);
    for (size_t i = 0; i < N; ++i) {
        uint64_t w = 0;
        for (int k = 0; k < 8; ++k) {
            const uint8_t b = kD8[rng.next_u64() % 3u];
            w |= static_cast<uint64_t>(b) << (8 * k);
        }
        out[i] = w;
    }
    return out;
}

consteval std::array<uint32_t, 256> build_e8_grid(uint64_t seed) noexcept {
    constexpr uint8_t kE8[8] = {0x04u, 0x0cu, 0x14u, 0x1cu, 0x24u, 0x2cu, 0x34u, 0x3eu};
    std::array<uint32_t, 256> out{};
    SplitMix64 rng(seed);
    for (size_t i = 0; i < out.size(); ++i) {
        uint32_t w = 0;
        for (int k = 0; k < 4; ++k) {
            const uint8_t b = kE8[rng.next_u64() & 7u];
            w |= static_cast<uint32_t>(b) << (8 * k);
        }
        out[i] = w;
    }
    return out;
}

consteval std::array<uint32_t, 512> build_iq3s_grid(uint64_t seed) noexcept {
    constexpr uint8_t kOdd[8] = {1u, 3u, 5u, 7u, 9u, 11u, 13u, 15u};
    std::array<uint32_t, 512> out{};
    SplitMix64 rng(seed);
    for (size_t i = 0; i < out.size(); ++i) {
        uint32_t w = 0;
        for (int k = 0; k < 4; ++k) {
            const uint8_t b = kOdd[rng.next_u64() & 7u];
            w |= static_cast<uint32_t>(b) << (8 * k);
        }
        out[i] = w;
    }
    return out;
}

consteval IqCodebooks build_all_codebooks() noexcept {
    IqCodebooks cb{};
    const auto ks = build_ksigns_iq2xs();
    const auto g2x = build_d8_grid<256>(0x44385F4951325858ULL);
    const auto g2s = build_d8_grid<1024>(0x44385F4951325300ULL);
    const auto g3x = build_e8_grid(0x45385F4951335858ULL);
    const auto g3s = build_iq3s_grid(0x4F44445F49513353ULL);
    for (size_t i = 0; i < 128; ++i) cb.ksigns_iq2xs[i] = ks[i];
    for (size_t i = 0; i < 256; ++i) cb.iq2xxs_grid[i] = g2x[i];
    for (size_t i = 0; i < 1024; ++i) cb.iq2s_grid[i] = g2s[i];
    for (size_t i = 0; i < 256; ++i) cb.iq3xxs_grid[i] = g3x[i];
    for (size_t i = 0; i < 512; ++i) cb.iq3s_grid[i] = g3s[i];
    return cb;
}

inline uint32_t f32_to_u32(float f) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

inline float u32_to_f32(uint32_t b) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

inline int clamp_int(int v, int lo, int hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline int round_nearest_int(float v) noexcept {
    // Deterministic round-half-away-from-zero for finite values inside small integer ranges.
    return v >= 0.0f ? static_cast<int>(v + 0.5f) : static_cast<int>(v - 0.5f);
}

inline void unpack_q4k_scale_min(int j, const uint8_t scales[12], uint8_t& sc, uint8_t& mn) noexcept {
    if (j < 4) {
        sc = static_cast<uint8_t>(scales[j] & 63u);
        mn = static_cast<uint8_t>(scales[j + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

uint16_t pick_iq_scale_fp16(SplitMix64& rng, SynthDist dist, size_t blk_idx) noexcept {
    switch (dist) {
        case SynthDist::kNormal: {
            const float mag = 0.002f + rng.next_unit_f32() * 0.018f;
            const float sgn = (rng.next_u64() & 1u) ? -1.0f : 1.0f;
            return fp32_to_fp16(sgn * mag);
        }
        case SynthDist::kEdgeSubnormal: {
            static constexpr uint16_t kSubScales[] = {
                0x0001u, 0x0007u, 0x003Fu, 0x03FFu, 0x8001u, 0x83FFu, 0x0000u, 0x8000u, 0x0400u, 0x8400u,
            };
            return kSubScales[(blk_idx + rng.next_u64()) % (sizeof(kSubScales) / sizeof(kSubScales[0]))];
        }
        case SynthDist::kLargeRange: {
            static constexpr float kWide[] = {0.0005f, 0.015f, 0.25f, 1.5f, -0.0005f, -0.05f, -0.75f, 2.0f};
            return fp32_to_fp16(kWide[(blk_idx + rng.next_u64()) % (sizeof(kWide) / sizeof(kWide[0]))]);
        }
        case SynthDist::kZeroAndUniform: {
            const size_t kind = blk_idx & 3u;
            if (kind == 0) return 0x0000u;
            if (kind == 1) return fp32_to_fp16(0.01f);
            if (kind == 2) return fp32_to_fp16(-0.01f);
            return fp32_to_fp16(0.005f);
        }
    }
    return fp32_to_fp16(0.01f);
}

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_u32_le(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline uint64_t load_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_u64_le(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

}  // namespace

constinit const IqCodebooks kIqCodebooks = build_all_codebooks();
constinit const std::array<uint8_t, 128> kKsignsIq2xs = build_ksigns_iq2xs();
constinit const std::array<uint64_t, 256> kIq2xxsGrid = build_d8_grid<256>(0x44385F4951325858ULL);
constinit const std::array<uint64_t, 1024> kIq2sGrid = build_d8_grid<1024>(0x44385F4951325300ULL);
constinit const std::array<uint32_t, 256> kIq3xxsGrid = build_e8_grid(0x45385F4951335858ULL);
constinit const std::array<uint32_t, 512> kIq3sGrid = build_iq3s_grid(0x4F44445F49513353ULL);

float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return u32_to_f32(sign);
        }
        // Binary16 subnormal -> normalized binary32.
        uint32_t m = mant;
        uint32_t e = 113u;  // 127 - 14
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return u32_to_f32(sign | (e << 23) | (m << 13));
    }
    if (exp == 0x1Fu) {
        if (mant == 0u) {
            return u32_to_f32(sign | 0x7F800000u);
        }
        // NaN: preserve sign, quietize, and shift 10-bit payload left by 13 (matches vcvtph2ps).
        return u32_to_f32(sign | 0x7FC00000u | (mant << 13));
    }
    return u32_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

uint16_t fp32_to_fp16(float f) noexcept {
    const uint32_t bits = f32_to_u32(f);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        // NaN: preserve sign, quietize (0x0200), shift top 10 payload bits (matches vcvtps2ph).
        return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(mant >> 13));
    }
    if (exp == 0u) {
        return sign;  // +/-0 or binary32 subnormal (< 2^-126 << 2^-25) rounds to +/-0.
    }

    const int e = static_cast<int>(exp) - 127;
    if (e > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // Overflow to signed infinity.
    }
    if (e >= -14) {
        // Normal binary16 range [-14, 15], round-to-nearest-even (RNE).
        const uint32_t h_exp = static_cast<uint32_t>(e + 15);
        const uint32_t trunc = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        const uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (trunc & 1u) != 0u)) ? 1u : 0u;
        const uint32_t res = (h_exp << 10) + trunc + round_up;
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(res));
    }

    // Gradual underflow to binary16 subnormal or +/-0 (exact RNE matching vcvtps2ph).
    if (e < -25) {
        return sign;  // Magnitude strictly below 0.5 * 2^-24.
    }
    const uint32_t sig = 0x00800000u | mant;
    const uint32_t shift = static_cast<uint32_t>(-1 - e);  // 14 (e=-15) .. 24 (e=-25)
    const uint32_t trunc = sig >> shift;
    const uint32_t mask = (1u << shift) - 1u;
    const uint32_t half = 1u << (shift - 1u);
    const uint32_t rem = sig & mask;
    const uint32_t round_up = (rem > half || (rem == half && (trunc & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(trunc + round_up));
}

uint64_t fnv1a_64(const void* data, size_t len, uint64_t init) noexcept {
    uint64_t h = init;
    if (!data || len == 0) {
        return h;
    }
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

bool fill_synth_fp32(float* dst, size_t n, uint64_t seed, SynthDist dist) noexcept {
    if (!dst || n == 0) {
        return false;
    }
    SplitMix64 rng(seed ^ (static_cast<uint64_t>(static_cast<int>(dist) + 1) * 0x9E3779B97F4A7C15ULL));
    switch (dist) {
        case SynthDist::kNormal:
            for (size_t i = 0; i < n; ++i) {
                float sum = 0.0f;
                for (int k = 0; k < 12; ++k) {
                    sum += rng.next_unit_f32();
                }
                dst[i] = (sum - 6.0f) * 0.5f;
            }
            return true;

        case SynthDist::kEdgeSubnormal: {
            static constexpr uint16_t kFp16Edges[] = {
                0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x000Fu, 0x03FFu, 0x83FFu, 0x0400u, 0x8400u,
            };
            const float f32_sub_pos = u32_to_f32(0x0000002Au);
            const float f32_sub_neg = u32_to_f32(0x8000002Au);
            for (size_t i = 0; i < n; ++i) {
                const uint64_t r = rng.next_u64();
                const uint64_t mode = r & 15u;
                if (mode < 9u) {
                    dst[i] = fp16_to_fp32(kFp16Edges[mode]);
                } else if (mode == 9u) {
                    dst[i] = f32_sub_pos;
                } else if (mode == 10u) {
                    dst[i] = f32_sub_neg;
                } else {
                    dst[i] = (rng.next_unit_f32() - 0.5f) * 0.01f;
                }
            }
            return true;
        }

        case SynthDist::kLargeRange:
            for (size_t i = 0; i < n; ++i) {
                const size_t blk = i / 32u;
                static constexpr float kScales[] = {0.002f, 0.25f, 8.0f, 64.0f};
                const float scale = kScales[blk & 3u];
                const float u = (rng.next_unit_f32() * 2.0f) - 1.0f;
                dst[i] = u * scale;
            }
            return true;

        case SynthDist::kZeroAndUniform:
            for (size_t i = 0; i < n; ++i) {
                const size_t blk = (i / static_cast<size_t>(kQkK)) & 3u;
                if (blk == 0u) {
                    dst[i] = 0.0f;
                } else if (blk == 1u) {
                    dst[i] = 0.25f;
                } else if (blk == 2u) {
                    dst[i] = (i & 1u) ? -0.5f : 0.5f;
                } else {
                    dst[i] = -0.125f;
                }
            }
            return true;
    }
    return false;
}

bool quantize_q4_0(const float* src, BlockQ4_0* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQk4_0)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQk4_0);
    for (size_t b = 0; b < nb; ++b) {
        const float* x = src + b * static_cast<size_t>(kQk4_0);
        float amax = 0.0f;
        for (int i = 0; i < kQk4_0; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        if (!(amax > 0.0f)) {
            dst[b].d = 0u;
            std::memset(dst[b].qs, 0x88, sizeof(dst[b].qs));
            continue;
        }
        const uint16_t dh = fp32_to_fp16(amax / 7.0f);
        const float d = fp16_to_fp32(dh);
        dst[b].d = dh;
        const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int q0 = clamp_int(round_nearest_int(x[j] * inv_d) + 8, 0, 15);
            const int q1 = clamp_int(round_nearest_int(x[j + 16] * inv_d) + 8, 0, 15);
            dst[b].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
    return true;
}

bool dequantize_q4_0(const BlockQ4_0* src, float* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQk4_0)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQk4_0);
    for (size_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(src[b].d);
        float* y = dst + b * static_cast<size_t>(kQk4_0);
        for (int j = 0; j < 16; ++j) {
            const int q0 = static_cast<int>(src[b].qs[j] & 0x0Fu) - 8;
            const int q1 = static_cast<int>(src[b].qs[j] >> 4) - 8;
            y[j] = d * static_cast<float>(q0);
            y[j + 16] = d * static_cast<float>(q1);
        }
    }
    return true;
}

bool dequantize_q4_0_f64(const BlockQ4_0* src, double* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQk4_0)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQk4_0);
    for (size_t b = 0; b < nb; ++b) {
        const double d = static_cast<double>(fp16_to_fp32(src[b].d));
        double* y = dst + b * static_cast<size_t>(kQk4_0);
        for (int j = 0; j < 16; ++j) {
            const int q0 = static_cast<int>(src[b].qs[j] & 0x0Fu) - 8;
            const int q1 = static_cast<int>(src[b].qs[j] >> 4) - 8;
            y[j] = d * static_cast<double>(q0);
            y[j + 16] = d * static_cast<double>(q1);
        }
    }
    return true;
}

bool quantize_q4_k(const float* src, BlockQ4_K* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        const float* x = src + b * static_cast<size_t>(kQkK);
        float sub_scale[8] = {};
        float sub_min[8] = {};
        float max_scale = 0.0f;
        float max_min = 0.0f;

        for (int j = 0; j < 8; ++j) {
            const float* xs = x + 32 * j;
            float vmin = xs[0];
            float vmax = xs[0];
            for (int k = 1; k < 32; ++k) {
                if (xs[k] < vmin) vmin = xs[k];
                if (xs[k] > vmax) vmax = xs[k];
            }
            const float mpos = vmin < 0.0f ? -vmin : 0.0f;
            const float span = vmax + mpos;
            sub_min[j] = mpos;
            sub_scale[j] = span > 0.0f ? (span / 15.0f) : 0.0f;
            if (sub_scale[j] > max_scale) max_scale = sub_scale[j];
            if (sub_min[j] > max_min) max_min = sub_min[j];
        }

        BlockQ4_K& blk = dst[b];
        std::memset(&blk, 0, sizeof(blk));
        blk.d = fp32_to_fp16(max_scale > 0.0f ? (max_scale / 63.0f) : 0.0f);
        blk.dmin = fp32_to_fp16(max_min > 0.0f ? (max_min / 63.0f) : 0.0f);
        const float d_eff = fp16_to_fp32(blk.d);
        const float dmin_eff = fp16_to_fp32(blk.dmin);

        uint8_t sc[8] = {};
        uint8_t mn[8] = {};
        for (int j = 0; j < 8; ++j) {
            sc[j] = static_cast<uint8_t>(
                d_eff > 0.0f ? clamp_int(round_nearest_int(sub_scale[j] / d_eff), 0, 63) : 0);
            mn[j] = static_cast<uint8_t>(
                dmin_eff > 0.0f ? clamp_int(round_nearest_int(sub_min[j] / dmin_eff), 0, 63) : 0);
        }
        for (int j = 0; j < 4; ++j) {
            blk.scales[j] = static_cast<uint8_t>(sc[j] & 63u);
            blk.scales[j + 4] = static_cast<uint8_t>(mn[j] & 63u);
        }
        for (int j = 4; j < 8; ++j) {
            blk.scales[j + 4] = static_cast<uint8_t>((sc[j] & 0x0Fu) | ((mn[j] & 0x0Fu) << 4));
            blk.scales[j - 4] = static_cast<uint8_t>(blk.scales[j - 4] | ((sc[j] >> 4) << 6));
            blk.scales[j] = static_cast<uint8_t>(blk.scales[j] | ((mn[j] >> 4) << 6));
        }

        for (int c = 0; c < 4; ++c) {
            const float eff_s0 = d_eff * static_cast<float>(sc[2 * c]);
            const float eff_m0 = dmin_eff * static_cast<float>(mn[2 * c]);
            const float eff_s1 = d_eff * static_cast<float>(sc[2 * c + 1]);
            const float eff_m1 = dmin_eff * static_cast<float>(mn[2 * c + 1]);
            const float inv_s0 = eff_s0 > 0.0f ? (1.0f / eff_s0) : 0.0f;
            const float inv_s1 = eff_s1 > 0.0f ? (1.0f / eff_s1) : 0.0f;
            for (int l = 0; l < 32; ++l) {
                const int q0 = eff_s0 > 0.0f ? clamp_int(round_nearest_int((x[64 * c + l] + eff_m0) * inv_s0), 0, 15) : 0;
                const int q1 = eff_s1 > 0.0f ? clamp_int(round_nearest_int((x[64 * c + 32 + l] + eff_m1) * inv_s1), 0, 15) : 0;
                blk.qs[32 * c + l] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
        }
    }
    return true;
}

bool dequantize_q4_k(const BlockQ4_K* src, float* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(src[b].d);
        const float dmin = fp16_to_fp32(src[b].dmin);
        float* y = dst + b * static_cast<size_t>(kQkK);
        for (int c = 0; c < 4; ++c) {
            uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
            unpack_q4k_scale_min(2 * c, src[b].scales, sc0, mn0);
            unpack_q4k_scale_min(2 * c + 1, src[b].scales, sc1, mn1);
            const float d0 = d * static_cast<float>(sc0);
            const float m0 = dmin * static_cast<float>(mn0);
            const float d1 = d * static_cast<float>(sc1);
            const float m1 = dmin * static_cast<float>(mn1);
            for (int l = 0; l < 32; ++l) {
                const uint8_t byte = src[b].qs[32 * c + l];
                y[64 * c + l] = d0 * static_cast<float>(byte & 0x0Fu) - m0;
                y[64 * c + 32 + l] = d1 * static_cast<float>(byte >> 4) - m1;
            }
        }
    }
    return true;
}

bool dequantize_q4_k_f64(const BlockQ4_K* src, double* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        const double d = static_cast<double>(fp16_to_fp32(src[b].d));
        const double dmin = static_cast<double>(fp16_to_fp32(src[b].dmin));
        double* y = dst + b * static_cast<size_t>(kQkK);
        for (int c = 0; c < 4; ++c) {
            uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
            unpack_q4k_scale_min(2 * c, src[b].scales, sc0, mn0);
            unpack_q4k_scale_min(2 * c + 1, src[b].scales, sc1, mn1);
            const double d0 = d * static_cast<double>(sc0);
            const double m0 = dmin * static_cast<double>(mn0);
            const double d1 = d * static_cast<double>(sc1);
            const double m1 = dmin * static_cast<double>(mn1);
            for (int l = 0; l < 32; ++l) {
                const uint8_t byte = src[b].qs[32 * c + l];
                y[64 * c + l] = d0 * static_cast<double>(byte & 0x0Fu) - m0;
                y[64 * c + 32 + l] = d1 * static_cast<double>(byte >> 4) - m1;
            }
        }
    }
    return true;
}

bool quantize_q8_0(const float* src, BlockQ8_0* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQk8_0)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQk8_0);
    for (size_t b = 0; b < nb; ++b) {
        const float* x = src + b * static_cast<size_t>(kQk8_0);
        float amax = 0.0f;
        for (int i = 0; i < kQk8_0; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        if (!(amax > 0.0f)) {
            dst[b].d = 0u;
            std::memset(dst[b].qs, 0, sizeof(dst[b].qs));
            continue;
        }
        const uint16_t dh = fp32_to_fp16(amax / 127.0f);
        const float d = fp16_to_fp32(dh);
        dst[b].d = dh;
        const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
        for (int i = 0; i < kQk8_0; ++i) {
            dst[b].qs[i] = static_cast<int8_t>(clamp_int(round_nearest_int(x[i] * inv_d), -127, 127));
        }
    }
    return true;
}

bool dequantize_q8_0(const BlockQ8_0* src, float* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQk8_0)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQk8_0);
    for (size_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(src[b].d);
        float* y = dst + b * static_cast<size_t>(kQk8_0);
        for (int i = 0; i < kQk8_0; ++i) {
            y[i] = d * static_cast<float>(src[b].qs[i]);
        }
    }
    return true;
}

bool dequantize_q8_0_f64(const BlockQ8_0* src, double* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQk8_0)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQk8_0);
    for (size_t b = 0; b < nb; ++b) {
        const double d = static_cast<double>(fp16_to_fp32(src[b].d));
        double* y = dst + b * static_cast<size_t>(kQk8_0);
        for (int i = 0; i < kQk8_0; ++i) {
            y[i] = d * static_cast<double>(src[b].qs[i]);
        }
    }
    return true;
}

bool quantize_q8_k(const float* src, BlockQ8_K* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        const float* x = src + b * static_cast<size_t>(kQkK);
        float amax = 0.0f;
        for (int i = 0; i < kQkK; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        if (!(amax > 0.0f)) {
            dst[b].d = 0.0f;
            std::memset(dst[b].qs, 0, sizeof(dst[b].qs));
            std::memset(dst[b].bsums, 0, sizeof(dst[b].bsums));
            continue;
        }
        const float d = amax / 127.0f;
        const float iscale = 127.0f / amax;
        dst[b].d = d;
        for (int g = 0; g < 16; ++g) {
            int32_t sum = 0;
            for (int j = 0; j < 16; ++j) {
                const int idx = 16 * g + j;
                const int q = clamp_int(round_nearest_int(x[idx] * iscale), -127, 127);
                dst[b].qs[idx] = static_cast<int8_t>(q);
                sum += q;
            }
            dst[b].bsums[g] = static_cast<int16_t>(sum);
        }
    }
    return true;
}

bool dequantize_q8_k(const BlockQ8_K* src, float* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        const float d = src[b].d;
        float* y = dst + b * static_cast<size_t>(kQkK);
        for (int i = 0; i < kQkK; ++i) {
            y[i] = d * static_cast<float>(src[b].qs[i]);
        }
    }
    return true;
}

bool dequantize_q8_k_f64(const BlockQ8_K* src, double* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        const double d = static_cast<double>(src[b].d);
        double* y = dst + b * static_cast<size_t>(kQkK);
        for (int i = 0; i < kQkK; ++i) {
            y[i] = d * static_cast<double>(src[b].qs[i]);
        }
    }
    return true;
}

bool generate_iq2_xxs(BlockIQ2_XXS* dst, size_t n, uint64_t seed, SynthDist dist) noexcept {
    if (!dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    SplitMix64 rng(seed ^ 0x1600000000000016ULL ^ (static_cast<uint64_t>(static_cast<int>(dist) + 1) * 0x517CC1B727220A95ULL));
    for (size_t b = 0; b < nb; ++b) {
        BlockIQ2_XXS& blk = dst[b];
        blk.d = pick_iq_scale_fp16(rng, dist, b);
        auto* qbytes = reinterpret_cast<uint8_t*>(blk.qs);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint8_t* grp = qbytes + 8 * ib32;
            if (dist == SynthDist::kZeroAndUniform && (b & 3u) == 1u) {
                store_u32_le(grp + 0, 0x01010101u);
                store_u32_le(grp + 4, 0x30000000u);  // scale=3, signs=0
            } else {
                const uint64_t r = rng.next_u64();
                store_u32_le(grp + 0, static_cast<uint32_t>(r & 0xFFFFFFFFu));
                store_u32_le(grp + 4, static_cast<uint32_t>(r >> 32));
            }
        }
    }
    return true;
}

bool dequantize_iq2_xxs_f64(const BlockIQ2_XXS* src, double* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        const double d = static_cast<double>(fp16_to_fp32(src[b].d));
        const auto* qbytes = reinterpret_cast<const uint8_t*>(src[b].qs);
        double* y = dst + b * static_cast<size_t>(kQkK);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t* grp = qbytes + 8 * ib32;
            const uint32_t aux32 = load_u32_le(grp + 4);
            const double scale = static_cast<double>(2u * (aux32 >> 28) + 1u);
            const double factor = d * 0.125 * scale;
            for (int l = 0; l < 4; ++l) {
                const uint64_t grid = kIqCodebooks.iq2xxs_grid[grp[l]];
                const uint8_t signs = kIqCodebooks.ksigns_iq2xs[(aux32 >> (7 * l)) & 0x7Fu];
                for (int m = 0; m < 8; ++m) {
                    const double mag = static_cast<double>((grid >> (8 * m)) & 0xFFu);
                    const double sgn = ((signs >> m) & 1u) ? -1.0 : 1.0;
                    y[32 * ib32 + 8 * l + m] = factor * mag * sgn;
                }
            }
        }
    }
    return true;
}

bool dequantize_iq2_xxs(const BlockIQ2_XXS* src, float* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    double tmp[kQkK];
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        if (!dequantize_iq2_xxs_f64(src + b, tmp, static_cast<size_t>(kQkK))) return false;
        float* y = dst + b * static_cast<size_t>(kQkK);
        for (int i = 0; i < kQkK; ++i) y[i] = static_cast<float>(tmp[i]);
    }
    return true;
}

bool generate_iq2_s(BlockIQ2_S* dst, size_t n, uint64_t seed, SynthDist dist) noexcept {
    if (!dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    SplitMix64 rng(seed ^ 0x2200000000000022ULL ^ (static_cast<uint64_t>(static_cast<int>(dist) + 1) * 0x517CC1B727220A95ULL));
    for (size_t b = 0; b < nb; ++b) {
        BlockIQ2_S& blk = dst[b];
        blk.d = pick_iq_scale_fp16(rng, dist, b);
        if (dist == SynthDist::kZeroAndUniform && (b & 3u) == 1u) {
            std::memset(blk.qs, 0x03, 32);
            std::memset(blk.qs + 32, 0x00, 32);
            std::memset(blk.qh, 0x00, sizeof(blk.qh));
            std::memset(blk.scales, 0x22, sizeof(blk.scales));
        } else {
            for (int i = 0; i < 8; ++i) {
                store_u64_le(blk.qs + 8 * i, rng.next_u64());
            }
            store_u64_le(blk.qh, rng.next_u64());
            store_u64_le(blk.scales, rng.next_u64());
        }
    }
    return true;
}

bool dequantize_iq2_s_f64(const BlockIQ2_S* src, double* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        const double d = static_cast<double>(fp16_to_fp32(src[b].d));
        const uint64_t qh = load_u64_le(src[b].qh);
        double* y = dst + b * static_cast<size_t>(kQkK);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const double sc_lo = static_cast<double>(2u * (src[b].scales[ib32] & 0x0Fu) + 1u);
            const double sc_hi = static_cast<double>(2u * (src[b].scales[ib32] >> 4) + 1u);
            for (int l = 0; l < 4; ++l) {
                const int sub = 4 * ib32 + l;
                const uint32_t hi2 = static_cast<uint32_t>((qh >> (2 * sub)) & 3u);
                const uint32_t gidx = static_cast<uint32_t>(src[b].qs[sub]) | (hi2 << 8);
                const uint64_t grid = kIqCodebooks.iq2s_grid[gidx];
                const uint8_t signs = src[b].qs[32 + sub];
                const double factor = d * 0.125 * (l < 2 ? sc_lo : sc_hi);
                for (int m = 0; m < 8; ++m) {
                    const double mag = static_cast<double>((grid >> (8 * m)) & 0xFFu);
                    const double sgn = ((signs >> m) & 1u) ? -1.0 : 1.0;
                    y[32 * ib32 + 8 * l + m] = factor * mag * sgn;
                }
            }
        }
    }
    return true;
}

bool dequantize_iq2_s(const BlockIQ2_S* src, float* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    double tmp[kQkK];
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        if (!dequantize_iq2_s_f64(src + b, tmp, static_cast<size_t>(kQkK))) return false;
        float* y = dst + b * static_cast<size_t>(kQkK);
        for (int i = 0; i < kQkK; ++i) y[i] = static_cast<float>(tmp[i]);
    }
    return true;
}

bool generate_iq3_xxs(BlockIQ3_XXS* dst, size_t n, uint64_t seed, SynthDist dist) noexcept {
    if (!dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    SplitMix64 rng(seed ^ 0x1800000000000018ULL ^ (static_cast<uint64_t>(static_cast<int>(dist) + 1) * 0x517CC1B727220A95ULL));
    for (size_t b = 0; b < nb; ++b) {
        BlockIQ3_XXS& blk = dst[b];
        blk.d = pick_iq_scale_fp16(rng, dist, b);
        if (dist == SynthDist::kZeroAndUniform && (b & 3u) == 1u) {
            std::memset(blk.qs, 0x05, 64);
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                store_u32_le(blk.qs + 64 + 4 * ib32, 0x20000000u);
            }
        } else {
            for (int i = 0; i < 12; ++i) {
                store_u64_le(blk.qs + 8 * i, rng.next_u64());
            }
        }
    }
    return true;
}

bool dequantize_iq3_xxs_f64(const BlockIQ3_XXS* src, double* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        const double d = static_cast<double>(fp16_to_fp32(src[b].d));
        const uint8_t* qs = src[b].qs;
        const uint8_t* aux = src[b].qs + 64;
        double* y = dst + b * static_cast<size_t>(kQkK);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t aux32 = load_u32_le(aux + 4 * ib32);
            const double scale = static_cast<double>(2u * (aux32 >> 28) + 1u);
            const double factor = d * 0.25 * scale;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = kIqCodebooks.ksigns_iq2xs[(aux32 >> (7 * l)) & 0x7Fu];
                const uint32_t g0 = kIqCodebooks.iq3xxs_grid[qs[8 * ib32 + 2 * l + 0]];
                const uint32_t g1 = kIqCodebooks.iq3xxs_grid[qs[8 * ib32 + 2 * l + 1]];
                for (int m = 0; m < 4; ++m) {
                    const double mag0 = static_cast<double>((g0 >> (8 * m)) & 0xFFu);
                    const double sgn0 = ((signs >> m) & 1u) ? -1.0 : 1.0;
                    y[32 * ib32 + 8 * l + m] = factor * mag0 * sgn0;

                    const double mag1 = static_cast<double>((g1 >> (8 * m)) & 0xFFu);
                    const double sgn1 = ((signs >> (m + 4)) & 1u) ? -1.0 : 1.0;
                    y[32 * ib32 + 8 * l + 4 + m] = factor * mag1 * sgn1;
                }
            }
        }
    }
    return true;
}

bool dequantize_iq3_xxs(const BlockIQ3_XXS* src, float* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    double tmp[kQkK];
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        if (!dequantize_iq3_xxs_f64(src + b, tmp, static_cast<size_t>(kQkK))) return false;
        float* y = dst + b * static_cast<size_t>(kQkK);
        for (int i = 0; i < kQkK; ++i) y[i] = static_cast<float>(tmp[i]);
    }
    return true;
}

bool generate_iq3_s(BlockIQ3_S* dst, size_t n, uint64_t seed, SynthDist dist) noexcept {
    if (!dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    SplitMix64 rng(seed ^ 0x2100000000000021ULL ^ (static_cast<uint64_t>(static_cast<int>(dist) + 1) * 0x517CC1B727220A95ULL));
    for (size_t b = 0; b < nb; ++b) {
        BlockIQ3_S& blk = dst[b];
        blk.d = pick_iq_scale_fp16(rng, dist, b);
        if (dist == SynthDist::kZeroAndUniform && (b & 3u) == 1u) {
            std::memset(blk.qs, 0x07, sizeof(blk.qs));
            std::memset(blk.qh, 0x00, sizeof(blk.qh));
            std::memset(blk.signs, 0x00, sizeof(blk.signs));
            std::memset(blk.scales, 0x11, sizeof(blk.scales));
        } else {
            for (int i = 0; i < 8; ++i) {
                store_u64_le(blk.qs + 8 * i, rng.next_u64());
            }
            store_u64_le(blk.qh, rng.next_u64());
            for (int i = 0; i < 4; ++i) {
                store_u64_le(blk.signs + 8 * i, rng.next_u64());
            }
            store_u32_le(blk.scales, rng.next_u32());
        }
    }
    return true;
}

bool dequantize_iq3_s_f64(const BlockIQ3_S* src, double* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        const double d = static_cast<double>(fp16_to_fp32(src[b].d));
        const uint64_t qh = load_u64_le(src[b].qh);
        double* y = dst + b * static_cast<size_t>(kQkK);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sc_byte = src[b].scales[ib32 >> 1];
            const uint32_t sc4 = (ib32 & 1) ? static_cast<uint32_t>(sc_byte >> 4) : static_cast<uint32_t>(sc_byte & 0x0Fu);
            const double factor = d * static_cast<double>(2u * sc4 + 1u);  // K = 1.0
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = src[b].signs[4 * ib32 + l];
                const int qi0 = 8 * ib32 + 2 * l + 0;
                const int qi1 = 8 * ib32 + 2 * l + 1;
                const uint32_t g0 = kIqCodebooks.iq3s_grid[static_cast<uint32_t>(src[b].qs[qi0]) |
                                                           (static_cast<uint32_t>((qh >> qi0) & 1ULL) << 8)];
                const uint32_t g1 = kIqCodebooks.iq3s_grid[static_cast<uint32_t>(src[b].qs[qi1]) |
                                                           (static_cast<uint32_t>((qh >> qi1) & 1ULL) << 8)];
                for (int m = 0; m < 4; ++m) {
                    const double mag0 = static_cast<double>((g0 >> (8 * m)) & 0xFFu);
                    const double sgn0 = ((signs >> m) & 1u) ? -1.0 : 1.0;
                    y[32 * ib32 + 8 * l + m] = factor * mag0 * sgn0;

                    const double mag1 = static_cast<double>((g1 >> (8 * m)) & 0xFFu);
                    const double sgn1 = ((signs >> (m + 4)) & 1u) ? -1.0 : 1.0;
                    y[32 * ib32 + 8 * l + 4 + m] = factor * mag1 * sgn1;
                }
            }
        }
    }
    return true;
}

bool dequantize_iq3_s(const BlockIQ3_S* src, float* dst, size_t n) noexcept {
    if (!src || !dst || n == 0 || (n % static_cast<size_t>(kQkK)) != 0) {
        return false;
    }
    double tmp[kQkK];
    const size_t nb = n / static_cast<size_t>(kQkK);
    for (size_t b = 0; b < nb; ++b) {
        if (!dequantize_iq3_s_f64(src + b, tmp, static_cast<size_t>(kQkK))) return false;
        float* y = dst + b * static_cast<size_t>(kQkK);
        for (int i = 0; i < kQkK; ++i) y[i] = static_cast<float>(tmp[i]);
    }
    return true;
}

}  // namespace photon::quant
