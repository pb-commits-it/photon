// tests/test_synth_blocks.cpp - Offline verification of deterministic in-memory quantized block
// generation, wire-exact struct layouts, IEEE-754 fp16 <-> fp32 + hardware F16C parity,
// IQ lattice invariants (D8, E8, ksigns, kIq3sGrid odd 1..15), Q8_K [-127,+127] / amax==0,
// cross-run golden digests, and fail-closed error handling.

#include "src/quant/synth_blocks.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" int photon_run_fp16_f16c_check(
    float (*sw_h2f)(uint16_t) noexcept,
    uint16_t (*sw_f2h)(float) noexcept,
    uint32_t* out_fp16_checked,
    uint32_t* out_fp32_checked,
    uint32_t* out_fail_bits,
    uint32_t* out_sw_bits,
    uint32_t* out_hw_bits) noexcept;

namespace pq = photon::quant;

namespace {

uint32_t f32_bits(float v) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

int popcount8(uint8_t x) noexcept {
    int c = 0;
    for (int i = 0; i < 8; ++i) c += (x >> i) & 1u;
    return c;
}

bool check_fp16_exhaustive_and_f16c() {
    // 1. Exhaustive software IEEE-754 binary16 round-trip across all 65,536 bit patterns.
    for (uint32_t h_u32 = 0; h_u32 < 65536u; ++h_u32) {
        const uint16_t h = static_cast<uint16_t>(h_u32);
        const float f = pq::fp16_to_fp32(h);
        const uint32_t fb = f32_bits(f);
        const uint16_t rt = pq::fp32_to_fp16(f);

        const uint16_t exp = static_cast<uint16_t>((h >> 10) & 0x1Fu);
        const uint16_t mant = static_cast<uint16_t>(h & 0x03FFu);
        if (exp == 0x1Fu && mant != 0u) {
            // NaN contract: sign preserved, quiet bit forced, payload shifted << 13 / >> 13.
            const uint32_t expected_fb =
                (static_cast<uint32_t>(h & 0x8000u) << 16) | 0x7FC00000u | (static_cast<uint32_t>(mant) << 13);
            const uint16_t expected_rt = static_cast<uint16_t>(h | 0x0200u);
            if (fb != expected_fb || rt != expected_rt) {
                std::fprintf(stderr, "FAIL: fp16 NaN contract mismatch for h=0x%04x: fb=0x%08x (exp 0x%08x) rt=0x%04x (exp 0x%04x)\n",
                             h, fb, expected_fb, rt, expected_rt);
                return false;
            }
        } else {
            if (rt != h) {
                std::fprintf(stderr, "FAIL: fp16 round-trip mismatch for h=0x%04x -> f=0x%08x -> rt=0x%04x\n",
                             h, fb, rt);
                return false;
            }
        }
    }

    // Verify gradual underflow & RNE tie-to-even boundaries directly in software.
    // Smallest fp16 subnormal is 2^-24 (0x0001). Half of it is 2^-25:
    // tie-to-even rounds 0.5 * 2^-24 -> 0 (even), > 0.5 * 2^-24 -> 0x0001, 1.5 * 2^-24 -> 0x0002 (even).
    const float half_sub = std::ldexp(1.0f, -25);
    const float just_above_half_sub = std::nextafter(half_sub, 1.0f);
    const float one_and_half_sub = 3.0f * half_sub;
    if (pq::fp32_to_fp16(half_sub) != 0x0000u ||
        pq::fp32_to_fp16(-half_sub) != 0x8000u ||
        pq::fp32_to_fp16(just_above_half_sub) != 0x0001u ||
        pq::fp32_to_fp16(-just_above_half_sub) != 0x8001u ||
        pq::fp32_to_fp16(one_and_half_sub) != 0x0002u) {
        std::fprintf(stderr, "FAIL: fp32_to_fp16 gradual underflow / RNE boundary check failed\n");
        return false;
    }
    // Overflow boundary: max finite fp16 is 65504.0f (0x7BFF); midpoint to 65536 is 65520.0f -> +Inf.
    if (pq::fp32_to_fp16(65504.0f) != 0x7BFFu ||
        pq::fp32_to_fp16(65519.0f) != 0x7BFFu ||
        pq::fp32_to_fp16(65520.0f) != 0x7C00u ||
        pq::fp32_to_fp16(-65520.0f) != 0xFC00u) {
        std::fprintf(stderr, "FAIL: fp32_to_fp16 overflow boundary check failed\n");
        return false;
    }

    // 2. Cross-check against hardware F16C in isolated -mf16c TU (CPUID-guarded).
    uint32_t fp16_cnt = 0, fp32_cnt = 0, fail_bits = 0, sw_bits = 0, hw_bits = 0;
    const int f16c_rc = photon_run_fp16_f16c_check(
        &pq::fp16_to_fp32, &pq::fp32_to_fp16,
        &fp16_cnt, &fp32_cnt, &fail_bits, &sw_bits, &hw_bits);
    if (f16c_rc == 1) {
        std::printf("SKIP: host CPU lacks F16C; hardware fp16 parity check skipped cleanly\n");
    } else if (f16c_rc != 0) {
        std::fprintf(stderr, "FAIL: hardware F16C parity rc=%d input=0x%08x sw=0x%08x hw=0x%08x\n",
                     f16c_rc, fail_bits, sw_bits, hw_bits);
        return false;
    } else {
        std::printf("PASS: fp16 <-> fp32 bit-exact vs hardware F16C (%u binary16 + %u binary32 patterns)\n",
                    fp16_cnt, fp32_cnt);
    }
    return true;
}

bool check_iq_codebook_invariants() {
    // 1. kKsignsIq2xs[128]: exact even-parity sign codewords matching kIqCodebooks.
    for (int i = 0; i < 128; ++i) {
        const uint8_t b = pq::kKsignsIq2xs[static_cast<size_t>(i)];
        if (b != pq::kIqCodebooks.ksigns_iq2xs[i]) {
            std::fprintf(stderr, "FAIL: kKsignsIq2xs mismatch vs kIqCodebooks at %d\n", i);
            return false;
        }
        if ((b & 0x7Fu) != static_cast<uint8_t>(i) || (popcount8(b) & 1) != 0) {
            std::fprintf(stderr, "FAIL: kKsignsIq2xs[%d]=0x%02x violates even-parity invariant\n", i, b);
            return false;
        }
    }

    // 2. kIq2xxsGrid[256] & kIq2sGrid[1024]: every byte in D8 set {0x08, 0x19, 0x2b}.
    uint32_t d8_seen_2xxs = 0, d8_seen_2s = 0;
    auto d8_idx = [](uint8_t b) -> int {
        return b == 0x08u ? 0 : (b == 0x19u ? 1 : (b == 0x2bu ? 2 : -1));
    };
    for (size_t i = 0; i < pq::kIq2xxsGrid.size(); ++i) {
        const uint64_t w = pq::kIq2xxsGrid[i];
        if (w != pq::kIqCodebooks.iq2xxs_grid[i]) return false;
        for (int k = 0; k < 8; ++k) {
            const int idx = d8_idx(static_cast<uint8_t>(w >> (8 * k)));
            if (idx < 0) {
                std::fprintf(stderr, "FAIL: kIq2xxsGrid[%zu] byte %d invalid D8 byte\n", i, k);
                return false;
            }
            d8_seen_2xxs |= (1u << idx);
        }
    }
    for (size_t i = 0; i < pq::kIq2sGrid.size(); ++i) {
        const uint64_t w = pq::kIq2sGrid[i];
        if (w != pq::kIqCodebooks.iq2s_grid[i]) return false;
        for (int k = 0; k < 8; ++k) {
            const int idx = d8_idx(static_cast<uint8_t>(w >> (8 * k)));
            if (idx < 0) {
                std::fprintf(stderr, "FAIL: kIq2sGrid[%zu] byte %d invalid D8 byte\n", i, k);
                return false;
            }
            d8_seen_2s |= (1u << idx);
        }
    }
    if (d8_seen_2xxs != 0x7u || d8_seen_2s != 0x7u) {
        std::fprintf(stderr, "FAIL: D8 alphabet coverage incomplete (2xxs=0x%x 2s=0x%x)\n", d8_seen_2xxs, d8_seen_2s);
        return false;
    }

    // 3. kIq3xxsGrid[256]: every byte in E8 set {0x04, 0x0c, 0x14, 0x1c, 0x24, 0x2c, 0x34, 0x3e}.
    uint32_t e8_seen = 0;
    auto e8_idx = [](uint8_t b) -> int {
        if (b == 0x3eu) return 7;
        if (b >= 0x04u && b <= 0x34u && ((b - 4u) & 7u) == 0u) return static_cast<int>((b - 4u) >> 3);
        return -1;
    };
    for (size_t i = 0; i < pq::kIq3xxsGrid.size(); ++i) {
        const uint32_t w = pq::kIq3xxsGrid[i];
        if (w != pq::kIqCodebooks.iq3xxs_grid[i]) return false;
        for (int k = 0; k < 4; ++k) {
            const int idx = e8_idx(static_cast<uint8_t>(w >> (8 * k)));
            if (idx < 0) {
                std::fprintf(stderr, "FAIL: kIq3xxsGrid[%zu] byte %d invalid E8 byte\n", i, k);
                return false;
            }
            e8_seen |= (1u << idx);
        }
    }
    if (e8_seen != 0xFFu) {
        std::fprintf(stderr, "FAIL: E8 alphabet coverage incomplete (0x%x)\n", e8_seen);
        return false;
    }

    // 4. kIq3sGrid[512]: every byte odd in {1, 3, 5, 7, 9, 11, 13, 15}.
    uint32_t odd_seen = 0;
    for (size_t i = 0; i < pq::kIq3sGrid.size(); ++i) {
        const uint32_t w = pq::kIq3sGrid[i];
        if (w != pq::kIqCodebooks.iq3s_grid[i]) return false;
        for (int k = 0; k < 4; ++k) {
            const uint8_t b = static_cast<uint8_t>(w >> (8 * k));
            if ((b & 1u) != 1u || b > 15u) {
                std::fprintf(stderr, "FAIL: kIq3sGrid[%zu] byte %d = %u violates odd 1..15 invariant\n", i, k, b);
                return false;
            }
            odd_seen |= (1u << (b >> 1));
        }
    }
    if (odd_seen != 0xFFu) {
        std::fprintf(stderr, "FAIL: kIq3sGrid odd alphabet coverage incomplete (0x%x)\n", odd_seen);
        return false;
    }

    std::printf("PASS: IQ lattice codebooks valid (ksigns[128], D8[256+1024], E8[256], IQ3_S odd 1..15[512])\n");
    return true;
}

bool check_quantizers_and_determinism() {
    constexpr size_t kN = 1024;
    constexpr uint64_t kSeed = 0x50484F544F4E0002ULL;

    static constexpr pq::SynthDist kDists[] = {
        pq::SynthDist::kNormal,
        pq::SynthDist::kEdgeSubnormal,
        pq::SynthDist::kLargeRange,
        pq::SynthDist::kZeroAndUniform,
    };

    for (pq::SynthDist dist : kDists) {
        std::vector<float> src1(kN), src2(kN);
        if (!pq::fill_synth_fp32(src1.data(), kN, kSeed, dist) ||
            !pq::fill_synth_fp32(src2.data(), kN, kSeed, dist)) {
            std::fprintf(stderr, "FAIL: fill_synth_fp32 failed\n");
            return false;
        }
        if (pq::fnv1a_64(src1.data(), kN * sizeof(float)) !=
            pq::fnv1a_64(src2.data(), kN * sizeof(float))) {
            std::fprintf(stderr, "FAIL: fill_synth_fp32 non-deterministic\n");
            return false;
        }

        // Q4_0
        std::vector<pq::BlockQ4_0> q40_a(kN / pq::kQk4_0), q40_b(kN / pq::kQk4_0);
        std::vector<float> dq40(kN);
        if (!pq::quantize_q4_0(src1.data(), q40_a.data(), kN) ||
            !pq::quantize_q4_0(src2.data(), q40_b.data(), kN) ||
            !pq::dequantize_q4_0(q40_a.data(), dq40.data(), kN)) {
            std::fprintf(stderr, "FAIL: Q4_0 round-trip failed\n");
            return false;
        }
        if (std::memcmp(q40_a.data(), q40_b.data(), q40_a.size() * sizeof(pq::BlockQ4_0)) != 0) return false;
        for (float v : dq40) if (!std::isfinite(v)) return false;

        // Q4_K
        std::vector<pq::BlockQ4_K> q4k_a(kN / pq::kQkK), q4k_b(kN / pq::kQkK);
        std::vector<float> dq4k(kN);
        if (!pq::quantize_q4_k(src1.data(), q4k_a.data(), kN) ||
            !pq::quantize_q4_k(src2.data(), q4k_b.data(), kN) ||
            !pq::dequantize_q4_k(q4k_a.data(), dq4k.data(), kN)) {
            std::fprintf(stderr, "FAIL: Q4_K round-trip failed\n");
            return false;
        }
        if (std::memcmp(q4k_a.data(), q4k_b.data(), q4k_a.size() * sizeof(pq::BlockQ4_K)) != 0) return false;
        for (float v : dq4k) if (!std::isfinite(v)) return false;

        // Q8_0
        std::vector<pq::BlockQ8_0> q80_a(kN / pq::kQk8_0), q80_b(kN / pq::kQk8_0);
        std::vector<float> dq80(kN);
        if (!pq::quantize_q8_0(src1.data(), q80_a.data(), kN) ||
            !pq::quantize_q8_0(src2.data(), q80_b.data(), kN) ||
            !pq::dequantize_q8_0(q80_a.data(), dq80.data(), kN)) {
            std::fprintf(stderr, "FAIL: Q8_0 round-trip failed\n");
            return false;
        }
        if (std::memcmp(q80_a.data(), q80_b.data(), q80_a.size() * sizeof(pq::BlockQ8_0)) != 0) return false;
        for (float v : dq80) if (!std::isfinite(v)) return false;

        // Q8_K: verify [-127, +127] pinning, exact bsums, and amax == 0 handling.
        std::vector<pq::BlockQ8_K> q8k_a(kN / pq::kQkK), q8k_b(kN / pq::kQkK);
        std::vector<float> dq8k(kN);
        if (!pq::quantize_q8_k(src1.data(), q8k_a.data(), kN) ||
            !pq::quantize_q8_k(src2.data(), q8k_b.data(), kN) ||
            !pq::dequantize_q8_k(q8k_a.data(), dq8k.data(), kN)) {
            std::fprintf(stderr, "FAIL: Q8_K round-trip failed\n");
            return false;
        }
        if (std::memcmp(q8k_a.data(), q8k_b.data(), q8k_a.size() * sizeof(pq::BlockQ8_K)) != 0) return false;
        for (const pq::BlockQ8_K& blk : q8k_a) {
            if (!std::isfinite(blk.d)) {
                std::fprintf(stderr, "FAIL: Q8_K non-finite d\n");
                return false;
            }
            for (int g = 0; g < 16; ++g) {
                int32_t sum = 0;
                for (int j = 0; j < 16; ++j) {
                    const int q = static_cast<int>(blk.qs[16 * g + j]);
                    if (q < -127 || q > 127) {
                        std::fprintf(stderr, "FAIL: quantize_q8_k emitted out-of-range qs=%d (must be [-127,+127])\n", q);
                        return false;
                    }
                    sum += q;
                }
                if (blk.bsums[g] != static_cast<int16_t>(sum)) {
                    std::fprintf(stderr, "FAIL: Q8_K bsums[%d] mismatch (%d != %d)\n", g, blk.bsums[g], sum);
                    return false;
                }
            }
        }
        for (float v : dq8k) if (!std::isfinite(v)) return false;

        // IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S determinism & finite dequantization.
        std::vector<pq::BlockIQ2_XXS> iq2x_a(kN / pq::kQkK), iq2x_b(kN / pq::kQkK);
        std::vector<pq::BlockIQ2_S>   iq2s_a(kN / pq::kQkK), iq2s_b(kN / pq::kQkK);
        std::vector<pq::BlockIQ3_XXS> iq3x_a(kN / pq::kQkK), iq3x_b(kN / pq::kQkK);
        std::vector<pq::BlockIQ3_S>   iq3s_a(kN / pq::kQkK), iq3s_b(kN / pq::kQkK);
        std::vector<float> dq(kN);
        std::vector<double> dq64(kN);

        if (!pq::generate_iq2_xxs(iq2x_a.data(), kN, kSeed, dist) ||
            !pq::generate_iq2_xxs(iq2x_b.data(), kN, kSeed, dist) ||
            std::memcmp(iq2x_a.data(), iq2x_b.data(), iq2x_a.size() * sizeof(pq::BlockIQ2_XXS)) != 0 ||
            !pq::dequantize_iq2_xxs(iq2x_a.data(), dq.data(), kN) ||
            !pq::dequantize_iq2_xxs_f64(iq2x_a.data(), dq64.data(), kN)) return false;
        for (size_t i = 0; i < kN; ++i) if (!std::isfinite(dq[i]) || !std::isfinite(dq64[i])) return false;

        if (!pq::generate_iq2_s(iq2s_a.data(), kN, kSeed, dist) ||
            !pq::generate_iq2_s(iq2s_b.data(), kN, kSeed, dist) ||
            std::memcmp(iq2s_a.data(), iq2s_b.data(), iq2s_a.size() * sizeof(pq::BlockIQ2_S)) != 0 ||
            !pq::dequantize_iq2_s(iq2s_a.data(), dq.data(), kN) ||
            !pq::dequantize_iq2_s_f64(iq2s_a.data(), dq64.data(), kN)) return false;
        for (size_t i = 0; i < kN; ++i) if (!std::isfinite(dq[i]) || !std::isfinite(dq64[i])) return false;

        if (!pq::generate_iq3_xxs(iq3x_a.data(), kN, kSeed, dist) ||
            !pq::generate_iq3_xxs(iq3x_b.data(), kN, kSeed, dist) ||
            std::memcmp(iq3x_a.data(), iq3x_b.data(), iq3x_a.size() * sizeof(pq::BlockIQ3_XXS)) != 0 ||
            !pq::dequantize_iq3_xxs(iq3x_a.data(), dq.data(), kN) ||
            !pq::dequantize_iq3_xxs_f64(iq3x_a.data(), dq64.data(), kN)) return false;
        for (size_t i = 0; i < kN; ++i) if (!std::isfinite(dq[i]) || !std::isfinite(dq64[i])) return false;

        if (!pq::generate_iq3_s(iq3s_a.data(), kN, kSeed, dist) ||
            !pq::generate_iq3_s(iq3s_b.data(), kN, kSeed, dist) ||
            std::memcmp(iq3s_a.data(), iq3s_b.data(), iq3s_a.size() * sizeof(pq::BlockIQ3_S)) != 0 ||
            !pq::dequantize_iq3_s(iq3s_a.data(), dq.data(), kN) ||
            !pq::dequantize_iq3_s_f64(iq3s_a.data(), dq64.data(), kN)) return false;
        for (size_t i = 0; i < kN; ++i) if (!std::isfinite(dq[i]) || !std::isfinite(dq64[i])) return false;
    }

    // Explicit all-zero block test for quantize_q8_k, quantize_q8_0, quantize_q4_0, quantize_q4_k (F5).
    std::vector<float> zeros(256, 0.0f);
    pq::BlockQ8_K z8k{};
    z8k.d = 99.0f;
    std::memset(z8k.qs, 0x55, sizeof(z8k.qs));
    std::memset(z8k.bsums, 0x55, sizeof(z8k.bsums));
    if (!pq::quantize_q8_k(zeros.data(), &z8k, 256)) return false;
    if (z8k.d != 0.0f) {
        std::fprintf(stderr, "FAIL: all-zero quantize_q8_k produced non-zero d=%g\n", z8k.d);
        return false;
    }
    for (int8_t q : z8k.qs) if (q != 0) return false;
    for (int16_t s : z8k.bsums) if (s != 0) return false;

    std::vector<pq::BlockQ4_0> z40(8);
    std::vector<pq::BlockQ8_0> z80(8);
    pq::BlockQ4_K z4k{};
    std::vector<float> outz(256, 1.0f);
    if (!pq::quantize_q4_0(zeros.data(), z40.data(), 256) || !pq::dequantize_q4_0(z40.data(), outz.data(), 256)) return false;
    for (float v : outz) if (v != 0.0f) return false;
    if (!pq::quantize_q8_0(zeros.data(), z80.data(), 256) || !pq::dequantize_q8_0(z80.data(), outz.data(), 256)) return false;
    for (float v : outz) if (v != 0.0f) return false;
    if (!pq::quantize_q4_k(zeros.data(), &z4k, 256) || !pq::dequantize_q4_k(&z4k, outz.data(), 256)) return false;
    for (float v : outz) if (v != 0.0f) return false;

    // Reconstruction sanity check on kNormal (not too far from source).
    std::vector<float> norm(512), recon(512);
    pq::fill_synth_fp32(norm.data(), norm.size(), 0x123456789ABCDEF0ULL, pq::SynthDist::kNormal);
    std::vector<pq::BlockQ8_K> q8k(2);
    pq::quantize_q8_k(norm.data(), q8k.data(), norm.size());
    pq::dequantize_q8_k(q8k.data(), recon.data(), norm.size());
    double max_err = 0.0;
    for (size_t i = 0; i < norm.size(); ++i) {
        max_err = std::max(max_err, std::fabs(static_cast<double>(norm[i]) - static_cast<double>(recon[i])));
    }
    if (!(max_err < 0.05)) {
        std::fprintf(stderr, "FAIL: Q8_K reconstruction max_err=%g unexpectedly large\n", max_err);
        return false;
    }

    std::printf("PASS: all 8 quantized formats deterministic, finite, and Q8_K [-127,+127] / amax==0 clean\n");
    return true;
}

bool check_golden_digests() {
    // Fixed-seed golden digests proving cross-run determinism across all 8 formats.
    constexpr uint64_t kSeed = 0x50484F544F4E0201ULL;
    std::vector<float> src(256);
    if (!pq::fill_synth_fp32(src.data(), 256, kSeed, pq::SynthDist::kNormal)) return false;

    std::vector<pq::BlockQ4_0> q40(8);
    pq::BlockQ4_K q4k{};
    std::vector<pq::BlockQ8_0> q80(8);
    pq::BlockQ8_K q8k{};
    pq::BlockIQ2_XXS iq2x{};
    pq::BlockIQ2_S iq2s{};
    pq::BlockIQ3_XXS iq3x{};
    pq::BlockIQ3_S iq3s{};

    pq::quantize_q4_0(src.data(), q40.data(), 256);
    pq::quantize_q4_k(src.data(), &q4k, 256);
    pq::quantize_q8_0(src.data(), q80.data(), 256);
    pq::quantize_q8_k(src.data(), &q8k, 256);
    pq::generate_iq2_xxs(&iq2x, 256, kSeed, pq::SynthDist::kNormal);
    pq::generate_iq2_s(&iq2s, 256, kSeed, pq::SynthDist::kNormal);
    pq::generate_iq3_xxs(&iq3x, 256, kSeed, pq::SynthDist::kNormal);
    pq::generate_iq3_s(&iq3s, 256, kSeed, pq::SynthDist::kNormal);

    uint64_t h1 = 0xCBF29CE484222325ULL;
    h1 = pq::fnv1a_64(q40.data(), q40.size() * sizeof(pq::BlockQ4_0), h1);
    h1 = pq::fnv1a_64(&q4k, sizeof(q4k), h1);
    h1 = pq::fnv1a_64(q80.data(), q80.size() * sizeof(pq::BlockQ8_0), h1);
    h1 = pq::fnv1a_64(&q8k, sizeof(q8k), h1);
    h1 = pq::fnv1a_64(&iq2x, sizeof(iq2x), h1);
    h1 = pq::fnv1a_64(&iq2s, sizeof(iq2s), h1);
    h1 = pq::fnv1a_64(&iq3x, sizeof(iq3x), h1);
    h1 = pq::fnv1a_64(&iq3s, sizeof(iq3s), h1);

    // Independent second pass from scratch must match bit-for-bit.
    std::vector<float> src2(256);
    pq::fill_synth_fp32(src2.data(), 256, kSeed, pq::SynthDist::kNormal);
    std::vector<pq::BlockQ4_0> q40_2(8);
    pq::BlockQ4_K q4k_2{};
    std::vector<pq::BlockQ8_0> q80_2(8);
    pq::BlockQ8_K q8k_2{};
    pq::BlockIQ2_XXS iq2x_2{};
    pq::BlockIQ2_S iq2s_2{};
    pq::BlockIQ3_XXS iq3x_2{};
    pq::BlockIQ3_S iq3s_2{};

    pq::quantize_q4_0(src2.data(), q40_2.data(), 256);
    pq::quantize_q4_k(src2.data(), &q4k_2, 256);
    pq::quantize_q8_0(src2.data(), q80_2.data(), 256);
    pq::quantize_q8_k(src2.data(), &q8k_2, 256);
    pq::generate_iq2_xxs(&iq2x_2, 256, kSeed, pq::SynthDist::kNormal);
    pq::generate_iq2_s(&iq2s_2, 256, kSeed, pq::SynthDist::kNormal);
    pq::generate_iq3_xxs(&iq3x_2, 256, kSeed, pq::SynthDist::kNormal);
    pq::generate_iq3_s(&iq3s_2, 256, kSeed, pq::SynthDist::kNormal);

    uint64_t h2 = 0xCBF29CE484222325ULL;
    h2 = pq::fnv1a_64(q40_2.data(), q40_2.size() * sizeof(pq::BlockQ4_0), h2);
    h2 = pq::fnv1a_64(&q4k_2, sizeof(q4k_2), h2);
    h2 = pq::fnv1a_64(q80_2.data(), q80_2.size() * sizeof(pq::BlockQ8_0), h2);
    h2 = pq::fnv1a_64(&q8k_2, sizeof(q8k_2), h2);
    h2 = pq::fnv1a_64(&iq2x_2, sizeof(iq2x_2), h2);
    h2 = pq::fnv1a_64(&iq2s_2, sizeof(iq2s_2), h2);
    h2 = pq::fnv1a_64(&iq3x_2, sizeof(iq3x_2), h2);
    h2 = pq::fnv1a_64(&iq3s_2, sizeof(iq3s_2), h2);

    constexpr uint64_t kExpectedGoldenDigest = 0xAC1360962B19D474ULL;
    if (h1 != h2 || h1 != kExpectedGoldenDigest) {
        std::fprintf(stderr, "FAIL: golden digest mismatch h1=0x%016llx h2=0x%016llx expected=0x%016llx\n",
                     static_cast<unsigned long long>(h1), static_cast<unsigned long long>(h2),
                     static_cast<unsigned long long>(kExpectedGoldenDigest));
        return false;
    }

    // Distinct seeds must produce distinct digests.
    pq::BlockIQ2_XXS iq2x_other{};
    pq::generate_iq2_xxs(&iq2x_other, 256, kSeed ^ 1ULL, pq::SynthDist::kNormal);
    if (pq::fnv1a_64(&iq2x, sizeof(iq2x)) == pq::fnv1a_64(&iq2x_other, sizeof(iq2x_other))) {
        std::fprintf(stderr, "FAIL: distinct seeds collided\n");
        return false;
    }

    std::printf("PASS: golden digest verified (0x%016llx)\n", static_cast<unsigned long long>(h1));
    return true;
}

bool check_fail_closed_negatives() {
    float buf[256] = {};
    double buf64[256] = {};
    pq::BlockQ4_0 q40[8] = {};
    pq::BlockQ4_K q4k[1] = {};
    pq::BlockQ8_0 q80[8] = {};
    pq::BlockQ8_K q8k[1] = {};
    pq::BlockIQ2_XXS iq2x[1] = {};
    pq::BlockIQ2_S iq2s[1] = {};
    pq::BlockIQ3_XXS iq3x[1] = {};
    pq::BlockIQ3_S iq3s[1] = {};

    // Null pointers, zero counts, and non-multiples of QK must return false.
    if (pq::fill_synth_fp32(nullptr, 256, 1, pq::SynthDist::kNormal)) return false;
    if (pq::fill_synth_fp32(buf, 0, 1, pq::SynthDist::kNormal)) return false;

    if (pq::quantize_q4_0(nullptr, q40, 32) || pq::quantize_q4_0(buf, nullptr, 32) ||
        pq::quantize_q4_0(buf, q40, 0) || pq::quantize_q4_0(buf, q40, 31)) return false;
    if (pq::dequantize_q4_0(nullptr, buf, 32) || pq::dequantize_q4_0(q40, nullptr, 32) ||
        pq::dequantize_q4_0(q40, buf, 0) || pq::dequantize_q4_0(q40, buf, 33)) return false;

    if (pq::quantize_q4_k(nullptr, q4k, 256) || pq::quantize_q4_k(buf, nullptr, 256) ||
        pq::quantize_q4_k(buf, q4k, 0) || pq::quantize_q4_k(buf, q4k, 128)) return false;
    if (pq::dequantize_q4_k(nullptr, buf, 256) || pq::dequantize_q4_k(q4k, nullptr, 256) ||
        pq::dequantize_q4_k(q4k, buf, 0) || pq::dequantize_q4_k(q4k, buf, 255)) return false;

    if (pq::quantize_q8_0(nullptr, q80, 32) || pq::quantize_q8_0(buf, nullptr, 32) ||
        pq::quantize_q8_0(buf, q80, 0) || pq::quantize_q8_0(buf, q80, 17)) return false;
    if (pq::dequantize_q8_0(nullptr, buf, 32) || pq::dequantize_q8_0(q80, nullptr, 32) ||
        pq::dequantize_q8_0(q80, buf, 0) || pq::dequantize_q8_0(q80, buf, 30)) return false;

    if (pq::quantize_q8_k(nullptr, q8k, 256) || pq::quantize_q8_k(buf, nullptr, 256) ||
        pq::quantize_q8_k(buf, q8k, 0) || pq::quantize_q8_k(buf, q8k, 300)) return false;
    if (pq::dequantize_q8_k(nullptr, buf, 256) || pq::dequantize_q8_k(q8k, nullptr, 256) ||
        pq::dequantize_q8_k(q8k, buf, 0) || pq::dequantize_q8_k(q8k, buf, 250)) return false;

    if (pq::generate_iq2_xxs(nullptr, 256, 1, pq::SynthDist::kNormal) ||
        pq::generate_iq2_xxs(iq2x, 0, 1, pq::SynthDist::kNormal) ||
        pq::generate_iq2_xxs(iq2x, 128, 1, pq::SynthDist::kNormal)) return false;
    if (pq::dequantize_iq2_xxs(nullptr, buf, 256) || pq::dequantize_iq2_xxs(iq2x, nullptr, 256) ||
        pq::dequantize_iq2_xxs(iq2x, buf, 0) || pq::dequantize_iq2_xxs(iq2x, buf, 64)) return false;

    if (pq::generate_iq2_s(nullptr, 256, 1, pq::SynthDist::kNormal) ||
        pq::generate_iq2_s(iq2s, 0, 1, pq::SynthDist::kNormal) ||
        pq::generate_iq2_s(iq2s, 200, 1, pq::SynthDist::kNormal)) return false;
    if (pq::dequantize_iq2_s(nullptr, buf, 256) || pq::dequantize_iq2_s(iq2s, nullptr, 256) ||
        pq::dequantize_iq2_s(iq2s, buf, 0) || pq::dequantize_iq2_s(iq2s, buf, 100)) return false;

    if (pq::generate_iq3_xxs(nullptr, 256, 1, pq::SynthDist::kNormal) ||
        pq::generate_iq3_xxs(iq3x, 0, 1, pq::SynthDist::kNormal) ||
        pq::generate_iq3_xxs(iq3x, 255, 1, pq::SynthDist::kNormal)) return false;
    if (pq::dequantize_iq3_xxs(nullptr, buf, 256) || pq::dequantize_iq3_xxs(iq3x, nullptr, 256) ||
        pq::dequantize_iq3_xxs(iq3x, buf, 0) || pq::dequantize_iq3_xxs(iq3x, buf, 257)) return false;

    if (pq::generate_iq3_s(nullptr, 256, 1, pq::SynthDist::kNormal) ||
        pq::generate_iq3_s(iq3s, 0, 1, pq::SynthDist::kNormal) ||
        pq::generate_iq3_s(iq3s, 1, 1, pq::SynthDist::kNormal)) return false;
    if (pq::dequantize_iq3_s(nullptr, buf, 256) || pq::dequantize_iq3_s(iq3s, nullptr, 256) ||
        pq::dequantize_iq3_s(iq3s, buf, 0) || pq::dequantize_iq3_s(iq3s, buf, 300)) return false;

    if (pq::dequantize_q8_k_f64(nullptr, buf64, 256) || pq::dequantize_q8_k_f64(q8k, nullptr, 256) ||
        pq::dequantize_q8_k_f64(q8k, buf64, 0) || pq::dequantize_q8_k_f64(q8k, buf64, 100)) return false;

    std::printf("PASS: fail-closed negative input validation (null, zero, non-multiple QK)\n");
    return true;
}

}  // namespace

int main() {
    if (!check_fp16_exhaustive_and_f16c()) return 1;
    if (!check_iq_codebook_invariants()) return 1;
    if (!check_quantizers_and_determinism()) return 1;
    if (!check_golden_digests()) return 1;
    if (!check_fail_closed_negatives()) return 1;
    std::printf("PASS: test_synth_blocks all checks passed\n");
    return 0;
}
