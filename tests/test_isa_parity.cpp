// tests/test_isa_parity.cpp - Multi-ISA 0.000-ULP kernel parity & production Zen 5 verification suite.
//
// Verifies bit-exact (0.000 ULP, 0 uint32 bit diffs) parity across:
//   - COMDAT-isolated Scalar vs AVX2+FMA vs AVX-512 VNNI kernels (Q4_0, Q8_0, Q4_K, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S)
//   - Raw-operand saturating maddubs_dpwssd primitive (+32767 / -32768)
//   - Unmodified production src/kernels/cpu/zen5_glm_iq.cpp + src/kernels/cpu/zen5_glm_iq_asm.S
//     across zen5_glm_iq_rows, zen5_glm_iq_down_split, and zen5_glm_iq_gu_split (nt=1..5, nb=1..32)
//   - Sound a-priori dequantized FP64 oracle bound on normal-range scale products (dot/rows/down)
//   - Runtime CPUID gating (skip unavailable ISAs cleanly without SIGILL unless PHOTON_REQUIRE_AVX512=1)
//   - Fail-closed MAYA_NO_ZEN5_ASM / MAYA_NO_IQ512 env guard and --self-test-fault-injection negative control

#include "maya/kernels/cpu/iq_avx512.hpp"
#include "maya/kernels/cpu/zen5_glm_iq.hpp"
#include "src/kernels/cpu/isa_dot_kernels.hpp"
#include "src/quant/synth_blocks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__x86_64__) && defined(__ELF__)
#include <cpuid.h>
#endif

// ---- Constexpr .rodata codebook definitions exported for zen5_glm_iq.cpp (0 .init_array) ----
namespace {

consteval uint8_t local_make_ksign(uint8_t idx7) noexcept {
    int pop = 0;
    for (int b = 0; b < 7; ++b) pop += (idx7 >> b) & 1u;
    return static_cast<uint8_t>(idx7 | ((pop & 1) << 7));
}

template <size_t N>
consteval std::array<uint64_t, N> local_build_d8(uint64_t seed) noexcept {
    constexpr uint8_t kD8[3] = {0x08u, 0x19u, 0x2bu};
    std::array<uint64_t, N> out{};
    photon::quant::SplitMix64 rng(seed);
    for (size_t i = 0; i < N; ++i) {
        uint64_t w = 0;
        for (int k = 0; k < 8; ++k) {
            w |= static_cast<uint64_t>(kD8[rng.next_u64() % 3u]) << (8 * k);
        }
        out[i] = w;
    }
    return out;
}

consteval std::array<uint32_t, 256> local_build_e8(uint64_t seed) noexcept {
    constexpr uint8_t kE8[8] = {0x04u, 0x0cu, 0x14u, 0x1cu, 0x24u, 0x2cu, 0x34u, 0x3eu};
    std::array<uint32_t, 256> out{};
    photon::quant::SplitMix64 rng(seed);
    for (size_t i = 0; i < 256; ++i) {
        uint32_t w = 0;
        for (int k = 0; k < 4; ++k) {
            w |= static_cast<uint32_t>(kE8[rng.next_u64() & 7u]) << (8 * k);
        }
        out[i] = w;
    }
    return out;
}

consteval std::array<uint32_t, 512> local_build_iq3s(uint64_t seed) noexcept {
    constexpr uint8_t kOdd[8] = {1u, 3u, 5u, 7u, 9u, 11u, 13u, 15u};
    std::array<uint32_t, 512> out{};
    photon::quant::SplitMix64 rng(seed);
    for (size_t i = 0; i < 512; ++i) {
        uint32_t w = 0;
        for (int k = 0; k < 4; ++k) {
            w |= static_cast<uint32_t>(kOdd[rng.next_u64() & 7u]) << (8 * k);
        }
        out[i] = w;
    }
    return out;
}

consteval photon::quant::IqCodebooks local_build_all() noexcept {
    photon::quant::IqCodebooks cb{};
    for (size_t i = 0; i < 128; ++i) cb.ksigns_iq2xs[i] = local_make_ksign(static_cast<uint8_t>(i));
    const auto g2x = local_build_d8<256>(0x44385F4951325858ULL);
    const auto g2s = local_build_d8<1024>(0x44385F4951325300ULL);
    const auto g3x = local_build_e8(0x45385F4951335858ULL);
    const auto g3s = local_build_iq3s(0x4F44445F49513353ULL);
    for (size_t i = 0; i < 256; ++i) cb.iq2xxs_grid[i] = g2x[i];
    for (size_t i = 0; i < 1024; ++i) cb.iq2s_grid[i] = g2s[i];
    for (size_t i = 0; i < 256; ++i) cb.iq3xxs_grid[i] = g3x[i];
    for (size_t i = 0; i < 512; ++i) cb.iq3s_grid[i] = g3s[i];
    return cb;
}

constexpr photon::quant::IqCodebooks kExportedCb = local_build_all();

}  // namespace

#define PHOTON_E4(a, i)    (a)[(i) + 0], (a)[(i) + 1], (a)[(i) + 2], (a)[(i) + 3]
#define PHOTON_E16(a, i)   PHOTON_E4(a, (i) + 0), PHOTON_E4(a, (i) + 4), PHOTON_E4(a, (i) + 8), PHOTON_E4(a, (i) + 12)
#define PHOTON_E64(a, i)   PHOTON_E16(a, (i) + 0), PHOTON_E16(a, (i) + 16), PHOTON_E16(a, (i) + 32), PHOTON_E16(a, (i) + 48)
#define PHOTON_E128(a, i)  PHOTON_E64(a, (i) + 0), PHOTON_E64(a, (i) + 64)
#define PHOTON_E256(a, i)  PHOTON_E128(a, (i) + 0), PHOTON_E128(a, (i) + 128)
#define PHOTON_E512(a, i)  PHOTON_E256(a, (i) + 0), PHOTON_E256(a, (i) + 256)
#define PHOTON_E1024(a, i) PHOTON_E512(a, (i) + 0), PHOTON_E512(a, (i) + 512)

extern const uint8_t ksigns_iq2xs[128] = {PHOTON_E128(kExportedCb.ksigns_iq2xs, 0)};
extern const uint64_t iq2xxs_grid[256] = {PHOTON_E256(kExportedCb.iq2xxs_grid, 0)};
extern const uint64_t iq2s_grid[1024]  = {PHOTON_E1024(kExportedCb.iq2s_grid, 0)};
extern const uint32_t iq3xxs_grid[256] = {PHOTON_E256(kExportedCb.iq3xxs_grid, 0)};
extern const uint32_t iq3s_grid[512]   = {PHOTON_E512(kExportedCb.iq3s_grid, 0)};

// Aborting fallback stub proving zen5_glm_iq_rows never silently falls back on supported inputs.
namespace maya::kernels::cpu {
void iq512_rows(int type, const uint8_t*, size_t, int n,
                const void* const*, int nt, float* const*, int r0, int r1) noexcept {
    std::fprintf(stderr, "FATAL: unexpected fallback to iq512_rows(type=%d n=%d nt=%d r=[%d,%d))\n",
                 type, n, nt, r0, r1);
    std::abort();
}
}  // namespace maya::kernels::cpu

namespace pq = photon::quant;
namespace pk = photon::kernels;
namespace kc = maya::kernels::cpu;

namespace {

uint32_t f32_bits(float v) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

float bits_f32(uint32_t b) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

uint32_t ulp_distance(float a, float b) noexcept {
    const uint32_t ba = f32_bits(a);
    const uint32_t bb = f32_bits(b);
    if (ba == bb) return 0u;
    const auto to_ordered = [](uint32_t u) noexcept -> uint32_t {
        return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    };
    const uint32_t oa = to_ordered(ba);
    const uint32_t ob = to_ordered(bb);
    return oa > ob ? (oa - ob) : (ob - oa);
}

bool bit_exact_eq(float a, float b) noexcept {
    return f32_bits(a) == f32_bits(b);
}

bool env_is_nonzero(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

bool host_has_avx2_fma_f16c() noexcept {
#if defined(__x86_64__) && defined(__ELF__)
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    const bool osxsave = ((ecx >> 27) & 1u) != 0;
    const bool fma = ((ecx >> 12) & 1u) != 0;
    const bool f16c = ((ecx >> 29) & 1u) != 0;
    if (!osxsave || !fma || !f16c) return false;
    unsigned xcr0_lo = 0, xcr0_hi = 0;
    asm volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x06u) != 0x06u) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return ((ebx >> 5) & 1u) != 0;
#else
    return false;
#endif
}

bool host_has_avx512_vnni_vbmi() noexcept {
#if defined(__x86_64__) && defined(__ELF__)
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    const bool osxsave = ((ecx >> 27) & 1u) != 0;
    const bool fma = ((ecx >> 12) & 1u) != 0;
    const bool f16c = ((ecx >> 29) & 1u) != 0;
    if (!osxsave || !fma || !f16c) return false;
    unsigned xcr0_lo = 0, xcr0_hi = 0;
    asm volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0xE6u) != 0xE6u) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    const bool bmi2 = ((ebx >> 8) & 1u) != 0;
    const bool avx512f = ((ebx >> 16) & 1u) != 0;
    const bool avx512dq = ((ebx >> 17) & 1u) != 0;
    const bool avx512bw = ((ebx >> 30) & 1u) != 0;
    const bool avx512vl = ((ebx >> 31) & 1u) != 0;
    const bool avx512vbmi = ((ecx >> 1) & 1u) != 0;
    const bool avx512vnni = ((ecx >> 11) & 1u) != 0;
    return bmi2 && avx512f && avx512dq && avx512bw && avx512vl && avx512vbmi && avx512vnni;
#else
    return false;
#endif
}

struct GuardedMisalignedBuf {
    static constexpr size_t kGuard = 64;
    static constexpr uint8_t kCanary = 0xA5u;
    std::vector<uint8_t> raw;
    size_t offset = 0;
    size_t payload_bytes = 0;

    void init(const void* src, size_t bytes, size_t misalign) {
        payload_bytes = bytes;
        offset = kGuard + misalign;
        raw.assign(offset + bytes + kGuard, kCanary);
        if (src && bytes > 0) {
            std::memcpy(raw.data() + offset, src, bytes);
        }
    }

    const uint8_t* ptr() const noexcept { return raw.data() + offset; }

    bool canaries_intact() const noexcept {
        for (size_t i = 0; i < offset; ++i) {
            if (raw[i] != kCanary) return false;
        }
        for (size_t i = offset + payload_bytes; i < raw.size(); ++i) {
            if (raw[i] != kCanary) return false;
        }
        return true;
    }
};

size_t iq_block_bytes(int ggml_type) noexcept {
    switch (ggml_type) {
        case pq::kGgmlTypeIQ2_XXS: return sizeof(pq::BlockIQ2_XXS);
        case pq::kGgmlTypeIQ2_S: return sizeof(pq::BlockIQ2_S);
        case pq::kGgmlTypeIQ3_XXS: return sizeof(pq::BlockIQ3_XXS);
        case pq::kGgmlTypeIQ3_S: return sizeof(pq::BlockIQ3_S);
        default: return 0;
    }
}

bool generate_iq_raw(int ggml_type, uint8_t* dst, size_t n, uint64_t seed, pq::SynthDist dist) noexcept {
    switch (ggml_type) {
        case pq::kGgmlTypeIQ2_XXS:
            return pq::generate_iq2_xxs(reinterpret_cast<pq::BlockIQ2_XXS*>(dst), n, seed, dist);
        case pq::kGgmlTypeIQ2_S:
            return pq::generate_iq2_s(reinterpret_cast<pq::BlockIQ2_S*>(dst), n, seed, dist);
        case pq::kGgmlTypeIQ3_XXS:
            return pq::generate_iq3_xxs(reinterpret_cast<pq::BlockIQ3_XXS*>(dst), n, seed, dist);
        case pq::kGgmlTypeIQ3_S:
            return pq::generate_iq3_s(reinterpret_cast<pq::BlockIQ3_S*>(dst), n, seed, dist);
        default:
            return false;
    }
}

bool dequantize_iq_raw_f64(int ggml_type, const uint8_t* src, double* dst, size_t n) noexcept {
    switch (ggml_type) {
        case pq::kGgmlTypeIQ2_XXS:
            return pq::dequantize_iq2_xxs_f64(reinterpret_cast<const pq::BlockIQ2_XXS*>(src), dst, n);
        case pq::kGgmlTypeIQ2_S:
            return pq::dequantize_iq2_s_f64(reinterpret_cast<const pq::BlockIQ2_S*>(src), dst, n);
        case pq::kGgmlTypeIQ3_XXS:
            return pq::dequantize_iq3_xxs_f64(reinterpret_cast<const pq::BlockIQ3_XXS*>(src), dst, n);
        case pq::kGgmlTypeIQ3_S:
            return pq::dequantize_iq3_s_f64(reinterpret_cast<const pq::BlockIQ3_S*>(src), dst, n);
        default:
            return false;
    }
}

float reference_swiglu(float g, float u, float limit) noexcept {
    if (limit != std::numeric_limits<float>::infinity()) {
        g = std::fmin(g, limit);
        u = std::fmin(std::fmax(u, -limit), limit);
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

bool is_normal_or_zero_f32_scale(double prod) noexcept {
    const double ap = std::fabs(prod);
    return ap == 0.0 || ap >= std::ldexp(1.0, -126);
}

bool check_exported_codebooks_match_synth() {
    if (std::memcmp(ksigns_iq2xs, pq::kIqCodebooks.ksigns_iq2xs, sizeof(ksigns_iq2xs)) != 0 ||
        std::memcmp(iq2xxs_grid, pq::kIqCodebooks.iq2xxs_grid, sizeof(iq2xxs_grid)) != 0 ||
        std::memcmp(iq2s_grid, pq::kIqCodebooks.iq2s_grid, sizeof(iq2s_grid)) != 0 ||
        std::memcmp(iq3xxs_grid, pq::kIqCodebooks.iq3xxs_grid, sizeof(iq3xxs_grid)) != 0 ||
        std::memcmp(iq3s_grid, pq::kIqCodebooks.iq3s_grid, sizeof(iq3s_grid)) != 0) {
        std::fprintf(stderr, "FAIL: exported ggml codebook tables differ from photon::quant::kIqCodebooks\n");
        return false;
    }
    return true;
}

bool run_fault_injection_self_test() {
    std::vector<float> xf(256), yf(256);
    pq::fill_synth_fp32(xf.data(), 256, 0xFA017001ULL, pq::SynthDist::kNormal);
    pq::fill_synth_fp32(yf.data(), 256, 0xFA017002ULL, pq::SynthDist::kNormal);
    pq::BlockQ4_K q4k{};
    pq::BlockQ8_K q8k{};
    pq::quantize_q4_k(xf.data(), &q4k, 256);
    pq::quantize_q8_k(yf.data(), &q8k, 256);

    const float baseline = pk::dot_q4_k_q8_k_scalar(&q4k, &q8k, 1);
    const float faulted = bits_f32(f32_bits(baseline) ^ 1u);
    const uint32_t ulp = ulp_distance(baseline, faulted);
    if (!bit_exact_eq(baseline, faulted) && ulp == 1u) {
        std::fprintf(stderr,
                     "FAULT_INJECTED_DETECTED (expected non-zero exit): baseline=0x%08x faulted=0x%08x ulp=%u\n",
                     f32_bits(baseline), f32_bits(faulted), ulp);
        return false;  // Must exit non-zero!
    }
    std::fprintf(stderr, "ERROR: fault injection failed to trigger mismatch!\n");
    return true;
}

bool check_raw_maddubs_saturation(bool has_avx2, bool has_avx512) {
    pq::SplitMix64 rng(0x5A70AA7012345678ULL);
    static constexpr int kChunkCases[] = {1, 2, 4, 8};
    uint64_t checked_lanes = 0;

    for (int mode = 0; mode < 4; ++mode) {
        for (int nc : kChunkCases) {
            std::vector<uint8_t> a(static_cast<size_t>(nc) * 64);
            std::vector<int8_t> b(static_cast<size_t>(nc) * 64);
            std::vector<int16_t> sc(static_cast<size_t>(nc) * 32);

            for (size_t i = 0; i < a.size(); ++i) {
                if (mode == 0) {
                    // Forced positive saturation: 255 * 127 + 255 * 127 = 64770 -> +32767.
                    a[i] = 255u;
                    b[i] = 127;
                } else if (mode == 1) {
                    // Forced negative saturation: 255 * (-128) * 2 = -65280 -> -32768.
                    a[i] = 255u;
                    b[i] = static_cast<int8_t>(-128);
                } else if (mode == 2) {
                    // Alternating +32767 / -32768 saturation pairs.
                    a[i] = 255u;
                    b[i] = ((i / 2) & 1u) ? static_cast<int8_t>(-128) : static_cast<int8_t>(127);
                } else {
                    a[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
                    b[i] = static_cast<int8_t>(static_cast<int>(rng.next_u64() & 0xFFu) - 128);
                }
            }
            for (size_t i = 0; i < sc.size(); ++i) {
                if (mode == 1) {
                    sc[i] = static_cast<int16_t>((i & 1u) ? -32768 : 32767);
                } else {
                    sc[i] = static_cast<int16_t>(static_cast<int>(rng.next_u64() % 63u) - 31);
                }
            }

            int32_t ref16[16] = {};
            int32_t avx2_16[16] = {};
            int32_t avx512_16[16] = {};
            pk::maddubs_dpwssd_scalar(a.data(), b.data(), sc.data(), nc, ref16);
            if (has_avx2) {
                pk::maddubs_dpwssd_avx2(a.data(), b.data(), sc.data(), nc, avx2_16);
                for (int l = 0; l < 16; ++l) {
                    if (ref16[l] != avx2_16[l]) {
                        std::fprintf(stderr, "FAIL: maddubs_dpwssd AVX2 mismatch mode=%d nc=%d lane=%d (%d != %d)\n",
                                     mode, nc, l, avx2_16[l], ref16[l]);
                        return false;
                    }
                }
            }
            if (has_avx512) {
                pk::maddubs_dpwssd_avx512(a.data(), b.data(), sc.data(), nc, avx512_16);
                for (int l = 0; l < 16; ++l) {
                    if (ref16[l] != avx512_16[l]) {
                        std::fprintf(stderr, "FAIL: maddubs_dpwssd AVX512 mismatch mode=%d nc=%d lane=%d (%d != %d)\n",
                                     mode, nc, l, avx512_16[l], ref16[l]);
                        return false;
                    }
                }
            }
            checked_lanes += 16;
        }
    }

    // Explicitly verify saturation actually clamped to +32767 and -32768 (not wrap/exact).
    uint8_t a_sat[64];
    int8_t b_pos[64], b_neg[64];
    int16_t sc_one[32];
    std::memset(a_sat, 255, sizeof(a_sat));
    std::memset(b_pos, 127, sizeof(b_pos));
    std::memset(b_neg, static_cast<uint8_t>(-128), sizeof(b_neg));
    for (int16_t& s : sc_one) s = 1;
    int32_t out_pos[16] = {}, out_neg[16] = {};
    pk::maddubs_dpwssd_scalar(a_sat, b_pos, sc_one, 1, out_pos);
    pk::maddubs_dpwssd_scalar(a_sat, b_neg, sc_one, 1, out_neg);
    if (out_pos[0] != 2 * 32767 || out_neg[0] != 2 * -32768) {
        std::fprintf(stderr, "FAIL: saturation primitive did not saturate (+%d, %d)\n", out_pos[0], out_neg[0]);
        return false;
    }

    std::printf("PASS: raw maddubs_dpwssd saturation parity (%llu lanes, +32767/-32768 verified)\n",
                static_cast<unsigned long long>(checked_lanes));
    return true;
}

bool check_cross_isa_dot_kernels(bool has_avx2, bool has_avx512) {
    static constexpr int kNbCases[] = {1, 2, 3, 5, 7, 8, 15, 16, 17, 32};
    static constexpr size_t kMisaligns[] = {1, 3, 7, 13, 31};
    static constexpr pq::SynthDist kDists[] = {
        pq::SynthDist::kNormal,
        pq::SynthDist::kEdgeSubnormal,
        pq::SynthDist::kLargeRange,
        pq::SynthDist::kZeroAndUniform,
    };
    static constexpr int kIqTypes[] = {
        pq::kGgmlTypeIQ2_XXS,
        pq::kGgmlTypeIQ2_S,
        pq::kGgmlTypeIQ3_XXS,
        pq::kGgmlTypeIQ3_S,
    };

    uint64_t parity_checks = 0;
    uint64_t oracle_checks = 0;
    double worst_oracle_ratio = 0.0;
    uint32_t worst_oracle_ulp = 0;

    auto verify_oracle = [&](const char* tag, float y_f32, const double* w64, const double* a64,
                             size_t n, int nb, bool normal_scales, double custom_abs_sum = -1.0) -> bool {
        if (!normal_scales) return true;  // F2: subnormal-scale products tested in 0-ULP parity only.
        double y64 = 0.0;
        double abs_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double p = w64[i] * a64[i];
            y64 += p;
            abs_sum += std::fabs(p);
        }
        if (custom_abs_sum >= 0.0) abs_sum = custom_abs_sum;
        const double bound = static_cast<double>(nb + 8) * std::ldexp(1.0, -24) * abs_sum;
        const double err = std::fabs(static_cast<double>(y_f32) - y64);
        if (err > bound) {
            std::fprintf(stderr, "FAIL: FP64 oracle bound exceeded (%s nb=%d): err=%.9g > bound=%.9g (y=%.9g y64=%.9g)\n",
                         tag, nb, err, bound, static_cast<double>(y_f32), y64);
            return false;
        }
        if (bound > 0.0) {
            worst_oracle_ratio = std::max(worst_oracle_ratio, err / bound);
        }
        worst_oracle_ulp = std::max(worst_oracle_ulp, ulp_distance(y_f32, static_cast<float>(y64)));
        ++oracle_checks;
        return true;
    };

    // 1. Q4_0 x Q8_0 and Q8_0 x Q8_0 across all nb, dists, and misalignments.
    for (int d_idx = 0; d_idx < 4; ++d_idx) {
        const pq::SynthDist dist = kDists[d_idx];
        for (int nb : kNbCases) {
            const size_t n = static_cast<size_t>(nb) * pq::kQk4_0;
            std::vector<float> xf(n), yf(n);
            pq::fill_synth_fp32(xf.data(), n, 0x10010000ULL + static_cast<uint64_t>(nb * 31 + d_idx), dist);
            pq::fill_synth_fp32(yf.data(), n, 0x20020000ULL + static_cast<uint64_t>(nb * 37 + d_idx), dist);

            std::vector<pq::BlockQ4_0> q40(static_cast<size_t>(nb));
            std::vector<pq::BlockQ8_0> q80_x(static_cast<size_t>(nb));
            std::vector<pq::BlockQ8_0> q80_y(static_cast<size_t>(nb));
            pq::quantize_q4_0(xf.data(), q40.data(), n);
            pq::quantize_q8_0(xf.data(), q80_x.data(), n);
            pq::quantize_q8_0(yf.data(), q80_y.data(), n);

            const size_t mis = kMisaligns[static_cast<size_t>(nb + d_idx) % 5u];
            GuardedMisalignedBuf g_q40, g_q80x, g_q80y;
            g_q40.init(q40.data(), q40.size() * sizeof(pq::BlockQ4_0), mis);
            g_q80x.init(q80_x.data(), q80_x.size() * sizeof(pq::BlockQ8_0), mis);
            g_q80y.init(q80_y.data(), q80_y.size() * sizeof(pq::BlockQ8_0), (mis + 3u) % 31u + 1u);

            const auto* p40 = reinterpret_cast<const pq::BlockQ4_0*>(g_q40.ptr());
            const auto* p80x = reinterpret_cast<const pq::BlockQ8_0*>(g_q80x.ptr());
            const auto* p80y = reinterpret_cast<const pq::BlockQ8_0*>(g_q80y.ptr());

            const float r40_s = pk::dot_q4_0_q8_0_scalar(p40, p80y, nb);
            const float r80_s = pk::dot_q8_0_q8_0_scalar(p80x, p80y, nb);
            if (has_avx2) {
                const float r40_2 = pk::dot_q4_0_q8_0_avx2(p40, p80y, nb);
                const float r80_2 = pk::dot_q8_0_q8_0_avx2(p80x, p80y, nb);
                if (!bit_exact_eq(r40_s, r40_2) || !bit_exact_eq(r80_s, r80_2)) {
                    std::fprintf(stderr, "FAIL: Q4_0/Q8_0 AVX2 parity mismatch nb=%d dist=%d\n", nb, d_idx);
                    return false;
                }
                parity_checks += 2;
            }
            if (has_avx512) {
                const float r40_5 = pk::dot_q4_0_q8_0_avx512(p40, p80y, nb);
                const float r80_5 = pk::dot_q8_0_q8_0_avx512(p80x, p80y, nb);
                if (!bit_exact_eq(r40_s, r40_5) || !bit_exact_eq(r80_s, r80_5)) {
                    std::fprintf(stderr, "FAIL: Q4_0/Q8_0 AVX512 parity mismatch nb=%d dist=%d\n", nb, d_idx);
                    return false;
                }
                parity_checks += 2;
            }
            if (!g_q40.canaries_intact() || !g_q80x.canaries_intact() || !g_q80y.canaries_intact()) {
                std::fprintf(stderr, "FAIL: canary corruption in Q4_0/Q8_0 misaligned slab\n");
                return false;
            }

            // FP64 oracle check on normal-range scale products.
            std::vector<double> w40(n), w80(n), ay(n);
            pq::dequantize_q4_0_f64(q40.data(), w40.data(), n);
            pq::dequantize_q8_0_f64(q80_x.data(), w80.data(), n);
            pq::dequantize_q8_0_f64(q80_y.data(), ay.data(), n);
            bool norm40 = true, norm80 = true;
            for (int b = 0; b < nb; ++b) {
                const double dy = static_cast<double>(pq::fp16_to_fp32(q80_y[static_cast<size_t>(b)].d));
                if (!is_normal_or_zero_f32_scale(static_cast<double>(pq::fp16_to_fp32(q40[static_cast<size_t>(b)].d)) * dy)) {
                    norm40 = false;
                }
                if (!is_normal_or_zero_f32_scale(static_cast<double>(pq::fp16_to_fp32(q80_x[static_cast<size_t>(b)].d)) * dy)) {
                    norm80 = false;
                }
            }
            if (!verify_oracle("Q4_0", r40_s, w40.data(), ay.data(), n, nb, norm40)) return false;
            if (!verify_oracle("Q8_0", r80_s, w80.data(), ay.data(), n, nb, norm80)) return false;
        }
    }

    // 2. Q4_K x Q8_K and IQ{2_XXS, 2_S, 3_XXS, 3_S} x Q8_K across all nb, dists, misalignments, -128 wrap & subnormal d_y.
    for (int d_idx = 0; d_idx < 4; ++d_idx) {
        const pq::SynthDist dist = kDists[d_idx];
        for (int nb : kNbCases) {
            const size_t n = static_cast<size_t>(nb) * pq::kQkK;
            std::vector<float> xf(n), yf(n);
            pq::fill_synth_fp32(xf.data(), n, 0x30030000ULL + static_cast<uint64_t>(nb * 41 + d_idx), dist);
            pq::fill_synth_fp32(yf.data(), n, 0x40040000ULL + static_cast<uint64_t>(nb * 43 + d_idx), dist);

            std::vector<pq::BlockQ4_K> q4k(static_cast<size_t>(nb));
            std::vector<pq::BlockQ8_K> q8k(static_cast<size_t>(nb));
            pq::quantize_q4_k(xf.data(), q4k.data(), n);
            pq::quantize_q8_k(yf.data(), q8k.data(), n);

            // Also craft a -128 wrap-on-negate & FP32 subnormal d_y activation variant for 0-ULP cross-ISA parity.
            std::vector<pq::BlockQ8_K> q8k_edge = q8k;
            for (int b = 0; b < nb; ++b) {
                for (int k = 0; k < 256; k += 13) {
                    q8k_edge[static_cast<size_t>(b)].qs[k] = static_cast<int8_t>(-128);
                }
                if (dist == pq::SynthDist::kEdgeSubnormal && (b & 1) == 0) {
                    q8k_edge[static_cast<size_t>(b)].d = 1e-40f;
                }
                for (int g = 0; g < 16; ++g) {
                    int32_t s = 0;
                    for (int j = 0; j < 16; ++j) s += q8k_edge[static_cast<size_t>(b)].qs[16 * g + j];
                    q8k_edge[static_cast<size_t>(b)].bsums[g] = static_cast<int16_t>(s);
                }
            }

            const size_t mis_w = kMisaligns[static_cast<size_t>(nb + d_idx) % 5u];
            const size_t mis_y = kMisaligns[static_cast<size_t>(nb + d_idx + 2) % 5u];
            GuardedMisalignedBuf g_q4k, g_q8k, g_q8k_edge;
            g_q4k.init(q4k.data(), q4k.size() * sizeof(pq::BlockQ4_K), mis_w);
            g_q8k.init(q8k.data(), q8k.size() * sizeof(pq::BlockQ8_K), mis_y);
            g_q8k_edge.init(q8k_edge.data(), q8k_edge.size() * sizeof(pq::BlockQ8_K), mis_y);

            const auto* p4k = reinterpret_cast<const pq::BlockQ4_K*>(g_q4k.ptr());
            const auto* p8k = reinterpret_cast<const pq::BlockQ8_K*>(g_q8k.ptr());
            const auto* p8ke = reinterpret_cast<const pq::BlockQ8_K*>(g_q8k_edge.ptr());

            // Q4_K x Q8_K parity (both normal and -128/subnormal edge)
            for (const pq::BlockQ8_K* yptr : {p8k, p8ke}) {
                const float r_s = pk::dot_q4_k_q8_k_scalar(p4k, yptr, nb);
                if (has_avx2) {
                    const float r_2 = pk::dot_q4_k_q8_k_avx2(p4k, yptr, nb);
                    if (!bit_exact_eq(r_s, r_2)) {
                        std::fprintf(stderr, "FAIL: Q4_K AVX2 parity mismatch nb=%d dist=%d\n", nb, d_idx);
                        return false;
                    }
                    ++parity_checks;
                }
                if (has_avx512) {
                    const float r_5 = pk::dot_q4_k_q8_k_avx512(p4k, yptr, nb);
                    if (!bit_exact_eq(r_s, r_5)) {
                        std::fprintf(stderr, "FAIL: Q4_K AVX512 parity mismatch nb=%d dist=%d\n", nb, d_idx);
                        return false;
                    }
                    ++parity_checks;
                }
            }

            // Q4_K FP64 oracle check on non-wrapping q8k with normal-range scales.
            std::vector<double> w4k64(n), a64(n);
            pq::dequantize_q4_k_f64(q4k.data(), w4k64.data(), n);
            pq::dequantize_q8_k_f64(q8k.data(), a64.data(), n);
            bool norm4k = true;
            double abs_sum_4k = 0.0;
            for (int b = 0; b < nb; ++b) {
                const double dw = static_cast<double>(pq::fp16_to_fp32(q4k[static_cast<size_t>(b)].d));
                const double dmw = static_cast<double>(pq::fp16_to_fp32(q4k[static_cast<size_t>(b)].dmin));
                const double dy = static_cast<double>(q8k[static_cast<size_t>(b)].d);
                if (!is_normal_or_zero_f32_scale(dw * dy) || !is_normal_or_zero_f32_scale(dmw * dy)) {
                    norm4k = false;
                }
                for (int c = 0; c < 4; ++c) {
                    auto unpack_sm = [&](int j, uint8_t& sc, uint8_t& mn) {
                        const uint8_t* scb = q4k[static_cast<size_t>(b)].scales;
                        if (j < 4) {
                            sc = static_cast<uint8_t>(scb[j] & 63u);
                            mn = static_cast<uint8_t>(scb[j + 4] & 63u);
                        } else {
                            sc = static_cast<uint8_t>((scb[j + 4] & 0x0Fu) | ((scb[j - 4] >> 6) << 4));
                            mn = static_cast<uint8_t>((scb[j + 4] >> 4) | ((scb[j] >> 6) << 4));
                        }
                    };
                    uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
                    unpack_sm(2 * c, sc0, mn0);
                    unpack_sm(2 * c + 1, sc1, mn1);
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t byte = q4k[static_cast<size_t>(b)].qs[32 * c + l];
                        const size_t idx0 = static_cast<size_t>(b) * 256u + static_cast<size_t>(64 * c + l);
                        const size_t idx1 = idx0 + 32u;
                        abs_sum_4k += (std::fabs(dw * sc0 * (byte & 0x0Fu)) + std::fabs(dmw * mn0)) * std::fabs(a64[idx0]);
                        abs_sum_4k += (std::fabs(dw * sc1 * (byte >> 4)) + std::fabs(dmw * mn1)) * std::fabs(a64[idx1]);
                    }
                }
            }
            const float r4k_norm = pk::dot_q4_k_q8_k_scalar(p4k, p8k, nb);
            if (!verify_oracle("Q4_K", r4k_norm, w4k64.data(), a64.data(), n, nb, norm4k, abs_sum_4k)) return false;

            // All 4 GLM-5.3 IQ formats x Q8_K.
            for (int iq_type : kIqTypes) {
                const size_t bb = iq_block_bytes(iq_type);
                std::vector<uint8_t> iq_raw(static_cast<size_t>(nb) * bb);
                generate_iq_raw(iq_type, iq_raw.data(), n,
                                0x50050000ULL + static_cast<uint64_t>(iq_type * 1009 + nb * 17 + d_idx), dist);
                GuardedMisalignedBuf g_iq;
                g_iq.init(iq_raw.data(), iq_raw.size(), mis_w);

                for (const pq::BlockQ8_K* yptr : {p8k, p8ke}) {
                    const float r_s = pk::dot_iq_q8_k_scalar(iq_type, g_iq.ptr(), yptr, nb, &pq::kIqCodebooks);
                    if (has_avx2) {
                        const float r_2 = pk::dot_iq_q8_k_avx2(iq_type, g_iq.ptr(), yptr, nb, &pq::kIqCodebooks);
                        if (!bit_exact_eq(r_s, r_2)) {
                            std::fprintf(stderr, "FAIL: IQ(%d) AVX2 parity mismatch nb=%d dist=%d (0x%08x != 0x%08x)\n",
                                         iq_type, nb, d_idx, f32_bits(r_2), f32_bits(r_s));
                            return false;
                        }
                        ++parity_checks;
                    }
                    if (has_avx512) {
                        const float r_5 = pk::dot_iq_q8_k_avx512(iq_type, g_iq.ptr(), yptr, nb, &pq::kIqCodebooks);
                        if (!bit_exact_eq(r_s, r_5)) {
                            std::fprintf(stderr, "FAIL: IQ(%d) AVX512 parity mismatch nb=%d dist=%d (0x%08x != 0x%08x)\n",
                                         iq_type, nb, d_idx, f32_bits(r_5), f32_bits(r_s));
                            return false;
                        }
                        ++parity_checks;
                    }
                }
                if (!g_iq.canaries_intact()) {
                    std::fprintf(stderr, "FAIL: canary corruption in IQ(%d) misaligned slab\n", iq_type);
                    return false;
                }

                // FP64 oracle check on non-wrapping q8k with normal-range scales (F2).
                std::vector<double> wiq64(n);
                dequantize_iq_raw_f64(iq_type, iq_raw.data(), wiq64.data(), n);
                bool norm_iq = true;
                for (int b = 0; b < nb; ++b) {
                    uint16_t dh = 0;
                    std::memcpy(&dh, iq_raw.data() + static_cast<size_t>(b) * bb, 2);
                    const double dw = static_cast<double>(pq::fp16_to_fp32(dh));
                    const double dy = static_cast<double>(q8k[static_cast<size_t>(b)].d);
                    if (!is_normal_or_zero_f32_scale(dw * dy)) norm_iq = false;
                }
                const float riq_norm = pk::dot_iq_q8_k_scalar(iq_type, g_iq.ptr(), p8k, nb, &pq::kIqCodebooks);
                if (!verify_oracle("IQ", riq_norm, wiq64.data(), a64.data(), n, nb, norm_iq)) return false;
            }

            if (!g_q4k.canaries_intact() || !g_q8k.canaries_intact() || !g_q8k_edge.canaries_intact()) {
                std::fprintf(stderr, "FAIL: canary corruption in Q4_K/Q8_K misaligned slab\n");
                return false;
            }
        }
    }

    std::printf(
        "PASS: cross-ISA 0.000-ULP parity (%llu checks, 0 bit diffs); "
        "FP64 oracle bound (%llu normal-scale checks, worst err/bound=%.5f, max_ulp=%u)\n",
        static_cast<unsigned long long>(parity_checks),
        static_cast<unsigned long long>(oracle_checks),
        worst_oracle_ratio,
        worst_oracle_ulp);
    return true;
}

bool check_production_zen5_kernels(bool has_avx512, bool require_avx512) {
    static constexpr int kIqTypes[] = {
        pq::kGgmlTypeIQ2_XXS,
        pq::kGgmlTypeIQ2_S,
        pq::kGgmlTypeIQ3_XXS,
        pq::kGgmlTypeIQ3_S,
    };

    if (!has_avx512) {
        if (require_avx512) {
            std::fprintf(stderr, "FAIL: PHOTON_REQUIRE_AVX512=1 set but host lacks AVX-512 VNNI+VBMI\n");
            return false;
        }
        std::printf("SKIP: production zen5_glm_iq parity skipped on non-AVX-512 host (zero SIGILL)\n");
        return true;
    }

    for (int t : kIqTypes) {
        if (!kc::zen5_glm_iq_supported(t)) {
            std::fprintf(stderr, "FAIL: zen5_glm_iq_supported(%d) returned false on AVX-512 host\n", t);
            return false;
        }
    }
    if (kc::zen5_glm_iq_supported(99)) {
        std::fprintf(stderr, "FAIL: zen5_glm_iq_supported(99) unexpectedly returned true\n");
        return false;
    }

    static constexpr int kNbCases[] = {1, 2, 3, 5, 7, 8, 15, 16, 17, 32};
    static constexpr int kNtCases[] = {1, 2, 3, 4, 5};
    static constexpr size_t kMisaligns[] = {1, 3, 7, 13, 31};
    struct RowRange { int total_rows; int r0; int r1; };
    static constexpr RowRange kRanges[] = {
        {9, 0, 7},
        {9, 1, 6},
    };
    const float kSentinel = bits_f32(0xDEADBEEFu);

    uint64_t prod_lanes_checked = 0;
    uint64_t prod_oracle_checked = 0;
    double prod_worst_ratio = 0.0;

    for (int iq_type : kIqTypes) {
        const size_t bb = iq_block_bytes(iq_type);
        for (int nb : kNbCases) {
            const int n = nb * pq::kQkK;
            const size_t row_bytes = static_cast<size_t>(nb) * bb;
            constexpr int kTotalRows = 9;

            // Prepare gate, up, down matrices with mixed presets (normal + subnormal + large + uniform).
            std::vector<uint8_t> gate_raw(static_cast<size_t>(kTotalRows) * row_bytes);
            std::vector<uint8_t> up_raw(static_cast<size_t>(kTotalRows) * row_bytes);
            std::vector<uint8_t> down_raw(static_cast<size_t>(kTotalRows) * row_bytes);
            for (int r = 0; r < kTotalRows; ++r) {
                const pq::SynthDist dist = (r == 0) ? pq::SynthDist::kEdgeSubnormal
                                                    : ((r == 1) ? pq::SynthDist::kZeroAndUniform
                                                                : pq::SynthDist::kNormal);
                const uint64_t base_seed = 0x70000000ULL + static_cast<uint64_t>(iq_type * 4099 + nb * 97 + r * 13);
                generate_iq_raw(iq_type, gate_raw.data() + static_cast<size_t>(r) * row_bytes, static_cast<size_t>(n), base_seed + 1, dist);
                generate_iq_raw(iq_type, up_raw.data() + static_cast<size_t>(r) * row_bytes, static_cast<size_t>(n), base_seed + 2, dist);
                generate_iq_raw(iq_type, down_raw.data() + static_cast<size_t>(r) * row_bytes, static_cast<size_t>(n), base_seed + 3, dist);
            }

            const size_t mis_g = kMisaligns[static_cast<size_t>(iq_type + nb) % 5u];
            const size_t mis_u = kMisaligns[static_cast<size_t>(iq_type + nb + 1) % 5u];
            const size_t mis_d = kMisaligns[static_cast<size_t>(iq_type + nb + 2) % 5u];
            GuardedMisalignedBuf g_gate, g_up, g_down;
            g_gate.init(gate_raw.data(), gate_raw.size(), mis_g);
            g_up.init(up_raw.data(), up_raw.size(), mis_u);
            g_down.init(down_raw.data(), down_raw.size(), mis_d);

            // Prepare 5 token activations: tokens 0..2 non-wrapping normal, token 3 explicit -128 wrap, token 4 subnormal d_y.
            std::array<std::vector<pq::BlockQ8_K>, 5> acts;
            std::array<GuardedMisalignedBuf, 5> g_acts;
            const void* act_ptrs[5] = {};
            for (int t = 0; t < 5; ++t) {
                acts[static_cast<size_t>(t)].resize(static_cast<size_t>(nb));
                std::vector<float> af(static_cast<size_t>(n));
                const pq::SynthDist adist = (t == 4) ? pq::SynthDist::kEdgeSubnormal : pq::SynthDist::kNormal;
                pq::fill_synth_fp32(af.data(), static_cast<size_t>(n),
                                    0x80000000ULL + static_cast<uint64_t>(iq_type * 313 + nb * 29 + t), adist);
                pq::quantize_q8_k(af.data(), acts[static_cast<size_t>(t)].data(), static_cast<size_t>(n));
                if (t == 3) {
                    // Explicit int8_t(-128) wrap-on-negate case (cross-ISA / production 0-ULP only).
                    for (int b = 0; b < nb; ++b) {
                        for (int k = 0; k < 256; k += 11) {
                            acts[3][static_cast<size_t>(b)].qs[k] = static_cast<int8_t>(-128);
                        }
                    }
                }
                if (t == 4) {
                    // Explicit FP32 subnormal d_y = 1e-40 (F2: 0-ULP parity only, never FP64 oracle).
                    acts[4][0].d = 1e-40f;
                }
                const size_t mis_a = kMisaligns[static_cast<size_t>(t + nb) % 5u];
                g_acts[static_cast<size_t>(t)].init(
                    acts[static_cast<size_t>(t)].data(),
                    acts[static_cast<size_t>(t)].size() * sizeof(pq::BlockQ8_K),
                    mis_a);
                act_ptrs[t] = g_acts[static_cast<size_t>(t)].ptr();
            }

            // Test every (nt, row_range) combination for rows, down_split, and gu_split (clamp 10.0 and +inf).
            for (int nt : kNtCases) {
                for (const RowRange& rr : kRanges) {
                    std::array<std::vector<float>, 5> out_rows, out_down, out_gu;
                    float* p_rows[5] = {};
                    float* p_down[5] = {};
                    float* p_gu[5] = {};
                    for (int t = 0; t < nt; ++t) {
                        out_rows[static_cast<size_t>(t)].assign(static_cast<size_t>(rr.total_rows), kSentinel);
                        out_down[static_cast<size_t>(t)].assign(static_cast<size_t>(rr.total_rows), kSentinel);
                        out_gu[static_cast<size_t>(t)].assign(static_cast<size_t>(rr.total_rows), kSentinel);
                        p_rows[t] = out_rows[static_cast<size_t>(t)].data();
                        p_down[t] = out_down[static_cast<size_t>(t)].data();
                        p_gu[t] = out_gu[static_cast<size_t>(t)].data();
                    }

                    // 1. zen5_glm_iq_rows (guarded by zen5_glm_iq_supported above!)
                    kc::zen5_glm_iq_rows(iq_type, g_down.ptr(), row_bytes, n, act_ptrs, nt, p_rows, rr.r0, rr.r1);
                    // 2. zen5_glm_iq_down_split
                    if (!kc::zen5_glm_iq_down_split(iq_type, g_down.ptr(), row_bytes, n, act_ptrs, nt, p_down, rr.r0, rr.r1)) {
                        std::fprintf(stderr, "FAIL: zen5_glm_iq_down_split returned false (type=%d nb=%d nt=%d)\n", iq_type, nb, nt);
                        return false;
                    }

                    for (int t = 0; t < nt; ++t) {
                        const auto* yptr = reinterpret_cast<const pq::BlockQ8_K*>(act_ptrs[t]);
                        for (int r = 0; r < rr.total_rows; ++r) {
                            if (r < rr.r0 || r >= rr.r1) {
                                if (!bit_exact_eq(out_rows[static_cast<size_t>(t)][static_cast<size_t>(r)], kSentinel) ||
                                    !bit_exact_eq(out_down[static_cast<size_t>(t)][static_cast<size_t>(r)], kSentinel)) {
                                    std::fprintf(stderr, "FAIL: zen5 rows/down clobbered out-of-range row %d\n", r);
                                    return false;
                                }
                                continue;
                            }
                            const uint8_t* wrow = g_down.ptr() + static_cast<size_t>(r) * row_bytes;
                            const float ref = pk::dot_iq_q8_k_scalar(iq_type, wrow, yptr, nb, &pq::kIqCodebooks);
                            const float got_rows = out_rows[static_cast<size_t>(t)][static_cast<size_t>(r)];
                            const float got_down = out_down[static_cast<size_t>(t)][static_cast<size_t>(r)];
                            if (!bit_exact_eq(got_rows, ref) || !bit_exact_eq(got_down, ref)) {
                                std::fprintf(stderr,
                                             "FAIL: zen5 rows/down 0-ULP mismatch type=%d nb=%d nt=%d t=%d r=%d "
                                             "rows=0x%08x down=0x%08x ref=0x%08x\n",
                                             iq_type, nb, nt, t, r, f32_bits(got_rows), f32_bits(got_down), f32_bits(ref));
                                return false;
                            }
                            prod_lanes_checked += 2;

                            // FP64 oracle on normal-range non-wrapping tokens (t < 3, row >= 2) per F2.
                            if (t < 3 && r >= 2) {
                                std::vector<double> w64(static_cast<size_t>(n)), a64(static_cast<size_t>(n));
                                dequantize_iq_raw_f64(iq_type, down_raw.data() + static_cast<size_t>(r) * row_bytes,
                                                      w64.data(), static_cast<size_t>(n));
                                pq::dequantize_q8_k_f64(acts[static_cast<size_t>(t)].data(), a64.data(), static_cast<size_t>(n));
                                bool norm_ok = true;
                                for (int b = 0; b < nb; ++b) {
                                    uint16_t dh = 0;
                                    std::memcpy(&dh, down_raw.data() + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * bb, 2);
                                    if (!is_normal_or_zero_f32_scale(static_cast<double>(pq::fp16_to_fp32(dh)) *
                                                                     static_cast<double>(acts[static_cast<size_t>(t)][static_cast<size_t>(b)].d))) {
                                        norm_ok = false;
                                    }
                                }
                                if (norm_ok) {
                                    double y64 = 0.0, abs_sum = 0.0;
                                    for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
                                        const double p = w64[i] * a64[i];
                                        y64 += p;
                                        abs_sum += std::fabs(p);
                                    }
                                    const double bound = static_cast<double>(nb + 8) * std::ldexp(1.0, -24) * abs_sum;
                                    const double err = std::fabs(static_cast<double>(got_down) - y64);
                                    if (err > bound) {
                                        std::fprintf(stderr, "FAIL: zen5 down FP64 oracle violated (err=%.9g > bound=%.9g)\n", err, bound);
                                        return false;
                                    }
                                    if (bound > 0.0) prod_worst_ratio = std::max(prod_worst_ratio, err / bound);
                                    ++prod_oracle_checked;
                                }
                            }
                        }
                    }

                    // 3. zen5_glm_iq_gu_split with swiglu_limit in {10.0f, +inf}.
                    for (float limit : {10.0f, std::numeric_limits<float>::infinity()}) {
                        for (int t = 0; t < nt; ++t) {
                            std::fill(out_gu[static_cast<size_t>(t)].begin(), out_gu[static_cast<size_t>(t)].end(), kSentinel);
                        }
                        if (!kc::zen5_glm_iq_gu_split(iq_type, g_gate.ptr(), g_up.ptr(), row_bytes, n, act_ptrs, nt, p_gu,
                                                      rr.r0, rr.r1, limit)) {
                            std::fprintf(stderr, "FAIL: zen5_glm_iq_gu_split returned false (type=%d nb=%d nt=%d)\n", iq_type, nb, nt);
                            return false;
                        }
                        for (int t = 0; t < nt; ++t) {
                            const auto* yptr = reinterpret_cast<const pq::BlockQ8_K*>(act_ptrs[t]);
                            for (int r = 0; r < rr.total_rows; ++r) {
                                if (r < rr.r0 || r >= rr.r1) {
                                    if (!bit_exact_eq(out_gu[static_cast<size_t>(t)][static_cast<size_t>(r)], kSentinel)) {
                                        std::fprintf(stderr, "FAIL: zen5 gu_split clobbered out-of-range row %d\n", r);
                                        return false;
                                    }
                                    continue;
                                }
                                const float g_val = pk::dot_iq_q8_k_scalar(
                                    iq_type, g_gate.ptr() + static_cast<size_t>(r) * row_bytes, yptr, nb, &pq::kIqCodebooks);
                                const float u_val = pk::dot_iq_q8_k_scalar(
                                    iq_type, g_up.ptr() + static_cast<size_t>(r) * row_bytes, yptr, nb, &pq::kIqCodebooks);
                                const float ref_ff = reference_swiglu(g_val, u_val, limit);
                                const float got_ff = out_gu[static_cast<size_t>(t)][static_cast<size_t>(r)];
                                if (!bit_exact_eq(got_ff, ref_ff)) {
                                    std::fprintf(stderr,
                                                 "FAIL: zen5 gu_split 0-ULP mismatch type=%d nb=%d nt=%d t=%d r=%d limit=%g "
                                                 "got=0x%08x ref=0x%08x\n",
                                                 iq_type, nb, nt, t, r, static_cast<double>(limit),
                                                 f32_bits(got_ff), f32_bits(ref_ff));
                                    return false;
                                }
                                ++prod_lanes_checked;
                            }
                        }
                    }
                }
            }

            if (!g_gate.canaries_intact() || !g_up.canaries_intact() || !g_down.canaries_intact()) {
                std::fprintf(stderr, "FAIL: canary corruption in production zen5 weight slabs\n");
                return false;
            }
            for (int t = 0; t < 5; ++t) {
                if (!g_acts[static_cast<size_t>(t)].canaries_intact()) {
                    std::fprintf(stderr, "FAIL: canary corruption in production zen5 act slab %d\n", t);
                    return false;
                }
            }
        }

        // Out-of-contract rejection checks (nb = 33 -> n = 8448; n = 300 not multiple of 256; nt = 0).
        uint8_t dummy_w[128] = {};
        pq::BlockQ8_K dummy_y{};
        const void* dummy_act[1] = {&dummy_y};
        float dummy_out_buf[2] = {};
        float* dummy_out[1] = {dummy_out_buf};
        if (kc::zen5_glm_iq_down_split(iq_type, dummy_w, 66, 33 * 256, dummy_act, 1, dummy_out, 0, 1) ||
            kc::zen5_glm_iq_down_split(iq_type, dummy_w, 66, 300, dummy_act, 1, dummy_out, 0, 1) ||
            kc::zen5_glm_iq_down_split(iq_type, dummy_w, 66, 256, dummy_act, 0, dummy_out, 0, 1) ||
            kc::zen5_glm_iq_gu_split(iq_type, dummy_w, dummy_w, 66, 33 * 256, dummy_act, 1, dummy_out, 0, 1, 10.0f) ||
            kc::zen5_glm_iq_gu_split(iq_type, dummy_w, dummy_w, 66, 300, dummy_act, 1, dummy_out, 0, 1, 10.0f)) {
            std::fprintf(stderr, "FAIL: zen5_glm_iq accepted out-of-contract shape for type=%d\n", iq_type);
            return false;
        }
    }

    std::printf(
        "PASS: production zen5_glm_iq.cpp + .S bit-exact 0.000 ULP (%llu output lanes, 0 bit diffs; "
        "FP64 oracle %llu normal-scale down checks, worst err/bound=%.5f; out-of-contract rejected)\n",
        static_cast<unsigned long long>(prod_lanes_checked),
        static_cast<unsigned long long>(prod_oracle_checked),
        prod_worst_ratio);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    bool fault_injection = false;
    bool allow_env_disable = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--self-test-fault-injection") == 0) {
            fault_injection = true;
        } else if (std::strcmp(argv[i], "--allow-env-disable") == 0) {
            allow_env_disable = true;
        } else {
            std::fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
            return 2;
        }
    }

    if (fault_injection) {
        return run_fault_injection_self_test() ? 0 : 1;
    }

    const bool has_avx2 = host_has_avx2_fma_f16c();
    const bool has_avx512 = host_has_avx512_vnni_vbmi();
    const bool require_avx512 = env_is_nonzero("PHOTON_REQUIRE_AVX512");

    // Check env overrides BEFORE first cached zen5_ready() call (A2e).
    const bool no_zen5_asm = env_is_nonzero("MAYA_NO_ZEN5_ASM");
    const bool no_iq512 = env_is_nonzero("MAYA_NO_IQ512");
    if ((no_zen5_asm || no_iq512) && !allow_env_disable && (has_avx512 || require_avx512)) {
        std::fprintf(stderr,
                     "FAIL: MAYA_NO_ZEN5_ASM=%d MAYA_NO_IQ512=%d disables production Zen 5 kernels "
                     "(pass --allow-env-disable to override explicitly)\n",
                     no_zen5_asm ? 1 : 0, no_iq512 ? 1 : 0);
        return 1;
    }

    if (!has_avx2) {
        std::printf("SKIP: host CPU lacks AVX2+FMA+F16C; AVX2 parity checks skipped (zero SIGILL)\n");
    }
    if (!has_avx512 && !require_avx512) {
        std::printf("SKIP: host CPU lacks AVX-512 VNNI+VBMI; AVX-512 parity checks skipped (zero SIGILL)\n");
    }

    if (!check_exported_codebooks_match_synth()) return 1;
    if (!check_raw_maddubs_saturation(has_avx2, has_avx512)) return 1;
    if (!check_cross_isa_dot_kernels(has_avx2, has_avx512)) return 1;
    if (!check_production_zen5_kernels(has_avx512, require_avx512)) return 1;

    std::printf("PASS: test_isa_parity all checks passed\n");
    return 0;
}
