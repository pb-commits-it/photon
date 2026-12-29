// tests/zen5_asm_parity_test.cpp - Standalone 0.000-ULP bit-exactness test for zen5_glm_iq_4proj_nb_nt1_4_asm.
//
// Links directly against src/kernels/cpu/zen5_glm_iq_asm.S without requiring upstream Project Maya headers.
// Verifies all four token-count dispatch loops (.Lnb_nt1, .Lnb_nt2, .Lnb_nt3, .Lnb_nt4_loop) across
// nb in {1, 2, 8, 16, 32} against an exact scalar C++ reference reproducing AVX-512 VNNI integer
// accumulation (vpsubb -> vpblendmb -> vpmaddubsw -> vpdpwssd -> 16-to-8 int32 fold) and per-superblock
// FP32 FMA order (vmulps + vfmadd231ps) to 0.000 ULP (uint32_t bit-identical on every lane).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(__x86_64__) && defined(__ELF__)
#include <cpuid.h>

extern "C" void zen5_glm_iq_4proj_nb_nt1_4_asm(
    float* acc, const void* sb_arr, const void* const* act_q8k, int nb, int nt) noexcept;
#endif

namespace {

struct BlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(BlockQ8K) == 292, "BlockQ8K stride must match zen5_glm_iq_asm.S (292 B)");
static_assert(offsetof(BlockQ8K, d) == 0, "BlockQ8K.d must be at offset 0");
static_assert(offsetof(BlockQ8K, qs) == 4, "BlockQ8K.qs must be at offset 4");

struct alignas(64) Zen5Gu2rSuperblock {
    uint8_t gg0[4][64];
    uint8_t ug0[4][64];
    int16_t gs0[4][32];
    int16_t us0[4][32];
    uint8_t gg1[4][64];
    uint8_t ug1[4][64];
    int16_t gs1[4][32];
    int16_t us1[4][32];
    uint64_t gm0[4];
    uint64_t um0[4];
    uint64_t gm1[4];
    uint64_t um1[4];
    float dg0;
    float du0;
    float dg1;
    float du1;
    float pad[12];
};
static_assert(sizeof(Zen5Gu2rSuperblock) == 2240, "Zen5Gu2rSuperblock stride must be 2240 B");
static_assert(offsetof(Zen5Gu2rSuperblock, gg0) == 0, "gg0 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, ug0) == 256, "ug0 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, gs0) == 512, "gs0 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, us0) == 768, "us0 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, gg1) == 1024, "gg1 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, ug1) == 1280, "ug1 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, gs1) == 1536, "gs1 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, us1) == 1792, "us1 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, gm0) == 2048, "gm0 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, um0) == 2080, "um0 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, gm1) == 2112, "gm1 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, um1) == 2144, "um1 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, dg0) == 2176, "dg0 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, du0) == 2180, "du0 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, dg1) == 2184, "dg1 offset mismatch");
static_assert(offsetof(Zen5Gu2rSuperblock, du1) == 2188, "du1 offset mismatch");

constexpr uint32_t kSentinelBits = 0xDEADBEEFu;

uint32_t float_to_bits(float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

float bits_to_float(uint32_t bits) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

int16_t sat_i16(int32_t v) noexcept {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return static_cast<int16_t>(v);
}

#if defined(__x86_64__) && defined(__ELF__)
bool host_supports_avx512_vnni_fma() noexcept {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    const bool osxsave = ((ecx >> 27) & 1u) != 0;
    const bool fma     = ((ecx >> 12) & 1u) != 0;
    if (!osxsave || !fma) return false;

    unsigned xcr0_lo = 0, xcr0_hi = 0;
    asm volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0xE6u) != 0xE6u) return false;

    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    const bool avx512f    = ((ebx >> 16) & 1u) != 0;
    const bool avx512dq   = ((ebx >> 17) & 1u) != 0;
    const bool avx512bw   = ((ebx >> 30) & 1u) != 0;
    const bool avx512vl   = ((ebx >> 31) & 1u) != 0;
    const bool avx512vnni = ((ecx >> 11) & 1u) != 0;
    return avx512f && avx512dq && avx512bw && avx512vl && avx512vnni;
}

__attribute__((noinline))
void scalar_reference_4proj(
    float* acc, const Zen5Gu2rSuperblock* sb_arr, const BlockQ8K* const* act, int nb, int nt) noexcept {
    for (int t = 0; t < nt; ++t) {
        for (int k = 0; k < 32; ++k) {
            acc[t * 32 + k] = 0.0f;
        }
    }

    for (int b = 0; b < nb; ++b) {
        const Zen5Gu2rSuperblock& sb = sb_arr[b];
        const uint8_t (*grids[4])[64]  = {sb.gg0, sb.ug0, sb.gg1, sb.ug1};
        const int16_t (*scales[4])[32] = {sb.gs0, sb.us0, sb.gs1, sb.us1};
        const uint64_t* masks[4]       = {sb.gm0, sb.um0, sb.gm1, sb.um1};
        const float d_w[4]             = {sb.dg0, sb.du0, sb.dg1, sb.du1};

        for (int t = 0; t < nt; ++t) {
            const BlockQ8K& y = act[t][b];
            for (int p = 0; p < 4; ++p) {
                std::array<int32_t, 16> acc_i32{};
                for (int j = 0; j < 4; ++j) {
                    const uint64_t mask = masks[p][j];
                    std::array<int16_t, 32> madd{};
                    for (int w = 0; w < 32; ++w) {
                        const int k0 = 2 * w;
                        const int k1 = k0 + 1;
                        const int8_t raw0 = y.qs[64 * j + k0];
                        const int8_t raw1 = y.qs[64 * j + k1];
                        const int8_t neg0 = static_cast<int8_t>(static_cast<uint8_t>(0u - static_cast<uint8_t>(raw0)));
                        const int8_t neg1 = static_cast<int8_t>(static_cast<uint8_t>(0u - static_cast<uint8_t>(raw1)));
                        const int8_t ys0  = ((mask >> k0) & 1ULL) ? neg0 : raw0;
                        const int8_t ys1  = ((mask >> k1) & 1ULL) ? neg1 : raw1;
                        const int32_t prod =
                            static_cast<int32_t>(grids[p][j][k0]) * static_cast<int32_t>(ys0) +
                            static_cast<int32_t>(grids[p][j][k1]) * static_cast<int32_t>(ys1);
                        madd[static_cast<size_t>(w)] = sat_i16(prod);
                    }
                    for (int lane = 0; lane < 16; ++lane) {
                        const int32_t dp =
                            static_cast<int32_t>(madd[static_cast<size_t>(2 * lane)]) *
                                static_cast<int32_t>(scales[p][j][2 * lane]) +
                            static_cast<int32_t>(madd[static_cast<size_t>(2 * lane + 1)]) *
                                static_cast<int32_t>(scales[p][j][2 * lane + 1]);
                        acc_i32[static_cast<size_t>(lane)] = static_cast<int32_t>(
                            static_cast<uint32_t>(acc_i32[static_cast<size_t>(lane)]) +
                            static_cast<uint32_t>(dp));
                    }
                }

                const float d_prod = d_w[p] * y.d;
                float* out8 = acc + t * 32 + p * 8;
                for (int m = 0; m < 8; ++m) {
                    const int32_t folded = static_cast<int32_t>(
                        static_cast<uint32_t>(acc_i32[static_cast<size_t>(m)]) +
                        static_cast<uint32_t>(acc_i32[static_cast<size_t>(m + 8)]));
                    out8[m] = std::fmaf(d_prod, static_cast<float>(folded), out8[m]);
                }
            }
        }
    }
}

void fill_inputs(
    std::vector<Zen5Gu2rSuperblock>& sbs,
    std::array<std::vector<BlockQ8K>, 4>& acts,
    int nb,
    uint32_t seed,
    bool stress_edge_mode) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> scale_dist(-0.075f, 0.075f);
    static constexpr uint8_t kIqGridChoices[] = {
        0x01u, 0x03u, 0x04u, 0x08u, 0x0cu, 0x14u, 0x19u, 0x1cu, 0x24u, 0x2bu, 0x2cu, 0x34u, 0x3eu
    };

    sbs.resize(static_cast<size_t>(nb));
    for (int t = 0; t < 4; ++t) {
        acts[static_cast<size_t>(t)].resize(static_cast<size_t>(nb));
    }

    for (int b = 0; b < nb; ++b) {
        Zen5Gu2rSuperblock& sb = sbs[static_cast<size_t>(b)];
        std::memset(&sb, 0, sizeof(sb));
        uint8_t (*grids[4])[64]  = {sb.gg0, sb.ug0, sb.gg1, sb.ug1};
        int16_t (*scales[4])[32] = {sb.gs0, sb.us0, sb.gs1, sb.us1};
        uint64_t* masks[4]       = {sb.gm0, sb.um0, sb.gm1, sb.um1};

        for (int p = 0; p < 4; ++p) {
            for (int j = 0; j < 4; ++j) {
                if (stress_edge_mode && j == 0) {
                    masks[p][j] = (p == 0) ? 0ULL : ((p == 1) ? ~0ULL : 0xAAAAAAAAAAAAAAAAULL);
                } else {
                    masks[p][j] = rng();
                }
                for (int k = 0; k < 64; ++k) {
                    if (stress_edge_mode) {
                        grids[p][j][k] = static_cast<uint8_t>(rng() & 0xFFu);
                    } else {
                        grids[p][j][k] = kIqGridChoices[rng() % (sizeof(kIqGridChoices) / sizeof(kIqGridChoices[0]))];
                    }
                }
                for (int w = 0; w < 32; ++w) {
                    if (stress_edge_mode) {
                        scales[p][j][w] = static_cast<int16_t>(static_cast<int>(rng() % 63u) - 31);
                    } else {
                        scales[p][j][w] = static_cast<int16_t>(2 * static_cast<int>(rng() % 16u) + 1);
                    }
                }
            }
        }
        sb.dg0 = scale_dist(rng);
        sb.du0 = scale_dist(rng);
        sb.dg1 = scale_dist(rng);
        sb.du1 = scale_dist(rng);

        for (int t = 0; t < 4; ++t) {
            BlockQ8K& y = acts[static_cast<size_t>(t)][static_cast<size_t>(b)];
            std::memset(&y, 0, sizeof(y));
            y.d = scale_dist(rng);
            for (int k = 0; k < 256; ++k) {
                if (stress_edge_mode && (k % 17 == 0)) {
                    y.qs[k] = static_cast<int8_t>(-128);
                } else {
                    y.qs[k] = static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);
                }
            }
        }
    }
}

__attribute__((noinline))
int run_avx512_parity_suite() noexcept {
    static constexpr int kNbCases[] = {1, 2, 8, 16, 32};
    static constexpr int kNtCases[] = {1, 2, 3, 4};

    uint64_t total_lanes_checked = 0;
    uint64_t total_cases_checked = 0;

    for (int mode = 0; mode < 2; ++mode) {
        const bool stress_edge_mode = (mode == 1);
        for (int nb : kNbCases) {
            std::vector<Zen5Gu2rSuperblock> sbs;
            std::array<std::vector<BlockQ8K>, 4> acts;
            fill_inputs(sbs, acts, nb, 0x5A350001u + static_cast<uint32_t>(nb * 37 + mode * 997), stress_edge_mode);

            const void* act_ptrs[4] = {
                acts[0].data(),
                acts[1].data(),
                acts[2].data(),
                acts[3].data(),
            };
            const BlockQ8K* ref_ptrs[4] = {
                acts[0].data(),
                acts[1].data(),
                acts[2].data(),
                acts[3].data(),
            };

            for (int nt : kNtCases) {
                alignas(64) float acc_asm[4 * 32];
                alignas(64) float acc_ref[4 * 32];
                const float sentinel = bits_to_float(kSentinelBits);
                std::fill(std::begin(acc_asm), std::end(acc_asm), sentinel);
                std::fill(std::begin(acc_ref), std::end(acc_ref), sentinel);

                zen5_glm_iq_4proj_nb_nt1_4_asm(acc_asm, sbs.data(), act_ptrs, nb, nt);
                scalar_reference_4proj(acc_ref, sbs.data(), ref_ptrs, nb, nt);

                const int active_lanes = nt * 32;
                for (int i = 0; i < active_lanes; ++i) {
                    const uint32_t b_asm = float_to_bits(acc_asm[i]);
                    const uint32_t b_ref = float_to_bits(acc_ref[i]);
                    if (b_asm != b_ref) {
                        std::fprintf(
                            stderr,
                            "FAIL (mode=%s nb=%d nt=%d lane=%d): asm=%.9g (0x%08x) != ref=%.9g (0x%08x)\n",
                            stress_edge_mode ? "stress" : "iq",
                            nb, nt, i,
                            static_cast<double>(acc_asm[i]), b_asm,
                            static_cast<double>(acc_ref[i]), b_ref);
                        return 1;
                    }
                }
                for (int i = active_lanes; i < 4 * 32; ++i) {
                    const uint32_t b_asm = float_to_bits(acc_asm[i]);
                    if (b_asm != kSentinelBits) {
                        std::fprintf(
                            stderr,
                            "FAIL (mode=%s nb=%d nt=%d tail=%d): clobbered inactive lane (0x%08x != 0x%08x)\n",
                            stress_edge_mode ? "stress" : "iq",
                            nb, nt, i, b_asm, kSentinelBits);
                        return 1;
                    }
                }

                total_lanes_checked += static_cast<uint64_t>(active_lanes);
                ++total_cases_checked;
            }
        }
    }

    std::printf(
        "PASS: zen5_glm_iq_4proj_nb_nt1_4_asm bit-exact 0.000 ULP across %llu cases "
        "(nt=1..4, nb={1,2,8,16,32}, iq+stress, %llu FP32 lanes, 0 bit diffs)\n",
        static_cast<unsigned long long>(total_cases_checked),
        static_cast<unsigned long long>(total_lanes_checked));
    return 0;
}
#endif

}  // namespace

int main() {
#if defined(__x86_64__) && defined(__ELF__)
    if (!host_supports_avx512_vnni_fma()) {
        std::printf("SKIP: host CPU lacks AVX-512F/BW/DQ/VL/VNNI + FMA (CPUID/XGETBV check)\n");
        return 0;
    }
    return run_avx512_parity_suite();
#else
    std::printf("SKIP: zen5_glm_iq_asm.S parity test requires x86-64 ELF host\n");
    return 0;
#endif
}
