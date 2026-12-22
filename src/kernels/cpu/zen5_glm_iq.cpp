// src/kernels/cpu/zen5_glm_iq.cpp - Zen 5 2-plane Lattice VBMI + VPDPWSSD bare-metal kernels for GLM MoE.
//
// Two specialized paths, both 0.000-ULP bit-identical to ggml-cpu vec_dot:
//   1. nt = 1..2 (1-token decode & 2-token micro-windows): 100% register-resident VBMI + VPDPWSSD
//      (0 bytes of intermediate stack traffic; VBMI LUTs hoisted in ZMM registers across all rows;
//      4 projections computed in lockstep per Q8_K superblock load).
//   2. nt >= 3 (MTP / DFlash2 verify windows): paired 2-plane VBMI superblock decode + hand-written
//      zen5_glm_iq_4proj_nb_nt1_4_asm amortizing weight decode across all window tokens (+31% GU).

#include "maya/kernels/cpu/zen5_glm_iq.hpp"
#include "maya/kernels/cpu/iq_avx512.hpp"
#include "maya/kernels/cpu/expert_layout.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>
#if !defined(_MSC_VER)
#include <cpuid.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__x86_64__) && defined(__ELF__)
extern "C" void zen5_glm_iq_4proj_nb_nt1_4_asm(
    float* acc, const void* sb_arr, const void* const* act_q8k, int nb, int nt) noexcept;
#endif

#if defined(_MSC_VER)
#define MAYA_ZEN5_INLINE __forceinline
#else
#define MAYA_ZEN5_INLINE inline __attribute__((always_inline))
#endif

namespace maya::kernels::cpu {
namespace {

static_assert(sizeof(block_q8_K) == 292, "block_q8_K stride must be 292 bytes for zen5_glm_iq_asm.S");

MAYA_ZEN5_INLINE float h2f(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}
MAYA_ZEN5_INLINE uint16_t u16(const uint8_t* p) noexcept { uint16_t v; std::memcpy(&v, p, 2); return v; }
MAYA_ZEN5_INLINE uint32_t u32(const uint8_t* p) noexcept { uint32_t v; std::memcpy(&v, p, 4); return v; }
MAYA_ZEN5_INLINE uint64_t u64(const uint8_t* p) noexcept { uint64_t v; std::memcpy(&v, p, 8); return v; }

MAYA_ZEN5_INLINE float hsum_ggml(__m256 x) noexcept {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

MAYA_ZEN5_INLINE __m256 fold_i32_to_ps(__m512i a) noexcept {
    return _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1)));
}

alignas(64) uint8_t g_iq2xxs_pk[2][256];
alignas(64) uint8_t g_iq2s_pk[2][4][256];
alignas(64) uint8_t g_iq3xxs_pk[2][256];
alignas(64) uint8_t g_iq3s_pk_lo[2][256];
alignas(64) uint8_t g_iq3s_pk_hi[2][256];
alignas(64) uint8_t g_ksigns_vbmi[128];

int enc_d8_byte(uint8_t b) noexcept { return b == 0x08u ? 0 : (b == 0x19u ? 1 : (b == 0x2bu ? 2 : -1)); }
int enc_e8_byte(uint8_t b) noexcept {
    if (b == 0x3eu) return 7;
    if (b >= 0x04u && b <= 0x34u && ((b - 4u) & 7u) == 0u) return (int) ((b - 4u) >> 3);
    return -1;
}

bool init_tables() noexcept {
    for (int i = 0; i < 128; ++i) g_ksigns_vbmi[i] = ksigns_iq2xs[i];
    for (int i = 0; i < 256; ++i) {
        const uint64_t w2x = iq2xxs_grid[i];
        uint8_t p0 = 0, p1 = 0;
        for (int k = 0; k < 4; ++k) {
            const int c0 = enc_d8_byte((uint8_t) (w2x >> (8 * k)));
            const int c1 = enc_d8_byte((uint8_t) (w2x >> (8 * (k + 4))));
            if (c0 < 0 || c1 < 0) return false;
            p0 |= (uint8_t) (c0 << (2 * k));
            p1 |= (uint8_t) (c1 << (2 * k));
        }
        g_iq2xxs_pk[0][i] = p0;
        g_iq2xxs_pk[1][i] = p1;

        for (int q = 0; q < 4; ++q) {
            const uint64_t w2s = iq2s_grid[256 * q + i];
            uint8_t s0 = 0, s1 = 0;
            for (int k = 0; k < 4; ++k) {
                const int c0 = enc_d8_byte((uint8_t) (w2s >> (8 * k)));
                const int c1 = enc_d8_byte((uint8_t) (w2s >> (8 * (k + 4))));
                if (c0 < 0 || c1 < 0) return false;
                s0 |= (uint8_t) (c0 << (2 * k));
                s1 |= (uint8_t) (c1 << (2 * k));
            }
            g_iq2s_pk[0][q][i] = s0;
            g_iq2s_pk[1][q][i] = s1;
        }

        const uint32_t wx = iq3xxs_grid[i];
        const int e0 = enc_e8_byte((uint8_t) wx), e1 = enc_e8_byte((uint8_t) (wx >> 8));
        const int e2 = enc_e8_byte((uint8_t) (wx >> 16)), e3 = enc_e8_byte((uint8_t) (wx >> 24));
        if (e0 < 0 || e1 < 0 || e2 < 0 || e3 < 0) return false;
        g_iq3xxs_pk[0][i] = (uint8_t) (e0 | (e1 << 4));
        g_iq3xxs_pk[1][i] = (uint8_t) (e2 | (e3 << 4));

        const uint32_t wl = iq3s_grid[i];
        const uint32_t wh = iq3s_grid[256 + i];
        g_iq3s_pk_lo[0][i] = (uint8_t) (((wl & 0xFFu) >> 1) | ((((wl >> 8) & 0xFFu) >> 1) << 4));
        g_iq3s_pk_lo[1][i] = (uint8_t) ((((wl >> 16) & 0xFFu) >> 1) | ((((wl >> 24) & 0xFFu) >> 1) << 4));
        g_iq3s_pk_hi[0][i] = (uint8_t) (((wh & 0xFFu) >> 1) | ((((wh >> 8) & 0xFFu) >> 1) << 4));
        g_iq3s_pk_hi[1][i] = (uint8_t) ((((wh >> 16) & 0xFFu) >> 1) | ((((wh >> 24) & 0xFFu) >> 1) << 4));
    }
    return true;
}

bool cpu_zen5_isa_ok() noexcept {
#if defined(__x86_64__) && defined(__ELF__)
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    const bool osxsave = ((ecx >> 27) & 1u) != 0;
    const bool fma     = ((ecx >> 12) & 1u) != 0;
    const bool f16c    = ((ecx >> 29) & 1u) != 0;
    if (!osxsave || !fma || !f16c) return false;
    unsigned xcr0_lo = 0, xcr0_hi = 0;
    asm volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0xE6u) != 0xE6u) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    const bool bmi2       = ((ebx >> 8)  & 1u) != 0;
    const bool avx512f    = ((ebx >> 16) & 1u) != 0;
    const bool avx512dq   = ((ebx >> 17) & 1u) != 0;
    const bool avx512bw   = ((ebx >> 30) & 1u) != 0;
    const bool avx512vl   = ((ebx >> 31) & 1u) != 0;
    const bool avx512vbmi = ((ecx >> 1)  & 1u) != 0;
    const bool avx512vnni = ((ecx >> 11) & 1u) != 0;
    return bmi2 && avx512f && avx512dq && avx512bw && avx512vl && avx512vbmi && avx512vnni;
#else
    return false;
#endif
}

bool zen5_ready() noexcept {
    static const bool ok = []() noexcept {
        const char* off = std::getenv("MAYA_NO_ZEN5_ASM");
        if (off != nullptr && off[0] != 0 && std::atoi(off) != 0) return false;
        const char* no512 = std::getenv("MAYA_NO_IQ512");
        if (no512 != nullptr && no512[0] != 0 && std::atoi(no512) != 0) return false;
        return cpu_zen5_isa_ok() && init_tables();
    }();
    return ok;
}

inline int prefetch_ahead() noexcept {
    static const int v = [] {
        const char* e = std::getenv("MAYA_IQ_PREFETCH");
        return e ? std::atoi(e) : 2048;
    }();
    return v;
}

MAYA_ZEN5_INLINE __m512i vbmi_lut256(const uint8_t* tab256, __m512i q64, __mmask64 hi7) noexcept {
    const __m512i t0 = _mm512_load_si512((const void*) (tab256 + 0));
    const __m512i t1 = _mm512_load_si512((const void*) (tab256 + 64));
    const __m512i t2 = _mm512_load_si512((const void*) (tab256 + 128));
    const __m512i t3 = _mm512_load_si512((const void*) (tab256 + 192));
    return _mm512_mask_blend_epi8(hi7, _mm512_permutex2var_epi8(t0, q64, t1),
                                       _mm512_permutex2var_epi8(t2, q64, t3));
}

MAYA_ZEN5_INLINE void vbmi_planes_to_chunks(__m512i p0, __m512i p1, __m512i p2, __m512i p3, __m512i out[4]) noexcept {
    const __m512i u01_lo = _mm512_unpacklo_epi8(p0, p1);
    const __m512i u01_hi = _mm512_unpackhi_epi8(p0, p1);
    const __m512i u23_lo = _mm512_unpacklo_epi8(p2, p3);
    const __m512i u23_hi = _mm512_unpackhi_epi8(p2, p3);
    const __m512i s0 = _mm512_unpacklo_epi16(u01_lo, u23_lo);
    const __m512i s1 = _mm512_unpackhi_epi16(u01_lo, u23_lo);
    const __m512i s2 = _mm512_unpacklo_epi16(u01_hi, u23_hi);
    const __m512i s3 = _mm512_unpackhi_epi16(u01_hi, u23_hi);
    const __m512i t0 = _mm512_shuffle_i32x4(s0, s1, _MM_SHUFFLE(1, 0, 1, 0));
    const __m512i t1 = _mm512_shuffle_i32x4(s2, s3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m512i t2 = _mm512_shuffle_i32x4(s0, s1, _MM_SHUFFLE(3, 2, 3, 2));
    const __m512i t3 = _mm512_shuffle_i32x4(s2, s3, _MM_SHUFFLE(3, 2, 3, 2));
    out[0] = _mm512_shuffle_i32x4(t0, t1, _MM_SHUFFLE(2, 0, 2, 0));
    out[1] = _mm512_shuffle_i32x4(t0, t1, _MM_SHUFFLE(3, 1, 3, 1));
    out[2] = _mm512_shuffle_i32x4(t2, t3, _MM_SHUFFLE(2, 0, 2, 0));
    out[3] = _mm512_shuffle_i32x4(t2, t3, _MM_SHUFFLE(3, 1, 3, 1));
}

MAYA_ZEN5_INLINE void expand_sc32_to_8zmm(__m512i sc32, __m512i gs4[4], __m512i us4[4]) noexcept {
    __m512i idx = _mm512_set_epi16(
        3,3,3,3,3,3,3,3, 2,2,2,2,2,2,2,2, 1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0);
    const __m512i step4 = _mm512_set1_epi16(4);
    gs4[0] = _mm512_permutexvar_epi16(idx, sc32); idx = _mm512_add_epi16(idx, step4);
    gs4[1] = _mm512_permutexvar_epi16(idx, sc32); idx = _mm512_add_epi16(idx, step4);
    gs4[2] = _mm512_permutexvar_epi16(idx, sc32); idx = _mm512_add_epi16(idx, step4);
    gs4[3] = _mm512_permutexvar_epi16(idx, sc32); idx = _mm512_add_epi16(idx, step4);
    us4[0] = _mm512_permutexvar_epi16(idx, sc32); idx = _mm512_add_epi16(idx, step4);
    us4[1] = _mm512_permutexvar_epi16(idx, sc32); idx = _mm512_add_epi16(idx, step4);
    us4[2] = _mm512_permutexvar_epi16(idx, sc32); idx = _mm512_add_epi16(idx, step4);
    us4[3] = _mm512_permutexvar_epi16(idx, sc32);
}

MAYA_ZEN5_INLINE void unpack_d8_pk_pair(__m512i pk0, __m512i pk1, __m512i gg4[4], __m512i ug4[4]) noexcept {
    const __m512i lut_ev = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0x08, 0x19, 0x2b, 0, 0x08, 0x19, 0x2b, 0, 0x08, 0x19, 0x2b, 0, 0x08, 0x19, 0x2b, 0));
    const __m512i lut_od = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0x08, 0x08, 0x08, 0x08, 0x19, 0x19, 0x19, 0x19, 0x2b, 0x2b, 0x2b, 0x2b, 0, 0, 0, 0));
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const __m512i n0_lo = _mm512_and_si512(pk0, m0f);
    const __m512i n0_hi = _mm512_and_si512(_mm512_srli_epi16(pk0, 4), m0f);
    const __m512i n1_lo = _mm512_and_si512(pk1, m0f);
    const __m512i n1_hi = _mm512_and_si512(_mm512_srli_epi16(pk1, 4), m0f);
    const __m512i p0 = _mm512_shuffle_epi8(lut_ev, n0_lo), p1 = _mm512_shuffle_epi8(lut_od, n0_lo);
    const __m512i p2 = _mm512_shuffle_epi8(lut_ev, n0_hi), p3 = _mm512_shuffle_epi8(lut_od, n0_hi);
    const __m512i p4 = _mm512_shuffle_epi8(lut_ev, n1_lo), p5 = _mm512_shuffle_epi8(lut_od, n1_lo);
    const __m512i p6 = _mm512_shuffle_epi8(lut_ev, n1_hi), p7 = _mm512_shuffle_epi8(lut_od, n1_hi);

    const __m512i u01_lo = _mm512_unpacklo_epi8(p0, p1), u01_hi = _mm512_unpackhi_epi8(p0, p1);
    const __m512i u23_lo = _mm512_unpacklo_epi8(p2, p3), u23_hi = _mm512_unpackhi_epi8(p2, p3);
    const __m512i u45_lo = _mm512_unpacklo_epi8(p4, p5), u45_hi = _mm512_unpackhi_epi8(p4, p5);
    const __m512i u67_lo = _mm512_unpacklo_epi8(p6, p7), u67_hi = _mm512_unpackhi_epi8(p6, p7);

    auto trans4x4 = [](__m512i a0, __m512i a1, __m512i a2, __m512i a3,
                       __m512i& r0, __m512i& r1, __m512i& r2, __m512i& r3) {
        const __m512i t0 = _mm512_shuffle_i32x4(a0, a1, _MM_SHUFFLE(1, 0, 1, 0));
        const __m512i t1 = _mm512_shuffle_i32x4(a2, a3, _MM_SHUFFLE(1, 0, 1, 0));
        const __m512i t2 = _mm512_shuffle_i32x4(a0, a1, _MM_SHUFFLE(3, 2, 3, 2));
        const __m512i t3 = _mm512_shuffle_i32x4(a2, a3, _MM_SHUFFLE(3, 2, 3, 2));
        r0 = _mm512_shuffle_i32x4(t0, t1, _MM_SHUFFLE(2, 0, 2, 0));
        r1 = _mm512_shuffle_i32x4(t0, t1, _MM_SHUFFLE(3, 1, 3, 1));
        r2 = _mm512_shuffle_i32x4(t2, t3, _MM_SHUFFLE(2, 0, 2, 0));
        r3 = _mm512_shuffle_i32x4(t2, t3, _MM_SHUFFLE(3, 1, 3, 1));
    };
    {
        const __m512i q03_0 = _mm512_unpacklo_epi16(u01_lo, u23_lo);
        const __m512i q03_1 = _mm512_unpackhi_epi16(u01_lo, u23_lo);
        const __m512i q47_0 = _mm512_unpacklo_epi16(u45_lo, u67_lo);
        const __m512i q47_1 = _mm512_unpackhi_epi16(u45_lo, u67_lo);
        trans4x4(_mm512_unpacklo_epi32(q03_0, q47_0), _mm512_unpackhi_epi32(q03_0, q47_0),
                 _mm512_unpacklo_epi32(q03_1, q47_1), _mm512_unpackhi_epi32(q03_1, q47_1),
                 gg4[0], gg4[2], ug4[0], ug4[2]);
    }
    {
        const __m512i q03_0 = _mm512_unpacklo_epi16(u01_hi, u23_hi);
        const __m512i q03_1 = _mm512_unpackhi_epi16(u01_hi, u23_hi);
        const __m512i q47_0 = _mm512_unpacklo_epi16(u45_hi, u67_hi);
        const __m512i q47_1 = _mm512_unpackhi_epi16(u45_hi, u67_hi);
        trans4x4(_mm512_unpacklo_epi32(q03_0, q47_0), _mm512_unpackhi_epi32(q03_0, q47_0),
                 _mm512_unpacklo_epi32(q03_1, q47_1), _mm512_unpackhi_epi32(q03_1, q47_1),
                 gg4[1], gg4[3], ug4[1], ug4[3]);
    }
}

// Register-direct extraction of 8 x 64-bit sign masks from one __m512i (zero memory stores!)
MAYA_ZEN5_INLINE void signs_zmm_to_masks(__m512i signs, uint64_t gm4[4], uint64_t um4[4]) noexcept {
    const __m256i lo = _mm512_castsi512_si256(signs);
    const __m256i hi = _mm512_extracti64x4_epi64(signs, 1);
    gm4[0] = (uint64_t) _mm256_extract_epi64(lo, 0);
    gm4[1] = (uint64_t) _mm256_extract_epi64(lo, 1);
    gm4[2] = (uint64_t) _mm256_extract_epi64(lo, 2);
    gm4[3] = (uint64_t) _mm256_extract_epi64(lo, 3);
    um4[0] = (uint64_t) _mm256_extract_epi64(hi, 0);
    um4[1] = (uint64_t) _mm256_extract_epi64(hi, 1);
    um4[2] = (uint64_t) _mm256_extract_epi64(hi, 2);
    um4[3] = (uint64_t) _mm256_extract_epi64(hi, 3);
}

MAYA_ZEN5_INLINE void unpack_xxs_signs_scales(__m512i su64, uint64_t gm4[4], uint64_t um4[4],
                                              __m512i gs4[4], __m512i us4[4]) noexcept {
    const __m512i b0 = _mm512_and_si512(su64, _mm512_set1_epi32(0x0000007f));
    const __m512i b1 = _mm512_and_si512(_mm512_slli_epi32(su64, 1), _mm512_set1_epi32(0x00007f00));
    const __m512i b2 = _mm512_and_si512(_mm512_slli_epi32(su64, 2), _mm512_set1_epi32(0x007f0000));
    const __m512i b3 = _mm512_and_si512(_mm512_slli_epi32(su64, 3), _mm512_set1_epi32(0x7f000000));
    const __m512i sidx = _mm512_or_si512(_mm512_or_si512(b0, b1), _mm512_or_si512(b2, b3));
    const __m512i signs = _mm512_permutex2var_epi8(_mm512_load_si512((const void*) g_ksigns_vbmi), sidx,
                                                   _mm512_load_si512((const void*) (g_ksigns_vbmi + 64)));
    signs_zmm_to_masks(signs, gm4, um4);
    const __m512i odd = _mm512_or_si512(_mm512_srli_epi32(su64, 27), _mm512_set1_epi32(1));
    const __m512i sc32 = _mm512_or_si512(odd, _mm512_slli_epi32(odd, 16));
    expand_sc32_to_8zmm(sc32, gs4, us4);
}

MAYA_ZEN5_INLINE void vbmi_decode_iq2xxs_pair(const uint8_t* gb, const uint8_t* ub,
                                              __m512i gg4[4], __m512i ug4[4],
                                              uint64_t gm4[4], uint64_t um4[4],
                                              __m512i gs4[4], __m512i us4[4]) noexcept {
    const __m512i qg = _mm512_loadu_si512((const void*) (gb + 2));
    const __m512i qu = _mm512_loadu_si512((const void*) (ub + 2));
    const __m512i even_idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd_idx  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    const __m512i idx64 = _mm512_permutex2var_epi32(qg, even_idx, qu);
    const __m512i su64  = _mm512_permutex2var_epi32(qg, odd_idx, qu);
    const __mmask64 hi7 = _mm512_movepi8_mask(idx64);
    const __m512i pk0 = vbmi_lut256(g_iq2xxs_pk[0], idx64, hi7);
    const __m512i pk1 = vbmi_lut256(g_iq2xxs_pk[1], idx64, hi7);
    unpack_d8_pk_pair(pk0, pk1, gg4, ug4);
    unpack_xxs_signs_scales(su64, gm4, um4, gs4, us4);
}

MAYA_ZEN5_INLINE void vbmi_decode_iq2s_pair(const uint8_t* gb, const uint8_t* ub,
                                            __m512i gg4[4], __m512i ug4[4],
                                            uint64_t gm4[4], uint64_t um4[4],
                                            __m512i gs4[4], __m512i us4[4]) noexcept {
    const __m256i gq = _mm256_loadu_si256((const __m256i*) (gb + 2));
    const __m256i uq = _mm256_loadu_si256((const __m256i*) (ub + 2));
    const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(gq), uq, 1);
    const __mmask64 hi7 = _mm512_movepi8_mask(q64);
    const uint64_t qhg = u64(gb + 66), qhu = u64(ub + 66);
    const __mmask64 hi8 = _cvtu64_mask64(_pext_u64(qhg, 0x5555555555555555ULL) |
                                         (_pext_u64(qhu, 0x5555555555555555ULL) << 32));
    const __mmask64 hi9 = _cvtu64_mask64(_pext_u64(qhg, 0xAAAAAAAAAAAAAAAAULL) |
                                         (_pext_u64(qhu, 0xAAAAAAAAAAAAAAAAULL) << 32));
    auto pk_plane = [&](int h) {
        const __m512i lo = _mm512_mask_blend_epi8(hi8, vbmi_lut256(g_iq2s_pk[h][0], q64, hi7),
                                                       vbmi_lut256(g_iq2s_pk[h][1], q64, hi7));
        const __m512i hi = _mm512_mask_blend_epi8(hi8, vbmi_lut256(g_iq2s_pk[h][2], q64, hi7),
                                                       vbmi_lut256(g_iq2s_pk[h][3], q64, hi7));
        return _mm512_mask_blend_epi8(hi9, lo, hi);
    };
    unpack_d8_pk_pair(pk_plane(0), pk_plane(1), gg4, ug4);
    gm4[0] = u64(gb + 34); gm4[1] = u64(gb + 42); gm4[2] = u64(gb + 50); gm4[3] = u64(gb + 58);
    um4[0] = u64(ub + 34); um4[1] = u64(ub + 42); um4[2] = u64(ub + 50); um4[3] = u64(ub + 58);
    const __m128i raw16 = _mm_set_epi64x((long long) u64(ub + 74), (long long) u64(gb + 74));
    const __m128i lo16 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(raw16, _mm_set1_epi8(0x0f)), 1), _mm_set1_epi8(1));
    const __m128i hi16 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw16, 3), _mm_set1_epi8(0x1e)), _mm_set1_epi8(1));
    const __m256i bytes32 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(lo16, hi16)),
                                                    _mm_unpackhi_epi8(lo16, hi16), 1);
    expand_sc32_to_8zmm(_mm512_cvtepu8_epi16(bytes32), gs4, us4);
}

MAYA_ZEN5_INLINE void vbmi_decode_iq3xxs_one(const uint8_t* b, __m512i out_g[4]) noexcept {
    const __m512i q64 = _mm512_loadu_si512((const void*) (b + 2));
    const __mmask64 hi7 = _mm512_movepi8_mask(q64);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0x04, 0x0c, 0x14, 0x1c, 0x24, 0x2c, 0x34, 0x3e, 0,0,0,0,0,0,0,0));
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const __m512i pk01 = vbmi_lut256(g_iq3xxs_pk[0], q64, hi7);
    const __m512i pk23 = vbmi_lut256(g_iq3xxs_pk[1], q64, hi7);
    vbmi_planes_to_chunks(
        _mm512_shuffle_epi8(lut, _mm512_and_si512(pk01, m0f)),
        _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(pk01, 4), m0f)),
        _mm512_shuffle_epi8(lut, _mm512_and_si512(pk23, m0f)),
        _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(pk23, 4), m0f)),
        out_g);
}

MAYA_ZEN5_INLINE void vbmi_decode_iq3xxs_pair(const uint8_t* gb, const uint8_t* ub,
                                              __m512i gg4[4], __m512i ug4[4],
                                              uint64_t gm4[4], uint64_t um4[4],
                                              __m512i gs4[4], __m512i us4[4]) noexcept {
    vbmi_decode_iq3xxs_one(gb, gg4);
    vbmi_decode_iq3xxs_one(ub, ug4);
    const __m256i sg = _mm256_loadu_si256((const __m256i*) (gb + 66));
    const __m256i su = _mm256_loadu_si256((const __m256i*) (ub + 66));
    const __m512i su64 = _mm512_inserti64x4(_mm512_castsi256_si512(sg), su, 1);
    unpack_xxs_signs_scales(su64, gm4, um4, gs4, us4);
}

MAYA_ZEN5_INLINE void vbmi_decode_iq3s_one(const uint8_t* b, __m512i out_g[4]) noexcept {
    const __m512i q64 = _mm512_loadu_si512((const void*) (b + 2));
    const __mmask64 hi7 = _mm512_movepi8_mask(q64);
    const __mmask64 hi8 = _cvtu64_mask64(u64(b + 66));
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, 0,0,0,0,0,0,0,0));
    const __m512i m0f = _mm512_set1_epi8(0x0f);
    const __m512i pk01 = _mm512_mask_blend_epi8(hi8, vbmi_lut256(g_iq3s_pk_lo[0], q64, hi7),
                                                     vbmi_lut256(g_iq3s_pk_hi[0], q64, hi7));
    const __m512i pk23 = _mm512_mask_blend_epi8(hi8, vbmi_lut256(g_iq3s_pk_lo[1], q64, hi7),
                                                     vbmi_lut256(g_iq3s_pk_hi[1], q64, hi7));
    vbmi_planes_to_chunks(
        _mm512_shuffle_epi8(lut, _mm512_and_si512(pk01, m0f)),
        _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(pk01, 4), m0f)),
        _mm512_shuffle_epi8(lut, _mm512_and_si512(pk23, m0f)),
        _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(pk23, 4), m0f)),
        out_g);
}

MAYA_ZEN5_INLINE void vbmi_decode_iq3s_pair(const uint8_t* gb, const uint8_t* ub,
                                            __m512i gg4[4], __m512i ug4[4],
                                            uint64_t gm4[4], uint64_t um4[4],
                                            __m512i gs4[4], __m512i us4[4]) noexcept {
    vbmi_decode_iq3s_one(gb, gg4);
    vbmi_decode_iq3s_one(ub, ug4);
    gm4[0] = u64(gb + 74); gm4[1] = u64(gb + 82); gm4[2] = u64(gb + 90); gm4[3] = u64(gb + 98);
    um4[0] = u64(ub + 74); um4[1] = u64(ub + 82); um4[2] = u64(ub + 90); um4[3] = u64(ub + 98);
    const uint64_t raw64 = (uint64_t) u32(gb + 106) | ((uint64_t) u32(ub + 106) << 32);
    const __m128i raw8 = _mm_cvtsi64_si128((long long) raw64);
    const __m128i lo8 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(raw8, _mm_set1_epi8(0x0f)), 1), _mm_set1_epi8(1));
    const __m128i hi8 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw8, 3), _mm_set1_epi8(0x1e)), _mm_set1_epi8(1));
    const __m128i ra = _mm_unpacklo_epi8(lo8, lo8);
    const __m128i rb = _mm_unpacklo_epi8(hi8, hi8);
    const __m256i bytes32 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(ra, rb)),
                                                    _mm_unpackhi_epi16(ra, rb), 1);
    expand_sc32_to_8zmm(_mm512_cvtepu8_epi16(bytes32), gs4, us4);
}

template <int TY> struct Zen5Fmt;
template <> struct Zen5Fmt<16> {
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static MAYA_ZEN5_INLINE void decode_pair(const uint8_t* a, const uint8_t* b, __m512i ga[4], __m512i gb[4],
                                             uint64_t ma[4], uint64_t mb[4], __m512i sa[4], __m512i sb[4]) noexcept {
        vbmi_decode_iq2xxs_pair(a, b, ga, gb, ma, mb, sa, sb);
    }
};
template <> struct Zen5Fmt<22> {
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static MAYA_ZEN5_INLINE void decode_pair(const uint8_t* a, const uint8_t* b, __m512i ga[4], __m512i gb[4],
                                             uint64_t ma[4], uint64_t mb[4], __m512i sa[4], __m512i sb[4]) noexcept {
        vbmi_decode_iq2s_pair(a, b, ga, gb, ma, mb, sa, sb);
    }
};
template <> struct Zen5Fmt<18> {
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static MAYA_ZEN5_INLINE void decode_pair(const uint8_t* a, const uint8_t* b, __m512i ga[4], __m512i gb[4],
                                             uint64_t ma[4], uint64_t mb[4], __m512i sa[4], __m512i sb[4]) noexcept {
        vbmi_decode_iq3xxs_pair(a, b, ga, gb, ma, mb, sa, sb);
    }
};
template <> struct Zen5Fmt<21> {
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static MAYA_ZEN5_INLINE void decode_pair(const uint8_t* a, const uint8_t* b, __m512i ga[4], __m512i gb[4],
                                             uint64_t ma[4], uint64_t mb[4], __m512i sa[4], __m512i sb[4]) noexcept {
        vbmi_decode_iq3s_pair(a, b, ga, gb, ma, mb, sa, sb);
    }
};

struct alignas(64) Zen5Gu2rSuperblock {
    __m512i gg0[4];
    __m512i ug0[4];
    __m512i gs0[4];
    __m512i us0[4];
    __m512i gg1[4];
    __m512i ug1[4];
    __m512i gs1[4];
    __m512i us1[4];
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
static_assert(sizeof(Zen5Gu2rSuperblock) == 2240 && offsetof(Zen5Gu2rSuperblock, dg0) == 2176,
              "Zen5Gu2rSuperblock stride 2240B must match zen5_glm_iq_asm.S");

#if defined(__x86_64__) && defined(__ELF__)
// Zero-spill (16 ZMM) register-direct 1-row-pair fused [Gate, Up] for NT = 1 or 2 (2 streams/core, 0 stack spills!)
template <int TY, int NT>
void gu_reg_1p_impl(const uint8_t* gate_base, const uint8_t* up_base, size_t gu_row, int nb,
                    const void* const* act, float* const* ff, int r0, int r1, float swiglu_limit) noexcept {
    constexpr int B = Zen5Fmt<TY>::bytes;
    constexpr float K = Zen5Fmt<TY>::K;
    const bool clamp = swiglu_limit != std::numeric_limits<float>::infinity();
    const int pf = prefetch_ahead();
    const block_q8_K* y0 = (const block_q8_K*) act[0];
    const block_q8_K* y1 = NT >= 2 ? (const block_q8_K*) act[1] : nullptr;
    const __m512i zero = _mm512_setzero_si512();

    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr0 = gate_base + (size_t) r * gu_row;
        const uint8_t* ur0 = up_base   + (size_t) r * gu_row;

        __m256 ag_t0 = _mm256_setzero_ps(), au_t0 = _mm256_setzero_ps();
        __m256 ag_t1 = _mm256_setzero_ps(), au_t1 = _mm256_setzero_ps();

        for (int i = 0; i < nb; ++i) {
            const size_t boff = (size_t) i * B;
            const uint8_t* gb0 = gr0 + boff, *ub0 = ur0 + boff;
            if (pf > 0) {
                _mm_prefetch((const char*) (gb0 + pf), _MM_HINT_T0);
                _mm_prefetch((const char*) (ub0 + pf), _MM_HINT_T0);
            }
            __m512i gg0[4], ug0[4], gs0[4], us0[4];
            uint64_t gm0[4], um0[4];
            Zen5Fmt<TY>::decode_pair(gb0, ub0, gg0, ug0, gm0, um0, gs0, us0);

            __m512i ig_0 = zero, iu_0 = zero;
            __m512i ig_1 = zero, iu_1 = zero;
            for (int j = 0; j < 4; ++j) {
                const __mmask64 m0 = _cvtu64_mask64(gm0[j]), m1 = _cvtu64_mask64(um0[j]);
                const __m512i yv0 = _mm512_loadu_si512((const void*) (y0[i].qs + 64 * j));
                const __m512i yn0 = _mm512_sub_epi8(zero, yv0);
                ig_0 = _mm512_dpwssd_epi32(ig_0, _mm512_maddubs_epi16(gg0[j], _mm512_mask_blend_epi8(m0, yv0, yn0)), gs0[j]);
                iu_0 = _mm512_dpwssd_epi32(iu_0, _mm512_maddubs_epi16(ug0[j], _mm512_mask_blend_epi8(m1, yv0, yn0)), us0[j]);
                if constexpr (NT >= 2) {
                    const __m512i yv1 = _mm512_loadu_si512((const void*) (y1[i].qs + 64 * j));
                    const __m512i yn1 = _mm512_sub_epi8(zero, yv1);
                    ig_1 = _mm512_dpwssd_epi32(ig_1, _mm512_maddubs_epi16(gg0[j], _mm512_mask_blend_epi8(m0, yv1, yn1)), gs0[j]);
                    iu_1 = _mm512_dpwssd_epi32(iu_1, _mm512_maddubs_epi16(ug0[j], _mm512_mask_blend_epi8(m1, yv1, yn1)), us0[j]);
                }
            }
            const float dg0 = h2f(u16(gb0)), du0 = h2f(u16(ub0));
            const float dy0 = y0[i].d;
            ag_t0 = _mm256_fmadd_ps(_mm256_set1_ps(dg0 * dy0), fold_i32_to_ps(ig_0), ag_t0);
            au_t0 = _mm256_fmadd_ps(_mm256_set1_ps(du0 * dy0), fold_i32_to_ps(iu_0), au_t0);
            if constexpr (NT >= 2) {
                const float dy1 = y1[i].d;
                ag_t1 = _mm256_fmadd_ps(_mm256_set1_ps(dg0 * dy1), fold_i32_to_ps(ig_1), ag_t1);
                au_t1 = _mm256_fmadd_ps(_mm256_set1_ps(du0 * dy1), fold_i32_to_ps(iu_1), au_t1);
            }
        }

        float g0 = K * hsum_ggml(ag_t0), u0 = K * hsum_ggml(au_t0);
        if (clamp) {
            g0 = std::fmin(g0, swiglu_limit);
            u0 = std::fmin(std::fmax(u0, -swiglu_limit), swiglu_limit);
        }
        ff[0][r] = (g0 / (1.0f + std::exp(-g0))) * u0;
        if constexpr (NT >= 2) {
            float g1 = K * hsum_ggml(ag_t1), u1 = K * hsum_ggml(au_t1);
            if (clamp) {
                g1 = std::fmin(g1, swiglu_limit);
                u1 = std::fmin(std::fmax(u1, -swiglu_limit), swiglu_limit);
            }
            ff[1][r] = (g1 / (1.0f + std::exp(-g1))) * u1;
        }
    }
}

// Zero-spill (16 ZMM) register-direct 2-row adjacent Down for NT = 1 or 2 (1 4KB page stream/core, 0 stack spills!)
template <int TY, int NT>
void down_reg_2r_impl(const uint8_t* down_base, size_t d_row, int nb,
                      const void* const* hq, float* const* out, int r0, int r1) noexcept {
    constexpr int B = Zen5Fmt<TY>::bytes;
    constexpr float K = Zen5Fmt<TY>::K;
    const int pf = prefetch_ahead();
    const block_q8_K* y0 = (const block_q8_K*) hq[0];
    const block_q8_K* y1 = NT >= 2 ? (const block_q8_K*) hq[1] : nullptr;
    const __m512i zero = _mm512_setzero_si512();

    for (int r = r0; r < r1; r += 2) {
        const bool has_r1 = (r + 1 < r1);
        const uint8_t* dr0 = down_base + (size_t) r * d_row;
        const uint8_t* dr1 = has_r1 ? (dr0 + d_row) : dr0;

        __m256 a0_t0 = _mm256_setzero_ps(), a1_t0 = _mm256_setzero_ps();
        __m256 a0_t1 = _mm256_setzero_ps(), a1_t1 = _mm256_setzero_ps();

        for (int i = 0; i < nb; ++i) {
            const size_t boff = (size_t) i * B;
            const uint8_t* b0 = dr0 + boff, *b1 = dr1 + boff;
            if (pf > 0) {
                _mm_prefetch((const char*) (b1 + pf), _MM_HINT_T0);
            }
            __m512i gg0[4], ug0[4], gs0[4], us0[4];
            uint64_t gm0[4], um0[4];
            Zen5Fmt<TY>::decode_pair(b0, b1, gg0, ug0, gm0, um0, gs0, us0);

            __m512i i0_0 = zero, i1_0 = zero;
            __m512i i0_1 = zero, i1_1 = zero;
            for (int j = 0; j < 4; ++j) {
                const __mmask64 m0 = _cvtu64_mask64(gm0[j]), m1 = _cvtu64_mask64(um0[j]);
                const __m512i yv0 = _mm512_loadu_si512((const void*) (y0[i].qs + 64 * j));
                const __m512i yn0 = _mm512_sub_epi8(zero, yv0);
                i0_0 = _mm512_dpwssd_epi32(i0_0, _mm512_maddubs_epi16(gg0[j], _mm512_mask_blend_epi8(m0, yv0, yn0)), gs0[j]);
                i1_0 = _mm512_dpwssd_epi32(i1_0, _mm512_maddubs_epi16(ug0[j], _mm512_mask_blend_epi8(m1, yv0, yn0)), us0[j]);
                if constexpr (NT >= 2) {
                    const __m512i yv1 = _mm512_loadu_si512((const void*) (y1[i].qs + 64 * j));
                    const __m512i yn1 = _mm512_sub_epi8(zero, yv1);
                    i0_1 = _mm512_dpwssd_epi32(i0_1, _mm512_maddubs_epi16(gg0[j], _mm512_mask_blend_epi8(m0, yv1, yn1)), gs0[j]);
                    i1_1 = _mm512_dpwssd_epi32(i1_1, _mm512_maddubs_epi16(ug0[j], _mm512_mask_blend_epi8(m1, yv1, yn1)), us0[j]);
                }
            }
            const float d0 = h2f(u16(b0)), d1 = h2f(u16(b1));
            const float dy0 = y0[i].d;
            a0_t0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy0), fold_i32_to_ps(i0_0), a0_t0);
            a1_t0 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy0), fold_i32_to_ps(i1_0), a1_t0);
            if constexpr (NT >= 2) {
                const float dy1 = y1[i].d;
                a0_t1 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy1), fold_i32_to_ps(i0_1), a0_t1);
                a1_t1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy1), fold_i32_to_ps(i1_1), a1_t1);
            }
        }

        out[0][r + 0] = K * hsum_ggml(a0_t0);
        if (has_r1) out[0][r + 1] = K * hsum_ggml(a1_t0);
        if constexpr (NT >= 2) {
            out[1][r + 0] = K * hsum_ggml(a0_t1);
            if (has_r1) out[1][r + 1] = K * hsum_ggml(a1_t1);
        }
    }
}

template <int TY>
void gu_split_impl(const uint8_t* gate_base, const uint8_t* up_base, size_t gu_row, int nb,
                   const void* const* act, int nt, float* const* ff, int r0, int r1, float swiglu_limit) noexcept {
    if (nt <= 0 || r0 >= r1) return;
    if (nt == 1) { gu_reg_1p_impl<TY, 1>(gate_base, up_base, gu_row, nb, act, ff, r0, r1, swiglu_limit); return; }
    if (nt == 2) { gu_reg_1p_impl<TY, 2>(gate_base, up_base, gu_row, nb, act, ff, r0, r1, swiglu_limit); return; }

    constexpr int B = Zen5Fmt<TY>::bytes;
    constexpr float K = Zen5Fmt<TY>::K;
    const bool clamp = swiglu_limit != std::numeric_limits<float>::infinity();
    const int pf = prefetch_ahead();
    Zen5Gu2rSuperblock sb_arr[32];

    for (int r = r0; r < r1; r += 2) {
        const bool has_r1 = (r + 1 < r1);
        const uint8_t* gr0 = gate_base + (size_t) r * gu_row;
        const uint8_t* ur0 = up_base   + (size_t) r * gu_row;
        const uint8_t* gr1 = has_r1 ? (gr0 + gu_row) : gr0;
        const uint8_t* ur1 = has_r1 ? (ur0 + gu_row) : ur0;

        for (int i = 0; i < nb; ++i) {
            const size_t boff = (size_t) i * B;
            const uint8_t* gb0 = gr0 + boff, *ub0 = ur0 + boff;
            const uint8_t* gb1 = gr1 + boff, *ub1 = ur1 + boff;
            if (pf > 0) {
                _mm_prefetch((const char*) (gb0 + pf), _MM_HINT_T0);
                _mm_prefetch((const char*) (ub0 + pf), _MM_HINT_T0);
                if (has_r1) {
                    _mm_prefetch((const char*) (gb1 + pf), _MM_HINT_T0);
                    _mm_prefetch((const char*) (ub1 + pf), _MM_HINT_T0);
                }
            }
            auto& sb = sb_arr[i];
            Zen5Fmt<TY>::decode_pair(gb0, ub0, sb.gg0, sb.ug0, sb.gm0, sb.um0, sb.gs0, sb.us0);
            Zen5Fmt<TY>::decode_pair(gb1, ub1, sb.gg1, sb.ug1, sb.gm1, sb.um1, sb.gs1, sb.us1);
            sb.dg0 = h2f(u16(gb0)); sb.du0 = h2f(u16(ub0));
            sb.dg1 = h2f(u16(gb1)); sb.du1 = h2f(u16(ub1));
        }

        for (int t0 = 0; t0 < nt; t0 += 4) {
            const int chunk_nt = (nt - t0) < 4 ? (nt - t0) : 4;
            alignas(64) float acc[4 * 32];
            zen5_glm_iq_4proj_nb_nt1_4_asm(acc, sb_arr, act + t0, nb, chunk_nt);
            for (int c = 0; c < chunk_nt; ++c) {
                const float* ac = acc + c * 32;
                float g0 = K * hsum_ggml(_mm256_load_ps(ac + 0));
                float u0 = K * hsum_ggml(_mm256_load_ps(ac + 8));
                if (clamp) { g0 = std::fmin(g0, swiglu_limit); u0 = std::fmin(std::fmax(u0, -swiglu_limit), swiglu_limit); }
                ff[t0 + c][r + 0] = (g0 / (1.0f + std::exp(-g0))) * u0;
                if (has_r1) {
                    float g1 = K * hsum_ggml(_mm256_load_ps(ac + 16));
                    float u1 = K * hsum_ggml(_mm256_load_ps(ac + 24));
                    if (clamp) { g1 = std::fmin(g1, swiglu_limit); u1 = std::fmin(std::fmax(u1, -swiglu_limit), swiglu_limit); }
                    ff[t0 + c][r + 1] = (g1 / (1.0f + std::exp(-g1))) * u1;
                }
            }
        }
    }
}

template <int TY>
void down_split_impl(const uint8_t* down_base, size_t d_row, int nb,
                     const void* const* hq, int nt, float* const* out, int r0, int r1) noexcept {
    if (nt <= 0 || r0 >= r1) return;
    if (nt == 1) { down_reg_2r_impl<TY, 1>(down_base, d_row, nb, hq, out, r0, r1); return; }
    if (nt == 2) { down_reg_2r_impl<TY, 2>(down_base, d_row, nb, hq, out, r0, r1); return; }

    constexpr int B = Zen5Fmt<TY>::bytes;
    constexpr float K = Zen5Fmt<TY>::K;
    const int pf = prefetch_ahead();
    Zen5Gu2rSuperblock sb_arr[32];

    for (int r = r0; r < r1; r += 4) {
        const int rem = r1 - r;
        const uint8_t* dr0 = down_base + (size_t) r * d_row;
        const uint8_t* dr1 = rem > 1 ? (dr0 + d_row) : dr0;
        const uint8_t* dr2 = rem > 2 ? (dr1 + d_row) : dr0;
        const uint8_t* dr3 = rem > 3 ? (dr2 + d_row) : dr0;

        for (int i = 0; i < nb; ++i) {
            const size_t boff = (size_t) i * B;
            const uint8_t* b0 = dr0 + boff, *b1 = dr1 + boff, *b2 = dr2 + boff, *b3 = dr3 + boff;
            if (pf > 0) {
                _mm_prefetch((const char*) (b1 + pf), _MM_HINT_T0);
                if (rem > 2) _mm_prefetch((const char*) (b3 + pf), _MM_HINT_T0);
            }
            auto& sb = sb_arr[i];
            Zen5Fmt<TY>::decode_pair(b0, b1, sb.gg0, sb.ug0, sb.gm0, sb.um0, sb.gs0, sb.us0);
            Zen5Fmt<TY>::decode_pair(b2, b3, sb.gg1, sb.ug1, sb.gm1, sb.um1, sb.gs1, sb.us1);
            sb.dg0 = h2f(u16(b0)); sb.du0 = h2f(u16(b1));
            sb.dg1 = h2f(u16(b2)); sb.du1 = h2f(u16(b3));
        }

        for (int t0 = 0; t0 < nt; t0 += 4) {
            const int chunk_nt = (nt - t0) < 4 ? (nt - t0) : 4;
            alignas(64) float acc[4 * 32];
            zen5_glm_iq_4proj_nb_nt1_4_asm(acc, sb_arr, hq + t0, nb, chunk_nt);
            for (int c = 0; c < chunk_nt; ++c) {
                const float* ac = acc + c * 32;
                out[t0 + c][r + 0] = K * hsum_ggml(_mm256_load_ps(ac + 0));
                if (rem > 1) out[t0 + c][r + 1] = K * hsum_ggml(_mm256_load_ps(ac + 8));
                if (rem > 2) out[t0 + c][r + 2] = K * hsum_ggml(_mm256_load_ps(ac + 16));
                if (rem > 3) out[t0 + c][r + 3] = K * hsum_ggml(_mm256_load_ps(ac + 24));
            }
        }
    }
}

#endif

}  // namespace

bool zen5_glm_iq_supported(int type) noexcept {
    if (type != 16 && type != 18 && type != 21 && type != 22) return false;
    return zen5_ready();
}

bool zen5_glm_iq_gu_split(int type, const uint8_t* gate_base, const uint8_t* up_base, size_t gu_row,
                          int n, const void* const* act, int nt, float* const* ff, int r0, int r1,
                          float swiglu_limit) noexcept {
#if defined(__x86_64__) && defined(__ELF__)
    if (r1 <= r0) return true;
    if ((n & (QK_K - 1)) != 0) return false;
    const int nb = n / QK_K;
    if (nb < 1 || nb > 32 || nt < 1 || !zen5_glm_iq_supported(type)) return false;
    switch (type) {
        case 16: gu_split_impl<16>(gate_base, up_base, gu_row, nb, act, nt, ff, r0, r1, swiglu_limit); return true;
        case 22: gu_split_impl<22>(gate_base, up_base, gu_row, nb, act, nt, ff, r0, r1, swiglu_limit); return true;
        case 18: gu_split_impl<18>(gate_base, up_base, gu_row, nb, act, nt, ff, r0, r1, swiglu_limit); return true;
        case 21: gu_split_impl<21>(gate_base, up_base, gu_row, nb, act, nt, ff, r0, r1, swiglu_limit); return true;
        default: return false;
    }
#else
    (void) type; (void) gate_base; (void) up_base; (void) gu_row; (void) n;
    (void) act; (void) nt; (void) ff; (void) r0; (void) r1; (void) swiglu_limit;
    return false;
#endif
}

bool zen5_glm_iq_down_split(int type, const uint8_t* down_base, size_t d_row, int n,
                            const void* const* hq, int nt, float* const* out, int r0, int r1) noexcept {
#if defined(__x86_64__) && defined(__ELF__)
    if (r1 <= r0) return true;
    if ((n & (QK_K - 1)) != 0) return false;
    const int nb = n / QK_K;
    if (nb < 1 || nb > 32 || nt < 1 || !zen5_glm_iq_supported(type)) return false;
    switch (type) {
        case 16: down_split_impl<16>(down_base, d_row, nb, hq, nt, out, r0, r1); return true;
        case 22: down_split_impl<22>(down_base, d_row, nb, hq, nt, out, r0, r1); return true;
        case 18: down_split_impl<18>(down_base, d_row, nb, hq, nt, out, r0, r1); return true;
        case 21: down_split_impl<21>(down_base, d_row, nb, hq, nt, out, r0, r1); return true;
        default: return false;
    }
#else
    (void) type; (void) down_base; (void) d_row; (void) n;
    (void) hq; (void) nt; (void) out; (void) r0; (void) r1;
    return false;
#endif
}

void zen5_glm_iq_rows(int type, const uint8_t* w, size_t row_bytes, int n,
                      const void* const* act, int nt, float* const* out, int r0, int r1) noexcept {
    if (!zen5_glm_iq_down_split(type, w, row_bytes, n, act, nt, out, r0, r1)) {
        iq512_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
    }
}

}  // namespace maya::kernels::cpu
