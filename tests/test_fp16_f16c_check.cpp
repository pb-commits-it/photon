// tests/test_fp16_f16c_check.cpp - Separate -mf16c TU verifying software fp16 <-> fp32
// matches x86 hardware F16C (vcvtph2ps / vcvtps2ph RNE) bit-for-bit.
//
// Compiled with -mf16c in isolation (internal-linkage helpers, zero STL/templates,
// zero .init_array, zero COMDAT weak symbols) and invoked via plain function pointers
// after runtime CPUID + XGETBV gating.

#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && defined(__ELF__)
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace {

uint32_t f32_to_u32(float f) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

float u32_to_f32(uint32_t b) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

uint64_t sm64_next(uint64_t& s) noexcept {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

#if defined(__x86_64__) && defined(__ELF__)
bool host_supports_f16c() noexcept {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 1) {
        return false;
    }
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    const bool osxsave = ((ecx >> 27) & 1u) != 0;
    const bool avx = ((ecx >> 28) & 1u) != 0;
    const bool f16c = ((ecx >> 29) & 1u) != 0;
    if (!osxsave || !avx || !f16c) {
        return false;
    }
    unsigned xcr0_lo = 0, xcr0_hi = 0;
    asm volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    return (xcr0_lo & 0x06u) == 0x06u;
}

float hw_h2f(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

uint16_t hw_f2h(float f) noexcept {
    const __m128 v = _mm_set_ss(f);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_cvtsi128_si32(h) & 0xFFFF);
}
#endif

}  // namespace

extern "C" int photon_run_fp16_f16c_check(
    float (*sw_h2f)(uint16_t) noexcept,
    uint16_t (*sw_f2h)(float) noexcept,
    uint32_t* out_fp16_checked,
    uint32_t* out_fp32_checked,
    uint32_t* out_fail_bits,
    uint32_t* out_sw_bits,
    uint32_t* out_hw_bits) noexcept {
    if (out_fp16_checked) *out_fp16_checked = 0;
    if (out_fp32_checked) *out_fp32_checked = 0;
    if (out_fail_bits) *out_fail_bits = 0;
    if (out_sw_bits) *out_sw_bits = 0;
    if (out_hw_bits) *out_hw_bits = 0;
    if (!sw_h2f || !sw_f2h) {
        return -3;
    }

#if defined(__x86_64__) && defined(__ELF__)
    if (!host_supports_f16c()) {
        return 1;  // SKIP: unavailable on host CPU (zero SIGILL)
    }

    uint32_t fp16_cnt = 0;
    uint32_t fp32_cnt = 0;

    // 1. Exhaustive all 65,536 binary16 patterns: h -> f32 and f32 -> h.
    for (uint32_t h_u32 = 0; h_u32 < 65536u; ++h_u32) {
        const uint16_t h = static_cast<uint16_t>(h_u32);
        const uint32_t sw_f = f32_to_u32(sw_h2f(h));
        const uint32_t hw_f = f32_to_u32(hw_h2f(h));
        if (sw_f != hw_f) {
            if (out_fail_bits) *out_fail_bits = h_u32;
            if (out_sw_bits) *out_sw_bits = sw_f;
            if (out_hw_bits) *out_hw_bits = hw_f;
            return -1;
        }
        const float f = u32_to_f32(hw_f);
        const uint16_t sw_rt = sw_f2h(f);
        const uint16_t hw_rt = hw_f2h(f);
        if (sw_rt != hw_rt) {
            if (out_fail_bits) *out_fail_bits = hw_f;
            if (out_sw_bits) *out_sw_bits = sw_rt;
            if (out_hw_bits) *out_hw_bits = hw_rt;
            return -2;
        }
        ++fp16_cnt;
    }

    // 2. Targeted FP32 boundary, tie-to-even, gradual-underflow, overflow & NaN sweep.
    auto check_f32_bits = [&](uint32_t b) noexcept -> bool {
        const float f = u32_to_f32(b);
        const uint16_t sw_h = sw_f2h(f);
        const uint16_t hw_h = hw_f2h(f);
        ++fp32_cnt;
        if (sw_h != hw_h) {
            if (out_fail_bits) *out_fail_bits = b;
            if (out_sw_bits) *out_sw_bits = sw_h;
            if (out_hw_bits) *out_hw_bits = hw_h;
            return false;
        }
        return true;
    };

    // Sweep every binary32 exponent around binary16 subnormal/normal/overflow boundaries
    // with exact tie-to-even mantissa patterns (+/- 1 ULP around midpoints).
    static constexpr uint32_t kSpecialMantissas[] = {
        0x000000u, 0x000001u, 0x000FFFu, 0x001000u, 0x001001u,
        0x001FFFu, 0x002000u, 0x002001u, 0x002FFFu, 0x003000u, 0x003001u,
        0x3FFFFFu, 0x400000u, 0x400001u, 0x7FDFFFu, 0x7FE000u, 0x7FE001u,
        0x7FEFFFu, 0x7FF000u, 0x7FF001u, 0x7FFFFEu, 0x7FFFFFu,
    };

    // Biased binary32 exponents:
    // 0 (zero/f32 subnormals), 100..145 (2^-27 .. 2^18 covering underflow/subnormal/normal/overflow), 255 (Inf/NaN).
    for (uint32_t sign = 0; sign <= 1u; ++sign) {
        const uint32_t sbit = sign << 31;
        for (uint32_t m : kSpecialMantissas) {
            if (!check_f32_bits(sbit | m)) return -2;                      // exp == 0
            if (!check_f32_bits(sbit | (0xFFu << 23) | m)) return -2;      // exp == 255 (Inf + sNaN/qNaN)
        }
        for (uint32_t exp = 100u; exp <= 145u; ++exp) {
            for (uint32_t m : kSpecialMantissas) {
                if (!check_f32_bits(sbit | (exp << 23) | m)) return -2;
            }
            // Also hit exact subnormal shift midpoints for e in [-25, -15] (exp 102..112).
            if (exp >= 102u && exp <= 112u) {
                const uint32_t shift = 126u - exp;  // 24 down to 14
                const uint32_t half = 1u << (shift - 1u);
                const uint32_t step = 1u << shift;
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint32_t base = (k * step) & 0x007FFFFFu;
                    for (int delta = -1; delta <= 1; ++delta) {
                        const uint32_t m = (base + half + static_cast<uint32_t>(delta)) & 0x007FFFFFu;
                        if (!check_f32_bits(sbit | (exp << 23) | m)) return -2;
                    }
                }
            }
        }
    }

    // 3. Deterministic pseudo-random FP32 sweep across the entire 32-bit pattern space.
    uint64_t rng = 0x50484F544F4E16C0ULL;
    for (uint32_t i = 0; i < 65536u; ++i) {
        const uint32_t b = static_cast<uint32_t>(sm64_next(rng) >> 32);
        if (!check_f32_bits(b)) return -2;
    }

    if (out_fp16_checked) *out_fp16_checked = fp16_cnt;
    if (out_fp32_checked) *out_fp32_checked = fp32_cnt;
    return 0;
#else
    return 1;
#endif
}
