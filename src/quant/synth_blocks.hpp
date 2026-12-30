// src/quant/synth_blocks.hpp - Deterministic in-memory synthetic quantized block generator.
//
// Strictly in-memory test-block and lattice-codebook utilities for offline SIMD kernel parity
// and CPU micro-benchmarking. Zero file I/O, zero model-weight loaders, zero serializers.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace photon::quant {

inline constexpr int kQk4_0 = 32;
inline constexpr int kQk8_0 = 32;
inline constexpr int kQkK = 256;

// GGML quantization type IDs matching src/kernels/cpu/zen5_glm_iq.cpp.
inline constexpr int kGgmlTypeQ4_0 = 2;
inline constexpr int kGgmlTypeQ8_0 = 8;
inline constexpr int kGgmlTypeQ4_K = 12;
inline constexpr int kGgmlTypeQ8_K = 15;
inline constexpr int kGgmlTypeIQ2_XXS = 16;
inline constexpr int kGgmlTypeIQ3_XXS = 18;
inline constexpr int kGgmlTypeIQ3_S = 21;
inline constexpr int kGgmlTypeIQ2_S = 22;

struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[kQk4_0 / 2];
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 wire size must be 18 bytes");
static_assert(offsetof(BlockQ4_0, d) == 0);
static_assert(offsetof(BlockQ4_0, qs) == 2);

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[kQkK / 2];
};
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K wire size must be 144 bytes");
static_assert(offsetof(BlockQ4_K, d) == 0);
static_assert(offsetof(BlockQ4_K, dmin) == 2);
static_assert(offsetof(BlockQ4_K, scales) == 4);
static_assert(offsetof(BlockQ4_K, qs) == 16);

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[kQk8_0];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 wire size must be 34 bytes");
static_assert(offsetof(BlockQ8_0, d) == 0);
static_assert(offsetof(BlockQ8_0, qs) == 2);

struct BlockQ8_K {
    float d;
    int8_t qs[kQkK];
    int16_t bsums[kQkK / 16];
};
static_assert(sizeof(BlockQ8_K) == 292, "BlockQ8_K wire size must be 292 bytes");
static_assert(offsetof(BlockQ8_K, d) == 0);
static_assert(offsetof(BlockQ8_K, qs) == 4);
static_assert(offsetof(BlockQ8_K, bsums) == 260);

struct BlockIQ2_XXS {
    uint16_t d;
    uint16_t qs[kQkK / 8];
};
static_assert(sizeof(BlockIQ2_XXS) == 66, "BlockIQ2_XXS wire size must be 66 bytes");
static_assert(offsetof(BlockIQ2_XXS, d) == 0);
static_assert(offsetof(BlockIQ2_XXS, qs) == 2);

struct BlockIQ2_S {
    uint16_t d;
    uint8_t qs[kQkK / 4];
    uint8_t qh[kQkK / 32];
    uint8_t scales[kQkK / 32];
};
static_assert(sizeof(BlockIQ2_S) == 82, "BlockIQ2_S wire size must be 82 bytes");
static_assert(offsetof(BlockIQ2_S, d) == 0);
static_assert(offsetof(BlockIQ2_S, qs) == 2);
static_assert(offsetof(BlockIQ2_S, qh) == 66);
static_assert(offsetof(BlockIQ2_S, scales) == 74);

struct BlockIQ3_XXS {
    uint16_t d;
    uint8_t qs[3 * kQkK / 8];
};
static_assert(sizeof(BlockIQ3_XXS) == 98, "BlockIQ3_XXS wire size must be 98 bytes");
static_assert(offsetof(BlockIQ3_XXS, d) == 0);
static_assert(offsetof(BlockIQ3_XXS, qs) == 2);

struct BlockIQ3_S {
    uint16_t d;
    uint8_t qs[kQkK / 4];
    uint8_t qh[kQkK / 32];
    uint8_t signs[kQkK / 8];
    uint8_t scales[kQkK / 64];
};
static_assert(sizeof(BlockIQ3_S) == 110, "BlockIQ3_S wire size must be 110 bytes");
static_assert(offsetof(BlockIQ3_S, d) == 0);
static_assert(offsetof(BlockIQ3_S, qs) == 2);
static_assert(offsetof(BlockIQ3_S, qh) == 66);
static_assert(offsetof(BlockIQ3_S, signs) == 74);
static_assert(offsetof(BlockIQ3_S, scales) == 106);

struct IqCodebooks {
    uint8_t ksigns_iq2xs[128];
    uint64_t iq2xxs_grid[256];
    uint64_t iq2s_grid[1024];
    uint32_t iq3xxs_grid[256];
    uint32_t iq3s_grid[512];
};

// Constinit .rodata lattice-valid codebooks (0 .init_array).
extern const IqCodebooks kIqCodebooks;
extern const std::array<uint8_t, 128> kKsignsIq2xs;
extern const std::array<uint64_t, 256> kIq2xxsGrid;
extern const std::array<uint64_t, 1024> kIq2sGrid;
extern const std::array<uint32_t, 256> kIq3xxsGrid;
extern const std::array<uint32_t, 512> kIq3sGrid;

// Compiler- and stdlib-independent SplitMix64 PRNG.
struct SplitMix64 {
    uint64_t state;
    explicit constexpr SplitMix64(uint64_t seed) noexcept : state(seed) {}

    constexpr uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    constexpr uint32_t next_u32() noexcept {
        return static_cast<uint32_t>(next_u64() >> 32);
    }

    constexpr float next_unit_f32() noexcept {
        return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
};

enum class SynthDist : int {
    kNormal = 0,          // Irwin-Hall 12-sample Gaussian approximation
    kEdgeSubnormal = 1,   // Explicit fp16/fp32 subnormals and +/-0.0f
    kLargeRange = 2,      // Wide dynamic-range scales & magnitudes within valid block bounds
    kZeroAndUniform = 3,  // All-zero, constant, and alternating-sign blocks
};

// IEEE-754 binary16 <-> binary32 conversions matching hardware F16C (vcvtph2ps / vcvtps2ph RNE),
// with gradual underflow to binary16 subnormals and sign/quiet-bit/payload preservation for NaNs.
float fp16_to_fp32(uint16_t h) noexcept;
uint16_t fp32_to_fp16(float f) noexcept;

// Deterministic FNV-1a 64-bit byte digest.
uint64_t fnv1a_64(const void* data, size_t len, uint64_t init = 0xCBF29CE484222325ULL) noexcept;

// Deterministic in-memory synthetic FP32 generator (returns false if dst == nullptr or n == 0).
bool fill_synth_fp32(float* dst, size_t n, uint64_t seed, SynthDist dist) noexcept;

// Quantizers & exact scalar dequantizers (return false on null pointer, n == 0, or n % QK != 0).
bool quantize_q4_0(const float* src, BlockQ4_0* dst, size_t n) noexcept;
bool dequantize_q4_0(const BlockQ4_0* src, float* dst, size_t n) noexcept;

bool quantize_q4_k(const float* src, BlockQ4_K* dst, size_t n) noexcept;
bool dequantize_q4_k(const BlockQ4_K* src, float* dst, size_t n) noexcept;

bool quantize_q8_0(const float* src, BlockQ8_0* dst, size_t n) noexcept;
bool dequantize_q8_0(const BlockQ8_0* src, float* dst, size_t n) noexcept;

// Symmetric [-127, +127] scaling (never emits -128); amax == 0 sets d = 0, qs = 0, bsums = 0.
bool quantize_q8_k(const float* src, BlockQ8_K* dst, size_t n) noexcept;
bool dequantize_q8_k(const BlockQ8_K* src, float* dst, size_t n) noexcept;

// Deterministic synthetic IQ block generators & exact scalar dequantizers.
bool generate_iq2_xxs(BlockIQ2_XXS* dst, size_t n, uint64_t seed, SynthDist dist) noexcept;
bool dequantize_iq2_xxs(const BlockIQ2_XXS* src, float* dst, size_t n) noexcept;

bool generate_iq2_s(BlockIQ2_S* dst, size_t n, uint64_t seed, SynthDist dist) noexcept;
bool dequantize_iq2_s(const BlockIQ2_S* src, float* dst, size_t n) noexcept;

bool generate_iq3_xxs(BlockIQ3_XXS* dst, size_t n, uint64_t seed, SynthDist dist) noexcept;
bool dequantize_iq3_xxs(const BlockIQ3_XXS* src, float* dst, size_t n) noexcept;

bool generate_iq3_s(BlockIQ3_S* dst, size_t n, uint64_t seed, SynthDist dist) noexcept;
bool dequantize_iq3_s(const BlockIQ3_S* src, float* dst, size_t n) noexcept;

// Exact FP64 scalar dequantizers for a-priori numerical oracle verification.
bool dequantize_q4_0_f64(const BlockQ4_0* src, double* dst, size_t n) noexcept;
bool dequantize_q4_k_f64(const BlockQ4_K* src, double* dst, size_t n) noexcept;
bool dequantize_q8_0_f64(const BlockQ8_0* src, double* dst, size_t n) noexcept;
bool dequantize_q8_k_f64(const BlockQ8_K* src, double* dst, size_t n) noexcept;
bool dequantize_iq2_xxs_f64(const BlockIQ2_XXS* src, double* dst, size_t n) noexcept;
bool dequantize_iq2_s_f64(const BlockIQ2_S* src, double* dst, size_t n) noexcept;
bool dequantize_iq3_xxs_f64(const BlockIQ3_XXS* src, double* dst, size_t n) noexcept;
bool dequantize_iq3_s_f64(const BlockIQ3_S* src, double* dst, size_t n) noexcept;

}  // namespace photon::quant
