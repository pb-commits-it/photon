// src/kernels/cpu/isa_dot_kernels.hpp - COMDAT-isolated multi-ISA (Scalar / AVX2+FMA / AVX-512 VNNI)
// dot-product kernels sharing an exact 0.000-ULP canonical integer & FP32 FMA contract.
#pragma once

#include "src/quant/synth_blocks.hpp"

#include <cstdint>

namespace photon::kernels {

// Raw-operand saturating u8*s8 -> sat_i16 pairwise multiply-add followed by i16*i16 -> i32 dot-accumulate.
void maddubs_dpwssd_scalar(const uint8_t* a, const int8_t* b, const int16_t* sc,
                           int n_chunks64, int32_t out16[16]) noexcept;
void maddubs_dpwssd_avx2(const uint8_t* a, const int8_t* b, const int16_t* sc,
                         int n_chunks64, int32_t out16[16]) noexcept;
void maddubs_dpwssd_avx512(const uint8_t* a, const int8_t* b, const int16_t* sc,
                           int n_chunks64, int32_t out16[16]) noexcept;

// Q4_0 x Q8_0 (QK = 32)
float dot_q4_0_q8_0_scalar(const photon::quant::BlockQ4_0* x, const photon::quant::BlockQ8_0* y, int nb) noexcept;
float dot_q4_0_q8_0_avx2(const photon::quant::BlockQ4_0* x, const photon::quant::BlockQ8_0* y, int nb) noexcept;
float dot_q4_0_q8_0_avx512(const photon::quant::BlockQ4_0* x, const photon::quant::BlockQ8_0* y, int nb) noexcept;

// Q8_0 x Q8_0 (QK = 32)
float dot_q8_0_q8_0_scalar(const photon::quant::BlockQ8_0* x, const photon::quant::BlockQ8_0* y, int nb) noexcept;
float dot_q8_0_q8_0_avx2(const photon::quant::BlockQ8_0* x, const photon::quant::BlockQ8_0* y, int nb) noexcept;
float dot_q8_0_q8_0_avx512(const photon::quant::BlockQ8_0* x, const photon::quant::BlockQ8_0* y, int nb) noexcept;

// Q4_K x Q8_K (QK_K = 256)
float dot_q4_k_q8_k_scalar(const photon::quant::BlockQ4_K* x, const photon::quant::BlockQ8_K* y, int nb) noexcept;
float dot_q4_k_q8_k_avx2(const photon::quant::BlockQ4_K* x, const photon::quant::BlockQ8_K* y, int nb) noexcept;
float dot_q4_k_q8_k_avx512(const photon::quant::BlockQ4_K* x, const photon::quant::BlockQ8_K* y, int nb) noexcept;

// GLM-5.3 IQ formats (IQ2_XXS=16, IQ3_XXS=18, IQ3_S=21, IQ2_S=22) x Q8_K (QK_K = 256)
float dot_iq_q8_k_scalar(int ggml_type, const uint8_t* w_row, const photon::quant::BlockQ8_K* y,
                         int nb, const photon::quant::IqCodebooks* cb) noexcept;
float dot_iq_q8_k_avx2(int ggml_type, const uint8_t* w_row, const photon::quant::BlockQ8_K* y,
                       int nb, const photon::quant::IqCodebooks* cb) noexcept;
float dot_iq_q8_k_avx512(int ggml_type, const uint8_t* w_row, const photon::quant::BlockQ8_K* y,
                         int nb, const photon::quant::IqCodebooks* cb) noexcept;

}  // namespace photon::kernels
