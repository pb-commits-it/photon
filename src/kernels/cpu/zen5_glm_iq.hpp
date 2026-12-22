// include/maya/kernels/cpu/zen5_glm_iq.hpp - Bare-metal Zen 5 AVX-512 VNNI + VBMI + ASM kernels for GLM MoE.
//
// Provides 0.000-ULP bit-identical replacements (verified against ggml-cpu vec_dot) for:
//   - Fused 2-row [Gate, Up] + clamped SwiGLU (IQ2_XXS=16, IQ3_XXS=18, IQ3_S=21, IQ2_S=22), nt >= 1
//   - Lockstep 4-row Down / row projections (IQ2_XXS=16, IQ3_XXS=18, IQ3_S=21, IQ2_S=22), nt >= 1
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::kernels::cpu {

bool zen5_glm_iq_supported(int ggml_type) noexcept;

bool zen5_glm_iq_gu_split(int ggml_type, const uint8_t* gate_base, const uint8_t* up_base, size_t gu_row,
                          int n, const void* const* act, int nt, float* const* ff, int r0, int r1,
                          float swiglu_limit) noexcept;

bool zen5_glm_iq_down_split(int ggml_type, const uint8_t* down_base, size_t d_row, int n,
                            const void* const* hq, int nt, float* const* out, int r0, int r1) noexcept;

void zen5_glm_iq_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n,
                      const void* const* act, int nt, float* const* out, int r0, int r1) noexcept;

}  // namespace maya::kernels::cpu
