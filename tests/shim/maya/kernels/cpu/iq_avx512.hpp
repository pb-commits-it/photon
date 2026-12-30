#pragma once
#include <cstddef>
#include <cstdint>
namespace maya::kernels::cpu {
void iq512_rows(int type, const uint8_t* w, size_t row_bytes, int n,
                const void* const* act, int nt, float* const* out, int r0, int r1) noexcept;
}
