// src/kernels/cpu/zen5_glm_iq_asm.S - Bare-metal AMD Zen 5 AVX-512 VNNI lockstep 4-projection kernel.
//
// Computes 4 quantized projections simultaneously across nb Q8_K superblocks (256 weights/superblock)
// and nt = 1..4 tokens in lockstep:
//   - For Gate+Up: [row0_gate, row0_up, row1_gate, row1_up] (4x reuse of every 64B Q8_K load)
//   - For Down:    [row0_down, row1_down, row2_down, row3_down] (4x reuse of every 64B Q8_K load)
//
// Preserves ggml-cpu exact integer accumulation (vpdpwssd -> fold 16->8 int32 lanes) and per-superblock
// FP32 FMA order (d_x * d_y in FP32, then vfmadd231ps into 8-lane FP32 accumulators) for 0.000 ULP parity.

#if defined(__x86_64__) && defined(__ELF__)
.intel_syntax noprefix
.text

.macro ZEN5_GU2R_TOK y_ptr, j, ig0, iu0, ig1, iu1, is_first
    vmovdqu8        zmm25, zmmword ptr [\y_ptr + 4 + 64*\j]
    vpsubb          zmm26, zmm24, zmm25
    vpblendmb       zmm27 {k1}, zmm25, zmm26
    vpblendmb       zmm28 {k2}, zmm25, zmm26
    vpblendmb       zmm29 {k3}, zmm25, zmm26
    vpblendmb       zmm30 {k4}, zmm25, zmm26
    vpmaddubsw      zmm27, zmm0, zmm27
    vpmaddubsw      zmm28, zmm1, zmm28
    vpmaddubsw      zmm29, zmm2, zmm29
    vpmaddubsw      zmm30, zmm3, zmm30
.if \is_first
    vpxord          \ig0, \ig0, \ig0
    vpxord          \iu0, \iu0, \iu0
    vpxord          \ig1, \ig1, \ig1
    vpxord          \iu1, \iu1, \iu1
.endif
    vpdpwssd        \ig0, zmm27, zmmword ptr [rsi + 512  + 64*\j]
    vpdpwssd        \iu0, zmm28, zmmword ptr [rsi + 768  + 64*\j]
    vpdpwssd        \ig1, zmm29, zmmword ptr [rsi + 1536 + 64*\j]
    vpdpwssd        \iu1, zmm30, zmmword ptr [rsi + 1792 + 64*\j]
.endm

.macro ZEN5_GU2R_LOAD_GRID j
    vmovdqa64       zmm0, zmmword ptr [rsi + 0    + 64*\j]
    vmovdqa64       zmm1, zmmword ptr [rsi + 256  + 64*\j]
    vmovdqa64       zmm2, zmmword ptr [rsi + 1024 + 64*\j]
    vmovdqa64       zmm3, zmmword ptr [rsi + 1280 + 64*\j]
    kmovq           k1, qword ptr [rsi + 2048 + 8*\j]
    kmovq           k2, qword ptr [rsi + 2080 + 8*\j]
    kmovq           k3, qword ptr [rsi + 2112 + 8*\j]
    kmovq           k4, qword ptr [rsi + 2144 + 8*\j]
.endm

.macro ZEN5_GU2R_FMA y_ptr, ig0z, ig0y, iu0z, iu0y, ig1z, ig1y, iu1z, iu1y, acc0z, acc1z
    vbroadcastss    ymm28, dword ptr [\y_ptr]
    vmulps          ymm26, ymm0, ymm28
    vmulps          ymm27, ymm1, ymm28
    vinsertf32x8    zmm26, zmm26, ymm27, 1
    vextracti64x4   ymm25, \ig0z, 1
    vpaddd          ymm25, \ig0y, ymm25
    vextracti64x4   ymm27, \iu0z, 1
    vpaddd          ymm27, \iu0y, ymm27
    vinserti64x4    zmm25, zmm25, ymm27, 1
    vcvtdq2ps       zmm25, zmm25
    vfmadd231ps     \acc0z, zmm26, zmm25

    vmulps          ymm26, ymm2, ymm28
    vmulps          ymm27, ymm3, ymm28
    vinsertf32x8    zmm26, zmm26, ymm27, 1
    vextracti64x4   ymm25, \ig1z, 1
    vpaddd          ymm25, \ig1y, ymm25
    vextracti64x4   ymm27, \iu1z, 1
    vpaddd          ymm27, \iu1y, ymm27
    vinserti64x4    zmm25, zmm25, ymm27, 1
    vcvtdq2ps       zmm25, zmm25
    vfmadd231ps     \acc1z, zmm26, zmm25
.endm

// System V AMD64 ABI:
//   rdi = float* acc              (64B-aligned float[4 * 32], output 8-lane ggml sums per [tok][proj 0..3])
//   rsi = const void* sb_arr      (64B-aligned Zen5Gu2rSuperblock[nb], stride 2240B)
//   rdx = const void* const* act  (act[0..nt-1] -> &y[t][0], stride 292B per block_q8_K)
//   ecx = int nb                  (>= 1)
//   r8d = int nt                  (1..4)
.p2align 6
.globl zen5_glm_iq_4proj_nb_nt1_4_asm
.hidden zen5_glm_iq_4proj_nb_nt1_4_asm
.type zen5_glm_iq_4proj_nb_nt1_4_asm, @function
zen5_glm_iq_4proj_nb_nt1_4_asm:
    vpxord          zmm24, zmm24, zmm24
    vxorps          zmm4,  zmm4,  zmm4
    vxorps          zmm5,  zmm5,  zmm5
    mov             rax, qword ptr [rdx]
    cmp             r8d, 1
    je              .Lnb_nt1
    vxorps          zmm6,  zmm6,  zmm6
    vxorps          zmm7,  zmm7,  zmm7
    mov             r9,  qword ptr [rdx + 8]
    cmp             r8d, 2
    je              .Lnb_nt2
    vxorps          zmm31, zmm31, zmm31
    vmovaps         zmmword ptr [rdi + 256], zmm31
    vmovaps         zmmword ptr [rdi + 320], zmm31
    mov             r10, qword ptr [rdx + 16]
    cmp             r8d, 3
    je              .Lnb_nt3
    vmovaps         zmmword ptr [rdi + 384], zmm31
    vmovaps         zmmword ptr [rdi + 448], zmm31
    mov             r11, qword ptr [rdx + 24]

.p2align 5
.Lnb_nt4_loop:
    ZEN5_GU2R_LOAD_GRID 0
    ZEN5_GU2R_TOK   rax, 0, zmm8,  zmm9,  zmm10, zmm11, 1
    ZEN5_GU2R_TOK   r9,  0, zmm12, zmm13, zmm14, zmm15, 1
    ZEN5_GU2R_TOK   r10, 0, zmm16, zmm17, zmm18, zmm19, 1
    ZEN5_GU2R_TOK   r11, 0, zmm20, zmm21, zmm22, zmm23, 1

    ZEN5_GU2R_LOAD_GRID 1
    ZEN5_GU2R_TOK   rax, 1, zmm8,  zmm9,  zmm10, zmm11, 0
    ZEN5_GU2R_TOK   r9,  1, zmm12, zmm13, zmm14, zmm15, 0
    ZEN5_GU2R_TOK   r10, 1, zmm16, zmm17, zmm18, zmm19, 0
    ZEN5_GU2R_TOK   r11, 1, zmm20, zmm21, zmm22, zmm23, 0

    ZEN5_GU2R_LOAD_GRID 2
    ZEN5_GU2R_TOK   rax, 2, zmm8,  zmm9,  zmm10, zmm11, 0
    ZEN5_GU2R_TOK   r9,  2, zmm12, zmm13, zmm14, zmm15, 0
    ZEN5_GU2R_TOK   r10, 2, zmm16, zmm17, zmm18, zmm19, 0
    ZEN5_GU2R_TOK   r11, 2, zmm20, zmm21, zmm22, zmm23, 0

    ZEN5_GU2R_LOAD_GRID 3
    ZEN5_GU2R_TOK   rax, 3, zmm8,  zmm9,  zmm10, zmm11, 0
    ZEN5_GU2R_TOK   r9,  3, zmm12, zmm13, zmm14, zmm15, 0
    ZEN5_GU2R_TOK   r10, 3, zmm16, zmm17, zmm18, zmm19, 0
    ZEN5_GU2R_TOK   r11, 3, zmm20, zmm21, zmm22, zmm23, 0

    vbroadcastss    ymm0, dword ptr [rsi + 2176]
    vbroadcastss    ymm1, dword ptr [rsi + 2180]
    vbroadcastss    ymm2, dword ptr [rsi + 2184]
    vbroadcastss    ymm3, dword ptr [rsi + 2188]
    ZEN5_GU2R_FMA   rax, zmm8,  ymm8,  zmm9,  ymm9,  zmm10, ymm10, zmm11, ymm11, zmm4, zmm5
    ZEN5_GU2R_FMA   r9,  zmm12, ymm12, zmm13, ymm13, zmm14, ymm14, zmm15, ymm15, zmm6, zmm7

    vmovaps         zmm29, zmmword ptr [rdi + 256]
    vmovaps         zmm30, zmmword ptr [rdi + 320]
    ZEN5_GU2R_FMA   r10, zmm16, ymm16, zmm17, ymm17, zmm18, ymm18, zmm19, ymm19, zmm29, zmm30
    vmovaps         zmmword ptr [rdi + 256], zmm29
    vmovaps         zmmword ptr [rdi + 320], zmm30

    vmovaps         zmm29, zmmword ptr [rdi + 384]
    vmovaps         zmm30, zmmword ptr [rdi + 448]
    ZEN5_GU2R_FMA   r11, zmm20, ymm20, zmm21, ymm21, zmm22, ymm22, zmm23, ymm23, zmm29, zmm30
    vmovaps         zmmword ptr [rdi + 384], zmm29
    vmovaps         zmmword ptr [rdi + 448], zmm30

    add             rsi, 2240
    add             rax, 292
    add             r9,  292
    add             r10, 292
    add             r11, 292
    dec             ecx
    jnz             .Lnb_nt4_loop

    vmovaps         zmmword ptr [rdi + 0],   zmm4
    vmovaps         zmmword ptr [rdi + 64],  zmm5
    vmovaps         zmmword ptr [rdi + 128], zmm6
    vmovaps         zmmword ptr [rdi + 192], zmm7
    vzeroupper
    ret

.p2align 5
.Lnb_nt1:
    ZEN5_GU2R_LOAD_GRID 0
    ZEN5_GU2R_TOK   rax, 0, zmm8, zmm9, zmm10, zmm11, 1
    ZEN5_GU2R_LOAD_GRID 1
    ZEN5_GU2R_TOK   rax, 1, zmm8, zmm9, zmm10, zmm11, 0
    ZEN5_GU2R_LOAD_GRID 2
    ZEN5_GU2R_TOK   rax, 2, zmm8, zmm9, zmm10, zmm11, 0
    ZEN5_GU2R_LOAD_GRID 3
    ZEN5_GU2R_TOK   rax, 3, zmm8, zmm9, zmm10, zmm11, 0
    vbroadcastss    ymm0, dword ptr [rsi + 2176]
    vbroadcastss    ymm1, dword ptr [rsi + 2180]
    vbroadcastss    ymm2, dword ptr [rsi + 2184]
    vbroadcastss    ymm3, dword ptr [rsi + 2188]
    ZEN5_GU2R_FMA   rax, zmm8, ymm8, zmm9, ymm9, zmm10, ymm10, zmm11, ymm11, zmm4, zmm5
    add             rsi, 2240
    add             rax, 292
    dec             ecx
    jnz             .Lnb_nt1
    vmovaps         zmmword ptr [rdi + 0],  zmm4
    vmovaps         zmmword ptr [rdi + 64], zmm5
    vzeroupper
    ret

.p2align 5
.Lnb_nt2:
    ZEN5_GU2R_LOAD_GRID 0
    ZEN5_GU2R_TOK   rax, 0, zmm8,  zmm9,  zmm10, zmm11, 1
    ZEN5_GU2R_TOK   r9,  0, zmm12, zmm13, zmm14, zmm15, 1
    ZEN5_GU2R_LOAD_GRID 1
    ZEN5_GU2R_TOK   rax, 1, zmm8,  zmm9,  zmm10, zmm11, 0
    ZEN5_GU2R_TOK   r9,  1, zmm12, zmm13, zmm14, zmm15, 0
    ZEN5_GU2R_LOAD_GRID 2
    ZEN5_GU2R_TOK   rax, 2, zmm8,  zmm9,  zmm10, zmm11, 0
    ZEN5_GU2R_TOK   r9,  2, zmm12, zmm13, zmm14, zmm15, 0
    ZEN5_GU2R_LOAD_GRID 3
    ZEN5_GU2R_TOK   rax, 3, zmm8,  zmm9,  zmm10, zmm11, 0
    ZEN5_GU2R_TOK   r9,  3, zmm12, zmm13, zmm14, zmm15, 0
    vbroadcastss    ymm0, dword ptr [rsi + 2176]
    vbroadcastss    ymm1, dword ptr [rsi + 2180]
    vbroadcastss    ymm2, dword ptr [rsi + 2184]
    vbroadcastss    ymm3, dword ptr [rsi + 2188]
    ZEN5_GU2R_FMA   rax, zmm8,  ymm8,  zmm9,  ymm9,  zmm10, ymm10, zmm11, ymm11, zmm4, zmm5
    ZEN5_GU2R_FMA   r9,  zmm12, ymm12, zmm13, ymm13, zmm14, ymm14, zmm15, ymm15, zmm6, zmm7
    add             rsi, 2240
    add             rax, 292
    add             r9,  292
    dec             ecx
    jnz             .Lnb_nt2
    vmovaps         zmmword ptr [rdi + 0],   zmm4
    vmovaps         zmmword ptr [rdi + 64],  zmm5
    vmovaps         zmmword ptr [rdi + 128], zmm6
    vmovaps         zmmword ptr [rdi + 192], zmm7
    vzeroupper
    ret

.p2align 5
.Lnb_nt3:
    ZEN5_GU2R_LOAD_GRID 0
    ZEN5_GU2R_TOK   rax, 0, zmm8,  zmm9,  zmm10, zmm11, 1
    ZEN5_GU2R_TOK   r9,  0, zmm12, zmm13, zmm14, zmm15, 1
    ZEN5_GU2R_TOK   r10, 0, zmm16, zmm17, zmm18, zmm19, 1
    ZEN5_GU2R_LOAD_GRID 1
    ZEN5_GU2R_TOK   rax, 1, zmm8,  zmm9,  zmm10, zmm11, 0
    ZEN5_GU2R_TOK   r9,  1, zmm12, zmm13, zmm14, zmm15, 0
    ZEN5_GU2R_TOK   r10, 1, zmm16, zmm17, zmm18, zmm19, 0
    ZEN5_GU2R_LOAD_GRID 2
    ZEN5_GU2R_TOK   rax, 2, zmm8,  zmm9,  zmm10, zmm11, 0
    ZEN5_GU2R_TOK   r9,  2, zmm12, zmm13, zmm14, zmm15, 0
    ZEN5_GU2R_TOK   r10, 2, zmm16, zmm17, zmm18, zmm19, 0
    ZEN5_GU2R_LOAD_GRID 3
    ZEN5_GU2R_TOK   rax, 3, zmm8,  zmm9,  zmm10, zmm11, 0
    ZEN5_GU2R_TOK   r9,  3, zmm12, zmm13, zmm14, zmm15, 0
    ZEN5_GU2R_TOK   r10, 3, zmm16, zmm17, zmm18, zmm19, 0
    vbroadcastss    ymm0, dword ptr [rsi + 2176]
    vbroadcastss    ymm1, dword ptr [rsi + 2180]
    vbroadcastss    ymm2, dword ptr [rsi + 2184]
    vbroadcastss    ymm3, dword ptr [rsi + 2188]
    ZEN5_GU2R_FMA   rax, zmm8,  ymm8,  zmm9,  ymm9,  zmm10, ymm10, zmm11, ymm11, zmm4, zmm5
    ZEN5_GU2R_FMA   r9,  zmm12, ymm12, zmm13, ymm13, zmm14, ymm14, zmm15, ymm15, zmm6, zmm7
    vmovaps         zmm29, zmmword ptr [rdi + 256]
    vmovaps         zmm30, zmmword ptr [rdi + 320]
    ZEN5_GU2R_FMA   r10, zmm16, ymm16, zmm17, ymm17, zmm18, ymm18, zmm19, ymm19, zmm29, zmm30
    vmovaps         zmmword ptr [rdi + 256], zmm29
    vmovaps         zmmword ptr [rdi + 320], zmm30
    add             rsi, 2240
    add             rax, 292
    add             r9,  292
    add             r10, 292
    dec             ecx
    jnz             .Lnb_nt3
    vmovaps         zmmword ptr [rdi + 0],   zmm4
    vmovaps         zmmword ptr [rdi + 64],  zmm5
    vmovaps         zmmword ptr [rdi + 128], zmm6
    vmovaps         zmmword ptr [rdi + 192], zmm7
    vzeroupper
    ret
.size zen5_glm_iq_4proj_nb_nt1_4_asm, .-zen5_glm_iq_4proj_nb_nt1_4_asm

#endif // defined(__x86_64__) && defined(__ELF__)

#if defined(__ELF__)
.section .note.GNU-stack,"",@progbits
#endif
