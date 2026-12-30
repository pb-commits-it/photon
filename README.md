# Photon — `GLM-5.3-Flash` (`88.2 GB` MoE) on One `12 GB` GPU

Zen 5 AVX-512 VBMI/VNNI MoE kernels (C++ intrinsics + VNNI assembly), 12 GB three-tier expert residency with approximate kept-weight zero-disk renormalization, `MONITORX`/`MWAITX` hardware worker parking, and closed-loop NVMe thermal pacing for `GLM-5.3-Flash` (`Maya-S24`, `11,264` routed experts, `128K` context) on one `12 GB RTX 5070` with a `Ryzen 7 9700X` and `64 GB DDR5`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/photon-architecture-dark.svg">
  <img src="assets/photon-architecture.svg" alt="Photon three-tier expert residency schematic, PCIe 4.0 x16 dataflow, decode and drafter shootout, batched GPU prefill speedup, Zen 5 AVX-512 kernel bandwidth, and closed-loop NVMe thermal pacing on one 12 GB RTX 5070.">
</picture>

## Highlights

1. **`GLM-5.3-Flash` (`88.2 GB` MoE, `128K` context)** running locally on **one `12 GB RTX 5070`** with an **AMD `Ryzen 7 9700X`** (`8c/16t` Zen 5) and **`64 GB DDR5`**.
2. **Decode (`6.9×` over stock `v1.1.83`):** `3.3–3.9 → 25.8 tok/s` pure decode (**`21.8 tok/s`** end-to-end across the 4-arm shootout suite).
3. **Prefill (`70×` over stock `v1.1.83`):** `3–4 → 290 tok/s` peak batched 512-token GPU prefill (**`256 tok/s`** measured live on a `20,543`-token prompt in `80.3 s`, saturating PCIe 4.0 ×16 at `26.7 GB/s` with `0` pipeline gaps).
4. **Zen 5 AVX-512 MoE kernels (`src/kernels/cpu/zen5_glm_iq.cpp` + `src/kernels/cpu/zen5_glm_iq_asm.S`):** **bit-exact `0.000 ULP` parity** (`7,542/7,542` checks against `ggml-cpu`), `0` `.init_array` static constructors, **`54.8 GB/s`** at `8` threads via C++ AVX-512 VBMI/VNNI intrinsics (no superblock buffer or `.S` call) on `K=1`/`K=2` (`+64.6%` at `1t`, `+28.1%` at `8t`), and C++ VBMI decode + hand-written AVX-512 VNNI assembly (`zen5_glm_iq_asm.S`) on multi-token verify windows (`nt >= 3`, `+37.8%` on `K=5`).
5. **12 GB three-tier expert residency:** pins the **`682` hottest SWE-profiled experts** in GDDR7 (`4.52 GB`) and **`~7,298` experts** in DDR5 (`48.5 GB`, `~7,980 / 11,264` resident in silicon), lends **`492 MB`** of VRAM slots during 512-token batched prefill, and uses approximate kept-weight renormalization (`full_sum / kept_sum`, preserving total routing weight mass while omitting cold Tier-3 experts) in `fast` mode (`0.00` disk reads/tok) or exact `8/8` routing in `lossless` mode.
6. **Drafter shootout (`NextN MTP` vs `DFlash2`):** built-in `NextN MTP` beat `DFlash2` by **`+43.9%`** (**`21.8` vs `15.1 tok/s`**) because `DFlash2`'s `717 MB` footprint evicted `136` hot GPU experts (`682 → 546`).
7. **Thermal pacing & hardware worker parking:** `MONITORX`/`MWAITX` worker parking and closed-loop C++ `/sys/class/nvme` thermal pacing took the `2 TB NVMe SSD` from **`84.9 °C` to `63.8–70.9 °C`** with **`0 B` swap**.

---

## Engineering Overview

### Why Fitting an `88.2 GB` MoE onto One `12 GB` Card Is Hard

`GLM-5.3-Flash` (`Maya-S24` quantized pack) spans **`88.2 GB`** across **`11,264` routed experts** (`top-8` active per token) plus dense attention/shared-expert trunk layers and a `128K` KV cache. On one `12 GB RTX 5070` (`11.47 GB` usable VRAM alongside `64 GB` host DDR5 and an unheatsinked `2 TB NVMe SSD`), stock `Project Maya v1.1.83` hits three walls simultaneously:

- **Prefill collapse (`3–4 tok/s`):** after reserving dense trunk weights and streamed KV state, VRAM cannot lend the default `718 MB` staging arena, forcing prefill back to token-by-token execution.
- **Storage-bound decode (`3.31–3.95 tok/s`):** `~3,284` cold tail experts spill past `64 GB` RAM onto NVMe, triggering `58–69` synchronous `O_DIRECT` SSD reads per generated token.
- **NVMe thermal runaway (`84.9 °C`):** sustained cold-expert warming and disk-backed routing push an unheatsinked NVMe controller to `84.9 °C`.

### What Worked

1. **Three-tier residency, `492 MB` prefill slot loan & approximate zero-disk weight renormalization (`src/core/glm_prefill.cu`, `src/core/glm_window.cu`, `src/kernels/cuda/glm_fast.cu`):**
   - Sizing the prefill loan (`MAYA_GLM_PREFILL_KEEP=11`, `492 MB`) keeps `682` SWE-profiled hot experts in GDDR7 (`4.52 GB`) and `~7,298` in pinned DDR5 (`48.5 GB`) while unlocking batched 512-token GPU prefill at `26.7 GB/s` over PCIe 4.0 ×16 (`290 tok/s` peak, `256 tok/s` across `20,543` tokens).
   - In `fast` mode (`MAYA_GLM_DISK_SKIP_FROM=0`), cold Tier-3 experts that miss both GDDR7 and DDR5 are skipped in both prefill (`prefill_renorm_skip_kernel`) and decode/MTP verify windows (`moe_route_kernel`), rescaling surviving top-`k` expert weights by `full_sum / kept_sum` in FP64 before casting back to FP32 while keeping the final `NextN MTP` head exact (`8/8`). Because cold Tier-3 experts are deterministically omitted rather than evaluated, `fast` mode is an approximate routing tradeoff relative to exact `8/8` stock and `lossless` execution.
2. **Bare-metal Zen 5 AVX-512 MoE kernels (`src/kernels/cpu/zen5_glm_iq.cpp`, `src/kernels/cpu/zen5_glm_iq_asm.S`, `src/kernels/cpu/native_expert.cpp`):**
   - Decodes `IQ2_XXS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S` codebooks via 2-plane `vpermi2b` VBMI register LUTs in C++ AVX-512 intrinsics (`zen5_glm_iq.cpp`): `K=1`/`K=2` (`nt = 1..2`) execute direct C++ AVX-512 VBMI/VNNI intrinsics without calling `.S` or materializing a superblock buffer, while multi-token windows (`nt >= 3`, e.g., `K=5`) feed decoded superblocks into the hand-written AVX-512 VNNI lockstep 4-projection assembly loop (`zen5_glm_iq_asm.S`, `vpdpwssd` over `[gate0, up0, gate1, up1]` and `[down0..down3]`, reusing every 64-byte `Q8_K` activation load `4×`).
   - Preserves `ggml-cpu`'s exact integer accumulation and per-superblock FP32 FMA order for **`0.000 ULP` bit-identical output** (`rows_match_ggml` runtime self-check on first dispatch; `7,542/7,542` test cases passed) while reaching **`54.84 GB/s`** at `8` threads (Zen 5 single-CCD GMI3 read ceiling).
3. **Hardware `MONITORX`/`MWAITX` parking & closed-loop C++ NVMe thermal pacing (`src/core/glm_fast_state.hpp`, `src/kernels/cpu/pool.cpp`, `src/core/glm_fast_path.cu`):**
   - Replaces busy-wait `PAUSE` loops in the CPU expert worker pool with cache-line-isolated (`alignas(64)`) AMD `MONITORX`/`MWAITX` hardware C-state waits between token dispatches.
   - Polls `/sys/class/nvme/nvme*/hwmon*/temp*_input` directly inside C++ shard warming (`fast_warm`, `71.5 °C` cap) and `read_slice` (`72.5 °C` cap), holding NVMe peak temperature to **`63.8–70.9 °C`** (vs `84.9 °C` unpaced).

### What Did Not Work

- **External `DFlash2` speculative drafter (`Arm B2`, `15.14 tok/s` vs `21.79 tok/s` E2E):** on a `12 GB` budget, `DFlash2`'s `717 MB` weight/KV footprint evicted `136` hot experts out of GDDR7 (`682 → 546` slots, `4.52 → 3.62 GB`). The extra CPU/PCIe expert traffic outweighed its draft acceptance; `GLM-5.3`'s built-in `NextN MTP` head needed `0 MB` of separate drafter residency and won by **`+43.9%`**.
- **Hybrid `DiskSkip4` cold-tail reads (`Arm B3`, `2.45 tok/s` E2E):** allowing NVMe expert reads on layers `0–3` and skipping only from layer `4+` still issued `18.2–33.8` synchronous SSD reads per token, leaving generation storage-bound.
- **Unprofiled base expert residency (`Arm A`, `16.35 tok/s` vs `21.79 tok/s` E2E):** populating the `682` GDDR7 slots from generic base-corpus frequencies rather than SWE/code+math activation frequencies cut end-to-end throughput by `25.0%` (`16.35` vs `21.79 tok/s`).

Full benchmark tables and live 20.5K-token session telemetry are in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

---

## Repository Layout

```text
.
├── assets/
│   ├── photon-architecture.svg           # Light-theme architecture & benchmark plate (DWG PH-01)
│   └── photon-architecture-dark.svg      # Dark-theme variant (prefers-color-scheme: dark)
├── benchmarks/
│   └── RESULTS.md                        # 4-arm shootout, Zen 5 microbenchmarks & 20.5K telemetry
├── configs/
│   ├── env.example.sh                    # Runtime tier sizing & NVMe thermal guard knobs
│   ├── maya-glm53-s24-fast.example.json  # 128K fast-mode template (env: MAYA_GLM_DISK_SKIP_FROM=0)
│   └── maya-glm53-s24-lossless.example.json  # 128K lossless-mode template (exact 8/8, NVMe-paced)
├── patches/
│   └── maya-v1.1.83-glm53-photon.patch   # Clean unified diff against mw00/project-maya @ 810e54ed
├── scripts/
│   ├── apply-patch.sh                    # Copies Zen 5 sources & applies unified patch cleanly
│   ├── audit_configs.py                  # Grounded static auditor for launch profiles & runtime knobs
│   ├── build_v02.sh                      # Shared offline C++20 build & ELF/ISA verification helper
│   ├── roofline_bench.py                 # Wrapper, schema validator & knee analyzer for MoE roofline CLI
│   └── verify.sh                         # Offline local verification suite (hygiene, ISA, 0-ULP ASM)
├── src/
│   ├── bench/
│   │   └── moe_roofline_bench.cpp        # DRAM-bound synthetic CPU MoE roofline benchmark CLI
│   ├── kernels/cpu/
│   │   ├── isa_dot_avx2.cpp              # COMDAT-isolated AVX2+FMA+F16C dot-product kernels
│   │   ├── isa_dot_avx512.cpp            # COMDAT-isolated AVX-512 VNNI+VBMI dot-product kernels
│   │   ├── isa_dot_kernels.hpp           # Multi-ISA 0.000-ULP dot-product kernel API
│   │   ├── isa_dot_scalar.cpp            # COMDAT-isolated pure-scalar reference dot kernels
│   │   ├── zen5_glm_iq.hpp               # Zen 5 IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S kernel API
│   │   ├── zen5_glm_iq.cpp               # 2-plane lattice VBMI/VNNI driver & CPUID guard
│   │   └── zen5_glm_iq_asm.S             # Hand-written x86-64 Zen 5 AVX-512 VNNI loop (nt >= 3)
│   └── quant/
│       ├── synth_blocks.hpp              # Wire-exact in-memory quantized block & codebook API
│       └── synth_blocks.cpp              # Deterministic SplitMix64 quantizers & constinit codebooks
└── tests/
    ├── shim/                             # Minimal upstream headers shared by Gate 3 & ISA parity
    │   ├── ggml-common.h                 # Minimal block_q8_K & codebook extern declarations
    │   └── maya/kernels/cpu/             # Trampoline to zen5_glm_iq.hpp + iq_avx512/layout shims
    ├── test_audit_configs.py             # Positive/negative rule tests & static-parse checks for auditor
    ├── test_fp16_f16c_check.cpp          # Isolated -mf16c TU verifying fp16 <-> fp32 vs hardware F16C
    ├── test_isa_parity.cpp               # Multi-ISA & unmodified Zen 5 0.000-ULP parity suite
    ├── test_remediation_hygiene.py       # Offline hygiene, attribution, config & SVG checks
    ├── test_roofline_bench.py            # Roofline schema, cache-line, knee & negative CLI tests
    ├── test_synth_blocks.cpp             # Block layout, fp16/F16C, IQ lattice & golden-digest tests
    ├── test_v02_published_guard.py       # SHA-256 immutability guard pinning all 16 frozen v0.1 files
    ├── zen5_asm_parity_test.cpp          # Standalone 0.000-ULP Zen 5 ASM parity test (nt=1..4)
    └── zen5_glm_iq_bench.cpp             # Synthetic Maya-S24 (4096x2048) Zen 5 MoE microbenchmark
```

---

## Reproducing Build & `0.000 ULP` Parity Tests

### 1. Apply Photon onto Upstream Project Maya (`v1.1.83`)

```bash
git clone https://github.com/mw00/project-maya.git
cd project-maya
git checkout 810e54edb20b0e547173b6cfbc40ad0c04fb59e0

/path/to/photon/scripts/apply-patch.sh "$PWD"
```

### 2. Run Offline Local Verification & CPU Kernel Parity Suite (No GPU Required)

Verify repository hygiene, ISA constraints (VNNI-only `.S`, VBMI in `.cpp`, `0` `.init_array`), standalone `0.000 ULP` Zen 5 assembly parity (`nt=1..4`), and config/SVG invariants completely offline directly in this repository:

```bash
./scripts/verify.sh

# Optional: also run full upstream Project Maya CPU (and CUDA) integration checks offline
./scripts/verify.sh --maya-dir /path/to/project-maya
```

Or build and run the upstream Project Maya CPU parity targets directly:

```bash
cmake -B build-cpu -G Ninja \
  -DMAYA_ENABLE_CUDA=OFF \
  -DMAYA_BUILD_TESTS=ON \
  -DMAYA_NATIVE_EXPERTS=ON \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build-cpu zen5_glm_iq_bench native_rows_exact_test glm_lane_row4_test

# Verify zero static constructors (.init_array) and 0.000 ULP parity against ggml-cpu
readelf -S build-cpu/CMakeFiles/maya_kernels_cpu.dir/src/kernels/cpu/zen5_glm_iq.cpp.o | grep -i init_array || echo "CLEAN"
./build-cpu/native_rows_exact_test
./build-cpu/glm_lane_row4_test
./build-cpu/zen5_glm_iq_bench
```

### 3. Build Full CUDA Engine (`sm_120` RTX 5070 or `sm_89` Ada)

```bash
cmake -B build -G Ninja \
  -DMAYA_ENABLE_CUDA=ON \
  -DMAYA_BUILD_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build maya zen5_glm_iq_bench

# Source runtime tier & thermal pacing configuration (fast | hybrid | lossless)
MAYA_GLM53_MODE=fast source /path/to/photon/configs/env.example.sh
```

---

## v0.2 Offline Developer & Verification Tooling

### Synthetic In-Memory Quantized Block Generator & Published-Artifact Guard

`src/quant/synth_blocks.{hpp,cpp}` provides deterministic SplitMix64 in-memory quantized block generation (`Q4_0`, `Q4_K`, `Q8_0`, `Q8_K`, `IQ2_XXS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`), `constinit` `.rodata` lattice-valid codebooks (`0` `.init_array`), and IEEE-754 `fp16 <-> fp32` conversions verified bit-for-bit against hardware F16C via `tests/test_fp16_f16c_check.cpp`. It operates strictly on synthetic in-memory CPU buffers (zero file I/O, zero model-weight loaders, zero serializers). `tests/test_v02_published_guard.py` pins exact SHA-256 hashes for all 16 frozen v0.1 published artifacts.

```bash
OUT="$(mktemp -d)"
./scripts/build_v02.sh --out-dir "$OUT" --targets synth
"$OUT/test_synth_blocks"
python3 -m unittest -v tests/test_v02_published_guard.py
rm -rf "$OUT"
```

### Multi-ISA `0.000 ULP` Kernel Parity Suite & Shared Gate 3 Shims

`src/kernels/cpu/isa_dot_{kernels.hpp,scalar.cpp,avx2.cpp,avx512.cpp}` and `tests/test_isa_parity.cpp` verify `0.000 ULP` (0 bit differences) across COMDAT-isolated Scalar, AVX2+FMA+F16C, and AVX-512 VNNI dot kernels (`Q4_0`, `Q8_0`, `Q4_K`, `IQ2_XXS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, plus raw-operand saturating `maddubs_dpwssd`) as well as unmodified production `src/kernels/cpu/zen5_glm_iq.cpp` + `zen5_glm_iq_asm.S` (`nt = 1..5`, `nb = 1..32`, subnormals, `-128` wrap-on-negate, and misaligned canary-guarded buffers) using the committed `tests/shim/` headers shared with Gate 3. Unavailable host ISAs are skipped cleanly via CPUID/XGETBV without `SIGILL`; set `PHOTON_REQUIRE_AVX512=1` to fail closed if AVX-512 VNNI+VBMI is absent or disabled.

```bash
LC_ALL=C REQUIRE_GIT=1 PHOTON_REQUIRE_AVX512=1 ./scripts/verify.sh
```

### CPU MoE Expert-Offload Roofline Micro-Benchmark CLI

`src/bench/moe_roofline_bench.cpp` and `scripts/roofline_bench.py` provide an offline synthetic CPU MoE roofline micro-benchmark emitting `photon.roofline.v1` JSON or Markdown tables. The default `maya-s24` profile rotates across 64 distinct experts (`428.00 MiB` working set, `13.375×` a `32 MiB` L3 LLC) to avoid cache-resident bandwidth inflation, while `quick` (`3.34 MiB`) is labeled as a cache-resident smoke profile. Both report `working_set_bytes`, `llc_bytes`, `cache_resident`, `dram_representative`, contiguous 64-byte cache-line utilization, thread-invariant FNV-1a-64 checksums, and ratio-normalized scaling-knee elasticity.

> *Note: This CLI benchmarks the standalone reference `isa_dot` kernels on synthetic in-memory slabs — **not** the production Project Maya `zen5_glm_iq` fused SwiGLU or `MONITORX`/`MWAITX` worker-pool path — and its telemetry is **not comparable** to the published production numbers in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).*

```bash
# Cache-resident functional smoke
./scripts/roofline_bench.py --profile quick --threads 1,2,4 --nt 1 --markdown

# DRAM-bound 64-expert (428 MiB) sweep
./scripts/roofline_bench.py --profile maya-s24 --threads 1,4,8 --nt 1 --json
```

### Grounded Configuration & Launch-Profile Static Auditor

`scripts/audit_configs.py` statically validates Photon launch profiles (`configs/*.example.json`) and per-mode `configs/env.example.sh` parity without executing shell scripts. Every rule (`CFG-SCHEMA`, `CFG-ARGS`, `CFG-MODE`, `CFG-ENV-PARITY`, `CFG-MEMORY`, opt-in `CFG-BUDGET`, `CFG-THERMAL`, and `CFG-KERNEL`) is grounded strictly in real repository keys, CLI flags, and runtime environment knobs, with explicit binary (`MiB`/`GiB`) and decimal (`MB`/`GB`) unit flags.

```bash
./scripts/audit_configs.py --env-sh configs/env.example.sh configs/*.json
```

---

## Credits & License

Patches and kernels on top of the open-source [Project Maya](https://github.com/mw00/project-maya) engine (`v1.1.83`, commit `810e54edb20b0e547173b6cfbc40ad0c04fb59e0`, MIT License) by [Peasant Smith](https://github.com/mw00) and the Project Maya / Strata contributors.

Model weights (`GLM-5.3-Flash` / `Maya-S24`) are not redistributed in this repository and remain subject to their upstream model license. All code and patches in this repository are released under the [MIT License](LICENSE).
