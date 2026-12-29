# Benchmark & Verification Results

**Hardware:** One 12 GB NVIDIA RTX 5070 (GDDR7, `sm_120`) + AMD Ryzen 7 9700X (8c/16t Zen 5, AVX-512 VBMI/VNNI) + 64 GB DDR5 + 2 TB NVMe SSD  
**Model:** `GLM-5.3-Flash` (`Maya-S24`, 88.2 GB MoE, 11,264 routed experts, top-8 active per token, 128K context)  
**Engine Base:** [Project Maya](https://github.com/mw00/project-maya) `v1.1.83` (`810e54edb20b0e547173b6cfbc40ad0c04fb59e0`)

---

## 1. End-to-End 4-Arm Shootout & Baselines

| Configuration | Prefill (`tok/s`) | Pure Decode (`tok/s`) | E2E Mean (`tok/s`) | Disk Reads/tok | NVMe Temp | Routing & Residency Notes |
|---|---:|---:|---:|---:|---:|---|
| Stock `v1.1.83` (unpaced) | `3–4` (1-by-1) | `3.31–3.95` | `~3.2` | `58–69` | `84.9 °C` | Token-by-token prefill fallback (`cannot lend 718 MB`); unpaced NVMe reads |
| Photon `Lossless` (paced `<72.5 °C`) | `7` (74-tok) | `0.8–1.0` | `~0.9` | `55–69` | `69.9 °C` | Exact `8/8` routing with closed-loop C++ NVMe thermal pacing |
| Arm A: Base Profile + ZeroDisk + `NextN MTP` | `139–247` | `25.18–28.01` | `16.35` | `0.00` | `71.9 °C` | Unprofiled expert residency (`-25.0%` E2E vs SWE-profiled residency) |
| Arm B2: SWE Profile + ZeroDisk + `DFlash2` | `143–242` | `18.89–20.08` | `15.14` | `0.00` | `70.9 °C` | `717 MB` external drafter evicted `136` hot GPU experts (`682 → 546`) |
| Arm B3: SWE Profile + `DiskSkip4` + `NextN MTP` | `7–14` | `2.04–4.78` | `2.45` | `18.2–33.8` | `73.9 °C` | Hybrid cold-tail reads from layer 4+ remain NVMe-latency bound |
| **Winner — Photon `Fast` (SWE Profile + ZeroDisk Renorm + NextN MTP)** | **`143–290`** (`256` @ 20.5K) | **`23.85–25.76`** | **`21.79`** | **`0.00`** | **`63.8–70.9 °C`** | **`682` GPU + `~7,298` DDR5 experts, `492 MB` prefill loan, approx kept-weight renorm (`+43.9%` over `DFlash2`)** |

> *Note: Photon `Fast` (and Arms A/B2) skip cold Tier-3 NVMe experts using `full_sum / kept_sum` weight-mass renormalization; head-to-head throughput comparisons against exact `8/8` stock `v1.1.83` and Photon `Lossless` reflect an approximate-vs-exact routing tradeoff.*

---

## 2. Zen 5 AVX-512 Kernel Microbenchmarks (`0.000 ULP`)

Verified against `ggml-cpu` reference `vec_dot` (`7,542/7,542` bit-exact checks in `glm_lane_row4_test`, `0` diffs across all quantized row formats in `native_rows_exact_test`, and `0` `.init_array` static constructor sections in `zen5_glm_iq.cpp.o`): `K=1` (`nt = 1..2`) executes register-resident C++ AVX-512 VBMI/VNNI intrinsics (`src/kernels/cpu/zen5_glm_iq.cpp`, no `.S` call); `K=5` (`nt >= 3`) pairs C++ VBMI superblock decode with the hand-written AVX-512 VNNI lockstep 4-projection assembly loop (`src/kernels/cpu/zen5_glm_iq_asm.S`, zero VBMI instructions in `.S`).

| Workload (`Maya-S24` `4096 × 2048`) | Threads | Baseline `v1.1.83` | Zen 5 AVX-512 Kernel | Speedup | Measured DRAM BW |
|---|---:|---:|---:|---:|---:|
| `K=1` decode (`IQ2_XXS` + `IQ2_S`) | `1t` | `1,050 µs` | **`638 µs`** | **`+64.6%`** | `11.05 GB/s` |
| `K=1` decode (`IQ2_XXS` + `IQ2_S`) | `6t` | `208 µs` | **`136 µs`** | **`+49.6%`** | `51.65 GB/s` |
| `K=1` decode (`IQ2_XXS` + `IQ2_S`) | `8t` | `164 µs` | **`128 µs`** | **`+28.1%`** | **`54.84 GB/s`** (GMI3 ceiling) |
| `K=5` speculative verify (`IQ2_XXS` + `IQ2_S`) | `1t` | `1,819 µs` | **`1,255 µs`** | **`+44.9%`** | `5.59 GB/s` |
| `K=5` speculative verify (`IQ2_XXS` + `IQ2_S`) | `6t` | `362 µs` | **`251 µs`** | **`+45.4%`** | `27.93 GB/s` |
| `K=5` speculative verify (`IQ2_XXS` + `IQ2_S`) | `8t` | `299 µs` | **`211 µs`** | **`+37.8%`** | `33.29 GB/s` |

> *Note: Published speedup percentages are preserved verbatim from the original released benchmark record (`n=32` medians after 16 warmups). Computing `(baseline_µs / zen5_µs − 1)` directly from the integer-rounded `µs` columns above yields `+52.9%` (`K=1, 6t`), `+44.2%` (`K=5, 6t`), and `+41.7%` (`K=5, 8t`), reflecting run-to-run median/rounding differences between the recorded speedup cells and displayed `µs` columns.*

---

## 3. Live 20.5K-Token Session Telemetry

- **Prompt prefill:** `20,543` tokens in **`80.3 s`** (`~256 tok/s`, PCIe 4.0 ×16 saturated at **`26.7 GB/s`**, `0.00 GB` disk reads, `0` pipeline gaps)
- **Sustained thinking decode:** **`24.3–24.4 tok/s`**
- **Hardware during run:** GPU `99%` util, **`52 °C`**, `102.5 W`, `11,370 / 12,227 MiB` VRAM; NVMe **`63.8 °C`**; `0 B` swap (`pswpout_delta: 0`).
