// src/bench/moe_roofline_bench.cpp - Offline DRAM-bound CPU MoE expert-offload roofline micro-benchmark CLI.
//
// Benchmarks the standalone reference isa_dot_{scalar,avx2,avx512} kernels on synthetic 64B-aligned
// in-memory expert slabs (NOT the production Project Maya zen5_glm_iq fused SwiGLU / MONITORX+MWAITX path).
// Emits photon.roofline.v1 JSON with honest working_set_bytes / llc_bytes / cache_resident / dram_representative
// accounting, exact contiguous-slab cache-line formulas, thread-invariant FNV-1a-64 anti-DCE checksums,
// and ratio-normalized scaling-knee analysis. Zero .init_array static constructors.

#include "src/kernels/cpu/isa_dot_kernels.hpp"
#include "src/quant/synth_blocks.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__) && defined(__ELF__)
#include <cpuid.h>
#endif

namespace pq = photon::quant;
namespace pk = photon::kernels;

namespace {

volatile uint64_t g_anti_dce_sink = 0;

enum class IsaKind { kScalar, kAvx2, kAvx512 };

enum class WeightFmt { kIq2Xxs, kIq2S, kIq3Xxs, kQ4K, kQ4_0, kQ8_0 };

struct FmtInfo {
    const char* name;
    WeightFmt fmt;
    int ggml_type;
    int qk;
    size_t block_bytes;
    bool uses_q8_k;  // true -> BlockQ8_K (292B/256), false -> BlockQ8_0 (34B/32)
};

bool parse_gu_fmt(const std::string& s, FmtInfo& out) noexcept {
    if (s == "iq2_xxs") {
        out = {"iq2_xxs", WeightFmt::kIq2Xxs, pq::kGgmlTypeIQ2_XXS, 256, sizeof(pq::BlockIQ2_XXS), true};
        return true;
    }
    if (s == "q4_k") {
        out = {"q4_k", WeightFmt::kQ4K, pq::kGgmlTypeQ4_K, 256, sizeof(pq::BlockQ4_K), true};
        return true;
    }
    if (s == "q4_0") {
        out = {"q4_0", WeightFmt::kQ4_0, pq::kGgmlTypeQ4_0, 32, sizeof(pq::BlockQ4_0), false};
        return true;
    }
    return false;
}

bool parse_down_fmt(const std::string& s, FmtInfo& out) noexcept {
    if (s == "iq2_s") {
        out = {"iq2_s", WeightFmt::kIq2S, pq::kGgmlTypeIQ2_S, 256, sizeof(pq::BlockIQ2_S), true};
        return true;
    }
    if (s == "iq3_xxs") {
        out = {"iq3_xxs", WeightFmt::kIq3Xxs, pq::kGgmlTypeIQ3_XXS, 256, sizeof(pq::BlockIQ3_XXS), true};
        return true;
    }
    if (s == "q4_k") {
        out = {"q4_k", WeightFmt::kQ4K, pq::kGgmlTypeQ4_K, 256, sizeof(pq::BlockQ4_K), true};
        return true;
    }
    if (s == "q8_0") {
        out = {"q8_0", WeightFmt::kQ8_0, pq::kGgmlTypeQ8_0, 32, sizeof(pq::BlockQ8_0), false};
        return true;
    }
    return false;
}

bool host_has_avx2_fma_f16c() noexcept {
#if defined(__x86_64__) && defined(__ELF__)
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    if ((((ecx >> 27) & 1u) == 0) || (((ecx >> 12) & 1u) == 0) || (((ecx >> 29) & 1u) == 0)) return false;
    unsigned xcr0_lo = 0, xcr0_hi = 0;
    asm volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x06u) != 0x06u) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return ((ebx >> 5) & 1u) != 0;
#else
    return false;
#endif
}

bool host_has_avx512_vnni_vbmi() noexcept {
#if defined(__x86_64__) && defined(__ELF__)
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    if ((((ecx >> 27) & 1u) == 0) || (((ecx >> 12) & 1u) == 0) || (((ecx >> 29) & 1u) == 0)) return false;
    unsigned xcr0_lo = 0, xcr0_hi = 0;
    asm volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0xE6u) != 0xE6u) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    const bool bmi2 = ((ebx >> 8) & 1u) != 0;
    const bool avx512f = ((ebx >> 16) & 1u) != 0;
    const bool avx512dq = ((ebx >> 17) & 1u) != 0;
    const bool avx512bw = ((ebx >> 30) & 1u) != 0;
    const bool avx512vl = ((ebx >> 31) & 1u) != 0;
    const bool avx512vbmi = ((ecx >> 1) & 1u) != 0;
    const bool avx512vnni = ((ecx >> 11) & 1u) != 0;
    return bmi2 && avx512f && avx512dq && avx512bw && avx512vl && avx512vbmi && avx512vnni;
#else
    return false;
#endif
}

const char* isa_name(IsaKind k) noexcept {
    switch (k) {
        case IsaKind::kScalar: return "scalar";
        case IsaKind::kAvx2: return "avx2_fma";
        case IsaKind::kAvx512: return "avx512_vnni";
    }
    return "scalar";
}

uint64_t detect_sysfs_llc_bytes(std::string& source) {
    uint64_t max_l3 = 0;
    for (int idx = 0; idx < 16; ++idx) {
        const std::string base = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx);
        std::ifstream flvl(base + "/level");
        int level = 0;
        if (!(flvl >> level) || level != 3) continue;
        std::ifstream fsz(base + "/size");
        std::string token;
        if (!(fsz >> token) || token.empty()) continue;
        uint64_t mult = 1;
        const char suffix = token.back();
        if (suffix == 'K' || suffix == 'k') {
            mult = 1024ULL;
            token.pop_back();
        } else if (suffix == 'M' || suffix == 'm') {
            mult = 1024ULL * 1024ULL;
            token.pop_back();
        } else if (suffix == 'G' || suffix == 'g') {
            mult = 1024ULL * 1024ULL * 1024ULL;
            token.pop_back();
        }
        char* endp = nullptr;
        const unsigned long long val = std::strtoull(token.c_str(), &endp, 10);
        if (endp && *endp == '\0' && val > 0) {
            const uint64_t bytes = static_cast<uint64_t>(val) * mult;
            if (bytes > max_l3) max_l3 = bytes;
        }
    }
    if (max_l3 > 0) {
        source = "sysfs";
        return max_l3;
    }
    source = "fallback_32mib";
    return 33554432ULL;
}

size_t align_up(size_t n, size_t align) noexcept {
    return (n + align - 1u) & ~(align - 1u);
}

uint64_t slab_lines(uint64_t addr, uint64_t len, uint64_t line_bytes = 64ULL) noexcept {
    if (len == 0) return 0;
    return ((addr % line_bytes) + len + line_bytes - 1ULL) / line_bytes;
}

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;

    AlignedBuf() = default;
    ~AlignedBuf() { std::free(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    bool alloc(size_t bytes) noexcept {
        std::free(ptr);
        ptr = nullptr;
        cap = 0;
        const size_t rounded = align_up(bytes == 0 ? 64u : bytes, 64u);
        void* p = std::aligned_alloc(64u, rounded);
        if (!p) return false;
        ptr = static_cast<uint8_t*>(p);
        cap = rounded;
        return true;
    }
};

struct RooflinePool {
    int n_threads;
    int logical_cpus;
    bool pin;
    std::vector<std::thread> workers;
    alignas(64) std::atomic<uint64_t> gen{0};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<bool> stop{false};
    void (*fn_trampoline)(void*, int, int) = nullptr;
    void* fn_ctx = nullptr;

    static void try_pin(std::thread::native_handle_type h, int cpu) noexcept {
#if defined(__linux__)
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        (void)pthread_setaffinity_np(h, sizeof(set), &set);
#else
        (void)h;
        (void)cpu;
#endif
    }

    RooflinePool(int nt, int lcpus, bool do_pin)
        : n_threads(nt), logical_cpus(lcpus > 0 ? lcpus : 1), pin(do_pin) {
        if (pin) {
#if defined(__linux__)
            try_pin(pthread_self(), 0);
#endif
        }
        workers.reserve(static_cast<size_t>(nt > 1 ? nt - 1 : 0));
        for (int i = 1; i < n_threads; ++i) {
            workers.emplace_back([this, i] {
                uint64_t seen = 0;
                int spin = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    const uint64_t g = gen.load(std::memory_order_acquire);
                    if (g == seen) {
                        if (n_threads > logical_cpus || ++spin > 2048) {
                            std::this_thread::yield();
                            spin = 0;
                        } else {
#if defined(__x86_64__)
                            __builtin_ia32_pause();
#endif
                        }
                        continue;
                    }
                    spin = 0;
                    seen = g;
                    fn_trampoline(fn_ctx, i, n_threads);
                    done.fetch_add(1, std::memory_order_acq_rel);
                }
            });
            if (pin) {
                try_pin(workers.back().native_handle(), i % logical_cpus);
            }
        }
    }

    ~RooflinePool() {
        stop.store(true, std::memory_order_release);
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
    }

    template <typename Fn>
    void run(Fn&& fn) {
        if (n_threads <= 1) {
            fn(0, 1);
            return;
        }
        fn_ctx = static_cast<void*>(&fn);
        fn_trampoline = [](void* ctx, int tid, int nth) {
            (*static_cast<Fn*>(ctx))(tid, nth);
        };
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        fn(0, n_threads);
        int spin = 0;
        while (done.load(std::memory_order_acquire) < n_threads - 1) {
            if (n_threads > logical_cpus || ++spin > 2048) {
                std::this_thread::yield();
                spin = 0;
            } else {
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            }
        }
    }
};

float dot_row(const FmtInfo& fi, IsaKind isa, const uint8_t* w_row, const uint8_t* act_buf, int nb) noexcept {
    switch (fi.fmt) {
        case WeightFmt::kIq2Xxs:
        case WeightFmt::kIq2S:
        case WeightFmt::kIq3Xxs: {
            const auto* y = reinterpret_cast<const pq::BlockQ8_K*>(act_buf);
            if (isa == IsaKind::kAvx512) return pk::dot_iq_q8_k_avx512(fi.ggml_type, w_row, y, nb, &pq::kIqCodebooks);
            if (isa == IsaKind::kAvx2) return pk::dot_iq_q8_k_avx2(fi.ggml_type, w_row, y, nb, &pq::kIqCodebooks);
            return pk::dot_iq_q8_k_scalar(fi.ggml_type, w_row, y, nb, &pq::kIqCodebooks);
        }
        case WeightFmt::kQ4K: {
            const auto* x = reinterpret_cast<const pq::BlockQ4_K*>(w_row);
            const auto* y = reinterpret_cast<const pq::BlockQ8_K*>(act_buf);
            if (isa == IsaKind::kAvx512) return pk::dot_q4_k_q8_k_avx512(x, y, nb);
            if (isa == IsaKind::kAvx2) return pk::dot_q4_k_q8_k_avx2(x, y, nb);
            return pk::dot_q4_k_q8_k_scalar(x, y, nb);
        }
        case WeightFmt::kQ4_0: {
            const auto* x = reinterpret_cast<const pq::BlockQ4_0*>(w_row);
            const auto* y = reinterpret_cast<const pq::BlockQ8_0*>(act_buf);
            if (isa == IsaKind::kAvx512) return pk::dot_q4_0_q8_0_avx512(x, y, nb);
            if (isa == IsaKind::kAvx2) return pk::dot_q4_0_q8_0_avx2(x, y, nb);
            return pk::dot_q4_0_q8_0_scalar(x, y, nb);
        }
        case WeightFmt::kQ8_0: {
            const auto* x = reinterpret_cast<const pq::BlockQ8_0*>(w_row);
            const auto* y = reinterpret_cast<const pq::BlockQ8_0*>(act_buf);
            if (isa == IsaKind::kAvx512) return pk::dot_q8_0_q8_0_avx512(x, y, nb);
            if (isa == IsaKind::kAvx2) return pk::dot_q8_0_q8_0_avx2(x, y, nb);
            return pk::dot_q8_0_q8_0_scalar(x, y, nb);
        }
    }
    return 0.0f;
}

void fill_weight_slab(const FmtInfo& fi, uint8_t* dst, size_t n_elems, uint64_t seed) {
    switch (fi.fmt) {
        case WeightFmt::kIq2Xxs:
            pq::generate_iq2_xxs(reinterpret_cast<pq::BlockIQ2_XXS*>(dst), n_elems, seed, pq::SynthDist::kNormal);
            return;
        case WeightFmt::kIq2S:
            pq::generate_iq2_s(reinterpret_cast<pq::BlockIQ2_S*>(dst), n_elems, seed, pq::SynthDist::kNormal);
            return;
        case WeightFmt::kIq3Xxs:
            pq::generate_iq3_xxs(reinterpret_cast<pq::BlockIQ3_XXS*>(dst), n_elems, seed, pq::SynthDist::kNormal);
            return;
        case WeightFmt::kQ4K: {
            std::vector<float> tmp(n_elems);
            pq::fill_synth_fp32(tmp.data(), n_elems, seed, pq::SynthDist::kNormal);
            pq::quantize_q4_k(tmp.data(), reinterpret_cast<pq::BlockQ4_K*>(dst), n_elems);
            return;
        }
        case WeightFmt::kQ4_0: {
            std::vector<float> tmp(n_elems);
            pq::fill_synth_fp32(tmp.data(), n_elems, seed, pq::SynthDist::kNormal);
            pq::quantize_q4_0(tmp.data(), reinterpret_cast<pq::BlockQ4_0*>(dst), n_elems);
            return;
        }
        case WeightFmt::kQ8_0: {
            std::vector<float> tmp(n_elems);
            pq::fill_synth_fp32(tmp.data(), n_elems, seed, pq::SynthDist::kNormal);
            pq::quantize_q8_0(tmp.data(), reinterpret_cast<pq::BlockQ8_0*>(dst), n_elems);
            return;
        }
    }
}

void quantize_act(const FmtInfo& fi, const float* src, uint8_t* dst, size_t n) noexcept {
    if (fi.uses_q8_k) {
        pq::quantize_q8_k(src, reinterpret_cast<pq::BlockQ8_K*>(dst), n);
    } else {
        pq::quantize_q8_0(src, reinterpret_cast<pq::BlockQ8_0*>(dst), n);
    }
}

size_t act_bytes_for(const FmtInfo& fi, int n) noexcept {
    if (fi.uses_q8_k) {
        return static_cast<size_t>(n / pq::kQkK) * sizeof(pq::BlockQ8_K);
    }
    return static_cast<size_t>(n / pq::kQk8_0) * sizeof(pq::BlockQ8_0);
}

int detect_scaling_knee(const std::vector<std::pair<int, double>>& pts, double threshold = 0.15) {
    if (pts.empty()) return 0;
    auto sorted = pts;
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    if (sorted.size() == 1) return sorted[0].first;

    for (size_t i = 0; i + 1 < sorted.size(); ++i) {
        const int t0 = sorted[i].first;
        const int t1 = sorted[i + 1].first;
        const double g0 = sorted[i].second;
        const double g1 = sorted[i + 1].second;
        if (t1 <= t0) continue;
        if (g1 <= g0) return t0;
        const double rel_gain = (g1 - g0) / std::max(g0, 1e-9);
        const double rel_threads = static_cast<double>(t1 - t0) / static_cast<double>(t0);
        const double elasticity = rel_gain / rel_threads;
        if (elasticity < threshold) return t0;
    }

    int peak_t = sorted[0].first;
    double peak_g = sorted[0].second;
    for (const auto& p : sorted) {
        if (p.second > peak_g) {
            peak_g = p.second;
            peak_t = p.first;
        }
    }
    return peak_t;
}

bool parse_int_csv(const std::string& s, std::vector<int>& out) {
    out.clear();
    if (s.empty()) return false;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) return false;
        char* endp = nullptr;
        const long v = std::strtol(item.c_str(), &endp, 10);
        if (!endp || *endp != '\0' || v <= 0 || v > 1024) return false;
        out.push_back(static_cast<int>(v));
    }
    return !out.empty();
}

bool parse_u64_arg(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    char* endp = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &endp, 0);
    if (!endp || *endp != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

struct PointResult {
    int threads = 0;
    int nt = 0;
    double min_us = 0.0;
    double median_us = 0.0;
    double p95_us = 0.0;
    uint64_t bytes_read_per_expert = 0;
    double effective_gbps = 0.0;
    uint64_t flops_per_expert = 0;
    double effective_gflops = 0.0;
    double arithmetic_intensity = 0.0;
    uint64_t cache_lines_touched = 0;
    double useful_bytes_per_cache_line = 0.0;
    double cache_line_utilization = 0.0;
    double scaling_efficiency_vs_1t = 0.0;
    uint64_t checksum_u64 = 0;
};

std::string hex_u64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

void print_usage() {
    std::fprintf(stderr,
                 "Usage: moe_roofline_bench [--profile maya-s24|quick] [--gu-fmt iq2_xxs|q4_k|q4_0]\n"
                 "                          [--down-fmt iq2_s|iq3_xxs|q4_k|q8_0] [--threads 1,2,4,6,8]\n"
                 "                          [--nt 1,2,4] [--isa auto|scalar|avx2|avx512]\n"
                 "                          [--seed <u64|0x...>] [--llc-bytes <u64>] [--warmup <int>]\n"
                 "                          [--iters <int>] [--pin] [--metadata-only] [--out <path>]\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string profile = "maya-s24";
    std::string gu_fmt_s = "iq2_xxs";
    std::string down_fmt_s = "iq2_s";
    std::string threads_s = "1,2,4,6,8";
    std::string nt_s = "1";
    std::string isa_s = "auto";
    std::string out_path;
    uint64_t seed = 0x0050484f544f4e02ULL;
    uint64_t llc_override = 0;
    int warmup_override = -1;
    int iters_override = -1;
    bool pin = false;
    bool metadata_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        if (arg == "--profile") {
            if (!need_val(profile)) return 2;
        } else if (arg == "--gu-fmt") {
            if (!need_val(gu_fmt_s)) return 2;
        } else if (arg == "--down-fmt") {
            if (!need_val(down_fmt_s)) return 2;
        } else if (arg == "--threads") {
            if (!need_val(threads_s)) return 2;
        } else if (arg == "--nt") {
            if (!need_val(nt_s)) return 2;
        } else if (arg == "--isa") {
            if (!need_val(isa_s)) return 2;
        } else if (arg == "--seed") {
            std::string v;
            if (!need_val(v) || !parse_u64_arg(v, seed)) {
                std::fprintf(stderr, "Error: invalid --seed value\n");
                return 2;
            }
        } else if (arg == "--llc-bytes") {
            std::string v;
            if (!need_val(v) || !parse_u64_arg(v, llc_override) || llc_override == 0) {
                std::fprintf(stderr, "Error: --llc-bytes must be a positive integer\n");
                return 2;
            }
        } else if (arg == "--warmup") {
            std::string v;
            if (!need_val(v)) return 2;
            char* endp = nullptr;
            const long w = std::strtol(v.c_str(), &endp, 10);
            if (!endp || *endp != '\0' || w < 0 || w > 10000) {
                std::fprintf(stderr, "Error: --warmup must be >= 0\n");
                return 2;
            }
            warmup_override = static_cast<int>(w);
        } else if (arg == "--iters") {
            std::string v;
            if (!need_val(v)) return 2;
            char* endp = nullptr;
            const long it = std::strtol(v.c_str(), &endp, 10);
            if (!endp || *endp != '\0' || it <= 0 || it > 10000) {
                std::fprintf(stderr, "Error: --iters must be > 0\n");
                return 2;
            }
            iters_override = static_cast<int>(it);
        } else if (arg == "--pin") {
            pin = true;
        } else if (arg == "--metadata-only") {
            metadata_only = true;
        } else if (arg == "--out") {
            if (!need_val(out_path)) return 2;
        } else if (arg == "-h" || arg == "--help") {
            print_usage();
            return 0;
        } else {
            std::fprintf(stderr, "Error: unknown argument '%s'\n", arg.c_str());
            print_usage();
            return 2;
        }
    }

    int n_embd = 0, n_ff = 0, n_experts = 0, active_experts = 0, warmup = 0, iters = 0;
    const char* profile_purpose = "";
    if (profile == "maya-s24") {
        n_embd = 4096;
        n_ff = 2048;
        n_experts = 64;
        active_experts = 4;
        warmup = 16;
        iters = 32;
        profile_purpose = "dram_bandwidth_sweep";
    } else if (profile == "quick") {
        n_embd = 1024;
        n_ff = 512;
        n_experts = 8;
        active_experts = 2;
        warmup = 2;
        iters = 5;
        profile_purpose = "cache_resident_smoke";
    } else {
        std::fprintf(stderr, "Error: unknown --profile '%s' (expected maya-s24 or quick)\n", profile.c_str());
        return 2;
    }
    if (warmup_override >= 0) warmup = warmup_override;
    if (iters_override > 0) iters = iters_override;

    FmtInfo gu_fi{}, down_fi{};
    if (!parse_gu_fmt(gu_fmt_s, gu_fi)) {
        std::fprintf(stderr, "Error: unsupported --gu-fmt '%s'\n", gu_fmt_s.c_str());
        return 2;
    }
    if (!parse_down_fmt(down_fmt_s, down_fi)) {
        std::fprintf(stderr, "Error: unsupported --down-fmt '%s'\n", down_fmt_s.c_str());
        return 2;
    }

    std::vector<int> thread_sweep, nt_sweep;
    if (!parse_int_csv(threads_s, thread_sweep)) {
        std::fprintf(stderr, "Error: invalid --threads '%s'\n", threads_s.c_str());
        return 2;
    }
    if (!parse_int_csv(nt_s, nt_sweep)) {
        std::fprintf(stderr, "Error: invalid --nt '%s'\n", nt_s.c_str());
        return 2;
    }

    const bool has_avx2 = host_has_avx2_fma_f16c();
    const bool has_avx512 = host_has_avx512_vnni_vbmi();
    IsaKind isa = IsaKind::kScalar;
    if (isa_s == "auto") {
        if (has_avx512) isa = IsaKind::kAvx512;
        else if (has_avx2) isa = IsaKind::kAvx2;
        else isa = IsaKind::kScalar;
    } else if (isa_s == "scalar") {
        isa = IsaKind::kScalar;
    } else if (isa_s == "avx2") {
        if (!has_avx2) {
            std::fprintf(stderr, "Error: --isa avx2 requested but host CPU lacks AVX2+FMA+F16C\n");
            return 1;
        }
        isa = IsaKind::kAvx2;
    } else if (isa_s == "avx512") {
        if (!has_avx512) {
            std::fprintf(stderr, "Error: --isa avx512 requested but host CPU lacks AVX-512 VNNI+VBMI\n");
            return 1;
        }
        isa = IsaKind::kAvx512;
    } else {
        std::fprintf(stderr, "Error: invalid --isa '%s' (expected auto|scalar|avx2|avx512)\n", isa_s.c_str());
        return 2;
    }

    std::string llc_source;
    uint64_t llc_bytes = 0;
    if (llc_override > 0) {
        llc_bytes = llc_override;
        llc_source = "cli_override";
    } else {
        llc_bytes = detect_sysfs_llc_bytes(llc_source);
    }

    const int gu_nb = n_embd / gu_fi.qk;
    const int down_nb = n_ff / down_fi.qk;
    const size_t gu_row_bytes = static_cast<size_t>(gu_nb) * gu_fi.block_bytes;
    const size_t down_row_bytes = static_cast<size_t>(down_nb) * down_fi.block_bytes;
    const size_t gate_bytes = static_cast<size_t>(n_ff) * gu_row_bytes;
    const size_t up_bytes = gate_bytes;
    const size_t down_bytes = static_cast<size_t>(n_embd) * down_row_bytes;
    const size_t expert_bytes = gate_bytes + up_bytes + down_bytes;
    const size_t gate_off = 0;
    const size_t up_off = align_up(gate_bytes, 64u);
    const size_t down_off = align_up(up_off + up_bytes, 64u);
    const size_t expert_stride = align_up(down_off + down_bytes, 64u);

    const uint64_t working_set_bytes = static_cast<uint64_t>(n_experts) * static_cast<uint64_t>(expert_bytes);
    const double ws_ratio = static_cast<double>(working_set_bytes) / static_cast<double>(llc_bytes);
    const bool cache_resident = working_set_bytes <= llc_bytes;
    const bool dram_representative = working_set_bytes >= 4ULL * llc_bytes;

    const size_t x_act_bytes = act_bytes_for(gu_fi, n_embd);
    const size_t h_act_bytes = act_bytes_for(down_fi, n_ff);
    const unsigned hw_threads = std::thread::hardware_concurrency();
    const int logical_cpus = hw_threads > 0 ? static_cast<int>(hw_threads) : 1;

    AlignedBuf arena;
    int max_nt = 1;
    for (int nt : nt_sweep) max_nt = std::max(max_nt, nt);
    const size_t x_act_stride = align_up(x_act_bytes, 64u);
    const size_t h_act_stride = align_up(h_act_bytes, 64u);
    AlignedBuf x_act_arena;

    if (!metadata_only) {
        if (!arena.alloc(static_cast<size_t>(n_experts) * expert_stride)) {
            std::fprintf(stderr, "Error: failed to allocate %llu-byte expert arena\n",
                         static_cast<unsigned long long>(working_set_bytes));
            return 1;
        }
        // Populate distinct deterministic expert slabs across all n_experts.
        for (int e = 0; e < n_experts; ++e) {
            uint8_t* eb = arena.ptr + static_cast<size_t>(e) * expert_stride;
            const uint64_t eseed = seed ^ (static_cast<uint64_t>(e + 1) * 0x9E3779B97F4A7C15ULL);
            fill_weight_slab(gu_fi, eb + gate_off, static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd), eseed ^ 0x1111ULL);
            fill_weight_slab(gu_fi, eb + up_off, static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd), eseed ^ 0x2222ULL);
            fill_weight_slab(down_fi, eb + down_off, static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff), eseed ^ 0x3333ULL);
        }
        if (!x_act_arena.alloc(static_cast<size_t>(max_nt) * x_act_stride)) {
            std::fprintf(stderr, "Error: failed to allocate activation buffer\n");
            return 1;
        }
        std::vector<float> x_fp32(static_cast<size_t>(n_embd));
        for (int t = 0; t < max_nt; ++t) {
            pq::fill_synth_fp32(x_fp32.data(), static_cast<size_t>(n_embd),
                                seed ^ (0xA0000000ULL + static_cast<uint64_t>(t)), pq::SynthDist::kNormal);
            quantize_act(gu_fi, x_fp32.data(), x_act_arena.ptr + static_cast<size_t>(t) * x_act_stride,
                         static_cast<size_t>(n_embd));
        }
    }

    std::vector<PointResult> points;
    points.reserve(nt_sweep.size() * thread_sweep.size());
    bool checksum_match = true;

    for (int nt : nt_sweep) {
        const uint64_t bytes_per_exp = static_cast<uint64_t>(expert_bytes) +
                                       static_cast<uint64_t>(nt) * static_cast<uint64_t>(x_act_bytes + h_act_bytes);
        const uint64_t flops_per_exp = 6ULL * static_cast<uint64_t>(n_embd) * static_cast<uint64_t>(n_ff) *
                                       static_cast<uint64_t>(nt);
        const uint64_t lines_touched =
            slab_lines(0, gate_bytes) + slab_lines(0, up_bytes) + slab_lines(0, down_bytes) +
            static_cast<uint64_t>(nt) * (slab_lines(0, x_act_bytes) + slab_lines(0, h_act_bytes));
        const double useful_per_line = static_cast<double>(bytes_per_exp) / static_cast<double>(lines_touched);
        const double line_util = static_cast<double>(bytes_per_exp) / (64.0 * static_cast<double>(lines_touched));
        const double ai = static_cast<double>(flops_per_exp) / static_cast<double>(bytes_per_exp);

        bool have_ref_checksum = false;
        uint64_t ref_checksum = 0;
        double ref_gbps_1t = 0.0;
        int ref_threads_base = 0;
        const size_t nt_start_idx = points.size();

        for (int nth : thread_sweep) {
            PointResult pr{};
            pr.threads = nth;
            pr.nt = nt;
            pr.bytes_read_per_expert = bytes_per_exp;
            pr.flops_per_expert = flops_per_exp;
            pr.arithmetic_intensity = ai;
            pr.cache_lines_touched = lines_touched;
            pr.useful_bytes_per_cache_line = useful_per_line;
            pr.cache_line_utilization = line_util;

            if (!metadata_only) {
                RooflinePool pool(nth, logical_cpus, pin);
                std::vector<float> h_fp32(static_cast<size_t>(active_experts) * static_cast<size_t>(nt) * static_cast<size_t>(n_ff), 0.0f);
                std::vector<float> out_fp32(static_cast<size_t>(active_experts) * static_cast<size_t>(nt) * static_cast<size_t>(n_embd), 0.0f);
                AlignedBuf h_act_arena;
                if (!h_act_arena.alloc(static_cast<size_t>(active_experts) * static_cast<size_t>(nt) * h_act_stride)) {
                    std::fprintf(stderr, "Error: failed to allocate intermediate activation arena\n");
                    return 1;
                }

                auto run_step = [&](int step_idx) -> double {
                    const int base_e = (step_idx * active_experts) % n_experts;
                    const auto t0 = std::chrono::steady_clock::now();

                    const int gu_tot = active_experts * n_ff;
                    pool.run([&](int tid, int nt_pool) {
                        const int q0 = static_cast<int>((static_cast<int64_t>(gu_tot) * tid) / nt_pool);
                        const int q1 = static_cast<int>((static_cast<int64_t>(gu_tot) * (tid + 1)) / nt_pool);
                        for (int q = q0; q < q1; ++q) {
                            const int e_slot = q / n_ff;
                            const int r = q % n_ff;
                            const int e_idx = (base_e + e_slot) % n_experts;
                            const uint8_t* eb = arena.ptr + static_cast<size_t>(e_idx) * expert_stride;
                            const uint8_t* grow = eb + gate_off + static_cast<size_t>(r) * gu_row_bytes;
                            const uint8_t* urow = eb + up_off + static_cast<size_t>(r) * gu_row_bytes;
                            for (int tok = 0; tok < nt; ++tok) {
                                const uint8_t* xact = x_act_arena.ptr + static_cast<size_t>(tok) * x_act_stride;
                                float g = dot_row(gu_fi, isa, grow, xact, gu_nb);
                                float u = dot_row(gu_fi, isa, urow, xact, gu_nb);
                                g = std::fmin(g, 10.0f);
                                u = std::fmin(std::fmax(u, -10.0f), 10.0f);
                                const float ff = (g / (1.0f + std::exp(-g))) * u;
                                h_fp32[(static_cast<size_t>(e_slot) * static_cast<size_t>(nt) + static_cast<size_t>(tok)) *
                                           static_cast<size_t>(n_ff) +
                                       static_cast<size_t>(r)] = ff;
                            }
                        }
                    });

                    for (int idx = 0; idx < active_experts * nt; ++idx) {
                        quantize_act(down_fi, h_fp32.data() + static_cast<size_t>(idx) * static_cast<size_t>(n_ff),
                                     h_act_arena.ptr + static_cast<size_t>(idx) * h_act_stride,
                                     static_cast<size_t>(n_ff));
                    }

                    const int dn_tot = active_experts * n_embd;
                    pool.run([&](int tid, int nt_pool) {
                        const int q0 = static_cast<int>((static_cast<int64_t>(dn_tot) * tid) / nt_pool);
                        const int q1 = static_cast<int>((static_cast<int64_t>(dn_tot) * (tid + 1)) / nt_pool);
                        for (int q = q0; q < q1; ++q) {
                            const int e_slot = q / n_embd;
                            const int r = q % n_embd;
                            const int e_idx = (base_e + e_slot) % n_experts;
                            const uint8_t* eb = arena.ptr + static_cast<size_t>(e_idx) * expert_stride;
                            const uint8_t* drow = eb + down_off + static_cast<size_t>(r) * down_row_bytes;
                            for (int tok = 0; tok < nt; ++tok) {
                                const size_t slot_tok = static_cast<size_t>(e_slot) * static_cast<size_t>(nt) + static_cast<size_t>(tok);
                                const uint8_t* hact = h_act_arena.ptr + slot_tok * h_act_stride;
                                out_fp32[slot_tok * static_cast<size_t>(n_embd) + static_cast<size_t>(r)] =
                                    dot_row(down_fi, isa, drow, hact, down_nb);
                            }
                        }
                    });

                    const auto t1 = std::chrono::steady_clock::now();
                    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(active_experts);
                };

                for (int w = 0; w < warmup; ++w) {
                    (void)run_step(w);
                }
                std::vector<double> timings(static_cast<size_t>(iters));
                for (int it = 0; it < iters; ++it) {
                    timings[static_cast<size_t>(it)] = run_step(warmup + it);
                }
                const uint64_t cksum = pq::fnv1a_64(out_fp32.data(), out_fp32.size() * sizeof(float));
                g_anti_dce_sink = cksum;

                std::sort(timings.begin(), timings.end());
                pr.min_us = timings.front();
                pr.median_us = timings[timings.size() / 2u];
                const size_t p95_idx = (95u * (timings.size() - 1u)) / 100u;
                pr.p95_us = timings[p95_idx];
                pr.effective_gbps = static_cast<double>(bytes_per_exp) / (std::max(pr.median_us, 1e-6) * 1e3);
                pr.effective_gflops = static_cast<double>(flops_per_exp) / (std::max(pr.median_us, 1e-6) * 1e3);
                pr.checksum_u64 = cksum;

                if (!have_ref_checksum) {
                    have_ref_checksum = true;
                    ref_checksum = cksum;
                } else if (cksum != ref_checksum) {
                    checksum_match = false;
                }

                if (nth == 1 || (ref_threads_base == 0 && nth < (ref_threads_base == 0 ? 999999 : ref_threads_base))) {
                    if (nth == 1 || ref_threads_base == 0) {
                        ref_gbps_1t = pr.effective_gbps;
                        ref_threads_base = nth;
                    }
                }
            } else {
                pr.checksum_u64 = 0;
                pr.scaling_efficiency_vs_1t = 1.0;
            }

            points.push_back(pr);
        }

        if (!metadata_only && ref_gbps_1t > 0.0) {
            for (size_t idx = nt_start_idx; idx < points.size(); ++idx) {
                const double ideal = ref_gbps_1t * (static_cast<double>(points[idx].threads) / static_cast<double>(ref_threads_base));
                points[idx].scaling_efficiency_vs_1t = points[idx].effective_gbps / std::max(ideal, 1e-9);
            }
        }
    }

    // Summary over primary (first) nt sweep.
    const int primary_nt = nt_sweep.front();
    double peak_gbps = 0.0;
    int peak_threads = thread_sweep.front();
    std::vector<std::pair<int, double>> knee_curve;
    for (const auto& pr : points) {
        if (pr.nt != primary_nt) continue;
        knee_curve.emplace_back(pr.threads, pr.effective_gbps);
        if (pr.effective_gbps > peak_gbps) {
            peak_gbps = pr.effective_gbps;
            peak_threads = pr.threads;
        }
    }
    const int knee_threads = detect_scaling_knee(knee_curve);

    std::ostringstream js;
    js.setf(std::ios::fixed);
    js << "{\n";
    js << "  \"schema_version\": \"photon.roofline.v1\",\n";
    js << "  \"synthetic_offline_telemetry\": true,\n";
    js << "  \"kernel_suite\": \"reference_isa_dot\",\n";
    js << "  \"metadata\": {\n";
    js << "    \"profile\": \"" << profile << "\",\n";
    js << "    \"profile_purpose\": \"" << profile_purpose << "\",\n";
    js << "    \"seed_hex\": \"" << hex_u64(seed) << "\",\n";
    js << "    \"host_arch\": \"x86_64\",\n";
    js << "    \"isa_selected\": \"" << isa_name(isa) << "\",\n";
    js << "    \"logical_cpus\": " << logical_cpus << ",\n";
    js << "    \"pinned\": " << (pin ? "true" : "false") << ",\n";
    js << "    \"metadata_only\": " << (metadata_only ? "true" : "false") << ",\n";
    js << "    \"llc_bytes\": " << llc_bytes << ",\n";
    js << "    \"llc_source\": \"" << llc_source << "\",\n";
    js << "    \"working_set_bytes\": " << working_set_bytes << ",\n";
    js.precision(6);
    js << "    \"working_set_to_llc_ratio\": " << ws_ratio << ",\n";
    js << "    \"cache_resident\": " << (cache_resident ? "true" : "false") << ",\n";
    js << "    \"dram_representative\": " << (dram_representative ? "true" : "false") << ",\n";
    js << "    \"expert_shape\": {\n";
    js << "      \"n_embd\": " << n_embd << ",\n";
    js << "      \"n_ff\": " << n_ff << ",\n";
    js << "      \"n_experts\": " << n_experts << ",\n";
    js << "      \"active_experts\": " << active_experts << ",\n";
    js << "      \"gu_fmt\": \"" << gu_fi.name << "\",\n";
    js << "      \"down_fmt\": \"" << down_fi.name << "\",\n";
    js << "      \"expert_bytes\": " << expert_bytes << ",\n";
    js << "      \"cache_line_bytes\": 64\n";
    js << "    },\n";
    js << "    \"warmup\": " << warmup << ",\n";
    js << "    \"iters\": " << iters << "\n";
    js << "  },\n";
    js << "  \"points\": [\n";
    for (size_t i = 0; i < points.size(); ++i) {
        const auto& p = points[i];
        js << "    {\n";
        js << "      \"threads\": " << p.threads << ",\n";
        js << "      \"nt\": " << p.nt << ",\n";
        js.precision(3);
        js << "      \"min_us\": " << p.min_us << ",\n";
        js << "      \"median_us\": " << p.median_us << ",\n";
        js << "      \"p95_us\": " << p.p95_us << ",\n";
        js << "      \"bytes_read_per_expert\": " << p.bytes_read_per_expert << ",\n";
        js.precision(4);
        js << "      \"effective_gbps\": " << p.effective_gbps << ",\n";
        js << "      \"flops_per_expert\": " << p.flops_per_expert << ",\n";
        js << "      \"effective_gflops\": " << p.effective_gflops << ",\n";
        js.precision(5);
        js << "      \"arithmetic_intensity_flops_per_byte\": " << p.arithmetic_intensity << ",\n";
        js << "      \"cache_lines_touched\": " << p.cache_lines_touched << ",\n";
        js.precision(4);
        js << "      \"useful_bytes_per_cache_line\": " << p.useful_bytes_per_cache_line << ",\n";
        js.precision(6);
        js << "      \"cache_line_utilization\": " << p.cache_line_utilization << ",\n";
        js.precision(4);
        js << "      \"scaling_efficiency_vs_1t\": " << p.scaling_efficiency_vs_1t << ",\n";
        js << "      \"checksum_u64\": \"" << hex_u64(p.checksum_u64) << "\"\n";
        js << "    }" << (i + 1 < points.size() ? "," : "") << "\n";
    }
    js << "  ],\n";
    js << "  \"summary\": {\n";
    js.precision(4);
    js << "    \"peak_gbps\": " << peak_gbps << ",\n";
    js << "    \"peak_threads\": " << peak_threads << ",\n";
    js << "    \"scaling_knee_threads\": " << knee_threads << ",\n";
    js << "    \"deterministic_checksum_match\": " << (checksum_match ? "true" : "false") << "\n";
    js << "  }\n";
    js << "}\n";

    const std::string output = js.str();
    if (!out_path.empty()) {
        std::ofstream ofs(out_path, std::ios::binary);
        if (!ofs) {
            std::fprintf(stderr, "Error: cannot write output file '%s'\n", out_path.c_str());
            return 1;
        }
        ofs << output;
        if (!ofs.good()) {
            std::fprintf(stderr, "Error: write error on '%s'\n", out_path.c_str());
            return 1;
        }
    } else {
        std::fputs(output.c_str(), stdout);
    }

    return checksum_match ? 0 : 1;
}
