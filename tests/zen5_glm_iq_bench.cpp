// tests/zen5_glm_iq_bench.cpp - Synthetic Maya-S24 (4096 x 2048, clamp 10.0) Zen 5 MoE throughput microbenchmark.
// Bit-exact 0.000-ULP parity is verified separately by native_rows_exact_test, glm_lane_row4_test,
// tests/zen5_asm_parity_test.cpp, and the runtime rows_match_ggml guard in native_expert.cpp.
#include "maya/kernels/cpu/native_expert.hpp"
#include "maya/kernels/cpu/zen5_glm_iq.hpp"

#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <thread>
#include <pthread.h>
#include <sched.h>
#include <vector>

namespace kc = maya::kernels::cpu;

struct BenchPool {
    int n;
    std::vector<std::thread> th;
    alignas(64) std::atomic<uint64_t> gen{0};
    alignas(64) std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    const std::function<void(int, int)>* fn = nullptr;

    static void pin_one(pthread_t h, int c) {
        cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); pthread_setaffinity_np(h, sizeof(s), &s);
    }
    explicit BenchPool(int nt) : n(nt) {
        pin_one(pthread_self(), 0);
        for (int i = 1; i < n; ++i) {
            th.emplace_back([this, i] {
                uint64_t seen = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    uint64_t g = gen.load(std::memory_order_acquire);
                    if (g == seen) { __builtin_ia32_pause(); continue; }
                    seen = g;
                    (*fn)(i, n);
                    done.fetch_add(1, std::memory_order_acq_rel);
                }
            });
            pin_one(th.back().native_handle(), i % 16);
        }
    }
    ~BenchPool() {
        stop.store(true);
        for (auto& t : th) t.join();
    }
    void run(const std::function<void(int, int)>& f) {
        fn = &f;
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        f(0, n);
        while (done.load(std::memory_order_acquire) < n - 1) __builtin_ia32_pause();
    }
};

static void run_case(const char* label, int gu_type, int d_type, int nt_tokens) {
    constexpr int n_embd = 4096, n_ff = 2048, n_exp = 64, E = 4;
    constexpr float limit = 10.0f;
    kc::NativeFmt f;
    std::string err;
    if (!kc::native_fmt(gu_type, d_type, n_embd, n_ff, f, err)) {
        std::fprintf(stderr, "native_fmt failed: %s\n", err.c_str());
        std::exit(1);
    }
    std::mt19937 rng(0xC0FFEE12u + (unsigned) d_type);
    std::uniform_real_distribution<float> ds(0.001f, 0.015f);
    std::vector<uint8_t> arena((size_t) n_exp * f.bytes);
    for (auto& b : arena) b = (uint8_t) rng();
    const size_t gu_bb = ggml_type_size((ggml_type) gu_type), d_bb = ggml_type_size((ggml_type) d_type);
    for (int e = 0; e < n_exp; ++e) {
        uint8_t* base = arena.data() + (size_t) e * f.bytes;
        for (size_t o = 0; o < 2 * f.up_off; o += gu_bb) {
            const ggml_fp16_t d = ggml_fp32_to_fp16(ds(rng));
            std::memcpy(base + o, &d, 2);
        }
        for (size_t o = f.down_off; o < f.bytes; o += d_bb) {
            const ggml_fp16_t d = ggml_fp32_to_fp16(ds(rng));
            std::memcpy(base + o, &d, 2);
        }
    }

    std::vector<float> xs((size_t) nt_tokens * n_embd);
    std::vector<uint8_t> act((size_t) nt_tokens * kc::kNativeActBytes);
    std::vector<const void*> ap((size_t) nt_tokens);
    for (int k = 0; k < nt_tokens; ++k) {
        for (int i = 0; i < n_embd; ++i) xs[(size_t) k * n_embd + i] = std::sin(0.37f * i + 0.13f * k) * 0.5f;
        kc::native_quant_act(f, xs.data() + (size_t) k * n_embd, act.data() + (size_t) k * kc::kNativeActBytes);
        ap[(size_t) k] = act.data() + (size_t) k * kc::kNativeActBytes;
    }

    std::printf("=== %s (gu=%d d=%d, expert=%.2f MB, K=%d tokens, Zen5_ASM=%s) ===\n",
                label, gu_type, d_type, f.bytes / 1e6, nt_tokens,
                kc::zen5_glm_iq_supported(d_type) ? "ON" : "OFF");

    for (int threads : {1, 6, 8, 12}) {
        BenchPool pool(threads);
        std::vector<float> lff((size_t) E * nt_tokens * n_ff), ldn((size_t) E * nt_tokens * n_embd);
        std::vector<uint8_t> lhq((size_t) E * nt_tokens * kc::kNativeHBytes);
        std::vector<float*> lf((size_t) E * nt_tokens), ld((size_t) E * nt_tokens);
        std::vector<const void*> lh((size_t) E * nt_tokens);
        for (int i = 0; i < E * nt_tokens; ++i) {
            lf[(size_t) i] = lff.data() + (size_t) i * n_ff;
            ld[(size_t) i] = ldn.data() + (size_t) i * n_embd;
            lh[(size_t) i] = lhq.data() + (size_t) i * kc::kNativeHBytes;
        }

        auto step = [&](int set_idx, double& us_gu, double& us_dn) {
            const int base_e = (set_idx * E) % n_exp;
            const auto t0 = std::chrono::steady_clock::now();
            const int gu_tot = E * n_ff;
            pool.run([&](int tid, int nth) {
                const int q0 = (int) ((int64_t) gu_tot * tid / nth);
                const int q1 = (int) ((int64_t) gu_tot * (tid + 1) / nth);
                for (int q = q0; q < q1;) {
                    const int i = q / n_ff, r0 = q % n_ff, r1 = std::min(n_ff, r0 + (q1 - q));
                    const uint8_t* eb = arena.data() + (size_t) ((base_e + i) % n_exp) * f.bytes;
                    kc::native_gu_rows_split(f, eb, eb + f.up_off, ap.data(), nt_tokens,
                                             lf.data() + (size_t) i * nt_tokens, r0, r1, limit);
                    q += r1 - r0;
                }
            });
            const auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < E * nt_tokens; ++i) kc::native_quant_h(f, lf[(size_t) i], (void*) lh[(size_t) i]);
            const int dn_tot = E * n_embd;
            pool.run([&](int tid, int nth) {
                const int q0 = (int) ((int64_t) dn_tot * tid / nth);
                const int q1 = (int) ((int64_t) dn_tot * (tid + 1) / nth);
                for (int q = q0; q < q1;) {
                    const int i = q / n_embd, r0 = q % n_embd, r1 = std::min(n_embd, r0 + (q1 - q));
                    const uint8_t* eb = arena.data() + (size_t) ((base_e + i) % n_exp) * f.bytes;
                    kc::native_down_rows_split(f, eb + f.down_off, lh.data() + (size_t) i * nt_tokens, nt_tokens,
                                               ld.data() + (size_t) i * nt_tokens, r0, r1);
                    q += r1 - r0;
                }
            });
            const auto t2 = std::chrono::steady_clock::now();
            us_gu = std::chrono::duration<double, std::micro>(t1 - t0).count() / E;
            us_dn = std::chrono::duration<double, std::micro>(t2 - t1).count() / E;
        };

        double dummy1, dummy2;
        for (int w = 0; w < 16; ++w) step(w, dummy1, dummy2);
        std::array<double, 32> tot{}, gus{}, dns{};
        for (int r = 0; r < 32; ++r) {
            step(r + 16, gus[(size_t) r], dns[(size_t) r]);
            tot[(size_t) r] = gus[(size_t) r] + dns[(size_t) r];
        }
        std::sort(tot.begin(), tot.end());
        std::sort(gus.begin(), gus.end());
        std::sort(dns.begin(), dns.end());
        const double med_tot = tot[16], med_gu = gus[16], med_dn = dns[16];
        std::printf("  threads %2d: expert %6.1f us (%5.2f GB/s) | gu %6.1f us (%5.2f GB/s) | down %6.1f us (%5.2f GB/s)\n",
                    threads, med_tot, (f.bytes / 1e3) / med_tot,
                    med_gu, (2.0 * f.up_off / 1e3) / med_gu,
                    med_dn, ((f.bytes - f.down_off) / 1e3) / med_dn);
    }
}

int main() {
    run_case("Maya-S24 Trunk Majority (blk.7..40: GU=IQ2_XXS, Down=IQ2_S)", 16, 22, 1);
    run_case("Maya-S24 Trunk Ends (blk.3..6,41..44: GU=IQ2_XXS, Down=IQ3_XXS)", 16, 18, 1);
    run_case("Maya-S24 Verify Window K=5 (GU=IQ2_XXS, Down=IQ2_S)", 16, 22, 5);
    return 0;
}
