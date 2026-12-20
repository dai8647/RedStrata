// engine/src/nemochonk/nc_qtip_bench.cu
// Step 2 & Step 3a microbenchmark:
//   1. GPU (RX 7800 XT gfx1101) parity check: CPU ref vs GPU QTIP (1MAD_RDNA3 & HYB_Q8), target cos >= 0.9999
//   2. GPU GEMV latency: MXFP4 (sm86::mx::split_hot) vs QTIP 1MAD_RDNA3 vs QTIP HYB_Q8 (T=1 & T=4, 10 experts, I=4096, L=768)
//   3. GPU had128 latency overhead per MoE layer (target <= 3 us)
//   4. CPU (Ryzen 5 5500, 6 threads) cold expert latency: MXFP4 (dot_cpu_q8_4rows) vs QTIP HYB_Q8 AVX2 (go/pivot <=0.85x vs >1.0x)

#include "nc_qtip_sm86.cuh"
#include "nc_cpu_mxfp4.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace strata::nemochonk {
void nc_qtip_had128_su_cpu(const float* src, const float* su, float* dst, int K) noexcept;
void nc_qtip_gemv_scalar_ref(const uint32_t* W_trellis, const uint16_t* sv_fp16,
                             const float* x_rot, float* out,
                             int R, int K, int L_bits, int codebook_id, const float* lut) noexcept;
void nc_qtip_gemv_avx2_4r(const uint32_t* W_trellis, const uint16_t* sv_fp16,
                          const float* x_rot, float* out,
                          int R, int K, int L_bits, const float* lut) noexcept;
}

using namespace strata::nemochonk;
using B = __nv_bfloat16;

static uint16_t host_f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
static uint16_t host_f32_to_fp16(float x) {
    __half h = __float2half(x);
    uint16_t u; std::memcpy(&u, &h, 2);
    return u;
}
static float host_bf16_round(float x) {
    uint16_t b = host_f32_to_bf16(x);
    uint32_t u = (uint32_t)b << 16;
    float out; std::memcpy(&out, &u, 4);
    return out;
}
static float host_clamped_relu2(float x, float clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = host_bf16_round(clamp * std::tanh(x / clamp));
    return c > 0.0f ? host_bf16_round(c * c) : 0.0f;
}

static void cosine_and_rel(const float* ref, const float* tst, int n, double& cos_out, double& rel_out) {
    double num = 0, dr = 0, dt = 0, err2 = 0;
    for (int i = 0; i < n; ++i) {
        double a = ref[i], b = tst[i];
        num += a * b; dr += a * a; dt += b * b;
        double d = a - b; err2 += d * d;
    }
    cos_out = num / (std::sqrt(dr * dt) + 1e-30);
    rel_out = std::sqrt(err2 / (dr + 1e-30));
}

int main() {
    constexpr int I = 4096;
    constexpr int L = 768;
    constexpr int N_EXP = 32; // pool of 32 resident experts for benchmark
    constexpr int K_TOP = 10;
    constexpr float CLAMP = 16.0f;

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("[nc_qtip_bench] Device 0: %s (warpSize=%d, SMs=%d)\n",
                prop.name, prop.warpSize, prop.multiProcessorCount);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u01(-1.0f, 1.0f);
    std::uniform_int_distribution<uint32_t> u32(0u, 0xFFFFFFFFu);

    // Build synthetic unit-variance Gaussian LUT (256 entries)
    std::vector<float> h_lut_f32(256);
    std::vector<uint16_t> h_lut_bf16(256);
    for (int i = 0; i < 256; ++i) {
        // Approximate normal quantile via rational approx or scaled erfcinv
        double p = (i + 0.5) / 256.0;
        // Acklam/Beasley-Springer or simple logit-scaled approximation for bench
        double t = std::sqrt(-2.0 * std::log(p < 0.5 ? p : 1.0 - p));
        double z = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) /
                       (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t);
        if (p < 0.5) z = -z;
        h_lut_f32[i] = static_cast<float>(z * 1.10);
        h_lut_bf16[i] = host_f32_to_bf16(h_lut_f32[i]);
    }

    // Layer-shared SU sign vectors
    std::vector<float> h_su_w1(L), h_su_w2(I);
    for (int i = 0; i < L; ++i) h_su_w1[i] = (rng() & 1) ? 1.0f : -1.0f;
    for (int i = 0; i < I; ++i) h_su_w2[i] = (rng() & 1) ? 1.0f : -1.0f;

    // Allocate QTIP expert pool (N_EXP experts)
    const auto qlay = QtipExpertLayout::make(I, L);
    std::vector<uint8_t> h_qtip_pool(N_EXP * qlay.total());
    for (int e = 0; e < N_EXP; ++e) {
        uint8_t* base = h_qtip_pool.data() + (size_t)e * qlay.total();
        uint32_t* w1 = reinterpret_cast<uint32_t*>(base);
        uint16_t* sv1 = reinterpret_cast<uint16_t*>(base + qlay.off_w1_sv());
        uint32_t* w2 = reinterpret_cast<uint32_t*>(base + qlay.off_w2_trellis());
        uint16_t* sv2 = reinterpret_cast<uint16_t*>(base + qlay.off_w2_sv());
        for (size_t i = 0; i < qlay.w1_trellis / 4; ++i) w1[i] = u32(rng);
        for (int i = 0; i < I; ++i) sv1[i] = host_f32_to_fp16(0.02f + 0.005f * u01(rng));
        for (size_t i = 0; i < qlay.w2_trellis / 4; ++i) w2[i] = u32(rng);
        for (int i = 0; i < L; ++i) sv2[i] = host_f32_to_fp16(0.02f + 0.005f * u01(rng));
    }

    // Allocate MXFP4 expert pool (N_EXP experts) for GPU & CPU baseline comparison
    struct {
        size_t w1_packed, w1_scale, w2_packed, w2_scale;
        size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
    } eb{
        (size_t)I * (L / 2), (size_t)I * (L / 32),
        (size_t)L * (I / 2), (size_t)L * (I / 32)
    };
    std::vector<uint8_t> h_mx_pool(N_EXP * eb.total());
    for (size_t i = 0; i < h_mx_pool.size(); ++i) h_mx_pool[i] = static_cast<uint8_t>(rng() & 0xFFu);
    for (int e = 0; e < N_EXP; ++e) {
        uint8_t* base = h_mx_pool.data() + (size_t)e * eb.total();
        std::memset(base + eb.w1_packed, 122, eb.w1_scale);
        std::memset(base + eb.w1_packed + eb.w1_scale + eb.w2_packed, 122, eb.w2_scale);
    }

    // Inputs for T=4
    constexpr int T_MAX = 4;
    std::vector<float> h_x_f32(T_MAX * L);
    std::vector<B> h_x_bf16(T_MAX * L);
    for (int i = 0; i < T_MAX * L; ++i) {
        h_x_f32[i] = 0.5f * u01(rng);
        uint16_t raw = host_f32_to_bf16(h_x_f32[i]);
        std::memcpy(&h_x_bf16[i], &raw, 2);
        h_x_f32[i] = host_bf16_round(h_x_f32[i]);
    }
    std::vector<int> h_ids(T_MAX * K_TOP);
    std::vector<float> h_wts(T_MAX * K_TOP);
    for (int t = 0; t < T_MAX; ++t) {
        for (int k = 0; k < K_TOP; ++k) {
            h_ids[t * K_TOP + k] = (t * 7 + k * 3) % N_EXP;
            h_wts[t * K_TOP + k] = 0.316f;
        }
    }

    // Device allocations
    uint8_t *d_qtip_pool = nullptr, *d_mx_pool = nullptr;
    float *d_su_w1 = nullptr, *d_su_w2 = nullptr, *d_wts = nullptr, *d_y = nullptr, *d_partial = nullptr;
    uint16_t *d_lut_bf16 = nullptr;
    B *d_x = nullptr, *d_lat_rot = nullptr, *d_inter = nullptr;
    int *d_ids = nullptr, *d_map = nullptr;
    sm86::mx::Tile *d_tiles = nullptr;

    std::vector<int> h_map(512);
    for (int e = 0; e < 512; ++e) h_map[e] = (e < N_EXP) ? e : -1;

    cudaMalloc(&d_qtip_pool, h_qtip_pool.size());
    cudaMalloc(&d_mx_pool, h_mx_pool.size());
    cudaMalloc(&d_su_w1, L * sizeof(float));
    cudaMalloc(&d_su_w2, I * sizeof(float));
    cudaMalloc(&d_lut_bf16, 256 * sizeof(uint16_t));
    cudaMalloc(&d_x, T_MAX * L * sizeof(B));
    cudaMalloc(&d_lat_rot, T_MAX * L * sizeof(B));
    cudaMalloc(&d_inter, T_MAX * K_TOP * I * sizeof(B));
    cudaMalloc(&d_partial, T_MAX * K_TOP * L * sizeof(float));
    cudaMalloc(&d_y, T_MAX * L * sizeof(float));
    cudaMalloc(&d_ids, T_MAX * K_TOP * sizeof(int));
    cudaMalloc(&d_map, 512 * sizeof(int));
    cudaMalloc(&d_wts, T_MAX * K_TOP * sizeof(float));
    cudaMalloc(&d_tiles, T_MAX * K_TOP * sizeof(sm86::mx::Tile));

    cudaMemcpy(d_qtip_pool, h_qtip_pool.data(), h_qtip_pool.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mx_pool, h_mx_pool.data(), h_mx_pool.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_su_w1, h_su_w1.data(), L * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_su_w2, h_su_w2.data(), I * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lut_bf16, h_lut_bf16.data(), 256 * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x_bf16.data(), T_MAX * L * sizeof(B), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids.data(), T_MAX * K_TOP * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_map, h_map.data(), 512 * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), T_MAX * K_TOP * sizeof(float), cudaMemcpyHostToDevice);

    sm86::qtip::QtipWork qwork{d_tiles, d_lat_rot, d_inter, d_partial};
    sm86::mx::Pool mx_pool{d_mx_pool, eb.total(), eb.w1_packed,
                           eb.w1_packed + eb.w1_scale,
                           eb.w1_packed + eb.w1_scale + eb.w2_packed};
    sm86::mx::Work mx_work{d_tiles, d_inter, d_partial};

    // ==== 1. CPU vs GPU Parity Test (T=1, 10 experts, L=14, both 1MAD_RDNA3 and HYB_Q8) ====
    std::printf("\n=== 1. CPU Reference vs GPU Parity (T=1, 10 experts, I=4096, L=768) ===\n");
    std::vector<float> lat_rot_cpu(L), h1_cpu(I), a_cpu(I), a_rot_cpu(I), y2_cpu(L);
    nc_qtip_had128_su_cpu(h_x_f32.data(), h_su_w1.data(), lat_rot_cpu.data(), L);

    bool parity_ok = true;
    for (int cb_id : {1, 3}) {
        const char* cb_name = (cb_id == 1) ? "1MAD_RDNA3" : "HYB_Q8";
        std::vector<float> y_ref(L, 0.0f), y_avx(L, 0.0f);
        for (int k = 0; k < K_TOP; ++k) {
            int e = h_ids[k];
            const uint8_t* base = h_qtip_pool.data() + (size_t)e * qlay.total();
            const uint32_t* w1 = reinterpret_cast<const uint32_t*>(base);
            const uint16_t* sv1 = reinterpret_cast<const uint16_t*>(base + qlay.off_w1_sv());
            const uint32_t* w2 = reinterpret_cast<const uint32_t*>(base + qlay.off_w2_trellis());
            const uint16_t* sv2 = reinterpret_cast<const uint16_t*>(base + qlay.off_w2_sv());

            nc_qtip_gemv_scalar_ref(w1, sv1, lat_rot_cpu.data(), h1_cpu.data(), I, L, 14, cb_id, h_lut_f32.data());
            for (int i = 0; i < I; ++i) a_cpu[i] = host_clamped_relu2(h1_cpu[i], CLAMP);
            nc_qtip_had128_su_cpu(a_cpu.data(), h_su_w2.data(), a_rot_cpu.data(), I);
            nc_qtip_gemv_scalar_ref(w2, sv2, a_rot_cpu.data(), y2_cpu.data(), L, I, 14, cb_id, h_lut_f32.data());
            for (int i = 0; i < L; ++i) y_ref[i] += h_wts[k] * y2_cpu[i];

            if (cb_id == 3) {
                nc_qtip_gemv_avx2_4r(w1, sv1, lat_rot_cpu.data(), h1_cpu.data(), I, L, 14, h_lut_f32.data());
                for (int i = 0; i < I; ++i) a_cpu[i] = host_clamped_relu2(h1_cpu[i], CLAMP);
                nc_qtip_had128_su_cpu(a_cpu.data(), h_su_w2.data(), a_rot_cpu.data(), I);
                nc_qtip_gemv_avx2_4r(w2, sv2, a_rot_cpu.data(), y2_cpu.data(), L, I, 14, h_lut_f32.data());
                for (int i = 0; i < L; ++i) y_avx[i] += h_wts[k] * y2_cpu[i];
            }
        }

        sm86::qtip::QtipPool qpool{d_qtip_pool, qlay.total(), qlay.off_w1_sv(),
                                   qlay.off_w2_trellis(), qlay.off_w2_sv(), nullptr,
                                   d_su_w1, d_su_w2, d_lut_bf16, 14, cb_id};
        sm86::qtip::split_hot_qtip(d_x, qpool, d_ids, d_wts, qwork, d_y, 1, I, nullptr, nullptr, CLAMP);
        cudaDeviceSynchronize();
        std::vector<float> y_gpu(L);
        cudaMemcpy(y_gpu.data(), d_y, L * sizeof(float), cudaMemcpyDeviceToHost);

        double cg, rg;
        cosine_and_rel(y_ref.data(), y_gpu.data(), L, cg, rg);
        std::printf("  GPU vs CPU-ref (%-10s): cos=%.6f, rel_err=%.2e %s\n",
                    cb_name, cg, rg, (cg >= 0.9999 && rg <= 1e-2) ? "[PASS]" : "[CHECK]");
        if (cg < 0.9999) parity_ok = false;

        if (cb_id == 3) {
            double ca, ra;
            cosine_and_rel(y_ref.data(), y_avx.data(), L, ca, ra);
            std::printf("  AVX2 vs CPU-ref (%-9s): cos=%.6f, rel_err=%.2e %s\n",
                        cb_name, ca, ra, (ca >= 0.999999) ? "[PASS]" : "[CHECK]");
            if (ca < 0.99999) parity_ok = false;
        }
    }

    // ==== 2. GPU RDNA3 Microbenchmark (T=1 and T=4, 10 experts, MXFP4 vs 1MAD_RDNA3 vs HYB_Q8) ====
    std::printf("\n=== 2. GPU RDNA3 Microbenchmark (10 experts/tok, I=4096, L=768) ===\n");
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    constexpr int WARMUP = 20;
    constexpr int ITERS  = 200;

    auto bench_gpu = [&](const char* label, auto fn) -> double {
        for (int i = 0; i < WARMUP; ++i) fn();
        cudaDeviceSynchronize();
        cudaEventRecord(ev0, nullptr);
        for (int i = 0; i < ITERS; ++i) fn();
        cudaEventRecord(ev1, nullptr);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        double us = (double)ms * 1000.0 / ITERS;
        return us;
    };

    double had1_us = bench_gpu("had128_w1", [&]() {
        sm86::qtip::k_had128_su_bf16<<<1 * (L / 128), 32, 0, nullptr>>>(d_x, d_su_w1, d_lat_rot, L);
    });
    double had2_us = bench_gpu("had128_w2_10exp", [&]() {
        sm86::qtip::k_had128_su_bf16<<<10 * (I / 128), 32, 0, nullptr>>>(d_inter, d_su_w2, d_inter, I);
    });
    std::printf("  had128 overhead (T=1): w1(1x768)=%.2f us | w2(10x4096)=%.2f us | total=%.2f us\n",
                had1_us, had2_us, had1_us + had2_us);

    for (int T : {1, 4}) {
        double us_mx = bench_gpu("MXFP4", [&]() {
            sm86::mx::split_hot(d_x, mx_pool, d_ids, d_wts, mx_work, d_y, T, I, nullptr, d_map, CLAMP);
        });
        sm86::qtip::QtipPool q1{d_qtip_pool, qlay.total(), qlay.off_w1_sv(),
                                qlay.off_w2_trellis(), qlay.off_w2_sv(), nullptr,
                                d_su_w1, d_su_w2, d_lut_bf16, 14, 1};
        double us_1mad = bench_gpu("1MAD_RDNA3", [&]() {
            sm86::qtip::split_hot_qtip(d_x, q1, d_ids, d_wts, qwork, d_y, T, I, nullptr, d_map, CLAMP);
        });
        sm86::qtip::QtipPool q3{d_qtip_pool, qlay.total(), qlay.off_w1_sv(),
                                qlay.off_w2_trellis(), qlay.off_w2_sv(), nullptr,
                                d_su_w1, d_su_w2, d_lut_bf16, 14, 3};
        double us_hyb = bench_gpu("HYB_Q8", [&]() {
            sm86::qtip::split_hot_qtip(d_x, q3, d_ids, d_wts, qwork, d_y, T, I, nullptr, d_map, CLAMP);
        });
        sm86::qtip::QtipPool q4{d_qtip_pool, qlay.total(), qlay.off_w1_sv(),
                                qlay.off_w2_trellis(), qlay.off_w2_sv(), nullptr,
                                d_su_w1, d_su_w2, d_lut_bf16, 14, 4};
        double us_u24 = bench_gpu("HYB_Q8_U24", [&]() {
            sm86::qtip::split_hot_qtip(d_x, q4, d_ids, d_wts, qwork, d_y, T, I, nullptr, d_map, CLAMP);
        });
        double bw_mx   = (10.0 * T * (double)eb.total()) / (us_mx * 1e3);
        double bw_1mad = (10.0 * T * (double)qlay.total()) / (us_1mad * 1e3);
        double bw_hyb  = (10.0 * T * (double)qlay.total()) / (us_hyb * 1e3);
        double bw_u24  = (10.0 * T * (double)qlay.total()) / (us_u24 * 1e3);
        std::printf("  T=%d | MXFP4: %6.2f us (%5.1f GB/s) | 1MAD: %6.2f us (%.2fx) | HYB_Q8: %6.2f us (%.2fx, %5.1f GB/s) | HYB_U24: %6.2f us (%.2fx, %5.1f GB/s)\n",
                    T, us_mx, bw_mx, us_1mad, us_1mad / us_mx, us_hyb, us_hyb / us_mx, bw_hyb, us_u24, us_u24 / us_mx, bw_u24);
    }

    // ==== 3. CPU Ryzen 5 5500 (6 threads) Cold Expert Benchmark: MXFP4 vs QTIP HYB_Q8 AVX2 ====
    std::printf("\n=== 3. CPU Cold-Expert Benchmark (6 threads, 10 cold experts/call, I=4096, L=768) ===\n");
    constexpr int CPU_THREADS = 6;
    constexpr int CPU_ITERS = 30;

    // MXFP4 baseline via existing CpuMxfp4Pool (q8=true, AVX2 dot_cpu_q8_4rows)
    CpuMxfp4Pool pool_mx(CPU_THREADS, true, true);
    std::vector<CpuExpertGroup> groups(K_TOP);
    for (int k = 0; k < K_TOP; ++k) {
        int e = h_ids[k];
        const uint8_t* base = h_mx_pool.data() + (size_t)e * eb.total();
        groups[k].fmt = ExpertFmt::MXFP4;
        groups[k].w1_packed = base;
        groups[k].w1_scale  = base + eb.w1_packed;
        groups[k].w2_packed = base + eb.w1_packed + eb.w1_scale;
        groups[k].w2_scale  = base + eb.w1_packed + eb.w1_scale + eb.w2_packed;
        groups[k].count = 1;
        groups[k].token_idx[0] = 0;
        groups[k].weight[0] = h_wts[k];
    }
    std::vector<float> cpu_out(L, 0.0f);
    for (int i = 0; i < 3; ++i)
        pool_mx.run_groups(groups.data(), K_TOP, h_x_f32.data(), cpu_out.data(), 1, L, I, CLAMP);
    auto tc0 = std::chrono::steady_clock::now();
    for (int i = 0; i < CPU_ITERS; ++i)
        pool_mx.run_groups(groups.data(), K_TOP, h_x_f32.data(), cpu_out.data(), 1, L, I, CLAMP);
    auto tc1 = std::chrono::steady_clock::now();
    double cpu_mx_us = std::chrono::duration<double, std::micro>(tc1 - tc0).count() / CPU_ITERS;

    // QTIP HYB_Q8 AVX2 parallel across 6 threads (same 10 cold experts)
    auto run_cpu_qtip = [&]() {
        std::vector<float> x_rot(L);
        nc_qtip_had128_su_cpu(h_x_f32.data(), h_su_w1.data(), x_rot.data(), L);
        std::vector<std::thread> ths;
        std::vector<float> tls(CPU_THREADS * L, 0.0f);
        for (int tid = 0; tid < CPU_THREADS; ++tid) {
            ths.emplace_back([&, tid]() {
                std::vector<float> h1(I), a(I), a_rot(I), y2(L);
                for (int k = tid; k < K_TOP; k += CPU_THREADS) {
                    int e = h_ids[k];
                    const uint8_t* base = h_qtip_pool.data() + (size_t)e * qlay.total();
                    const uint32_t* w1 = reinterpret_cast<const uint32_t*>(base);
                    const uint16_t* sv1 = reinterpret_cast<const uint16_t*>(base + qlay.off_w1_sv());
                    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(base + qlay.off_w2_trellis());
                    const uint16_t* sv2 = reinterpret_cast<const uint16_t*>(base + qlay.off_w2_sv());
                    nc_qtip_gemv_avx2_4r(w1, sv1, x_rot.data(), h1.data(), I, L, 14, h_lut_f32.data());
                    for (int i = 0; i < I; ++i) a[i] = host_clamped_relu2(h1[i], CLAMP);
                    nc_qtip_had128_su_cpu(a.data(), h_su_w2.data(), a_rot.data(), I);
                    nc_qtip_gemv_avx2_4r(w2, sv2, a_rot.data(), y2.data(), L, I, 14, h_lut_f32.data());
                    for (int i = 0; i < L; ++i) tls[tid * L + i] += h_wts[k] * y2[i];
                }
            });
        }
        for (auto& th : ths) th.join();
    };
    for (int i = 0; i < 3; ++i) run_cpu_qtip();
    auto tq0 = std::chrono::steady_clock::now();
    for (int i = 0; i < CPU_ITERS; ++i) run_cpu_qtip();
    auto tq1 = std::chrono::steady_clock::now();
    double cpu_qtip_us = std::chrono::duration<double, std::micro>(tq1 - tq0).count() / CPU_ITERS;

    double cpu_ratio = cpu_qtip_us / cpu_mx_us;
    std::printf("  CPU MXFP4 (dot_q8_4r): %7.1f us/10exp (%.1f us/exp, %.2f GB/s)\n",
                cpu_mx_us, cpu_mx_us / K_TOP, (K_TOP * (double)eb.total()) / (cpu_mx_us * 1e3));
    std::printf("  CPU QTIP3 (AVX2 HYB) : %7.1f us/10exp (%.1f us/exp, %.2f GB/s) | ratio = %.2fx\n",
                cpu_qtip_us, cpu_qtip_us / K_TOP, (K_TOP * (double)qlay.total()) / (cpu_qtip_us * 1e3), cpu_ratio);
    std::printf("  CPU Decision         : %s\n",
                (cpu_ratio <= 0.85) ? "GO All-QTIP3 (CPU <= 0.85x)" :
                (cpu_ratio <= 1.00) ? "BORDERLINE (0.85x..1.00x)" :
                                      "PIVOT TO HYBRID (VRAM=QTIP3 / RAM=MXFP4, CPU > 1.0x)");

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_qtip_pool); cudaFree(d_mx_pool);
    cudaFree(d_su_w1); cudaFree(d_su_w2); cudaFree(d_lut_bf16);
    cudaFree(d_x); cudaFree(d_lat_rot); cudaFree(d_inter); cudaFree(d_partial);
    cudaFree(d_y); cudaFree(d_ids); cudaFree(d_map); cudaFree(d_wts); cudaFree(d_tiles);
    return parity_ok ? 0 : 1;
}
