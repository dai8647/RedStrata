// engine/src/nemochonk/nc_kernel_tests.cu - GPU unit-test harnesses (linked only into nc_unit_test).
#include "nc_kernels.cuh"
#include "nc_cpu_mxfp4.hpp"
#include "nc_qtip_loader.hpp"
#include "nc_dense_lowbit_sm86.cuh"
#include "nc_hip_wmma_gemm.cuh"
#include "nc_hip_wmma_moe.cuh"
#include "nc_qtip_sm86.cuh"
#include "nc_hip_gdp_fused.cuh"
#include "nc_gdp_prefill_hip.cuh"
#include "nc_gdp_wy_sm86.cuh"
#include "nc_hip_dsa_opt.cuh"
#include "nc_lsa_indexserve.cuh"
#include "nc_turboquant_sm86.cuh"
#include "nc_mxfp4_decode_sm86.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::nemochonk {

bool nc_test_hip_q6_b32_wmma_parity(double& out_cos, double& out_max_abs) {
    out_cos = 1.0;
    out_max_abs = 0.0;
#if !defined(__HIP_PLATFORM_AMD__)
    return true;
#else
    {
        int dev = 0; cudaDeviceProp p{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess ||
            std::strncmp(p.gcnArchName, "gfx11", 5) != 0) return true;
    }
    struct Shape { int M, N, K; float relu; };
    const Shape shapes[] = {
        {13, 256, 384, 0.0f},     // 16x64 tile, non-mult-16 M
        {48, 512, 768, 16.0f},    // 64x64 tile + fused clamped ReLU^2
        {256, 768, 768, 0.0f},    // 128x128 tile (prefill subchunk)
    };
    cublasHandle_t handle = nullptr;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return false;
    double worst_cos = 1.0, worst_abs = 0.0;
    bool all_ok = true;

    for (const auto& s : shapes) {
        const size_t n_w = (size_t)s.N * s.K;
        const size_t n_x = (size_t)s.M * s.K;
        const size_t n_y = (size_t)s.M * s.N;
        std::vector<uint16_t> hx(n_x), hw(n_w);
        uint32_t seed = 0x12345678u ^ (uint32_t)(s.M * 997 + s.N * 31 + s.K);
        auto next_f = [&]() {
            seed = seed * 1664525u + 1013904223u;
            return ((float)(int32_t)(seed >> 8) / 8388608.0f - 1.0f) * 0.25f;
        };
        auto f2bf = [](float f) -> uint16_t {
            uint32_t u; std::memcpy(&u, &f, 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            return (uint16_t)(u >> 16);
        };
        auto bf2f = [](uint16_t b) -> float {
            uint32_t u = (uint32_t)b << 16;
            float f; std::memcpy(&f, &u, 4);
            return f;
        };
        for (size_t i = 0; i < n_x; ++i) hx[i] = f2bf(next_f());
        for (size_t i = 0; i < n_w; ++i) hw[i] = f2bf(next_f());

        __nv_bfloat16 *dx = nullptr, *dw_bf = nullptr, *dscratch = nullptr, *dy_ref = nullptr, *dy_wmma = nullptr;
        void* dpayload = nullptr;
        __half* dscales = nullptr;
        const size_t payload_bytes = (n_w / 32) * 24; // 16B lo + 8B hi
        const size_t scale_bytes   = (n_w / 32) * sizeof(__half);
        (void)cudaMalloc(&dx, n_x * 2);
        (void)cudaMalloc(&dw_bf, n_w * 2);
        (void)cudaMalloc(&dscratch, n_w * 2);
        (void)cudaMalloc(&dy_ref, n_y * 2);
        (void)cudaMalloc(&dy_wmma, n_y * 2);
        (void)cudaMalloc(&dpayload, payload_bytes);
        (void)cudaMalloc(&dscales, scale_bytes);

        (void)cudaMemcpy(dx, hx.data(), n_x * 2, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dw_bf, hw.data(), n_w * 2, cudaMemcpyHostToDevice);

        auto q6 = sm86::Q6_B32::from(dpayload, dscales, n_w);
        sm86::nc_dense_pack_sm86<6>(dw_bf, q6, (int)n_w, 0);

        // Reference: expand Q6 -> BF16 + rocBLAS (+ optional relu^2)
        sm86::nc_dense_expand_sm86<6>(q6, dscratch, (int)n_w, 0);
        nc_bf16_linear(handle, dx, dscratch, dy_ref, s.M, s.N, s.K, 0, nullptr);
        if (s.relu > 0.f) nc_clamped_relu2_inplace(dy_ref, (int64_t)n_y, s.relu, 0);

        // Phase 6A-1: Direct Wave32 INT8 WMMA Q6_B32
        bool ran = hip_q6_wmma::launch_q6_wmma_gemm(dx, q6, dy_wmma, s.M, s.N, s.K, s.relu, dscratch, 0, true);
        (void)cudaDeviceSynchronize();

        std::vector<uint16_t> h_ref(n_y), h_got(n_y);
        (void)cudaMemcpy(h_ref.data(), dy_ref, n_y * 2, cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(h_got.data(), dy_wmma, n_y * 2, cudaMemcpyDeviceToHost);

        double dot = 0.0, nr = 0.0, ng = 0.0, mabs = 0.0;
        for (size_t i = 0; i < n_y; ++i) {
            double r = bf2f(h_ref[i]), g = bf2f(h_got[i]);
            dot += r * g; nr += r * r; ng += g * g;
            mabs = std::max(mabs, std::abs(r - g));
        }
        double cos_v = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
        worst_cos = std::min(worst_cos, cos_v);
        worst_abs = std::max(worst_abs, mabs);
        if (!ran || cos_v < 0.999) all_ok = false;

        (void)cudaFree(dx); (void)cudaFree(dw_bf); (void)cudaFree(dscratch);
        (void)cudaFree(dy_ref); (void)cudaFree(dy_wmma);
        (void)cudaFree(dpayload); (void)cudaFree(dscales);
    }
    cublasDestroy(handle);
    out_cos = worst_cos;
    out_max_abs = worst_abs;
    return all_ok;
#endif
}

bool nc_test_hip_gdp_prefill_and_zero_hist(double& out_prefill_max_abs, double& out_verify_max_abs, double& out_commit_max_abs) {
    out_prefill_max_abs = 0.0;
    out_verify_max_abs = 0.0;
    out_commit_max_abs = 0.0;
#if !defined(__HIP_PLATFORM_AMD__)
    return true;
#else
    const int H = 24, Dk = 128, Dv = 64, U = 3;
    const int dq = H * Dk, dk = H * Dk * U, dv = H * Dv * U, dg = H * Dv, dd = H, db = H * U;
    const int FUSED = hip_gdp_prefill::FUSED_STRIDE;
    const int T_pre = 32;
    const int T_ver = 4;
    const int N_com = 2;
    const float dlb = -8.0f, eps = 1e-6f;

    auto f2bf = [](float f) -> uint16_t {
        uint32_t u; std::memcpy(&u, &f, 4);
        return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf2f = [](uint16_t b) -> float {
        uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f;
    };
    uint32_t seed = 0x6B123456u;
    auto rnd = [&](float s) {
        seed = seed * 1664525u + 1013904223u;
        return ((float)(int32_t)(seed >> 8) / 8388608.0f - 1.0f) * s;
    };

    const size_t ssm_elems = (size_t)H * Dv * Dk;
    std::vector<uint16_t> h_fused((size_t)T_pre * FUSED), h_qw(dq * 4), h_kw(dk * 4), h_vw(dv * 4), h_onw(dg);
    std::vector<float> h_A(H), h_dt(H), h_ssm0(ssm_elems);
    std::vector<uint16_t> h_qc0(dq * 3), h_kc0(dk * 3), h_vc0(dv * 3);
    for (auto& v : h_fused) v = f2bf(rnd(0.25f));
    for (auto& v : h_qw)    v = f2bf(rnd(0.2f));
    for (auto& v : h_kw)    v = f2bf(rnd(0.2f));
    for (auto& v : h_vw)    v = f2bf(rnd(0.2f));
    for (auto& v : h_onw)   v = f2bf(0.5f + rnd(0.2f));
    for (auto& v : h_A)     v = -1.0f + rnd(0.5f);
    for (auto& v : h_dt)    v = rnd(0.5f);
    for (auto& v : h_ssm0)  v = rnd(0.1f);
    for (auto& v : h_qc0)   v = f2bf(rnd(0.2f));
    for (auto& v : h_kc0)   v = f2bf(rnd(0.2f));
    for (auto& v : h_vc0)   v = f2bf(rnd(0.2f));

    __nv_bfloat16 *d_fused=nullptr, *d_qw=nullptr, *d_kw=nullptr, *d_vw=nullptr, *d_onw=nullptr;
    __nv_bfloat16 *d_q=nullptr, *d_k=nullptr, *d_v=nullptr, *d_g=nullptr, *d_d=nullptr, *d_b=nullptr;
    __nv_bfloat16 *d_qc=nullptr, *d_kc=nullptr, *d_vc=nullptr;
    __nv_bfloat16 *d_qs_ref=nullptr, *d_ks_ref=nullptr, *d_vs_ref=nullptr;
    __nv_bfloat16 *d_qs_new=nullptr, *d_ks_new=nullptr, *d_vs_new=nullptr;
    __nv_bfloat16 *d_o_ref=nullptr, *d_on_ref=nullptr, *d_o_new=nullptr, *d_on_new=nullptr, *d_halo=nullptr;
    float *d_A=nullptr, *d_dt=nullptr, *d_ssm_ref=nullptr, *d_ssm_new=nullptr;

    auto alloc_bf = [](__nv_bfloat16*& p, size_t n) { (void)cudaMalloc(&p, n * 2); };
    auto alloc_f  = [](float*& p, size_t n) { (void)cudaMalloc(&p, n * 4); };
    alloc_bf(d_fused, (size_t)T_pre * FUSED);
    alloc_bf(d_qw, dq * 4); alloc_bf(d_kw, dk * 4); alloc_bf(d_vw, dv * 4); alloc_bf(d_onw, dg);
    alloc_bf(d_q, (size_t)T_pre * dq); alloc_bf(d_k, (size_t)T_pre * dk); alloc_bf(d_v, (size_t)T_pre * dv);
    alloc_bf(d_g, (size_t)T_pre * dg); alloc_bf(d_d, (size_t)T_pre * dd); alloc_bf(d_b, (size_t)T_pre * db);
    alloc_bf(d_qc, (size_t)T_pre * dq); alloc_bf(d_kc, (size_t)T_pre * dk); alloc_bf(d_vc, (size_t)T_pre * dv);
    alloc_bf(d_qs_ref, dq * 3); alloc_bf(d_ks_ref, dk * 3); alloc_bf(d_vs_ref, dv * 3);
    alloc_bf(d_qs_new, dq * 3); alloc_bf(d_ks_new, dk * 3); alloc_bf(d_vs_new, dv * 3);
    alloc_bf(d_o_ref, (size_t)T_pre * dg); alloc_bf(d_on_ref, (size_t)T_pre * dg);
    alloc_bf(d_o_new, (size_t)T_pre * dg); alloc_bf(d_on_new, (size_t)T_pre * dg);
    alloc_bf(d_halo, (size_t)3 * hip_gdp_prefill::QKV_C * 2);
    alloc_f(d_A, H); alloc_f(d_dt, H); alloc_f(d_ssm_ref, ssm_elems); alloc_f(d_ssm_new, ssm_elems);

    (void)cudaMemcpy(d_qw, h_qw.data(), dq * 8, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_kw, h_kw.data(), dk * 8, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_vw, h_vw.data(), dv * 8, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_onw, h_onw.data(), dg * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_A, h_A.data(), H * 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_dt, h_dt.data(), H * 4, cudaMemcpyHostToDevice);

    // 1) Test launch_gdp_prefill_prompt (T=32) vs reference split6 + conv + recurrence + onorm
    (void)cudaMemcpy(d_fused, h_fused.data(), h_fused.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_qs_ref, h_qc0.data(), dq * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ks_ref, h_kc0.data(), dk * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_vs_ref, h_vc0.data(), dv * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ssm_ref, h_ssm0.data(), ssm_elems * 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_qs_new, h_qc0.data(), dq * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ks_new, h_kc0.data(), dk * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_vs_new, h_vc0.data(), dv * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ssm_new, h_ssm0.data(), ssm_elems * 4, cudaMemcpyHostToDevice);

    nc_split_6_bf16(d_fused, d_q, dq, d_k, dk, d_v, dv, d_g, dg, d_d, dd, d_b, db, T_pre, 0);
    nc_gdp_conv1d_silu(d_q, d_qc, d_qs_ref, d_qw, T_pre, dq, 0, nullptr);
    nc_gdp_conv1d_silu(d_k, d_kc, d_ks_ref, d_kw, T_pre, dk, 0, nullptr);
    nc_gdp_conv1d_silu(d_v, d_vc, d_vs_ref, d_vw, T_pre, dv, 0, nullptr);
    nc_gdp_recurrence(d_qc, d_kc, d_vc, d_d, d_b, d_A, d_dt, d_ssm_ref, d_o_ref, T_pre, H, Dk, Dv, U, dlb, 0, nullptr, {});
    nc_gdp_o_norm_gated(d_o_ref, d_g, d_onw, d_on_ref, T_pre, H, Dv, eps, 0);

    hip_gdp_prefill::launch_gdp_prefill_prompt(
        d_fused, d_qw, d_kw, d_vw, d_A, d_dt, d_onw,
        d_qs_new, d_ks_new, d_vs_new, d_ssm_new,
        d_o_new, d_on_new, d_halo, T_pre, H, dlb, eps, 0);
    (void)cudaDeviceSynchronize();

    std::vector<uint16_t> h_ref((size_t)T_pre * dg), h_new((size_t)T_pre * dg);
    (void)cudaMemcpy(h_ref.data(), d_on_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_new.data(), d_on_new, h_new.size() * 2, cudaMemcpyDeviceToHost);
    double pre_max = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) pre_max = std::max(pre_max, std::abs((double)bf2f(h_ref[i]) - bf2f(h_new[i])));
    std::vector<float> s_ref(ssm_elems), s_new(ssm_elems);
    (void)cudaMemcpy(s_ref.data(), d_ssm_ref, ssm_elems * 4, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(s_new.data(), d_ssm_new, ssm_elems * 4, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < ssm_elems; ++i) pre_max = std::max(pre_max, std::abs((double)s_ref[i] - s_new[i]));
    out_prefill_max_abs = pre_max;

    // 2) Test launch_gdp_verify_ro (T=4) + launch_gdp_commit (n_commit=2)
    (void)cudaMemcpy(d_fused, h_fused.data(), (size_t)T_ver * FUSED * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_qs_ref, h_qc0.data(), dq * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ks_ref, h_kc0.data(), dk * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_vs_ref, h_vc0.data(), dv * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ssm_ref, h_ssm0.data(), ssm_elems * 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_qs_new, h_qc0.data(), dq * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ks_new, h_kc0.data(), dk * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_vs_new, h_vc0.data(), dv * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ssm_new, h_ssm0.data(), ssm_elems * 4, cudaMemcpyHostToDevice);

    nc_split_6_bf16(d_fused, d_q, dq, d_k, dk, d_v, dv, d_g, dg, d_d, dd, d_b, db, T_ver, 0);
    nc_gdp_conv1d_silu(d_q, d_qc, d_qs_ref, d_qw, T_ver, dq, 0, nullptr);
    nc_gdp_conv1d_silu(d_k, d_kc, d_ks_ref, d_kw, T_ver, dk, 0, nullptr);
    nc_gdp_conv1d_silu(d_v, d_vc, d_vs_ref, d_vw, T_ver, dv, 0, nullptr);
    nc_gdp_recurrence(d_qc, d_kc, d_vc, d_d, d_b, d_A, d_dt, d_ssm_ref, d_o_ref, T_ver, H, Dk, Dv, U, dlb, 0, nullptr, {});
    nc_gdp_o_norm_gated(d_o_ref, d_g, d_onw, d_on_ref, T_ver, H, Dv, eps, 0);

    hip_gdp_prefill::GdpCommitDesc desc{d_fused, d_qw, d_kw, d_vw, d_A, d_dt, d_qs_new, d_ks_new, d_vs_new, d_ssm_new};
    hip_gdp_prefill::launch_gdp_verify_ro(desc, d_onw, d_o_new, d_on_new, T_ver, H, dlb, eps, 0);
    (void)cudaDeviceSynchronize();

    h_ref.resize((size_t)T_ver * dg); h_new.resize((size_t)T_ver * dg);
    (void)cudaMemcpy(h_ref.data(), d_on_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(h_new.data(), d_on_new, h_new.size() * 2, cudaMemcpyDeviceToHost);
    double ver_max = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) ver_max = std::max(ver_max, std::abs((double)bf2f(h_ref[i]) - bf2f(h_new[i])));
    // Confirm verify_ro left d_ssm_new completely untouched
    (void)cudaMemcpy(s_new.data(), d_ssm_new, ssm_elems * 4, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < ssm_elems; ++i) ver_max = std::max(ver_max, std::abs((double)h_ssm0[i] - s_new[i]));
    out_verify_max_abs = ver_max;

    // Now test commit (N_com=2) vs reference 2-token advance from h_ssm0
    (void)cudaMemcpy(d_qs_ref, h_qc0.data(), dq * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ks_ref, h_kc0.data(), dk * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_vs_ref, h_vc0.data(), dv * 6, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ssm_ref, h_ssm0.data(), ssm_elems * 4, cudaMemcpyHostToDevice);
    nc_gdp_conv1d_silu(d_q, d_qc, d_qs_ref, d_qw, N_com, dq, 0, nullptr);
    nc_gdp_conv1d_silu(d_k, d_kc, d_ks_ref, d_kw, N_com, dk, 0, nullptr);
    nc_gdp_conv1d_silu(d_v, d_vc, d_vs_ref, d_vw, N_com, dv, 0, nullptr);
    nc_gdp_recurrence(d_qc, d_kc, d_vc, d_d, d_b, d_A, d_dt, d_ssm_ref, d_o_ref, N_com, H, Dk, Dv, U, dlb, 0, nullptr, {});

    hip_gdp_prefill::GdpCommitDesc* d_descs = nullptr;
    (void)cudaMalloc(&d_descs, sizeof(hip_gdp_prefill::GdpCommitDesc));
    (void)cudaMemcpy(d_descs, &desc, sizeof(desc), cudaMemcpyHostToDevice);
    hip_gdp_prefill::launch_gdp_commit(d_descs, 1, N_com, H, dlb, 0);
    (void)cudaDeviceSynchronize();

    (void)cudaMemcpy(s_ref.data(), d_ssm_ref, ssm_elems * 4, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(s_new.data(), d_ssm_new, ssm_elems * 4, cudaMemcpyDeviceToHost);
    double com_max = 0.0;
    for (size_t i = 0; i < ssm_elems; ++i) com_max = std::max(com_max, std::abs((double)s_ref[i] - s_new[i]));
    out_commit_max_abs = com_max;

    (void)cudaFree(d_descs);
    (void)cudaFree(d_fused); (void)cudaFree(d_qw); (void)cudaFree(d_kw); (void)cudaFree(d_vw); (void)cudaFree(d_onw);
    (void)cudaFree(d_q); (void)cudaFree(d_k); (void)cudaFree(d_v); (void)cudaFree(d_g); (void)cudaFree(d_d); (void)cudaFree(d_b);
    (void)cudaFree(d_qc); (void)cudaFree(d_kc); (void)cudaFree(d_vc);
    (void)cudaFree(d_qs_ref); (void)cudaFree(d_ks_ref); (void)cudaFree(d_vs_ref);
    (void)cudaFree(d_qs_new); (void)cudaFree(d_ks_new); (void)cudaFree(d_vs_new);
    (void)cudaFree(d_o_ref); (void)cudaFree(d_on_ref); (void)cudaFree(d_o_new); (void)cudaFree(d_on_new); (void)cudaFree(d_halo);
    (void)cudaFree(d_A); (void)cudaFree(d_dt); (void)cudaFree(d_ssm_ref); (void)cudaFree(d_ssm_new);

    return (pre_max < 5e-2) && (ver_max < 5e-2) && (com_max < 1e-2);
#endif
}

bool nc_test_hip_v0244_dsa_and_gdp_wave(double& out_gdp_wave_abs, double& out_idx_wmma_abs,
                                        bool& out_topk_par_exact, double& out_mqa_dense_abs, double& out_mqa_sparse_abs) {
    out_gdp_wave_abs = 0.0; out_idx_wmma_abs = 0.0; out_topk_par_exact = true;
    out_mqa_dense_abs = 0.0; out_mqa_sparse_abs = 0.0;
#if !defined(__HIP_PLATFORM_AMD__)
    return true;
#else
    auto bf2f = [](uint16_t b) -> float { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; };
    auto f2bf = [](float f) -> uint16_t {
        uint32_t u; std::memcpy(&u, &f, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return (uint16_t)(u >> 16);
    };
    uint32_t st = 244244244u;
    auto rnd = [&](float s) -> float {
        st = st * 1664525u + 1013904223u;
        return ((float)(st >> 8) * (1.0f / 8388608.0f) - 1.0f) * s;
    };

    // 1. k_gdp_scan_wave vs reference split6 + conv + recurrence + onorm (T=32)
    {
        constexpr int H = 24, Dk = 128, Dv = 64, U = 3, T_pre = 32;
        constexpr int dq = H * Dk, dk = H * U * Dk, dv = H * U * Dv, dg = H * Dv, dd = H, db = H * U;
        constexpr int FUSED = hip_gdp_prefill::FUSED_STRIDE;
        constexpr float dlb = -8.0f, eps = 1e-5f;
        const size_t ssm_elems = (size_t)H * Dv * Dk;

        std::vector<uint16_t> h_fused((size_t)T_pre * FUSED), h_qw(dq * 4), h_kw(dk * 4), h_vw(dv * 4), h_onw(dg);
        std::vector<uint16_t> h_qc0(dq * 3), h_kc0(dk * 3), h_vc0(dv * 3);
        std::vector<float> h_A(H), h_dt(H), h_ssm0(ssm_elems);
        for (auto& v : h_fused) v = f2bf(rnd(0.4f));
        for (auto& v : h_qw) v = f2bf(rnd(0.3f));
        for (auto& v : h_kw) v = f2bf(rnd(0.3f));
        for (auto& v : h_vw) v = f2bf(rnd(0.3f));
        for (auto& v : h_onw) v = f2bf(1.0f + rnd(0.2f));
        for (auto& v : h_A) v = rnd(1.0f) - 1.5f;
        for (auto& v : h_dt) v = rnd(0.5f);
        for (auto& v : h_ssm0) v = rnd(0.1f);
        for (auto& v : h_qc0) v = f2bf(rnd(0.2f));
        for (auto& v : h_kc0) v = f2bf(rnd(0.2f));
        for (auto& v : h_vc0) v = f2bf(rnd(0.2f));

        __nv_bfloat16 *d_fused=nullptr, *d_qw=nullptr, *d_kw=nullptr, *d_vw=nullptr, *d_onw=nullptr;
        __nv_bfloat16 *d_q=nullptr, *d_k=nullptr, *d_v=nullptr, *d_g=nullptr, *d_d=nullptr, *d_b=nullptr;
        __nv_bfloat16 *d_qc=nullptr, *d_kc=nullptr, *d_vc=nullptr;
        __nv_bfloat16 *d_qs_ref=nullptr, *d_ks_ref=nullptr, *d_vs_ref=nullptr;
        __nv_bfloat16 *d_qs_new=nullptr, *d_ks_new=nullptr, *d_vs_new=nullptr;
        __nv_bfloat16 *d_o_ref=nullptr, *d_on_ref=nullptr, *d_o_new=nullptr, *d_on_new=nullptr, *d_halo=nullptr;
        float *d_A=nullptr, *d_dt=nullptr, *d_ssm_ref=nullptr, *d_ssm_new=nullptr;
        auto ab = [](__nv_bfloat16*& p, size_t n) { (void)cudaMalloc(&p, n * 2); };
        auto af = [](float*& p, size_t n) { (void)cudaMalloc(&p, n * 4); };
        ab(d_fused, (size_t)T_pre * FUSED); ab(d_qw, dq*4); ab(d_kw, dk*4); ab(d_vw, dv*4); ab(d_onw, dg);
        ab(d_q, (size_t)T_pre*dq); ab(d_k, (size_t)T_pre*dk); ab(d_v, (size_t)T_pre*dv);
        ab(d_g, (size_t)T_pre*dg); ab(d_d, (size_t)T_pre*dd); ab(d_b, (size_t)T_pre*db);
        ab(d_qc, (size_t)T_pre*dq); ab(d_kc, (size_t)T_pre*dk); ab(d_vc, (size_t)T_pre*dv);
        ab(d_qs_ref, dq*3); ab(d_ks_ref, dk*3); ab(d_vs_ref, dv*3);
        ab(d_qs_new, dq*3); ab(d_ks_new, dk*3); ab(d_vs_new, dv*3);
        ab(d_o_ref, (size_t)T_pre*dg); ab(d_on_ref, (size_t)T_pre*dg);
        ab(d_o_new, (size_t)T_pre*dg); ab(d_on_new, (size_t)T_pre*dg);
        ab(d_halo, (size_t)3 * hip_gdp_prefill::QKV_C * 2);
        af(d_A, H); af(d_dt, H); af(d_ssm_ref, ssm_elems); af(d_ssm_new, ssm_elems);

        (void)cudaMemcpy(d_fused, h_fused.data(), h_fused.size()*2, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_qw, h_qw.data(), dq*8, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_kw, h_kw.data(), dk*8, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_vw, h_vw.data(), dv*8, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_onw, h_onw.data(), dg*2, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_A, h_A.data(), H*4, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_dt, h_dt.data(), H*4, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_qs_ref, h_qc0.data(), dq*6, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_ks_ref, h_kc0.data(), dk*6, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_vs_ref, h_vc0.data(), dv*6, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_ssm_ref, h_ssm0.data(), ssm_elems*4, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_qs_new, h_qc0.data(), dq*6, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_ks_new, h_kc0.data(), dk*6, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_vs_new, h_vc0.data(), dv*6, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(d_ssm_new, h_ssm0.data(), ssm_elems*4, cudaMemcpyHostToDevice);

        nc_split_6_bf16(d_fused, d_q, dq, d_k, dk, d_v, dv, d_g, dg, d_d, dd, d_b, db, T_pre, 0);
        nc_gdp_conv1d_silu(d_q, d_qc, d_qs_ref, d_qw, T_pre, dq, 0, nullptr);
        nc_gdp_conv1d_silu(d_k, d_kc, d_ks_ref, d_kw, T_pre, dk, 0, nullptr);
        nc_gdp_conv1d_silu(d_v, d_vc, d_vs_ref, d_vw, T_pre, dv, 0, nullptr);
        nc_gdp_recurrence(d_qc, d_kc, d_vc, d_d, d_b, d_A, d_dt, d_ssm_ref, d_o_ref, T_pre, H, Dk, Dv, U, dlb, 0, nullptr, {});
        nc_gdp_o_norm_gated(d_o_ref, d_g, d_onw, d_on_ref, T_pre, H, Dv, eps, 0);

        hip_gdp_prefill::launch_gdp_prefill_prompt(
            d_fused, d_qw, d_kw, d_vw, d_A, d_dt, d_onw,
            d_qs_new, d_ks_new, d_vs_new, d_ssm_new,
            d_o_new, d_on_new, d_halo, T_pre, H, dlb, eps, 0, 1 /*force_wave*/);
        (void)cudaDeviceSynchronize();

        std::vector<uint16_t> hr((size_t)T_pre*dg), hn((size_t)T_pre*dg);
        (void)cudaMemcpy(hr.data(), d_on_ref, hr.size()*2, cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(hn.data(), d_on_new, hn.size()*2, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < hr.size(); ++i)
            out_gdp_wave_abs = std::max(out_gdp_wave_abs, std::abs((double)bf2f(hr[i]) - bf2f(hn[i])));
        std::vector<float> sr(ssm_elems), sn(ssm_elems);
        (void)cudaMemcpy(sr.data(), d_ssm_ref, ssm_elems*4, cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(sn.data(), d_ssm_new, ssm_elems*4, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < ssm_elems; ++i)
            out_gdp_wave_abs = std::max(out_gdp_wave_abs, std::abs((double)sr[i] - sn[i]));

        (void)cudaFree(d_fused); (void)cudaFree(d_qw); (void)cudaFree(d_kw); (void)cudaFree(d_vw); (void)cudaFree(d_onw);
        (void)cudaFree(d_q); (void)cudaFree(d_k); (void)cudaFree(d_v); (void)cudaFree(d_g); (void)cudaFree(d_d); (void)cudaFree(d_b);
        (void)cudaFree(d_qc); (void)cudaFree(d_kc); (void)cudaFree(d_vc);
        (void)cudaFree(d_qs_ref); (void)cudaFree(d_ks_ref); (void)cudaFree(d_vs_ref);
        (void)cudaFree(d_qs_new); (void)cudaFree(d_ks_new); (void)cudaFree(d_vs_new);
        (void)cudaFree(d_o_ref); (void)cudaFree(d_on_ref); (void)cudaFree(d_o_new); (void)cudaFree(d_on_new); (void)cudaFree(d_halo);
        (void)cudaFree(d_A); (void)cudaFree(d_dt); (void)cudaFree(d_ssm_ref); (void)cudaFree(d_ssm_new);
    }

    // 2. k_dsa_indexer_scores_hip_wmma vs scalar k_dsa_indexer_scores (T=48, pos=200)
    {
        constexpr int T = 48, pos = 200, max_kv = pos + T, H = 4, D = 128;
        const float w_scale = 1.0f / std::sqrt((float)(D * H));
        std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)max_kv * D);
        for (auto& v : hq) v = f2bf(rnd(0.5f));
        for (auto& v : hw) v = f2bf(std::abs(rnd(0.5f)) + 0.05f);
        for (auto& v : hk) v = f2bf(rnd(0.5f));
        __nv_bfloat16 *dq=nullptr, *dw=nullptr, *dk=nullptr;
        float *ds_ref=nullptr, *ds_wmma=nullptr;
        (void)cudaMalloc(&dq, hq.size()*2); (void)cudaMalloc(&dw, hw.size()*2); (void)cudaMalloc(&dk, hk.size()*2);
        (void)cudaMalloc(&ds_ref, (size_t)T * max_kv * 4); (void)cudaMalloc(&ds_wmma, (size_t)T * max_kv * 4);
        (void)cudaMemcpy(dq, hq.data(), hq.size()*2, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dw, hw.data(), hw.size()*2, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dk, hk.data(), hk.size()*2, cudaMemcpyHostToDevice);
        (void)cudaMemset(ds_ref, 0, (size_t)T * max_kv * 4);
        (void)cudaMemset(ds_wmma, 0, (size_t)T * max_kv * 4);

        nc_dsa_indexer_scores_scalar(dq, dw, dk, ds_ref, pos, T, max_kv, H, w_scale, 0);
        bool ok_l = hip_dsa::launch_dsa_indexer_scores_hip_wmma(dq, dw, dk, ds_wmma, pos, T, max_kv, H, D, w_scale, 0);
        (void)cudaDeviceSynchronize();
        std::vector<float> sr((size_t)T * max_kv), sw((size_t)T * max_kv);
        (void)cudaMemcpy(sr.data(), ds_ref, sr.size()*4, cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(sw.data(), ds_wmma, sw.size()*4, cudaMemcpyDeviceToHost);
        if (!ok_l) out_idx_wmma_abs = 999.0;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j <= pos + t; ++j) {
                out_idx_wmma_abs = std::max(out_idx_wmma_abs, std::abs((double)sr[(size_t)t * max_kv + j] - sw[(size_t)t * max_kv + j]));
            }
        }
        (void)cudaFree(dq); (void)cudaFree(dw); (void)cudaFree(dk); (void)cudaFree(ds_ref); (void)cudaFree(ds_wmma);
    }

    // 3. launch_topk_par vs k_topk_det_fast (T=4, pos=20000, topk=2048, with ties -> bit-exact ascending!)
    {
        constexpr int T = 4, pos = 20000, stride = pos + T, topk = 2048;
        std::vector<float> hsc((size_t)T * stride);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < stride; ++j) {
                // Deliberately include ties & varied magnitudes
                hsc[(size_t)t * stride + j] = (t == 2) ? (float)(j % 37) : std::floor(rnd(100.0f) * 8.0f) * 0.125f;
            }
        }
        float* dsc = nullptr;
        int32_t *d_ref = nullptr, *d_par = nullptr;
        (void)cudaMalloc(&dsc, hsc.size()*4);
        (void)cudaMalloc(&d_ref, (size_t)T * topk * 4);
        (void)cudaMalloc(&d_par, (size_t)T * topk * 4);
        (void)cudaMemcpy(dsc, hsc.data(), hsc.size()*4, cudaMemcpyHostToDevice);
        constexpr size_t sc_words = 8 * hip_dsa::TKP_ROW_WORDS;
        uint32_t* tkp_sc = nullptr;
        (void)cudaMalloc(&tkp_sc, sc_words * sizeof(uint32_t));
        hip_dsa::k_topk_det_fast<<<T, 256, 0, 0>>>(dsc, stride, d_ref, pos, topk);
        bool ok_p = hip_dsa::launch_topk_par(dsc, stride, d_par, pos, T, topk, tkp_sc, sc_words, 0);
        (void)cudaDeviceSynchronize();
        std::vector<int32_t> hr((size_t)T * topk), hp((size_t)T * topk);
        (void)cudaMemcpy(hr.data(), d_ref, hr.size()*4, cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(hp.data(), d_par, hp.size()*4, cudaMemcpyDeviceToHost);
        out_topk_par_exact = ok_p && (hr == hp);
        // Also verify strictly ascending order
        for (int t = 0; t < T && out_topk_par_exact; ++t) {
            for (int i = 1; i < topk; ++i) {
                if (hp[(size_t)t * topk + i] <= hp[(size_t)t * topk + i - 1]) { out_topk_par_exact = false; break; }
            }
        }
        (void)cudaFree(tkp_sc); (void)cudaFree(dsc); (void)cudaFree(d_ref); (void)cudaFree(d_par);
    }

    // 4. k_mqa_prefill_hip_wmma<false> & <true> vs nc_mqa_attention (H=16, D=256, T=16)
    {
        constexpr int T = 16, H = 16, D = 256, pos_d = 200, kv_d = pos_d + T;
        constexpr int topk = 2048, kv_s = 2600;
        std::vector<uint16_t> hq((size_t)T * H * D), hk((size_t)kv_s * D), hv((size_t)kv_s * D);
        for (auto& v : hq) v = f2bf(rnd(0.5f));
        for (auto& v : hk) v = f2bf(rnd(0.5f));
        for (auto& v : hv) v = f2bf(rnd(0.5f));
        std::vector<int32_t> hidx((size_t)T * topk);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < topk; ++i) hidx[(size_t)t * topk + i] = (i * 13 + t * 7) % (kv_s - T + t + 1);
        }
        __nv_bfloat16 *dq=nullptr, *dk=nullptr, *dv=nullptr, *do_ref=nullptr, *do_wmma=nullptr;
        int32_t* didx = nullptr;
        float *dso = nullptr, *dsml = nullptr;
        (void)cudaMalloc(&dq, hq.size()*2); (void)cudaMalloc(&dk, hk.size()*2); (void)cudaMalloc(&dv, hv.size()*2);
        (void)cudaMalloc(&do_ref, hq.size()*2); (void)cudaMalloc(&do_wmma, hq.size()*2);
        (void)cudaMalloc(&didx, hidx.size()*4);
        (void)cudaMalloc(&dso, (size_t)T * H * 8 * D * 4); (void)cudaMalloc(&dsml, (size_t)T * H * 8 * 2 * 4);
        (void)cudaMemcpy(dq, hq.data(), hq.size()*2, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dk, hk.data(), hk.size()*2, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(dv, hv.data(), hv.size()*2, cudaMemcpyHostToDevice);
        (void)cudaMemcpy(didx, hidx.data(), hidx.size()*4, cudaMemcpyHostToDevice);

        // Dense
        nc_mqa_attention(dq, dk, dv, nullptr, topk, do_ref, dso, dsml, pos_d, T, H, D, 0, nullptr);
        bool ok_d = hip_dsa::launch_mqa_prefill_hip_wmma(dq, dk, dv, nullptr, 0, do_wmma, pos_d, T, H, D, 0);
        (void)cudaDeviceSynchronize();
        std::vector<uint16_t> hr(hq.size()), hw(hq.size());
        (void)cudaMemcpy(hr.data(), do_ref, hr.size()*2, cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(hw.data(), do_wmma, hw.size()*2, cudaMemcpyDeviceToHost);
        if (!ok_d) out_mqa_dense_abs = 999.0;
        for (size_t i = 0; i < hr.size(); ++i)
            out_mqa_dense_abs = std::max(out_mqa_dense_abs, std::abs((double)bf2f(hr[i]) - bf2f(hw[i])));

        // Sparse
        nc_mqa_attention(dq, dk, dv, didx, topk, do_ref, dso, dsml, kv_s - T, T, H, D, 0, nullptr);
        bool ok_s = hip_dsa::launch_mqa_prefill_hip_wmma(dq, dk, dv, didx, topk, do_wmma, kv_s - T, T, H, D, 0);
        (void)cudaDeviceSynchronize();
        (void)cudaMemcpy(hr.data(), do_ref, hr.size()*2, cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(hw.data(), do_wmma, hw.size()*2, cudaMemcpyDeviceToHost);
        if (!ok_s) out_mqa_sparse_abs = 999.0;
        for (size_t i = 0; i < hr.size(); ++i)
            out_mqa_sparse_abs = std::max(out_mqa_sparse_abs, std::abs((double)bf2f(hr[i]) - bf2f(hw[i])));

        (void)cudaFree(dq); (void)cudaFree(dk); (void)cudaFree(dv);
        (void)cudaFree(do_ref); (void)cudaFree(do_wmma); (void)cudaFree(didx);
        (void)cudaFree(dso); (void)cudaFree(dsml);
    }

    return (out_gdp_wave_abs < 5e-2) && (out_idx_wmma_abs < 2e-2) && out_topk_par_exact &&
           (out_mqa_dense_abs < 2e-2) && (out_mqa_sparse_abs < 2e-2);
#endif
}

// Phase 3 Step 8 unit test: IndexServe INT8 K_index parity + LSA Sink/Distant/SWA + Host-RAM offload
bool nc_test_phase3_lsa_and_indexserve(double& out_q8_cos, double& out_q8_topk_overlap,
                                       bool& out_lsa_bf16_ok, bool& out_lsa_q8_ok,
                                       bool& out_lsa_host_ok) {
    out_q8_cos = 0.0;
    out_q8_topk_overlap = 0.0;
    out_lsa_bf16_ok = false;
    out_lsa_q8_ok = false;
    out_lsa_host_ok = false;

    constexpr int KV_LEN = 8200;
    constexpr int T = 4;
    constexpr int POS = KV_LEN - T; // 8196, queries at 8196..8199
    constexpr int H = 4;
    constexpr int D = 128;
    constexpr int TOPK = 2048;
    constexpr int SINK = 128;
    constexpr int SWA = 512;
    constexpr int NEEDLE_POS = 2345; // distant needle strictly in [SINK, POS - SWA)
    constexpr int N_PAGES = (KV_LEN + hip_dsa::LSA_PAGE - 1) / hip_dsa::LSA_PAGE;

    uint32_t seed = 0x9E3779B9u;
    auto rnd = [&](float s) {
        seed = seed * 1664525u + 1013904223u;
        return ((float)(seed & 0xFFFFu) / 32768.0f - 1.0f) * s;
    };
    auto f2bf = [](float x) { return __bfloat16_as_ushort(__float2bfloat16(x)); };

    std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)KV_LEN * D);
    for (auto& v : hq) v = f2bf(rnd(0.6f));
    for (auto& v : hw) v = f2bf(0.2f + std::abs(rnd(0.8f)));
    for (auto& v : hk) v = f2bf(rnd(0.6f));
    // Plant strong positive needle aligned with q[0..T-1, h=0]
    for (int d = 0; d < D; ++d) {
        float q0 = __bfloat162float(__ushort_as_bfloat16(hq[d]));
        hk[(size_t)NEEDLE_POS * D + d] = f2bf(q0 * 12.0f);
    }

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk_bf16 = nullptr;
    int8_t *dk_q8 = nullptr, *dl_min = nullptr, *dl_max = nullptr;
    __half *dk_sc = nullptr, *dl_sc = nullptr;
    float *d_sc_bf = nullptr, *d_sc_q8 = nullptr;
    int32_t *d_top_bf = nullptr, *d_top_q8 = nullptr, *d_pages = nullptr, *d_cids = nullptr;

    (void)cudaMalloc(&dq, hq.size() * 2);
    (void)cudaMalloc(&dw, hw.size() * 2);
    (void)cudaMalloc(&dk_bf16, hk.size() * 2);
    (void)cudaMalloc(&dl_min, (size_t)N_PAGES * D);
    (void)cudaMalloc(&dl_max, (size_t)N_PAGES * D);
    (void)cudaMalloc(&dl_sc, (size_t)N_PAGES * sizeof(__half));
    (void)cudaMalloc(&dk_q8, (size_t)KV_LEN * D);
    (void)cudaMalloc(&dk_sc, (size_t)KV_LEN * sizeof(__half));
    (void)cudaMalloc(&d_sc_bf, (size_t)T * std::max(KV_LEN, hip_dsa::LSA_CAND_TOKS) * sizeof(float));
    (void)cudaMalloc(&d_sc_q8, (size_t)T * std::max(KV_LEN, hip_dsa::LSA_CAND_TOKS) * sizeof(float));
    (void)cudaMalloc(&d_top_bf, (size_t)T * TOPK * sizeof(int32_t));
    (void)cudaMalloc(&d_top_q8, (size_t)T * TOPK * sizeof(int32_t));
    (void)cudaMalloc(&d_pages, (size_t)T * hip_dsa::LSA_KEEP_PAGES * sizeof(int32_t));
    (void)cudaMalloc(&d_cids, (size_t)T * hip_dsa::LSA_CAND_TOKS * sizeof(int32_t));

    (void)cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dk_bf16, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    // 1. Quantize K_index to INT8 & compare full-context scores + Top-K vs BF16
    sm86::tq4::idx_k_cache_append_q8(dk_bf16, dk_q8, dk_sc, 0, KV_LEN, 0, nullptr);
    nc_dsa_indexer_topk(dq, dw, dk_bf16, d_sc_bf, d_top_bf, POS, T, H, D, TOPK, 0, nullptr, 0, true);
    nc_dsa_indexer_topk_q8(dq, dw, dk_q8, dk_sc, d_sc_q8, d_top_q8, POS, T, H, D, TOPK, 0, nullptr, 0, true);
    (void)cudaDeviceSynchronize();

    std::vector<float> hsb((size_t)T * KV_LEN), hsq((size_t)T * KV_LEN);
    std::vector<int32_t> htb((size_t)T * TOPK), htq((size_t)T * TOPK);
    (void)cudaMemcpy(hsb.data(), d_sc_bf, hsb.size() * 4, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(hsq.data(), d_sc_q8, hsq.size() * 4, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(htb.data(), d_top_bf, htb.size() * 4, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(htq.data(), d_top_q8, htq.size() * 4, cudaMemcpyDeviceToHost);

    double dot = 0.0, nb = 0.0, nq = 0.0;
    for (int t = 0; t < T; ++t) {
        const int lim = POS + t + 1;
        for (int j = 0; j < lim; ++j) {
            double a = hsb[(size_t)t * KV_LEN + j];
            double b = hsq[(size_t)t * KV_LEN + j];
            dot += a * b; nb += a * a; nq += b * b;
        }
    }
    out_q8_cos = dot / (std::sqrt(nb * nq) + 1e-30);
    int ov = 0;
    std::vector<uint8_t> mark(KV_LEN, 0);
    for (int i = 0; i < TOPK; ++i) if (htb[i] >= 0 && htb[i] < KV_LEN) mark[htb[i]] = 1;
    for (int i = 0; i < TOPK; ++i) if (htq[i] >= 0 && htq[i] < KV_LEN && mark[htq[i]]) ++ov;
    out_q8_topk_overlap = (double)ov / (double)TOPK;

    auto verify_lsa_output = [&](const std::vector<int32_t>& ids) -> bool {
        // Check token 0 (q_pos = POS): exact TOPK unique causal IDs, all Sink [0..SINK-1],
        // all SWA [POS+1-SWA..POS], and NEEDLE_POS recalled!
        std::vector<uint8_t> seen(KV_LEN, 0);
        int uniq = 0;
        bool has_needle = false;
        for (int i = 0; i < TOPK; ++i) {
            int id = ids[i];
            if (id < 0 || id > POS) return false;
            if (seen[id]) return false;
            seen[id] = 1;
            ++uniq;
            if (id == NEEDLE_POS) has_needle = true;
        }
        if (uniq != TOPK || !has_needle) return false;
        for (int i = 0; i < SINK; ++i) if (!seen[i]) return false;
        for (int i = POS + 1 - SWA; i <= POS; ++i) if (!seen[i]) return false;
        return true;
    };

    // 2. LSA-16 BF16 path
    hip_dsa::lsa_update_pages_bf16(dk_bf16, dl_min, dl_max, dl_sc, 0, KV_LEN, 0);
    hip_dsa::lsa_dsa_indexer_topk_bf16(dq, dw, dk_bf16, dl_min, dl_max, dl_sc,
                                       d_sc_bf, d_pages, d_cids, d_top_bf,
                                       POS, T, SINK, SWA, H, D, TOPK, 0);
    (void)cudaDeviceSynchronize();
    (void)cudaMemcpy(htb.data(), d_top_bf, htb.size() * 4, cudaMemcpyDeviceToHost);
    out_lsa_bf16_ok = verify_lsa_output(htb);

    // 3. LSA-16 INT8 VRAM path
    hip_dsa::lsa_update_pages_q8(dk_q8, dk_sc, dl_min, dl_max, dl_sc, 0, KV_LEN, 0);
    hip_dsa::lsa_dsa_indexer_topk_q8(dq, dw, dk_q8, dk_sc, dl_min, dl_max, dl_sc,
                                     d_sc_q8, d_pages, d_cids, d_top_q8,
                                     POS, T, SINK, SWA, H, D, TOPK, 0);
    (void)cudaDeviceSynchronize();
    (void)cudaMemcpy(htq.data(), d_top_q8, htq.size() * 4, cudaMemcpyDeviceToHost);
    out_lsa_q8_ok = verify_lsa_output(htq);

    // 4. LSA-16 INT8 + Page-level Mapped Host-RAM Offload path
    void *h_q8_host = nullptr, *h_sc_host = nullptr;
    int8_t* d_q8_mapped = nullptr;
    __half* d_sc_mapped = nullptr;
    if (cudaHostAlloc(&h_q8_host, (size_t)KV_LEN * D, cudaHostAllocMapped) == cudaSuccess &&
        cudaHostAlloc(&h_sc_host, (size_t)KV_LEN * sizeof(__half), cudaHostAllocMapped) == cudaSuccess &&
        cudaHostGetDevicePointer(&d_q8_mapped, h_q8_host, 0) == cudaSuccess &&
        cudaHostGetDevicePointer(&d_sc_mapped, h_sc_host, 0) == cudaSuccess) {
        sm86::tq4::idx_k_cache_append_q8(dk_bf16, d_q8_mapped, d_sc_mapped, 0, KV_LEN, 0, nullptr);
        hip_dsa::lsa_update_pages_q8(d_q8_mapped, d_sc_mapped, dl_min, dl_max, dl_sc, 0, KV_LEN, 0);
        hip_dsa::lsa_dsa_indexer_topk_q8(dq, dw, d_q8_mapped, d_sc_mapped, dl_min, dl_max, dl_sc,
                                         d_sc_q8, d_pages, d_cids, d_top_q8,
                                         POS, T, SINK, SWA, H, D, TOPK, 0);
        (void)cudaDeviceSynchronize();
        (void)cudaMemcpy(htq.data(), d_top_q8, htq.size() * 4, cudaMemcpyDeviceToHost);
        out_lsa_host_ok = verify_lsa_output(htq);
    }
    if (h_q8_host) (void)cudaFreeHost(h_q8_host);
    if (h_sc_host) (void)cudaFreeHost(h_sc_host);

    (void)cudaFree(dq); (void)cudaFree(dw); (void)cudaFree(dk_bf16);
    (void)cudaFree(dl_min); (void)cudaFree(dl_max); (void)cudaFree(dl_sc);
    (void)cudaFree(dk_q8); (void)cudaFree(dk_sc);
    (void)cudaFree(d_sc_bf); (void)cudaFree(d_sc_q8);
    (void)cudaFree(d_top_bf); (void)cudaFree(d_top_q8);
    (void)cudaFree(d_pages); (void)cudaFree(d_cids);

    return (out_q8_cos >= 0.999) && (out_q8_topk_overlap >= 0.96) &&
           out_lsa_bf16_ok && out_lsa_q8_ok && out_lsa_host_ok;
}

// Phase 3 Step 9 GPU unit test: PRQuant input gather (C=768 -> C+k=832) + single extended MXFP4 GEMM
bool nc_test_phase3_prquant_gpu_gather_gemm(double& out_max_abs) {
    out_max_abs = 0.0;
    constexpr int T = 4;
    constexpr int R = 64;
    constexpr int C = 768;
    constexpr int K_TAIL = 64;
    constexpr int C_EXT = C + K_TAIL; // 832 (26 MXFP4 blocks of 32)
    constexpr int G_EXT = C_EXT / 32;
    constexpr size_t P_STRIDE = (size_t)G_EXT * 16;
    constexpr size_t S_STRIDE = (size_t)G_EXT;

    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    uint32_t seed = 0x20260922u;
    auto nxt = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    auto rnd = [&](float s) { return ((float)(nxt() & 0xFFFFu) / 32768.0f - 1.0f) * s; };
    auto f2bf = [](float x) { return __float2bfloat16(x); };
    auto bf2f = [](__nv_bfloat16 x) { return __bfloat162float(x); };

    std::vector<int32_t> h_perm(C), h_tail(K_TAIL);
    for (int i = 0; i < C; ++i) h_perm[i] = (i * 29 + 17) % C; // bijection since gcd(29, 768) = 1
    for (int j = 0; j < K_TAIL; ++j) h_tail[j] = (j < K_TAIL - 4) ? ((j * 11 + 5) % C) : -1;

    std::vector<__nv_bfloat16> h_x((size_t)T * C);
    for (auto& v : h_x) v = f2bf(rnd(0.5f));

    std::vector<uint8_t> h_wp((size_t)R * P_STRIDE);
    std::vector<uint8_t> h_ws((size_t)R * S_STRIDE);
    for (auto& b : h_wp) b = (uint8_t)(nxt() & 0xFFu);
    for (auto& s : h_ws) s = (uint8_t)(122 + (nxt() % 7)); // ~2^-5..2^1

    // Exact FP32 reference over BF16-quantized gathered inputs + MXFP4 weights
    std::vector<float> h_ref((size_t)T * R, 0.0f);
    for (int t = 0; t < T; ++t) {
        std::vector<float> xext(C_EXT, 0.0f);
        for (int i = 0; i < C; ++i) xext[i] = bf2f(h_x[(size_t)t * C + h_perm[i]]);
        for (int j = 0; j < K_TAIL; ++j) {
            xext[C + j] = (h_tail[j] >= 0) ? bf2f(h_x[(size_t)t * C + h_tail[j]]) : 0.0f;
        }
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int g = 0; g < G_EXT; ++g) {
                uint8_t e = h_ws[(size_t)r * S_STRIDE + g];
                if (e == 0) continue;
                uint32_t eb = (uint32_t)e << 23;
                float sc = 0.0f;
                std::memcpy(&sc, &eb, sizeof(float));
                const uint8_t* bp = h_wp.data() + (size_t)r * P_STRIDE + g * 16;
                double bsum = 0.0;
                for (int b = 0; b < 16; ++b) {
                    bsum += (double)kE2M1[bp[b] & 0xFu] * (double)xext[g * 32 + 2 * b];
                    bsum += (double)kE2M1[(bp[b] >> 4) & 0xFu] * (double)xext[g * 32 + 2 * b + 1];
                }
                acc += bsum * (double)sc;
            }
            h_ref[(size_t)t * R + r] = (float)acc;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_xext = nullptr;
    uint8_t *d_wp = nullptr, *d_ws = nullptr;
    int32_t *d_perm = nullptr, *d_tail = nullptr;
    float* d_y = nullptr;
    (void)cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16));
    (void)cudaMalloc(&d_xext, (size_t)T * C_EXT * sizeof(__nv_bfloat16));
    (void)cudaMalloc(&d_wp, h_wp.size());
    (void)cudaMalloc(&d_ws, h_ws.size());
    (void)cudaMalloc(&d_perm, h_perm.size() * sizeof(int32_t));
    (void)cudaMalloc(&d_tail, h_tail.size() * sizeof(int32_t));
    (void)cudaMalloc(&d_y, (size_t)T * R * sizeof(float));

    (void)cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_wp, h_wp.data(), h_wp.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ws, h_ws.data(), h_ws.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_perm, h_perm.data(), h_perm.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_tail, h_tail.data(), h_tail.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    sm86::launch_prquant_gather_mxfp4_bf16(
        d_x, d_xext, d_wp, P_STRIDE, d_ws, S_STRIDE, d_y,
        T, R, C, C_EXT, d_perm, d_tail, 0);
    (void)cudaDeviceSynchronize();

    std::vector<float> h_gpu((size_t)T * R);
    (void)cudaMemcpy(h_gpu.data(), d_y, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (size_t i = 0; i < h_ref.size(); ++i) {
        out_max_abs = std::max(out_max_abs, std::abs((double)h_ref[i] - (double)h_gpu[i]));
    }

    (void)cudaFree(d_x); (void)cudaFree(d_xext);
    (void)cudaFree(d_wp); (void)cudaFree(d_ws);
    (void)cudaFree(d_perm); (void)cudaFree(d_tail);
    (void)cudaFree(d_y);
    return out_max_abs <= 1e-4;
}


// ============================================================================
// Phase 5 Unit Test Entry Points (HIP Wave32 WMMA MoE & Fused GDP Parity)
// ============================================================================
bool nc_test_hip_mxfp4_wmma_parity(double& out_cos, double& out_max_abs) {
    out_cos = 0.0; out_max_abs = 999.0;
#if !defined(__HIP_PLATFORM_AMD__)
    out_cos = 1.0; out_max_abs = 0.0;
    return true;
#else
    if (!hip_wmma::wmma_enabled()) { out_cos = 1.0; out_max_abs = 0.0; return true; }
    // Test 3 experts hitting all 3 WMMA buckets: e0=10 pairs (NT_M=1), e1=24 pairs (NT_M=2), e2=72 pairs (NT_M=4 + NT_M=1)
    const int L = 768, I = 4096, E = 3;
    const int T = 72;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);
    const size_t estr = w1p + w1s + w2p + w2s;

    auto rng_u32 = [](uint32_t& s) { s = s * 1664525u + 1013904223u; return s; };
    uint32_t st = 20261221u;
    std::vector<uint8_t> h_pool((size_t)E * estr);
    for (int e = 0; e < E; ++e) {
        uint8_t* base = h_pool.data() + (size_t)e * estr;
        for (size_t i = 0; i < w1p; ++i) base[i] = (uint8_t)(rng_u32(st) & 0xFF);
        for (size_t i = 0; i < w1s; ++i) base[w1p + i] = (uint8_t)(124 + (rng_u32(st) % 5));
        for (size_t i = 0; i < w2p; ++i) base[w1p + w1s + i] = (uint8_t)(rng_u32(st) & 0xFF);
        for (size_t i = 0; i < w2s; ++i) base[w1p + w1s + w2p + i] = (uint8_t)(123 + (rng_u32(st) % 5));
    }
    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_f32.size(); ++i) {
        float v = ((float)(int32_t)(rng_u32(st) & 0xFFFF) / 32768.0f - 1.0f) * 0.35f;
        uint32_t u; std::memcpy(&u, &v, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        h_x_bf16[i] = (uint16_t)(u >> 16);
        std::memcpy(&h_x_f32[i], &u, 4);
    }

    std::vector<std::vector<hip_wmma::PairRef>> exp_pairs(3);
    for (int t = 0; t < 10; ++t) exp_pairs[0].push_back({t, 0, 0.7f});
    for (int t = 0; t < 24; ++t) exp_pairs[1].push_back({t, 1, 0.5f});
    for (int t = 0; t < 72; ++t) exp_pairs[2].push_back({t, 2, 0.9f});

    hip_wmma::BatchWorklist wl;
    std::vector<int> stamp, to_aidx;
    std::vector<std::vector<std::pair<int, int>>> tkp;
    int sgen = 0;
    hip_wmma::build_batch_worklist({{0, 0}, {1, 1}, {2, 2}}, exp_pairs, T, wl, stamp, to_aidx, tkp, sgen);

    // CPU reference using CpuMxfp4Pool
    std::vector<float> ref((size_t)T * L, 0.0f);
    {
        CpuMxfp4Pool cpu(4, true, false);
        std::vector<CpuExpertGroup> grps;
        for (int e = 0; e < E; ++e) {
            const uint8_t* bp = h_pool.data() + (size_t)e * estr;
            for (size_t i = 0; i < exp_pairs[(size_t)e].size(); i += 8) {
                CpuExpertGroup cg{};
                cg.fmt = ExpertFmt::MXFP4;
                cg.w1_packed = bp; cg.w1_scale = bp + w1p;
                cg.w2_packed = bp + w1p + w1s; cg.w2_scale = bp + w1p + w1s + w2p;
                cg.count = (int)std::min<size_t>(8, exp_pairs[(size_t)e].size() - i);
                for (int j = 0; j < cg.count; ++j) {
                    cg.token_idx[j] = exp_pairs[(size_t)e][i + j].tok;
                    cg.weight[j] = exp_pairs[(size_t)e][i + j].wt;
                }
                grps.push_back(cg);
            }
        }
        cpu.run_groups(grps.data(), (int)grps.size(), h_x_f32.data(), ref.data(), T, L, I, 16.0f);
    }

    uint8_t* d_pool = nullptr;
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_inter = nullptr;
    float* d_partial = nullptr;
    float* d_accum = nullptr;
    int8_t* d_aq = nullptr;
    float* d_asc = nullptr;
    int* d_meta = nullptr;
    const size_t meta_ints = hip_wmma::DeviceWorkBuf::meta_ints_needed(wl.np, T);
    (void)cudaMalloc(&d_pool, h_pool.size());
    (void)cudaMalloc(&d_x, h_x_bf16.size() * 2);
    (void)cudaMalloc(&d_inter, (size_t)wl.np * I * 2);
    (void)cudaMalloc(&d_partial, (size_t)wl.np * L * 4);
    (void)cudaMalloc(&d_accum, (size_t)T * L * 4);
    (void)cudaMalloc(&d_aq, (size_t)wl.np * I);
    (void)cudaMalloc(&d_asc, (size_t)wl.np * (I / 128) * 4);
    (void)cudaMalloc(&d_meta, meta_ints * 4);

    (void)cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemset(d_accum, 0, (size_t)T * L * 4);

    sm86::mx::Pool pool{d_pool, estr, w1p, w1p + w1s, w1p + w1s + w2p};
    hip_wmma::DeviceWorkBuf db{};
    db.d_inter = d_inter; db.d_partial = d_partial;
    db.d_aq_i8 = d_aq; db.d_asc_f32 = d_asc;
    db.d_meta = d_meta; db.d_meta_ints = meta_ints; db.max_pairs = wl.np;

    bool ok = hip_wmma::launch_mxfp4_batch_wmma(pool, d_x, d_accum, wl, db, I, 16.0f, 0);
    (void)cudaDeviceSynchronize();
    ok &= (cudaGetLastError() == cudaSuccess);

    std::vector<float> got((size_t)T * L, 0.0f);
    (void)cudaMemcpy(got.data(), d_accum, got.size() * 4, cudaMemcpyDeviceToHost);

    (void)cudaFree(d_pool); (void)cudaFree(d_x); (void)cudaFree(d_inter); (void)cudaFree(d_partial);
    (void)cudaFree(d_accum); (void)cudaFree(d_aq); (void)cudaFree(d_asc); (void)cudaFree(d_meta);

    double dot = 0, na = 0, nb = 0, mabs = 0, max_ref = 1e-6;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) { ok = false; break; }
        dot += (double)ref[i] * got[i];
        na += (double)ref[i] * ref[i];
        nb += (double)got[i] * got[i];
        mabs = std::max(mabs, std::abs((double)ref[i] - got[i]));
        max_ref = std::max(max_ref, std::abs((double)ref[i]));
    }
    out_cos = (na > 0 && nb > 0) ? (dot / std::sqrt(na * nb)) : 0.0;
    out_max_abs = mabs / max_ref;
    return ok && out_cos >= 0.9995 && out_max_abs <= 0.02;
#endif
}

bool nc_test_hip_qtip3_wmma_parity(double& out_cos, double& out_max_abs) {
    out_cos = 0.0; out_max_abs = 999.0;
#if !defined(__HIP_PLATFORM_AMD__)
    out_cos = 1.0; out_max_abs = 0.0;
    return true;
#else
    if (!hip_wmma::wmma_enabled()) { out_cos = 1.0; out_max_abs = 0.0; return true; }
    const int L = 768, I = 4096, E = 2, T = 80;
    const QtipExpertLayout lay = QtipExpertLayout::make(I, L);
    auto rng_u32 = [](uint32_t& s) { s = s * 1664525u + 1013904223u; return s; };
    uint32_t st = 99887766u;

    std::vector<float> h_lut(256);
    std::vector<uint16_t> h_lut_bf16(256);
    for (int i = 0; i < 256; ++i) {
        float v = ((float)i / 127.5f - 1.0f) * 1.5f;
        uint32_t u; std::memcpy(&u, &v, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        h_lut_bf16[i] = (uint16_t)(u >> 16);
        std::memcpy(&h_lut[i], &u, 4);
    }
    std::vector<float> h_su1(L), h_su2(I);
    for (int i = 0; i < L; ++i) h_su1[i] = (rng_u32(st) & 1) ? 1.0f : -1.0f;
    for (int i = 0; i < I; ++i) h_su2[i] = (rng_u32(st) & 1) ? 1.0f : -1.0f;

    std::vector<uint8_t> h_pool((size_t)E * lay.total());
    for (int e = 0; e < E; ++e) {
        uint8_t* bp = h_pool.data() + (size_t)e * lay.total();
        for (size_t i = 0; i < lay.off_w1_sv(); ++i) bp[i] = (uint8_t)(rng_u32(st) & 0xFF);
        auto* sv1 = reinterpret_cast<uint16_t*>(bp + lay.off_w1_sv());
        for (int r = 0; r < I; ++r) sv1[r] = 0x2C00; // fp16 0.0625
        const size_t w2_tbytes = lay.off_w2_sv() - lay.off_w2_trellis();
        for (size_t i = 0; i < w2_tbytes; ++i) bp[lay.off_w2_trellis() + i] = (uint8_t)(rng_u32(st) & 0xFF);
        auto* sv2 = reinterpret_cast<uint16_t*>(bp + lay.off_w2_sv());
        for (int r = 0; r < L; ++r) sv2[r] = 0x2C00; // fp16 0.0625
    }

    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_f32.size(); ++i) {
        float v = ((float)(int32_t)(rng_u32(st) & 0xFFFF) / 32768.0f - 1.0f) * 0.4f;
        uint32_t u; std::memcpy(&u, &v, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        h_x_bf16[i] = (uint16_t)(u >> 16);
        std::memcpy(&h_x_f32[i], &u, 4);
    }

    // e0: 12 pairs (NT_M=1), e1: 80 pairs (NT_M=8)
    std::vector<std::vector<hip_wmma::PairRef>> exp_pairs(2);
    for (int t = 0; t < 12; ++t) exp_pairs[0].push_back({t, 0, 0.8f});
    for (int t = 0; t < 80; ++t) exp_pairs[1].push_back({t, 1, 0.6f});

    hip_wmma::BatchWorklist wl;
    std::vector<int> stamp, to_aidx;
    std::vector<std::vector<std::pair<int, int>>> tkp;
    int sgen = 0;
    hip_wmma::build_batch_worklist({{0, 0}, {1, 1}}, exp_pairs, T, wl, stamp, to_aidx, tkp, sgen, true);

    // CPU reference via CpuMxfp4Pool (QTIP3 AVX2/scalar)
    std::vector<float> ref((size_t)T * L, 0.0f);
    {
        CpuMxfp4Pool cpu(4, true, false);
        std::vector<CpuExpertGroup> grps;
        for (int e = 0; e < E; ++e) {
            const uint8_t* bp = h_pool.data() + (size_t)e * lay.total();
            for (size_t i = 0; i < exp_pairs[(size_t)e].size(); i += 8) {
                CpuExpertGroup cg{};
                cg.fmt = ExpertFmt::QTIP3;
                cg.w1_packed = bp; cg.w1_scale = bp + lay.off_w1_sv();
                cg.w2_packed = bp + lay.off_w2_trellis(); cg.w2_scale = bp + lay.off_w2_sv();
                cg.qtip_su_w1 = h_su1.data(); cg.qtip_su_w2 = h_su2.data();
                cg.qtip_lut = h_lut.data(); cg.qtip_L_bits = 14; cg.qtip_cb = 3;
                cg.count = (int)std::min<size_t>(8, exp_pairs[(size_t)e].size() - i);
                for (int j = 0; j < cg.count; ++j) {
                    cg.token_idx[j] = exp_pairs[(size_t)e][i + j].tok;
                    cg.weight[j] = exp_pairs[(size_t)e][i + j].wt;
                }
                grps.push_back(cg);
            }
        }
        cpu.run_groups(grps.data(), (int)grps.size(), h_x_f32.data(), ref.data(), T, L, I, 16.0f);
    }

    uint8_t* d_pool = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_xrot = nullptr, *d_inter = nullptr;
    float *d_su1 = nullptr, *d_su2 = nullptr, *d_partial = nullptr, *d_accum = nullptr;
    uint16_t* d_lut = nullptr;
    int* d_meta = nullptr;
    const size_t meta_ints = hip_wmma::DeviceWorkBuf::meta_ints_needed(wl.np, T);
    (void)cudaMalloc(&d_pool, h_pool.size());
    (void)cudaMalloc(&d_x, h_x_bf16.size() * 2);
    (void)cudaMalloc(&d_xrot, h_x_bf16.size() * 2);
    (void)cudaMalloc(&d_inter, (size_t)wl.np * I * 2);
    (void)cudaMalloc(&d_partial, (size_t)wl.np * L * 4);
    (void)cudaMalloc(&d_accum, (size_t)T * L * 4);
    (void)cudaMalloc(&d_su1, L * 4);
    (void)cudaMalloc(&d_su2, I * 4);
    (void)cudaMalloc(&d_lut, 256 * 2);
    (void)cudaMalloc(&d_meta, meta_ints * 4);

    (void)cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_su1, h_su1.data(), L * 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_su2, h_su2.data(), I * 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_lut, h_lut_bf16.data(), 256 * 2, cudaMemcpyHostToDevice);
    (void)cudaMemset(d_accum, 0, (size_t)T * L * 4);

    sm86::qtip::k_had128_su_bf16<<<T * (L / 128), 32, 0, 0>>>(d_x, d_su1, d_xrot, L);
    sm86::qtip::QtipPool qpool{d_pool, lay.total(), lay.off_w1_sv(), lay.off_w2_trellis(), lay.off_w2_sv(),
                               nullptr, d_su1, d_su2, d_lut, 14, 3};
    hip_wmma::DeviceWorkBuf db{};
    db.d_inter = d_inter; db.d_partial = d_partial;
    db.d_meta = d_meta; db.d_meta_ints = meta_ints; db.max_pairs = wl.np;

    bool ok = hip_wmma::launch_qtip3_batch_wmma(qpool, d_xrot, d_accum, wl, db, I, 16.0f, 0);
    (void)cudaDeviceSynchronize();
    ok &= (cudaGetLastError() == cudaSuccess);

    std::vector<float> got((size_t)T * L, 0.0f);
    (void)cudaMemcpy(got.data(), d_accum, got.size() * 4, cudaMemcpyDeviceToHost);

    (void)cudaFree(d_pool); (void)cudaFree(d_x); (void)cudaFree(d_xrot); (void)cudaFree(d_inter);
    (void)cudaFree(d_partial); (void)cudaFree(d_accum); (void)cudaFree(d_su1); (void)cudaFree(d_su2);
    (void)cudaFree(d_lut); (void)cudaFree(d_meta);

    double dot = 0, na = 0, nb = 0, mabs = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) { ok = false; break; }
        dot += (double)ref[i] * got[i];
        na += (double)ref[i] * ref[i];
        nb += (double)got[i] * got[i];
        mabs = std::max(mabs, std::abs((double)ref[i] - got[i]));
    }
    out_cos = (na > 0 && nb > 0) ? (dot / std::sqrt(na * nb)) : 0.0;
    out_max_abs = mabs;
    return ok && out_cos >= 0.9995 && out_max_abs <= 0.02;
#endif
}

// Mixed QTIP v2 GPU Wave32 (split_hot_qtip T=1 & T=4) + WMMA (launch_qtip3_batch_wmma) parity test:
// 10 distinct experts per token: e=0..2 K3 HYB_Q8, e=3..6 K2 HYB_Q4, e=7..9 K2/K3 (2.5bit) HYB_Q8!
bool nc_test_hip_qtip_v2_parity(double& out_cos_hot, double& out_cos_wmma, double& out_max_abs) {
    out_cos_hot = 0.0; out_cos_wmma = 0.0; out_max_abs = 999.0;
#if !defined(__HIP_PLATFORM_AMD__)
    out_cos_hot = 1.0; out_cos_wmma = 1.0; out_max_abs = 0.0;
    return true;
#else
    const int L = 768, I = 4096, E = 10, T = 4;
    QtipExpertLayout lays[E];
    uint8_t kw1s[E], kw2s[E], cbs[E];
    for (int e = 0; e < E; ++e) {
        if (e < 3)      { kw1s[e] = 3; kw2s[e] = 3; cbs[e] = 3; }
        else if (e < 7) { kw1s[e] = 2; kw2s[e] = 2; cbs[e] = 5; }
        else            { kw1s[e] = 2; kw2s[e] = 3; cbs[e] = 3; }
        lays[e] = QtipExpertLayout::make(I, L, kw1s[e], kw2s[e]);
    }

    auto rng_u32 = [](uint32_t& s) { s = s * 1664525u + 1013904223u; return s; };
    uint32_t st = 13579246u;

    std::vector<float> h_lut(256), h_lut_q4(16);
    std::vector<uint16_t> h_lut_bf16(256), h_lut_q4_bf16(16);
    auto to_bf16_round = [](float v, uint16_t& bf, float& f_out) {
        uint32_t u; std::memcpy(&u, &v, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        bf = (uint16_t)(u >> 16);
        std::memcpy(&f_out, &u, 4);
    };
    for (int i = 0; i < 256; ++i) to_bf16_round(((float)i / 127.5f - 1.0f) * 1.4f, h_lut_bf16[i], h_lut[i]);
    for (int i = 0; i < 16;  ++i) to_bf16_round(((float)i / 7.5f   - 1.0f) * 1.4f, h_lut_q4_bf16[i], h_lut_q4[i]);

    std::vector<float> h_su1(L), h_su2(I);
    for (int i = 0; i < L; ++i) h_su1[i] = (rng_u32(st) & 1) ? 1.0f : -1.0f;
    for (int i = 0; i < I; ++i) h_su2[i] = (rng_u32(st) & 1) ? 1.0f : -1.0f;

    QtipSlotDesc h_slots[E]{};
    size_t tot_pool = 0;
    for (int e = 0; e < E; ++e) {
        h_slots[e] = QtipSlotDesc{static_cast<uint32_t>(tot_pool >> 8), kw1s[e], kw2s[e], cbs[e], 0};
        tot_pool += lays[e].total();
    }
    std::vector<uint8_t> h_pool(tot_pool, 0);
    for (int e = 0; e < E; ++e) {
        uint8_t* bp = h_pool.data() + ((size_t)h_slots[e].off_256 << 8);
        for (size_t i = 0; i < lays[e].off_w1_sv(); ++i) bp[i] = (uint8_t)(rng_u32(st) & 0xFF);
        auto* sv1 = reinterpret_cast<uint16_t*>(bp + lays[e].off_w1_sv());
        for (int r = 0; r < I; ++r) sv1[r] = 0x2C00; // 0.0625
        for (size_t i = 0; i < lays[e].w2_trellis; ++i) bp[lays[e].off_w2_trellis() + i] = (uint8_t)(rng_u32(st) & 0xFF);
        auto* sv2 = reinterpret_cast<uint16_t*>(bp + lays[e].off_w2_sv());
        for (int r = 0; r < L; ++r) sv2[r] = 0x2C00; // 0.0625
    }

    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_f32.size(); ++i) {
        float v = ((float)(int32_t)(rng_u32(st) & 0xFFFF) / 32768.0f - 1.0f) * 0.4f;
        to_bf16_round(v, h_x_bf16[i], h_x_f32[i]);
    }

    // Distinct Top-10 experts per token (t=0..3) -> max 4 hits/expert (exact split_hot geometry!)
    int h_ids[40];
    float h_wts[40];
    std::vector<std::vector<hip_wmma::PairRef>> exp_pairs(E);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < 10; ++k) {
            int e = (t * 3 + k) % E;
            float w = 0.08f + 0.01f * k;
            h_ids[t * 10 + k] = e;
            h_wts[t * 10 + k] = w;
            exp_pairs[(size_t)e].push_back({t, k, w});
        }
    }

    std::vector<float> ref((size_t)T * L, 0.0f);
    {
        CpuMxfp4Pool cpu(4, true, false);
        std::vector<CpuExpertGroup> grps;
        for (int e = 0; e < E; ++e) {
            const uint8_t* bp = h_pool.data() + ((size_t)h_slots[e].off_256 << 8);
            for (size_t i = 0; i < exp_pairs[(size_t)e].size(); i += 8) {
                CpuExpertGroup cg{};
                cg.fmt = ExpertFmt::QTIP3;
                cg.w1_packed = bp; cg.w1_scale = bp + lays[e].off_w1_sv();
                cg.w2_packed = bp + lays[e].off_w2_trellis(); cg.w2_scale = bp + lays[e].off_w2_sv();
                cg.qtip_su_w1 = h_su1.data(); cg.qtip_su_w2 = h_su2.data();
                cg.qtip_lut = (cbs[e] == 5) ? h_lut_q4.data() : h_lut.data();
                cg.qtip_L_bits = 14; cg.qtip_cb = cbs[e];
                cg.qtip_k_w1 = kw1s[e]; cg.qtip_k_w2 = kw2s[e];
                cg.count = (int)std::min<size_t>(8, exp_pairs[(size_t)e].size() - i);
                for (int j = 0; j < cg.count; ++j) {
                    cg.token_idx[j] = exp_pairs[(size_t)e][i + j].tok;
                    cg.weight[j]    = exp_pairs[(size_t)e][i + j].wt;
                }
                grps.push_back(cg);
            }
        }
        cpu.run_groups(grps.data(), (int)grps.size(), h_x_f32.data(), ref.data(), T, L, I, 16.0f);
    }

    uint8_t* d_pool = nullptr;
    QtipSlotDesc* d_slots = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_xrot = nullptr, *d_inter = nullptr;
    float *d_su1 = nullptr, *d_su2 = nullptr, *d_partial = nullptr, *d_acc_hot = nullptr, *d_acc_t1 = nullptr, *d_acc_wmma = nullptr, *d_wts = nullptr;
    int *d_ids = nullptr, *d_meta = nullptr;
    uint16_t *d_lut = nullptr, *d_lut_q4 = nullptr;
    sm86::mx::Tile* d_tiles = nullptr;

    std::vector<std::pair<int, int>> es_list;
    for (int e = 0; e < E; ++e) es_list.push_back({e, e});
    hip_wmma::BatchWorklist wl;
    std::vector<int> stamp, to_aidx;
    std::vector<std::vector<std::pair<int, int>>> tkp;
    int sgen = 0;
    hip_wmma::build_batch_worklist(es_list, exp_pairs, T, wl, stamp, to_aidx, tkp, sgen, false);
    const size_t meta_ints = hip_wmma::DeviceWorkBuf::meta_ints_needed(wl.np, T);

    (void)cudaMalloc(&d_pool, h_pool.size());
    (void)cudaMalloc(&d_slots, sizeof(h_slots));
    (void)cudaMalloc(&d_x, h_x_bf16.size() * 2);
    (void)cudaMalloc(&d_xrot, h_x_bf16.size() * 2);
    (void)cudaMalloc(&d_inter, (size_t)40 * I * 2);
    (void)cudaMalloc(&d_partial, (size_t)40 * L * 4);
    (void)cudaMalloc(&d_acc_hot, (size_t)T * L * 4);
    (void)cudaMalloc(&d_acc_t1, (size_t)L * 4);
    (void)cudaMalloc(&d_acc_wmma, (size_t)T * L * 4);
    (void)cudaMalloc(&d_su1, L * 4);
    (void)cudaMalloc(&d_su2, I * 4);
    (void)cudaMalloc(&d_lut, 256 * 2);
    (void)cudaMalloc(&d_lut_q4, 16 * 2);
    (void)cudaMalloc(&d_ids, sizeof(h_ids));
    (void)cudaMalloc(&d_wts, sizeof(h_wts));
    (void)cudaMalloc(&d_tiles, 64 * sizeof(sm86::mx::Tile));
    (void)cudaMalloc(&d_meta, meta_ints * 4);

    (void)cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_slots, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_su1, h_su1.data(), L * 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_su2, h_su2.data(), I * 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_lut, h_lut_bf16.data(), 256 * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_lut_q4, h_lut_q4_bf16.data(), 16 * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_wts, h_wts, sizeof(h_wts), cudaMemcpyHostToDevice);
    (void)cudaMemset(d_acc_hot, 0, (size_t)T * L * 4);
    (void)cudaMemset(d_acc_t1, 0, (size_t)L * 4);
    (void)cudaMemset(d_acc_wmma, 0, (size_t)T * L * 4);

    sm86::qtip::QtipPool qpool{d_pool, 0, 0, 0, 0, nullptr, d_su1, d_su2, d_lut, 14, 3, d_lut_q4, d_slots};
    sm86::qtip::QtipWork qwork{d_tiles, d_xrot, d_inter, d_partial};

    // 1a) Wave32 split_hot_qtip T=1 (k_qtip_v2_gemv_split1)
    sm86::qtip::split_hot_qtip(d_x, qpool, d_ids, d_wts, qwork, d_acc_t1, 1, I, 0, nullptr, 16.0f);
    // 1b) Wave32 split_hot_qtip T=4 (k_qtip_v2_vecpair)
    sm86::qtip::split_hot_qtip(d_x, qpool, d_ids, d_wts, qwork, d_acc_hot, T, I, 0, nullptr, 16.0f);

    // 2) WMMA launch_qtip3_batch_wmma
    sm86::qtip::k_had128_su_bf16<<<T * (L / 128), 32, 0, 0>>>(d_x, d_su1, d_xrot, L);
    hip_wmma::DeviceWorkBuf db{};
    db.d_inter = d_inter; db.d_partial = d_partial;
    db.d_meta = d_meta; db.d_meta_ints = meta_ints; db.max_pairs = wl.np;
    bool ok = hip_wmma::launch_qtip3_batch_wmma(qpool, d_xrot, d_acc_wmma, wl, db, I, 16.0f, 0);
    (void)cudaDeviceSynchronize();
    ok &= (cudaGetLastError() == cudaSuccess);

    std::vector<float> got_hot((size_t)T * L, 0.0f), got_t1((size_t)L, 0.0f), got_wmma((size_t)T * L, 0.0f);
    (void)cudaMemcpy(got_hot.data(), d_acc_hot, got_hot.size() * 4, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(got_t1.data(), d_acc_t1, got_t1.size() * 4, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(got_wmma.data(), d_acc_wmma, got_wmma.size() * 4, cudaMemcpyDeviceToHost);

    (void)cudaFree(d_pool); (void)cudaFree(d_slots); (void)cudaFree(d_x); (void)cudaFree(d_xrot);
    (void)cudaFree(d_inter); (void)cudaFree(d_partial); (void)cudaFree(d_acc_hot); (void)cudaFree(d_acc_t1); (void)cudaFree(d_acc_wmma);
    (void)cudaFree(d_su1); (void)cudaFree(d_su2); (void)cudaFree(d_lut); (void)cudaFree(d_lut_q4);
    (void)cudaFree(d_ids); (void)cudaFree(d_wts); (void)cudaFree(d_tiles); (void)cudaFree(d_meta);

    auto calc_err = [&](const float* got, size_t n, double& c_out, double& m_out) {
        double dot = 0, na = 0, nb = 0, mabs = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(got[i])) { ok = false; return; }
            dot += (double)ref[i] * got[i];
            na += (double)ref[i] * ref[i];
            nb += (double)got[i] * got[i];
            mabs = std::max(mabs, std::abs((double)ref[i] - got[i]));
        }
        c_out = (na > 0 && nb > 0) ? (dot / std::sqrt(na * nb)) : 0.0;
        m_out = mabs;
    };
    double mh = 0, mt1 = 0, mw = 0, cos_t1 = 0;
    calc_err(got_hot.data(), ref.size(), out_cos_hot, mh);
    calc_err(got_t1.data(), (size_t)L, cos_t1, mt1);
    calc_err(got_wmma.data(), ref.size(), out_cos_wmma, mw);
    out_cos_hot = std::min(out_cos_hot, cos_t1);
    out_max_abs = std::max({mh, mt1, mw});
    return ok && out_cos_hot >= 0.9995 && out_cos_wmma >= 0.9995 && out_max_abs <= 0.02;
#endif
}

bool nc_test_hip_gdp_fused_parity(double& out_max_abs, bool& out_conv_exact) {
    out_max_abs = 999.0; out_conv_exact = false;
#if !defined(__HIP_PLATFORM_AMD__)
    out_max_abs = 0.0; out_conv_exact = true;
    return true;
#else
    const int H = 24, T = 4, dq = H * 128, dk = H * 384, dv = H * 192, dg = H * 64, dd = H, db = H * 3;
    const int fused_dim = dq + dk + dv + dg + dd + db;
    auto rng_u32 = [](uint32_t& s) { s = s * 1664525u + 1013904223u; return s; };
    uint32_t st = 11223344u;
    auto rand_bf16 = [&](size_t n, float scale) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) {
            float f = ((float)(int32_t)(rng_u32(st) & 0xFFFF) / 32768.0f - 1.0f) * scale;
            uint32_t u; std::memcpy(&u, &f, 4);
            u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
            v[i] = (uint16_t)(u >> 16);
        }
        return v;
    };

    auto h_fused = rand_bf16((size_t)T * fused_dim, 0.5f);
    auto h_qw = rand_bf16((size_t)dq * 4, 0.3f);
    auto h_kw = rand_bf16((size_t)dk * 4, 0.3f);
    auto h_vw = rand_bf16((size_t)dv * 4, 0.3f);
    auto h_qst = rand_bf16((size_t)dq * 3, 0.2f);
    auto h_kst = rand_bf16((size_t)dk * 3, 0.2f);
    auto h_vst = rand_bf16((size_t)dv * 3, 0.2f);
    auto h_onw = rand_bf16((size_t)dg, 1.0f);
    std::vector<float> h_A(H, -1.0f), h_bias(H, 0.2f), h_ssm((size_t)H * 64 * 128, 0.01f);

    __nv_bfloat16 *d_fused = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_g = nullptr, *d_d = nullptr, *d_b = nullptr;
    __nv_bfloat16 *d_qc = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_o = nullptr, *d_out_ref = nullptr, *d_out_fus = nullptr;
    __nv_bfloat16 *d_qw = nullptr, *d_kw = nullptr, *d_vw = nullptr, *d_onw = nullptr;
    __nv_bfloat16 *d_qst1 = nullptr, *d_kst1 = nullptr, *d_vst1 = nullptr, *d_qst2 = nullptr, *d_kst2 = nullptr, *d_vst2 = nullptr;
    __nv_bfloat16 *d_qh1 = nullptr, *d_qh2 = nullptr;
    float *d_A = nullptr, *d_bias = nullptr, *d_ssm1 = nullptr, *d_ssm2 = nullptr, *d_sh1 = nullptr, *d_sh2 = nullptr;

    auto ca = [](auto*& p, size_t n) { (void)cudaMalloc(&p, n * sizeof(*p)); };
    ca(d_fused, T * fused_dim); ca(d_q, T * dq); ca(d_k, T * dk); ca(d_v, T * dv); ca(d_g, T * dg); ca(d_d, T * dd); ca(d_b, T * db);
    ca(d_qc, T * dq); ca(d_kc, T * dk); ca(d_vc, T * dv); ca(d_o, T * dg); ca(d_out_ref, T * dg); ca(d_out_fus, T * dg);
    ca(d_qw, dq * 4); ca(d_kw, dk * 4); ca(d_vw, dv * 4); ca(d_onw, dg);
    ca(d_qst1, dq * 3); ca(d_kst1, dk * 3); ca(d_vst1, dv * 3);
    ca(d_qst2, dq * 3); ca(d_kst2, dk * 3); ca(d_vst2, dv * 3);
    ca(d_qh1, T * dq * 3); ca(d_qh2, T * dq * 3);
    ca(d_A, H); ca(d_bias, H); ca(d_ssm1, H * 64 * 128); ca(d_ssm2, H * 64 * 128);
    ca(d_sh1, T * H * 64 * 128); ca(d_sh2, T * H * 64 * 128);

    (void)cudaMemcpy(d_fused, h_fused.data(), h_fused.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_vw, h_vw.data(), h_vw.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_onw, h_onw.data(), h_onw.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_qst1, h_qst.data(), h_qst.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_kst1, h_kst.data(), h_kst.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_vst1, h_vst.data(), h_vst.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_qst2, h_qst.data(), h_qst.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_kst2, h_kst.data(), h_kst.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_vst2, h_vst.data(), h_vst.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_A, h_A.data(), H * 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_bias, h_bias.data(), H * 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ssm1, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ssm2, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice);

    // Reference: split6 + sm86 conv + sm86 decode
    nc_split_6_bf16(d_fused, d_q, dq, d_k, dk, d_v, dv, d_g, dg, d_d, dd, d_b, db, T, 0);
    sm86::nc_gdp_conv_sm86({d_q, d_qc, d_qst1, d_qw, d_qh1}, {d_k, d_kc, d_kst1, d_kw, nullptr}, {d_v, d_vc, d_vst1, d_vw, nullptr}, T, H, 0);
    sm86::gdp::Args args{d_qc, d_kc, d_vc, d_d, d_b, d_A, d_bias, d_ssm1, d_o, T, H, -1e30f, d_sh1, d_g, d_onw, d_out_ref, 1e-5f, nullptr};
    sm86::nc_gdp_decode_sm86(args, 0);

    // Fused Wave32 GDP T=4
    hip_gdp::launch_hip_gdp_fused(d_fused, T, d_qst2, d_qw, d_kst2, d_kw, d_vst2, d_vw,
                                  d_A, d_bias, d_ssm2, d_onw, d_out_fus, H, -1e30f, 1e-5f,
                                  d_qh2, nullptr, nullptr, d_sh2, 0);
    (void)cudaDeviceSynchronize();
    bool ok = (cudaGetLastError() == cudaSuccess);

    std::vector<uint16_t> o1(T * dg), o2(T * dg), qh1(T * dq * 3), qh2(T * dq * 3);
    (void)cudaMemcpy(o1.data(), d_out_ref, o1.size() * 2, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(o2.data(), d_out_fus, o2.size() * 2, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(qh1.data(), d_qh1, qh1.size() * 2, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(qh2.data(), d_qh2, qh2.size() * 2, cudaMemcpyDeviceToHost);

    double mabs = 0.0;
    for (size_t i = 0; i < o1.size(); ++i) {
        uint32_t u1 = (uint32_t)o1[i] << 16, u2 = (uint32_t)o2[i] << 16;
        float f1, f2; std::memcpy(&f1, &u1, 4); std::memcpy(&f2, &u2, 4);
        mabs = std::max(mabs, std::abs((double)f1 - f2));
    }
    out_max_abs = mabs;
    out_conv_exact = (qh1 == qh2);

    (void)cudaFree(d_fused); (void)cudaFree(d_q); (void)cudaFree(d_k); (void)cudaFree(d_v); (void)cudaFree(d_g); (void)cudaFree(d_d); (void)cudaFree(d_b);
    (void)cudaFree(d_qc); (void)cudaFree(d_kc); (void)cudaFree(d_vc); (void)cudaFree(d_o); (void)cudaFree(d_out_ref); (void)cudaFree(d_out_fus);
    (void)cudaFree(d_qw); (void)cudaFree(d_kw); (void)cudaFree(d_vw); (void)cudaFree(d_onw);
    (void)cudaFree(d_qst1); (void)cudaFree(d_kst1); (void)cudaFree(d_vst1); (void)cudaFree(d_qst2); (void)cudaFree(d_kst2); (void)cudaFree(d_vst2);
    (void)cudaFree(d_qh1); (void)cudaFree(d_qh2); (void)cudaFree(d_A); (void)cudaFree(d_bias);
    (void)cudaFree(d_ssm1); (void)cudaFree(d_ssm2); (void)cudaFree(d_sh1); (void)cudaFree(d_sh2);

    return ok && out_max_abs <= 1e-2 && out_conv_exact;
#endif
}

}  // namespace strata::nemochonk
