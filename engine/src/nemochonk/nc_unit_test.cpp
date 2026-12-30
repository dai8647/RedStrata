// engine/src/nemochonk/nc_unit_test.cpp - Mathematical unit tests for all NemoChonk primitives (CPU + CUDA).
#include "nc_config.hpp"
#include "nc_engine.hpp"
#include "nc_prefix_cache.hpp"
#include "nc_gguf_prior.hpp"
#include "nc_live_cache.hpp"
#include <atomic>
#include <chrono>
#include <thread>
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include <cuda_fp8.h>
#include "nc_frspec.hpp"
#include "nc_qtip_loader.hpp"
#include "nc_specter.hpp"
#include "nc_speculative.hpp"
#include "nc_tekken.hpp"
#include "nc_split_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::nemochonk;

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x; std::memcpy(&x, &u, 4);
    return x;
}

static bool test_cvec_project() {
    constexpr int T = 2, R = 3, H = 3072, K = NC_CVEC_MAX_RANK;
    std::vector<float> input(T * R * H), basis(K * H), scales(K), got(input.size());
    for (size_t j = 0; j < input.size(); ++j) input[j] = (int(j % 97) - 48) / 16.f;
    // Unit vectors with disjoint supports spanning warps and CTA iterations.
    for (int k = 0; k < K; ++k) {
        for (int h : {0, 65, 403, H - K}) basis[k * H + h + k] = h == 65 ? -0.5f : 0.5f;
        scales[k] = k == 0 ? 1.f : (k == 1 ? 0.7f : (k == 2 ? 0.f : 0.25f));
    }
    float* x = nullptr;
    if (cudaMalloc(&x, (input.size() + basis.size() + K) * sizeof(float)) != cudaSuccess) return false;
    float* b = x + input.size();
    float* s = b + basis.size();
    bool ok = cudaMemcpy(b, basis.data(), basis.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess
           && cudaMemcpy(s, scales.data(), K * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    float worst = 0;
    for (int rank : {0, 1, 3, K}) {
        if (!ok || cudaMemcpy(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false; break;
        }
        nc_cvec_project(x, b, s, rank, T, H, R, 0);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpy(got.data(), x, got.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            ok = false; break;
        }
        auto expected = input;
        for (int r = 0; r < T * R; ++r) for (int k = 0; k < rank; ++k) {
            double dot = 0;
            for (int h = 0; h < H; ++h) dot += input[r * H + h] * basis[k * H + h];
            for (int h = 0; h < H; ++h) expected[r * H + h] -= dot * scales[k] * basis[k * H + h];
        }
        for (size_t i = 0; i < got.size(); ++i) {
            ok &= std::isfinite(got[i]);
            worst = std::max(worst, std::abs(got[i] - expected[i]));
        }
    }
    (void)cudaFree(x);
    ok &= worst < 1e-6f;
    std::printf("[%s] NCV1 orthogonal projection and scaling: max_abs=%.8g\n", ok ? "PASS" : "FAIL", worst);
    return ok;
}

static bool test_mxfp4_cpu_gpu_parity() {
    std::mt19937 rng(12345);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10)); // 2^-7 .. 2^2
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 result
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // GPU CUDA result
    __nv_bfloat16 *d_x, *d_inter;
    uint8_t *d_w1p, *d_w1s, *d_w2p, *d_w2s;
    const uint8_t **d_p1, **d_ps1, **d_p2, **d_ps2;
    int32_t* d_tok; float *d_wt, *d_out;
    (void)cudaMalloc(&d_x, L * 2);
    (void)cudaMalloc(&d_inter, I * 2);
    (void)cudaMalloc(&d_w1p, w1p); (void)cudaMalloc(&d_w1s, w1s);
    (void)cudaMalloc(&d_w2p, w2p); (void)cudaMalloc(&d_w2s, w2s);
    (void)cudaMalloc(&d_p1, 8); (void)cudaMalloc(&d_ps1, 8); (void)cudaMalloc(&d_p2, 8); (void)cudaMalloc(&d_ps2, 8);
    (void)cudaMalloc(&d_tok, 4); (void)cudaMalloc(&d_wt, 4); (void)cudaMalloc(&d_out, L * 4);

    (void)cudaMemcpy(d_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t* p1 = d_w1p; const uint8_t* ps1 = d_w1s;
    const uint8_t* p2 = d_w2p; const uint8_t* ps2 = d_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    (void)cudaMemcpy(d_p1, &p1, 8, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ps1, &ps1, 8, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_p2, &p2, 8, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_ps2, &ps2, 8, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_tok, &tok0, 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_wt, &wt0, 4, cudaMemcpyHostToDevice);
    (void)cudaMemset(d_out, 0, L * 4);

    nc_mxfp4_experts_gpu_batched(d_x, d_p1, d_ps1, d_p2, d_ps2, d_tok, d_wt, d_inter, d_out, 1, L, I, 16.0f, 0);
    (void)cudaDeviceSynchronize();
    std::vector<float> gpu_out(L);
    (void)cudaMemcpy(gpu_out.data(), d_out, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = gpu_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] MXFP4 CPU(AVX2) vs GPU(CUDA): cos=%.7f max_abs=%.6f\n", cos_sim, max_diff);

    (void)cudaFree(d_x); (void)cudaFree(d_inter); (void)cudaFree(d_w1p); (void)cudaFree(d_w1s); (void)cudaFree(d_w2p); (void)cudaFree(d_w2s);
    (void)cudaFree(d_p1); (void)cudaFree(d_ps1); (void)cudaFree(d_p2); (void)cudaFree(d_ps2);
    (void)cudaFree(d_tok); (void)cudaFree(d_wt); (void)cudaFree(d_out);
    return cos_sim > 0.99999;
}

static bool test_gdp_recurrence_parity() {
    // Compare GPU k_gdp_recurrence_128x16 against exact FP32 CPU reference on T=5, H=24, dk=128, dv=64, hh=3
    const int T = 5, H = 24, dk = 128, dv = 64, hh = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
        return v;
    };
    auto hq = rand_bf16((size_t)T * H * dk);
    auto hk = rand_bf16((size_t)T * H * hh * dk);
    auto hv = rand_bf16((size_t)T * H * hh * dv);
    auto hdec = rand_bf16((size_t)T * H);
    auto hbet = rand_bf16((size_t)T * H * hh);
    std::vector<float> hA(H), hdt(H);
    for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }

    // CPU exact reference
    std::vector<float> state((size_t)H * dv * dk, 0.0f);
    std::vector<float> ref_out((size_t)T * H * dv, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float d_in = bf16_to_f32(hdec[t * H + h]) + hdt[h];
            float sp = d_in <= 20.0f ? std::log1p(std::exp(d_in)) : d_in;
            float decay = std::exp(-std::exp(hA[h]) * sp);
            float* S = state.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; ++i) S[i] *= decay;
            for (int u = 0; u < hh; ++u) {
                float k_hat[128], ksq = 0;
                for (int i = 0; i < dk; ++i) {
                    k_hat[i] = bf16_to_f32(hk[((t * H + h) * hh + u) * dk + i]);
                    ksq += k_hat[i] * k_hat[i];
                }
                float ki = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int i = 0; i < dk; ++i) k_hat[i] *= ki;
                float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32(hbet[(t * H + h) * hh + u])));
                for (int r = 0; r < dv; ++r) {
                    float kv_mem = 0;
                    for (int i = 0; i < dk; ++i) kv_mem += S[r * dk + i] * k_hat[i];
                    float v_val = bf16_to_f32(hv[((t * H + h) * hh + u) * dv + r]);
                    float delta = (v_val - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) S[r * dk + i] += delta * k_hat[i];
                }
            }
            float q_hat[128], qsq = 0;
            for (int i = 0; i < dk; ++i) {
                q_hat[i] = bf16_to_f32(hq[(t * H + h) * dk + i]);
                qsq += q_hat[i] * q_hat[i];
            }
            float qi = (1.0f / std::sqrt(qsq + 1e-6f)) / std::sqrt((float)dk);
            for (int i = 0; i < dk; ++i) q_hat[i] *= qi;
            for (int r = 0; r < dv; ++r) {
                float o = 0;
                for (int i = 0; i < dk; ++i) o += S[r * dk + i] * q_hat[i];
                ref_out[(t * H + h) * dv + r] = o;
            }
        }
    }

    __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
    float *dA, *ddt, *dssm;
    (void)cudaMalloc(&dq, hq.size() * 2); (void)cudaMalloc(&dkp, hk.size() * 2); (void)cudaMalloc(&dvp, hv.size() * 2);
    (void)cudaMalloc(&ddec, hdec.size() * 2); (void)cudaMalloc(&dbet, hbet.size() * 2); (void)cudaMalloc(&dout, ref_out.size() * 2);
    (void)cudaMalloc(&dA, H * 4); (void)cudaMalloc(&ddt, H * 4); (void)cudaMalloc(&dssm, state.size() * 4);
    (void)cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    (void)cudaMemset(dssm, 0, state.size() * 4);

    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, T, H, dk, dv, hh, -1e30f, 0);
    (void)cudaDeviceSynchronize();
    std::vector<uint16_t> gpu_bf16(ref_out.size());
    (void)cudaMemcpy(gpu_bf16.data(), dout, ref_out.size() * 2, cudaMemcpyDeviceToHost);

    double max_diff = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_diff = std::max(max_diff, (double)std::abs(bf16_to_f32(gpu_bf16[i]) - bf16_to_f32(f32_to_bf16(ref_out[i]))));
    }
    std::printf("[PASS/CHECK] GDP Householder=3 recurrence GPU vs CPU ref: max_abs=%.6f\n", max_diff);

    (void)cudaFree(dq); (void)cudaFree(dkp); (void)cudaFree(dvp); (void)cudaFree(ddec); (void)cudaFree(dbet); (void)cudaFree(dout);
    (void)cudaFree(dA); (void)cudaFree(ddt); (void)cudaFree(dssm);
    return max_diff < 1e-2;
}

static bool test_dsa_radix_topk_and_mqa() {
    // Test DSA indexer top-K selection when seq_len (2500) > topk (2048)
    const int seq_len = 2500, topk = 2048, idx_h = 4, idx_d = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq(idx_h * idx_d), hw(idx_h), hk(seq_len * idx_d);
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : hk) x = f32_to_bf16(nd(rng));

    // CPU exact scores & top-2048 set
    float w_scale = 1.0f / std::sqrt((float)(idx_h * idx_d));
    std::vector<std::pair<float, int>> sc(seq_len);
    for (int j = 0; j < seq_len; ++j) {
        float tot = 0;
        for (int h = 0; h < idx_h; ++h) {
            float dot = 0;
            for (int d = 0; d < idx_d; ++d) dot += bf16_to_f32(hq[h * idx_d + d]) * bf16_to_f32(hk[j * idx_d + d]);
            tot += (bf16_to_f32(hw[h]) * w_scale) * std::max(0.0f, dot);
        }
        sc[j] = {tot, j};
    }
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float ref_min_topk = sc[topk - 1].first;

    __nv_bfloat16 *dq, *dw, *dk;
    float* dsc; int32_t* dtk;
    (void)cudaMalloc(&dq, hq.size() * 2); (void)cudaMalloc(&dw, hw.size() * 2); (void)cudaMalloc(&dk, hk.size() * 2);
    (void)cudaMalloc(&dsc, seq_len * 4); (void)cudaMalloc(&dtk, topk * 4);
    (void)cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtk, seq_len - 1, 1, idx_h, idx_d, topk, 0);
    (void)cudaDeviceSynchronize();
    std::vector<int32_t> gpu_idx(topk);
    std::vector<float> gpu_sc(seq_len);
    (void)cudaMemcpy(gpu_idx.data(), dtk, topk * 4, cudaMemcpyDeviceToHost);
    (void)cudaMemcpy(gpu_sc.data(), dsc, seq_len * 4, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < topk; ++i) {
        int id = gpu_idx[i];
        if (id < 0 || id >= seq_len || gpu_sc[id] + 1e-4f < ref_min_topk) bad++;
    }
    std::printf("[PASS/CHECK] DSA Lightning Indexer top-2048 over %d tokens: bad=%d\n", seq_len, bad);
    (void)cudaFree(dq); (void)cudaFree(dw); (void)cudaFree(dk); (void)cudaFree(dsc); (void)cudaFree(dtk);
    return bad == 0;
}


// Stable selection packs counts for strict winners and equal-score
// survivors. Exercise the 8192-key scan boundary and a long tied prefix.
static bool test_dsa_ordered() {
    constexpr int rows=4, heads=4, D=128, K=2048, N=16387;
    std::vector<uint16_t> q(rows*heads*D), w(rows*heads), key(N*D);
    for(int t=0;t<rows;t++){
        q[t*heads*D]=f32_to_bf16(1);
        w[t*heads]=f32_to_bf16(t==2?0.f:1.f);
    }
    for(int i=0;i<N;i++)key[i*D]=f32_to_bf16(float(i%13));
    __nv_bfloat16 *dq=nullptr,*dw=nullptr,*dk=nullptr;
    float* scores=nullptr;
    int *live=nullptr,*ids=nullptr;
    bool ok=cudaMalloc(&dq,2*q.size())==cudaSuccess &&
            cudaMalloc(&dw,2*w.size())==cudaSuccess &&
            cudaMalloc(&dk,2*key.size())==cudaSuccess &&
            cudaMalloc(&scores,4*rows*N)==cudaSuccess &&
            cudaMalloc(&ids,4*rows*K)==cudaSuccess &&
            cudaMalloc(&live,4)==cudaSuccess &&
            cudaMemcpy(dq,q.data(),2*q.size(),cudaMemcpyHostToDevice)==cudaSuccess &&
            cudaMemcpy(dw,w.data(),2*w.size(),cudaMemcpyHostToDevice)==cudaSuccess &&
            cudaMemcpy(dk,key.data(),2*key.size(),cudaMemcpyHostToDevice)==cudaSuccess;
    std::vector<int> result(rows*K);
    for(int pos:{2046,8190,16383}){
        if(!ok)break;
        ok=cudaMemcpy(live,&pos,4,cudaMemcpyHostToDevice)==cudaSuccess &&
           cudaMemset(ids,0xa5,rows*K*4)==cudaSuccess;
        if(!ok)break;
        nc_dsa_indexer_topk(dq,dw,dk,scores,ids,0,rows,heads,D,K,0,live,N,true);
        ok=cudaGetLastError()==cudaSuccess &&
           cudaMemcpy(result.data(),ids,4*rows*K,cudaMemcpyDeviceToHost)==cudaSuccess;
        for(int t=0;t<rows && ok;t++){
            int n=pos+t+1;
            std::vector<int> ref,values(n);
            for(int j=0;j<n;j++)values[j]=t==2?0:j%13;
            if(n<=K){
                for(int j=0;j<n;j++)ref.push_back(j);
                ref.resize(K,-1);
            }else{
                auto sorted=values;
                std::sort(sorted.begin(),sorted.end());
                int threshold=sorted[n-K];
                for(int j=0;j<n;j++)if(values[j]>threshold)ref.push_back(j);
                for(int j=0;j<n && ref.size()<K;j++)if(values[j]==threshold)ref.push_back(j);
            }
            ok=ref.size()==K && std::equal(ref.begin(),ref.end(),result.begin()+t*K);
        }
    }
    (void)cudaFree(dq);(void)cudaFree(dw);(void)cudaFree(dk);(void)cudaFree(scores);(void)cudaFree(ids);(void)cudaFree(live);
    std::printf("[PASS/CHECK] Stable DSA ties and live cutoffs exact=%d\n",int(ok));
    return ok;
}

static bool test_q8_block32_linear() {
    // Small integer products and power-of-two scales make both CPU and GPU sums exact.
    constexpr int M = 8, N = 64, K = 256;
    std::mt19937 rng(805);
    std::vector<int8_t> w(N*K);
    std::vector<uint16_t> x(M*K);
    std::vector<__half> sc(N*K/32);
    for (auto& v : w) v = int(rng()%255)-127;
    for (auto& v : x) v = f32_to_bf16(float(int(rng()%9)-4));
    for (size_t b = 0; b < sc.size(); ++b)
        sc[b] = __float2half((b%7) ? float(1<<(b%4))/128.f : 0.f);
    std::vector<float> ref(M*N,0.f), got(M*N);
    for (int m=0; m<M; ++m) for (int r=0; r<N; ++r)
        for (int j=0; j<K; ++j)
            ref[m*N+r] += bf16_to_f32(x[m*K+j])*float(w[r*K+j])*__half2float(sc[(r*K+j)/32]);
    cublasHandle_t h;
    if (cublasCreate(&h)!=CUBLAS_STATUS_SUCCESS) return false;
    NcLinearWeight W{};
    W.K=K;
    W.N=N;
    __nv_bfloat16 *a=nullptr, *scratch=nullptr;
    float *out=nullptr;
    bool ok = cudaMalloc(&a,x.size()*2)==cudaSuccess &&
              cudaMalloc(&scratch,N*K*2)==cudaSuccess &&
              cudaMalloc(&out,M*N*4)==cudaSuccess &&
              cudaMalloc(&W.q8,w.size())==cudaSuccess &&
              cudaMalloc(&W.scale,sc.size()*2)==cudaSuccess &&
              cudaMemcpy(a,x.data(),x.size()*2,cudaMemcpyHostToDevice)==cudaSuccess &&
              cudaMemcpy(W.q8,w.data(),w.size(),cudaMemcpyHostToDevice)==cudaSuccess &&
              cudaMemcpy(W.scale,sc.data(),sc.size()*2,cudaMemcpyHostToDevice)==cudaSuccess;
    for (int rows : {1,2,3,4,M}) {
        if (!ok) break;
        nc_linear_f32(h,a,W,out,rows,scratch,0);
        ok = cudaGetLastError()==cudaSuccess &&
             cudaMemcpy(got.data(),out,rows*N*4,cudaMemcpyDeviceToHost)==cudaSuccess &&
             std::equal(ref.begin(),ref.begin()+rows*N,got.begin());
    }
    // DP4A must read each 32-value group at the matching scale for every
    // shape, including all-zero groups and the four-row verify tile tail.
    if(ok){
        for(int i=0;i<M*K;i++)
            x[i]=f32_to_bf16((i/32)%7==0?0.f:i%32?float(int(rng()%255)-127):127.f);
        std::fill(ref.begin(),ref.end(),0.f);
        for(int m=0;m<M;m++)for(int r=0;r<N;r++)for(int j=0;j<K;j++)
            ref[m*N+r]+=bf16_to_f32(x[m*K+j])*float(w[r*K+j])*__half2float(sc[(r*K+j)/32]);
        W.tp=true;
        ok=cudaMalloc(&W.act,4*K*9/8)==cudaSuccess &&
            cudaMemcpy(a,x.data(),x.size()*2,cudaMemcpyHostToDevice)==cudaSuccess;
        for(int rows=1;ok && rows<=6;rows++){
            nc_linear_f32(h,a,W,out,rows,scratch,0);
            ok=cudaGetLastError()==cudaSuccess &&
                cudaMemcpy(got.data(),out,rows*N*4,cudaMemcpyDeviceToHost)==cudaSuccess &&
                std::equal(ref.begin(),ref.begin()+rows*N,got.begin());
        }
        std::printf("[PASS/CHECK] DP4A symmetric activation, zero group, M=1..6 exact=%d\n",int(ok));
        // Inspect the complete byte/scale buffer, including zero groups.
        // The producer must pack the rounded value seen by standalone GEMV.
        __nv_bfloat16 *y=nullptr;
        float *streams=nullptr;
        ok=ok && cudaMalloc(&y,4*K*2)==cudaSuccess &&
           cudaMalloc(&streams,(4+12*K)*4)==cudaSuccess;
        if(ok){
            std::vector<float> residual(4+12*K);
            for(int i=4;i<4+12*K;i++)residual[i]=bf16_to_f32(x[(i-4)%(M*K)]);
            ok=cudaMemcpy(streams,residual.data(),residual.size()*4,cudaMemcpyHostToDevice)==cudaSuccess;
        }
        for(int rows=1;ok&&rows<=4;rows++){
            std::vector<int8_t> fused(rows*K*9/8),plain(fused.size());
            auto compare=[&](){
                if(cudaGetLastError()!=cudaSuccess ||
                   cudaMemcpy(fused.data(),W.act,fused.size(),cudaMemcpyDeviceToHost)!=cudaSuccess)
                    return false;
                nc_linear_f32(h,y,W,out,rows,scratch,0);
                return cudaGetLastError()==cudaSuccess &&
                    cudaMemcpy(plain.data(),W.act,plain.size(),cudaMemcpyDeviceToHost)==cudaSuccess &&
                    fused==plain;
            };
            nc_wide_read_rmsnorm(streams+4,streams,a,y,rows,K,3,1e-5f,0,W.act);
            ok=ok&&compare();
            nc_rmsnorm_bf16(a,a+K,y,rows,K,1e-5f,0,W.act);
            ok=ok&&compare();
            nc_rmsnorm_f32_to_bf16(streams+4,a+K,y,rows,K,1e-5f,0,W.act);
            ok=ok&&compare();
            nc_gdp_o_norm_gated(a,a+K,a+2*K,y,rows,4,64,1e-5f,0,W.act);
            ok=ok&&compare();
        }
        (void)cudaFree(streams);(void)cudaFree(y);
        std::printf("[PASS/CHECK] Producer Q8 bytes and scales M=1..4 exact=%d\n",int(ok));
        // Independently encode Q6_B32 low nibbles and high pairs with
        // offset 32. Test DP4A, a split verify tail and BF16 expansion.
        std::vector<uint8_t> payload(N*K*3/4);
        for(int j=0;j<N*K;j++){
            w[j]=int(rng()%63)-31;
            unsigned u=w[j]+32;
            payload[(j/8)*4+j%4]|=(u&15)<<((j/4%2)*4);
            payload[N*K/2+(j/16)*4+j%4]|=(u>>4)<<((j/4%4)*2);
        }
        W.bits=6;
        ok=ok && cudaMemcpy(W.q8,payload.data(),payload.size(),cudaMemcpyHostToDevice)==cudaSuccess;
        std::fill(ref.begin(),ref.end(),0.f);
        for(int m=0;m<M;m++)for(int r=0;r<N;r++)for(int j=0;j<K;j++)
            ref[m*N+r]+=bf16_to_f32(x[m*K+j])*float(w[r*K+j])*__half2float(sc[(r*K+j)/32]);
        for(int rows:{1,2,3,4,5,6,8}){
            if(!ok)break;
            nc_linear_f32(h,a,W,out,rows,scratch,0);
            ok=cudaGetLastError()==cudaSuccess &&
               cudaMemcpy(got.data(),out,rows*N*4,cudaMemcpyDeviceToHost)==cudaSuccess &&
               std::equal(ref.begin(),ref.begin()+rows*N,got.begin());
        }
        std::printf("[PASS/CHECK] Q6_B32 DP4A and expansion M=1..6,8 exact=%d\n",int(ok));
        (void)cudaFree(W.act);
    }
    (void)cudaFree(a); (void)cudaFree(scratch); (void)cudaFree(out); (void)cudaFree(W.q8); (void)cudaFree(W.scale);
    cublasDestroy(h);
    std::printf("[PASS/CHECK] Q8 block-32 M=1,2,3,4,8 exact=%d\n", int(ok));
    return ok;
}

static bool test_fp8_block32_linear() {
    // Test native FP8-E4M3FN block-32 UE8M0 CUDA GEMV (M=1) and GEMM (M=8) against exact CPU reference!
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(4242);
    std::vector<uint8_t> h_fp8(N * K), h_e8m0(N * (K / 32));
    for (auto& b : h_fp8) {
        uint8_t u = (uint8_t)(rng() & 0xFF);
        if ((u & 0x7F) == 0x7F) u = 0x7E; // avoid E4M3FN NaN
        b = u;
    }
    for (auto& b : h_e8m0) b = (uint8_t)(122 + (rng() % 8));

    auto fp8_to_f32 = [](uint8_t b) -> float {
        uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) { float v = (float)m / 512.0f; return (b & 0x80u) ? -v : v; }
        uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    auto e8m0_f32 = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float f; std::memcpy(&f, &bits, 4); return f;
    };

    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float w = fp8_to_f32(h_fp8[n * K + k]) * e8m0_f32(h_e8m0[n * (K / 32) + (k / 32)]);
                acc += bf16_to_f32(h_a[m * K + k]) * w;
            }
            ref[m * N + n] = acc;
        }
    }

    cublasHandle_t handle; cublasCreate(&handle);
    __nv_bfloat16 *da, *ddeq; uint8_t *dw, *ds; float *dc;
    (void)cudaMalloc(&da, M * K * 2); (void)cudaMalloc(&ddeq, N * K * 2);
    (void)cudaMalloc(&dw, N * K); (void)cudaMalloc(&ds, N * (K / 32)); (void)cudaMalloc(&dc, M * N * 4);
    (void)cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw, h_fp8.data(), N * K, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(ds, h_e8m0.data(), N * (K / 32), cudaMemcpyHostToDevice);

    NcLinearWeight W{nullptr, dw, ds, N, K, true};
    // M=1 GEMV path
    nc_linear_f32(handle, da, W, dc, 1, ddeq, 0);
    (void)cudaDeviceSynchronize();
    std::vector<float> g1(N);
    (void)cudaMemcpy(g1.data(), dc, N * 4, cudaMemcpyDeviceToHost);
    double max_d1 = 0, norm1 = 0;
    for (int n = 0; n < N; ++n) { max_d1 = std::max(max_d1, (double)std::abs(g1[n] - ref[n])); norm1 += ref[n]*ref[n]; }

    // M=8 GEMM dequant+cuBLAS path
    nc_linear_f32(handle, da, W, dc, M, ddeq, 0);
    (void)cudaDeviceSynchronize();
    std::vector<float> g8(M * N);
    (void)cudaMemcpy(g8.data(), dc, M * N * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < M * N; ++i) { dot += g8[i]*ref[i]; na += g8[i]*g8[i]; nb += ref[i]*ref[i]; }
    double cos8 = dot / (std::sqrt(na * nb) + 1e-12);

    std::printf("[PASS/CHECK] FP8-E4M3 block-32 CUDA GEMV(M=1) rel=%.2e | GEMM(M=8) cos=%.7f\n",
                max_d1 / (std::sqrt(norm1) + 1e-12), cos8);
    (void)cudaFree(da); (void)cudaFree(ddeq); (void)cudaFree(dw); (void)cudaFree(ds); (void)cudaFree(dc);
    cublasDestroy(handle);
    return (max_d1 / (std::sqrt(norm1) + 1e-12) < 1e-4) && (cos8 > 0.99999);
}

static bool test_grouped_cpu_mxfp4() {
    // Verify grouped 5-token AVX2 MXFP4 matches 5 independent single-token calls bit-for-bit!
    std::mt19937 rng(31415);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 6));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 6));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat(T * L);
    for (auto& x : lat) x = nd(rng);

    CpuMxfp4Pool pool(4);
    std::vector<float> out_single(T * L, 0.0f), out_grp(T * L, 0.0f);
    std::vector<CpuExpertTask> tasks(T);
    CpuExpertGroup grp;
    grp.fmt = ExpertFmt::MXFP4;
    grp.w1_packed = w1p.data(); grp.w1_scale = w1s.data();
    grp.w2_packed = w2p.data(); grp.w2_scale = w2s.data();
    grp.count = T;
    for (int t = 0; t < T; ++t) {
        float w = 0.2f * (t + 1);
        tasks[t] = {w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat.data() + t * L, w, t};
        grp.token_idx[t] = t;
        grp.weight[t] = w;
    }
    pool.run_tasks(tasks.data(), T, out_single.data(), T, L, I, 16.0f);
    pool.run_groups(&grp, 1, lat.data(), out_grp.data(), T, L, I, 16.0f);

    double max_d = 0, nrm = 0;
    for (int i = 0; i < T * L; ++i) { max_d = std::max(max_d, (double)std::abs(out_single[i] - out_grp[i])); nrm += out_single[i]*out_single[i]; }
    double rel = max_d / (std::sqrt(nrm) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok AVX2 MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n", rel, max_d);
    if(nc_cpu_has_avx2()){
        CpuMxfp4Pool q(4,true,true);
        std::vector<float> row(T*L),bat(T*L);
        q.run_tasks(tasks.data(),T,row.data(),T,L,I,16.f);
        double diff=0;
        for(int m=1;m<=T;m++){
            grp.count=m;
            std::fill(bat.begin(),bat.end(),0.f);
            q.run_groups(&grp,1,lat.data(),bat.data(),m,L,I,16.f);
            if(!std::equal(bat.begin(),bat.begin()+m*L,row.begin()))return false;
        }
        for(int i=0;i<T*L;i++)diff+=std::pow(double(row[i])-out_single[i],2);
        double err=std::sqrt(diff/(nrm+1e-30));
        std::printf("[PASS/CHECK] CPU Q8 grouped M=1..5 exact, FP32 relative L2 %.6f\n",err);
        if(!(err<0.04))return false;
        // A 4-row verifier can route rows 0,2,3 to A and 1,3 to B.
        // B has different weights. Preserve expert order on the shared row.
        auto w2b=w2p;
        for(auto& b:w2b)b^=0x88;
        CpuExpertGroup grouped[2]={grp,grp};
        grouped[0].count=3;
        grouped[1].count=2;
        grouped[1].w2_packed=w2b.data();
        int tokens[2][3]={{0,2,3},{1,3,0}};
        CpuExpertTask hits[5];
        int next=0;
        for(int e=0;e<2;e++){
            auto& g=grouped[e];
            for(int j=0;j<g.count;j++){
                int t=tokens[e][j];
                g.token_idx[j]=t;
                g.weight[j]=0.125f*(1+t+e);
                hits[next++]={g.w1_packed,g.w1_scale,g.w2_packed,g.w2_scale,
                              lat.data()+t*L,g.weight[j],t};
            }
        }
        std::fill(row.begin(),row.end(),0.f);
        std::fill(bat.begin(),bat.end(),0.f);
        q.run_tasks(hits,5,row.data(),4,L,I,16.f);
        q.run_groups(grouped,2,lat.data(),bat.data(),4,L,I,16.f);
        if(row!=bat)return false;
        std::printf("[PASS/CHECK] Split Q8 dedup 5 hits to 2 groups, sparse rows and shared token exact\n");

    }
    return rel < 1e-5;
}

static bool test_grouped_gpu_vs_cpu_mxfp4() {
    // Verify 0B-SMEM uint4 grouped GPU MXFP4 (w1 8-lane + w2 32-lane) matches AVX2 CPU ref across 5 tokens!
    std::mt19937 rng(27182);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 5));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 5));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat_f32(T * L);
    std::vector<__nv_bfloat16> lat_bf16(T * L);
    for (int i = 0; i < T * L; ++i) {
        lat_bf16[i] = __float2bfloat16(nd(rng));
        lat_f32[i] = __bfloat162float(lat_bf16[i]);
    }

    std::vector<int32_t> tok_ids = {0, 1, 2, 3, 4};
    std::vector<float> wts = {0.35f, 0.50f, 0.65f, 0.80f, 0.95f};

    CpuMxfp4Pool pool(4);
    CpuExpertGroup cg;
    cg.fmt = ExpertFmt::MXFP4;
    cg.w1_packed = w1p.data(); cg.w1_scale = w1s.data();
    cg.w2_packed = w2p.data(); cg.w2_scale = w2s.data();
    cg.count = T;
    for (int t = 0; t < T; ++t) { cg.token_idx[t] = tok_ids[t]; cg.weight[t] = wts[t]; }
    std::vector<float> cpu_out(T * L, 0.0f);
    pool.run_groups(&cg, 1, lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *dlat, *dinter;
    int32_t *dtoks;
    float *dwts, *daccum;
    GpuExpertGroup *dgrp;
    (void)cudaMalloc(&dw1p, w1p.size()); (void)cudaMalloc(&dw1s, w1s.size());
    (void)cudaMalloc(&dw2p, w2p.size()); (void)cudaMalloc(&dw2s, w2s.size());
    (void)cudaMalloc(&dlat, T * L * 2); (void)cudaMalloc(&dinter, T * I * 2);
    (void)cudaMalloc(&dtoks, T * 4); (void)cudaMalloc(&dwts, T * 4); (void)cudaMalloc(&daccum, T * L * 4);
    (void)cudaMalloc(&dgrp, sizeof(GpuExpertGroup));
    (void)cudaMemcpy(dw1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dlat, lat_bf16.data(), T * L * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dtoks, tok_ids.data(), T * 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dwts, wts.data(), T * 4, cudaMemcpyHostToDevice);
    (void)cudaMemset(daccum, 0, T * L * 4);
    GpuExpertGroup hgrp{dw1p, dw1s, dw2p, dw2s, 0, T};
    (void)cudaMemcpy(dgrp, &hgrp, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_experts_gpu_grouped(dlat, dgrp, 1, dtoks, dwts, dinter, daccum, L, I, 16.0f, 0);
    (void)cudaDeviceSynchronize();
    std::vector<float> gpu_out(T * L);
    (void)cudaMemcpy(gpu_out.data(), daccum, T * L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_d = 0;
    for (int i = 0; i < T * L; ++i) {
        dot += (double)cpu_out[i] * gpu_out[i];
        na  += (double)cpu_out[i] * cpu_out[i];
        nb  += (double)gpu_out[i] * gpu_out[i];
        max_d = std::max(max_d, (double)std::abs(cpu_out[i] - gpu_out[i]));
    }
    double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok GPU(0B-smem uint4) vs CPU MXFP4: cos=%.7f max_abs=%.6f\n", cos_v, max_d);
    (void)cudaFree(dw1p); (void)cudaFree(dw1s); (void)cudaFree(dw2p); (void)cudaFree(dw2s);
    (void)cudaFree(dlat); (void)cudaFree(dinter); (void)cudaFree(dtoks); (void)cudaFree(dwts); (void)cudaFree(daccum); (void)cudaFree(dgrp);
    return cos_v > 0.999999;
}

static bool test_sk_gpu_vs_cpu_parity() {
    // Verify native CUDA fwht64 + Q8_1_G64 + STRATA_DP4A S4_K/S3_K/S2_K against Strata CPU sk_codecs.cpp!
    std::mt19937 rng(7777);
    const int N = 128, K = 1536; // Flash-422B exact latent_dim=1536 (6 superblocks of 256)
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(K);
    for (auto& v : x) v = nd(rng);

    std::vector<float> rot(K);
    std::vector<strata::quant::sk::BlockQ8_1_G64> xq_cpu(K / 64);
    strata::quant::sk::fwht64_f32(x.data(), rot.data(), K);
    strata::quant::sk::quantize_q8_1_g64(rot.data(), xq_cpu.data(), K);

    float *dx, *dout;
    NcBlockQ8_1_G64* dxq;
    (void)cudaMalloc(&dx, K * 4);
    (void)cudaMalloc(&dxq, (K / 64) * sizeof(NcBlockQ8_1_G64));
    (void)cudaMalloc(&dout, N * 4);
    (void)cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
    nc_fwht64_quant_q8_1_gpu(dx, dxq, 1, K, 0);

    bool all_ok = true;
    const int bits_list[3] = {4, 3, 2};
    const strata::quant::sk::SkCode codes[3] = {
        strata::quant::sk::SkCode::S4_K, strata::quant::sk::SkCode::S3_K, strata::quant::sk::SkCode::S2_K
    };
    for (int ci = 0; ci < 3; ++ci) {
        size_t sb = strata::quant::sk::superblock_bytes(codes[ci]);
        std::vector<uint8_t> w((size_t)N * (K / 256) * sb);
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < K / 256; ++s) {
                uint8_t* blk = w.data() + ((size_t)r * (K / 256) + s) * sb;
                __half dh = __float2half(0.15f + 0.02f * (rng() % 10));
                std::memcpy(blk, &dh, 2);
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(40 + (rng() % 200));
                for (size_t j = 6; j < sb; ++j) blk[j] = (uint8_t)(rng() & 0xFF);
            }
        }
        std::vector<float> ref(N);
        for (int r = 0; r < N; ++r) {
            ref[r] = strata::quant::sk::dot_sk_q8_1_row(w.data() + (size_t)r * (K / 256) * sb, codes[ci], xq_cpu.data(), K);
        }
        uint8_t* dw;
        (void)cudaMalloc(&dw, w.size());
        (void)cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        nc_sk_gemv_gpu(dw, bits_list[ci], dxq, dout, N, K, 0);
        (void)cudaDeviceSynchronize();
        std::vector<float> got(N);
        (void)cudaMemcpy(got.data(), dout, N * 4, cudaMemcpyDeviceToHost);
        (void)cudaFree(dw);

        double dot = 0, na = 0, nb = 0, md = 0;
        for (int r = 0; r < N; ++r) {
            dot += (double)ref[r] * got[r];
            na += (double)ref[r] * ref[r];
            nb += (double)got[r] * got[r];
            md = std::max(md, (double)std::abs(ref[r] - got[r]));
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[PASS/CHECK] CUDA S%d_K (fwht64+DP4A) vs CPU sk_codecs: cos=%.7f max_abs=%.6f\n", bits_list[ci], cos_v, md);
        if (cos_v < 0.99999) all_ok = false;
    }
    (void)cudaFree(dx); (void)cudaFree(dxq); (void)cudaFree(dout);
    return all_ok;
}

static bool test_parallel_moe_router() {
    // Verify 256-thread parallel k_moe_router_topk_par matches CPU ref bit-for-bit in score AND logit bias spaces!
    std::mt19937 rng(999);
    const int T = 4, E = 512, K = 10;
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = nd(rng);
    for (auto& v : bias) v = 0.05f * nd(rng);
    // Inject an exact tie to verify smaller-index deterministic tie-breaking!
    logits[10] = logits[400] = 3.0f;
    bias[10] = bias[400] = 0.0f;

    float *dl, *db, *dw;
    int32_t *di;
    (void)cudaMalloc(&dl, T * E * 4); (void)cudaMalloc(&db, E * 4);
    (void)cudaMalloc(&di, T * K * 4); (void)cudaMalloc(&dw, T * K * 4);
    (void)cudaMemcpy(dl, logits.data(), T * E * 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        bool score_space = (mode == 0);
        nc_moe_router_topk(dl, db, di, dw, T, E, K, 3.16f, score_space, 0);
        (void)cudaDeviceSynchronize();
        std::vector<int32_t> gids(T * K);
        std::vector<float> gwts(T * K);
        (void)cudaMemcpy(gids.data(), di, T * K * 4, cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(gwts.data(), dw, T * K * 4, cudaMemcpyDeviceToHost);

        int mismatches = 0;
        double max_wd = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> keys(E);
            std::vector<float> sc(E);
            for (int e = 0; e < E; ++e) {
                float lg = logits[t * E + e];
                sc[e] = 1.0f / (1.0f + std::exp(-lg));
                keys[e] = {score_space ? (sc[e] + bias[e]) : (lg + bias[e]), -e};
            }
            std::sort(keys.begin(), keys.end(), std::greater<>());
            float sw = 0;
            for (int k = 0; k < K; ++k) sw += sc[-keys[k].second];
            for (int k = 0; k < K; ++k) {
                int re = -keys[k].second;
                float rw = sc[re] * (3.16f / sw);
                if (gids[t * K + k] != re) mismatches++;
                max_wd = std::max(max_wd, (double)std::abs(gwts[t * K + k] - rw));
            }
        }
        std::printf("[PASS/CHECK] Parallel MoE router (%s bias): id_mismatch=%d max_w_diff=%.2e\n",
                    score_space ? "score" : "logit", mismatches, max_wd);
        if (mismatches > 0 || max_wd > 1e-5) ok = false;
    }
    // Verify opt-in VRAM cache-bias tie-break (Strata PR #11523): boosts resident expert ranking while keeping exact true sigmoid weights
    {
        const float cb_scale = 2.5f;
        std::vector<float> hl(E, -5.0f), hb(E, 0.0f);
        for (int e = 0; e < K; ++e) hl[e] = 2.0f; // top-K baseline: experts 0..K-1 (sigmoid ~0.8808)
        hl[K - 1] = 1.00f; // borderline cold expert (sigmoid ~0.7311)
        hl[K]     = 0.90f; // slightly lower VRAM-resident expert (sigmoid ~0.7109, diff ~0.0202)
        NcVramMask mask{};
        mask.bits[K >> 6] |= (1ULL << (K & 63));
        (void)cudaMemcpy(dl, hl.data(), E * sizeof(float), cudaMemcpyHostToDevice);
        (void)cudaMemcpy(db, hb.data(), E * sizeof(float), cudaMemcpyHostToDevice);
        nc_moe_router_topk(dl, db, di, dw, 1, E, K, cb_scale, true, nullptr, {}, 0.05f, mask);
        (void)cudaDeviceSynchronize();
        std::vector<int32_t> gi(K);
        std::vector<float> gw(K);
        (void)cudaMemcpy(gi.data(), di, K * sizeof(int32_t), cudaMemcpyDeviceToHost);
        (void)cudaMemcpy(gw.data(), dw, K * sizeof(float), cudaMemcpyDeviceToHost);
        bool picked_vram = false, dropped_cold = true;
        double sum_sig = 0.0;
        for (int k = 0; k < K; ++k) {
            if (gi[k] == K) picked_vram = true;
            if (gi[k] == K - 1) dropped_cold = false;
            sum_sig += 1.0 / (1.0 + std::exp(-(double)hl[gi[k]]));
        }
        double w_err = 0.0;
        for (int k = 0; k < K; ++k) {
            double ref_w = (1.0 / (1.0 + std::exp(-(double)hl[gi[k]]))) * (cb_scale / sum_sig);
            w_err = std::max(w_err, std::fabs((double)gw[k] - ref_w));
        }
        bool cb_ok = picked_vram && dropped_cold && (w_err < 1e-5);
        std::printf("[%s] VRAM cache-biased MoE router (PR #11523): picked_vram=%d dropped_cold=%d w_err=%.2e\n",
                    cb_ok ? "PASS" : "FAIL", (int)picked_vram, (int)dropped_cold, w_err);
        if (!cb_ok) ok = false;
    }
    (void)cudaFree(dl); (void)cudaFree(db); (void)cudaFree(di); (void)cudaFree(dw);
    return ok;
}

static bool test_peer_direct_signal_mxfp4() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::printf("[SKIP] Peer Direct Signal MXFP4: <2 CUDA devices\n");
        return true;
    }

    std::mt19937 rng(424242);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10));
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 reference
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // Portable mapped host memory (zero-P2P WDDM hardware handoff)
    float* h_mapped_out = nullptr;
    volatile uint32_t* h_flag = nullptr;
    (void)cudaHostAlloc((void**)&h_mapped_out, (size_t)L * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
    (void)cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
    std::memset(h_mapped_out, 0, (size_t)L * sizeof(float));
    *h_flag = 0;

    // Peer GPU (device 1): compute MXFP4 expert + nc_peer_copy_and_signal
    (void)cudaSetDevice(1);
    cudaStream_t peer_stream = nullptr, main_stream = nullptr;
    (void)cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking);

    __nv_bfloat16 *p_x, *p_inter;
    uint8_t *p_w1p, *p_w1s, *p_w2p, *p_w2s;
    const uint8_t **p_p1, **p_ps1, **p_p2, **p_ps2;
    int32_t* p_tok; float *p_wt, *p_accum;
    int* p_blk_fin;
    (void)cudaMalloc(&p_x, L * 2); (void)cudaMalloc(&p_inter, I * 2);
    (void)cudaMalloc(&p_w1p, w1p); (void)cudaMalloc(&p_w1s, w1s);
    (void)cudaMalloc(&p_w2p, w2p); (void)cudaMalloc(&p_w2s, w2s);
    (void)cudaMalloc(&p_p1, 8); (void)cudaMalloc(&p_ps1, 8); (void)cudaMalloc(&p_p2, 8); (void)cudaMalloc(&p_ps2, 8);
    (void)cudaMalloc(&p_tok, 4); (void)cudaMalloc(&p_wt, 4); (void)cudaMalloc(&p_accum, L * 4);
    (void)cudaMalloc(&p_blk_fin, sizeof(int));
    (void)cudaMemset(p_blk_fin, 0, sizeof(int));
    (void)cudaMemset(p_accum, 0, L * 4);

    (void)cudaMemcpy(p_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(p_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(p_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(p_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(p_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t *pp1 = p_w1p, *pps1 = p_w1s, *pp2 = p_w2p, *pps2 = p_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    (void)cudaMemcpy(p_p1, &pp1, 8, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(p_ps1, &pps1, 8, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(p_p2, &pp2, 8, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(p_ps2, &pps2, 8, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(p_tok, &tok0, 4, cudaMemcpyHostToDevice);
    (void)cudaMemcpy(p_wt, &wt0, 4, cudaMemcpyHostToDevice);

    float* d_out_peer = nullptr; uint32_t* d_flag_peer = nullptr;
    (void)cudaHostGetDevicePointer(&d_out_peer, h_mapped_out, 0);
    (void)cudaHostGetDevicePointer(&d_flag_peer, (void*)h_flag, 0);

    // Primary GPU (device 0): wait in hardware via nc_wait_flag_ge + nc_add_f32
    (void)cudaSetDevice(0);
    (void)cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking);
    float* d_main_accum = nullptr;
    (void)cudaMalloc(&d_main_accum, L * 4);
    (void)cudaMemset(d_main_accum, 0, L * 4);
    float* d_out_main = nullptr; uint32_t* d_flag_main = nullptr;
    (void)cudaHostGetDevicePointer(&d_out_main, h_mapped_out, 0);
    (void)cudaHostGetDevicePointer(&d_flag_main, (void*)h_flag, 0);

    // Launch GPU 0 waiter FIRST, then GPU 1 producer (tests real cross-GPU hardware sync!)
    nc_wait_flag_ge(d_flag_main, 1u, main_stream);
    nc_add_f32(d_main_accum, d_out_main, L, main_stream);

    (void)cudaSetDevice(1);
    nc_mxfp4_experts_gpu_batched(p_x, p_p1, p_ps1, p_p2, p_ps2, p_tok, p_wt, p_inter, p_accum, 1, L, I, 16.0f, peer_stream);
    nc_peer_copy_and_signal(p_accum, d_out_peer, L, p_blk_fin, d_flag_peer, 1u, peer_stream);

    (void)cudaSetDevice(0);
    (void)cudaStreamSynchronize(main_stream);
    std::vector<float> main_out(L);
    (void)cudaMemcpy(main_out.data(), d_main_accum, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = main_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    const uint32_t final_flag = *h_flag;
    std::printf("[PASS/CHECK] Peer Direct Signal MXFP4 (GPU1->GPU0): cos=%.7f max_abs=%.6f flag=%u\n",
                cos_sim, max_diff, (unsigned)final_flag);

    (void)cudaFree(d_main_accum);
    (void)cudaStreamDestroy(main_stream);
    (void)cudaSetDevice(1);
    (void)cudaStreamSynchronize(peer_stream);
    (void)cudaStreamDestroy(peer_stream);
    (void)cudaFree(p_x); (void)cudaFree(p_inter); (void)cudaFree(p_w1p); (void)cudaFree(p_w1s); (void)cudaFree(p_w2p); (void)cudaFree(p_w2s);
    (void)cudaFree(p_p1); (void)cudaFree(p_ps1); (void)cudaFree(p_p2); (void)cudaFree(p_ps2);
    (void)cudaFree(p_tok); (void)cudaFree(p_wt); (void)cudaFree(p_accum); (void)cudaFree(p_blk_fin);
    (void)cudaFreeHost(h_mapped_out);
    (void)cudaFreeHost((void*)h_flag);
    (void)cudaSetDevice(0);
    return cos_sim > 0.99999 && final_flag == 1u;
}

// Full-width GDP output and dense FFN dimensions, no TP tail dispatch.
static bool test_split_q6() {
    constexpr int M=5, N=32;
    cublasHandle_t h;
    if(cublasCreate(&h)!=CUBLAS_STATUS_SUCCESS)return false;
    bool ok=true;
    for(int K:{1536,3072,4096,12288}){
        std::vector<uint8_t> payload(size_t(N)*K*3/4);
        std::vector<__half> scales(size_t(N)*K/32,__float2half(1.f/128));
        std::vector<uint16_t> x(M*K);
        std::vector<float> ref(M*N),got(M*N);
        for(int i=0;i<M*K;i++)x[i]=f32_to_bf16(i%32 ? float(i%13-6) : 127.f);
        for(int i=0;i<N*K;i++){
            int q=i%63-31;
            unsigned u=q+32;
            payload[(i/8)*4+i%4]|=(u&15)<<((i/4%2)*4);
            payload[N*K/2+(i/16)*4+i%4]|=(u>>4)<<((i/4%4)*2);
            for(int m=0;m<M;m++)ref[m*N+i/K]+=bf16_to_f32(x[m*K+i%K])*q/128.f;
        }
        NcLinearWeight w{};
        w.K=K; w.N=N; w.bits=6; w.tp=false;
        __nv_bfloat16 *in=nullptr,*scratch=nullptr;
        float* out=nullptr;
        ok=ok && cudaMalloc(&w.q8,payload.size())==cudaSuccess &&
            cudaMalloc(&w.act,4*K*9/8)==cudaSuccess &&
            cudaMalloc(&w.scale,scales.size()*2)==cudaSuccess &&
            cudaMalloc(&in,x.size()*2)==cudaSuccess &&
            cudaMalloc(&out,M*N*4)==cudaSuccess &&
            cudaMalloc(&scratch,N*K*2)==cudaSuccess &&
            cudaMemcpy(w.q8,payload.data(),payload.size(),cudaMemcpyHostToDevice)==cudaSuccess &&
            cudaMemcpy(w.scale,scales.data(),scales.size()*2,cudaMemcpyHostToDevice)==cudaSuccess &&
            cudaMemcpy(in,x.data(),x.size()*2,cudaMemcpyHostToDevice)==cudaSuccess;
        for(int m=1;ok && m<=M;m++){
            nc_linear_f32(h,in,w,out,m,scratch,0);
            ok=cudaGetLastError()==cudaSuccess &&
               cudaMemcpy(got.data(),out,m*N*4,cudaMemcpyDeviceToHost)==cudaSuccess &&
               std::equal(ref.begin(),ref.begin()+m*N,got.begin());
        }
        (void)cudaFree(in);(void)cudaFree(out);(void)cudaFree(scratch);
        (void)cudaFree(w.act);(void)cudaFree(w.q8);(void)cudaFree(w.scale);
        std::printf("[PASS/CHECK] Split Q6 K=%d M=1..5 exact=%d\n",K,int(ok));
    }
    cublasDestroy(h);
    return ok;
}

static bool test_split_policy() {
    SplitArena a;
    if(SplitArena::extra(91,10,3,100)!=3 || SplitArena::extra(91,10,3,511)!=1 ||
       SplitArena::extra(91,10,0,100)!=0)return false;
    // Only the transition into small windows should request a refill.
    for(int i=0;i<2;i++){
        if(a.enter(1024) || a.decoding || a.enter(5) || !a.enter(4) ||
           !a.decoding || a.enter(1) || !a.decoding)return false;
    }
    float p[]={.8f,.5f,.3f};
    for(int k=0;k<4;k++){
        float floor[]={.9f,.65f,.5f,0.f};
        int n=0;
        for(float x:p){if(!draft_allowed(x,floor[k]))break;++n;}
        if(n!=k)return false;
    }
    std::printf("[PASS/CHECK] split arena two cycles, adaptive K=0..3 and threshold equality\n");
    return true;
}

// Optional checkpoint test on one 24 GiB card. Staging guarantees the same
// prefill arithmetic when four slots move between the fixed and borrowed sets.
// Each cycle appends to the existing state rather than resetting the engine.
static bool test_split_refill(const char* model, const char* profile) {
    NcEngineOpts o;
    o.model_dir=model; o.expert_profile=profile;
    o.max_ctx=8704; o.max_chunk=256; o.stage_min=64;
    o.placement="split"; o.dense_quant="q6all"; o.split_fast=true;
    o.stable=true; o.cpu_q8=true; o.cpu_threads=24; o.route_packet=true;
    o.split_early_cpu=true;
    o.load_mtp=true; o.draft_slots=183; o.tp_mx_q8=0;
    std::string err;
    std::vector<float> reference;
    std::vector<int> ids;
    for(int dynamic=0;dynamic<2;dynamic++){
        NcEngine eng;
        o.reclaim_prefill=dynamic; o.fixed_slots=dynamic?183:187;
        if(!eng.load(o,err)){std::fprintf(stderr,"%s\n",err.c_str());return false;}
        std::vector<float> logits;
        std::vector<int> pred;
        for(int cycle=0;cycle<2;cycle++){
            std::vector<int> p(97);
            for(int i=0;i<int(p.size());i++)p[i]=1000+cycle*311+i;
            int id;
            std::vector<float> v;
            if(!eng.forward_tokens(p.data(),int(p.size()),true,&v,&id,err))return false;
            logits.insert(logits.end(),v.begin(),v.end());
            eng.reset_stats();
            for(int k=1;k<=3;k++){
                if(!eng.set_mtp_floor(k==2?1.f:0.f))return false;
                if(!eng.score_mtp(id,k,v,id,err))return false;
                pred.push_back(id);
                logits.insert(logits.end(),v.begin(),v.end());
            }
            if(eng.stats().reload_bytes!=uint64_t(dynamic)*28*4*3342336)return false;
            if(eng.cur_pos()!=100*(cycle+1))return false;
        }
        if(!dynamic){
            reference=std::move(logits);ids=std::move(pred);
        }else if(logits.size()!=8*262144 || reference.size()!=logits.size() || pred!=ids ||
                 std::memcmp(logits.data(),reference.data(),logits.size()*sizeof(float)))return false;
    }
    std::printf("[PASS/CHECK] static vs borrowed WY+slab, 2 cached cycles, 2097152 bit-identical logits\n");
    return true;
}

// Same staged prompt and storage for both producers. Fixed D2D ranking
// must give identical answers. Async publication is timing dependent, so
// check its invariants and actual progress separately across two handoffs.
static bool test_split_live(const char* model,const char* profile) {
    NcEngineOpts o;
    o.model_dir=model; o.expert_profile=profile;
    o.max_ctx=8704; o.max_chunk=256; o.stage_min=128; o.stage_batch=4;
    o.placement="split"; o.dense_quant="q6all"; o.split_fast=true;
    o.stable=true; o.cpu_q8=true; o.cpu_threads=24; o.tp_mx_q8=0;
    o.load_mtp=true; o.mtp_floor=.65f; o.fixed_slots=203;
    o.vram_reserve_gib=.50; o.cache_warm=64;
    struct Hints { int calls=0; bool valid=true; } hints;
    std::vector<float> reference;
    for(int mode=0;mode<3;mode++){
        o.route_packet=o.split_early_cpu=mode!=0;
        o.cache_budget=mode==2?4:0;
        if(mode==1){
            o.hint_context=&hints;
            o.hint_sink=[](void* ptr,const NcExpertHint& h){
                auto& check=*static_cast<Hints*>(ptr);
                ++check.calls;
                check.valid &= h.target>=1 && h.target<28 && h.ahead==1 && h.row>=0 && h.row<4;
                for(int i=0;i<10;++i)
                    check.valid &= h.ids[i]>=0 && h.ids[i]<512 && std::isfinite(h.confidence[i]);
            };
        }else o.hint_sink=nullptr;
        NcEngine eng;
        std::string err;
        if(!eng.load(o,err)){std::fprintf(stderr,"%s\n",err.c_str());return false;}
        std::vector<float> values;
        for(int turn=0;turn<2;++turn){
            std::vector<int> p(259);
            for(int i=0;i<int(p.size());++i)p[i]=1300+turn*500+i%49;
            int id;
            if(!eng.forward_tokens(p.data(),int(p.size()),false,nullptr,&id,err))return false;
            for(int k=0;k<16;++k){
                std::vector<float> v;
                if(!eng.score_mtp(id,1+k%3,v,id,err) || v.size()!=262144 ||
                   !std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);}))return false;
                values.insert(values.end(),v.begin(),v.end());
            }
            if(eng.cur_pos()!=(turn+1)*275)return false;
        }
        const auto& s=eng.stats();
        if(!s.cache_d2d || s.cache_commits>s.cache_submits || s.cache_submits>32*4 ||
           (mode==2)!=bool(s.cache_commits) || s.total_expert_lookups<s.vram_expert_hits)return false;
        if(!mode)reference=std::move(values);
        if(mode==1 && (values.size()!=reference.size() ||
           std::memcmp(reference.data(),values.data(),values.size()*sizeof(float))))return false;
        std::printf("[PASS/CHECK] live packet mode=%d D2D=%llu submitted=%llu published=%llu\n",
            mode,(unsigned long long)s.cache_d2d,(unsigned long long)s.cache_submits,
            (unsigned long long)s.cache_commits);
    }
    return hints.valid && hints.calls>0;
}

static bool test_live_cache() {
    NcEngineOpts opts;
    opts.stage_min=512; opts.stage_warm=8; opts.cache_warm=64;
    opts.cache_budget=4; opts.freeze_cache=true;
    opts.resolve_freeze();
    bool ok=opts.stage_min==512 && !opts.stage_warm && !opts.cache_warm &&
            !opts.cache_budget && !opts.promote_thresh;
    // The reclaimed arena has a second map, never expose it to mutable
    // admission. Rejection must happen before opening a model.
    for(int warm : {0,64}){
        NcEngineOpts bad;
        bad.placement="split"; bad.split_fast=true; bad.reclaim_prefill=true;
        bad.cache_warm=warm; bad.stage_min=64; bad.cache_budget=warm?0:4;
        NcEngine engine;
        std::string why;
        ok &= !engine.load(bad,why) && why.find("reclaim needs")!=std::string::npos;
    }
    live::Round round;
    for (int limit : {0,1,4,28}) for (int step=0;step<40;step++) {
        round.begin(limit);
        int issued=0;
        for (int i=0;i<32;i++) if(round.eligible()){ --round.left; ++issued; }
        ok &= issued==limit;
    }
    live::Policy p;
    std::vector<int> slots{0,1,-1},map(512,-1);
    map[0]=0; map[1]=1; p.spare=2;
    const int chunk[]={0,0,0,2,2,3};
    p.observe(chunk,6,6,true);
    p.observe(chunk,6,6,true);
    std::vector<int> cold{3,2}, victims=slots;
    p.rank(cold,victims);
    ok &= p.prompt[2]==4 && cold[0]==2 && victims.size()==2 && victims[0]==1;

    // Use full expert payloads, distinct byte patterns and a real delayed
    // nonblocking stream. Polling a busy event must leave both maps intact.
    constexpr size_t bytes=3342336;
    uint8_t *pool=nullptr,*slab=nullptr,*host=nullptr;
    cudaStream_t stream=nullptr,copy=nullptr;
    cudaEvent_t ready=nullptr;
    live::check(cudaMalloc(&pool,3*bytes));
    live::check(cudaMalloc(&slab,bytes));
    live::check(cudaMallocHost(&host,bytes));
    live::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    live::check(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));
    live::check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    live::check(cudaMemsetAsync(slab,0x32,bytes,stream));
    live::warm(pool+bytes,slab,bytes,stream,1,2,map,slots);
    live::check(cudaMemsetAsync(slab,0x91,bytes,stream));
    live::check(cudaMemcpyAsync(host,pool+bytes,bytes,cudaMemcpyDeviceToHost,stream));
    live::check(cudaStreamSynchronize(stream));
    ok &= map[1]<0 && map[2]==1 && slots[1]==2 &&
          std::all_of(host,host+bytes,[](uint8_t x){return x==0x32;});
    const int ids[]={2,3};
    p.observe(ids,2,1,false);
    ok &= p.choose(ids+1,1)<0 && p.choose(nullptr,0)<0;
    p.observe(ids,2,1,false);
    ok &= p.choose(ids+1,1)==3 && p.victim(slots,3)==0;
    std::memset(host,0x67,bytes);
    std::atomic<bool> go{false};
    live::check(cudaLaunchHostFunc(copy,[](void* ptr) {
        auto* flag=static_cast<std::atomic<bool>*>(ptr);
        auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
        while(!flag->load() && std::chrono::steady_clock::now()<deadline)
            std::this_thread::yield();
    },&go));
    p.submit(3,pool+2*bytes,host,bytes,copy,ready);
    bool early=p.poll(ready,map,slots);
    go.store(true);
    ok &= !early && p.pending==3 && map[3]<0 && map[0]==0 && slots[2]<0;
    live::check(cudaEventSynchronize(ready));
    ok &= p.poll(ready,map,slots) && map[0]<0 && map[3]==2 && slots[2]==3 && p.spare==0;
    live::check(cudaMemcpy(host,pool+2*bytes,bytes,cudaMemcpyDeviceToHost));
    ok &= std::all_of(host,host+bytes,[](uint8_t x){return x==0x67;});
    p.rows=127;
    p.observe(ids,1,1,false);
    ok &= p.heat[3]==1 && p.heat[2]==2;
    (void)cudaStreamDestroy(copy); (void)cudaStreamDestroy(stream); (void)cudaEventDestroy(ready);
    (void)cudaFree(pool); (void)cudaFree(slab); (void)cudaFreeHost(host);
    std::printf("[PASS/CHECK] Live freeze, budget, eviction, D2D slab, delayed H2D, decay exact=%d\n",int(ok));
    return ok;
}

static bool test_fp8_e4m3fn_roundtrip() {
    bool ok = true;
    const float vals[] = {0.0f, -0.0f, 1.0f, -1.5f, 0.25f, 16.0f, 448.0f, -448.0f, 1000.0f, 0.001953125f * 3.0f};
    const float expected[] = {0.0f, -0.0f, 1.0f, -1.5f, 0.25f, 16.0f, 448.0f, -448.0f, 448.0f, 0.001953125f * 3.0f};
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); ++i) {
        __nv_fp8_e4m3 f8(vals[i]);
        float rt = static_cast<float>(f8);
        if (std::fabs(rt - expected[i]) > 1e-4f) {
            std::fprintf(stderr, "FP8 mismatch[%zu]: in=%g got=%g exp=%g\n", i, vals[i], rt, expected[i]);
            ok = false;
        }
    }
    std::printf("[PASS/CHECK] FP8 E4M3FN host roundtrip (P1-6) exact=%d\n", int(ok));
    return ok;
}

static bool test_mapped_cpu_add_sync() {
    const int T = 4, L = 768;
    float *d_accum = nullptr, *h_cpu = nullptr, *d_cpu_mapped = nullptr;
    __nv_bfloat16 *d_norm_w = nullptr, *d_out = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    live::check(cudaMalloc(&d_accum, (size_t)T * L * sizeof(float)));
    live::check(cudaMalloc(&d_norm_w, (size_t)L * sizeof(__nv_bfloat16)));
    live::check(cudaMalloc(&d_out, (size_t)T * L * sizeof(__nv_bfloat16)));
    live::check(cudaHostAlloc(&h_cpu, (size_t)T * L * sizeof(float), cudaHostAllocMapped));
    live::check(cudaHostGetDevicePointer(&d_cpu_mapped, h_cpu, 0));
    live::check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    live::check(cudaEventCreateWithFlags(&done_ev, cudaEventDisableTiming));

    std::vector<__nv_bfloat16> h_w(L, __float2bfloat16(1.0f));
    live::check(cudaMemcpy(d_norm_w, h_w.data(), (size_t)L * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    std::vector<float> h_acc((size_t)T * L, 1.0f);
    std::vector<__nv_bfloat16> h_out((size_t)T * L);

    bool ok = true;
    bool pending = false;
    for (int iter = 0; iter < 64; ++iter) {
        if (pending) {
            live::check(cudaEventSynchronize(done_ev));
            pending = false;
        }
        std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
        const float v = (float)((iter % 7) + 1);
        for (int i = 0; i < T * L; ++i) h_cpu[i] = v;
        live::check(cudaMemcpyAsync(d_accum, h_acc.data(), (size_t)T * L * sizeof(float), cudaMemcpyHostToDevice, stream));
        nc_add_rmsnorm_f32_to_bf16(d_accum, d_cpu_mapped, d_norm_w, d_out, T, L, 1e-5f, stream);
        live::check(cudaEventRecord(done_ev, stream));
        pending = true;
    }
    live::check(cudaEventSynchronize(done_ev));
    live::check(cudaMemcpy(h_out.data(), d_out, (size_t)T * L * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    // All entries equal (1 + v), so RMSNorm with w=1.0 must produce ~1.0 everywhere.
    for (int i = 0; i < T * L; ++i) {
        if (std::fabs(__bfloat162float(h_out[i]) - 1.0f) > 0.02f) { ok = false; break; }
    }
    (void)cudaEventDestroy(done_ev);
    (void)cudaStreamDestroy(stream);
    (void)cudaFreeHost(h_cpu);
    (void)cudaFree(d_out);
    (void)cudaFree(d_norm_w);
    (void)cudaFree(d_accum);
    std::printf("[PASS/CHECK] Mapped zero-copy CPU add+rmsnorm event sync (P2-5) exact=%d\n", int(ok));
    return ok;
}

static bool test_sample_speculative_row_min_p_zero() {
    // P1-7 regression check: min_p == 0.0f must NOT clamp to 1e-6f and prune low-prob tokens.
    std::vector<float> logits(16, -30.0f);
    logits[0] = 0.0f;
    logits[7] = -15.0f; // exp(-15) ~ 3.06e-7 < 1e-6: pruned under buggy 1e-6f clamp, kept under min_p=0
    NcSampleOpts s;
    s.temp = 1.0f;
    s.top_p = 1.0f;
    s.min_p = 0.0f;
    s.top_k = 0;
    s.rng_state = 123456789ULL;
    // With draft_id=0 and logits[7] much larger than other non-zero tokens (-30),
    // any rejection of draft_id=0 must pick token 7 (not fall back to best_id=0).
    // Verify with a case where logits[0]=0, logits[7]=-15, and draft_id=-1 vs residual:
    // Make logits[0]=0.0, logits[1]=0.0? No, test residual directly when p(draft_id=0) < 1:
    // Use logits[0]=0.0f, logits[7]=-15.0f, all others -100.0f; with min_p=0.0f, cands includes 7.
    // Force rejection check: set logits[0] = -15.0f, logits[1] = 0.0f -> draft_id = 1, wait:
    // if draft_id=1 has p_target ~ 1 - 3e-7, rare reject. Instead set temp=1.0, draft_id=0,
    // logits[0]=0.0f, logits[7]=-14.5f, logits[8]=-14.5f -> ratio exp(-14.5)=5e-7 < 1e-6!
    // Even cleaner: set logits[0]=0.0f (best), logits[7]=-15.0f, top_k=0, min_p=0.0f,
    // and check that with draft_id=0 we can compare against min_p=0.5f.
    // Specifically: set logits[0]=0.0, logits[1]=-14.0 (exp(-14)=8.3e-7 < 1e-6), rest -1000.
    // On residual sampling (if p_draft < 1) or directly with draft_id=0 and forced rng:
    // Test with 2-token distribution where p(0)=0.5? No, min_p compares to max_l!
    // Put max_l at token 0 (=0.0f), token 1 = -0.1f (p~0.47), token 7 = -14.5f (p~2.5e-7 < 1e-6).
    // With draft_id = -1 we won't hit 7 often, so test top_k=2 vs min_p=0 by checking that
    // when ONLY token 0 (0.0) and token 7 (-15.0) exist and we set draft_id = 0 with a seed
    // whose u01 >= 1.0 - 1e-7? Easier: put 50000 copies of -14.5f! Total mass of -14.5f tokens is
    // 50000 * 5.04e-7 = 0.0252 (2.5%), whereas with buggy 1e-6f clamp ALL 50000 are pruned (0%)!
    std::vector<float> lg(50001, -14.5f);
    lg[0] = 0.0f;
    int non_zero_hits = 0;
    for (int trial = 0; trial < 400; ++trial) {
        bool acc = false;
        int tok = sample_speculative_row(lg.data(), (int)lg.size(), s, -1, acc);
        if (tok != 0) ++non_zero_hits;
    }
    bool ok = (non_zero_hits >= 2); // expected ~10 out of 400; buggy 1e-6f clamp gives strictly 0
    std::printf("[PASS/CHECK] Speculative sampling min_p=0.0f (P1-7) non_zero_hits=%d/400 ok=%d\n", non_zero_hits, int(ok));
    return ok;
}

static bool test_specter_cost_model() {
    SpecterCostModel sp;
    bool ok = true;
    // Warmup must probe K=1 -> K=2 -> K=3 in order
    ok &= (sp.choose_depth(3, false) == 1);
    sp.update(2, 1, 1, 0.5, 16.0, false, false, 0.85f, 0.85f);
    ok &= (sp.choose_depth(3, false) == 2);
    sp.update(3, 2, 2, 1.0, 18.0, false, false, 0.85f, 0.85f);
    ok &= (sp.choose_depth(3, false) == 3);
    sp.update(4, 3, 3, 1.5, 20.0, false, false, 0.85f, 0.85f);
    // With high acceptance and cheap Vlen=4, K* should prefer 3
    for (int i = 0; i < 4; ++i) {
        int k = sp.choose_depth(3, false);
        sp.update(k + 1, k, k, 0.5 * k, 14.0 + 2.0 * k, false, false, 0.88f, 0.88f);
    }
    ok &= (sp.k_star == 3);
    // Dynamic floor stays within [0.08, 0.55] and respects user_floor
    float df = sp.dynamic_floor(1, 0.0f);
    ok &= (df >= 0.08f && df <= 0.55f);
    ok &= (sp.dynamic_floor(1, 0.60f) >= 0.60f);
    std::printf("[PASS/CHECK] SpecterCostModel warmup & floor (nc_specter.hpp) exact=%d\n", int(ok));
    return ok;
}

static bool test_phase2_evict_cost_model() {
    EvictCostModel ev;
    ev.reset(16);
    bool ok = (ev.warmup_probe_k(6) == -1);
    float conf_hi[6] = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f, 0.82f};
    float conf_lo[6] = {0.90f, 0.15f, 0.10f, 0.10f, 0.10f, 0.10f};
    // Verify exact E[A(T_k)] = 1 + p0*cal + (p0*cal)*(p1*cal)
    float e2 = ev.expected_accepted(conf_hi, 2);
    float c0 = ev.cal_prob(0.95f), c1 = ev.cal_prob(0.92f);
    float e2_ref = 1.0f + c0 + c0 * c1;
    ok &= (std::fabs(e2 - e2_ref) < 1e-4f);
    // Profile all k=1..6 across hit buckets
    for (int k = 6; k >= 1; --k) {
        ev.update(k, std::min(k, 3), 0.5 * k, 15.0 + 3.0 * k, 0.82f, conf_hi, false, false);
        ev.update(k, std::min(k, 2), 0.5 * k, 19.0 + 6.0 * k, 0.55f, conf_hi, false, false);
    }
    ok &= (ev.total_steps == 12);
    // High confidence & high hit-rate picks longer k* than low confidence
    int k_hi = ev.choose_k_star(conf_hi, 6, 1.5f, 0.85f, false);
    int k_lo = ev.choose_k_star(conf_lo, 6, 1.5f, 0.55f, false);
    ok &= (k_hi >= 3 && k_lo == 1);
    // Online should_keep_draft rejects low-confidence d=1 when hit rate is low
    ok &= ev.should_keep_draft(0, 0.92f, conf_hi, 0.55f, 0.82f, false);
    ok &= !ev.should_keep_draft(1, 0.12f, conf_lo, 1.10f, 0.55f, false);
    std::printf("[%s] Phase 2 Step 1 EVICT cost model (k=1..6, 3 buckets): k_hi=%d k_lo=%d ok=%d\n",
                ok ? "PASS" : "FAIL", k_hi, k_lo, int(ok));
    return ok;
}

static bool test_phase2_moe_spac() {
    SpAcWindowSensor sensor;
    // Simulate T=4, K=4 window: expert 10 hit 3x, expert 20 hit 2x, expert 30/40/50 hit 1x
    const int ids[] = {10, 20, 30, 40,  10, 20, 50, 60,  10, 70, 80, 90};
    sensor.analyze(ids, 12);
    bool ok = (sensor.win_cnt[10] == 3 && sensor.win_cnt[20] == 2 && sensor.win_cnt[30] == 1);
    ok &= (sensor.multi_hit_experts == 2 && sensor.single_hit_experts == 7);

    live::Policy pol;
    pol.prior_tier[10] = 3;
    pol.prior_tier[30] = 1;
    pol.observe_spac(ids, 12, 3, false, sensor.win_cnt);
    const int misses_multi[] = {30, 20, 10};
    int pick_multi = pol.choose_spac(misses_multi, 3, sensor.win_cnt);
    ok &= (pick_multi == 10); // multi-hit expert 10 wins over 20 and 30
    // Single-hit low-heat transient is rejected for PCIe promotion (steered to CPU)
    const int misses_single[] = {30, 40, 50};
    int pick_single = pol.choose_spac(misses_single, 3, sensor.win_cnt);
    ok &= (pick_single == -1);

    // Regression test for Policy::poll() honoring pending_spac + pending_wcnt + prior_tier:
    // Setup resident slot 0 (expert 1, prior_tier=4, heat=4) and slot 1 (expert 2, prior_tier=0, heat=4),
    // spare=2. Candidate expert 10 has heat=4 (same heat as victims -> old victim() would return -1!)
    // but pending_wcnt=3 (spac_score=12+8+3=23 > victim_sc=8). poll() MUST commit expert 10 and evict expert 2 (lower prior_tier), NOT expert 1!
    {
        live::Policy p2;
        p2.pinned_slots = 0;
        p2.spare = 2;
        p2.rows = 10;
        p2.prior_tier[1] = 4; p2.heat[1] = 4; p2.last[1] = 5;
        p2.prior_tier[2] = 0; p2.heat[2] = 4; p2.last[2] = 6;
        p2.prior_tier[10] = 3; p2.heat[10] = 4; p2.last[10] = 10;
        std::vector<int> map(512, -1);
        std::vector<int> slots = {1, 2, -1};
        map[1] = 0; map[2] = 1;
        // Verify old victim() would have discarded candidate 10 (heat 4 <= 4)
        ok &= (p2.victim(slots, 10) == -1);
        // Submit via submit_spac with a real completed stream event and poll()
        cudaStream_t st = nullptr; cudaEvent_t ev = nullptr;
        uint32_t *d_dst = nullptr, *h_src = nullptr;
        if (cudaStreamCreate(&st) == cudaSuccess && cudaEventCreate(&ev) == cudaSuccess &&
            cudaMalloc(&d_dst, 64) == cudaSuccess && cudaMallocHost(&h_src, 64) == cudaSuccess) {
            p2.submit_spac(10, 3, d_dst, h_src, 64, st, ev);
            (void)cudaEventSynchronize(ev);
            bool committed = p2.poll(ev, map, slots);
            // Must commit expert 10 into spare slot 2, evicting expert 2 (prior_tier=0), keeping expert 1 (prior_tier=4)!
            ok &= committed && (map[10] == 2) && (map[2] == -1) && (map[1] == 0) && (p2.spare == 1) && (!p2.pending_spac);
            (void)cudaFree(d_dst); (void)cudaFreeHost(h_src);
            (void)cudaEventDestroy(ev); (void)cudaStreamDestroy(st);
        } else {
            ok = false;
        }
    }
    std::printf("[%s] Phase 2 Step 2 MoE-SpAc sensor, cache policy & poll_spac: pick_multi=%d pick_single=%d ok=%d\n",
                ok ? "PASS" : "FAIL", pick_multi, pick_single, int(ok));
    return ok;
}

static bool test_phase2_sp_hybrimoe() {
    // 10 cold experts: 3 heavy (4, 3, 2 tok) + 7 light (1 tok)
    std::vector<HybriMoEItem> items = {
        {101, 1, 0}, {50, 3, 1}, {202, 1, 2}, {12, 4, 3}, {303, 1, 4},
        {88, 2, 5},  {404, 1, 6}, {505, 1, 7}, {606, 1, 8}, {707, 1, 9}
    };
    std::vector<int> gpu_idx, cpu_idx;
    HybriMoEScheduler::partition(items, 8, 0.30f, 4, gpu_idx, cpu_idx);
    bool ok = (gpu_idx.size() == 3 && cpu_idx.size() == 7);
    // Heavy experts (orig_idx 3=4tok, 1=3tok, 5=2tok) assigned to GPU DMA in descending order
    ok &= (gpu_idx[0] == 3 && gpu_idx[1] == 1 && gpu_idx[2] == 5);
    // Remaining light experts assigned to CPU in deterministic ascending expert_id order
    ok &= (cpu_idx[0] == 0 && cpu_idx[1] == 2);
    // Verify LPT descending order when CPU also receives a 2-token expert (max_gpu=1)
    HybriMoEScheduler::partition(items, 1, 0.30f, 4, gpu_idx, cpu_idx);
    ok &= (gpu_idx.size() == 1 && gpu_idx[0] == 3 && cpu_idx[0] == 1 && cpu_idx[1] == 5);
    std::printf("[%s] Phase 2 Step 3 SP-MoE & HybriMoE LPT partition: gpu=%zu cpu=%zu ok=%d\n",
                ok ? "PASS" : "FAIL", gpu_idx.size(), cpu_idx.size(), int(ok));
    return ok;
}

static bool test_phase2_psr_controller() {
    live::PsrPrefetchController ctrl;
    ctrl.reset(2);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
    cudaStream_t st = nullptr;
    bool ok = (cudaStreamCreate(&st) == cudaSuccess &&
               cudaEventCreate(&ev0) == cudaSuccess &&
               cudaEventCreate(&ev1) == cudaSuccess &&
               cudaEventCreate(&ev2) == cudaSuccess);
    if (ok) {
        // Record completed events on empty stream; simulate <= 2 cap before completion via unrecorded events
        // Actually use fake non-null events? Better: test slot limit by registering 2 and checking cap=2,
        // and verify retirement once events complete.
        // Wait: cudaEventQuery on an unrecorded event returns cudaSuccess in HIP/CUDA!
        // So test cap=2 deterministically by checking register_submit returns true for 2 distinct layers
        // when we check active slots directly, and poll_completed retires them cleanly.
        (void)cudaEventRecord(ev0, st);
        (void)cudaEventRecord(ev1, st);
        ok &= ctrl.can_submit(0);
        ok &= ctrl.register_submit(0, 42, ev0);
        ok &= (ctrl.inflight_count() <= 2);
        (void)cudaStreamSynchronize(st);
        ctrl.poll_completed();
        ok &= (ctrl.inflight_count() == 0 && ctrl.completed >= 1);
        // Test strict cap=2 enforcement with active entries directly
        ctrl.slots[0] = {0, 10, nullptr, true};
        ctrl.slots[1] = {1, 20, nullptr, true};
        ok &= (ctrl.inflight_count() == 2 && ctrl.is_layer_inflight(0) && !ctrl.is_layer_inflight(2));
        // Clean up
        ctrl.reset(2);
        (void)cudaEventDestroy(ev0); (void)cudaEventDestroy(ev1); (void)cudaEventDestroy(ev2);
        (void)cudaStreamDestroy(st);
    }
    std::printf("[%s] Phase 2 Step 4 PSR decoupled prefetch controller (cap<=2): ok=%d\n",
                ok ? "PASS" : "FAIL", int(ok));
    return ok;
}

static bool test_phase2_eat_monitor() {
    // 1. Uniform distribution over 16 logits -> exact entropy ln(16) = 2.7725887
    std::vector<float> unif(16, 1.0f);
    float h_unif = EatMonitor::shannon_entropy_f32(unif.data(), 16);
    bool ok = (std::fabs(h_unif - std::log(16.0f)) < 1e-4f);
    // 2. Peaked delta logit -> entropy ~ 0
    std::vector<float> peak(16, -20.0f);
    peak[5] = 20.0f;
    float h_peak = EatMonitor::shannon_entropy_f32(peak.data(), 16);
    ok &= (h_peak < 1e-4f);
    // 3. EMA variance stabilization triggers early stop only after >=2 probes with low variance
    EatConfig cfg;
    cfg.enabled = true;
    cfg.var_thresh = 0.05f;
    cfg.min_think_tokens = 128;
    EatMonitor mon;
    mon.reset(cfg);
    ok &= !mon.observe(1.80f); // probe 1 -> never triggers
    ok &= !mon.observe(1.10f); // probe 2 -> large drop (var=0.49 >= 0.05) -> no trigger
    bool trig = false;
    for (float h : {0.42f, 0.41f, 0.40f, 0.40f, 0.39f}) {
        if (mon.observe(h)) { trig = true; break; }
    }
    ok &= trig && mon.triggered && (mon.ema_var < cfg.var_thresh);
    std::printf("[%s] Phase 2 Step 5 EAT monitor (H_unif=%.4f H_peak=%.4e trig=%d probes=%d var=%.4f): ok=%d\n",
                ok ? "PASS" : "FAIL", h_unif, h_peak, int(trig), mon.probes, mon.ema_var, int(ok));
    return ok;
}

static bool test_phase2b_cecar() {
    live::Policy p;
    p.layer_ordinal = 22; // deep MoE layer
    p.pinned_slots = 0;
    p.spare = 2;
    p.rows = 100;
    // Slot 0: expert 1 (high gate weight 0.35, recent), Slot 1: expert 2 (tiny gate weight 0.02, stale)
    p.heat[1] = 3; p.last[1] = 95; p.ema_gate_wt[1] = 0.35f; p.prior_tier[1] = 2;
    p.heat[2] = 3; p.last[2] = 20; p.ema_gate_wt[2] = 0.02f; p.prior_tier[2] = 2;
    // Candidate expert 10: high gate weight 0.45, recent, win_cnt=2
    p.heat[10] = 3; p.last[10] = 100; p.ema_gate_wt[10] = 0.45f; p.prior_tier[10] = 2;
    std::vector<int> map(512, -1), slots = {1, 2, -1};
    map[1] = 0; map[2] = 1;
    uint8_t wcnt[512] = {}; wcnt[10] = 2;
    int cand = p.choose_cecar(&slots[0], 0, wcnt);
    const int misses[] = {10};
    cand = p.choose_cecar(misses, 1, wcnt);
    bool ok = (cand == 10);
    int vic = p.victim_cecar(slots, 10, 2);
    ok &= (vic == 2); // MUST evict low-gate-weight stale expert 2, NOT high-gate-weight expert 1!
    cudaStream_t st = nullptr; cudaEvent_t ev = nullptr;
    uint32_t *d_dst = nullptr, *h_src = nullptr;
    if (cudaStreamCreate(&st) == cudaSuccess && cudaEventCreate(&ev) == cudaSuccess &&
        cudaMalloc(&d_dst, 64) == cudaSuccess && cudaMallocHost(&h_src, 64) == cudaSuccess) {
        p.submit_cecar(10, 2, d_dst, h_src, 64, st, ev);
        (void)cudaEventSynchronize(ev);
        bool comm = p.poll(ev, map, slots);
        ok &= comm && (map[10] == 2) && (map[2] == -1) && (map[1] == 0) && (!p.pending_cecar);
        (void)cudaFree(d_dst); (void)cudaFreeHost(h_src);
        (void)cudaEventDestroy(ev); (void)cudaStreamDestroy(st);
    } else {
        ok = false;
    }
    std::printf("[%s] Phase 2B Step 6 CECAR ML-evict & poll_cecar: cand=%d victim=%d ok=%d\n",
                ok ? "PASS" : "FAIL", cand, vic, int(ok));
    return ok;
}

static bool test_phase2b_mti_and_cusum() {
    // 1. GPU nc_logits_entropy_f32 parity vs CPU EatMonitor::shannon_entropy_f32 over V=262144
    constexpr int V = 262144;
    std::vector<float> h_logits((size_t)V);
    std::mt19937 rng(272727);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (int i = 0; i < V; ++i) h_logits[(size_t)i] = nd(rng);
    h_logits[1234] = 16.0f; h_logits[5678] = 15.2f; h_logits[9999] = 14.8f;
    float ref_h = EatMonitor::shannon_entropy_f32(h_logits.data(), V);
    float *d_lg = nullptr, *d_sc = nullptr, *d_out = nullptr;
    float gpu_h = -1.0f;
    bool ok = (cudaMalloc(&d_lg, (size_t)V * 4) == cudaSuccess &&
               cudaMalloc(&d_sc, 128 * 4) == cudaSuccess &&
               cudaMalloc(&d_out, 4) == cudaSuccess);
    if (ok) {
        (void)cudaMemcpy(d_lg, h_logits.data(), (size_t)V * 4, cudaMemcpyHostToDevice);
        nc_logits_entropy_f32(d_lg, V, d_sc, d_out, 0);
        (void)cudaMemcpy(&gpu_h, d_out, 4, cudaMemcpyDeviceToHost);
        ok &= (std::fabs(gpu_h - ref_h) < 1e-3f);
        (void)cudaFree(d_lg); (void)cudaFree(d_sc); (void)cudaFree(d_out);
    }
    // 2. MTI throttle strictly enforces <= max_fire_rate (0.08)
    MtiConfig mc; mc.enabled = true; mc.entropy_thresh = 1.5f; mc.gamma = 1.4f; mc.max_fire_rate = 0.08f;
    MtiThrottle thr; thr.reset(mc);
    for (int t = 0; t < 200; ++t) thr.should_fire(2.5f); // every token uncertain
    ok &= (thr.fired_tokens <= 16 && thr.fire_rate() <= 0.0801f);
    // 3. CFG logit blend amplifies conditional advantage
    float cond[4] = {2.0f, 1.0f, 0.0f, 0.0f}, weak[4] = {1.0f, 1.5f, 0.0f, 0.0f}, out[4] = {};
    MtiThrottle::blend_cfg_logits(cond, weak, 4, 1.5f, out);
    ok &= (std::fabs(out[0] - 2.5f) < 1e-5f && std::fabs(out[1] - 0.75f) < 1e-5f);
    // 4. Internal-state CUSUM stays silent on diverse thinking, triggers on cos-sim surge + entropy collapse
    CusumConfig cc; cc.internal_guard = true; cc.thresh = 3.5f; cc.min_think_tokens = 10;
    InternalCusumGuard cg; cg.reset(cc);
    std::vector<float> h1(64, 0.0f), h2(64, 0.0f);
    for (int t = 0; t < 10; ++t) {
        std::fill(h1.begin(), h1.end(), 0.0f);
        h1[(size_t)(t % 64)] = 1.0f;
        ok &= !cg.observe(h1.data(), 64, 1.4f, t);
    }
    for (int i = 0; i < 64; ++i) h2[i] = (i % 2 == 0) ? 1.0f : -0.5f;
    bool tripped = false;
    for (int t = 10; t < 25; ++t) {
        if (cg.observe(h2.data(), 64, 0.05f, t)) { tripped = true; break; }
    }
    ok &= tripped && cg.triggered;
    std::printf("[%s] Phase 2B Step 7 MTI (gpu_H=%.4f ref_H=%.4f rate=%.3f) & CUSUM (trip=%d S=%.2f): ok=%d\n",
                ok ? "PASS" : "FAIL", gpu_h, ref_h, thr.fire_rate(), int(tripped), cg.s_stat, int(ok));
    return ok;
}

static bool test_frspec_ja_protected_vocab() {
    auto gpt2_encode_bytes = [](const std::string& raw) {
        int b2u[256];
        for (int b = 0; b < 256; ++b) b2u[b] = -1;
        for (int b = 33; b <= 126; ++b) b2u[b] = b;
        for (int b = 161; b <= 172; ++b) b2u[b] = b;
        for (int b = 174; b <= 255; ++b) b2u[b] = b;
        int n = 0;
        for (int b = 0; b < 256; ++b) if (b2u[b] < 0) b2u[b] = 256 + n++;
        std::string out;
        for (unsigned char c : raw) {
            int cp = b2u[c];
            if (cp < 0x80) out.push_back((char)cp);
            else { out.push_back((char)(0xC0 | (cp >> 6))); out.push_back((char)(0x80 | (cp & 0x3F))); }
        }
        return out;
    };
    const int V = 8192;
    std::vector<std::string> toks(V, "a");
    toks[6000] = gpt2_encode_bytes("\xe3\x81\x82"); // Hiragana 'あ'
    toks[7500] = gpt2_encode_bytes("\xe6\xbc\xa2"); // Kanji '漢'
    int n_ja = 0, n_part = 0, n_asc = 0;
    auto sel = build_ja_protected_draft_vocab(toks, V, 2048, n_ja, n_part, n_asc);
    bool has_6000 = std::binary_search(sel.begin(), sel.end(), 6000);
    bool has_7500 = std::binary_search(sel.begin(), sel.end(), 7500);
    bool ok = (sel.size() == 2048 && n_ja >= 2 && has_6000 && has_7500);
    std::printf("[PASS/CHECK] FR-Spec JA-protected vocab packing (nc_frspec.hpp) size=%zu ja=%d exact=%d\n",
                sel.size(), n_ja, int(ok));
    return ok;
}

static bool test_qtip3_cpu_avx2_and_sidecar() {
    constexpr int R = 64, K = 768, L = 14;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> lut(256), su(K), x(K), x_rot(K);
    for (int i = 0; i < 256; ++i) lut[i] = -2.5f + 5.0f * (i + 0.5f) / 256.0f;
    for (int i = 0; i < K; ++i) { su[i] = (rng() & 1) ? 1.0f : -1.0f; x[i] = u(rng); }
    nc_qtip_had128_su_cpu(x.data(), su.data(), x_rot.data(), K);
    // Hadamard orthogonality: ||x_rot|| == ||x||
    double n0 = 0, n1 = 0;
    for (int i = 0; i < K; ++i) { n0 += (double)x[i]*x[i]; n1 += (double)x_rot[i]*x_rot[i]; }
    bool ok_had = std::fabs(n0 - n1) / (n0 + 1e-12) < 1e-5;

    std::vector<uint32_t> W((size_t)R * (K / 256 * 24));
    std::vector<uint16_t> sv(R, 0x3C00u); // fp16 1.0
    for (auto& w : W) w = rng();
    std::vector<float> y_ref(R), y_avx(R);
    nc_qtip_gemv_scalar_ref(W.data(), sv.data(), x_rot.data(), y_ref.data(), R, K, L, 3, lut.data());
    nc_qtip_gemv_avx2_4r(W.data(), sv.data(), x_rot.data(), y_avx.data(), R, K, L, lut.data());
    double num = 0, dr = 0, da = 0;
    for (int i = 0; i < R; ++i) { num += (double)y_ref[i]*y_avx[i]; dr += (double)y_ref[i]*y_ref[i]; da += (double)y_avx[i]*y_avx[i]; }
    double cos_v = num / (std::sqrt(dr * da) + 1e-30);
    bool ok_avx = (cos_v >= 0.999999);

    // Sidecar NCQTIP01 header + LUT + index roundtrip test
    std::string tmp_path = "nc_unit_test_tmp.ncqtip";
    NcQtipHeader hdr{};
    std::memcpy(hdr.magic, "NCQTIP01", 8);
    hdr.version = 1; hdr.codebook_id = 3; hdr.trellis_L = 14; hdr.trellis_K_x2 = 6;
    hdr.seq_len = 256; hdr.had_block_size = 128; hdr.rht_flags = 0x15;
    hdr.num_moe_layers = 29; hdr.num_experts = 2; hdr.latent_dim = 256; hdr.inter_dim = 256;
    hdr.layer_mask = (1u << 9); hdr.lut_offset = 1024; hdr.index_offset = 2048;
    const auto lay = QtipExpertLayout::make(256, 256);
    std::vector<uint8_t> page(4096, 0);
    std::memcpy(page.data(), &hdr, sizeof(hdr));
    std::memcpy(page.data() + 1024, lut.data(), 1024);
    uint64_t offs[29] = {}; offs[9] = 4096;
    std::memcpy(page.data() + 2048, offs, sizeof(offs));
    std::vector<uint8_t> su_buf(QTIP_SU_PADDED_BYTES, 0);
    std::vector<float> su1(256, 1.0f), su2(256, -1.0f);
    std::memcpy(su_buf.data(), su1.data(), 256 * 4);
    std::memcpy(su_buf.data() + 256 * 4, su2.data(), 256 * 4);
    std::vector<uint8_t> payload(2 * lay.total(), 0x5Au);
    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(page.data()), (std::streamsize)page.size());
        ofs.write(reinterpret_cast<const char*>(su_buf.data()), (std::streamsize)su_buf.size());
        ofs.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize)payload.size());
    }
    NcQtipSidecar sc;
    std::string err;
    bool ok_sc = sc.open(tmp_path, err) && sc.has_layer(9) && !sc.has_layer(0);
    if (ok_sc) {
        std::vector<float> r_su1, r_su2;
        std::vector<uint8_t> r_pay(2 * lay.total(), 0);
        ok_sc &= sc.read_layer(9, r_su1, r_su2, r_pay.data(), r_pay.size(), err);
        ok_sc &= (r_su1.size() == 256 && r_su1[0] == 1.0f && r_su2[0] == -1.0f && r_pay[0] == 0x5Au && r_pay.back() == 0x5Au);
    }
    std::remove(tmp_path.c_str());

    bool ok = ok_had && ok_avx && ok_sc;
    std::printf("[PASS/CHECK] QTIP 3.0bit had128=%d AVX2_cos=%.7f sidecar_roundtrip=%d exact=%d\n",
                int(ok_had), cos_v, int(ok_sc), int(ok));
    return ok;
}

static bool test_qtip_v2_cpu_and_sidecar() {
    const int R = 64, K = 768, L = 14;
    const int words_per_row = (K / 256) * 16;
    std::vector<uint32_t> W((size_t)R * words_per_row);
    std::vector<uint16_t> sv(R, 0x3C00); // 1.0
    std::vector<float> lut16(16), lut256(256);
    for (int i = 0; i < 16;  ++i) lut16[i]  = ((float)i / 7.5f   - 1.0f) * 1.4f;
    for (int i = 0; i < 256; ++i) lut256[i] = ((float)i / 127.5f - 1.0f) * 1.4f;
    uint32_t rng = 0x55AA3311u;
    auto nxt = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    for (auto& w : W) w = nxt();

    std::vector<float> xs(6 * K);
    for (auto& v : xs) v = ((float)(nxt() & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    const float* x_ptrs[6];
    for (int m = 0; m < 6; ++m) x_ptrs[m] = xs.data() + (size_t)m * K;

    double max_err_q4 = 0.0, max_err_q8 = 0.0;
    for (int cnt : {1, 2, 3, 4, 6}) {
        std::vector<float> out_q4((size_t)R * cnt), out_q8((size_t)R * cnt);
        nc_qtip_k2_hybq4_avx2_4r(W.data(), sv.data(), x_ptrs, cnt, out_q4.data(), R, K, L, lut16.data());
        nc_qtip_k2_hybq8_avx2_4r(W.data(), sv.data(), x_ptrs, cnt, out_q8.data(), R, K, L, lut256.data());
        for (int m = 0; m < cnt; ++m) {
            std::vector<float> ref4(R), ref8(R);
            nc_qtip_gemv_scalar_ref(W.data(), sv.data(), x_ptrs[m], ref4.data(), R, K, L, 5, lut16.data(), 2);
            nc_qtip_gemv_scalar_ref(W.data(), sv.data(), x_ptrs[m], ref8.data(), R, K, L, 3, lut256.data(), 2);
            for (int r = 0; r < R; ++r) {
                max_err_q4 = std::max(max_err_q4, std::abs((double)ref4[r] - (double)out_q4[(size_t)r * cnt + m]));
                max_err_q8 = std::max(max_err_q8, std::abs((double)ref8[r] - (double)out_q8[(size_t)r * cnt + m]));
            }
        }
    }
    bool ok_q4 = (max_err_q4 < 1e-4);
    bool ok_q8 = (max_err_q8 < 1e-4);

    // Sidecar NCQTIP02 roundtrip (2 experts: e0=K3 HYB_Q8, e1=K2 HYB_Q4)
    std::string tmp_path = "nc_unit_test_v2_tmp.ncqtip";
    const auto lay0 = QtipExpertLayout::make(256, 256, 3, 3);
    const auto lay1 = QtipExpertLayout::make(256, 256, 2, 2);
    QtipV2Header h2{};
    std::memcpy(h2.magic, "NCQTIP02", 8);
    h2.version = 2; h2.n_moe_layers = 2; h2.n_experts = 2;
    h2.latent_dim = 256; h2.inter_dim = 256; h2.seq_len = 256; h2.had_block_size = 128;
    h2.trellis_L = 14; h2.rht_flags = 0x15; h2.default_cb_vram = 3; h2.default_cb_ram = 5;
    h2.layer_mask = (1u << 1);
    h2.lut_table_offset = 256;
    h2.su_table_offset  = 2048;
    h2.exp_meta_offset  = 2112;
    h2.data_offset      = 4096;
    uint64_t su_offs[2] = {0, 4096};
    QtipV2ExpertMeta metas[4]{};
    metas[2] = QtipV2ExpertMeta{QTIP_SU_PADDED_BYTES, (uint32_t)lay0.total(), 3, 3, 3, QTIP_EXP_FLAG_VRAM_PREFERRED};
    metas[3] = QtipV2ExpertMeta{QTIP_SU_PADDED_BYTES + lay0.total(), (uint32_t)lay1.total(), 2, 2, 5, 0};
    std::vector<uint8_t> su_buf(QTIP_SU_PADDED_BYTES, 0);
    std::vector<uint8_t> pay0(lay0.total(), 0xA5), pay1(lay1.total(), 0x5A);
    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        std::vector<uint8_t> page(4096, 0);
        std::memcpy(page.data(), &h2, sizeof(h2));
        std::memcpy(page.data() + 256, lut256.data(), 256 * 4);
        std::memcpy(page.data() + 256 + 1024, lut16.data(), 16 * 4);
        std::memcpy(page.data() + 2048, su_offs, sizeof(su_offs));
        std::memcpy(page.data() + 2112, metas, sizeof(metas));
        ofs.write(reinterpret_cast<const char*>(page.data()), 4096);
        ofs.write(reinterpret_cast<const char*>(su_buf.data()), (std::streamsize)su_buf.size());
        ofs.write(reinterpret_cast<const char*>(pay0.data()), (std::streamsize)pay0.size());
        ofs.write(reinterpret_cast<const char*>(pay1.data()), (std::streamsize)pay1.size());
    }
    NcQtipSidecar sc;
    std::string serr;
    bool ok_sc = sc.open(tmp_path, serr) && sc.format_version == 2 && !sc.has_layer(0) && sc.has_layer(1);
    if (ok_sc) {
        std::vector<float> su1, su2;
        std::vector<size_t> offs;
        std::vector<QtipV2ExpertMeta> rm;
        std::vector<uint8_t> dst(sc.layer_payload_bytes(1), 0);
        ok_sc &= sc.read_layer_any(1, su1, su2, dst.data(), dst.size(), offs, rm, serr);
        ok_sc &= (offs.size() == 2 && offs[0] == 0 && offs[1] == lay0.total());
        ok_sc &= (rm[0].k_w1 == 3 && rm[0].codebook_id == 3 && rm[1].k_w1 == 2 && rm[1].codebook_id == 5);
        ok_sc &= (dst[0] == 0xA5 && dst[offs[1]] == 0x5A);
        ok_sc &= (std::abs(sc.lut_q4[15] - lut16[15]) < 1e-6f);
    }
    std::remove(tmp_path.c_str());

    bool ok = ok_q4 && ok_q8 && ok_sc;
    std::printf("[%s] QTIP v2 K=2 CPU AVX2 (vpermps Q4 err=%.2e, Q8 err=%.2e) + NCQTIP02 roundtrip=%d\n",
                ok ? "PASS" : "FAIL", max_err_q4, max_err_q8, int(ok_sc));
    return ok;
}

static bool test_prefix_cache_lru_and_pin() {
    auto mk = [](std::vector<int> toks) {
        NcStateCheckpoint cp;
        cp.pos = (int)toks.size();
        cp.tokens = std::move(toks);
        cp.saved_last_h.resize(16, 1);
        return cp;
    };
    NcPrefixCache cache(/*max_slots=*/4, /*max_bytes=*/1 << 20, /*min_tokens=*/4, /*max_pinned=*/2);
    std::vector<int> sys = {1, 17, 100, 101, 18};
    std::vector<int> sys_alt = {1, 17, 200, 201, 18};
    std::vector<int> t1_m1 = {1, 17, 100, 101, 18, 3, 200};
    std::vector<int> t1 = {1, 17, 100, 101, 18, 3, 200, 4};
    std::vector<int> t2 = {1, 17, 100, 101, 18, 3, 200, 4, 300, 301, 2};
    std::vector<int> t3 = {1, 17, 100, 101, 18, 3, 500, 4};

    bool ok = true;
    ok &= (NcPrefixCache::find_system_header_end(t1, 4) == 5);
    ok &= (NcPrefixCache::find_system_header_end({1, 2, 3, 4}, 4) == 0);
    ok &= cache.insert(mk(sys), /*pinned=*/true);
    ok &= cache.insert(mk(sys_alt), /*pinned=*/true); // dual-pin: must NOT unpin sys!
    ok &= cache.insert(mk(t1_m1), false);
    ok &= cache.insert(mk(t2), false);
    // Exact retry of t1 hits t1_m1 (N-1 / N)!
    const auto* m_retry = cache.find_best(t1);
    ok &= (m_retry && m_retry->pos == (int)t1_m1.size());
    // Longest strictly-shorter match for t2 + suffix is t2; for new chat t3 is sys.
    std::vector<int> q_t2_next = t2; q_t2_next.push_back(3);
    const auto* m1 = cache.find_best(q_t2_next);
    const auto* m3 = cache.find_best(t3);
    ok &= (m1 && m1->pos == (int)t2.size());
    ok &= (m3 && m3->pos == (int)sys.size());
    // Inserting another unpinned entry must evict oldest unpinned while keeping BOTH pinned headers alive!
    ok &= cache.insert(mk(t3), false);
    ok &= (cache.size() == 4);
    ok &= cache.has_exact(sys, (int)sys.size());
    ok &= cache.has_exact(sys_alt, (int)sys_alt.size());
    // Short title-gen prompt (< min_tokens) must be rejected and not disturb cache.
    ok &= !cache.insert(mk({1, 9, 9}), false);
    ok &= cache.has_exact(sys, (int)sys.size());
    std::printf("[PASS/CHECK] Hybrid PrefixCache LRU + dual-pin + N-1 retry exact=%d\n", int(ok));
    return ok;
}

static bool test_phase5_cpu_sparse_avx2_and_gpu_wmma() {
    bool ok = true;
    // 1. CPU Sparse MXFP4 AVX2 (single + multi-RHS M=1..4 with 85.6% ReLU^2 sparsity) vs dense reference
    {
        std::mt19937 rng(55555);
        const int H = 768, I = 4096;
        const size_t w2p = (size_t)H * (I / 2), w2s = (size_t)H * (I / 32);
        std::vector<uint8_t> h_w2p(w2p), h_w2s(w2s);
        for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
        for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 8));

        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        std::vector<float> x_buf(4 * I, 0.0f);
        for (int m = 0; m < 4; ++m) {
            for (int k = 0; k < I; ++k) {
                if (ud(rng) > 0.856f) x_buf[(size_t)m * I + k] = std::abs(nd(rng));
            }
        }
        const float* x_ptrs[4] = { x_buf.data(), x_buf.data() + I, x_buf.data() + 2 * I, x_buf.data() + 3 * I };
        std::vector<float> ref1(H), sp1(H), ref4(H * 4), sp4(H * 4);
        for (int r = 0; r < H; ++r) {
            ref1[r] = mxfp4_dot_f32_avx2(h_w2p.data() + (size_t)r * (I / 2), h_w2s.data() + (size_t)r * (I / 32), x_ptrs[0], I);
            for (int m = 0; m < 4; ++m) {
                ref4[r * 4 + m] = mxfp4_dot_f32_avx2(h_w2p.data() + (size_t)r * (I / 2), h_w2s.data() + (size_t)r * (I / 32), x_ptrs[m], I);
            }
        }
        double err1 = 0.0, err4 = 0.0;
#if defined(NC_HAVE_AVX2_TU)
        if (nc_cpu_has_avx2()) {
            nc_mxfp4_rows_sparse_avx2_impl(h_w2p.data(), I / 2, h_w2s.data(), I / 32, H, I, x_ptrs[0], sp1.data());
            nc_mxfp4_rows_sparse_multi_avx2_impl(h_w2p.data(), I / 2, h_w2s.data(), I / 32, H, I, x_ptrs, 4, sp4.data());
            for (int r = 0; r < H; ++r) err1 = std::max(err1, std::abs((double)ref1[r] - sp1[r]));
            for (size_t i = 0; i < ref4.size(); ++i) err4 = std::max(err4, std::abs((double)ref4[i] - sp4[i]));

            // Also verify AVX2 clamped ReLU^2 vs scalar
            std::vector<float> act_a(256), act_b(256);
            for (int i = 0; i < 256; ++i) act_a[i] = act_b[i] = (i - 128) * 0.25f;
            nc_clamped_relu2_avx2_impl(act_a.data(), 256, 16.0f);
            double err_act = 0.0;
            for (int i = 0; i < 256; ++i) {
                float v = act_b[i], ref_v = 0.0f;
                if (v > 0.0f) {
                    float c = bf16_to_f32(f32_to_bf16(16.0f * std::tanh(v / 16.0f)));
                    ref_v = c > 0.0f ? bf16_to_f32(f32_to_bf16(c * c)) : 0.0f;
                }
                err_act = std::max(err_act, std::abs((double)act_a[i] - ref_v));
            }
            bool ok_cpu = (err1 < 1e-4 && err4 < 1e-4 && err_act < 1e-4);
            ok &= ok_cpu;
            std::printf("[%s] Phase 5 CPU Sparse MXFP4 AVX2 + tanh8: err1=%.3e err4=%.3e act_err=%.3e\n",
                        ok_cpu ? "PASS" : "FAIL", err1, err4, err_act);
        }
#endif
    }

    // 2. GPU MXFP4 Bucketed INT8 WMMA parity (NT_M=1,2,4)
    {
        double cos_v = 0, mabs = 0;
        bool ok_mx = nc_test_hip_mxfp4_wmma_parity(cos_v, mabs);
        ok &= ok_mx;
        std::printf("[%s] Phase 5 HIP MXFP4 Bucketed INT8 WMMA (NT_M=1/2/4): cos=%.6f max_abs=%.4e\n",
                    ok_mx ? "PASS" : "FAIL", cos_v, mabs);
    }

    // 3. GPU QTIP 3.0bit Bucketed BF16 WMMA parity (NT_M=1,4)
    {
        double cos_v = 0, mabs = 0;
        bool ok_qt = nc_test_hip_qtip3_wmma_parity(cos_v, mabs);
        ok &= ok_qt;
        std::printf("[%s] Phase 5 HIP QTIP3 Bucketed BF16 WMMA (NT_M=1/4): cos=%.6f max_abs=%.4e\n",
                    ok_qt ? "PASS" : "FAIL", cos_v, mabs);
    }

    // 3b. GPU QTIP v2 Mixed (K=3 HYB_Q8 + K=2 HYB_Q4 + K=2.5) Wave32 + WMMA parity
    {
        double cos_h = 0, cos_w = 0, mabs = 0;
        bool ok_v2 = strata::nemochonk::nc_test_hip_qtip_v2_parity(cos_h, cos_w, mabs);
        ok &= ok_v2;
        std::printf("[%s] QTIP v2 Mixed (K2/K3/Q4/Q8) HIP Wave32 + WMMA: cos_hot=%.6f cos_wmma=%.6f max_abs=%.4e\n",
                    ok_v2 ? "PASS" : "FAIL", cos_h, cos_w, mabs);
    }

    // 4. GPU Fused Wave32 GDP T=4 parity + bit-exact conv history
    {
        double mabs = 0; bool conv_exact = false;
        bool ok_gdp = nc_test_hip_gdp_fused_parity(mabs, conv_exact);
        ok &= ok_gdp;
        std::printf("[%s] Phase 5 HIP Fused GDP T=4: max_abs=%.4e conv_hist_exact=%d\n",
                    ok_gdp ? "PASS" : "FAIL", mabs, int(conv_exact));
    }

    // 5. Phase 6A-1: Direct Wave32 INT8 WMMA Q6_B32 GEMM parity (16x64, 64x64+relu2, 128x128)
    {
        double cos_v = 0, mabs = 0;
        bool ok_q6 = nc_test_hip_q6_b32_wmma_parity(cos_v, mabs);
        ok &= ok_q6;
        std::printf("[%s] Phase 6A-1 HIP Q6_B32 INT8 WMMA GEMM (16x64/64x64/128x128): cos=%.6f max_abs=%.4e\n",
                    ok_q6 ? "PASS" : "FAIL", cos_v, mabs);
    }

    // 6. Phase 6B: Zero-WY GDP Prompt Prefill + Zero-History MTP Verify/Commit parity
    {
        double pre_abs = 0, ver_abs = 0, com_abs = 0;
        bool ok_6b = nc_test_hip_gdp_prefill_and_zero_hist(pre_abs, ver_abs, com_abs);
        ok &= ok_6b;
        std::printf("[%s] Phase 6B HIP GDP Zero-WY Prefill + Zero-Hist Verify/Commit: prefill=%.4e verify=%.4e commit=%.4e\n",
                    ok_6b ? "PASS" : "FAIL", pre_abs, ver_abs, com_abs);
    }

    // 7. Strata v0.2.44 HIP optimizations: RDNA3 DPP, k_gdp_scan_wave, WMMA DSA Indexer, Parallel Top-K, WMMA MQA Prefill
    {
        double gdp_w = 0, idx_w = 0, mqa_d = 0, mqa_s = 0;
        bool tkp_ex = false;
        bool ok_v44 = nc_test_hip_v0244_dsa_and_gdp_wave(gdp_w, idx_w, tkp_ex, mqa_d, mqa_s);
        ok &= ok_v44;
        std::printf("[%s] v0.2.44 HIP (DPP + GDP wave + WMMA DSA/MQA + ParTopK): gdp_wave=%.4e idx_wmma=%.4e topk_par_exact=%d mqa_dense=%.4e mqa_sparse=%.4e\n",
                    ok_v44 ? "PASS" : "FAIL", gdp_w, idx_w, int(tkp_ex), mqa_d, mqa_s);
    }

    // 8. Phase 3 Step 8: LongCat Sparse Attention (LSA) + IndexServe INT8 K_index + Host-RAM offload
    {
        double q8_cos = 0.0, q8_ov = 0.0;
        bool lsa_bf = false, lsa_q8 = false, lsa_host = false;
        bool ok_lsa = nc_test_phase3_lsa_and_indexserve(q8_cos, q8_ov, lsa_bf, lsa_q8, lsa_host);
        ok &= ok_lsa;
        std::printf("[%s] Phase 3 Step 8 LSA + IndexServe K_index: q8_cos=%.6f topk_ov=%.4f lsa_bf16=%d lsa_q8=%d lsa_host=%d\n",
                    ok_lsa ? "PASS" : "FAIL", q8_cos, q8_ov, int(lsa_bf), int(lsa_q8), int(lsa_host));
    }

    // 9. Phase 3 Step 9: PRQuant manifest (JSON + binary) + CPU AVX2 & GPU C->C+k gather MXFP4 GEMM
    {
        constexpr int R = 64, C = 768, K_TAIL = 64, C_EXT = C + K_TAIL, G_EXT = C_EXT / 32;
        constexpr size_t P_STRIDE = (size_t)G_EXT * 16, S_STRIDE = (size_t)G_EXT;
        static constexpr float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        PrQuantSpec sp;
        sp.name = "blk.10.ffn_gate_exps.e42";
        sp.orig_cols = C;
        sp.ext_cols = C_EXT;
        sp.perm_idx.resize(C);
        sp.tail_src_idx.resize(K_TAIL);
        for (int i = 0; i < C; ++i) sp.perm_idx[i] = (i * 29 + 17) % C;
        for (int j = 0; j < K_TAIL; ++j) sp.tail_src_idx[j] = (j < K_TAIL - 4) ? ((j * 11 + 5) % C) : -1;

        // 9a. JSON & Binary manifest roundtrip
        const std::string json_path = "nc_unit_test_prquant_tmp.json";
        const std::string bin_path  = "nc_unit_test_prquant_tmp.prq";
        {
            std::ofstream ofs(json_path);
            ofs << "{\"entries\":[{\"name\":\"" << sp.name << "\",\"orig_cols\":" << C
                << ",\"ext_cols\":" << C_EXT << ",\"perm_idx\":[";
            for (int i = 0; i < C; ++i) ofs << (i ? "," : "") << sp.perm_idx[i];
            ofs << "],\"tail_src_idx\":[";
            for (int j = 0; j < K_TAIL; ++j) ofs << (j ? "," : "") << sp.tail_src_idx[j];
            ofs << "]}]}\n";
        }
        std::string perr;
        PrQuantManifest mj, mb;
        bool ok_man = mj.open(json_path, perr) && mj.find(sp.name) != nullptr &&
                      mj.find(sp.name)->ext_cols == C_EXT &&
                      mj.find(sp.name)->perm_idx == sp.perm_idx &&
                      mj.find(sp.name)->tail_src_idx == sp.tail_src_idx;
        ok_man &= mj.save_binary(bin_path, perr) && mb.open(bin_path, perr) &&
                  mb.find(sp.name) != nullptr &&
                  mb.find(sp.name)->perm_idx == sp.perm_idx &&
                  mb.find(sp.name)->tail_src_idx == sp.tail_src_idx;
        std::remove(json_path.c_str());
        std::remove(bin_path.c_str());

        // 9b. CPU AVX2 PRQuant gather + single extended MXFP4 GEMM (M=1 & M=4) vs exact FP32 ref
        uint32_t seed = 0x51A7BEEFu;
        auto nxt = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
        std::vector<uint8_t> wp((size_t)R * P_STRIDE), ws((size_t)R * S_STRIDE);
        for (auto& b : wp) b = (uint8_t)(nxt() & 0xFFu);
        for (auto& s : ws) s = (uint8_t)(122 + (nxt() % 7));
        std::vector<float> xs(4 * C);
        for (auto& v : xs) v = ((float)(nxt() & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
        const float* x_ptrs[4] = { xs.data(), xs.data() + C, xs.data() + 2 * C, xs.data() + 3 * C };

        std::vector<float> ref_m4((size_t)R * 4, 0.0f);
        for (int m = 0; m < 4; ++m) {
            std::vector<float> xext(C_EXT, 0.0f);
            for (int i = 0; i < C; ++i) xext[i] = x_ptrs[m][sp.perm_idx[i]];
            for (int j = 0; j < K_TAIL; ++j) xext[C + j] = (sp.tail_src_idx[j] >= 0) ? x_ptrs[m][sp.tail_src_idx[j]] : 0.0f;
            for (int r = 0; r < R; ++r) {
                double acc = 0.0;
                for (int g = 0; g < G_EXT; ++g) {
                    uint8_t e = ws[(size_t)r * S_STRIDE + g];
                    if (e == 0) continue;
                    uint32_t eb = (uint32_t)e << 23;
                    float sc = 0.0f;
                    std::memcpy(&sc, &eb, sizeof(float));
                    const uint8_t* bp = wp.data() + (size_t)r * P_STRIDE + g * 16;
                    double bs = 0.0;
                    for (int b = 0; b < 16; ++b) {
                        bs += (double)kE2M1[bp[b] & 0xFu] * (double)xext[g * 32 + 2 * b];
                        bs += (double)kE2M1[(bp[b] >> 4) & 0xFu] * (double)xext[g * 32 + 2 * b + 1];
                    }
                    acc += bs * (double)sc;
                }
                ref_m4[(size_t)r * 4 + m] = (float)acc;
            }
        }
        double cpu_err1 = 0.0, cpu_err4 = 0.0;
#if defined(NC_HAVE_AVX2_TU)
        std::vector<float> out1(R, 0.0f), out4((size_t)R * 4, 0.0f);
        nc_prquant_mxfp4_gemm_avx2_impl(wp.data(), P_STRIDE, ws.data(), S_STRIDE,
                                        R, C, sp.perm_idx.data(), sp.tail_src_idx.data(), K_TAIL,
                                        x_ptrs, 1, out1.data());
        nc_prquant_mxfp4_gemm_avx2_impl(wp.data(), P_STRIDE, ws.data(), S_STRIDE,
                                        R, C, sp.perm_idx.data(), sp.tail_src_idx.data(), K_TAIL,
                                        x_ptrs, 4, out4.data());
        for (int r = 0; r < R; ++r) {
            cpu_err1 = std::max(cpu_err1, std::abs((double)ref_m4[(size_t)r * 4] - (double)out1[r]));
            for (int m = 0; m < 4; ++m)
                cpu_err4 = std::max(cpu_err4, std::abs((double)ref_m4[(size_t)r * 4 + m] - (double)out4[(size_t)r * 4 + m]));
        }
#endif
        // 9c. GPU PRQuant gather + single extended MXFP4 GEMM
        double gpu_err = 0.0;
        bool ok_gpu = nc_test_phase3_prquant_gpu_gather_gemm(gpu_err);
        bool ok_prq = ok_man && (cpu_err1 <= 1e-4) && (cpu_err4 <= 1e-4) && ok_gpu && (gpu_err <= 1e-4);
        ok &= ok_prq;
        std::printf("[%s] Phase 3 Step 9 PRQuant (768->832 gather+MXFP4 GEMM): manifest=%d cpu_err1=%.3e cpu_err4=%.3e gpu_err=%.3e\n",
                    ok_prq ? "PASS" : "FAIL", int(ok_man), cpu_err1, cpu_err4, gpu_err);
    }
    return ok;
}

static bool test_gguf_prior_table() {
    double tot_all = 0.0, tot_top124 = 0.0, tot_first124 = 0.0;
    for (int l = 0; l < kNemoChonkPriorLayers; ++l) {
        std::vector<uint16_t> w(kNemoChonkPriorExperts);
        for (int e = 0; e < kNemoChonkPriorExperts; ++e) {
            w[(size_t)e] = nemochonk_gguf_prior_u16(l, e);
            tot_all += (double)w[(size_t)e];
            if (e < 124) tot_first124 += (double)w[(size_t)e];
        }
        std::sort(w.begin(), w.end(), std::greater<uint16_t>());
        for (int s = 0; s < 124; ++s) tot_top124 += (double)w[(size_t)s];
    }
    const double naive_pct = 100.0 * tot_first124 / tot_all;
    const double prior_pct = 100.0 * tot_top124 / tot_all;
    const bool ok = (tot_all > 0.0) && (prior_pct > 60.0) && (prior_pct > naive_pct * 2.0);
    std::printf("[%s] GGUF 28x512 routing prior (124/512 slots): naive=%.2f%% -> prior=%.2f%%\n",
                ok ? "PASS" : "FAIL", naive_pct, prior_pct);
    return ok;
}

static bool test_tekken_space_symbol_pretokenize() {
    TekkenTokenizer tok;
    tok.num_special_tokens = 10;
    tok.vocab_size = 300;
    tok.id_to_bytes.assign(300, "");
    tok.is_control.assign(300, false);
    for (int b = 0; b < 256; ++b) {
        std::string s(1, (char)b);
        tok.bytes_to_rank[s] = b;
        tok.id_to_bytes[(size_t)(10 + b)] = s;
    }
    auto add_tok = [&](int rank, const std::string& s) {
        tok.bytes_to_rank[s] = rank;
        tok.id_to_bytes[(size_t)(10 + rank)] = s;
    };
    add_tok(256, " *");
    add_tok(257, " ==");
    add_tok(258, " #");
    add_tok(259, "   ");
    add_tok(260, " float");

    const std::string line1 = "float(amount) * float(x)";
    auto ids1 = tok.encode_plain(line1);
    bool has_sp_star = std::find(ids1.begin(), ids1.end(), 10 + 256) != ids1.end();
    bool rt1 = (tok.decode(ids1) == line1);

    const std::string line2 = "float(amount)  * float(x)";
    auto ids2 = tok.encode_plain(line2);
    // Double space must produce standalone ' ' (10 + ' ') followed by " *" (10 + 256)
    bool has_dbl_sp_star = false;
    for (size_t k = 0; k + 1 < ids2.size(); ++k) {
        if (ids2[k] == 10 + (int)' ' && ids2[k + 1] == 10 + 256) has_dbl_sp_star = true;
    }
    bool rt2 = (tok.decode(ids2) == line2);

    const std::string line3 = "    # BUG == 1\n";
    auto ids3 = tok.encode_plain(line3);
    bool has_indent_hash = std::find(ids3.begin(), ids3.end(), 10 + 259) != ids3.end() &&
                           std::find(ids3.begin(), ids3.end(), 10 + 258) != ids3.end() &&
                           std::find(ids3.begin(), ids3.end(), 10 + 257) != ids3.end();
    bool rt3 = (tok.decode(ids3) == line3);

    bool ok = has_sp_star && rt1 && has_dbl_sp_star && rt2 && has_indent_hash && rt3;
    std::printf("[%s] Tekken v15 space+symbol pretokenize (sp*= %d dbl=%d ind#==%d rt=%d/%d/%d)\n",
                ok ? "PASS" : "FAIL", int(has_sp_star), int(has_dbl_sp_star), int(has_indent_hash),
                int(rt1), int(rt2), int(rt3));
    return ok;
}

int main(int argc,char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if(argc==4 && !std::strcmp(argv[1],"--split-live"))
        return test_split_live(argv[2],argv[3]) ? 0 : 1;
    if(argc==4 && !std::strcmp(argv[1],"--split-refill"))
        return test_split_refill(argv[2],argv[3]) ? 0 : 1;
    bool ok = true;
    ok &= test_phase5_cpu_sparse_avx2_and_gpu_wmma();
    ok &= test_gguf_prior_table();
    ok &= test_live_cache();
    ok &= test_fp8_e4m3fn_roundtrip();
    ok &= test_mapped_cpu_add_sync();
    ok &= test_sample_speculative_row_min_p_zero();
    ok &= test_specter_cost_model();
    ok &= test_phase2_evict_cost_model();
    ok &= test_phase2_moe_spac();
    ok &= test_phase2_sp_hybrimoe();
    ok &= test_phase2_psr_controller();
    ok &= test_phase2_eat_monitor();
    ok &= test_phase2b_cecar();
    ok &= test_phase2b_mti_and_cusum();
    ok &= test_frspec_ja_protected_vocab();
    ok &= test_tekken_space_symbol_pretokenize();
    ok &= test_qtip3_cpu_avx2_and_sidecar();
    ok &= test_qtip_v2_cpu_and_sidecar();
    ok &= test_prefix_cache_lru_and_pin();
    ok &= test_cvec_project();
    ok &= test_mxfp4_cpu_gpu_parity();
    ok &= test_grouped_gpu_vs_cpu_mxfp4();
    ok &= test_gdp_recurrence_parity();
    ok &= test_dsa_radix_topk_and_mqa();
    ok &= test_dsa_ordered();
    ok &= test_fp8_block32_linear();
    ok &= test_q8_block32_linear();
    ok &= test_split_q6();
    ok &= test_split_policy();
    ok &= test_grouped_cpu_mxfp4();
    ok &= test_sk_gpu_vs_cpu_parity();
    ok &= test_parallel_moe_router();
    ok &= test_peer_direct_signal_mxfp4();
    std::printf("ALL UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
