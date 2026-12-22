// nc_gdp_prefill_hip.cuh - Phase 6B: Zero-WY GDP Prefill + Zero-History MTP Verify/Commit for HIP (gfx1101)
// Adapted from upstream Strata ncx_gdp_prefill.cuh (MIT) for 3-pointer GdpWeights (q/k/v_conv1d) on Wave32 HIP.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::nemochonk::hip_gdp_prefill {

constexpr int FUSED_STRIDE = 18528;  // DQ(3072) + DK(9216) + DV(4608) + DG(1536) + DD(24) + DB(72)
constexpr int Q_OFF = 0;
constexpr int K_OFF = 3072;
constexpr int V_OFF = 12288;
constexpr int G_OFF = 16896;
constexpr int D_OFF = 18432;
constexpr int B_OFF = 18456;
constexpr int QKV_C = 16896;         // 3072 + 9216 + 4608
constexpr int CONV_BT = 256;

struct GdpCommitDesc {
    const __nv_bfloat16* ver_fused;   // [4, 18528]
    const __nv_bfloat16* q_conv_w;    // [3072, 4]
    const __nv_bfloat16* k_conv_w;    // [9216, 4]
    const __nv_bfloat16* v_conv_w;    // [4608, 4]
    const float*         A_log;       // [24]
    const float*         dt_bias;     // [24]
    __nv_bfloat16*       q_conv;      // [3072, 3]
    __nv_bfloat16*       k_conv;      // [9216, 3]
    __nv_bfloat16*       v_conv;      // [4608, 3]
    float*               ssm;         // [24, 64, 128]
};

inline bool prompt_enabled() {
#if defined(__HIP_PLATFORM_AMD__)
    // Phase 6B-1 bench on RX 7800 XT (gfx1101): opt-in only (STRATA_GDP_PREFILL=prompt).
    // Sequential scan was ~29 ms/layer slower than rocBLAS WY GEMM at T=4096 (stage0 424.5 vs 336.2 ms);
    // enable STRATA_GDP_PREFILL=prompt when prioritizing 74.8 MiB VRAM recovery over prefill speed.
    static const bool en = []() {
        const char* e = std::getenv("STRATA_GDP_PREFILL");
        if (e && (std::strcmp(e, "prompt") == 0 || std::strcmp(e, "PROMPT") == 0 || e[0] == '1')) return true;
        return false;
    }();
    return en;
#else
    return false;
#endif
}

inline bool zero_hist_enabled() {
#if defined(__HIP_PLATFORM_AMD__)
    static const bool en = []() {
        const char* e = std::getenv("STRATA_GDP_ZERO_HIST");
        return !(e && e[0] == '0');
    }();
    return en;
#else
    return false;
#endif
}

__device__ __forceinline__ float bf2f_u(const __nv_bfloat16& x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f2bf_u(float x) { return __float2bfloat16(x); }

__device__ __forceinline__ float4 ld_bf16x4(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                       __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float wsum32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Phase 1 of in-place tiled conv1d: snapshot tile boundary halos [n_tiles, 3, QKV_C] and update live q/k/v_conv state.
static __global__ void __launch_bounds__(256) k_gdp_save_halos(
    const __nv_bfloat16* __restrict__ fused, int T, int n_tiles,
    __nv_bfloat16* __restrict__ q_conv, __nv_bfloat16* __restrict__ k_conv, __nv_bfloat16* __restrict__ v_conv,
    __nv_bfloat16* __restrict__ halo) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= QKV_C) return;
    __nv_bfloat16* st;
    if (c < K_OFF) st = q_conv + (size_t)c * 3;
    else if (c < V_OFF) st = k_conv + (size_t)(c - K_OFF) * 3;
    else st = v_conv + (size_t)(c - V_OFF) * 3;

    const __nv_bfloat16 s0 = st[0], s1 = st[1], s2 = st[2];
    halo[(size_t)0 * QKV_C + c] = s0;
    halo[(size_t)1 * QKV_C + c] = s1;
    halo[(size_t)2 * QKV_C + c] = s2;

    for (int tb = 1; tb < n_tiles; ++tb) {
        const int base = tb * CONV_BT;
        halo[((size_t)tb * 3 + 0) * QKV_C + c] = fused[(size_t)(base - 3) * FUSED_STRIDE + c];
        halo[((size_t)tb * 3 + 1) * QKV_C + c] = fused[(size_t)(base - 2) * FUSED_STRIDE + c];
        halo[((size_t)tb * 3 + 2) * QKV_C + c] = fused[(size_t)(base - 1) * FUSED_STRIDE + c];
    }

    if (T >= 3) {
        st[0] = fused[(size_t)(T - 3) * FUSED_STRIDE + c];
        st[1] = fused[(size_t)(T - 2) * FUSED_STRIDE + c];
        st[2] = fused[(size_t)(T - 1) * FUSED_STRIDE + c];
    } else if (T == 2) {
        st[0] = s2;
        st[1] = fused[(size_t)0 * FUSED_STRIDE + c];
        st[2] = fused[(size_t)1 * FUSED_STRIDE + c];
    } else if (T == 1) {
        st[0] = s1;
        st[1] = s2;
        st[2] = fused[(size_t)0 * FUSED_STRIDE + c];
    }
}

// Phase 2 of in-place tiled conv1d: grid(QKV_C / 128, n_tiles), 128 threads/block.
static __global__ void __launch_bounds__(128) k_gdp_conv1d_silu_tiled_inplace(
    __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ q_conv_w,
    const __nv_bfloat16* __restrict__ k_conv_w,
    const __nv_bfloat16* __restrict__ v_conv_w,
    const __nv_bfloat16* __restrict__ halo, int T) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= QKV_C) return;
    const int tb = blockIdx.y;
    const int t0 = tb * CONV_BT;
    const int t1 = min(T, t0 + CONV_BT);

    const __nv_bfloat16* wp;
    if (c < K_OFF) wp = q_conv_w + (size_t)c * 4;
    else if (c < V_OFF) wp = k_conv_w + (size_t)(c - K_OFF) * 4;
    else wp = v_conv_w + (size_t)(c - V_OFF) * 4;

    const float4 wv = ld_bf16x4(wp);
    float s0 = bf2f_u(halo[((size_t)tb * 3 + 0) * QKV_C + c]);
    float s1 = bf2f_u(halo[((size_t)tb * 3 + 1) * QKV_C + c]);
    float s2 = bf2f_u(halo[((size_t)tb * 3 + 2) * QKV_C + c]);

    for (int t = t0; t < t1; ++t) {
        __nv_bfloat16* p = fused + (size_t)t * FUSED_STRIDE + c;
        const float x = bf2f_u(*p);
        const float y = fmaf(s0, wv.x, fmaf(s1, wv.y, fmaf(s2, wv.z, x * wv.w)));
        *p = f2bf_u(silu_f(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
}

// Gram-coupled warp-specialized GDP prompt scan (B = 8 tokens -> M = 24 Householder-3 steps).
// Grid: dim3(H, 8), 128 threads (4 warps x 2 dv rows = 8 dv rows/block). Zero rocBLAS, zero WY workspace!
static __global__ void __launch_bounds__(128, 4) k_gdp_scan_prompt(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
    int T, int H, float decay_lower_bound) {
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sK[24][128];
    __shared__ __align__(16) float sQ[8][128];
    __shared__ float sG[24][25];
    __shared__ float sAQ[8][25];
    __shared__ float sV[24][8];
    __shared__ float sSK[8][24];
    __shared__ float sSQ[8][8];
    __shared__ float sU[8][24];
    __shared__ float s_beta[24];
    __shared__ float s_gp[8];
    __shared__ float s_ge[8];
    __shared__ float s_gr[8][8];

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (size_t)h * 64 * 128);
    float4 s0 = head_state4[(size_t)(dv0 + wid * 2) * 32 + lane];
    float4 s1 = head_state4[(size_t)(dv0 + wid * 2 + 1) * 32 + lane];

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t0 = 0; t0 < T; t0 += 8) {
        const int tc = min(8, T - t0);
        const int mc = tc * 3;

        for (int idx = wid; idx < 32; idx += 4) {
            if (idx < 24) {
                if (idx < mc) {
                    const int tl = idx / 3;
                    const int u = idx - tl * 3;
                    const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                    const float4 kv = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
                    const float ksq = wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
                    const float kinv = rsqrtf(ksq + 1e-6f);
                    *reinterpret_cast<float4*>(&sK[idx][lane * 4]) = make_float4(kv.x * kinv, kv.y * kinv, kv.z * kinv, kv.w * kinv);
                    if (lane < 8) {
                        sV[idx][lane] = bf2f_u(row[V_OFF + (h * 3 + u) * 64 + dv0 + lane]);
                    }
                    if (lane == 0) {
                        s_beta[idx] = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
                    }
                }
            } else {
                const int ql = idx - 24;
                if (ql < tc) {
                    const __nv_bfloat16* row = fused + (size_t)(t0 + ql) * FUSED_STRIDE;
                    const float4 qv = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
                    const float qsq = wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
                    const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
                    *reinterpret_cast<float4*>(&sQ[ql][lane * 4]) = make_float4(qv.x * qinv, qv.y * qinv, qv.z * qinv, qv.w * qinv);
                }
            }
        }
        if (tid < 8) {
            float g_val = 1.0f;
            if (tid < tc) {
                const float d_in = bf2f_u(fused[(size_t)(t0 + tid) * FUSED_STRIDE + D_OFF + h]) + bias_h;
                g_val = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
            }
            s_gp[tid] = g_val;
        }
        __syncthreads();

        if (tid < 8) {
            float f = 1.0f;
            for (int b = tid; b >= 0; --b) {
                s_gr[tid][b] = f;
                f *= s_gp[b];
            }
            s_ge[tid] = f;
        }
        __syncthreads();
        if (tid < 8) {
            const float gp_t = s_ge[tid];
            s_gp[tid] = gp_t;
            s_ge[tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
        }
        __syncthreads();

        for (int i = 0; i < mc; ++i) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
            const float d0 = wsum32(s0.x * k4.x + s0.y * k4.y + s0.z * k4.z + s0.w * k4.w);
            const float d1 = wsum32(s1.x * k4.x + s1.y * k4.y + s1.z * k4.z + s1.w * k4.w);
            if (lane == 0) {
                sSK[wid * 2 + 0][i] = d0;
                sSK[wid * 2 + 1][i] = d1;
            }
        }
        for (int q = 0; q < tc; ++q) {
            const float4 q4 = *reinterpret_cast<const float4*>(&sQ[q][lane * 4]);
            const float d0 = wsum32(s0.x * q4.x + s0.y * q4.y + s0.z * q4.z + s0.w * q4.w);
            const float d1 = wsum32(s1.x * q4.x + s1.y * q4.y + s1.z * q4.z + s1.w * q4.w);
            if (lane == 0) {
                sSQ[wid * 2 + 0][q] = d0;
                sSQ[wid * 2 + 1][q] = d1;
            }
        }

        for (int i = 1; i < mc; ++i) {
            const float4 ki = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
            const int ti = i / 3;
            for (int j = wid; j < i; j += 4) {
                const float4 kj = *reinterpret_cast<const float4*>(&sK[j][lane * 4]);
                const float dot = wsum32(ki.x * kj.x + ki.y * kj.y + ki.z * kj.z + ki.w * kj.w);
                if (lane == 0) sG[i][j] = dot * s_gr[ti][j / 3];
            }
        }
        for (int q = 0; q < tc; ++q) {
            const float4 qq = *reinterpret_cast<const float4*>(&sQ[q][lane * 4]);
            const int jend = 3 * (q + 1);
            for (int j = wid; j < jend; j += 4) {
                const float4 kj = *reinterpret_cast<const float4*>(&sK[j][lane * 4]);
                const float dot = wsum32(qq.x * kj.x + qq.y * kj.y + qq.z * kj.z + qq.w * kj.w);
                if (lane == 0) sAQ[q][j] = dot * s_gr[q][j / 3];
            }
        }
        __syncthreads();

        if (tid < 8) {
            const int r = tid;
            for (int i = 0; i < mc; ++i) {
                float acc = s_gp[i / 3] * sSK[r][i];
                for (int j = 0; j < i; ++j) acc = fmaf(sG[i][j], sU[r][j], acc);
                sU[r][i] = s_beta[i] * (sV[i][r] - acc);
            }
            for (int q = 0; q < tc; ++q) {
                float o = s_gp[q] * sSQ[r][q];
                const int jend = 3 * (q + 1);
                for (int j = 0; j < jend; ++j) o = fmaf(sAQ[q][j], sU[r][j], o);
                out[((size_t)(t0 + q) * H + h) * 64 + dv0 + r] = f2bf_u(o);
            }
            for (int i = 0; i < mc; ++i) sU[r][i] *= s_ge[i / 3];
        }
        __syncthreads();

        const float g_tot = s_gp[tc - 1];
        s0.x *= g_tot; s0.y *= g_tot; s0.z *= g_tot; s0.w *= g_tot;
        s1.x *= g_tot; s1.y *= g_tot; s1.z *= g_tot; s1.w *= g_tot;
        for (int i = 0; i < mc; ++i) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
            const float w0 = sU[wid * 2 + 0][i];
            const float w1 = sU[wid * 2 + 1][i];
            s0.x = fmaf(w0, k4.x, s0.x); s0.y = fmaf(w0, k4.y, s0.y); s0.z = fmaf(w0, k4.z, s0.z); s0.w = fmaf(w0, k4.w, s0.w);
            s1.x = fmaf(w1, k4.x, s1.x); s1.y = fmaf(w1, k4.y, s1.y); s1.z = fmaf(w1, k4.z, s1.z); s1.w = fmaf(w1, k4.w, s1.w);
        }
        __syncthreads();
    }

    head_state4[(size_t)(dv0 + wid * 2) * 32 + lane] = s0;
    head_state4[(size_t)(dv0 + wid * 2 + 1) * 32 + lane] = s1;
}

// Exact 64-thread (2-warp) gated RMSNorm reading Gate directly from strided fused[t, G_OFF + h*64 + tid].
static __global__ void __launch_bounds__(64, 8) k_gdp_onorm_gated_strided_exact(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int H, float eps) {
    const int th = blockIdx.x;
    const int t = th / H;
    const int h = th - t * H;
    const int tid = threadIdx.x;  // 0..63
    __shared__ float s_w[2];
    const size_t x_off = (size_t)th * 64 + tid;
    const float xv = bf2f_u(x[x_off]);
    const float zv = bf2f_u(fused[(size_t)t * FUSED_STRIDE + G_OFF + h * 64 + tid]);
    const float g = xv * silu_f(zv);
    const float sq = wsum32(g * g);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    const float inv_rms = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 64.0f) + eps);
    const float wv = bf2f_u(w[(size_t)h * 64 + tid]);
    out[x_off] = f2bf_u(g * inv_rms * wv);
}

// Zero-history read-only speculative verify (leaves q/k/v_conv and ssm completely unmodified!).
static __global__ void __launch_bounds__(128, 4) k_gdp_verify_ro(
    GdpCommitDesc desc, __nv_bfloat16* __restrict__ out,
    int T, int H, float decay_lower_bound) {
    const int h = blockIdx.x;
    const int by = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int dv0 = by * 8 + wid * 2;

    __shared__ __align__(16) __nv_bfloat16 s_q[128];
    __shared__ __align__(16) __nv_bfloat16 s_k[384];
    __shared__ __align__(16) __nv_bfloat16 s_v[192];

    const int qc = h * 128 + tid;
    const float4 qw = ld_bf16x4(desc.q_conv_w + (size_t)qc * 4);
    const __nv_bfloat16* qst = desc.q_conv + (size_t)qc * 3;
    float qs0 = bf2f_u(qst[0]), qs1 = bf2f_u(qst[1]), qs2 = bf2f_u(qst[2]);

    float4 kw[3];
    float ks0[3], ks1[3], ks2[3];
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int kc = (h * 3 + u) * 128 + tid;
        kw[u] = ld_bf16x4(desc.k_conv_w + (size_t)kc * 4);
        const __nv_bfloat16* kst = desc.k_conv + (size_t)kc * 3;
        ks0[u] = bf2f_u(kst[0]); ks1[u] = bf2f_u(kst[1]); ks2[u] = bf2f_u(kst[2]);
    }

    float4 vw[3];
    float vs0[3], vs1[3], vs2[3];
    if (tid < 64) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int vc = (h * 3 + u) * 64 + tid;
            vw[u] = ld_bf16x4(desc.v_conv_w + (size_t)vc * 4);
            const __nv_bfloat16* vst = desc.v_conv + (size_t)vc * 3;
            vs0[u] = bf2f_u(vst[0]); vs1[u] = bf2f_u(vst[1]); vs2[u] = bf2f_u(vst[2]);
        }
    }

    const float4* head_state4 = reinterpret_cast<const float4*>(desc.ssm + (size_t)h * 64 * 128);
    float4 s0 = head_state4[(size_t)dv0 * 32 + lane];
    float4 s1 = head_state4[(size_t)(dv0 + 1) * 32 + lane];

    const float neg_exp_a = -expf(desc.A_log[h]);
    const float bias_h = desc.dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = desc.ver_fused + (size_t)t * FUSED_STRIDE;

        const float qx = bf2f_u(row[Q_OFF + qc]);
        const float qy = fmaf(qs0, qw.x, fmaf(qs1, qw.y, fmaf(qs2, qw.z, qx * qw.w)));
        s_q[tid] = f2bf_u(silu_f(qy));
        qs0 = qs1; qs1 = qs2; qs2 = qx;

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int kc = (h * 3 + u) * 128 + tid;
            const float kx = bf2f_u(row[K_OFF + kc]);
            const float ky = fmaf(ks0[u], kw[u].x, fmaf(ks1[u], kw[u].y, fmaf(ks2[u], kw[u].z, kx * kw[u].w)));
            s_k[u * 128 + tid] = f2bf_u(silu_f(ky));
            ks0[u] = ks1[u]; ks1[u] = ks2[u]; ks2[u] = kx;
        }
        if (tid < 64) {
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int vc = (h * 3 + u) * 64 + tid;
                const float vx = bf2f_u(row[V_OFF + vc]);
                const float vy = fmaf(vs0[u], vw[u].x, fmaf(vs1[u], vw[u].y, fmaf(vs2[u], vw[u].z, vx * vw[u].w)));
                s_v[u * 64 + tid] = f2bf_u(silu_f(vy));
                vs0[u] = vs1[u]; vs1[u] = vs2[u]; vs2[u] = vx;
            }
        }
        __syncthreads();

        const float d_in = bf2f_u(row[D_OFF + h]) + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
        s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
        s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 kv = ld_bf16x4(s_k + u * 128 + lane * 4);
            const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
            const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw_ = kv.w * kinv;

            const float kv0 = wsum32(s0.x * kx + s0.y * ky + s0.z * kz + s0.w * kw_);
            const float kv1 = wsum32(s1.x * kx + s1.y * ky + s1.z * kz + s1.w * kw_);
            const float beta_f = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
            const float v0 = bf2f_u(s_v[u * 64 + dv0]);
            const float v1 = bf2f_u(s_v[u * 64 + dv0 + 1]);
            const float d0 = (v0 - kv0) * beta_f;
            const float d1 = (v1 - kv1) * beta_f;

            s0.x = fmaf(d0, kx, s0.x); s0.y = fmaf(d0, ky, s0.y); s0.z = fmaf(d0, kz, s0.z); s0.w = fmaf(d0, kw_, s0.w);
            s1.x = fmaf(d1, kx, s1.x); s1.y = fmaf(d1, ky, s1.y); s1.z = fmaf(d1, kz, s1.z); s1.w = fmaf(d1, kw_, s1.w);
        }

        const float4 qv = ld_bf16x4(s_q + lane * 4);
        const float qinv = rsqrtf(wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + 1e-6f) * q_scale;
        const float qx_ = qv.x * qinv, qy_ = qv.y * qinv, qz_ = qv.z * qinv, qw_ = qv.w * qinv;
        const float o0 = wsum32(s0.x * qx_ + s0.y * qy_ + s0.z * qz_ + s0.w * qw_);
        const float o1 = wsum32(s1.x * qx_ + s1.y * qy_ + s1.z * qz_ + s1.w * qw_);
        if (lane == 0) {
            __nv_bfloat16* op = out + ((size_t)t * H + h) * 64 + dv0;
            op[0] = f2bf_u(o0);
            op[1] = f2bf_u(o1);
        }
        __syncthreads();
    }
}

// Single-launch race-free multi-layer commit: 1 CTA (256 threads = 8 warps) owns 1 entire (layer, head).
static __global__ void __launch_bounds__(256, 2) k_gdp_commit(
    const GdpCommitDesc* __restrict__ descs, int n_commit, int H, float decay_lower_bound) {
    const int li = blockIdx.x / H;
    const int h = blockIdx.x - li * H;
    const GdpCommitDesc desc = descs[li];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int dv0 = wid * 8;

    __shared__ __align__(16) __nv_bfloat16 s_k[384];
    __shared__ __align__(16) __nv_bfloat16 s_v[192];

    __nv_bfloat16 qs0{}, qs1{}, qs2{};
    float4 kw[3];
    float ks0[3], ks1[3], ks2[3];
    if (tid < 128) {
        const int qc = h * 128 + tid;
        const __nv_bfloat16* qst = desc.q_conv + (size_t)qc * 3;
        qs0 = qst[0]; qs1 = qst[1]; qs2 = qst[2];
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int kc = (h * 3 + u) * 128 + tid;
            kw[u] = ld_bf16x4(desc.k_conv_w + (size_t)kc * 4);
            const __nv_bfloat16* kst = desc.k_conv + (size_t)kc * 3;
            ks0[u] = bf2f_u(kst[0]); ks1[u] = bf2f_u(kst[1]); ks2[u] = bf2f_u(kst[2]);
        }
    }

    float4 vw[3];
    float vs0[3], vs1[3], vs2[3];
    if (tid < 64) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int vc = (h * 3 + u) * 64 + tid;
            vw[u] = ld_bf16x4(desc.v_conv_w + (size_t)vc * 4);
            const __nv_bfloat16* vst = desc.v_conv + (size_t)vc * 3;
            vs0[u] = bf2f_u(vst[0]); vs1[u] = bf2f_u(vst[1]); vs2[u] = bf2f_u(vst[2]);
        }
    }

    float4* head_state4 = reinterpret_cast<float4*>(desc.ssm + (size_t)h * 64 * 128);
    float4 s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) s[r] = head_state4[(size_t)(dv0 + r) * 32 + lane];

    const float neg_exp_a = -expf(desc.A_log[h]);
    const float bias_h = desc.dt_bias[h];

    for (int t = 0; t < n_commit; ++t) {
        const __nv_bfloat16* row = desc.ver_fused + (size_t)t * FUSED_STRIDE;

        if (tid < 128) {
            const int qc = h * 128 + tid;
            qs0 = qs1; qs1 = qs2; qs2 = row[Q_OFF + qc];
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int kc = (h * 3 + u) * 128 + tid;
                const float kx = bf2f_u(row[K_OFF + kc]);
                const float ky = fmaf(ks0[u], kw[u].x, fmaf(ks1[u], kw[u].y, fmaf(ks2[u], kw[u].z, kx * kw[u].w)));
                s_k[u * 128 + tid] = f2bf_u(silu_f(ky));
                ks0[u] = ks1[u]; ks1[u] = ks2[u]; ks2[u] = kx;
            }
        }
        if (tid < 64) {
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int vc = (h * 3 + u) * 64 + tid;
                const float vx = bf2f_u(row[V_OFF + vc]);
                const float vy = fmaf(vs0[u], vw[u].x, fmaf(vs1[u], vw[u].y, fmaf(vs2[u], vw[u].z, vx * vw[u].w)));
                s_v[u * 64 + tid] = f2bf_u(silu_f(vy));
                vs0[u] = vs1[u]; vs1[u] = vs2[u]; vs2[u] = vx;
            }
        }
        __syncthreads();

        const float d_in = bf2f_u(row[D_OFF + h]) + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f;
        }

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 kv = ld_bf16x4(s_k + u * 128 + lane * 4);
            const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
            const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw_ = kv.w * kinv;
            const float beta_f = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float kv_r = wsum32(s[r].x * kx + s[r].y * ky + s[r].z * kz + s[r].w * kw_);
                const float v_r = bf2f_u(s_v[u * 64 + dv0 + r]);
                const float d_r = (v_r - kv_r) * beta_f;
                s[r].x = fmaf(d_r, kx, s[r].x);
                s[r].y = fmaf(d_r, ky, s[r].y);
                s[r].z = fmaf(d_r, kz, s[r].z);
                s[r].w = fmaf(d_r, kw_, s[r].w);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) head_state4[(size_t)(dv0 + r) * 32 + lane] = s[r];

    if (tid < 128) {
        const int qc = h * 128 + tid;
        __nv_bfloat16* qst = desc.q_conv + (size_t)qc * 3;
        qst[0] = qs0; qst[1] = qs1; qst[2] = qs2;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int kc = (h * 3 + u) * 128 + tid;
            __nv_bfloat16* kst = desc.k_conv + (size_t)kc * 3;
            kst[0] = f2bf_u(ks0[u]); kst[1] = f2bf_u(ks1[u]); kst[2] = f2bf_u(ks2[u]);
        }
    }
    if (tid < 64) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int vc = (h * 3 + u) * 64 + tid;
            __nv_bfloat16* vst = desc.v_conv + (size_t)vc * 3;
            vst[0] = f2bf_u(vs0[u]); vst[1] = f2bf_u(vs1[u]); vst[2] = f2bf_u(vs2[u]);
        }
    }
}

inline void launch_gdp_prefill_prompt(
    __nv_bfloat16* d_fused,
    const __nv_bfloat16* q_conv_w, const __nv_bfloat16* k_conv_w, const __nv_bfloat16* v_conv_w,
    const float* A_log, const float* dt_bias, const __nv_bfloat16* o_norm_w,
    __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv, float* ssm,
    __nv_bfloat16* d_o, __nv_bfloat16* d_onorm, __nv_bfloat16* d_halo,
    int T, int H, float decay_lower_bound, float eps, cudaStream_t st) {
    const int n_tiles = (T + CONV_BT - 1) / CONV_BT;
    k_gdp_save_halos<<<(QKV_C + 255) / 256, 256, 0, st>>>(d_fused, T, n_tiles, q_conv, k_conv, v_conv, d_halo);
    k_gdp_conv1d_silu_tiled_inplace<<<dim3((QKV_C + 127) / 128, n_tiles), 128, 0, st>>>(
        d_fused, q_conv_w, k_conv_w, v_conv_w, d_halo, T);
    k_gdp_scan_prompt<<<dim3(H, 8), 128, 0, st>>>(d_fused, A_log, dt_bias, ssm, d_o, T, H, decay_lower_bound);
    k_gdp_onorm_gated_strided_exact<<<T * H, 64, 0, st>>>(d_o, d_fused, o_norm_w, d_onorm, H, eps);
}

inline void launch_gdp_verify_ro(
    const GdpCommitDesc& desc, const __nv_bfloat16* o_norm_w,
    __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
    int T, int H, float decay_lower_bound, float eps, cudaStream_t st) {
    k_gdp_verify_ro<<<dim3(H, 8), 128, 0, st>>>(desc, d_o, T, H, decay_lower_bound);
    k_gdp_onorm_gated_strided_exact<<<T * H, 64, 0, st>>>(d_o, desc.ver_fused, o_norm_w, d_onorm, H, eps);
}

inline void launch_gdp_commit(
    const GdpCommitDesc* d_descs, int n_layers, int n_commit,
    int H, float decay_lower_bound, cudaStream_t st) {
    if (n_layers <= 0 || n_commit <= 0) return;
    k_gdp_commit<<<n_layers * H, 256, 0, st>>>(d_descs, n_commit, H, decay_lower_bound);
}

}  // namespace strata::nemochonk::hip_gdp_prefill
