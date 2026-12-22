// engine/src/nemochonk/nc_hip_gdp_fused.cuh
// RedStrata Phase 5: Wave32 Fused GDP Kernel for AMD HIP (T = 1..8, optional rollback history).
// Eliminates split6 + conv + recur + o-norm (4 launches -> 1 launch per GDP layer, 32 layers/step).
// Cleanroom adaptation of Niko1221/Strata ncx_hip_trunk.cuh k_hip_gdp_fused.
#pragma once

#include "nc_kernels.cuh"
#include <cstdlib>

namespace strata::nemochonk::hip_gdp {

inline bool fused_gdp_enabled() noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    static const int flag = []() {
        const char* env = std::getenv("STRATA_HIP_GDP_FUSED");
        return (env && env[0] == '0') ? 0 : 1;
    }();
    return flag != 0;
#else
    return false;
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float gdp_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float gdp_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float gdp_softplus(float x) { return (x <= 20.0f) ? log1pf(expf(x)) : x; }
__device__ __forceinline__ float gdp_wsum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ void gdp_reduce8(float (&v)[8]) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] += __shfl_xor_sync(0xFFFFFFFFu, v[r], off);
    }
}
__device__ __forceinline__ float2 bf162_to_f32x2(uint32_t pair_bits) {
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
}
__device__ __forceinline__ uint32_t f32x2_to_bf162(float a, float b) {
    __nv_bfloat16 ba = __float2bfloat16(a);
    __nv_bfloat16 bb = __float2bfloat16(b);
    uint16_t ra, rb;
    __builtin_memcpy(&ra, &ba, 2);
    __builtin_memcpy(&rb, &bb, 2);
    return (uint32_t)ra | ((uint32_t)rb << 16);
}

static __global__ void __launch_bounds__(256) k_hip_gdp_fused(
    const __nv_bfloat16* __restrict__ fused_in, int T,
    __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w,
    __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w,
    __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ onw, __nv_bfloat16* __restrict__ out,
    int H, float decay_lower_bound, float eps,
    __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist,
    __nv_bfloat16* __restrict__ v_hist, float* __restrict__ ssm_hist) {

    constexpr int DV = 64, NHH = 3, NW = 8, RPW = DV / NW;
    constexpr int NQ = 128, NK = NHH * 128, NV = NHH * DV, NCH = NQ + NK + NV;
    __shared__ __align__(16) __nv_bfloat16 s_q[128];
    __shared__ __align__(16) __nv_bfloat16 s_k[NHH * 128];
    __shared__ __align__(16) __nv_bfloat16 s_v[NHH * DV];
    __shared__ __align__(16) __nv_bfloat16 s_o[DV];
    __shared__ float s_w[2];

    const int h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int dq = H * NQ, dk = H * NK, dv = H * NV, dg = H * DV, dd = H, db = H * NHH;
    const int fused_stride = dq + dk + dv + dg + dd + db;

    float cw[3][4];
    float cs0[3], cs1[3], cs2[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + 256 * i;
        cw[i][0] = cw[i][1] = cw[i][2] = cw[i][3] = 0.f;
        cs0[i] = cs1[i] = cs2[i] = 0.f;
        if (ch < NCH) {
            const __nv_bfloat16* w;
            const __nv_bfloat16* st;
            if (ch < NQ) {
                const int c = h * NQ + ch;
                w = q_w + (int64_t)c * 4;
                st = q_st + (int64_t)c * 3;
            } else if (ch < NQ + NK) {
                const int c = h * NK + (ch - NQ);
                w = k_w + (int64_t)c * 4;
                st = k_st + (int64_t)c * 3;
            } else {
                const int c = h * NV + (ch - NQ - NK);
                w = v_w + (int64_t)c * 4;
                st = v_st + (int64_t)c * 3;
            }
            cw[i][0] = __bfloat162float(w[0]); cw[i][1] = __bfloat162float(w[1]);
            cw[i][2] = __bfloat162float(w[2]); cw[i][3] = __bfloat162float(w[3]);
            cs0[i] = __bfloat162float(st[0]); cs1[i] = __bfloat162float(st[1]); cs2[i] = __bfloat162float(st[2]);
        }
    }

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);
    const int dv0 = wid * RPW;
    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * DV * 128);
    float4 s[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = head_state4[(int64_t)(dv0 + r) * 32 + lane];
    const float onw_t = tid < DV ? __bfloat162float(onw[(int64_t)h * DV + tid]) : 0.f;

    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = fused_in + (int64_t)t * fused_stride;
        const __nv_bfloat16* q_in = row;
        const __nv_bfloat16* k_in = row + dq;
        const __nv_bfloat16* v_in = row + dq + dk;
        const __nv_bfloat16* gate = row + dq + dk + dv;
        const __nv_bfloat16* decay_raw = row + dq + dk + dv + dg;
        const __nv_bfloat16* beta_raw = row + dq + dk + dv + dg + dd;

        const float dec_raw = __bfloat162float(decay_raw[h]);
        float beta_raw_f[NHH];
        #pragma unroll
        for (int hh = 0; hh < NHH; ++hh) beta_raw_f[hh] = __bfloat162float(beta_raw[h * NHH + hh]);
        const float gate_t = tid < DV ? __bfloat162float(gate[(int64_t)h * DV + tid]) : 0.f;

        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int ch = tid + 256 * i;
            if (ch < NCH) {
                float x;
                __nv_bfloat16 *dst, *chist = nullptr;
                int c = 0, C = 0;
                if (ch < NQ) { c = h * NQ + ch; C = dq; x = __bfloat162float(q_in[c]); dst = s_q + ch; chist = q_hist; }
                else if (ch < NQ + NK) { c = h * NK + (ch - NQ); C = dk; x = __bfloat162float(k_in[c]); dst = s_k + (ch - NQ); chist = k_hist; }
                else { c = h * NV + (ch - NQ - NK); C = dv; x = __bfloat162float(v_in[c]); dst = s_v + (ch - NQ - NK); chist = v_hist; }
                const float y = fmaf(cs0[i], cw[i][0], fmaf(cs1[i], cw[i][1], fmaf(cs2[i], cw[i][2], x * cw[i][3])));
                *dst = __float2bfloat16(gdp_silu(y));
                const __nv_bfloat16 b0 = __float2bfloat16(cs1[i]);
                const __nv_bfloat16 b1 = __float2bfloat16(cs2[i]);
                const __nv_bfloat16 b2 = __float2bfloat16(x);
                cs0[i] = __bfloat162float(b0);
                cs1[i] = __bfloat162float(b1);
                cs2[i] = __bfloat162float(b2);
                if (chist != nullptr) {
                    __nv_bfloat16* ht = chist + ((int64_t)t * C + c) * 3;
                    ht[0] = b0; ht[1] = b1; ht[2] = b2;
                }
            }
        }
        __syncthreads();

        const float d_in = dec_raw + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * gdp_softplus(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < RPW; ++r) { s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f; }
        #pragma unroll
        for (int hh = 0; hh < NHH; ++hh) {
            const uint2 kb = reinterpret_cast<const uint2*>(s_k + hh * 128)[lane];
            const float2 k01 = bf162_to_f32x2(kb.x);
            const float2 k23 = bf162_to_f32x2(kb.y);
            const float ksq = gdp_wsum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            const float kinv = rsqrtf(ksq + 1e-6f);
            const float kx = k01.x * kinv, ky = k01.y * kinv, kz = k23.x * kinv, kw = k23.y * kinv;
            float kv[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) kv[r] = s[r].x * kx + s[r].y * ky + s[r].z * kz + s[r].w * kw;
            gdp_reduce8(kv);
            const float beta_f = gdp_sigmoid(beta_raw_f[hh]);
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) {
                const float2 vf = bf162_to_f32x2(*reinterpret_cast<const uint32_t*>(s_v + hh * DV + dv0 + 2 * j));
                const float d0 = (vf.x - kv[2 * j]) * beta_f;
                const float d1 = (vf.y - kv[2 * j + 1]) * beta_f;
                s[2 * j].x = fmaf(d0, kx, s[2 * j].x); s[2 * j].y = fmaf(d0, ky, s[2 * j].y);
                s[2 * j].z = fmaf(d0, kz, s[2 * j].z); s[2 * j].w = fmaf(d0, kw, s[2 * j].w);
                s[2 * j + 1].x = fmaf(d1, kx, s[2 * j + 1].x); s[2 * j + 1].y = fmaf(d1, ky, s[2 * j + 1].y);
                s[2 * j + 1].z = fmaf(d1, kz, s[2 * j + 1].z); s[2 * j + 1].w = fmaf(d1, kw, s[2 * j + 1].w);
            }
        }
        const uint2 qb = reinterpret_cast<const uint2*>(s_q)[lane];
        const float2 q01 = bf162_to_f32x2(qb.x);
        const float2 q23 = bf162_to_f32x2(qb.y);
        const float qsq = gdp_wsum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        const float qx = q01.x * qinv, qy = q01.y * qinv, qz = q23.x * qinv, qw = q23.y * qinv;
        float o[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) o[r] = s[r].x * qx + s[r].y * qy + s[r].z * qz + s[r].w * qw;
        gdp_reduce8(o);
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) {
                *reinterpret_cast<uint32_t*>(s_o + dv0 + 2 * j) = f32x2_to_bf162(o[2 * j], o[2 * j + 1]);
            }
        }
        if (ssm_hist != nullptr) {
            float4* hist4 = reinterpret_cast<float4*>(ssm_hist + ((int64_t)t * H + h) * DV * 128);
            #pragma unroll
            for (int r = 0; r < RPW; ++r) hist4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
        }
        __syncthreads();
        float g = 0.f;
        if (tid < DV) {
            g = __bfloat162float(s_o[tid]) * gdp_silu(gate_t);
            const float sq = gdp_wsum(g * g);
            if ((tid & 31) == 0) s_w[tid >> 5] = sq;
        }
        __syncthreads();
        if (tid < DV) {
            const float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float)DV + eps);
            out[(int64_t)t * dg + (int64_t)h * DV + tid] = __float2bfloat16(g * inv_rms * onw_t);
        }
        if (t + 1 < T) __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RPW; ++r) head_state4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + 256 * i;
        if (ch < NCH) {
            __nv_bfloat16* st;
            if (ch < NQ) st = q_st + (int64_t)(h * NQ + ch) * 3;
            else if (ch < NQ + NK) st = k_st + (int64_t)(h * NK + (ch - NQ)) * 3;
            else st = v_st + (int64_t)(h * NV + (ch - NQ - NK)) * 3;
            st[0] = __float2bfloat16(cs0[i]);
            st[1] = __float2bfloat16(cs1[i]);
            st[2] = __float2bfloat16(cs2[i]);
        }
    }
}
#endif

inline void launch_hip_gdp_fused(
    const __nv_bfloat16* fused_in, int T,
    __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
    __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
    __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
    const float* A_log, const float* dt_bias, float* ssm_state,
    const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
    int n_heads, float decay_lower_bound, float eps,
    __nv_bfloat16* q_hist, __nv_bfloat16* k_hist,
    __nv_bfloat16* v_hist, float* ssm_hist, cudaStream_t st) {
#if defined(__HIP_PLATFORM_AMD__)
    k_hip_gdp_fused<<<dim3(n_heads), dim3(256), 0, st>>>(
        fused_in, T, q_st, q_w, k_st, k_w, v_st, v_w, A_log, dt_bias,
        ssm_state, o_norm_w, out, n_heads, decay_lower_bound, eps,
        q_hist, k_hist, v_hist, ssm_hist);
#else
    (void)fused_in; (void)T; (void)q_st; (void)q_w; (void)k_st; (void)k_w;
    (void)v_st; (void)v_w; (void)A_log; (void)dt_bias; (void)ssm_state;
    (void)o_norm_w; (void)out; (void)n_heads; (void)decay_lower_bound; (void)eps;
    (void)q_hist; (void)k_hist; (void)v_hist; (void)ssm_hist; (void)st;
#endif
}

} // namespace strata::nemochonk::hip_gdp
