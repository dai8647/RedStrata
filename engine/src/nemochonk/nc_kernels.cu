// engine/src/nemochonk/nc_kernels.cu - Multi-SM (sm_75..sm_120) roofline CUDA kernels for Mistral 5 NemoChonk.
#include "nc_kernels.cuh"
#include "nc_dense_lowbit_sm86.cuh"
#include "nc_hip_wmma_gemm.cuh"
#include "nc_gdp_prefill_hip.cuh"
#include "nc_hip_dsa_opt.cuh"
#include "strata/kernels/dp4a.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <float.h>

namespace strata::nemochonk {

// ---- Runtime per-device SM capability cache ----
static int g_dev_sm_cache[32] = {};

int nc_device_sm_version(int dev_id) {
#if defined(__HIP_PLATFORM_AMD__)
    (void)dev_id;
    return 86;
#else
    if (dev_id >= 0 && dev_id < 32 && g_dev_sm_cache[dev_id] != 0) {
        return g_dev_sm_cache[dev_id];
    }
    int major = 8, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess) {
        return 80;
    }
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_id);
    int sm = major * 10 + minor;
    if (dev_id >= 0 && dev_id < 32) g_dev_sm_cache[dev_id] = sm;
    return sm;
#endif
}

bool nc_device_has_bf16_tc(int dev_id) {
    return nc_device_sm_version(dev_id) >= 80;
}

static int current_device_sm() {
    int dev = 0;
    cudaGetDevice(&dev);
    return nc_device_sm_version(dev);
}

// ---- Cross-SM (sm_75..sm_120) bit-exact BF16 device helpers ----
__device__ __forceinline__ float nc_bf16_to_f32_dev(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 nc_f32_to_bf16_dev(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#endif
}

__device__ __forceinline__ float2 nc_bf162_to_f32x2_dev(uint32_t pair_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2;
    memcpy(&b2, &pair_bits, 4);
    return __bfloat1622float2(b2);
#else
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
#endif
}

__device__ __forceinline__ uint32_t nc_f32x2_to_bf162_bits(float a, float b) {
    __nv_bfloat16 ba = nc_f32_to_bf16_dev(a);
    __nv_bfloat16 bb = nc_f32_to_bf16_dev(b);
    uint16_t ra, rb;
    memcpy(&ra, &ba, 2);
    memcpy(&rb, &bb, 2);
    return static_cast<uint32_t>(ra) | (static_cast<uint32_t>(rb) << 16);
}

// ---- Device math helpers ----
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float d_bf16_round(float x) {
    return nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x));
}

__device__ __forceinline__ float d_clamped_relu2(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    c = d_bf16_round(c);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_e8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Zero-memory, branchless, 3-instruction register-only 2x OCP MXFP4 E2M1 decode (0 constant-memory serialization!).
// Packing 2*|E2M1(0..7)| = {0,1,2,3,4,6,8,12} into one 32-bit literal 0xC8643210u (scale by 0.5f once per 32-weight block!).
__device__ __forceinline__ float d_e2m1_2x_reg(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag);
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// ============================================================================
// 1. Wide Residual (3 FP32 streams) - Single-Pass float4 Vectorized Roofline
// ============================================================================
__global__ void k_embed_to_wide_streams(const __nv_bfloat16* __restrict__ emb_rows,
                                        float* __restrict__ streams,
                                        int T, int H, int R) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * R * H;
    if (idx >= total) return;
    int h = (int)(idx % H);
    int t = (int)(idx / ((int64_t)R * H));
    streams[idx] = nc_bf16_to_f32_dev(emb_rows[(int64_t)t * H + h]);
}

void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream) {
    int64_t total = (int64_t)T * R * H;
    k_embed_to_wide_streams<<<(int)((total + 255) / 256), 256, 0, stream>>>(emb_rows, streams, T, H, R);
}

// Fast single-pass float4 WideResidual read+RMSNorm for H%4==0 && H<=6144 && R==3 (Nano H=3072, Flash H=5632)
// Reads the 3 FP32 streams ONCE (2x less memory traffic!), caches up to 6 float4s in registers (0 spills!).
__global__ void k_wide_read_rmsnorm_v4(const float* __restrict__ streams,
                                       const float* __restrict__ read_logit,
                                       const __nv_bfloat16* __restrict__ norm_w,
                                       __nv_bfloat16* __restrict__ out,
                                       int H, float eps, int8_t* pack) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int H4 = H >> 2;       // 768 for Nano, 1408 for Flash
    __shared__ float s_warp[8];

    const float f0 = d_sigmoid(read_logit[0]);
    const float f1 = d_sigmoid(read_logit[1]);
    const float f2 = d_sigmoid(read_logit[2]);

    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;

    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            float4 m;
            m.x = d_bf16_round(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
            m.y = d_bf16_round(fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
            m.z = d_bf16_round(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
            m.w = d_bf16_round(fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
            xr[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 wbits = nw4[i];
            float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
            float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
            float4 m = xr[k];
            uint2 ob;
            ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
            ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
            out4[i] = ob;
            if(pack)pack32::four(pack,t*H4+i,gridDim.x*H,
                nc_bf162_to_f32x2_dev(ob.x),nc_bf162_to_f32x2_dev(ob.y));
        }
    }
}

__global__ void k_wide_read_rmsnorm(const float* __restrict__ streams,
                                    const float* __restrict__ read_logit,
                                    const __nv_bfloat16* __restrict__ norm_w,
                                    __nv_bfloat16* __restrict__ out,
                                    int H, int R, float eps) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_factors[8];
    __shared__ float s_warp[8];
    if (tid < R) s_factors[tid] = d_sigmoid(read_logit[tid]);
    __syncthreads();

    const float* st = streams + (int64_t)t * R * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* out_row = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        out_row[h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(norm_w[h]));
    }
}

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_logit,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream, int8_t* pack) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        k_wide_read_rmsnorm_v4<<<T, 256, 0, stream>>>(streams, d_read_logit, norm_w, out, H, eps, pack);
    } else {
        k_wide_read_rmsnorm<<<T, 256, 0, stream>>>(streams, d_read_logit, norm_w, out, H, R, eps);
    }
}

__global__ void k_wide_write_v4(float* __restrict__ streams,
                                const __nv_bfloat16* __restrict__ update,
                                const __nv_bfloat16* __restrict__ extra_update,
                                const float* __restrict__ write_logit,
                                const float* __restrict__ ret_logit,
                                float max_forget, int T, int H) {
    const int H4 = H >> 2;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * H4;
    if (idx >= total) return;

    const float w0 = 2.0f * d_sigmoid(write_logit[0]);
    const float w1 = 2.0f * d_sigmoid(write_logit[1]);
    const float w2 = 2.0f * d_sigmoid(write_logit[2]);
    const float r0 = 1.0f - max_forget + max_forget * d_sigmoid(ret_logit[0]);
    const float r1 = 1.0f - max_forget + max_forget * d_sigmoid(ret_logit[1]);
    const float r2 = 1.0f - max_forget + max_forget * d_sigmoid(ret_logit[2]);

    const int t = (int)(idx / H4);
    const int i = (int)(idx % H4);

    uint2 u = reinterpret_cast<const uint2*>(update)[idx];
    float2 u01 = nc_bf162_to_f32x2_dev(u.x);
    float2 u23 = nc_bf162_to_f32x2_dev(u.y);
    if (extra_update != nullptr) {
        uint2 e = reinterpret_cast<const uint2*>(extra_update)[idx];
        float2 e01 = nc_bf162_to_f32x2_dev(e.x);
        float2 e23 = nc_bf162_to_f32x2_dev(e.y);
        u01.x += e01.x; u01.y += e01.y;
        u23.x += e23.x; u23.y += e23.y;
    }

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H) + i;
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    auto upd = [&](float4* ptr, float rf, float wf) {
        float4 s = *ptr;
        s.x = fmaf(s.x, rf, wf * u01.x);
        s.y = fmaf(s.y, rf, wf * u01.y);
        s.z = fmaf(s.z, rf, wf * u23.x);
        s.w = fmaf(s.w, rf, wf * u23.y);
        *ptr = s;
    };
    upd(st0, r0, w0);
    upd(st1, r1, w1);
    upd(st2, r2, w2);
}

__global__ void k_wide_write(float* __restrict__ streams,
                             const __nv_bfloat16* __restrict__ update,
                             const __nv_bfloat16* __restrict__ extra_update,
                             const float* __restrict__ write_logit,
                             const float* __restrict__ ret_logit,
                             float max_forget, int T, int H, int R) {
    __shared__ float s_wf[8];
    __shared__ float s_rf[8];
    if (threadIdx.x < R) {
        s_wf[threadIdx.x] = 2.0f * d_sigmoid(write_logit[threadIdx.x]);
        s_rf[threadIdx.x] = 1.0f - max_forget + max_forget * d_sigmoid(ret_logit[threadIdx.x]);
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * H;
    if (idx >= total) return;
    int t = (int)(idx / H);
    int h = (int)(idx % H);

    float u = nc_bf16_to_f32_dev(update[idx]);
    if (extra_update != nullptr) u += nc_bf16_to_f32_dev(extra_update[idx]);

    float* st = streams + (int64_t)t * R * H + h;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (r < R) {
            int64_t off = (int64_t)r * H;
            st[off] = fmaf(st[off], s_rf[r], s_wf[r] * u);
        }
    }
}

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_logit, const float* d_ret_logit,
                   float max_forget, int T, int H, int R, cudaStream_t stream) {
    if (R == 3 && (H & 3) == 0) {
        int64_t total = (int64_t)T * (H >> 2);
        k_wide_write_v4<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_logit, d_ret_logit, max_forget, T, H);
    } else {
        int64_t total = (int64_t)T * H;
        k_wide_write<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_logit, d_ret_logit, max_forget, T, H, R);
    }
}

__global__ void k_wide_write_read_rmsnorm_v4(float* __restrict__ streams,
                                             const __nv_bfloat16* __restrict__ update,
                                             const __nv_bfloat16* __restrict__ extra_update,
                                             const float* __restrict__ write_logit,
                                             const float* __restrict__ ret_logit,
                                             float max_forget,
                                             const float* __restrict__ read_logit,
                                             const __nv_bfloat16* __restrict__ norm_w,
                                             __nv_bfloat16* __restrict__ out,
                                             int H, float eps, int8_t* pack) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    __shared__ float s_warp[8];

    const float w0 = 2.0f * d_sigmoid(write_logit[0]);
    const float w1 = 2.0f * d_sigmoid(write_logit[1]);
    const float w2 = 2.0f * d_sigmoid(write_logit[2]);
    const float r0 = 1.0f - max_forget + max_forget * d_sigmoid(ret_logit[0]);
    const float r1 = 1.0f - max_forget + max_forget * d_sigmoid(ret_logit[1]);
    const float r2 = 1.0f - max_forget + max_forget * d_sigmoid(ret_logit[2]);
    const float f0 = d_sigmoid(read_logit[0]);
    const float f1 = d_sigmoid(read_logit[1]);
    const float f2 = d_sigmoid(read_logit[2]);

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    const uint2* upd4 = reinterpret_cast<const uint2*>(update + (int64_t)t * H);
    const uint2* ext4 = extra_update ? reinterpret_cast<const uint2*>(extra_update + (int64_t)t * H) : nullptr;

    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 u = upd4[i];
            float2 u01 = nc_bf162_to_f32x2_dev(u.x);
            float2 u23 = nc_bf162_to_f32x2_dev(u.y);
            if (ext4) {
                uint2 e = ext4[i];
                float2 e01 = nc_bf162_to_f32x2_dev(e.x);
                float2 e23 = nc_bf162_to_f32x2_dev(e.y);
                u01.x += e01.x; u01.y += e01.y;
                u23.x += e23.x; u23.y += e23.y;
            }
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            a.x = fmaf(a.x, r0, w0 * u01.x); a.y = fmaf(a.y, r0, w0 * u01.y);
            a.z = fmaf(a.z, r0, w0 * u23.x); a.w = fmaf(a.w, r0, w0 * u23.y);
            b.x = fmaf(b.x, r1, w1 * u01.x); b.y = fmaf(b.y, r1, w1 * u01.y);
            b.z = fmaf(b.z, r1, w1 * u23.x); b.w = fmaf(b.w, r1, w1 * u23.y);
            c.x = fmaf(c.x, r2, w2 * u01.x); c.y = fmaf(c.y, r2, w2 * u01.y);
            c.z = fmaf(c.z, r2, w2 * u23.x); c.w = fmaf(c.w, r2, w2 * u23.y);
            st0[i] = a;
            st1[i] = b;
            st2[i] = c;

            float4 m;
            m.x = d_bf16_round(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
            m.y = d_bf16_round(fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
            m.z = d_bf16_round(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
            m.w = d_bf16_round(fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
            xr[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 wbits = nw4[i];
            float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
            float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
            float4 m = xr[k];
            uint2 ob;
            ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
            ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
            out4[i] = ob;
            if (pack) pack32::four(pack, t * H4 + i, gridDim.x * H,
                nc_bf162_to_f32x2_dev(ob.x), nc_bf162_to_f32x2_dev(ob.y));
        }
    }
}

void nc_wide_write_read_rmsnorm(float* streams, const __nv_bfloat16* update,
                                const __nv_bfloat16* extra_update,
                                const float* d_write_logit, const float* d_ret_logit,
                                float max_forget,
                                const float* d_read_logit, const __nv_bfloat16* norm_w,
                                __nv_bfloat16* out,
                                int T, int H, int R, float eps, cudaStream_t stream, int8_t* pack) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        k_wide_write_read_rmsnorm_v4<<<T, 256, 0, stream>>>(
            streams, update, extra_update, d_write_logit, d_ret_logit, max_forget,
            d_read_logit, norm_w, out, H, eps, pack);
    } else {
        nc_wide_write(streams, update, extra_update, d_write_logit, d_ret_logit, max_forget, T, H, R, stream);
        nc_wide_read_rmsnorm(streams, d_read_logit, norm_w, out, T, H, R, eps, stream, pack);
    }
}

// One CTA per contiguous (token, stream) row. Static indices keep the dot
// products in registers. All directions see the original, unmodified row.
template<int K>
__global__ void k_cvec_project(float* __restrict__ streams,
                               const float* __restrict__ basis,
                               const float* __restrict__ scales,
                               int rank, int H) {
    float* x = streams + (int64_t)blockIdx.x * H;
    if constexpr (K == 3) rank = 3;
    float acc[K] = {};
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        const float v = x[h];
        #pragma unroll
        for (int k = 0; k < K; ++k)
            if (k < rank) acc[k] = fmaf(v, basis[k * H + h], acc[k]);
    }
    __shared__ float sums[K][8], proj[K];
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        if (k < rank) {
            float a = acc[k];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(~0u, a, o);
            if (!(threadIdx.x & 31)) sums[k][threadIdx.x >> 5] = a;
        }
    }
    __syncthreads();
    if (threadIdx.x < rank) {
        const int k = threadIdx.x;
        float dot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) dot += sums[k][w];
        proj[k] = dot * scales[k];
    }
    __syncthreads();
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        float v = x[h];
        #pragma unroll
        for (int k = 0; k < K; ++k)
            if (k < rank) v = fmaf(-proj[k], basis[k * H + h], v);
        x[h] = v;
    }
}

void nc_cvec_project(float* streams, const float* basis, const float* scales,
                     int rank, int T, int H, int R, cudaStream_t stream) {
    if (rank <= 0 || rank > NC_CVEC_MAX_RANK || T <= 0 || R <= 0) return;
    if (rank == 3)
        k_cvec_project<3><<<T * R, 256, 0, stream>>>(streams, basis, scales, rank, H);
    else
        k_cvec_project<NC_CVEC_MAX_RANK><<<T * R, 256, 0, stream>>>(streams, basis, scales, rank, H);
}

// ============================================================================
// 2. RMSNorm, LayerNorm, ClampedReLU2, Elementwise & Fused Projection Splitters
// ============================================================================
template <typename InT>
__global__ void k_rmsnorm_tmpl(const InT* __restrict__ in,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int H, float eps, int8_t* pack) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_warp[8];
    const InT* row = in + (int64_t)t * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        dst[h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w[h]));
        if(pack)pack32::one(pack,t*H+h,gridDim.x*H,dst[h]);
    }
}

void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream, int8_t* pack) {
    k_rmsnorm_tmpl<__nv_bfloat16><<<T, 256, 0, stream>>>(in, w, out, H, eps, pack);
}

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream, int8_t* pack) {
    k_rmsnorm_tmpl<float><<<T, 256, 0, stream>>>(in, w, out, H, eps, pack);
}

__global__ void k_add_rmsnorm_f32_to_bf16(const float* __restrict__ in,
                                          const float* __restrict__ add_src,
                                          const __nv_bfloat16* __restrict__ w,
                                          __nv_bfloat16* __restrict__ out,
                                          int H, float eps, int8_t* pack) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_warp[8];
    const float* row = in + (int64_t)t * H;
    const float* arow = add_src ? (add_src + (int64_t)t * H) : nullptr;

    // Cache up to 4 elems/thread in registers (covers H <= 1024, e.g. latent L=768 -> 3 elems/thread)
    float reg[4];
    float sumsq = 0.0f;
    if (H <= 1024) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int h = tid + k * 256;
            if (h < H) {
                float x = row[h] + (arow ? arow[h] : 0.0f);
                reg[k] = x;
                sumsq = fmaf(x, x, sumsq);
            }
        }
    } else {
        for (int h = tid; h < H; h += 256) {
            float x = row[h] + (arow ? arow[h] : 0.0f);
            sumsq = fmaf(x, x, sumsq);
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    __nv_bfloat16* dst = out + (int64_t)t * H;
    if (H <= 1024) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int h = tid + k * 256;
            if (h < H) {
                dst[h] = nc_f32_to_bf16_dev(reg[k] * inv_rms * nc_bf16_to_f32_dev(w[h]));
                if (pack) pack32::one(pack, t * H + h, gridDim.x * H, dst[h]);
            }
        }
    } else {
        for (int h = tid; h < H; h += 256) {
            float x = row[h] + (arow ? arow[h] : 0.0f);
            dst[h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w[h]));
            if (pack) pack32::one(pack, t * H + h, gridDim.x * H, dst[h]);
        }
    }
}

void nc_add_rmsnorm_f32_to_bf16(const float* in, const float* add_src, const __nv_bfloat16* w,
                                __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream, int8_t* pack) {
    k_add_rmsnorm_f32_to_bf16<<<T, 256, 0, stream>>>(in, add_src, w, out, H, eps, pack);
}

__global__ void k_layernorm_bf16(const __nv_bfloat16* __restrict__ in,
                                 const __nv_bfloat16* __restrict__ w,
                                 const __nv_bfloat16* __restrict__ b,
                                 __nv_bfloat16* __restrict__ out,
                                 int H, float eps) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const __nv_bfloat16* row = in + (int64_t)t * H;
    float sum = 0.0f, sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = nc_bf16_to_f32_dev(row[h]);
        sum += x;
        sumsq = fmaf(x, x, sumsq);
    }
    sum = warp_reduce_sum(sum);
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sumsq; }
    __syncthreads();
    float ts = (tid < 8) ? s_sum[tid] : 0.0f;
    float tq = (tid < 8) ? s_sq[tid] : 0.0f;
    if (wid == 0) { ts = warp_reduce_sum(ts); tq = warp_reduce_sum(tq); }
    if (tid == 0) {
        float mean = ts / (float)H;
        float var = fmaxf(0.0f, tq / (float)H - mean * mean);
        s_sum[0] = mean;
        s_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sq[0];
    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = (nc_bf16_to_f32_dev(row[h]) - mean) * inv_std;
        float y = fmaf(x, nc_bf16_to_f32_dev(w[h]), nc_bf16_to_f32_dev(b[h]));
        dst[h] = nc_f32_to_bf16_dev(y);
    }
}

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream) {
    k_layernorm_bf16<<<T, 256, 0, stream>>>(in, w, b, out, H, eps);
}

__global__ void k_clamped_relu2_inplace(__nv_bfloat16* __restrict__ x, int64_t n,
                                        float clamp_scale, float inv_clamp) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(x[i]);
    x[i] = nc_f32_to_bf16_dev(d_clamped_relu2(v, clamp_scale, inv_clamp));
}

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream) {
    k_clamped_relu2_inplace<<<(int)((n + 255) / 256), 256, 0, stream>>>(x, n, clamp_scale, 1.0f / clamp_scale);
}

__global__ void k_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(nc_bf16_to_f32_dev(a[i]) + nc_bf16_to_f32_dev(b[i]));
}

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, cudaStream_t stream) {
    k_add_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(a, b, out, n);
}

__global__ void k_add_f32(float* dst, const float* src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    k_add_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_bf16_to_f32_dev(in[i]);
}

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream) {
    k_bf16_to_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(in, out, n);
}

__global__ void k_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                              __nv_bfloat16* out, int T, int H) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * 2 * H;
    if (idx >= total) return;
    int t = (int)(idx / (2 * H));
    int c = (int)(idx % (2 * H));
    out[idx] = (c < H) ? a[(int64_t)t * H + c] : b[(int64_t)t * H + (c - H)];
}

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream) {
    int64_t total = (int64_t)T * 2 * H;
    k_concat_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(a, b, out, T, H);
}

__global__ void k_split_6_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               __nv_bfloat16* __restrict__ o5, int d5,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    if (c < d4) { o4[(int64_t)t * d4 + c] = v; return; }
    c -= d4;
    o5[(int64_t)t * d5 + c] = v;
}

void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4 + d5;
    int64_t total = (int64_t)T * total_d;
    k_split_6_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, o5, d5, T, total_d);
}

__global__ void k_split_5_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    o4[(int64_t)t * d4 + c] = v;
}

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4;
    int64_t total = (int64_t)T * total_d;
    k_split_5_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, T, total_d);
}

// ---- Turing sm_75 BF16 <-> FP16 conversion helpers for FP16 Tensor Core cuBLAS fallback ----
__global__ void k_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(nc_bf16_to_f32_dev(in[i]));
}

__global__ void k_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(__half2float(in[i]));
}

// ============================================================================
// 3. Vectorized BF16 GEMV (M=1 fast path + M<=4) + Multi-SM cuBLAS TC GEMM
// ============================================================================
template <typename OutT>
__global__ void k_bf16_gemv_m1(const __nv_bfloat16* __restrict__ A,
                               const __nv_bfloat16* __restrict__ W,
                               OutT* __restrict__ C,
                               int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = __ldg(w_row + j);
        uint4 av = __ldg(a_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x), a0 = nc_bf162_to_f32x2_dev(av.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y), a1 = nc_bf162_to_f32x2_dev(av.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z), a2 = nc_bf162_to_f32x2_dev(av.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w), a3 = nc_bf162_to_f32x2_dev(av.w);
        acc = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y,
              fmaf(w1.x, a1.x, fmaf(w1.y, a1.y,
              fmaf(w2.x, a2.x, fmaf(w2.y, a2.y,
              fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc))))))));
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT, int Rows = 0>
__global__ void k_bf16_gemv_vec(const __nv_bfloat16* __restrict__ A,
                                const __nv_bfloat16* __restrict__ W,
                                OutT* __restrict__ C,
                                int M, int N, int K,float relu=0) {
    if constexpr(Rows) M=Rows;
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * (Rows ? 2 : 4) + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 2
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w);

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= M) break;
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            float2 a0 = nc_bf162_to_f32x2_dev(av.x);
            float2 a1 = nc_bf162_to_f32x2_dev(av.y);
            float2 a2 = nc_bf162_to_f32x2_dev(av.z);
            float2 a3 = nc_bf162_to_f32x2_dev(av.w);
            acc[m] = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y,
                     fmaf(w1.x, a1.x, fmaf(w1.y, a1.y,
                     fmaf(w2.x, a2.x, fmaf(w2.y, a2.y,
                     fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc[m]))))))));
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(relu>0?d_clamped_relu2(d_bf16_round(s),relu,1.f/relu):s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch) {
    if (M == 1 && (K & 7) == 0) {
        k_bf16_gemv_m1<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, N, K);
        return;
    }
    if (M <= 4 && (K & 7) == 0) {
        if(M==4 && K==3072 && N<=512)
            k_bf16_gemv_vec<__nv_bfloat16,4><<<(N+1)/2,64,0,stream>>>(A,W,C,4,N,K);
        else k_bf16_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, M, N, K);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    if (current_device_sm() >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_16BF, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr) {
        // Turing sm_75: FP16 Tensor Cores with FP32 accumulation (avoids CUBLAS_STATUS_ARCH_MISMATCH on BF16)
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     c_f16, CUDA_R_16F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
    } else {
        // Safe fallback if no sm_75 scratch supplied
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            k_bf16_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(
                A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K);
        }
    }
}

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch) {
    if (M == 1 && (K & 7) == 0) {
        k_bf16_gemv_m1<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, N, K);
        return;
    }
    if (M <= 4 && (K & 7) == 0) {
        if(M==4 && K==3072 && N<=512)
            k_bf16_gemv_vec<float,4><<<(N+1)/2,64,0,stream>>>(A,W,C,4,N,K);
        else k_bf16_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, M, N, K);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    if (current_device_sm() >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr) {
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            k_bf16_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(
                A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K);
        }
    }
}

// ============================================================================
// 3b. Native FP8-E4M3FN block-32 UE8M0 Linear (M=1 fast path + M<=4 + Prefill)
// ============================================================================
__device__ __forceinline__ float d_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t e = (b >> 3) & 0x0Fu;
    uint32_t m = b & 0x07u;
    if (e == 0u) {
        float v = (float)m * (1.0f / 512.0f);
        return (b & 0x80u) ? -v : v;
    }
    uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(bits);
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_m1(const __nv_bfloat16* __restrict__ A,
                                      const uint8_t* __restrict__ W_fp8,
                                      const uint8_t* __restrict__ W_e8m0,
                                      OutT* __restrict__ C,
                                      int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        uint4 av0 = __ldg(a_row + (j << 1) + 0);
        uint4 av1 = __ldg(a_row + (j << 1) + 1);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
        const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);

        float bacc = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[2 + u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        acc = fmaf(bacc, sc, acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_vec(const __nv_bfloat16* __restrict__ A,
                                       const uint8_t* __restrict__ W_fp8,
                                       const uint8_t* __restrict__ W_e8m0,
                                       OutT* __restrict__ C,
                                       int M, int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int u = 0; u < 16; ++u) wf[u] = d_fp8_e4m3_to_f32(wb[u]);

        const int kbase = j << 4;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= M) break;
            const uint4* a_ptr = reinterpret_cast<const uint4*>(A + (int64_t)m * K + kbase);
            uint4 av0 = __ldg(a_ptr + 0);
            uint4 av1 = __ldg(a_ptr + 1);
            float dot=0;
            const uint32_t* a0 = reinterpret_cast<const uint32_t*>(&av0);
            const uint32_t* a1 = reinterpret_cast<const uint32_t*>(&av1);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a0[u]);
                dot = fmaf(wf[2 * u], af.x, fmaf(wf[2 * u + 1], af.y, dot));
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a1[u]);
                dot = fmaf(wf[8 + 2 * u], af.x, fmaf(wf[8 + 2 * u + 1], af.y, dot));
            }
            acc[m]=fmaf(dot,sc,acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

__global__ void k_fp8_block32_dequant_bf16(const uint8_t* __restrict__ W_fp8,
                                           const uint8_t* __restrict__ W_e8m0,
                                           __nv_bfloat16* __restrict__ W_bf16,
                                           int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_bf16[idx] = nc_f32_to_bf16_dev(v);
}

__global__ void k_fp8_block32_dequant_f16(const uint8_t* __restrict__ W_fp8,
                                          const uint8_t* __restrict__ W_e8m0,
                                          __half* __restrict__ W_f16,
                                          int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_f16[idx] = __float2half(v);
}


// Symmetric Q8_1. The zero point is zero, so no row-sum correction is needed.
__global__ void k_q8_1_pack(const __nv_bfloat16* x,int8_t* out,float* scale,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float v=__bfloat162float(x[i]),a=fabsf(v);
    #pragma unroll
    for(int k=16;k;k/=2)a=fmaxf(a,__shfl_xor_sync(~0u,a,k));
    float d=a*(1.f/127.f);
    if(!(i&31))scale[i/32]=d;
    out[i]=d>0?max(-127,min(127,__float2int_rn(v/d))):0;
}

__device__ __forceinline__ int dot16(uint4 a,uint4 b,int s){
    s=__dp4a(int(a.x),int(b.x),s);
    s=__dp4a(int(a.y),int(b.y),s);
    s=__dp4a(int(a.z),int(b.z),s);
    return __dp4a(int(a.w),int(b.w),s);
}

template<int M,int FixedBlocks,class O>
__global__ void k_q8_dp4a(const uint4* __restrict__ x,const float* __restrict__ dx,
                           const uint4* __restrict__ w,const __half* __restrict__ dw,
                           O* __restrict__ y,int N,int shape,float relu) {
    const int blocks=FixedBlocks?FixedBlocks:shape;
    constexpr int lanes=FixedBlocks==12 ? 16 : 32;
    int row=(blockIdx.x*128+threadIdx.x)/lanes,lane=threadIdx.x%lanes;
    if(row>=N)return;
    float acc[M]={};
    for(int b=lane;b<blocks;b+=lanes){
        int p=row*blocks+b;
        uint4 a=w[2*p],c=w[2*p+1];
        float d=__half2float(dw[p]);
        #pragma unroll
        for(int m=0;m<M;m++){
            int i=m*blocks+b;
            int s=dot16(c,x[2*i+1],dot16(a,x[2*i],0));
            acc[m]=fmaf(float(s),d*dx[i],acc[m]);
        }
    }
    #pragma unroll
    for(int m=0;m<M;m++){
        float v=acc[m];
        #pragma unroll
        for(int off=lanes/2;off;off>>=1)v+=__shfl_xor_sync(__activemask(),v,off,lanes);
        if(!lane){
            if constexpr(std::is_same_v<O,__nv_bfloat16>)
                if(relu>0)v=d_clamped_relu2(d_bf16_round(v),relu,1.f/relu);
            y[m*N+row]=v;
        }
    }
}

// Eight warps produce one complete block of 32 activated channels.
// Preserve the DP4A accumulation order and both BF16 rounding points.
template<int M>
__global__ void k_q8_w1_pack(const uint4* __restrict__ x,const float* __restrict__ dx,
                              const uint4* __restrict__ w,const __half* __restrict__ dw,
                              __nv_bfloat16* y,int8_t* next,int N,float relu) {
    __shared__ __nv_bfloat16 result[M][32];
    int wid=threadIdx.x>>5, lane=threadIdx.x&31, base=blockIdx.x*32;
    #pragma unroll 1
    for(int r=wid;r<32;r+=8){
        float acc[M]={};
        #pragma unroll
        for(int b=lane;b<96;b+=32){
            int p=(base+r)*96+b;
            uint4 a=w[2*p],c=w[2*p+1];
            float d=__half2float(dw[p]);
            #pragma unroll
            for(int m=0;m<M;m++){
                int i=m*96+b;
                int z=dot16(c,x[2*i+1],dot16(a,x[2*i],0));
                acc[m]=fmaf(float(z),d*dx[i],acc[m]);
            }
        }
        #pragma unroll
        for(int m=0;m<M;m++){
            float v=warp_reduce_sum(acc[m]);
            if(!lane)result[m][r]=__float2bfloat16(d_clamped_relu2(d_bf16_round(v),relu,1.f/relu));
        }
    }
    __syncthreads();
    if(wid<M){
        int i=wid*N+base+lane;
        y[i]=result[wid][lane];
        pack32::one(next,i,M*N,result[wid][lane]);
    }
}

template<class O>
static void q8_small(const __nv_bfloat16* a,const NcLinearWeight& w,O* y,int M,cudaStream_t stream){
    int n=M*w.K;
    float* dx=reinterpret_cast<float*>(w.act+n);
    if(!w.prepacked)k_q8_1_pack<<<(n+255)/256,256,0,stream>>>(a,w.act,dx,n);
    if constexpr(std::is_same_v<O,__nv_bfloat16>){
        if(w.pack_relu){
            #define W1(R) k_q8_w1_pack<R><<<w.N/32,256,0,stream>>>( \
                reinterpret_cast<uint4*>(w.act),dx,reinterpret_cast<uint4*>(w.q8),w.scale,y,w.pack_relu,w.N,w.relu_scale)
            switch(M){
                case 1:W1(1);break;
                case 2:W1(2);break;
                case 3:W1(3);break;
                case 4:W1(4);break;
            }
            #undef W1
            return;
        }
    }
    // Unroll the bandwidth-limited single-iteration shapes and 4-row
    // shared down. Leave the 64K-row LM head on the generic path.
    #define Q8_TILE(R,NB) k_q8_dp4a<R,NB><<<(NB==12?(w.N+7)/8:(w.N+3)/4),128,0,stream>>>( \
        reinterpret_cast<uint4*>(w.act),dx,reinterpret_cast<uint4*>(w.q8),w.scale,y,w.N,w.K/32,w.relu_scale)
    if(M==1 && w.K==384){Q8_TILE(1,12);return;}
    if(M==1 && w.K==768){Q8_TILE(1,24);return;}
    if(M==4 && w.K==384){Q8_TILE(4,12);return;}
    if(M==4 && w.K==768){Q8_TILE(4,24);return;}
    if(M==4 && w.K==4096){Q8_TILE(4,128);return;}
    switch(M){
        case 1:Q8_TILE(1,0);break;
        case 2:Q8_TILE(2,0);break;
        case 3:Q8_TILE(3,0);break;
        case 4:Q8_TILE(4,0);break;
    }
    #undef Q8_TILE
}

template<class O>
__global__ void k_q8_gemv(const __nv_bfloat16* a, const int8_t* w, const __half* d,
                          O* out, int M,int N,int K) {
    int row=blockIdx.x*4+threadIdx.x/32;
    if(row>=N) return;
    int lane=threadIdx.x&31;
    float acc[4]={};
    for(int j=lane;j<K/8;j+=32) {
        int p=row*K+j*8;
        uint2 x=__ldg(reinterpret_cast<const uint2*>(w+p));
        float sc=__half2float(d[p/32]);
        #pragma unroll
        for(int m=0;m<4;++m) {
            if (m>=M) break;
            uint4 v=__ldg(reinterpret_cast<const uint4*>(a+m*K)+j);
            const uint32_t words[]={v.x,v.y,v.z,v.w};
            #pragma unroll
            for(int z=3;z>=0;--z){
                unsigned u=(z>=2?x.y:x.x)>>((z&1)*16);
                float2 f=nc_bf162_to_f32x2_dev(words[z]);
                acc[m]=fmaf(float(int8_t(u))*sc,f.x,fmaf(float(int8_t(u>>8))*sc,f.y,acc[m]));
            }
        }
    }
    #pragma unroll
    for(int m=0;m<4;++m) {
        if(m>=M)break;
        float v=warp_reduce_sum(acc[m]);
        if(!lane)out[m*N+row]=v;
    }
}
// Route Q6/Q4 before all legacy Q8 dispatch. Long batches
// expand into the existing BF16 scratch used by cuBLAS.
template<int Bits, class O>
static void packed_linear(cublasHandle_t handle,const __nv_bfloat16* x,const NcLinearWeight& w,
                          O* y,int rows,__nv_bfloat16* scratch,cudaStream_t stream) {
    const int n=w.N*w.K;
    auto weight=sm86::dense::Packed<Bits>::from(w.q8,w.scale,n);
    if(rows<=4 && sm86::nc_dense_lowbit_sm86<Bits>(x,weight,w.act,y,w.N,w.K,rows,stream,
                                                    w.relu_scale,w.prepacked))return;
    if constexpr(Bits==6){
        if(hip_q6_wmma::launch_q6_wmma_gemm(x,weight,y,rows,w.N,w.K,w.relu_scale,scratch,stream))return;
    }
    sm86::nc_dense_expand_sm86<Bits>(weight,scratch,n,stream);
    if constexpr(std::is_same_v<O,float>){
        nc_bf16_linear_f32(handle,x,scratch,y,rows,w.N,w.K,stream,nullptr);
    }else{
        nc_bf16_linear(handle,x,scratch,y,rows,w.N,w.K,stream,nullptr);
        if(w.relu_scale>0)nc_clamped_relu2_inplace(y,rows*w.N,w.relu_scale,stream);
    }
}
void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream) {
    // A 5/6-row verify must use decode arithmetic, including the head.
    if(W.tp && M>4 && M<=6){
        nc_linear(handle,A,W,C,4,scratch,stream);
        nc_linear(handle,A+4*W.K,W,C+4*W.N,M-4,scratch,stream);
        return;
    }
    if(W.q8) {
        if(W.bits==6)return packed_linear<6>(handle,A,W,C,M,scratch,stream);
        if(W.bits==4)return packed_linear<4>(handle,A,W,C,M,scratch,stream);
        if(M<=4 && W.act && sm86::nc_q8_smallk_sm86(A,W,C,M,stream))return;
        if(M<=4 && W.act) q8_small(A,W,C,M,stream);
        else if(M<=4) k_q8_gemv<<<(W.N+3)/4,128,0,stream>>>(A,W.q8,W.scale,C,M,W.N,W.K);
        else {
            int n=W.N*W.K;
            sm86::nc_q8_expand_fast_sm86(W.q8,W.scale,scratch,n,stream);
            nc_bf16_linear(handle,A,scratch,C,M,W.N,W.K,stream,nullptr);
        }
        return;
    }
    if (!W.is_fp8) {
        if(W.relu_scale>0 && M<=4){
            k_bf16_gemv_vec<__nv_bfloat16><<<(W.N+3)/4,128,0,stream>>>(A,W.bf16,C,M,W.N,W.K,W.relu_scale);
            return;
        }
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (!W.paired_fp8 && M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 4 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    int64_t total = (int64_t)W.N * W.K;
    if (current_device_sm() >= 80) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        nc_bf16_linear(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        __half* c_f16 = a_f16 + (int64_t)M * W.K;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K, nc = (int64_t)M * W.N;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     c_f16, CUDA_R_16F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
    }
}

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream) {
    // A 5/6-row verify must use decode arithmetic, including the head.
    if(W.tp && M>4 && M<=6){
        nc_linear_f32(handle,A,W,C,4,scratch,stream);
        nc_linear_f32(handle,A+4*W.K,W,C+4*W.N,M-4,scratch,stream);
        return;
    }
    if(W.q8) {
        if(W.bits==6)return packed_linear<6>(handle,A,W,C,M,scratch,stream);
        if(W.bits==4)return packed_linear<4>(handle,A,W,C,M,scratch,stream);
        if(M<=4 && W.act && sm86::nc_q8_smallk_sm86(A,W,C,M,stream))return;
        if(M<=4 && W.act) q8_small(A,W,C,M,stream);
        else if(M<=4) k_q8_gemv<<<(W.N+3)/4,128,0,stream>>>(A,W.q8,W.scale,C,M,W.N,W.K);
        else {
            int n=W.N*W.K;
            sm86::nc_q8_expand_fast_sm86(W.q8,W.scale,scratch,n,stream);
            nc_bf16_linear_f32(handle,A,scratch,C,M,W.N,W.K,stream,nullptr);
        }
        return;
    }
    if (!W.is_fp8) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (!W.paired_fp8 && M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 4 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    int64_t total = (int64_t)W.N * W.K;
    if (current_device_sm() >= 80) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        nc_bf16_linear_f32(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     C, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

// ============================================================================
// 4. GDP (Gated Delta Product, Householder-3, 192-block high-occupancy 128x8)
// ============================================================================
__global__ void k_gdp_conv1d_silu(const __nv_bfloat16* __restrict__ in,
                                  __nv_bfloat16* __restrict__ out,
                                  __nv_bfloat16* __restrict__ conv_state,
                                  const __nv_bfloat16* __restrict__ conv_w,
                                  int T, int C,
                                  __nv_bfloat16* __restrict__ conv_hist) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist) {
    k_gdp_conv1d_silu<<<(C + 255) / 256, 256, 0, stream>>>(in, out, conv_state, conv_w, T, C, conv_hist);
}

// High-occupancy register-resident GDP recurrence (dv_tile=8 -> 192 blocks Nano / 320 Flash, 2x SM wave balance, ~36 regs, 0 spills!)
__global__ void k_gdp_recurrence_128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int T, int H, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist,NcGdpGate gate) {

    const int h       = blockIdx.x;
    const int dv_base = blockIdx.y * 8;
    const int dk      = threadIdx.x; // 0..127
    const int lane    = dk & 31;
    const int wid     = dk >> 5;     // 0..3

    __shared__ float s_red[8][4];
    __shared__ float s_norm[4];
    __shared__ float s_v[8];

    float* head_state = ssm_state + (int64_t)h * 64 * 128;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = head_state[(int64_t)(dv_base + r) * 128 + dk];
    }

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        float decay_f = expf(g_log);
        #pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay_f;

        const int64_t kh_base = ((int64_t)t * H + h) * n_hh;
        for (int hh = 0; hh < n_hh; ++hh) {
            float kv_val = nc_bf16_to_f32_dev(k[(kh_base + hh) * 128 + dk]);
            float ksq = warp_reduce_sum(kv_val * kv_val);
            if (lane == 0) s_norm[wid] = ksq;
            if (dk < 8) {
                s_v[dk] = nc_bf16_to_f32_dev(v[(kh_base + hh) * 64 + dv_base + dk]);
            }
            __syncthreads();
            float k_hat = kv_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = warp_reduce_sum(s[r] * k_hat);
                if (lane == 0) s_red[r][wid] = p;
            }
            __syncthreads();

            float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_base + hh]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float kv_mem = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                float delta  = (s_v[r] - kv_mem) * beta_f;
                s[r] = fmaf(delta, k_hat, s[r]);
            }
            __syncthreads();
        }

        float q_val = nc_bf16_to_f32_dev(q[((int64_t)t * H + h) * 128 + dk]);
        float qsq = warp_reduce_sum(q_val * q_val);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        float q_hat = q_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float p = warp_reduce_sum(s[r] * q_hat);
            if (lane == 0) s_red[r][wid] = p;
        }
        __syncthreads();
        if (dk < 8) {
            float o_val = s_red[dk][0] + s_red[dk][1] + s_red[dk][2] + s_red[dk][3];
            out[((int64_t)t * H + h) * 64 + dv_base + dk] = nc_f32_to_bf16_dev(o_val);
        }
        // Last of eight independent row tiles owns the gated epilogue.
        // Each producer publishes its stores before the CTA votes. Separate
        // token counters avoid waiting for a CTA that has not been scheduled.
        if(gate.counters){
            __shared__ int last;
            __shared__ float squares[2];
            if(dk<8)__threadfence();
            __syncthreads();
            if(!dk)last=atomicInc(gate.counters+t*H+h,7)==7;
            __syncthreads();
#if defined(__HIP_PLATFORM_AMD__)
            if(last){
                float z=0.f;
                int i=(t*H+h)*64+dk;
                if(dk<64){
                    unsigned short raw=__hip_atomic_load(reinterpret_cast<const unsigned short*>(out+i), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    z=__uint_as_float(unsigned(raw)<<16)*d_silu(nc_bf16_to_f32_dev(gate.gate[i]));
                    float sq=warp_reduce_sum(z*z);
                    if(!lane)squares[wid]=sq;
                }
                __syncthreads();
                if(dk<64){
                    float inv=rsqrtf((squares[0]+squares[1])/64.f+gate.eps);
                    gate.dst[i]=nc_f32_to_bf16_dev(z*inv*nc_bf16_to_f32_dev(gate.norm[h*64+dk]));
                }
            }
#else
            if(last && dk<64){
                int i=(t*H+h)*64+dk;
                unsigned short raw;
                asm volatile("ld.global.cg.u16 %0, [%1];":"=h"(raw):"l"(out+i):"memory");
                float z=__uint_as_float(unsigned(raw)<<16)*d_silu(nc_bf16_to_f32_dev(gate.gate[i]));
                float sq=warp_reduce_sum(z*z);
                if(!lane)squares[wid]=sq;
                asm volatile("bar.sync 1, 64;":::"memory");
                float inv=rsqrtf((squares[0]+squares[1])/64.f+gate.eps);
                gate.dst[i]=nc_f32_to_bf16_dev(z*inv*nc_bf16_to_f32_dev(gate.norm[h*64+dk]));
            }
#endif
            __syncthreads();
        }
        if (ssm_hist != nullptr) {
            float* hist_h = ssm_hist + ((int64_t)t * H + h) * 64 * 128;
            #pragma unroll
            for (int r = 0; r < 8; ++r) hist_h[(int64_t)(dv_base + r) * 128 + dk] = s[r];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        head_state[(int64_t)(dv_base + r) * 128 + dk] = s[r];
    }
}

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist,NcGdpGate gate) {
    (void)dk;
    dim3 grid(n_heads, dv / 8);
    k_gdp_recurrence_128x8<<<grid, 128, 0, stream>>>(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, n_hh, decay_lower_bound, ssm_hist,gate);
}

__global__ void k_gdp_o_norm_gated(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ z,
                                   const __nv_bfloat16* __restrict__ w,
                                   __nv_bfloat16* __restrict__ out,
                                   int n_heads, int dv, float eps, int8_t* pack) {
    int th  = blockIdx.x;
    int h   = th % n_heads;
    int tid = threadIdx.x; // 0..63

    __shared__ float s_w[2];
    int64_t idx = (int64_t)th * dv + tid;
    float g = nc_bf16_to_f32_dev(x[idx]) * d_silu(nc_bf16_to_f32_dev(z[idx]));
    float sq = warp_reduce_sum(g * g);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float)dv + eps);
    float wt = nc_bf16_to_f32_dev(w[(int64_t)h * dv + tid]);
    out[idx] = nc_f32_to_bf16_dev(g * inv_rms * wt);
    if(pack)pack32::one(pack,idx,gridDim.x*dv,out[idx]);
}

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream, int8_t* pack) {
    k_gdp_o_norm_gated<<<T * n_heads, head_v_dim, 0, stream>>>(x, z, w, out, n_heads, head_v_dim, eps, pack);
}

// ============================================================================
// 5. DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, KV=1, D=256)
// ============================================================================
__global__ void k_kv_cache_append(const __nv_bfloat16* __restrict__ k,
                                  const __nv_bfloat16* __restrict__ v,
                                  __nv_bfloat16* __restrict__ k_cache,
                                  __nv_bfloat16* __restrict__ v_cache,
                                  int pos_start, int T, int D, const int* live) {
    if(live) pos_start=*live;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    int64_t dst = (int64_t)(pos_start + t) * D + d;
    k_cache[dst] = k[idx];
    v_cache[dst] = v[idx];
}

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream, const int* live) {
    int64_t total = (int64_t)T * head_dim;
    k_kv_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        k, v, k_cache, v_cache, pos_start, T, head_dim, live);
}

__global__ void k_idx_k_cache_append(const __nv_bfloat16* __restrict__ k_idx,
                                     __nv_bfloat16* __restrict__ idx_k_cache,
                                     int pos_start, int T, int D, const int* live) {
    if(live) pos_start=*live;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    idx_k_cache[(int64_t)(pos_start + t) * D + d] = k_idx[idx];
}

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream, const int* live) {
    int64_t total = (int64_t)T * idx_dim;
    k_idx_k_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        k_idx, idx_k_cache, pos_start, T, idx_dim, live);
}

__global__ void k_dsa_indexer_scores(const __nv_bfloat16* __restrict__ q_idx,
                                     const __nv_bfloat16* __restrict__ w_idx,
                                     const __nv_bfloat16* __restrict__ idx_k_cache,
                                     float* __restrict__ scores,
                                     int pos_start, int score_stride, int idx_heads, float w_scale, const int* live) {
    if(live) pos_start=*live;
    const int t = blockIdx.y;
    const int q_pos = pos_start + t;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + wid;
    if (j > q_pos) return;

    const __nv_bfloat16* k_row = idx_k_cache + (int64_t)j * 128;
    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;

    float k0 = nc_bf16_to_f32_dev(k_row[lane]);
    float k1 = nc_bf16_to_f32_dev(k_row[lane + 32]);
    float k2 = nc_bf16_to_f32_dev(k_row[lane + 64]);
    float k3 = nc_bf16_to_f32_dev(k_row[lane + 96]);

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const __nv_bfloat16* qh = q_tok + h * 128;
        float dot = nc_bf16_to_f32_dev(qh[lane])      * k0
                  + nc_bf16_to_f32_dev(qh[lane + 32]) * k1
                  + nc_bf16_to_f32_dev(qh[lane + 64]) * k2
                  + nc_bf16_to_f32_dev(qh[lane + 96]) * k3;
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            float wh = nc_bf16_to_f32_dev(w_tok[h]) * w_scale;
            total = fmaf(wh, fmaxf(0.0f, dot), total);
        }
    }
    if (lane == 0) {
        scores[(int64_t)t * score_stride + j] = total;
    }
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Stable DSA threshold and scatter. The 256 bins and the per-warp
// survivor counts use the same block scan. Ties follow all strict
// winners, in ascending token order within each group.
__device__ __forceinline__ unsigned dsa_scan(unsigned x,unsigned* sums){
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    #pragma unroll
    for(int i=1;i<32;i*=2){
        unsigned y=__shfl_up_sync(0xffffffff,x,i);
        if(lane>=i)x+=y;
    }
    if(lane==31)sums[warp]=x;
    __syncthreads();
    if(!warp){
        unsigned a=lane<8?sums[lane]:0u;
        #pragma unroll
        for(int i=1;i<8;i*=2){
            unsigned b=__shfl_up_sync(0xffffffff,a,i);
            if(lane>=i)a+=b;
        }
        if(lane<8)sums[lane]=a;
    }
    __syncthreads();
    return x+(warp?sums[warp-1]:0u);
}
__global__ void k_dsa_stable(const float* scores,int stride,int* ids,int pos,int k,const int* live){
    int t=blockIdx.x, i=threadIdx.x;
    const int n=(live?*live:pos)+t+1;
    int* out=ids+t*k;
    if(n<=k){
        for(int j=i;j<k;j+=256)out[j]=j<n?j:-1;
        return;
    }
    const float* row=scores+size_t(t)*stride;
    __shared__ unsigned bins[256],sums[8],prefix,rem;
    if(!i){prefix=0;rem=k;}
    for(int shift=24;shift>=0;shift-=8){
        bins[i]=0;
        __syncthreads();
        unsigned target=rem, probe=prefix;
        unsigned mask=shift==24?0u:(~0u<<(shift+8));
        for(int j=i;j<n;j+=256){
            unsigned u=float_to_ordered_u32(row[j]);
            if((u&mask)==probe){
                unsigned b=(u>>shift)&255u;
                unsigned peers=__match_any_sync(__activemask(),b);
                if((i&31)==__ffs(peers)-1)atomicAdd(bins+b,__popc(peers));
            }
        }
        __syncthreads();
        unsigned v=bins[255-i],end=dsa_scan(v,sums);
        if(end-v<target && target<=end){
            prefix=probe|((255u-i)<<shift);
            rem=target-(end-v);
        }
        __syncthreads();
    }
    const unsigned threshold=prefix;
    const int strict=k-int(rem);
    // One 8192-key batch fits in 256 ballots. Carry only the selected
    // counts between batches, saturating ties past k to avoid overflow.
    unsigned carry=0;
    for(int base=0;base<n;base+=8192){
        unsigned counts=0;
        #pragma unroll 1
        for(int j=0;j<32;j++){
            int p=base+256*j+i;
            if(base+256*j>=n)break;
            unsigned b=p<n?float_to_ordered_u32(row[p]):0;
            unsigned gt=__ballot_sync(~0u,p<n&&b>threshold);
            unsigned eq=__ballot_sync(~0u,p<n&&b==threshold);
            if((i&31)==0)bins[8*j+i/32]=__popc(gt)+(__popc(eq)<<16);
        }
        __syncthreads();
        if(base+i*32<n)counts=bins[i];
        unsigned end=dsa_scan(counts,sums);
        bins[i]=carry+end-counts;
        carry+=sums[7];
        carry=(carry&65535u)+(min(carry>>16,unsigned(k))<<16);
        __syncthreads();
        for(int j=i;j<8192 && base+(j&~31)<n;j+=256){
            int p=base+j;
            unsigned b=p<n?float_to_ordered_u32(row[p]):0;
            unsigned gt=__ballot_sync(~0u,p<n&&b>threshold);
            unsigned eq=__ballot_sync(~0u,p<n&&b==threshold);
            unsigned off=bins[j/32], lower=(1u<<(i&31))-1;
            if(p<n && b>threshold) out[(off&65535)+__popc(gt&lower)]=p;
            if(p<n && b==threshold){
                int idx=strict+(off>>16)+__popc(eq&lower);
                if(idx<k)out[idx]=p;
            }
        }
        __syncthreads();
    }
}

__global__ void k_dsa_radix_topk(const float* __restrict__ scores, int score_stride,
                                 int32_t* __restrict__ topk_out,
                                 int pos_start, int topk, const int* live, bool ordered) {
    if(live) pos_start=*live;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (int64_t)t * topk;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += blockDim.x) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const float* s_row = scores + (int64_t)t * score_stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_write_cnt;

    if (tid == 0) { s_prefix = 0; s_rem = (uint32_t)topk; s_write_cnt = 0; }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        uint32_t pref = s_prefix;
        uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int j = tid; j < kv_len; j += blockDim.x) {
            uint32_t key = float_to_ordered_u32(s_row[j]);
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    if (ordered) {
        // s_rem ties fill the last slots. Warp ballots make the index order
        // independent of block scheduling and pick the lowest ties first.
        __shared__ int offsets[8];
        int lane=tid%32, warp=tid/32;
        for(int pass=0; pass<2; pass++) {
            for(int base=0;base<kv_len;base+=256) {
                int j=base+tid;
                uint32_t key=j<kv_len ? float_to_ordered_u32(s_row[j]) : 0;
                bool keep=j<kv_len && (pass ? key==thresh : key>thresh);
                unsigned bits=__ballot_sync(0xffffffff,keep);
                if (!lane) offsets[warp]=__popc(bits);
                __syncthreads();
                if(!tid) {
                    int p=s_write_cnt;
                    for(int w=0;w<8;w++) {int n=offsets[w];offsets[w]=p;p+=n;}
                    s_write_cnt=p;
                }
                __syncthreads();
                int p=offsets[warp]+__popc(bits&((1u<<lane)-1));
                if(keep && p<topk) dst[p]=j;
                __syncthreads();
            }
        }
        return;
    }
    for (int j = tid; j < kv_len; j += blockDim.x) {
        if (float_to_ordered_u32(s_row[j]) > thresh) {
            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if ((int)pos < topk) dst[pos] = j;
        }
    }
    __syncthreads();
    for (int j = tid; j < kv_len; j += blockDim.x) {
        if (float_to_ordered_u32(s_row[j]) == thresh) {
            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if ((int)pos < topk) dst[pos] = j;
        }
    }
}

static uint32_t* get_tkp_scratch(size_t& out_words) {
    static uint32_t* s_buf[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { out_words = 0; return nullptr; }
    dev &= 15;
    constexpr size_t kWords = 8 * hip_dsa::TKP_ROW_WORDS;
    if (!s_buf[dev]) {
        if (cudaMalloc(&s_buf[dev], kWords * sizeof(uint32_t)) != cudaSuccess) {
            s_buf[dev] = nullptr;
            out_words = 0;
            return nullptr;
        }
    }
    out_words = kWords;
    return s_buf[dev];
}

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, const int* live, int capacity, bool ordered) {
    int max_kv = live ? capacity : pos_start + T;
    float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    bool scored = false;
#if defined(__HIP_PLATFORM_AMD__)
    if (!live) {
        scored = hip_dsa::launch_dsa_indexer_scores_hip_wmma(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, max_kv, idx_heads, idx_dim, w_scale, stream);
    }
#endif
    if (!scored) {
        dim3 grid((max_kv + 3) / 4, T);
        k_dsa_indexer_scores<<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, w_scale, live);
    }
    if (!live && hip_dsa::topk_fast_enabled()) {
        if (T <= 8 && pos_start >= 4 * hip_dsa::TKP_CHUNK && pos_start >= topk) {
            size_t sc_words = 0;
            uint32_t* sc = get_tkp_scratch(sc_words);
            if (sc && hip_dsa::launch_topk_par(score_scratch, max_kv, topk_out, pos_start, T, topk, sc, sc_words, stream)) {
                return;
            }
        }
        hip_dsa::k_topk_det_fast<<<T, 256, 0, stream>>>(score_scratch, max_kv, topk_out, pos_start, topk);
        return;
    }
    if(ordered && topk==2048){
        k_dsa_stable<<<T,256,0,stream>>>(score_scratch,max_kv,topk_out,pos_start,topk,live);
        return;
    }
    k_dsa_radix_topk<<<T, 256, 0, stream>>>(
        score_scratch, max_kv, topk_out, pos_start, topk, live, ordered);
}

__global__ void k_mqa_attn_split(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k_cache,
                                 const __nv_bfloat16* __restrict__ v_cache,
                                 const int32_t* __restrict__ sparse_idx,
                                 int topk,
                                 float* __restrict__ partial_out,
                                 float* __restrict__ partial_ml,
                                 int pos_start, int n_heads, int n_splits, const int* live) {
    if(live) pos_start=*live;
    const int th    = blockIdx.x;
    const int sp    = blockIdx.y;
    const int t     = th / n_heads;
    const int d     = threadIdx.x; // 0..255
    const int lane  = d & 31;
    const int wid   = d >> 5;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ float s_dot[8];
    const float scale = rsqrtf(256.0f);
    const float q_val = nc_bf16_to_f32_dev(q[(int64_t)th * 256 + d]) * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    for (int i = i0; i < i1; ++i) {
        int kv_pos = sp_row ? sp_row[i] : i;
        if (kv_pos < 0) continue;
        float k_val = nc_bf16_to_f32_dev(k_cache[(int64_t)kv_pos * 256 + d]);
        float dot = warp_reduce_sum(q_val * k_val);
        if (lane == 0) s_dot[wid] = dot;
        __syncthreads();
        float qk = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]
                 + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];

        float new_max = fmaxf(m_max, qk);
        float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        float p       = expf(qk - new_max);
        float v_val   = nc_bf16_to_f32_dev(v_cache[(int64_t)kv_pos * 256 + d]);
        acc   = fmaf(acc, alpha, p * v_val);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
        __syncthreads();
    }

    int64_t out_idx = ((int64_t)th * n_splits + sp) * 256 + d;
    partial_out[out_idx] = acc;
    if (d == 0) {
        int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
        partial_ml[ml_idx + 0] = m_max;
        partial_ml[ml_idx + 1] = l_sum;
    }
}

__global__ void k_mqa_attn_merge(const float* __restrict__ partial_out,
                                 const float* __restrict__ partial_ml,
                                 __nv_bfloat16* __restrict__ out,
                                 int n_splits) {
    const int th = blockIdx.x;
    const int d  = threadIdx.x;

    float g_max = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        if (m > g_max) g_max = m;
    }
    float g_sum = 0.0f;
    float g_acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        float l = partial_ml[((int64_t)th * n_splits + sp) * 2 + 1];
        if (l > 0.0f) {
            float w = expf(m - g_max);
            g_sum = fmaf(l, w, g_sum);
            g_acc = fmaf(partial_out[((int64_t)th * n_splits + sp) * 256 + d], w, g_acc);
        }
    }
    out[(int64_t)th * 256 + d] = nc_f32_to_bf16_dev(g_sum > 0.0f ? (g_acc / g_sum) : 0.0f);
}

void nc_mqa_attention(const __nv_bfloat16* q,
                      const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream, const int* live) {
    int max_kv = sparse_idx ? topk : (pos_start + T);
    int n_splits = 1;
    if ((T <= 4 || (n_heads==4 && T<=6)) && max_kv >= 128) n_splits = 8;
    else if (T <= 16 && max_kv >= 512) n_splits = 4;

    dim3 grid(T * n_heads, n_splits);
    k_mqa_attn_split<<<grid, head_dim, 0, stream>>>(
        q, k_cache, v_cache, sparse_idx, topk,
        split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, live);
    k_mqa_attn_merge<<<T * n_heads, head_dim, 0, stream>>>(
        split_out_scratch, split_ml_scratch, out, n_splits);
}

// ============================================================================
// 6. Parallel 256-Thread MoE Router Top-K (17x faster, exact tie-breaking!)
// ============================================================================
__device__ __forceinline__ bool better_pair(float v_a, int i_a, float v_b, int i_b) {
    return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__global__ void k_moe_router_topk_par(const float* __restrict__ logits,
                                      const float* __restrict__ biases,
                                      int32_t* __restrict__ topk_ids,
                                      float* __restrict__ topk_weights,
                                      int E, int K, float routed_scale,
                                      bool bias_in_score_space,NcRouteTasks tasks) {
    // 1 block of 256 threads per token; each thread holds 2 experts in registers (E <= 512)
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const float* l_row = logits + (int64_t)t * E;
    const int e0 = tid;
    const int e1 = tid + 256;

    float ky0 = -FLT_MAX, sc0 = 0.0f;
    float ky1 = -FLT_MAX, sc1 = 0.0f;
    if (e0 < E) {
        float lg = l_row[e0];
        sc0 = d_sigmoid(lg);
        float b = biases ? biases[e0] : 0.0f;
        ky0 = bias_in_score_space ? (sc0 + b) : (lg + b);
    }
    if (e1 < E) {
        float lg = l_row[e1];
        sc1 = d_sigmoid(lg);
        float b = biases ? biases[e1] : 0.0f;
        ky1 = bias_in_score_space ? (sc1 + b) : (lg + b);
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float   s_sc[8];
    __shared__ int32_t s_win;
    __shared__ float   s_out_w[16];

    float sum_w = 0.0f;
    int32_t* ids = topk_ids + (int64_t)t * K;
    float*   wts = topk_weights + (int64_t)t * K;

    for (int k = 0; k < K; ++k) {
        float   bv = ky0;
        int32_t bi = e0;
        float   bs = sc0;
        if (better_pair(ky1, e1, bv, bi)) { bv = ky1; bi = e1; bs = sc1; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            float   os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; s_sc[wid] = bs; }
        __syncthreads();

        if (wid == 0) {
            float   wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
            int32_t wi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
            float   ws = (lane < 8) ? s_sc[lane]  : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                float   os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
                if (better_pair(ov, oi, wv, wi)) { wv = ov; wi = oi; ws = os; }
            }
            if (lane == 0) {
                s_win = wi;
                ids[k] = wi;
                s_out_w[k] = ws;
                sum_w += ws;
            }
        }
        __syncthreads();

        int32_t win = s_win;
        if (e0 == win) ky0 = -FLT_MAX;
        if (e1 == win) ky1 = -FLT_MAX;
    }

    if(tasks.pool && tid<K){
        int i=t*K+tid;
        auto p=tasks.pool+ids[tid]*tasks.stride;
        tasks.a[i]=p;tasks.b[i]=p+tasks.s1;
        tasks.c[i]=p+tasks.w2;tasks.d[i]=p+tasks.s2;
        tasks.tok[i]=t;
    }
    if (tid == 0) {
        float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K; ++k) wts[k] = s_out_w[k] * inv;
    }
}

void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream,NcRouteTasks tasks) {
    k_moe_router_topk_par<<<T, 256, 0, stream>>>(
        router_logits, router_biases, topk_ids, topk_weights,
        E, K, routed_scale, bias_in_score_space,tasks);
}

// ============================================================================
// 6b. Roofline 0B-SMEM, 128-bit uint4, Register-Only E2M1 Native CUDA MXFP4 Experts
//     - Zero constant-memory serialization (3-instruction 0xC8643210u ALU decode)
//     - Zero shared memory (100% SM occupancy), L2-cached uint4 activations
//     - W1 (L=768/1536): 8 lanes/row (16 rows/block, exact 128B cache-line coalescing)
//     - W2 (I=4096/7168): 32 lanes/row (4 rows/block, 512B coalesced loads)
// ============================================================================
__device__ __forceinline__ float dot8_mxfp4_2x_bf16x8(uint32_t packed, uint4 xv) {
    float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
    float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
    float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
    float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
    float s = d_e2m1_2x_reg(packed) * x0.x;
    s = fmaf(d_e2m1_2x_reg(packed >> 4),  x0.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 8),  x1.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 12), x1.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 16), x2.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 20), x2.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 24), x3.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 28), x3.y, s);
    return s;
}

__device__ __forceinline__ float dot32_mxfp4_bf16(uint4 wv, float sc_half, const uint4* x_blk4) {
    float b = dot8_mxfp4_2x_bf16x8(wv.x, __ldg(x_blk4 + 0))
            + dot8_mxfp4_2x_bf16x8(wv.y, __ldg(x_blk4 + 1))
            + dot8_mxfp4_2x_bf16x8(wv.z, __ldg(x_blk4 + 2))
            + dot8_mxfp4_2x_bf16x8(wv.w, __ldg(x_blk4 + 3));
    return b * sc_half;
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_batched(
    const __nv_bfloat16* __restrict__ latent_in,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const int task_i   = blockIdx.y;
    const int sub_wid  = threadIdx.x >> 3;  // 0..15 (16 rows per 128-thread block)
    const int sub_lane = threadIdx.x & 7;   // 0..7 (8 lanes/row = 128B coalesced line)
    const int row      = blockIdx.x * 16 + sub_wid;
    if (row >= inter_dim) return;

    const int tok = tok_idx[task_i];
    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w1_ptrs[task_i] + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = s1_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * latent_dim);

    float acc = 0.0f;
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (sub_lane == 0) {
        inter_out[(int64_t)task_i * inter_dim + row] =
            nc_f32_to_bf16_dev(d_clamped_relu2(acc, clamp_scale, inv_clamp));
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_batched(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim, float* partial) {

    const int task_i = blockIdx.y;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row    = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w2_ptrs[task_i] + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = s2_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)task_i * inter_dim);

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        int tok = tok_idx[task_i];
        if (partial) partial[(int64_t)task_i*latent_dim+row]=acc*weights[task_i];
        else atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], acc * weights[task_i]);
    }
}

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx, const float* d_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, float* partial) {
    if (n_tasks <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_tasks);
    k_mxfp4_w1_act_batched<<<g1, 128, 0, stream>>>(
        latent_in, d_w1_ptrs, d_s1_ptrs, d_tok_idx, inter_scratch,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

    dim3 g2((latent_dim + 3) / 4, n_tasks);
    k_mxfp4_w2_accum_batched<<<g2, 128, 0, stream>>>(
        inter_scratch, d_w2_ptrs, d_s2_ptrs, d_tok_idx, d_weights, latent_accum,
        latent_dim, inter_dim, partial);
}

// Grouped Prefill W1: decodes each 8-weight word ONCE into 8 regs, multiplies across cnt<=8 tokens (low regs, 0 spills, 0B smem!)
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row      = blockIdx.x * 16 + sub_wid;
    const int cnt      = grp.count;
    if(!cnt)return;
    if (row >= inter_dim) return;

    __shared__ int32_t s_toks[8];
    if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();

    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
            float w0 = d_e2m1_2x_reg(p)       * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4)  * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8)  * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                         fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = acc[m];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (sub_lane == 0) {
            inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] =
                nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim, float* partial) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    const int cnt  = grp.count;
    if(!cnt)return;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
            float w0 = d_e2m1_2x_reg(p)       * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4)  * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8)  * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                         fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            int tok = group_tok_ids[grp.tok_offset + m];
            float wt = group_weights[grp.tok_offset + m];
            if (partial) partial[(int64_t)(grp.tok_offset+m)*latent_dim+row]=s*wt;
            else atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], s * wt);
        }
    }
}

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream, float* partial) {
    if (n_groups <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_groups);
    k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, inter_scratch,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

    dim3 g2((latent_dim + 3) / 4, n_groups);
    k_mxfp4_w2_accum_grouped<<<g2, 128, 0, stream>>>(
        inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
        latent_dim, inter_dim, partial);
}

// ============================================================================
// 6c. Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + STRATA_DP4A
//     Bit-compatible with engine/src/quant/sk_codecs.cpp for Flash-422B!
// ============================================================================
__global__ void k_fwht64_quant_q8_1(const float* __restrict__ x,
                                    NcBlockQ8_1_G64* __restrict__ out,
                                    int n_blocks_total) {
    // 1 warp (32 lanes) per 64-element block (2 elements per lane: v0 = idx, v1 = idx + 32)
    const int blk  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n_blocks_total) return;

    const float* xb = x + (int64_t)blk * 64;
    float v0 = xb[lane];
    float v1 = xb[lane + 32];

    // Stage 0..4 (stride 1, 2, 4, 8, 16) within each half [0..31] and [32..63]
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
        bool hi = (lane & stride) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    // Stage 5 (stride 32 between v0 and v1) + normalize by 1/sqrt(64) = 0.125
    float t0 = (v0 + v1) * 0.125f;
    float t1 = (v0 - v1) * 0.125f;

    float amax = warp_reduce_max(fmaxf(fabsf(t0), fabsf(t1)));
    float d = amax / 127.0f;
    float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(t0 * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(t1 * inv_d)));

    float s_part = (float)(q0 + q1) * d;
    float s_tot  = warp_reduce_sum(s_part);

    NcBlockQ8_1_G64& dst = out[blk];
    dst.qs[lane]      = static_cast<int8_t>(q0);
    dst.qs[lane + 32] = static_cast<int8_t>(q1);
    if (lane == 0) {
        dst.d = d;
        dst.s = s_tot;
    }
}

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream) {
    int n_blocks = T * (K >> 6);
    int warps_per_blk = 4;
    int grid = (n_blocks + warps_per_blk - 1) / warps_per_blk;
    k_fwht64_quant_q8_1<<<grid, 128, 0, stream>>>(x, out, n_blocks);
}

template <int SK_BITS>
__global__ void k_sk_gemv_dp4a(const uint8_t* __restrict__ weights,
                               const NcBlockQ8_1_G64* __restrict__ x_q8,
                               float* __restrict__ out,
                               int nrows, int ncols) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= nrows) return;

    constexpr int SB_BYTES = (SK_BITS == 4) ? 134 : (SK_BITS == 3 ? 102 : 70);
    constexpr float HALF_OFF = (SK_BITS == 4) ? 7.5f : (SK_BITS == 3 ? 3.5f : 1.5f);

    const int n_sb = ncols >> 8; // / 256
    const uint8_t* row_ptr = weights + (int64_t)row * n_sb * SB_BYTES;

    const int g    = lane >> 3;        // 0..3 sub-group of 64 weights
    const int in_g = (lane & 7) << 3;  // 0,8,..,56 within sub-group (8 weights per lane)
    float acc = 0.0f;

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * SB_BYTES;
        __half D_h;
        memcpy(&D_h, blk, 2);
        const float D = __half2float(D_h);
        const uint8_t* u  = blk + 2;
        const uint8_t* pl = blk + 6;

        const NcBlockQ8_1_G64& xb = x_q8[s * 4 + g];
        const float eff = D * ((float)u[g] * (1.0f / 255.0f));

        int w4_0 = 0, w4_1 = 0;
        if constexpr (SK_BITS == 4) {
            const int bo = g * 32 + (in_g >> 1);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1], b2 = pl[bo + 2], b3 = pl[bo + 3];
            w4_0 = (int)(b0 & 0x0F) | ((int)(b0 >> 4) << 8) | ((int)(b1 & 0x0F) << 16) | ((int)(b1 >> 4) << 24);
            w4_1 = (int)(b2 & 0x0F) | ((int)(b2 >> 4) << 8) | ((int)(b3 & 0x0F) << 16) | ((int)(b3 >> 4) << 24);
        } else if constexpr (SK_BITS == 2) {
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            w4_0 = (int)(b0 & 3) | ((int)((b0 >> 2) & 3) << 8) | ((int)((b0 >> 4) & 3) << 16) | ((int)(b0 >> 6) << 24);
            w4_1 = (int)(b1 & 3) | ((int)((b1 >> 2) & 3) << 8) | ((int)((b1 >> 4) & 3) << 16) | ((int)(b1 >> 6) << 24);
        } else {
            // S3_K: 64 bytes low 2 bits + 32 bytes high 1 bit
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            uint8_t hb = pl[64 + g * 8 + (in_g >> 3)];
            w4_0 = (int)((b0 & 3)        | (((hb >> 0) & 1) << 2))
                 | ((int)(((b0 >> 2) & 3) | (((hb >> 1) & 1) << 2)) << 8)
                 | ((int)(((b0 >> 4) & 3) | (((hb >> 2) & 1) << 2)) << 16)
                 | ((int)((b0 >> 6)       | (((hb >> 3) & 1) << 2)) << 24);
            w4_1 = (int)((b1 & 3)        | (((hb >> 4) & 1) << 2))
                 | ((int)(((b1 >> 2) & 3) | (((hb >> 5) & 1) << 2)) << 8)
                 | ((int)(((b1 >> 4) & 3) | (((hb >> 6) & 1) << 2)) << 16)
                 | ((int)((b1 >> 6)       | (((hb >> 7) & 1) << 2)) << 24);
        }

        int x4_0, x4_1;
        memcpy(&x4_0, xb.qs + in_g + 0, 4);
        memcpy(&x4_1, xb.qs + in_g + 4, 4);
        int isum = STRATA_DP4A(w4_0, x4_0, 0);
        isum     = STRATA_DP4A(w4_1, x4_1, isum);

        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        if ((lane & 7) == 0) {
            acc += eff * (xb.d * (float)isum - HALF_OFF * xb.s);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (lane == 0) out[row] = acc;
}

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream) {
    int blocks = (nrows + 3) / 4;
    if (sk_bits == 4)      k_sk_gemv_dp4a<4><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else if (sk_bits == 3) k_sk_gemv_dp4a<3><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else                   k_sk_gemv_dp4a<2><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
}

// ============================================================================
// 7. Fast GPU Argmax over FP32 logits [V=262144]
// ============================================================================
__global__ void k_argmax_f32_p1(const float* __restrict__ logits, int V,
                                float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = wv; blk_idx[blockIdx.x] = wi; }
    }
}

__global__ void k_argmax_f32_p2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                int n, int32_t* __restrict__ out_id, float* __restrict__ out_val) {
    int tid = threadIdx.x;
    float bv = (tid < n) ? blk_val[tid] : -FLT_MAX;
    int32_t bi = (tid < n) ? blk_idx[tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (tid == 0) { *out_id = bi; *out_val = bv; }
}

void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream) {
    int blocks = 32;
    k_argmax_f32_p1<<<blocks, 256, 0, stream>>>(logits, V, d_out_val + 1, d_out_id + 1);
    k_argmax_f32_p2<<<1, 32, 0, stream>>>(d_out_val + 1, d_out_id + 1, blocks, d_out_id, d_out_val);
}

// ---- Asymmetric Peer Experts Direct Hardware Signaling (PR #7310) ----
__global__ void __launch_bounds__(256, 4) k_peer_copy_and_signal(
    const float* __restrict__ src,
    float* __restrict__ dst_mapped,
    int n_floats,
    int* __restrict__ d_blocks_finished,
    uint32_t* __restrict__ d_flag_dev,
    uint32_t val) {

    const int n4 = n_floats >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst_mapped);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n4; i += stride) {
        dst4[i] = src4[i];
    }
    const int tail_start = n4 << 2;
    for (int i = tail_start + tid; i < n_floats; i += stride) {
        dst_mapped[i] = src[i];
    }

    __syncthreads();
    __shared__ bool is_last_block;
    if (threadIdx.x == 0) {
        __threadfence_system();
        int ticket = atomicAdd(d_blocks_finished, 1);
        is_last_block = (ticket == (int)gridDim.x - 1);
    }
    __syncthreads();
    if (is_last_block && threadIdx.x == 0) {
        *d_blocks_finished = 0;
        *(volatile uint32_t*)d_flag_dev = val;
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(1, 1) k_wait_flag_ge(
    const volatile uint32_t* __restrict__ d_flag_dev,
    uint32_t want_val) {
    while (*d_flag_dev < want_val) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
    __threadfence_system();
}

void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream) {
    const int n4 = n_floats >> 2;
    const int work = (n4 > 0) ? n4 : n_floats;
    int blocks = (work + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 32) blocks = 32;
    k_peer_copy_and_signal<<<blocks, 256, 0, stream>>>(
        src, dst_mapped, n_floats, d_blocks_finished, d_flag_dev, val);
}

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream) {
    k_wait_flag_ge<<<1, 1, 0, stream>>>(d_flag_dev, want_val);
}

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

        dim3 grid((max_kv + 3) / 4, T);
        k_dsa_indexer_scores<<<grid, 128, 0, 0>>>(dq, dw, dk, ds_ref, pos, max_kv, H, w_scale, nullptr);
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
        size_t sc_words = 0;
        uint32_t* tkp_sc = get_tkp_scratch(sc_words);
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
        (void)cudaFree(dsc); (void)cudaFree(d_ref); (void)cudaFree(d_par);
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

}  // namespace strata::nemochonk
