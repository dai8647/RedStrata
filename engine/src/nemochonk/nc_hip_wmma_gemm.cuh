// engine/src/nemochonk/nc_hip_wmma_gemm.cuh
// RedStrata Phase 6A-1: Direct Wave32 INT8 WMMA GEMM for Q6_B32 (dense::Packed<6>) on RDNA3 (gfx11xx).
// Eliminates nc_dense_expand_sm86<6> (BF16 scratch expansion) + rocBLAS SGEMM for prefill (M > 4).
// Zero new hipMalloc: reuses caller's BF16 scratch for INT8 activation + per-128 scale.
#pragma once

#include "nc_dense_lowbit_sm86.cuh"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::nemochonk::hip_q6_wmma {

using B = __nv_bfloat16;

inline bool q6_wmma_enabled() noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    // Phase 6A-1 bench on RX 7800 XT (gfx1101): opt-in only (STRATA_HIP_Q6_WMMA=1).
    // rocBLAS Tensile BF16 WMMA + expand outperformed custom INT8 WMMA (pp4096: 658.66 vs 477.64 tok/s).
    static const int flag = []() {
        const char* env = std::getenv("STRATA_HIP_Q6_WMMA");
        if (!env || env[0] != '1') return 0;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return 0;
        return (std::strncmp(p.gcnArchName, "gfx11", 5) == 0) ? 1 : 0;
    }();
    return flag != 0;
#else
    return false;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#define NC_HIP_HAVE_Q6_WMMA 1
using v4i32 = int32_t __attribute__((ext_vector_type(4)));
using v8i32 = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8i32 q6_wmma_i8(const v4i32& a, const v4i32& b, const v8i32& c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
#endif

__device__ __forceinline__ float q6_apply_relu2(float v, float relu_scale) {
    if (relu_scale <= 0.f) return v;
    if (v <= 0.f) return 0.f;
    float c = relu_scale * tanhf(v / relu_scale);
    c = __bfloat162float(__float2bfloat16(c));
    return c > 0.f ? c * c : 0.f;
}

template <typename OutT>
__device__ __forceinline__ OutT q6_cvt_out(float v, float relu_scale) {
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        return __float2bfloat16(q6_apply_relu2(v, relu_scale));
    } else {
        return v;
    }
}

// Quantize BF16 [M, K] -> symmetric INT8 [M, K] + per-128 float scale [M, K/128].
// Grid: dim3(K / 128, M), blockDim = 32 (1 warp per 128 elements).
static __global__ void __launch_bounds__(32) k_q6_act_quant128(
    const B* __restrict__ x, int K, int8_t* __restrict__ ah, float* __restrict__ asc) {
    const int ch = blockIdx.x;
    const int m  = blockIdx.y;
    const int lane = threadIdx.x;
    const B* xr = x + (size_t)m * K + ch * 128 + lane * 4;
    float v0 = __bfloat162float(xr[0]);
    float v1 = __bfloat162float(xr[1]);
    float v2 = __bfloat162float(xr[2]);
    float v3 = __bfloat162float(xr[3]);
    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    const float sc  = am * (1.0f / 127.0f);
    const float inv = (am > 1e-30f) ? (127.0f / am) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * inv)));
    const uint32_t packed =
        ((uint32_t)(uint8_t)(int8_t)q0)       |
        ((uint32_t)(uint8_t)(int8_t)q1 << 8)  |
        ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
        ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    *reinterpret_cast<uint32_t*>(ah + (size_t)m * K + ch * 128 + lane * 4) = packed;
    if (lane == 0) asc[(size_t)m * (K >> 7) + ch] = sc;
}

// Unpack one Q6_B32 block (32 weights = uint4 lo + uint2 hi) into 8x uint32 (32 signed int8 in [-31..+31])
// and store directly into LDS row at col offset (half * 32).
__device__ __forceinline__ void q6_unpack_to_lds(uint4 a, uint2 h, int8_t* dst32) {
    uint4 u0, u1;
    const unsigned a0 = a.x, a1 = a.y, a2 = a.z, a3 = a.w;
    const unsigned hx = h.x, hy = h.y;
    u0.x = (((a0 & 0x0f0f0f0fu) | ((hx & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
    u0.y = ((((a0 >> 4) & 0x0f0f0f0fu) | (((hx >> 2) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
    u0.z = (((a1 & 0x0f0f0f0fu) | (((hx >> 4) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
    u0.w = ((((a1 >> 4) & 0x0f0f0f0fu) | (((hx >> 6) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
    u1.x = (((a2 & 0x0f0f0f0fu) | ((hy & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
    u1.y = ((((a2 >> 4) & 0x0f0f0f0fu) | (((hy >> 2) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
    u1.z = (((a3 & 0x0f0f0f0fu) | (((hy >> 4) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
    u1.w = ((((a3 >> 4) & 0x0f0f0f0fu) | (((hy >> 6) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
    *reinterpret_cast<uint4*>(dst32 + 0)  = u0;
    *reinterpret_cast<uint4*>(dst32 + 16) = u1;
}

// ------------------------------------------------------------------------------------------------
// 1. Native Wave32 INT8 WMMA 128x128x64 GEMM for Q6_B32 (RDNA3 gfx11xx)
//    256 threads = 8 warps (4x2), each warp computes 32x64 (2x4 WMMA).
//    Exact per-32 FP16 weight scale rescaling every 2 WMMA k-steps (32 elems).
// ------------------------------------------------------------------------------------------------
template <typename OutT>
static __global__ void __launch_bounds__(256) k_gemm_q6_wmma_128(
    sm86::Q6_B32 w,
    const int8_t* __restrict__ a,
    const float* __restrict__ a_sc,
    int M, int N, int K, float relu_scale,
    OutT* __restrict__ y) {
#if defined(NC_HIP_HAVE_Q6_WMMA)
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;  // 0..3 (32 rows of M per warp)
    const int wn   = warp & 1;   // 0..1 (64 cols of N per warp)
    const int l_row = lane & 15;
    const int hh    = lane >> 4;

    // L2-friendly swizzle: kGrpM = 8 M-tiles grouped before advancing N
    constexpr int kGrpM = 8;
    const int n_grid = (int)gridDim.x;
    const int m_grid = (int)gridDim.y;
    const int lin    = (int)blockIdx.y * n_grid + (int)blockIdx.x;
    const int grp_sz = kGrpM * n_grid;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * kGrpM;
    const int m_in_grp = min(m_grid - first_m, kGrpM);
    const int in_grp = lin % grp_sz;
    const int m0 = (first_m + (in_grp % m_in_grp)) * 128;
    const int n0 = (in_grp / m_in_grp) * 128;

    constexpr int kLdsStride = 80; // 20 LDS banks: zero bank conflicts on ds_read_b128 (v4i32)
    alignas(16) __shared__ int8_t sa[128][kLdsStride];
    alignas(16) __shared__ int8_t sw[128][kLdsStride];
    __shared__ float s_asc[128];
    __shared__ float s_wsc[2][128];

    float facc[2][4][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            #pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][nj][i] = 0.f;

    const int k_blks = K >> 5;
    const int ldsx   = K >> 7;
    const int wr     = tid >> 1; // 0..127
    const int wh     = tid & 1;  // 0..1 (32-elem half within BK=64)
    const int c0     = tid, c1 = 256 + tid;
    const int ar0    = c0 >> 2, alk0 = (c0 & 3) * 16;
    const int ar1    = c1 >> 2, alk1 = (c1 & 3) * 16;

    auto prefetch_a = [&](int k0, uint4& v0, uint4& v1) {
        v0 = (m0 + ar0 < M) ? *reinterpret_cast<const uint4*>(a + (size_t)(m0 + ar0) * K + k0 + alk0) : make_uint4(0, 0, 0, 0);
        v1 = (m0 + ar1 < M) ? *reinterpret_cast<const uint4*>(a + (size_t)(m0 + ar1) * K + k0 + alk1) : make_uint4(0, 0, 0, 0);
    };
    auto prefetch_w = [&](int k0, uint4& lo, uint2& hi, float& sc) {
        if (n0 + wr < N) {
            const size_t blk = (size_t)(n0 + wr) * k_blks + (k0 >> 5) + wh;
            lo = w.lo[blk];
            hi = w.hi[blk];
            sc = __half2float(w.d[blk]);
        } else {
            lo = make_uint4(0, 0, 0, 0);
            hi = make_uint2(0, 0);
            sc = 0.f;
        }
    };

    uint4 pa0, pa1, pw_lo;
    uint2 pw_hi;
    float pw_sc;
    prefetch_a(0, pa0, pa1);
    prefetch_w(0, pw_lo, pw_hi, pw_sc);

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 64) {
        *reinterpret_cast<uint4*>(&sa[ar0][alk0]) = pa0;
        *reinterpret_cast<uint4*>(&sa[ar1][alk1]) = pa1;
        q6_unpack_to_lds(pw_lo, pw_hi, &sw[wr][wh * 32]);
        s_wsc[wh][wr] = pw_sc;
        if (tid < 128) {
            const int gm = m0 + tid;
            s_asc[tid] = (gm < M) ? a_sc[(size_t)gm * ldsx + (k0 >> 7)] : 0.f;
        }
        __syncthreads();

        const int knext = k0 + 64;
        if (knext < K) {
            prefetch_a(knext, pa0, pa1);
            prefetch_w(knext, pw_lo, pw_hi, pw_sc);
        }

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            v8i32 itile[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) itile[mi][nj] = {0, 0, 0, 0, 0, 0, 0, 0};

            #pragma unroll 2
            for (int t = 0; t < 2; ++t) {
                const int ks = half * 32 + t * 16;
                const v4i32 a0 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 0  + l_row][ks]);
                const v4i32 a1 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 16 + l_row][ks]);
                const v4i32 b0 = *reinterpret_cast<const v4i32*>(&sw[wn * 64 + 0  + l_row][ks]);
                const v4i32 b1 = *reinterpret_cast<const v4i32*>(&sw[wn * 64 + 16 + l_row][ks]);
                const v4i32 b2 = *reinterpret_cast<const v4i32*>(&sw[wn * 64 + 32 + l_row][ks]);
                const v4i32 b3 = *reinterpret_cast<const v4i32*>(&sw[wn * 64 + 48 + l_row][ks]);

                itile[0][0] = q6_wmma_i8(a0, b0, itile[0][0]);
                itile[0][1] = q6_wmma_i8(a0, b1, itile[0][1]);
                itile[0][2] = q6_wmma_i8(a0, b2, itile[0][2]);
                itile[0][3] = q6_wmma_i8(a0, b3, itile[0][3]);
                itile[1][0] = q6_wmma_i8(a1, b0, itile[1][0]);
                itile[1][1] = q6_wmma_i8(a1, b1, itile[1][1]);
                itile[1][2] = q6_wmma_i8(a1, b2, itile[1][2]);
                itile[1][3] = q6_wmma_i8(a1, b3, itile[1][3]);
            }

            float ws[4];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) ws[nj] = s_wsc[half][wn * 64 + nj * 16 + l_row];

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tm = wm * 32 + mi * 16 + hh + 2 * i;
                    const float as = s_asc[tm];
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        facc[mi][nj][i] = fmaf((float)itile[mi][nj][i], as * ws[nj], facc[mi][nj][i]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = m0 + wm * 32 + mi * 16 + hh + 2 * i;
            if (t >= M) continue;
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int r = n0 + wn * 64 + nj * 16 + l_row;
                if (r < N) y[(size_t)t * N + r] = q6_cvt_out<OutT>(facc[mi][nj][i], relu_scale);
            }
        }
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// 2. Native Wave32 INT8 WMMA 64x64x64 GEMM for Q6_B32 (medium M: 17..64 or small N)
//    128 threads = 4 warps (2x2), each warp computes 32x32 (2x2 WMMA).
// ------------------------------------------------------------------------------------------------
template <typename OutT>
static __global__ void __launch_bounds__(128) k_gemm_q6_wmma_64(
    sm86::Q6_B32 w,
    const int8_t* __restrict__ a,
    const float* __restrict__ a_sc,
    int M, int N, int K, float relu_scale,
    OutT* __restrict__ y) {
#if defined(NC_HIP_HAVE_Q6_WMMA)
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;  // 0..1
    const int wn   = warp & 1;   // 0..1
    const int l_row = lane & 15;
    const int hh    = lane >> 4;
    const int m0 = (int)blockIdx.y * 64;
    const int n0 = (int)blockIdx.x * 64;

    constexpr int kLdsStride = 80;
    alignas(16) __shared__ int8_t sa[64][kLdsStride];
    alignas(16) __shared__ int8_t sw[64][kLdsStride];
    __shared__ float s_asc[64];
    __shared__ float s_wsc[2][64];

    float facc[2][2][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int nj = 0; nj < 2; ++nj)
            #pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][nj][i] = 0.f;

    const int k_blks = K >> 5;
    const int ldsx   = K >> 7;
    const int wr     = tid >> 1; // 0..63
    const int wh     = tid & 1;  // 0..1

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 64) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int ch = p * 128 + tid;
            const int lr = ch >> 2, lk = (ch & 3) * 16;
            const int gm = m0 + lr;
            *reinterpret_cast<uint4*>(&sa[lr][lk]) = (gm < M)
                ? *reinterpret_cast<const uint4*>(a + (size_t)gm * K + k0 + lk)
                : make_uint4(0, 0, 0, 0);
        }
        if (n0 + wr < N) {
            const size_t blk = (size_t)(n0 + wr) * k_blks + (k0 >> 5) + wh;
            q6_unpack_to_lds(w.lo[blk], w.hi[blk], &sw[wr][wh * 32]);
            s_wsc[wh][wr] = __half2float(w.d[blk]);
        } else {
            q6_unpack_to_lds(make_uint4(0, 0, 0, 0), make_uint2(0, 0), &sw[wr][wh * 32]);
            s_wsc[wh][wr] = 0.f;
        }
        if (tid < 64) {
            const int gm = m0 + tid;
            s_asc[tid] = (gm < M) ? a_sc[(size_t)gm * ldsx + (k0 >> 7)] : 0.f;
        }
        __syncthreads();

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            v8i32 itile[2][2] = {
                {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}},
                {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}}
            };
            #pragma unroll 2
            for (int t = 0; t < 2; ++t) {
                const int ks = half * 32 + t * 16;
                const v4i32 a0 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 0  + l_row][ks]);
                const v4i32 a1 = *reinterpret_cast<const v4i32*>(&sa[wm * 32 + 16 + l_row][ks]);
                const v4i32 b0 = *reinterpret_cast<const v4i32*>(&sw[wn * 32 + 0  + l_row][ks]);
                const v4i32 b1 = *reinterpret_cast<const v4i32*>(&sw[wn * 32 + 16 + l_row][ks]);
                itile[0][0] = q6_wmma_i8(a0, b0, itile[0][0]);
                itile[0][1] = q6_wmma_i8(a0, b1, itile[0][1]);
                itile[1][0] = q6_wmma_i8(a1, b0, itile[1][0]);
                itile[1][1] = q6_wmma_i8(a1, b1, itile[1][1]);
            }
            const float ws0 = s_wsc[half][wn * 32 + 0  + l_row];
            const float ws1 = s_wsc[half][wn * 32 + 16 + l_row];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tm = wm * 32 + mi * 16 + hh + 2 * i;
                    const float as = s_asc[tm];
                    facc[mi][0][i] = fmaf((float)itile[mi][0][i], as * ws0, facc[mi][0][i]);
                    facc[mi][1][i] = fmaf((float)itile[mi][1][i], as * ws1, facc[mi][1][i]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = m0 + wm * 32 + mi * 16 + hh + 2 * i;
            if (t >= M) continue;
            const int r0 = n0 + wn * 32 + l_row;
            const int r1 = r0 + 16;
            if (r0 < N) y[(size_t)t * N + r0] = q6_cvt_out<OutT>(facc[mi][0][i], relu_scale);
            if (r1 < N) y[(size_t)t * N + r1] = q6_cvt_out<OutT>(facc[mi][1][i], relu_scale);
        }
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// 3. Native Wave32 INT8 WMMA 16x64x64 GEMM for Q6_B32 (small M: 5..16)
//    128 threads = 4 warps (1x4), each warp computes 16x16.
// ------------------------------------------------------------------------------------------------
template <typename OutT>
static __global__ void __launch_bounds__(128) k_gemm_q6_wmma_16x64(
    sm86::Q6_B32 w,
    const int8_t* __restrict__ a,
    const float* __restrict__ a_sc,
    int M, int N, int K, float relu_scale,
    OutT* __restrict__ y) {
#if defined(NC_HIP_HAVE_Q6_WMMA)
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int hh    = lane >> 4;
    const int m0 = (int)blockIdx.y * 16;
    const int n0 = (int)blockIdx.x * 64;

    constexpr int kLdsStride = 80;
    alignas(16) __shared__ int8_t sa[16][kLdsStride];
    alignas(16) __shared__ int8_t sw[64][kLdsStride];
    __shared__ float s_asc[16];
    __shared__ float s_wsc[2][64];

    float facc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int k_blks = K >> 5;
    const int ldsx   = K >> 7;
    const int wr     = tid >> 1; // 0..63
    const int wh     = tid & 1;  // 0..1

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 64) {
        if (tid < 64) {
            const int lr = tid >> 2, lk = (tid & 3) * 16;
            const int gm = m0 + lr;
            *reinterpret_cast<uint4*>(&sa[lr][lk]) = (gm < M)
                ? *reinterpret_cast<const uint4*>(a + (size_t)gm * K + k0 + lk)
                : make_uint4(0, 0, 0, 0);
        }
        if (n0 + wr < N) {
            const size_t blk = (size_t)(n0 + wr) * k_blks + (k0 >> 5) + wh;
            q6_unpack_to_lds(w.lo[blk], w.hi[blk], &sw[wr][wh * 32]);
            s_wsc[wh][wr] = __half2float(w.d[blk]);
        } else {
            q6_unpack_to_lds(make_uint4(0, 0, 0, 0), make_uint2(0, 0), &sw[wr][wh * 32]);
            s_wsc[wh][wr] = 0.f;
        }
        if (tid < 16) {
            const int gm = m0 + tid;
            s_asc[tid] = (gm < M) ? a_sc[(size_t)gm * ldsx + (k0 >> 7)] : 0.f;
        }
        __syncthreads();

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            v8i32 itile = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 2
            for (int t = 0; t < 2; ++t) {
                const int ks = half * 32 + t * 16;
                const v4i32 a0 = *reinterpret_cast<const v4i32*>(&sa[l_row][ks]);
                const v4i32 b0 = *reinterpret_cast<const v4i32*>(&sw[warp * 16 + l_row][ks]);
                itile = q6_wmma_i8(a0, b0, itile);
            }
            const float ws = s_wsc[half][warp * 16 + l_row];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tm = hh + 2 * i;
                facc[i] = fmaf((float)itile[i], s_asc[tm] * ws, facc[i]);
            }
        }
        __syncthreads();
    }

    const int r = n0 + warp * 16 + l_row;
    if (r < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = m0 + hh + 2 * i;
            if (t < M) y[(size_t)t * N + r] = q6_cvt_out<OutT>(facc[i], relu_scale);
        }
    }
#endif
}

template <typename OutT>
inline bool launch_q6_wmma_gemm(
    const B* x, sm86::Q6_B32 w, OutT* y,
    int M, int N, int K, float relu_scale,
    B* scratch, cudaStream_t stream, bool force = false) {
#if defined(__HIP_PLATFORM_AMD__)
    if ((!force && !q6_wmma_enabled()) || !x || !y || !scratch || !w.lo || !w.hi || !w.d) return false;
    if (M <= 4 || (K & 127) != 0 || (N & 15) != 0) return false;
    // Scratch is guaranteed >= 2 * N * K bytes (BF16 weight expansion size).
    // Need ah (M * K bytes) + 256B align + asc (M * (K/128) * 4 bytes) <= 2 * N * K.
    if (M > N) return false;

    uint8_t* sp = reinterpret_cast<uint8_t*>(scratch);
    auto* d_ah = reinterpret_cast<int8_t*>(sp);
    const size_t ah_bytes = ((size_t)M * K + 255u) & ~size_t(255u);
    auto* d_asc = reinterpret_cast<float*>(sp + ah_bytes);

    k_q6_act_quant128<<<dim3(K >> 7, M), 32, 0, stream>>>(x, K, d_ah, d_asc);

    if (M <= 16) {
        dim3 grid((N + 63) / 64, (M + 15) / 16);
        k_gemm_q6_wmma_16x64<OutT><<<grid, 128, 0, stream>>>(w, d_ah, d_asc, M, N, K, relu_scale, y);
    } else if (M <= 64 || N < 128) {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        k_gemm_q6_wmma_64<OutT><<<grid, 128, 0, stream>>>(w, d_ah, d_asc, M, N, K, relu_scale, y);
    } else {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        k_gemm_q6_wmma_128<OutT><<<grid, 256, 0, stream>>>(w, d_ah, d_asc, M, N, K, relu_scale, y);
    }
    return true;
#else
    (void)x; (void)w; (void)y; (void)M; (void)N; (void)K; (void)relu_scale; (void)scratch; (void)stream;
    return false;
#endif
}

}  // namespace strata::nemochonk::hip_q6_wmma
