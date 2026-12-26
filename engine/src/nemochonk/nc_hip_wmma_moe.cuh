// engine/src/nemochonk/nc_hip_wmma_moe.cuh
// RedStrata Phase 5: RDNA3 (gfx1101, Wave32) Bucketed Grouped WMMA MoE Kernels
//   - MXFP4: Native Wave32 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
//   - QTIP 3.0bit: On-the-fly Trellis decode -> Native Wave32 BF16 WMMA (__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32)
//   - Host-built bucketed worklists (NT_M in {1, 2, 4} = 16/32/64 pairs/CTA) -> zero GPU histogram & zero D2H sync
//   - Deterministic token-ordered CSR scatter-add (--stable bit-reproducible, zero atomicAdd)
#pragma once

#include "nc_mxfp4_tc_sm86.cuh"
#include "nc_qtip_sm86.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::nemochonk::hip_wmma {

using B = __nv_bfloat16;

inline bool wmma_enabled() noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    static const int flag = []() {
        const char* env = std::getenv("STRATA_HIP_WMMA");
        if (env && env[0] == '0') return 0;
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

inline bool wmma_nt8_enabled() noexcept {
    static const bool flag = []() {
        const char* env = std::getenv("STRATA_HIP_WMMA_NT8");
        return !(env && env[0] == '0');
    }();
    return flag;
}

// ============================================================================
// Device Wave32 WMMA primitives (RDNA3 gfx11xx)
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#define NC_HIP_HAVE_GFX11_WMMA 1
typedef int32_t wmma_i4 __attribute__((ext_vector_type(4)));
typedef int32_t wmma_i8 __attribute__((ext_vector_type(8)));
typedef short   wmma_bf16_16 __attribute__((ext_vector_type(16)));
typedef float   wmma_f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_i8 gfx11_wmma_i8(const wmma_i4& a, const wmma_i4& b, const wmma_i8& c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

__device__ __forceinline__ wmma_f8 gfx11_wmma_bf16(const wmma_bf16_16& a, const wmma_bf16_16& b, const wmma_f8& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

// Branchless 4-nibble MXFP4 -> 4x signed int8 (2*E2M1: {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}).
// Handles -0 (0x8) -> 0 with zero inter-byte carry!
__device__ __forceinline__ int32_t mx4_i8_hip(uint32_t u16) {
    const uint32_t sel = u16 & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    const uint32_t s = u16 & 0x8888u;
    const uint32_t smask = (((s & 0x0008u) >> 3) | ((s & 0x0080u) << 1) |
                            ((s & 0x0800u) << 5) | ((s & 0x8000u) << 9)) * 0xFFu;
    return (int32_t)((pos & ~smask) | (neg & smask));
}

__device__ __forceinline__ wmma_i4 load_mx_ifrag(const uint8_t* wb, int cols, int row, int k_off) {
    const uint2 w = *reinterpret_cast<const uint2*>(wb + (size_t)row * (cols >> 1) + (k_off >> 1));
    return wmma_i4{mx4_i8_hip(w.x & 0xFFFFu), mx4_i8_hip(w.x >> 16),
                   mx4_i8_hip(w.y & 0xFFFFu), mx4_i8_hip(w.y >> 16)};
}

__device__ __forceinline__ int swz_i8_u32_off(int row, int byte_col) {
    const int c16 = byte_col >> 4;
    return ((c16 ^ (row & 7)) << 4) | (byte_col & 12);
}

__device__ __forceinline__ wmma_i4 load_a_i8_swz(const int8_t* xs, int row_stride, int row, int k_off) {
    const int c16 = k_off >> 4;
    return *reinterpret_cast<const wmma_i4*>(xs + row * row_stride + ((c16 ^ (row & 7)) << 4));
}

// BF16 activation tile in LDS: row_bytes = 512 (KT=256) or 256 (KT=128).
// lk is a multiple of 16 BF16 (32 bytes = 2 uint4 chunks).
__device__ __forceinline__ wmma_bf16_16 load_a_bf16_swz(const uint8_t* xs_bytes, int row, int lk, int row_bytes = 512) {
    const int c16 = lk >> 3;
    const uint4 v0 = *reinterpret_cast<const uint4*>(xs_bytes + row * row_bytes + ((c16 ^ (row & 7)) << 4));
    const uint4 v1 = *reinterpret_cast<const uint4*>(xs_bytes + row * row_bytes + (((c16 + 1) ^ (row & 7)) << 4));
    uint32_t raw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    wmma_bf16_16 out;
    __builtin_memcpy(&out, raw, 32);
    return out;
}

__device__ __forceinline__ void quant128_w32(const float v[4], float& sc, uint32_t& packed4) {
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    sc = am * (1.0f / 127.0f);
    const float inv = (am > 1e-30f) ? (127.0f / am) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
    packed4 = ((uint32_t)(uint8_t)(int8_t)q0)       |
              ((uint32_t)(uint8_t)(int8_t)q1 << 8)  |
              ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
              ((uint32_t)(uint8_t)(int8_t)q3 << 24);
}
#endif

// ============================================================================
// 1. MXFP4 Bucketed Grouped INT8 WMMA Kernels (W1, act_q8, W2)
// ============================================================================
// Work item arrays are packed per bucket:
//   wl_slot[it] = physical slot index in pool.data (0..slots-1)
//   wl_s[it]    = starting pair index in batch (0..np-1)
//   wl_c[it]    = number of pairs in this work item (1..16*NT_M)
//   batch_tok[p]= token index in [0, M_tok)
//   batch_wt[p] = router weight for pair p
template <int NT_M>
static __global__ void __launch_bounds__(256) k_mxfp4_w1_i8w(
    sm86::mx::Pool pool,
    const int* __restrict__ wl_slot,
    const int* __restrict__ wl_s,
    const int* __restrict__ wl_c,
    const int* __restrict__ batch_tok,
    const B* __restrict__ x_latent,
    B* __restrict__ inter_out,
    int I, float clamp) {
#if defined(NC_HIP_HAVE_GFX11_WMMA)
    constexpr int COLS = 768, GM = 16 * NT_M;
    const int it = blockIdx.y;
    const int slot = wl_slot[it];
    const int s0 = wl_s[it];
    const int cnt = wl_c[it];

    alignas(16) __shared__ int8_t xs[GM * COLS];
    __shared__ float xsc[GM * (COLS / 128)];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = lane & 15;
    const int hh = lane >> 4;

    // 6 warps quantize 6 x 128 latent chunks for all GM rows into XOR-swizzled int8 LDS
    if (warp < COLS / 128) {
        const int col0 = warp * 128 + lane * 4;
        #pragma unroll 1
        for (int q = 0; q < GM; ++q) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            float sc = 0.f;
            uint32_t wh = 0u;
            if (q < cnt) {
                const int tok = batch_tok[s0 + q];
                const B* xr = x_latent + (size_t)tok * COLS + col0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = float(xr[i]);
                quant128_w32(v, sc, wh);
            }
            *reinterpret_cast<uint32_t*>(xs + q * COLS + swz_i8_u32_off(q, col0)) = wh;
            if (lane == 0) xsc[q * 6 + warp] = sc;
        }
    }
    __syncthreads();

    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;
    const uint8_t* base = pool.data + (size_t)slot * pool.stride;
    const uint8_t* wb = base;
    const uint8_t* sb = base + pool.s1;

    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    #pragma unroll 1
    for (int k32 = 0; k32 < COLS; k32 += 32) {
        const uint32_t e = sb[(size_t)row * (COLS >> 5) + (k32 >> 5)];
        const float wsc = (e == 0u || e == 255u) ? 0.f : 0.5f * __uint_as_float(e << 23);
        wmma_i8 itile[NT_M];
        #pragma unroll
        for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll 2
        for (int t = 0; t < 2; ++t) {
            const int k_off = k32 + 16 * t;
            const wmma_i4 b = load_mx_ifrag(wb, COLS, row, k_off);
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) {
                const wmma_i4 a = load_a_i8_swz(xs, COLS, mi * 16 + n, k_off);
                itile[mi] = gfx11_wmma_i8(a, b, itile[mi]);
            }
        }
        const int ch = k32 >> 7;
        #pragma unroll
        for (int mi = 0; mi < NT_M; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q = mi * 16 + 2 * i + hh;
                facc[mi][i] = fmaf((float)itile[mi][i], wsc * xsc[q * 6 + ch], facc[mi][i]);
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + 2 * i + hh;
            if (m < cnt) {
                inter_out[(size_t)(s0 + m) * I + row] = sm86::mx::act(facc[mi][i], clamp);
            }
        }
    }
#else
    (void)pool; (void)wl_slot; (void)wl_s; (void)wl_c; (void)batch_tok;
    (void)x_latent; (void)inter_out; (void)I; (void)clamp;
#endif
}

// Quantize BF16 intermediate [np, I] -> symmetric int8 [np, I] + float scale [np, I/128]
// Grid: (I / 1024, np), Block: 256 (8 warps x 128 elements). Zero LDS.
static __global__ void __launch_bounds__(256) k_mxfp4_inter_q8(
    const B* __restrict__ inter,
    int8_t* __restrict__ aq,
    float* __restrict__ asc,
    int I) {
#if defined(NC_HIP_HAVE_GFX11_WMMA)
    const int p = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ch = blockIdx.x * 8 + warp;
    const int n_ch = I >> 7;
    if (ch >= n_ch) return;
    const B* src = inter + (size_t)p * I + ch * 128 + lane * 4;
    float v[4] = {float(src[0]), float(src[1]), float(src[2]), float(src[3])};
    float sc = 0.f;
    uint32_t wh = 0u;
    quant128_w32(v, sc, wh);
    *reinterpret_cast<uint32_t*>(aq + (size_t)p * I + ch * 128 + lane * 4) = wh;
    if (lane == 0) asc[(size_t)p * n_ch + ch] = sc;
#else
    (void)inter; (void)aq; (void)asc; (void)I;
#endif
}

template <int NT_M>
static __global__ void __launch_bounds__(256) k_mxfp4_w2_i8w(
    sm86::mx::Pool pool,
    const int* __restrict__ wl_slot,
    const int* __restrict__ wl_s,
    const int* __restrict__ wl_c,
    const float* __restrict__ batch_wt,
    const int8_t* __restrict__ aq,
    const float* __restrict__ asc,
    float* __restrict__ partial_out,
    int I) {
#if defined(NC_HIP_HAVE_GFX11_WMMA)
    constexpr int ROWS = 768, KT = 512, GM = 16 * NT_M;
    const int it = blockIdx.y;
    const int slot = wl_slot[it];
    const int s0 = wl_s[it];
    const int cnt = wl_c[it];

    alignas(16) __shared__ int8_t xs[GM * KT];
    __shared__ float xsc[GM * (KT / 128)];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = lane & 15;
    const int hh = lane >> 4;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;

    const uint8_t* base = pool.data + (size_t)slot * pool.stride;
    const uint8_t* wb = base + pool.w2;
    const uint8_t* sb = base + pool.s2;
    const int n_ch = I >> 7;

    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    #pragma unroll 1
    for (int kt = 0; kt < I / KT; ++kt) {
        __syncthreads();
        for (int idx = tid; idx < GM * (KT / 16); idx += 256) {
            const int q = idx >> 5;
            const int c16 = idx & 31;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (q < cnt) {
                v = *reinterpret_cast<const uint4*>(aq + (size_t)(s0 + q) * I + kt * KT + c16 * 16);
            }
            *reinterpret_cast<uint4*>(xs + q * KT + ((c16 ^ (q & 7)) << 4)) = v;
        }
        for (int idx = tid; idx < GM * 4; idx += 256) {
            const int q = idx >> 2;
            const int c4 = idx & 3;
            xsc[q * 4 + c4] = (q < cnt) ? asc[(size_t)(s0 + q) * n_ch + kt * 4 + c4] : 0.f;
        }
        __syncthreads();

        #pragma unroll 1
        for (int lk32 = 0; lk32 < KT; lk32 += 32) {
            const int gk32 = kt * KT + lk32;
            const uint32_t e = sb[(size_t)row * (I >> 5) + (gk32 >> 5)];
            const float wsc = (e == 0u || e == 255u) ? 0.f : 0.5f * __uint_as_float(e << 23);
            wmma_i8 itile[NT_M];
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};

            #pragma unroll 2
            for (int t = 0; t < 2; ++t) {
                const wmma_i4 b = load_mx_ifrag(wb, I, row, gk32 + 16 * t);
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) {
                    const wmma_i4 a = load_a_i8_swz(xs, KT, mi * 16 + n, lk32 + 16 * t);
                    itile[mi] = gfx11_wmma_i8(a, b, itile[mi]);
                }
            }
            const int c4 = lk32 >> 7;
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int q = mi * 16 + 2 * i + hh;
                    facc[mi][i] = fmaf((float)itile[mi][i], wsc * xsc[q * 4 + c4], facc[mi][i]);
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + 2 * i + hh;
            if (m < cnt) {
                partial_out[(size_t)(s0 + m) * ROWS + row] = facc[mi][i] * batch_wt[s0 + m];
            }
        }
    }
#else
    (void)pool; (void)wl_slot; (void)wl_s; (void)wl_c; (void)batch_wt;
    (void)aq; (void)asc; (void)partial_out; (void)I;
#endif
}

// ============================================================================
// 2. QTIP 3.0bit Bucketed Grouped BF16 WMMA Kernels (W1 & W2)
//    On-the-fly trellis decode -> direct Wave32 BF16 WMMA (16..64x fewer decodes!)
//    KT = 256 BF16 (512 bytes/row): NT_M=1 -> 8 KiB, NT_M=2 -> 16 KiB, NT_M=4 -> 32 KiB LDS.
// ============================================================================
template <bool Down, int NT_M, int CodebookId, int L_bits>
static __global__ void __launch_bounds__(256) k_qtip_bf16w(
    sm86::qtip::QtipPool pool,
    const int* __restrict__ wl_slot,
    const int* __restrict__ wl_s,
    const int* __restrict__ wl_c,
    const int* __restrict__ batch_tok,
    const float* __restrict__ batch_wt,
    const B* __restrict__ x_rot,
    B* __restrict__ inter_out,
    float* __restrict__ partial_out,
    int I, float clamp) {
#if defined(NC_HIP_HAVE_GFX11_WMMA)
    constexpr int GM = 16 * NT_M;
    constexpr int N_HALVES = (NT_M >= 8) ? 2 : 1;
    constexpr int KT_TILE = 256 / N_HALVES;
    constexpr int ROW_BYTES = KT_TILE * 2;
    constexpr int U4_PER_ROW = ROW_BYTES / 16;
    constexpr int SEGS_PER_HALF = 8 / N_HALVES;
    constexpr int shift_e = L_bits - 3;
    constexpr uint32_t mask = (1u << L_bits) - 1u;

    __shared__ uint16_t s_lut[256];
    alignas(16) __shared__ uint8_t xs_bytes[GM * ROW_BYTES]; // <= 32 KiB LDS for NT_M=1,2,4,8

    const int tid = threadIdx.x;
    if constexpr (CodebookId == 3 || CodebookId == 4) {
        s_lut[tid] = pool.d_lut_bf16[tid];
    }

    const int it = blockIdx.y;
    const int slot = wl_slot[it];
    const int s0 = wl_s[it];
    const int cnt = wl_c[it];
    const int K = Down ? I : 768;
    const int n_blocks_256 = K >> 8;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = lane & 15;
    const int hh = lane >> 4;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;

    const uint8_t* base = pool.data + (size_t)slot * pool.stride;
    const uint32_t* W_row = reinterpret_cast<const uint32_t*>(base + (Down ? pool.off_w2 : 0))
                          + (size_t)row * (size_t)(n_blocks_256 * 24);
    const __half* sv_ptr = reinterpret_cast<const __half*>(base + (Down ? pool.off_w2_sv : pool.off_w1_sv));
    const float sv = __half2float(sv_ptr[row]);

    wmma_f8 facc[NT_M];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi) facc[mi] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (int kt = 0; kt < n_blocks_256; ++kt) {
        const uint32_t* bp = W_row + kt * 24;
        uint32_t state = 0u;
        #pragma unroll
        for (int half = 0; half < N_HALVES; ++half) {
            __syncthreads();
            const int k_base = kt * 256 + half * KT_TILE;
            for (int idx = tid; idx < GM * U4_PER_ROW; idx += 256) {
                const int q = idx / U4_PER_ROW;
                const int c16 = idx & (U4_PER_ROW - 1);
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (q < cnt) {
                    const int src_row = Down ? (s0 + q) : batch_tok[s0 + q];
                    v = *reinterpret_cast<const uint4*>(x_rot + (size_t)src_row * K + k_base + c16 * 8);
                }
                *reinterpret_cast<uint4*>(xs_bytes + q * ROW_BYTES + ((c16 ^ (q & 7)) << 4)) = v;
            }
            __syncthreads();

            const int seg_beg = half * SEGS_PER_HALF;
            const int seg_end = seg_beg + SEGS_PER_HALF;
            #pragma unroll 1
            for (int seg = seg_beg; seg < seg_end; ++seg) {
                const uint32_t w0 = bp[seg * 3 + 0];
                const uint32_t w1 = bp[seg * 3 + 1];
                const uint32_t w2 = bp[seg * 3 + 2];
                const uint64_t bits_lo = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
                const uint64_t bits_hi = (static_cast<uint64_t>(w1) >> 16) | (static_cast<uint64_t>(w2) << 16);

                #pragma unroll 2
                for (int h = 0; h < 2; ++h) {
                    uint64_t cur = (h == 0) ? bits_lo : bits_hi;
                    uint32_t bw[8];
                    #pragma unroll
                    for (int pi = 0; pi < 8; ++pi) {
                        const uint32_t e0 = static_cast<uint32_t>(cur) & 7u;
                        const uint32_t s0_st = (state | (e0 << shift_e)) & mask;
                        state = s0_st >> 3;
                        const uint32_t e1 = static_cast<uint32_t>(cur >> 3) & 7u;
                        const uint32_t s1_st = (state | (e1 << shift_e)) & mask;
                        state = s1_st >> 3;
                        cur >>= 6;
                        bw[pi] = sm86::qtip::decode_pair_bf16x2<CodebookId>(s0_st, s1_st, s_lut);
                    }
                    wmma_bf16_16 b_frag;
                    __builtin_memcpy(&b_frag, bw, 32);
                    const int lk = (seg - seg_beg) * 32 + h * 16;
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const wmma_bf16_16 a_frag = load_a_bf16_swz(xs_bytes, mi * 16 + n, lk, ROW_BYTES);
                        facc[mi] = gfx11_wmma_bf16(a_frag, b_frag, facc[mi]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + 2 * i + hh;
            if (m < cnt) {
                const float val = facc[mi][i] * sv;
                if constexpr (Down) {
                    partial_out[(size_t)(s0 + m) * 768 + row] = val * batch_wt[s0 + m];
                } else {
                    inter_out[(size_t)(s0 + m) * I + row] = sm86::mx::act(val, clamp);
                }
            }
        }
    }
#else
    (void)pool; (void)wl_slot; (void)wl_s; (void)wl_c; (void)batch_tok;
    (void)batch_wt; (void)x_rot; (void)inter_out; (void)partial_out; (void)I; (void)clamp;
#endif
}

// QTIP v2 per-slot Bucketed Grouped BF16 WMMA Kernel (supports mixed K=2/3 & HYB_Q8/HYB_Q4 in one launch!)
template <bool Down, int NT_M, int L_bits>
static __global__ void __launch_bounds__(256) k_qtip_v2_bf16w(
    sm86::qtip::QtipPool pool,
    const int* __restrict__ wl_slot,
    const int* __restrict__ wl_s,
    const int* __restrict__ wl_c,
    const int* __restrict__ batch_tok,
    const float* __restrict__ batch_wt,
    const B* __restrict__ x_rot,
    B* __restrict__ inter_out,
    float* __restrict__ partial_out,
    int I, float clamp) {
#if defined(NC_HIP_HAVE_GFX11_WMMA)
    constexpr int GM = 16 * NT_M;
    constexpr int N_HALVES = (NT_M >= 8) ? 2 : 1;
    constexpr int KT_TILE = 256 / N_HALVES;
    constexpr int ROW_BYTES = KT_TILE * 2;
    constexpr int U4_PER_ROW = ROW_BYTES / 16;
    constexpr int SEGS_PER_HALF = 8 / N_HALVES;
    constexpr uint32_t mask = (1u << L_bits) - 1u;

    __shared__ uint16_t s_lut[256];
    alignas(16) __shared__ uint8_t xs_bytes[GM * ROW_BYTES];

    const int tid = threadIdx.x;
    const int it = blockIdx.y;
    const int slot = wl_slot[it];
    const int s0 = wl_s[it];
    const int cnt = wl_c[it];

    const QtipSlotDesc sd = pool.d_slots[slot];
    const int k_bits = Down ? (int)sd.k_w2 : (int)sd.k_w1;
    const uint32_t q4_shift = (sd.cb == 5) ? 4u : 0u;
    if (sd.cb == 5) {
        if (tid < 16) s_lut[tid] = pool.d_lut_q4_bf16[tid];
    } else {
        s_lut[tid] = pool.d_lut_bf16[tid];
    }

    const int K = Down ? I : 768;
    const int n_blocks_256 = K >> 8;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = lane & 15;
    const int hh = lane >> 4;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;

    const uint8_t* base = pool.data + (static_cast<size_t>(sd.off_256) << 8);
    const size_t w1_bytes = (size_t)I * ((size_t)768 * sd.k_w1 / 8u);
    const size_t off_w1_sv = w1_bytes;
    const size_t off_w2    = off_w1_sv + (size_t)I * 2u;
    const size_t off_w2_sv = off_w2 + 768u * ((size_t)I * sd.k_w2 / 8u);

    const int words_per_blk = (k_bits == 2) ? 16 : 24;
    const uint32_t* W_row = reinterpret_cast<const uint32_t*>(base + (Down ? off_w2 : 0))
                          + (size_t)row * (size_t)(n_blocks_256 * words_per_blk);
    const __half* sv_ptr = reinterpret_cast<const __half*>(base + (Down ? off_w2_sv : off_w1_sv));
    const float sv = __half2float(sv_ptr[row]);

    wmma_f8 facc[NT_M];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi) facc[mi] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (int kt = 0; kt < n_blocks_256; ++kt) {
        const uint32_t* bp = W_row + kt * words_per_blk;
        uint32_t state = 0u;
        #pragma unroll
        for (int half = 0; half < N_HALVES; ++half) {
            __syncthreads();
            const int k_base = kt * 256 + half * KT_TILE;
            for (int idx = tid; idx < GM * U4_PER_ROW; idx += 256) {
                const int q = idx / U4_PER_ROW;
                const int c16 = idx & (U4_PER_ROW - 1);
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (q < cnt) {
                    const int src_row = Down ? (s0 + q) : batch_tok[s0 + q];
                    v = *reinterpret_cast<const uint4*>(x_rot + (size_t)src_row * K + k_base + c16 * 8);
                }
                *reinterpret_cast<uint4*>(xs_bytes + q * ROW_BYTES + ((c16 ^ (q & 7)) << 4)) = v;
            }
            __syncthreads();

            const int seg_beg = half * SEGS_PER_HALF;
            const int seg_end = seg_beg + SEGS_PER_HALF;
            if (k_bits == 2) {
                constexpr int shift_e2 = L_bits - 2;
                #pragma unroll 1
                for (int seg = seg_beg; seg < seg_end; ++seg) {
                    const uint32_t w0 = bp[seg * 2 + 0];
                    const uint32_t w1 = bp[seg * 2 + 1];
                    #pragma unroll 2
                    for (int h = 0; h < 2; ++h) {
                        uint32_t cur = (h == 0) ? w0 : w1;
                        uint32_t bw[8];
                        #pragma unroll
                        for (int pi = 0; pi < 8; ++pi) {
                            const uint32_t e0 = cur & 3u;
                            const uint32_t s0_st = (state | (e0 << shift_e2)) & mask;
                            state = s0_st >> 2;
                            const uint32_t e1 = (cur >> 2) & 3u;
                            const uint32_t s1_st = (state | (e1 << shift_e2)) & mask;
                            state = s1_st >> 2;
                            cur >>= 4;
                            const uint32_t i0 = sm86::qtip::qtip_hash_top8_u24(s0_st) >> q4_shift;
                            const uint32_t i1 = sm86::qtip::qtip_hash_top8_u24(s1_st) >> q4_shift;
                            bw[pi] = static_cast<uint32_t>(s_lut[i0]) | (static_cast<uint32_t>(s_lut[i1]) << 16);
                        }
                        wmma_bf16_16 b_frag;
                        __builtin_memcpy(&b_frag, bw, 32);
                        const int lk = (seg - seg_beg) * 32 + h * 16;
                        #pragma unroll
                        for (int mi = 0; mi < NT_M; ++mi) {
                            const wmma_bf16_16 a_frag = load_a_bf16_swz(xs_bytes, mi * 16 + n, lk, ROW_BYTES);
                            facc[mi] = gfx11_wmma_bf16(a_frag, b_frag, facc[mi]);
                        }
                    }
                }
            } else {
                constexpr int shift_e3 = L_bits - 3;
                #pragma unroll 1
                for (int seg = seg_beg; seg < seg_end; ++seg) {
                    const uint32_t w0 = bp[seg * 3 + 0];
                    const uint32_t w1 = bp[seg * 3 + 1];
                    const uint32_t w2 = bp[seg * 3 + 2];
                    const uint64_t bits_lo = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
                    const uint64_t bits_hi = (static_cast<uint64_t>(w1) >> 16) | (static_cast<uint64_t>(w2) << 16);
                    #pragma unroll 2
                    for (int h = 0; h < 2; ++h) {
                        uint64_t cur = (h == 0) ? bits_lo : bits_hi;
                        uint32_t bw[8];
                        #pragma unroll
                        for (int pi = 0; pi < 8; ++pi) {
                            const uint32_t e0 = static_cast<uint32_t>(cur) & 7u;
                            const uint32_t s0_st = (state | (e0 << shift_e3)) & mask;
                            state = s0_st >> 3;
                            const uint32_t e1 = static_cast<uint32_t>(cur >> 3) & 7u;
                            const uint32_t s1_st = (state | (e1 << shift_e3)) & mask;
                            state = s1_st >> 3;
                            cur >>= 6;
                            const uint32_t i0 = sm86::qtip::qtip_hash_top8_u24(s0_st) >> q4_shift;
                            const uint32_t i1 = sm86::qtip::qtip_hash_top8_u24(s1_st) >> q4_shift;
                            bw[pi] = static_cast<uint32_t>(s_lut[i0]) | (static_cast<uint32_t>(s_lut[i1]) << 16);
                        }
                        wmma_bf16_16 b_frag;
                        __builtin_memcpy(&b_frag, bw, 32);
                        const int lk = (seg - seg_beg) * 32 + h * 16;
                        #pragma unroll
                        for (int mi = 0; mi < NT_M; ++mi) {
                            const wmma_bf16_16 a_frag = load_a_bf16_swz(xs_bytes, mi * 16 + n, lk, ROW_BYTES);
                            facc[mi] = gfx11_wmma_bf16(a_frag, b_frag, facc[mi]);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + 2 * i + hh;
            if (m < cnt) {
                const float val = facc[mi][i] * sv;
                if constexpr (Down) {
                    partial_out[(size_t)(s0 + m) * 768 + row] = val * batch_wt[s0 + m];
                } else {
                    inter_out[(size_t)(s0 + m) * I + row] = sm86::mx::act(val, clamp);
                }
            }
        }
    }
#else
    (void)pool; (void)wl_slot; (void)wl_s; (void)wl_c; (void)batch_tok;
    (void)batch_wt; (void)x_rot; (void)inter_out; (void)partial_out; (void)I; (void)clamp;
#endif
}

// ============================================================================
// 3. Deterministic CSR Token Scatter-Add (zero atomicAdd, bit-reproducible!)
//    Grid: (768 / 128 = 6, n_active_toks), Block: 128
// ============================================================================
static __global__ void k_csr_scatter_add(
    const float* __restrict__ partial,
    const int* __restrict__ active_toks,
    const int* __restrict__ tok_off,
    const int* __restrict__ tok_pairs,
    float* __restrict__ accum,
    int n_active_toks) {
    const int tidx = blockIdx.y;
    if (tidx >= n_active_toks) return;
    const int col = blockIdx.x * 128 + threadIdx.x;
    const int tok = active_toks[tidx];
    const int beg = tok_off[tidx];
    const int end = tok_off[tidx + 1];
    float s = accum[(size_t)tok * 768 + col];
    for (int p = beg; p < end; ++p) {
        s += partial[(size_t)tok_pairs[p] * 768 + col];
    }
    accum[(size_t)tok * 768 + col] = s;
}

// ============================================================================
// 4. Host Worklist Builder + Device Staging Buffer (Zero-VRAM-Overhead Slice)
// ============================================================================
struct BatchWorklist {
    int np = 0;
    int n0 = 0, n1 = 0, n2 = 0, n3 = 0; // bucket counts for NT_M = 1, 2, 4, 8
    int n_active_toks = 0;
    std::vector<int>   wl_slot[4];
    std::vector<int>   wl_s[4];
    std::vector<int>   wl_c[4];
    std::vector<int>   batch_tok;    // [np]
    std::vector<float> batch_wt;     // [np]
    std::vector<int>   active_toks;  // [n_active_toks]
    std::vector<int>   tok_off;      // [n_active_toks + 1]
    std::vector<int>   tok_pairs;    // [np] (ordered by router k per token!)

    void clear() {
        np = n0 = n1 = n2 = n3 = n_active_toks = 0;
        for (int b = 0; b < 4; ++b) { wl_slot[b].clear(); wl_s[b].clear(); wl_c[b].clear(); }
        batch_tok.clear(); batch_wt.clear();
        active_toks.clear(); tok_off.clear(); tok_pairs.clear();
    }
};

// Reusable host/device staging for zero-alloc worklist upload
struct DeviceWorkBuf {
    // Non-owning device pointers carved from existing scratch (d_fp8_deq / d_moe_inter / d_partial)
    B*       d_inter = nullptr;       // [max_pairs * I] BF16
    float*   d_partial = nullptr;     // [max_pairs * 768] FP32
    int8_t*  d_aq_i8 = nullptr;       // [max_pairs * I] INT8 (MXFP4 only)
    float*   d_asc_f32 = nullptr;     // [max_pairs * (I/128)] FP32 (MXFP4 only)
    int*     d_meta = nullptr;        // packed int32 worklist arrays
    size_t   d_meta_ints = 0;
    int*     h_meta_pinned = nullptr; // pinned host staging (optional; falls back to sync upload if null)
    int      max_pairs = 0;

    static constexpr size_t meta_ints_needed(int max_p, int max_toks) noexcept {
        // 3 buckets x 3 arrays x (max_p) worst-case + batch_tok(max_p) + batch_wt(max_p)
        // + active_toks(max_toks) + tok_off(max_toks+1) + tok_pairs(max_p)
        // Practical max work items across all 3 buckets <= max_p + 512
        return (size_t)max_p * 6 + (size_t)max_toks * 2 + 2048;
    }
};

// Build a deterministic BatchWorklist for a list of (expert_id, physical_slot) pairs from pre-grouped buckets.
// `exp_pairs[e]` holds (tok, router_k, weight) sorted in ascending (tok, router_k) order!
struct PairRef {
    int tok;
    int k;
    float wt;
};

inline void build_batch_worklist(
    const std::vector<std::pair<int, int>>& exp_and_slot, // (expert_id, pool_slot)
    const std::vector<std::vector<PairRef>>& exp_pairs,
    int n_tokens,
    BatchWorklist& out,
    std::vector<int>& tok_stamp,
    std::vector<int>& tok_to_aidx,
    std::vector<std::vector<std::pair<int, int>>>& tok_k_pair, // (k, batch_pair_idx)
    int& stamp_gen,
    bool allow_nt8 = false) {

    out.clear();
    if (++stamp_gen <= 0) {
        std::fill(tok_stamp.begin(), tok_stamp.end(), 0);
        stamp_gen = 1;
    }
    if ((int)tok_stamp.size() < n_tokens) {
        tok_stamp.assign((size_t)n_tokens, 0);
        tok_to_aidx.resize((size_t)n_tokens);
    }

    int cur_p = 0;
    for (const auto& es : exp_and_slot) {
        const int e = es.first;
        const int slot = es.second;
        const auto& vec = exp_pairs[(size_t)e];
        const int c = (int)vec.size();
        if (c <= 0) continue;

        int off = cur_p;
        int rem = c;
        if (allow_nt8) {
            while (rem > 64) {
                const int take = std::min(128, rem);
                out.wl_slot[3].push_back(slot);
                out.wl_s[3].push_back(off);
                out.wl_c[3].push_back(take);
                off += take;
                rem -= take;
            }
        }
        while (rem > 32) {
            const int take = std::min(64, rem);
            out.wl_slot[2].push_back(slot);
            out.wl_s[2].push_back(off);
            out.wl_c[2].push_back(take);
            off += take;
            rem -= take;
        }
        if (rem > 16) {
            out.wl_slot[1].push_back(slot);
            out.wl_s[1].push_back(off);
            out.wl_c[1].push_back(rem);
        } else if (rem > 0) {
            out.wl_slot[0].push_back(slot);
            out.wl_s[0].push_back(off);
            out.wl_c[0].push_back(rem);
        }

        for (int i = 0; i < c; ++i) {
            const auto& pr = vec[(size_t)i];
            const int bp = cur_p++;
            out.batch_tok.push_back(pr.tok);
            out.batch_wt.push_back(pr.wt);
            if (tok_stamp[(size_t)pr.tok] != stamp_gen) {
                tok_stamp[(size_t)pr.tok] = stamp_gen;
                int ai = (int)out.active_toks.size();
                tok_to_aidx[(size_t)pr.tok] = ai;
                out.active_toks.push_back(pr.tok);
                if ((int)tok_k_pair.size() <= ai) tok_k_pair.resize((size_t)(ai + 1));
                tok_k_pair[(size_t)ai].clear();
            }
            tok_k_pair[(size_t)tok_to_aidx[(size_t)pr.tok]].push_back({pr.k, bp});
        }
    }

    out.np = cur_p;
    out.n0 = (int)out.wl_slot[0].size();
    out.n1 = (int)out.wl_slot[1].size();
    out.n2 = (int)out.wl_slot[2].size();
    out.n3 = (int)out.wl_slot[3].size();
    out.n_active_toks = (int)out.active_toks.size();
    if (out.np == 0) return;

    out.tok_off.reserve((size_t)(out.n_active_toks + 1));
    out.tok_pairs.reserve((size_t)out.np);
    int csr = 0;
    for (int ai = 0; ai < out.n_active_toks; ++ai) {
        out.tok_off.push_back(csr);
        auto& kp = tok_k_pair[(size_t)ai];
        if (kp.size() > 1) {
            std::sort(kp.begin(), kp.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        for (const auto& kv : kp) {
            out.tok_pairs.push_back(kv.second);
            ++csr;
        }
    }
    out.tok_off.push_back(csr);
}

// Pack and upload worklist into DeviceWorkBuf::d_meta and return device pointers
struct UploadedWork {
    const int* wl_slot[4] = {};
    const int* wl_s[4] = {};
    const int* wl_c[4] = {};
    const int* batch_tok = nullptr;
    const float* batch_wt = nullptr;
    const int* active_toks = nullptr;
    const int* tok_off = nullptr;
    const int* tok_pairs = nullptr;
};

inline bool upload_worklist(const BatchWorklist& wl, DeviceWorkBuf& db, cudaStream_t stream, UploadedWork& uw) {
    if (wl.np <= 0) return true;
    const size_t total_ints =
        (size_t)(wl.n0 + wl.n1 + wl.n2 + wl.n3) * 3 +
        (size_t)wl.np * 3 +
        (size_t)wl.n_active_toks * 2 + 1;
    if (total_ints > db.d_meta_ints) return false;

    std::vector<int> stack_tmp;
    int* dst = db.h_meta_pinned;
    if (!dst) {
        stack_tmp.resize(total_ints);
        dst = stack_tmp.data();
    }
    size_t off = 0;
    auto push_ints = [&](const std::vector<int>& v) -> const int* {
        const int* dev_p = db.d_meta + off;
        if (!v.empty()) {
            std::memcpy(dst + off, v.data(), v.size() * sizeof(int));
            off += v.size();
        }
        return dev_p;
    };
    auto push_floats = [&](const std::vector<float>& v) -> const float* {
        const float* dev_p = reinterpret_cast<const float*>(db.d_meta + off);
        if (!v.empty()) {
            std::memcpy(dst + off, v.data(), v.size() * sizeof(float));
            off += v.size();
        }
        return dev_p;
    };

    for (int b = 0; b < 4; ++b) {
        uw.wl_slot[b] = push_ints(wl.wl_slot[b]);
        uw.wl_s[b]    = push_ints(wl.wl_s[b]);
        uw.wl_c[b]    = push_ints(wl.wl_c[b]);
    }
    uw.batch_tok   = push_ints(wl.batch_tok);
    uw.batch_wt    = push_floats(wl.batch_wt);
    uw.active_toks = push_ints(wl.active_toks);
    uw.tok_off     = push_ints(wl.tok_off);
    uw.tok_pairs   = push_ints(wl.tok_pairs);

    if (db.h_meta_pinned) {
        (void)cudaMemcpyAsync(db.d_meta, dst, off * sizeof(int), cudaMemcpyHostToDevice, stream);
    } else {
        (void)cudaMemcpy(db.d_meta, dst, off * sizeof(int), cudaMemcpyHostToDevice);
    }
    return true;
}

// Execute one MXFP4 batch via Wave32 INT8 WMMA and deterministically scatter-add into d_accum [M_tok, 768]
inline bool launch_mxfp4_batch_wmma(
    const sm86::mx::Pool& pool,
    const B* d_latent_in,
    float* d_accum,
    const BatchWorklist& wl,
    DeviceWorkBuf& db,
    int I, float clamp,
    cudaStream_t stream) {
    if (wl.np <= 0) return true;
    if (wl.np > db.max_pairs || !db.d_inter || !db.d_partial || !db.d_aq_i8 || !db.d_asc_f32) return false;
    UploadedWork uw;
    if (!upload_worklist(wl, db, stream, uw)) return false;

    const int gx1 = I / 128;
    if (wl.n0 > 0) k_mxfp4_w1_i8w<1><<<dim3(gx1, wl.n0), 256, 0, stream>>>(pool, uw.wl_slot[0], uw.wl_s[0], uw.wl_c[0], uw.batch_tok, d_latent_in, db.d_inter, I, clamp);
    if (wl.n1 > 0) k_mxfp4_w1_i8w<2><<<dim3(gx1, wl.n1), 256, 0, stream>>>(pool, uw.wl_slot[1], uw.wl_s[1], uw.wl_c[1], uw.batch_tok, d_latent_in, db.d_inter, I, clamp);
    if (wl.n2 > 0) k_mxfp4_w1_i8w<4><<<dim3(gx1, wl.n2), 256, 0, stream>>>(pool, uw.wl_slot[2], uw.wl_s[2], uw.wl_c[2], uw.batch_tok, d_latent_in, db.d_inter, I, clamp);

    k_mxfp4_inter_q8<<<dim3((I + 1023) / 1024, wl.np), 256, 0, stream>>>(db.d_inter, db.d_aq_i8, db.d_asc_f32, I);

    const int gx2 = 768 / 128;
    if (wl.n0 > 0) k_mxfp4_w2_i8w<1><<<dim3(gx2, wl.n0), 256, 0, stream>>>(pool, uw.wl_slot[0], uw.wl_s[0], uw.wl_c[0], uw.batch_wt, db.d_aq_i8, db.d_asc_f32, db.d_partial, I);
    if (wl.n1 > 0) k_mxfp4_w2_i8w<2><<<dim3(gx2, wl.n1), 256, 0, stream>>>(pool, uw.wl_slot[1], uw.wl_s[1], uw.wl_c[1], uw.batch_wt, db.d_aq_i8, db.d_asc_f32, db.d_partial, I);
    if (wl.n2 > 0) k_mxfp4_w2_i8w<4><<<dim3(gx2, wl.n2), 256, 0, stream>>>(pool, uw.wl_slot[2], uw.wl_s[2], uw.wl_c[2], uw.batch_wt, db.d_aq_i8, db.d_asc_f32, db.d_partial, I);

    k_csr_scatter_add<<<dim3(6, wl.n_active_toks), 128, 0, stream>>>(
        db.d_partial, uw.active_toks, uw.tok_off, uw.tok_pairs, d_accum, wl.n_active_toks);
    return true;
}

template <int CodebookId, int L_bits>
inline bool launch_qtip3_batch_wmma_impl(
    const sm86::qtip::QtipPool& pool,
    const B* d_latent_rot,
    float* d_accum,
    const BatchWorklist& wl,
    DeviceWorkBuf& db,
    int I, float clamp,
    cudaStream_t stream) {
    if (wl.np <= 0) return true;
    if (wl.np > db.max_pairs || !db.d_inter || !db.d_partial) return false;
    UploadedWork uw;
    if (!upload_worklist(wl, db, stream, uw)) return false;

    const int gx1 = I / 128;
    if (wl.n0 > 0) k_qtip_bf16w<false, 1, CodebookId, L_bits><<<dim3(gx1, wl.n0), 256, 0, stream>>>(pool, uw.wl_slot[0], uw.wl_s[0], uw.wl_c[0], uw.batch_tok, uw.batch_wt, d_latent_rot, db.d_inter, db.d_partial, I, clamp);
    if (wl.n1 > 0) k_qtip_bf16w<false, 2, CodebookId, L_bits><<<dim3(gx1, wl.n1), 256, 0, stream>>>(pool, uw.wl_slot[1], uw.wl_s[1], uw.wl_c[1], uw.batch_tok, uw.batch_wt, d_latent_rot, db.d_inter, db.d_partial, I, clamp);
    if (wl.n2 > 0) k_qtip_bf16w<false, 4, CodebookId, L_bits><<<dim3(gx1, wl.n2), 256, 0, stream>>>(pool, uw.wl_slot[2], uw.wl_s[2], uw.wl_c[2], uw.batch_tok, uw.batch_wt, d_latent_rot, db.d_inter, db.d_partial, I, clamp);
    if (wl.n3 > 0) k_qtip_bf16w<false, 8, CodebookId, L_bits><<<dim3(gx1, wl.n3), 256, 0, stream>>>(pool, uw.wl_slot[3], uw.wl_s[3], uw.wl_c[3], uw.batch_tok, uw.batch_wt, d_latent_rot, db.d_inter, db.d_partial, I, clamp);

    // Rotate only the active batch pairs in-place (zero wasted skipped blocks!)
    sm86::qtip::k_had128_su_bf16<<<wl.np * (I / 128), 32, 0, stream>>>(db.d_inter, pool.d_su_w2, db.d_inter, I);

    const int gx2 = 768 / 128;
    if (wl.n0 > 0) k_qtip_bf16w<true, 1, CodebookId, L_bits><<<dim3(gx2, wl.n0), 256, 0, stream>>>(pool, uw.wl_slot[0], uw.wl_s[0], uw.wl_c[0], uw.batch_tok, uw.batch_wt, db.d_inter, db.d_inter, db.d_partial, I, clamp);
    if (wl.n1 > 0) k_qtip_bf16w<true, 2, CodebookId, L_bits><<<dim3(gx2, wl.n1), 256, 0, stream>>>(pool, uw.wl_slot[1], uw.wl_s[1], uw.wl_c[1], uw.batch_tok, uw.batch_wt, db.d_inter, db.d_inter, db.d_partial, I, clamp);
    if (wl.n2 > 0) k_qtip_bf16w<true, 4, CodebookId, L_bits><<<dim3(gx2, wl.n2), 256, 0, stream>>>(pool, uw.wl_slot[2], uw.wl_s[2], uw.wl_c[2], uw.batch_tok, uw.batch_wt, db.d_inter, db.d_inter, db.d_partial, I, clamp);
    if (wl.n3 > 0) k_qtip_bf16w<true, 8, CodebookId, L_bits><<<dim3(gx2, wl.n3), 256, 0, stream>>>(pool, uw.wl_slot[3], uw.wl_s[3], uw.wl_c[3], uw.batch_tok, uw.batch_wt, db.d_inter, db.d_inter, db.d_partial, I, clamp);

    k_csr_scatter_add<<<dim3(6, wl.n_active_toks), 128, 0, stream>>>(
        db.d_partial, uw.active_toks, uw.tok_off, uw.tok_pairs, d_accum, wl.n_active_toks);
    return true;
}

template <int L_bits>
inline bool launch_qtip_v2_batch_wmma_impl(
    const sm86::qtip::QtipPool& pool,
    const B* d_latent_rot,
    float* d_accum,
    const BatchWorklist& wl,
    DeviceWorkBuf& db,
    int I, float clamp,
    cudaStream_t stream) {
    if (wl.np <= 0) return true;
    if (wl.np > db.max_pairs || !db.d_inter || !db.d_partial) return false;
    UploadedWork uw;
    if (!upload_worklist(wl, db, stream, uw)) return false;

    const int gx1 = I / 128;
    if (wl.n0 > 0) k_qtip_v2_bf16w<false, 1, L_bits><<<dim3(gx1, wl.n0), 256, 0, stream>>>(pool, uw.wl_slot[0], uw.wl_s[0], uw.wl_c[0], uw.batch_tok, uw.batch_wt, d_latent_rot, db.d_inter, db.d_partial, I, clamp);
    if (wl.n1 > 0) k_qtip_v2_bf16w<false, 2, L_bits><<<dim3(gx1, wl.n1), 256, 0, stream>>>(pool, uw.wl_slot[1], uw.wl_s[1], uw.wl_c[1], uw.batch_tok, uw.batch_wt, d_latent_rot, db.d_inter, db.d_partial, I, clamp);
    if (wl.n2 > 0) k_qtip_v2_bf16w<false, 4, L_bits><<<dim3(gx1, wl.n2), 256, 0, stream>>>(pool, uw.wl_slot[2], uw.wl_s[2], uw.wl_c[2], uw.batch_tok, uw.batch_wt, d_latent_rot, db.d_inter, db.d_partial, I, clamp);
    if (wl.n3 > 0) k_qtip_v2_bf16w<false, 8, L_bits><<<dim3(gx1, wl.n3), 256, 0, stream>>>(pool, uw.wl_slot[3], uw.wl_s[3], uw.wl_c[3], uw.batch_tok, uw.batch_wt, d_latent_rot, db.d_inter, db.d_partial, I, clamp);

    sm86::qtip::k_had128_su_bf16<<<wl.np * (I / 128), 32, 0, stream>>>(db.d_inter, pool.d_su_w2, db.d_inter, I);

    const int gx2 = 768 / 128;
    if (wl.n0 > 0) k_qtip_v2_bf16w<true, 1, L_bits><<<dim3(gx2, wl.n0), 256, 0, stream>>>(pool, uw.wl_slot[0], uw.wl_s[0], uw.wl_c[0], uw.batch_tok, uw.batch_wt, db.d_inter, db.d_inter, db.d_partial, I, clamp);
    if (wl.n1 > 0) k_qtip_v2_bf16w<true, 2, L_bits><<<dim3(gx2, wl.n1), 256, 0, stream>>>(pool, uw.wl_slot[1], uw.wl_s[1], uw.wl_c[1], uw.batch_tok, uw.batch_wt, db.d_inter, db.d_inter, db.d_partial, I, clamp);
    if (wl.n2 > 0) k_qtip_v2_bf16w<true, 4, L_bits><<<dim3(gx2, wl.n2), 256, 0, stream>>>(pool, uw.wl_slot[2], uw.wl_s[2], uw.wl_c[2], uw.batch_tok, uw.batch_wt, db.d_inter, db.d_inter, db.d_partial, I, clamp);
    if (wl.n3 > 0) k_qtip_v2_bf16w<true, 8, L_bits><<<dim3(gx2, wl.n3), 256, 0, stream>>>(pool, uw.wl_slot[3], uw.wl_s[3], uw.wl_c[3], uw.batch_tok, uw.batch_wt, db.d_inter, db.d_inter, db.d_partial, I, clamp);

    k_csr_scatter_add<<<dim3(6, wl.n_active_toks), 128, 0, stream>>>(
        db.d_partial, uw.active_toks, uw.tok_off, uw.tok_pairs, d_accum, wl.n_active_toks);
    return true;
}

// Execute one QTIP3/v2 batch via Wave32 BF16 WMMA (caller pre-rotates d_latent_in -> d_latent_rot ONCE per layer!)
inline bool launch_qtip3_batch_wmma(
    const sm86::qtip::QtipPool& pool,
    const B* d_latent_rot,
    float* d_accum,
    const BatchWorklist& wl,
    DeviceWorkBuf& db,
    int I, float clamp,
    cudaStream_t stream) {
    if (pool.d_slots != nullptr) {
        return (pool.L_bits == 16)
            ? launch_qtip_v2_batch_wmma_impl<16>(pool, d_latent_rot, d_accum, wl, db, I, clamp, stream)
            : launch_qtip_v2_batch_wmma_impl<14>(pool, d_latent_rot, d_accum, wl, db, I, clamp, stream);
    }
    if (pool.codebook_id == 1) {
        return (pool.L_bits == 16)
            ? launch_qtip3_batch_wmma_impl<1, 16>(pool, d_latent_rot, d_accum, wl, db, I, clamp, stream)
            : launch_qtip3_batch_wmma_impl<1, 14>(pool, d_latent_rot, d_accum, wl, db, I, clamp, stream);
    } else if (pool.codebook_id == 4) {
        return (pool.L_bits == 16)
            ? launch_qtip3_batch_wmma_impl<4, 16>(pool, d_latent_rot, d_accum, wl, db, I, clamp, stream)
            : launch_qtip3_batch_wmma_impl<4, 14>(pool, d_latent_rot, d_accum, wl, db, I, clamp, stream);
    } else {
        return (pool.L_bits == 16)
            ? launch_qtip3_batch_wmma_impl<3, 16>(pool, d_latent_rot, d_accum, wl, db, I, clamp, stream)
            : launch_qtip3_batch_wmma_impl<3, 14>(pool, d_latent_rot, d_accum, wl, db, I, clamp, stream);
    }
}

} // namespace strata::nemochonk::hip_wmma
