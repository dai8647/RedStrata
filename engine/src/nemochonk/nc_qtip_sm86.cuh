// engine/src/nemochonk/nc_qtip_sm86.cuh
// RDNA3 (gfx1101, Wave32) QTIP 3.0bit (L=14/16, K=3, V=1, T_seq=256) Bitshift Trellis kernels:
//   - Codebook 1 (1MAD_RDNA3): LUT-free LCG + 4-byte sum -> BF16x2 -> v_dot2_f32_bf16
//   - Codebook 3 (HYB_Q8)    : 1-mul hash -> 512 B LDS BF16 LUT -> BF16x2 -> v_dot2_f32_bf16
//   - Zero-LDS Wave32 128-point Sylvester FWHT (had128)
// Matches nc_mxfp4_tc_sm86.cuh split_hot geometry (T=1..4, 10 experts, I=4096, L=768).
#pragma once

#include "nc_mxfp4_tc_sm86.cuh"
#include "nc_qtip_loader.hpp"

#include <cuda_fp16.h>

namespace strata::nemochonk::sm86 {
namespace qtip {

using B = __nv_bfloat16;

struct QtipPool {
    const uint8_t* data = nullptr;      // expert VRAM pool (slot * stride or d_slots[slot].off_256 << 8)
    size_t stride = 0;                  // v1: 2,369,024 B (I=4096, L=768)
    size_t off_w1_sv = 0;               // v1: 1,179,648 B
    size_t off_w2 = 0;                  // v1: 1,187,840 B
    size_t off_w2_sv = 0;               // v1: 2,367,488 B
    const uint8_t* borrowed = nullptr;  // optional decode-only borrowed slots (>=512)
    const float* d_su_w1 = nullptr;     // [768] layer-shared +-1 sign vector
    const float* d_su_w2 = nullptr;     // [4096] layer-shared +-1 sign vector
    const uint16_t* d_lut_bf16 = nullptr;    // [256] BF16 Gaussian quantile LUT for HYB_Q8
    int L_bits = 14;
    int codebook_id = 3;                     // 1=1MAD_RDNA3, 3=HYB_Q8, 4=HYB_Q8_U24, 5=HYB_Q4
    const uint16_t* d_lut_q4_bf16 = nullptr; // [16] BF16 Gaussian quantile LUT for HYB_Q4
    const QtipSlotDesc* d_slots = nullptr;   // v2 per-slot offset + (k_w1, k_w2, cb); null => v1 uniform K=3
};

struct QtipWork {
    mx::Tile* tiles = nullptr;   // T<=4: T*10
    B* lat_rot = nullptr;        // [T * 768] rotated latent input for w1
    B* inter = nullptr;          // [T * 10 * I] Clamped ReLU^2 intermediate (rotated in-place for w2)
    float* partial = nullptr;    // [T * 10 * 768]
};

// Zero-LDS Wave32 128-point Sylvester Walsh-Hadamard Transform (4 elements/lane).
// Lane l holds elements (l, l+32, l+64, l+96). Exact match to normalized H128.
__device__ __forceinline__ void had128_wave32(float& v0, float& v1, float& v2, float& v3, int l) {
    #pragma unroll
    for (int r = 1; r < 32; r <<= 1) {
        float p0 = __shfl_xor_sync(~0u, v0, r);
        float p1 = __shfl_xor_sync(~0u, v1, r);
        float p2 = __shfl_xor_sync(~0u, v2, r);
        float p3 = __shfl_xor_sync(~0u, v3, r);
        float sgn = (l & r) ? -1.0f : 1.0f;
        v0 = p0 + sgn * v0;
        v1 = p1 + sgn * v1;
        v2 = p2 + sgn * v2;
        v3 = p3 + sgn * v3;
    }
    // Stage 6 (stride 32)
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    // Stage 7 (stride 64) + 1/sqrt(128)
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    v0 = (a0 + a2) * kInvSqrt128;
    v2 = (a0 - a2) * kInvSqrt128;
    v1 = (a1 + a3) * kInvSqrt128;
    v3 = (a1 - a3) * kInvSqrt128;
}

// Rotate [N_rows, K] BF16 vectors by layer-shared su[K] + block-128 FWHT.
// Grid: (N_rows * (K / 128)), Block: 32 (1 Wave32 per 128-element block).
static __global__ void k_had128_su_bf16(
    const B* __restrict__ src,
    const float* __restrict__ su,
    B* __restrict__ dst,
    int K) {
    const int blk = blockIdx.x;
    const int nb = K >> 7; // K / 128
    const int row = blk / nb;
    const int b = blk - row * nb;
    const int l = threadIdx.x; // 0..31
    const int base_k = (b << 7) + l;
    const int base_off = row * K + base_k;

    float v0 = float(src[base_off + 0])  * su[base_k + 0];
    float v1 = float(src[base_off + 32]) * su[base_k + 32];
    float v2 = float(src[base_off + 64]) * su[base_k + 64];
    float v3 = float(src[base_off + 96]) * su[base_k + 96];

    had128_wave32(v0, v1, v2, v3, l);

    dst[base_off + 0]  = B(v0);
    dst[base_off + 32] = B(v1);
    dst[base_off + 64] = B(v2);
    dst[base_off + 96] = B(v3);
}

// Masked version of k_had128_su_bf16 for slab/Apto passes: only rotates slots present in smap.
static __global__ void k_had128_su_bf16_slab(
    const B* __restrict__ src,
    const float* __restrict__ su,
    B* __restrict__ dst,
    const int* __restrict__ ids,
    mx::SlabMap smap,
    int K) {
    const int blk = blockIdx.x;
    const int nb = K >> 7;
    const int row = blk / nb;
    if (smap.slot[ids[row]] < 0) return;
    const int b = blk - row * nb;
    const int l = threadIdx.x;
    const int base_k = (b << 7) + l;
    const int base_off = row * K + base_k;

    float v0 = float(src[base_off + 0])  * su[base_k + 0];
    float v1 = float(src[base_off + 32]) * su[base_k + 32];
    float v2 = float(src[base_off + 64]) * su[base_k + 64];
    float v3 = float(src[base_off + 96]) * su[base_k + 96];

    had128_wave32(v0, v1, v2, v3, l);

    dst[base_off + 0]  = B(v0);
    dst[base_off + 32] = B(v1);
    dst[base_off + 64] = B(v2);
    dst[base_off + 96] = B(v3);
}

// Masked version of k_had128_su_bf16 for split-hot passes: only rotates hot resident slots (map[ids[row]] >= 0).
static __global__ void k_had128_su_bf16_hot(
    const B* __restrict__ src,
    const float* __restrict__ su,
    B* __restrict__ dst,
    const int* __restrict__ ids,
    const int* __restrict__ map,
    int K) {
    const int blk = blockIdx.x;
    const int nb = K >> 7;
    const int row = blk / nb;
    if (map && map[ids[row]] < 0) return;
    const int b = blk - row * nb;
    const int l = threadIdx.x;
    const int base_k = (b << 7) + l;
    const int base_off = row * K + base_k;

    float v0 = float(src[base_off + 0])  * su[base_k + 0];
    float v1 = float(src[base_off + 32]) * su[base_k + 32];
    float v2 = float(src[base_off + 64]) * su[base_k + 64];
    float v3 = float(src[base_off + 96]) * su[base_k + 96];

    had128_wave32(v0, v1, v2, v3, l);

    dst[base_off + 0]  = B(v0);
    dst[base_off + 32] = B(v1);
    dst[base_off + 64] = B(v2);
    dst[base_off + 96] = B(v3);
}

// Exact bit-for-bit RDNA3 full-rate u24 hash split for any 14/16-bit trellis state s < 2^16:
//   ((s * 0x9E48F9B1u + 0x7F4A7C15u) >> 24) == ((s * 0x9Eu + ((s * 0x48F9B1u + 0x7F4A7C15u) >> 24)) & 0xFFu)
// Eliminates RDNA3 quarter-rate 32-bit v_mul_lo_u32 with zero re-encoding!
__device__ __forceinline__ uint32_t qtip_hash_top8_u24(uint32_t s) {
#if defined(__HIP_PLATFORM_AMD__)
    uint32_t lo, hi;
    asm("v_mad_u32_u24 %0, %1, 0x48F9B1, %2" : "=v"(lo) : "v"(s), "s"(0x7F4A7C15u));
    lo >>= 24;
    asm("v_mad_u32_u24 %0, %1, 0x9E, %2" : "=v"(hi) : "v"(s), "v"(lo));
    return hi & 0xFFu;
#else
    return (s * 0x9E48F9B1u + 0x7F4A7C15u) >> 24;
#endif
}

__device__ __forceinline__ uint32_t qtip_ubfe(uint32_t x, uint32_t off, uint32_t width) {
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_amdgcn_ubfe(x, off, width);
#else
    return (x >> off) & ((1u << width) - 1u);
#endif
}

// Fast BF16 round from FP32 bits for 1MAD_RDNA3 packing
__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2_fast(float a, float b) {
    uint32_t ua = __float_as_uint(a);
    uint32_t ub = __float_as_uint(b);
    ua += 0x7FFFu + ((ua >> 16) & 1u);
    ub += 0x7FFFu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

// Decode 2 consecutive states (s0, s1) -> packed bf16x2 uint32_t
template <int CodebookId>
__device__ __forceinline__ uint32_t decode_pair_bf16x2(
    uint32_t s0, uint32_t s1, const uint16_t* __restrict__ s_lut) {
    if constexpr (CodebookId == 3) {
        // HYB_Q8: bit-exact RDNA3 full-rate u24 split + 512 B LDS BF16 LUT
        uint32_t i0 = qtip_hash_top8_u24(s0);
        uint32_t i1 = qtip_hash_top8_u24(s1);
        return static_cast<uint32_t>(s_lut[i0]) | (static_cast<uint32_t>(s_lut[i1]) << 16);
    } else if constexpr (CodebookId == 4) {
        // HYB_Q8_U24: RDNA3 1-cycle full-rate v_mad_u32_u24 (4x faster than 32-bit v_mul_lo_u32!)
        uint32_t h0, h1;
#if defined(__HIP_PLATFORM_AMD__)
        asm("v_mad_u32_u24 %0, %1, 0x48F9B1, %2" : "=v"(h0) : "v"(s0), "s"(0x7F4A7C15u));
        asm("v_mad_u32_u24 %0, %1, 0x48F9B1, %2" : "=v"(h1) : "v"(s1), "s"(0x7F4A7C15u));
#else
        h0 = (s0 & 0xFFFFFFu) * 0x48F9B1u + 0x7F4A7C15u;
        h1 = (s1 & 0xFFFFFFu) * 0x48F9B1u + 0x7F4A7C15u;
#endif
        return static_cast<uint32_t>(s_lut[h0 >> 24]) | (static_cast<uint32_t>(s_lut[h1 >> 24]) << 16);
    } else if constexpr (CodebookId == 5) {
        // HYB_Q4: bit-exact RDNA3 full-rate u24 split -> 16-entry BF16 LUT in LDS
        uint32_t i0 = qtip_hash_top8_u24(s0) >> 4;
        uint32_t i1 = qtip_hash_top8_u24(s1) >> 4;
        return static_cast<uint32_t>(s_lut[i0]) | (static_cast<uint32_t>(s_lut[i1]) << 16);
    } else {
        // 1MAD_RDNA3: LUT-free LCG + 4-byte sum -> Irwin-Hall N(0,1)
        constexpr float kScale = 1.0f / 147.800541271f;
        constexpr float kBias  = -510.0f / 147.800541271f;
        uint32_t x0 = s0 ^ (s0 >> 9);
        uint32_t x1 = s1 ^ (s1 >> 9);
        uint32_t u0 = x0 * 34038481u + 76625530u;
        uint32_t u1 = x1 * 34038481u + 76625530u;
        uint32_t sum0, sum1;
#if defined(__HIP_PLATFORM_AMD__)
        // RDNA3 hardware 4-byte sum of absolute differences with 0: v_sad_u8 (1 VALU op!)
        asm("v_sad_u8 %0, %1, 0, 0" : "=v"(sum0) : "v"(u0));
        asm("v_sad_u8 %0, %1, 0, 0" : "=v"(sum1) : "v"(u1));
#else
        sum0 = (u0 & 0xFFu) + ((u0 >> 8) & 0xFFu) + ((u0 >> 16) & 0xFFu) + (u0 >> 24);
        sum1 = (u1 & 0xFFu) + ((u1 >> 8) & 0xFFu) + ((u1 >> 16) & 0xFFu) + (u1 >> 24);
#endif
        float f0 = fmaf(static_cast<float>(sum0), kScale, kBias);
        float f1 = fmaf(static_cast<float>(sum1), kScale, kBias);
        return pack_f32x2_to_bf16x2_fast(f0, f1);
    }
}

// Dot product of 32 consecutive QTIP weights (3 uint32_t = 96 bits = 12 bytes) against 32 BF16 activations (4 x uint4).
// Initial prefix bits `state_pre` = (seg == 0) ? 0u : (blk_ptr[seg*3 - 1] >> (32 - (L_bits - 3))).
template <int CodebookId, int L_bits, int M>
__device__ __forceinline__ void dot32_qtip_bf16(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t state_pre,
    const uint4* __restrict__ x_ptrs[M], int count,
    const uint16_t* __restrict__ s_lut, float sum[M]) {

    constexpr int shift_e = L_bits - 3;
    constexpr uint32_t mask = (1u << L_bits) - 1u;

    // Step through 32 weights = 16 pairs using a 64-bit bit-reservoir (zero branch, pure register shifts)
    uint32_t state = state_pre;
    uint64_t bits_lo = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
    uint64_t bits_hi = (static_cast<uint64_t>(w1) >> 16) | (static_cast<uint64_t>(w2) << 16);

    // 4 chunks of 8 weights (each chunk = 1 uint4 = 4 bf16x2 words from x)
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint64_t cur = (c < 2) ? (bits_lo >> (c * 24)) : (bits_hi >> ((c - 2) * 24));
        uint32_t p[4];
        #pragma unroll
        for (int pair_i = 0; pair_i < 4; ++pair_i) {
            uint32_t e0 = static_cast<uint32_t>(cur) & 7u;
            uint32_t s0 = (state | (e0 << shift_e)) & mask;
            state = s0 >> 3;
            uint32_t e1 = static_cast<uint32_t>(cur >> 3) & 7u;
            uint32_t s1 = (state | (e1 << shift_e)) & mask;
            state = s1 >> 3;
            cur >>= 6;
            p[pair_i] = decode_pair_bf16x2<CodebookId>(s0, s1, s_lut);
        }
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            if (j >= count) break;
            uint4 xv = x_ptrs[j][c];
            float y = sum[j];
#if defined(__HIP_PLATFORM_AMD__)
            asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(y) : "v"(p[0]), "v"(xv.x));
            asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(y) : "v"(p[1]), "v"(xv.y));
            asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(y) : "v"(p[2]), "v"(xv.z));
            asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(y) : "v"(p[3]), "v"(xv.w));
#else
            auto dot2 = [](uint32_t a, uint32_t b) {
                return __uint_as_float(a << 16) * __uint_as_float(b << 16) +
                       __uint_as_float(a & 0xFFFF0000u) * __uint_as_float(b & 0xFFFF0000u);
            };
            y += dot2(p[0], xv.x) + dot2(p[1], xv.y) + dot2(p[2], xv.z) + dot2(p[3], xv.w);
#endif
            sum[j] = y;
        }
    }
}

// QTIP v2 K=2 (2.0bit) 32-weight dot product (2 uint32_t = 64 bits, zero cross-word boundary!).
// Uses sliding-window v_bfe_u32 (zero serial state dependency) + full-rate RDNA3 v_mad_u32_u24!
// HYB_Q4 is pre-broadcast into s_lut[256] at block start so q4_shift is eliminated from inner loop.
template <int L_bits, int M>
__device__ __forceinline__ void dot32_qtip_k2_hyb_bf16(
    uint32_t w0, uint32_t w1, uint32_t state_pre,
    const uint4* __restrict__ x_ptrs[M], int count,
    const uint16_t* __restrict__ s_lut, float sum[M]) {

    constexpr int P = L_bits - 2; // 12 for L=14, 14 for L=16
    const uint32_t wins[4] = {
        state_pre | (w0 << P),
        w0 >> (16 - P),
        (w0 >> (32 - P)) | (w1 << P),
        w1 >> (16 - P)
    };

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t win = wins[c];
        uint32_t p[4];
        #pragma unroll
        for (int pair_i = 0; pair_i < 4; ++pair_i) {
            uint32_t s0 = qtip_ubfe(win, (uint32_t)(pair_i * 4), (uint32_t)L_bits);
            uint32_t s1 = qtip_ubfe(win, (uint32_t)(pair_i * 4 + 2), (uint32_t)L_bits);
            uint32_t i0 = qtip_hash_top8_u24(s0);
            uint32_t i1 = qtip_hash_top8_u24(s1);
            p[pair_i] = static_cast<uint32_t>(s_lut[i0]) | (static_cast<uint32_t>(s_lut[i1]) << 16);
        }
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            if constexpr (M > 1) { if (j >= count) break; }
            uint4 xv = x_ptrs[j][c];
            float y = sum[j];
#if defined(__HIP_PLATFORM_AMD__)
            asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(y) : "v"(p[0]), "v"(xv.x));
            asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(y) : "v"(p[1]), "v"(xv.y));
            asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(y) : "v"(p[2]), "v"(xv.z));
            asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(y) : "v"(p[3]), "v"(xv.w));
#else
            auto dot2 = [](uint32_t a, uint32_t b) {
                return __uint_as_float(a << 16) * __uint_as_float(b << 16) +
                       __uint_as_float(a & 0xFFFF0000u) * __uint_as_float(b & 0xFFFF0000u);
            };
            y += dot2(p[0], xv.x) + dot2(p[1], xv.y) + dot2(p[2], xv.z) + dot2(p[3], xv.w);
#endif
            sum[j] = y;
        }
    }
}

// QTIP v2 K=3 (3.0bit) 32-weight dot product using sliding-window v_bfe_u32 + full-rate u24 hash.
template <int L_bits, int M>
__device__ __forceinline__ void dot32_qtip_k3_hyb_bf16(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t state_pre,
    const uint4* __restrict__ x_ptrs[M], int count,
    const uint16_t* __restrict__ s_lut, float sum[M]) {

    constexpr int P = L_bits - 3; // 11 for L=14, 13 for L=16
    const uint64_t b0 = static_cast<uint64_t>(state_pre)
                      | (static_cast<uint64_t>(w0) << P)
                      | (static_cast<uint64_t>(w1) << (P + 32));
    const uint64_t b1 = (static_cast<uint64_t>(w1) >> (16 - P))
                      | (static_cast<uint64_t>(w2) << (P + 16));

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint64_t src = (c < 2) ? b0 : b1;
        const int base_bit = (c & 1) * 24;
        const uint32_t win0 = static_cast<uint32_t>(src >> base_bit);
        const uint32_t win1 = static_cast<uint32_t>(src >> (base_bit + 12));
        uint32_t p[4];
        {
            uint32_t s0 = qtip_ubfe(win0, 0u, (uint32_t)L_bits);
            uint32_t s1 = qtip_ubfe(win0, 3u, (uint32_t)L_bits);
            uint32_t s2 = qtip_ubfe(win0, 6u, (uint32_t)L_bits);
            uint32_t s3 = qtip_ubfe(win0, 9u, (uint32_t)L_bits);
            p[0] = static_cast<uint32_t>(s_lut[qtip_hash_top8_u24(s0)]) | (static_cast<uint32_t>(s_lut[qtip_hash_top8_u24(s1)]) << 16);
            p[1] = static_cast<uint32_t>(s_lut[qtip_hash_top8_u24(s2)]) | (static_cast<uint32_t>(s_lut[qtip_hash_top8_u24(s3)]) << 16);
        }
        {
            uint32_t s4 = qtip_ubfe(win1, 0u, (uint32_t)L_bits);
            uint32_t s5 = qtip_ubfe(win1, 3u, (uint32_t)L_bits);
            uint32_t s6 = qtip_ubfe(win1, 6u, (uint32_t)L_bits);
            uint32_t s7 = qtip_ubfe(win1, 9u, (uint32_t)L_bits);
            p[2] = static_cast<uint32_t>(s_lut[qtip_hash_top8_u24(s4)]) | (static_cast<uint32_t>(s_lut[qtip_hash_top8_u24(s5)]) << 16);
            p[3] = static_cast<uint32_t>(s_lut[qtip_hash_top8_u24(s6)]) | (static_cast<uint32_t>(s_lut[qtip_hash_top8_u24(s7)]) << 16);
        }
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            if constexpr (M > 1) { if (j >= count) break; }
            uint4 xv = x_ptrs[j][c];
            float y = sum[j];
#if defined(__HIP_PLATFORM_AMD__)
            asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(y) : "v"(p[0]), "v"(xv.x));
            asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(y) : "v"(p[1]), "v"(xv.y));
            asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(y) : "v"(p[2]), "v"(xv.z));
            asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(y) : "v"(p[3]), "v"(xv.w));
#else
            auto dot2 = [](uint32_t a, uint32_t b) {
                return __uint_as_float(a << 16) * __uint_as_float(b << 16) +
                       __uint_as_float(a & 0xFFFF0000u) * __uint_as_float(b & 0xFFFF0000u);
            };
            y += dot2(p[0], xv.x) + dot2(p[1], xv.y) + dot2(p[2], xv.z) + dot2(p[3], xv.w);
#endif
            sum[j] = y;
        }
    }
}

// QTIP v2 per-slot T=1 split-hot GEMV (zero warp divergence: 1 block = 1 expert, supports K=2/3 & HYB_Q8/HYB_Q4).
template <bool Down, int L_bits>
static __global__ void k_qtip_v2_gemv_split1(
    const B* __restrict__ x,
    QtipPool pool,
    const int* __restrict__ ids,
    const float* __restrict__ wt,
    QtipWork z,
    int I, float clamp,
    const int* __restrict__ map) {

    int slot = ids[blockIdx.y];
    if (map) {
        slot = map[slot];
        if (slot < 0) return;
    }

    const QtipSlotDesc sd = pool.d_slots[slot];
    const int k_bits = Down ? (int)sd.k_w2 : (int)sd.k_w1;

    __shared__ uint16_t s_lut[256];
    if (sd.cb == 5) {
        s_lut[threadIdx.x]       = pool.d_lut_q4_bf16[threadIdx.x >> 4];
        s_lut[threadIdx.x + 128] = pool.d_lut_q4_bf16[(threadIdx.x + 128) >> 4];
    } else {
        s_lut[threadIdx.x]       = pool.d_lut_bf16[threadIdx.x];
        s_lut[threadIdx.x + 128] = pool.d_lut_bf16[threadIdx.x + 128];
    }
    __syncthreads();

    constexpr int lanes = Down ? 32 : 8;
    constexpr int rpb   = 128 / lanes;
    const int row  = blockIdx.x * rpb + threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int K = Down ? I : 768;
    const int n_blocks_256 = K >> 8;

    const uint8_t* base = pool.data + (static_cast<size_t>(sd.off_256) << 8);
    const size_t w1_bytes = (size_t)I * ((size_t)768 * sd.k_w1 / 8u);
    const size_t off_w1_sv = w1_bytes;
    const size_t off_w2    = off_w1_sv + (size_t)I * 2u;
    const size_t off_w2_sv = off_w2 + 768u * ((size_t)I * sd.k_w2 / 8u);

    const __half* sv_ptr = reinterpret_cast<const __half*>(base + (Down ? off_w2_sv : off_w1_sv));
    const float sv = __half2float(sv_ptr[row]);
    const uint4* x_base = reinterpret_cast<const uint4*>(
        x + (size_t)(Down ? blockIdx.y : (blockIdx.y / 10)) * K);

    float sum[1] = {0.0f};
    if (k_bits == 2) {
        const uint32_t* W_row = reinterpret_cast<const uint32_t*>(base + (Down ? off_w2 : 0))
                              + (size_t)row * (n_blocks_256 * 16);
        constexpr int pre_shift = 32 - (L_bits - 2);
        if constexpr (!Down) {
            const int seg = lane;
            for (int b = 0; b < n_blocks_256; ++b) {
                const uint2 w01 = reinterpret_cast<const uint2*>(W_row + b * 16)[seg];
                const uint32_t prev_w1 = __shfl_up_sync(~0u, w01.y, 1);
                const uint32_t pre = (seg == 0) ? 0u : (prev_w1 >> pre_shift);
                const uint4* xp[1] = { x_base + (b * 256 + seg * 32) / 8 };
                dot32_qtip_k2_hyb_bf16<L_bits, 1>(w01.x, w01.y, pre, xp, 1, s_lut, sum);
            }
        } else {
            const int seg = lane & 7;
            const int b_start = lane >> 3;
            for (int b = b_start; b < n_blocks_256; b += 4) {
                const uint2 w01 = reinterpret_cast<const uint2*>(W_row + b * 16)[seg];
                const uint32_t prev_w1 = __shfl_up_sync(~0u, w01.y, 1);
                const uint32_t pre = (seg == 0) ? 0u : (prev_w1 >> pre_shift);
                const uint4* xp[1] = { x_base + (b * 256 + seg * 32) / 8 };
                dot32_qtip_k2_hyb_bf16<L_bits, 1>(w01.x, w01.y, pre, xp, 1, s_lut, sum);
            }
        }
    } else {
        const uint32_t* W_row = reinterpret_cast<const uint32_t*>(base + (Down ? off_w2 : 0))
                              + (size_t)row * (n_blocks_256 * 24);
        constexpr int pre_shift = 32 - (L_bits - 3);
        if constexpr (!Down) {
            const int seg = lane;
            for (int b = 0; b < n_blocks_256; ++b) {
                const uint32_t* bp = W_row + b * 24 + seg * 3;
                const uint32_t w0 = bp[0], w1 = bp[1], w2 = bp[2];
                const uint32_t prev_w2 = __shfl_up_sync(~0u, w2, 1);
                const uint32_t pre = (seg == 0) ? 0u : (prev_w2 >> pre_shift);
                const uint4* xp[1] = { x_base + (b * 256 + seg * 32) / 8 };
                dot32_qtip_k3_hyb_bf16<L_bits, 1>(w0, w1, w2, pre, xp, 1, s_lut, sum);
            }
        } else {
            const int seg = lane & 7;
            const int b_start = lane >> 3;
            for (int b = b_start; b < n_blocks_256; b += 4) {
                const uint32_t* bp = W_row + b * 24 + seg * 3;
                const uint32_t w0 = bp[0], w1 = bp[1], w2 = bp[2];
                const uint32_t prev_w2 = __shfl_up_sync(~0u, w2, 1);
                const uint32_t pre = (seg == 0) ? 0u : (prev_w2 >> pre_shift);
                const uint4* xp[1] = { x_base + (b * 256 + seg * 32) / 8 };
                dot32_qtip_k3_hyb_bf16<L_bits, 1>(w0, w1, w2, pre, xp, 1, s_lut, sum);
            }
        }
    }

    float acc = sum[0];
    #pragma unroll
    for (int r = lanes / 2; r > 0; r >>= 1) acc += __shfl_xor_sync(~0u, acc, r);
    if (lane == 0) {
        float val = acc * sv;
        if constexpr (Down) z.partial[(size_t)blockIdx.y * 768 + row] = val * wt[blockIdx.y];
        else                z.inter[(size_t)blockIdx.y * I + row] = mx::act(val, clamp);
    }
}

// QTIP v2 per-slot T<=4 coalesced GEMV (supports mixed K=2/3 & HYB_Q8/HYB_Q4 in one launch!)
template <bool Down, int L_bits, int M>
static __global__ void k_qtip_v2_vecpair(
    const B* __restrict__ x,
    QtipPool pool,
    const mx::Tile* __restrict__ tiles,
    const float* __restrict__ wt,
    QtipWork z,
    int I, float clamp,
    const int* __restrict__ map) {

    const mx::Tile t = tiles[blockIdx.y];
    if (t.n <= 0) return;
    int slot = t.expert;
    if (map) {
        slot = map[slot];
        if (slot < 0) return;
    }

    const QtipSlotDesc sd = pool.d_slots[slot];
    const int k_bits = Down ? (int)sd.k_w2 : (int)sd.k_w1;

    __shared__ uint16_t s_lut[256];
    if (sd.cb == 5) {
        s_lut[threadIdx.x]       = pool.d_lut_q4_bf16[threadIdx.x >> 4];
        s_lut[threadIdx.x + 128] = pool.d_lut_q4_bf16[(threadIdx.x + 128) >> 4];
    } else {
        s_lut[threadIdx.x]       = pool.d_lut_bf16[threadIdx.x];
        s_lut[threadIdx.x + 128] = pool.d_lut_bf16[threadIdx.x + 128];
    }
    __syncthreads();

    constexpr int lanes = Down ? 32 : 8;
    constexpr int rpb   = 128 / lanes;
    const int row  = blockIdx.x * rpb + threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int K = Down ? I : 768;
    const int n_blocks_256 = K >> 8;

    const uint8_t* base = pool.data + (static_cast<size_t>(sd.off_256) << 8);
    const size_t w1_bytes = (size_t)I * ((size_t)768 * sd.k_w1 / 8u);
    const size_t off_w1_sv = w1_bytes;
    const size_t off_w2    = off_w1_sv + (size_t)I * 2u;
    const size_t off_w2_sv = off_w2 + 768u * ((size_t)I * sd.k_w2 / 8u);

    const __half* sv_ptr = reinterpret_cast<const __half*>(base + (Down ? off_w2_sv : off_w1_sv));
    const float sv = __half2float(sv_ptr[row]);

    // Uniform fast path when a coalesced tile has only 1 active token (~65% of decode verify tiles)
    if (t.n == 1) {
        const int s_idx = t.slot[0];
        const uint4* x0_base = reinterpret_cast<const uint4*>(x + (size_t)(Down ? s_idx : (s_idx / 10)) * K);
        float sum1[1] = {0.0f};
        if (k_bits == 2) {
            const uint32_t* W_row = reinterpret_cast<const uint32_t*>(base + (Down ? off_w2 : 0))
                                  + (size_t)row * (n_blocks_256 * 16);
            constexpr int pre_shift = 32 - (L_bits - 2);
            const int seg = Down ? (lane & 7) : lane;
            const int b_start = Down ? (lane >> 3) : 0;
            const int b_step = Down ? 4 : 1;
            for (int b = b_start; b < n_blocks_256; b += b_step) {
                const uint2 w01 = reinterpret_cast<const uint2*>(W_row + b * 16)[seg];
                const uint32_t prev_w1 = __shfl_up_sync(~0u, w01.y, 1);
                const uint32_t pre = (seg == 0) ? 0u : (prev_w1 >> pre_shift);
                const uint4* xp[1] = { x0_base + (b * 256 + seg * 32) / 8 };
                dot32_qtip_k2_hyb_bf16<L_bits, 1>(w01.x, w01.y, pre, xp, 1, s_lut, sum1);
            }
        } else {
            const uint32_t* W_row = reinterpret_cast<const uint32_t*>(base + (Down ? off_w2 : 0))
                                  + (size_t)row * (n_blocks_256 * 24);
            constexpr int pre_shift = 32 - (L_bits - 3);
            const int seg = Down ? (lane & 7) : lane;
            const int b_start = Down ? (lane >> 3) : 0;
            const int b_step = Down ? 4 : 1;
            for (int b = b_start; b < n_blocks_256; b += b_step) {
                const uint32_t* bp = W_row + b * 24 + seg * 3;
                const uint32_t w0 = bp[0], w1 = bp[1], w2 = bp[2];
                const uint32_t prev_w2 = __shfl_up_sync(~0u, w2, 1);
                const uint32_t pre = (seg == 0) ? 0u : (prev_w2 >> pre_shift);
                const uint4* xp[1] = { x0_base + (b * 256 + seg * 32) / 8 };
                dot32_qtip_k3_hyb_bf16<L_bits, 1>(w0, w1, w2, pre, xp, 1, s_lut, sum1);
            }
        }
        float acc = sum1[0];
        #pragma unroll
        for (int r = lanes / 2; r > 0; r >>= 1) acc += __shfl_xor_sync(~0u, acc, r);
        if (lane == 0) {
            float val = acc * sv;
            if constexpr (Down) z.partial[(size_t)s_idx * 768 + row] = val * wt[s_idx];
            else                z.inter[(size_t)s_idx * I + row] = mx::act(val, clamp);
        }
        return;
    }

    const uint4* x_row_base[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        int s_idx = (j < t.n) ? t.slot[j] : 0;
        x_row_base[j] = reinterpret_cast<const uint4*>(x + (size_t)(Down ? s_idx : (s_idx / 10)) * K);
    }

    float sum[M] = {};
    if (k_bits == 2) {
        const uint32_t* W_row = reinterpret_cast<const uint32_t*>(base + (Down ? off_w2 : 0))
                              + (size_t)row * (n_blocks_256 * 16);
        constexpr int pre_shift = 32 - (L_bits - 2);
        const int seg = Down ? (lane & 7) : lane;
        const int b_start = Down ? (lane >> 3) : 0;
        const int b_step = Down ? 4 : 1;
        for (int b = b_start; b < n_blocks_256; b += b_step) {
            const uint2 w01 = reinterpret_cast<const uint2*>(W_row + b * 16)[seg];
            const uint32_t prev_w1 = __shfl_up_sync(~0u, w01.y, 1);
            const uint32_t pre = (seg == 0) ? 0u : (prev_w1 >> pre_shift);
            const uint4* xp[M];
            int off4 = (b * 256 + seg * 32) / 8;
            #pragma unroll
            for (int j = 0; j < M; ++j) xp[j] = x_row_base[j] + off4;
            dot32_qtip_k2_hyb_bf16<L_bits, M>(w01.x, w01.y, pre, xp, t.n, s_lut, sum);
        }
    } else {
        const uint32_t* W_row = reinterpret_cast<const uint32_t*>(base + (Down ? off_w2 : 0))
                              + (size_t)row * (n_blocks_256 * 24);
        constexpr int pre_shift = 32 - (L_bits - 3);
        const int seg = Down ? (lane & 7) : lane;
        const int b_start = Down ? (lane >> 3) : 0;
        const int b_step = Down ? 4 : 1;
        for (int b = b_start; b < n_blocks_256; b += b_step) {
            const uint32_t* bp = W_row + b * 24 + seg * 3;
            const uint32_t w0 = bp[0], w1 = bp[1], w2 = bp[2];
            const uint32_t prev_w2 = __shfl_up_sync(~0u, w2, 1);
            const uint32_t pre = (seg == 0) ? 0u : (prev_w2 >> pre_shift);
            const uint4* xp[M];
            int off4 = (b * 256 + seg * 32) / 8;
            #pragma unroll
            for (int j = 0; j < M; ++j) xp[j] = x_row_base[j] + off4;
            dot32_qtip_k3_hyb_bf16<L_bits, M>(w0, w1, w2, pre, xp, t.n, s_lut, sum);
        }
    }

    #pragma unroll
    for (int j = 0; j < M; ++j) {
        if (j >= t.n) break;
        float acc = sum[j];
        #pragma unroll
        for (int r = lanes / 2; r > 0; r >>= 1) acc += __shfl_xor_sync(~0u, acc, r);
        if (lane == 0) {
            float val = acc * sv;
            int s_idx = t.slot[j];
            if constexpr (Down) z.partial[(size_t)s_idx * 768 + row] = val * wt[s_idx];
            else                z.inter[(size_t)s_idx * I + row] = mx::act(val, clamp);
        }
    }
}

// QTIP v2 per-slot prefill slab tile kernel (up to 16 token slots/tile)
template <bool Down, int L_bits>
static __global__ void k_qtip_v2_slab_tile(
    const B* __restrict__ x,
    QtipPool pool,
    const mx::Tile* __restrict__ tiles,
    const float* __restrict__ wt,
    QtipWork z,
    int I, float clamp) {

    const mx::Tile t = tiles[blockIdx.y];
    if (t.n <= 0) return;
    const int slot = t.expert;

    const QtipSlotDesc sd = pool.d_slots[slot];
    const int k_bits = Down ? (int)sd.k_w2 : (int)sd.k_w1;

    __shared__ uint16_t s_lut[256];
    if (sd.cb == 5) {
        s_lut[threadIdx.x]       = pool.d_lut_q4_bf16[threadIdx.x >> 4];
        s_lut[threadIdx.x + 128] = pool.d_lut_q4_bf16[(threadIdx.x + 128) >> 4];
    } else {
        s_lut[threadIdx.x]       = pool.d_lut_bf16[threadIdx.x];
        s_lut[threadIdx.x + 128] = pool.d_lut_bf16[threadIdx.x + 128];
    }
    __syncthreads();

    constexpr int lanes = Down ? 32 : 8;
    constexpr int rpb   = 128 / lanes;
    const int row  = blockIdx.x * rpb + threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int K = Down ? I : 768;
    const int n_blocks_256 = K >> 8;

    const uint8_t* base = pool.data + (static_cast<size_t>(sd.off_256) << 8);
    const size_t w1_bytes = (size_t)I * ((size_t)768 * sd.k_w1 / 8u);
    const size_t off_w1_sv = w1_bytes;
    const size_t off_w2    = off_w1_sv + (size_t)I * 2u;
    const size_t off_w2_sv = off_w2 + 768u * ((size_t)I * sd.k_w2 / 8u);

    const __half* sv_ptr = reinterpret_cast<const __half*>(base + (Down ? off_w2_sv : off_w1_sv));
    const float sv = __half2float(sv_ptr[row]);

    for (int first = 0; first < t.n; first += 4) {
        const int cnt = min(4, t.n - first);
        const uint4* x_row_base[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int s_idx = (j < cnt) ? t.slot[first + j] : 0;
            x_row_base[j] = reinterpret_cast<const uint4*>(x + (size_t)(Down ? s_idx : (s_idx / 10)) * K);
        }
        float sum[4] = {};
        if (k_bits == 2) {
            const uint32_t* W_row = reinterpret_cast<const uint32_t*>(base + (Down ? off_w2 : 0))
                                  + (size_t)row * (n_blocks_256 * 16);
            constexpr int pre_shift = 32 - (L_bits - 2);
            const int seg = Down ? (lane & 7) : lane;
            const int b_start = Down ? (lane >> 3) : 0;
            const int b_step = Down ? 4 : 1;
            for (int b = b_start; b < n_blocks_256; b += b_step) {
                const uint2 w01 = reinterpret_cast<const uint2*>(W_row + b * 16)[seg];
                const uint32_t prev_w1 = __shfl_up_sync(~0u, w01.y, 1);
                const uint32_t pre = (seg == 0) ? 0u : (prev_w1 >> pre_shift);
                const uint4* xp[4];
                int off4 = (b * 256 + seg * 32) / 8;
                #pragma unroll
                for (int j = 0; j < 4; ++j) xp[j] = x_row_base[j] + off4;
                dot32_qtip_k2_hyb_bf16<L_bits, 4>(w01.x, w01.y, pre, xp, cnt, s_lut, sum);
            }
        } else {
            const uint32_t* W_row = reinterpret_cast<const uint32_t*>(base + (Down ? off_w2 : 0))
                                  + (size_t)row * (n_blocks_256 * 24);
            constexpr int pre_shift = 32 - (L_bits - 3);
            const int seg = Down ? (lane & 7) : lane;
            const int b_start = Down ? (lane >> 3) : 0;
            const int b_step = Down ? 4 : 1;
            for (int b = b_start; b < n_blocks_256; b += b_step) {
                const uint32_t* bp = W_row + b * 24 + seg * 3;
                const uint32_t w0 = bp[0], w1 = bp[1], w2 = bp[2];
                const uint32_t prev_w2 = __shfl_up_sync(~0u, w2, 1);
                const uint32_t pre = (seg == 0) ? 0u : (prev_w2 >> pre_shift);
                const uint4* xp[4];
                int off4 = (b * 256 + seg * 32) / 8;
                #pragma unroll
                for (int j = 0; j < 4; ++j) xp[j] = x_row_base[j] + off4;
                dot32_qtip_k3_hyb_bf16<L_bits, 4>(w0, w1, w2, pre, xp, cnt, s_lut, sum);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j >= cnt) break;
            float acc = sum[j];
            #pragma unroll
            for (int r = lanes / 2; r > 0; r >>= 1) acc += __shfl_xor_sync(~0u, acc, r);
            if (lane == 0) {
                float val = acc * sv;
                int s_idx = t.slot[first + j];
                if constexpr (Down) z.partial[(size_t)s_idx * 768 + row] = val * wt[s_idx];
                else                z.inter[(size_t)s_idx * I + row] = mx::act(val, clamp);
            }
        }
    }
}

// T=1 split-hot GEMV kernel (128 threads = 4 Wave32 / block):
//   Down=false (w1, K=768 = 3*256): 8 lanes/row, 16 rows/block (grid.x = I/16 = 256)
//   Down=true  (w2, K=4096 = 16*256): 32 lanes/row, 4 rows/block (grid.x = 768/4 = 192)
template <bool Down, int CodebookId, int L_bits>
static __global__ void k_qtip_gemv_split1(
    const B* __restrict__ x,
    QtipPool pool,
    const int* __restrict__ ids,
    const float* __restrict__ wt,
    QtipWork z,
    int I, float clamp,
    const int* __restrict__ map) {

    __shared__ uint16_t s_lut[256];
    if constexpr (CodebookId == 3 || CodebookId == 4) {
        s_lut[threadIdx.x]       = pool.d_lut_bf16[threadIdx.x];
        s_lut[threadIdx.x + 128] = pool.d_lut_bf16[threadIdx.x + 128];
        __syncthreads();
    }

    int slot = ids[blockIdx.y];
    if (map) {
        slot = map[slot];
        if (slot < 0) return;
    }

    constexpr int lanes = Down ? 32 : 8;
    constexpr int rpb   = 128 / lanes;
    const int row  = blockIdx.x * rpb + threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int K = Down ? I : 768;
    const int n_blocks_256 = K >> 8; // 3 for w1, 16 for w2

    const uint8_t* base = (slot >= 512 && pool.borrowed)
        ? (pool.borrowed + (size_t)(slot - 512) * pool.stride)
        : (pool.data + (size_t)slot * pool.stride);

    const uint32_t* W_row = reinterpret_cast<const uint32_t*>(base + (Down ? pool.off_w2 : 0))
                          + (size_t)row * (n_blocks_256 * 24);
    const __half* sv_ptr  = reinterpret_cast<const __half*>(base + (Down ? pool.off_w2_sv : pool.off_w1_sv));
    const float sv = __half2float(sv_ptr[row]);

    const uint4* x_base = reinterpret_cast<const uint4*>(
        x + (size_t)(Down ? blockIdx.y : (blockIdx.y / 10)) * K);

    float sum[1] = {0.0f};
    constexpr int pre_shift = 32 - (L_bits - 3);

    if constexpr (!Down) {
        // w1: lanes = 8, seg = lane (0..7), iterate all 3 blocks of 256 weights
        const int seg = lane;
        for (int b = 0; b < n_blocks_256; ++b) {
            const uint32_t* bp = W_row + b * 24;
            uint32_t w0 = bp[seg * 3 + 0];
            uint32_t w1 = bp[seg * 3 + 1];
            uint32_t w2 = bp[seg * 3 + 2];
            uint32_t pre = (seg == 0) ? 0u : (bp[seg * 3 - 1] >> pre_shift);
            const uint4* xp[1] = { x_base + (b * 256 + seg * 32) / 8 };
            dot32_qtip_bf16<CodebookId, L_bits, 1>(w0, w1, w2, pre, xp, 1, s_lut, sum);
        }
    } else {
        // w2: lanes = 32 -> 4 groups of 8 lanes; each lane processes 4 blocks of 256 (seg = lane & 7)
        const int seg = lane & 7;
        const int b_start = lane >> 3;
        for (int b = b_start; b < n_blocks_256; b += 4) {
            const uint32_t* bp = W_row + b * 24;
            uint32_t w0 = bp[seg * 3 + 0];
            uint32_t w1 = bp[seg * 3 + 1];
            uint32_t w2 = bp[seg * 3 + 2];
            uint32_t pre = (seg == 0) ? 0u : (bp[seg * 3 - 1] >> pre_shift);
            const uint4* xp[1] = { x_base + (b * 256 + seg * 32) / 8 };
            dot32_qtip_bf16<CodebookId, L_bits, 1>(w0, w1, w2, pre, xp, 1, s_lut, sum);
        }
    }

    float acc = sum[0];
    #pragma unroll
    for (int r = lanes / 2; r > 0; r >>= 1) {
        acc += __shfl_xor_sync(~0u, acc, r);
    }

    if (lane == 0) {
        float val = acc * sv;
        if constexpr (Down) {
            z.partial[(size_t)blockIdx.y * 768 + row] = val * wt[blockIdx.y];
        } else {
            z.inter[(size_t)blockIdx.y * I + row] = mx::act(val, clamp);
        }
    }
}

// Batched T<=4 split-hot GEMV kernel (coalesces duplicate experts across up to M=4 tokens in one weight read)
template <bool Down, int CodebookId, int L_bits, int M>
static __global__ void k_qtip_vecpair(
    const B* __restrict__ x,
    QtipPool pool,
    const mx::Tile* __restrict__ tiles,
    const float* __restrict__ wt,
    QtipWork z,
    int I, float clamp,
    const int* __restrict__ map) {

    __shared__ uint16_t s_lut[256];
    if constexpr (CodebookId == 3 || CodebookId == 4) {
        s_lut[threadIdx.x]       = pool.d_lut_bf16[threadIdx.x];
        s_lut[threadIdx.x + 128] = pool.d_lut_bf16[threadIdx.x + 128];
        __syncthreads();
    }

    const mx::Tile t = tiles[blockIdx.y];
    if (t.n <= 0) return;
    int slot = t.expert;
    if (map) {
        slot = map[slot];
        if (slot < 0) return;
    }

    constexpr int lanes = Down ? 32 : 8;
    constexpr int rpb   = 128 / lanes;
    const int row  = blockIdx.x * rpb + threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int K = Down ? I : 768;
    const int n_blocks_256 = K >> 8;

    const uint8_t* base = (slot >= 512 && pool.borrowed)
        ? (pool.borrowed + (size_t)(slot - 512) * pool.stride)
        : (pool.data + (size_t)slot * pool.stride);

    const uint32_t* W_row = reinterpret_cast<const uint32_t*>(base + (Down ? pool.off_w2 : 0))
                          + (size_t)row * (n_blocks_256 * 24);
    const __half* sv_ptr  = reinterpret_cast<const __half*>(base + (Down ? pool.off_w2_sv : pool.off_w1_sv));
    const float sv = __half2float(sv_ptr[row]);

    const uint4* x_row_base[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        int s_idx = (j < t.n) ? t.slot[j] : 0;
        x_row_base[j] = reinterpret_cast<const uint4*>(
            x + (size_t)(Down ? s_idx : (s_idx / 10)) * K);
    }

    float sum[M] = {};
    constexpr int pre_shift = 32 - (L_bits - 3);

    if constexpr (!Down) {
        const int seg = lane;
        for (int b = 0; b < n_blocks_256; ++b) {
            const uint32_t* bp = W_row + b * 24;
            uint32_t w0 = bp[seg * 3 + 0];
            uint32_t w1 = bp[seg * 3 + 1];
            uint32_t w2 = bp[seg * 3 + 2];
            uint32_t pre = (seg == 0) ? 0u : (bp[seg * 3 - 1] >> pre_shift);
            const uint4* xp[M];
            int off4 = (b * 256 + seg * 32) / 8;
            #pragma unroll
            for (int j = 0; j < M; ++j) xp[j] = x_row_base[j] + off4;
            dot32_qtip_bf16<CodebookId, L_bits, M>(w0, w1, w2, pre, xp, t.n, s_lut, sum);
        }
    } else {
        const int seg = lane & 7;
        const int b_start = lane >> 3;
        for (int b = b_start; b < n_blocks_256; b += 4) {
            const uint32_t* bp = W_row + b * 24;
            uint32_t w0 = bp[seg * 3 + 0];
            uint32_t w1 = bp[seg * 3 + 1];
            uint32_t w2 = bp[seg * 3 + 2];
            uint32_t pre = (seg == 0) ? 0u : (bp[seg * 3 - 1] >> pre_shift);
            const uint4* xp[M];
            int off4 = (b * 256 + seg * 32) / 8;
            #pragma unroll
            for (int j = 0; j < M; ++j) xp[j] = x_row_base[j] + off4;
            dot32_qtip_bf16<CodebookId, L_bits, M>(w0, w1, w2, pre, xp, t.n, s_lut, sum);
        }
    }

    #pragma unroll
    for (int j = 0; j < M; ++j) {
        if (j >= t.n) break;
        float acc = sum[j];
        #pragma unroll
        for (int r = lanes / 2; r > 0; r >>= 1) {
            acc += __shfl_xor_sync(~0u, acc, r);
        }
        if (lane == 0) {
            float val = acc * sv;
            int s_idx = t.slot[j];
            if constexpr (Down) {
                z.partial[(size_t)s_idx * 768 + row] = val * wt[s_idx];
            } else {
                z.inter[(size_t)s_idx * I + row] = mx::act(val, clamp);
            }
        }
    }
}

// Fused partial reduce for hot experts (identical to mx::sum_hot)
static __global__ void k_qtip_sum_hot(
    const float* __restrict__ partial,
    const int* __restrict__ ids,
    const int* __restrict__ map,
    float* __restrict__ y,
    int T) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 768) return;
    int t = blockIdx.y;
    float s = 0.0f;
    for (int k = 0; k < 10; ++k) {
        int e = ids[t * 10 + k];
        if (!map || map[e] >= 0) {
            s += partial[(size_t)(t * 10 + k) * 768 + c];
        }
    }
    y[(size_t)t * 768 + c] = s;
}

// Launch full split-hot MoE pass for QTIP 3.0bit (T=1..4, or arbitrary T via coalesced/split1).
// Applies had128+SU_w1 once to latent_in, runs w1 + Clamped ReLU^2, applies had128+SU_w2 to inter, runs w2 + sum_hot.
template <int CodebookId, int L_bits>
inline void split_hot_qtip_impl(
    const B* x_latent, QtipPool pool, const int* ids, const float* wt,
    QtipWork z, float* y, int T, int I, cudaStream_t stream,
    const int* map, float clamp) {

    // 1. Rotate shared latent input ONCE per token: [T, 768] -> [T, 768] (6 blocks of 128 per token)
    k_had128_su_bf16<<<T * (768 / 128), 32, 0, stream>>>(x_latent, pool.d_su_w1, z.lat_rot, 768);

    // 2. w1 + Clamped ReLU^2
    if (T == 1) {
        k_qtip_gemv_split1<false, CodebookId, L_bits><<<dim3(I / 16, 10), 128, 0, stream>>>(
            z.lat_rot, pool, ids, wt, z, I, clamp, map);
    } else if (T <= 4) {
        mx::nc_mxfp4_coalesce_v4<<<1, 64, 0, stream>>>(ids, z.tiles, T * 10);
        k_qtip_vecpair<false, CodebookId, L_bits, 4><<<dim3(I / 16, T * 10), 128, 0, stream>>>(
            z.lat_rot, pool, z.tiles, wt, z, I, clamp, map);
    } else {
        // Fallback for T > 4 (prefill hot/slab): launch split1 per (t*10) slot
        k_qtip_gemv_split1<false, CodebookId, L_bits><<<dim3(I / 16, T * 10), 128, 0, stream>>>(
            z.lat_rot, pool, ids, wt, z, I, clamp, map);
    }

    // 3. Rotate intermediate activations [T*10, I] in-place with su_w2 + had128
    k_had128_su_bf16<<<T * 10 * (I / 128), 32, 0, stream>>>(z.inter, pool.d_su_w2, z.inter, I);

    // 4. w2
    if (T == 1) {
        k_qtip_gemv_split1<true, CodebookId, L_bits><<<dim3(768 / 4, 10), 128, 0, stream>>>(
            z.inter, pool, ids, wt, z, I, clamp, map);
    } else if (T <= 4) {
        k_qtip_vecpair<true, CodebookId, L_bits, 4><<<dim3(768 / 4, T * 10), 128, 0, stream>>>(
            z.inter, pool, z.tiles, wt, z, I, clamp, map);
    } else {
        k_qtip_gemv_split1<true, CodebookId, L_bits><<<dim3(768 / 4, T * 10), 128, 0, stream>>>(
            z.inter, pool, ids, wt, z, I, clamp, map);
    }

    // 5. Reduce hot experts into y [T, 768]
    k_qtip_sum_hot<<<dim3(3, T), 256, 0, stream>>>(z.partial, ids, map, y, T);
}

template <int L_bits>
inline void split_hot_qtip_v2_impl(
    const B* x_latent, QtipPool pool, const int* ids, const float* wt,
    QtipWork z, float* y, int T, int I, cudaStream_t stream,
    const int* map, float clamp) {

    k_had128_su_bf16<<<T * (768 / 128), 32, 0, stream>>>(x_latent, pool.d_su_w1, z.lat_rot, 768);
    if (T == 1) {
        k_qtip_v2_gemv_split1<false, L_bits><<<dim3(I / 16, 10), 128, 0, stream>>>(
            z.lat_rot, pool, ids, wt, z, I, clamp, map);
    } else if (T == 2) {
        mx::nc_mxfp4_coalesce_v4<<<1, 64, 0, stream>>>(ids, z.tiles, 20);
        k_qtip_v2_vecpair<false, L_bits, 2><<<dim3(I / 16, 20), 128, 0, stream>>>(
            z.lat_rot, pool, z.tiles, wt, z, I, clamp, map);
    } else if (T == 3) {
        mx::nc_mxfp4_coalesce_v4<<<1, 64, 0, stream>>>(ids, z.tiles, 30);
        k_qtip_v2_vecpair<false, L_bits, 3><<<dim3(I / 16, 30), 128, 0, stream>>>(
            z.lat_rot, pool, z.tiles, wt, z, I, clamp, map);
    } else if (T == 4) {
        mx::nc_mxfp4_coalesce_v4<<<1, 64, 0, stream>>>(ids, z.tiles, 40);
        k_qtip_v2_vecpair<false, L_bits, 4><<<dim3(I / 16, 40), 128, 0, stream>>>(
            z.lat_rot, pool, z.tiles, wt, z, I, clamp, map);
    } else {
        k_qtip_v2_gemv_split1<false, L_bits><<<dim3(I / 16, T * 10), 128, 0, stream>>>(
            z.lat_rot, pool, ids, wt, z, I, clamp, map);
    }
    if (map) {
        k_had128_su_bf16_hot<<<T * 10 * (I / 128), 32, 0, stream>>>(z.inter, pool.d_su_w2, z.inter, ids, map, I);
    } else {
        k_had128_su_bf16<<<T * 10 * (I / 128), 32, 0, stream>>>(z.inter, pool.d_su_w2, z.inter, I);
    }
    if (T == 1) {
        k_qtip_v2_gemv_split1<true, L_bits><<<dim3(768 / 4, 10), 128, 0, stream>>>(
            z.inter, pool, ids, wt, z, I, clamp, map);
    } else if (T == 2) {
        k_qtip_v2_vecpair<true, L_bits, 2><<<dim3(768 / 4, 20), 128, 0, stream>>>(
            z.inter, pool, z.tiles, wt, z, I, clamp, map);
    } else if (T == 3) {
        k_qtip_v2_vecpair<true, L_bits, 3><<<dim3(768 / 4, 30), 128, 0, stream>>>(
            z.inter, pool, z.tiles, wt, z, I, clamp, map);
    } else if (T == 4) {
        k_qtip_v2_vecpair<true, L_bits, 4><<<dim3(768 / 4, 40), 128, 0, stream>>>(
            z.inter, pool, z.tiles, wt, z, I, clamp, map);
    } else {
        k_qtip_v2_gemv_split1<true, L_bits><<<dim3(768 / 4, T * 10), 128, 0, stream>>>(
            z.inter, pool, ids, wt, z, I, clamp, map);
    }
    k_qtip_sum_hot<<<dim3(3, T), 256, 0, stream>>>(z.partial, ids, map, y, T);
}

inline void split_hot_qtip(
    const B* x_latent, QtipPool pool, const int* ids, const float* wt,
    QtipWork z, float* y, int T, int I, cudaStream_t stream,
    const int* map, float clamp) {
    if (pool.d_slots != nullptr) {
        if (pool.L_bits == 16) split_hot_qtip_v2_impl<16>(x_latent, pool, ids, wt, z, y, T, I, stream, map, clamp);
        else                   split_hot_qtip_v2_impl<14>(x_latent, pool, ids, wt, z, y, T, I, stream, map, clamp);
        return;
    }
    if (pool.codebook_id == 1) {
        if (pool.L_bits == 16) split_hot_qtip_impl<1, 16>(x_latent, pool, ids, wt, z, y, T, I, stream, map, clamp);
        else                   split_hot_qtip_impl<1, 14>(x_latent, pool, ids, wt, z, y, T, I, stream, map, clamp);
    } else if (pool.codebook_id == 4) {
        if (pool.L_bits == 16) split_hot_qtip_impl<4, 16>(x_latent, pool, ids, wt, z, y, T, I, stream, map, clamp);
        else                   split_hot_qtip_impl<4, 14>(x_latent, pool, ids, wt, z, y, T, I, stream, map, clamp);
    } else {
        if (pool.L_bits == 16) split_hot_qtip_impl<3, 16>(x_latent, pool, ids, wt, z, y, T, I, stream, map, clamp);
        else                   split_hot_qtip_impl<3, 14>(x_latent, pool, ids, wt, z, y, T, I, stream, map, clamp);
    }
}

// Prefill slab kernel (supports tiles with up to 16 token slots in chunks of 4)
template <bool Down, int CodebookId, int L_bits>
static __global__ void k_qtip_slab_tile(
    const B* __restrict__ x,
    QtipPool pool,
    const mx::Tile* __restrict__ tiles,
    const float* __restrict__ wt,
    QtipWork z,
    int I, float clamp) {

    __shared__ uint16_t s_lut[256];
    if constexpr (CodebookId == 3 || CodebookId == 4) {
        s_lut[threadIdx.x]       = pool.d_lut_bf16[threadIdx.x];
        s_lut[threadIdx.x + 128] = pool.d_lut_bf16[threadIdx.x + 128];
        __syncthreads();
    }

    const mx::Tile t = tiles[blockIdx.y];
    if (t.n <= 0) return;
    const int slot = t.expert;

    constexpr int lanes = Down ? 32 : 8;
    constexpr int rpb   = 128 / lanes;
    const int row  = blockIdx.x * rpb + threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int K = Down ? I : 768;
    const int n_blocks_256 = K >> 8;

    const uint8_t* base = pool.data + (size_t)slot * pool.stride;
    const uint32_t* W_row = reinterpret_cast<const uint32_t*>(base + (Down ? pool.off_w2 : 0))
                          + (size_t)row * (n_blocks_256 * 24);
    const __half* sv_ptr  = reinterpret_cast<const __half*>(base + (Down ? pool.off_w2_sv : pool.off_w1_sv));
    const float sv = __half2float(sv_ptr[row]);
    constexpr int pre_shift = 32 - (L_bits - 3);

    for (int first = 0; first < t.n; first += 4) {
        const int cnt = min(4, t.n - first);
        const uint4* x_row_base[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int s_idx = (j < cnt) ? t.slot[first + j] : 0;
            x_row_base[j] = reinterpret_cast<const uint4*>(
                x + (size_t)(Down ? s_idx : (s_idx / 10)) * K);
        }
        float sum[4] = {};
        if constexpr (!Down) {
            const int seg = lane;
            for (int b = 0; b < n_blocks_256; ++b) {
                const uint32_t* bp = W_row + b * 24;
                uint32_t w0 = bp[seg * 3 + 0];
                uint32_t w1 = bp[seg * 3 + 1];
                uint32_t w2 = bp[seg * 3 + 2];
                uint32_t pre = (seg == 0) ? 0u : (bp[seg * 3 - 1] >> pre_shift);
                const uint4* xp[4];
                int off4 = (b * 256 + seg * 32) / 8;
                #pragma unroll
                for (int j = 0; j < 4; ++j) xp[j] = x_row_base[j] + off4;
                dot32_qtip_bf16<CodebookId, L_bits, 4>(w0, w1, w2, pre, xp, cnt, s_lut, sum);
            }
        } else {
            const int seg = lane & 7;
            const int b_start = lane >> 3;
            for (int b = b_start; b < n_blocks_256; b += 4) {
                const uint32_t* bp = W_row + b * 24;
                uint32_t w0 = bp[seg * 3 + 0];
                uint32_t w1 = bp[seg * 3 + 1];
                uint32_t w2 = bp[seg * 3 + 2];
                uint32_t pre = (seg == 0) ? 0u : (bp[seg * 3 - 1] >> pre_shift);
                const uint4* xp[4];
                int off4 = (b * 256 + seg * 32) / 8;
                #pragma unroll
                for (int j = 0; j < 4; ++j) xp[j] = x_row_base[j] + off4;
                dot32_qtip_bf16<CodebookId, L_bits, 4>(w0, w1, w2, pre, xp, cnt, s_lut, sum);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j >= cnt) break;
            float acc = sum[j];
            #pragma unroll
            for (int r = lanes / 2; r > 0; r >>= 1) acc += __shfl_xor_sync(~0u, acc, r);
            if (lane == 0) {
                float val = acc * sv;
                int s_idx = t.slot[first + j];
                if constexpr (Down) {
                    z.partial[(size_t)s_idx * 768 + row] = val * wt[s_idx];
                } else {
                    z.inter[(size_t)s_idx * I + row] = mx::act(val, clamp);
                }
            }
        }
    }
}

template <int CodebookId, int L_bits>
inline void slab_qtip_impl(
    const B* x_latent, QtipPool pool, const int* ids, const float* wt,
    QtipWork z, int T, int I, cudaStream_t stream, const mx::SlabMap& smap, float clamp) {
    const int cap = (T * 10 + 15) / 16 + 511;
    mx::bucket<<<1, 512, 0, stream>>>(ids, z.tiles, T * 10, cap);
    mx::slab_tiles<<<(cap + 127) / 128, 128, 0, stream>>>(z.tiles, cap, smap);
    k_had128_su_bf16<<<T * (768 / 128), 32, 0, stream>>>(x_latent, pool.d_su_w1, z.lat_rot, 768);
    k_qtip_slab_tile<false, CodebookId, L_bits><<<dim3(I / 16, cap), 128, 0, stream>>>(
        z.lat_rot, pool, z.tiles, wt, z, I, clamp);
    k_had128_su_bf16_slab<<<T * 10 * (I / 128), 32, 0, stream>>>(
        z.inter, pool.d_su_w2, z.inter, ids, smap, I);
    k_qtip_slab_tile<true, CodebookId, L_bits><<<dim3(768 / 4, cap), 128, 0, stream>>>(
        z.inter, pool, z.tiles, wt, z, I, clamp);
}

template <int L_bits>
inline void slab_qtip_v2_impl(
    const B* x_latent, QtipPool pool, const int* ids, const float* wt,
    QtipWork z, int T, int I, cudaStream_t stream, const mx::SlabMap& smap, float clamp) {
    const int cap = (T * 10 + 15) / 16 + 511;
    mx::bucket<<<1, 512, 0, stream>>>(ids, z.tiles, T * 10, cap);
    mx::slab_tiles<<<(cap + 127) / 128, 128, 0, stream>>>(z.tiles, cap, smap);
    k_had128_su_bf16<<<T * (768 / 128), 32, 0, stream>>>(x_latent, pool.d_su_w1, z.lat_rot, 768);
    k_qtip_v2_slab_tile<false, L_bits><<<dim3(I / 16, cap), 128, 0, stream>>>(
        z.lat_rot, pool, z.tiles, wt, z, I, clamp);
    k_had128_su_bf16_slab<<<T * 10 * (I / 128), 32, 0, stream>>>(
        z.inter, pool.d_su_w2, z.inter, ids, smap, I);
    k_qtip_v2_slab_tile<true, L_bits><<<dim3(768 / 4, cap), 128, 0, stream>>>(
        z.inter, pool, z.tiles, wt, z, I, clamp);
}

inline void slab_qtip(
    const B* x_latent, QtipPool pool, const int* ids, const float* wt,
    QtipWork z, int T, int I, cudaStream_t stream, const mx::SlabMap& smap, float clamp) {
    if (pool.d_slots != nullptr) {
        if (pool.L_bits == 16) slab_qtip_v2_impl<16>(x_latent, pool, ids, wt, z, T, I, stream, smap, clamp);
        else                   slab_qtip_v2_impl<14>(x_latent, pool, ids, wt, z, T, I, stream, smap, clamp);
        return;
    }
    if (pool.codebook_id == 1) {
        if (pool.L_bits == 16) slab_qtip_impl<1, 16>(x_latent, pool, ids, wt, z, T, I, stream, smap, clamp);
        else                   slab_qtip_impl<1, 14>(x_latent, pool, ids, wt, z, T, I, stream, smap, clamp);
    } else {
        if (pool.L_bits == 16) slab_qtip_impl<3, 16>(x_latent, pool, ids, wt, z, T, I, stream, smap, clamp);
        else                   slab_qtip_impl<3, 14>(x_latent, pool, ids, wt, z, T, I, stream, smap, clamp);
    }
}

template <int CodebookId, int L_bits>
inline void split_slab_add_qtip_impl(
    const B* x_latent, QtipPool pool, const int* ids, const float* wt,
    QtipWork z, float* y, int T, int I, cudaStream_t stream, const mx::SlabMap& smap, float clamp) {
    const int N = 10 * T;
    mx::coalesce_slab_v4<<<1, 64, 0, stream>>>(ids, smap, z.tiles, N);
    k_had128_su_bf16<<<T * (768 / 128), 32, 0, stream>>>(x_latent, pool.d_su_w1, z.lat_rot, 768);
    k_qtip_vecpair<false, CodebookId, L_bits, 4><<<dim3(I / 16, N), 128, 0, stream>>>(
        z.lat_rot, pool, z.tiles, wt, z, I, clamp, nullptr);
    k_had128_su_bf16_slab<<<N * (I / 128), 32, 0, stream>>>(
        z.inter, pool.d_su_w2, z.inter, ids, smap, I);
    k_qtip_vecpair<true, CodebookId, L_bits, 4><<<dim3(768 / 4, N), 128, 0, stream>>>(
        z.inter, pool, z.tiles, wt, z, I, clamp, nullptr);
    mx::reduce_slab_add<<<dim3(6, T), 128, 0, stream>>>(z.partial, y, ids, smap);
}

template <int L_bits>
inline void split_slab_add_qtip_v2_impl(
    const B* x_latent, QtipPool pool, const int* ids, const float* wt,
    QtipWork z, float* y, int T, int I, cudaStream_t stream, const mx::SlabMap& smap, float clamp) {
    const int N = 10 * T;
    mx::coalesce_slab_v4<<<1, 64, 0, stream>>>(ids, smap, z.tiles, N);
    k_had128_su_bf16<<<T * (768 / 128), 32, 0, stream>>>(x_latent, pool.d_su_w1, z.lat_rot, 768);
    k_qtip_v2_vecpair<false, L_bits, 4><<<dim3(I / 16, N), 128, 0, stream>>>(
        z.lat_rot, pool, z.tiles, wt, z, I, clamp, nullptr);
    k_had128_su_bf16_slab<<<N * (I / 128), 32, 0, stream>>>(
        z.inter, pool.d_su_w2, z.inter, ids, smap, I);
    k_qtip_v2_vecpair<true, L_bits, 4><<<dim3(768 / 4, N), 128, 0, stream>>>(
        z.inter, pool, z.tiles, wt, z, I, clamp, nullptr);
    mx::reduce_slab_add<<<dim3(6, T), 128, 0, stream>>>(z.partial, y, ids, smap);
}

inline void split_slab_add_qtip(
    const B* x_latent, QtipPool pool, const int* ids, const float* wt,
    QtipWork z, float* y, int T, int I, cudaStream_t stream, const mx::SlabMap& smap, float clamp) {
    if (pool.d_slots != nullptr) {
        if (pool.L_bits == 16) split_slab_add_qtip_v2_impl<16>(x_latent, pool, ids, wt, z, y, T, I, stream, smap, clamp);
        else                   split_slab_add_qtip_v2_impl<14>(x_latent, pool, ids, wt, z, y, T, I, stream, smap, clamp);
        return;
    }
    if (pool.codebook_id == 1) {
        if (pool.L_bits == 16) split_slab_add_qtip_impl<1, 16>(x_latent, pool, ids, wt, z, y, T, I, stream, smap, clamp);
        else                   split_slab_add_qtip_impl<1, 14>(x_latent, pool, ids, wt, z, y, T, I, stream, smap, clamp);
    } else {
        if (pool.L_bits == 16) split_slab_add_qtip_impl<3, 16>(x_latent, pool, ids, wt, z, y, T, I, stream, smap, clamp);
        else                   split_slab_add_qtip_impl<3, 14>(x_latent, pool, ids, wt, z, y, T, I, stream, smap, clamp);
    }
}

} // namespace qtip
} // namespace strata::nemochonk::sm86
