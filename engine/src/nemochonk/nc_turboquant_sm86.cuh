// engine/src/nemochonk/nc_turboquant_sm86.cuh
// Phase 3 Long-Context Engine:
//   1. TurboQuant-4 Online Vector Quantization for MQA KV Cache (ICLR 2026, arXiv:2504.19874)
//      - Deterministic Rademacher sign flip + 256-pt orthogonal Walsh-Hadamard rotation in registers
//      - Exact 16-level Lloyd-Max optimal Gaussian codebook (4-bit nibbles + 1 FP16 norm scale)
//      - 3.94x KV VRAM compression (130 B vs 512 B/tok) + 4x lower KV attention bandwidth
//   2. Quest Non-Eviction Page-Pruned DSA Indexer (ICML 2024, arXiv:2406.10774)
//      - 64-token page Min/Max metadata (rollback-exact recompute on touched pages)
//      - At >8K context, scores pages via exact upper bound -> Top-128 pages (8192 tokens) -> exact Top-2048
#pragma once

#include "nc_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cstdint>

namespace strata::nemochonk::sm86::tq4 {

using B = __nv_bfloat16;

// Exact 16-level Lloyd-Max optimal centroids for N(0, 1) (MSE = 0.009497, SQNR = 20.22 dB)
__device__ __constant__ float kLloyd4Centroids[16] = {
    -2.73259f, -2.06901f, -1.61805f, -1.25622f,
    -0.94234f, -0.65676f, -0.38805f, -0.12840f,
     0.12840f,  0.38805f,  0.65676f,  0.94234f,
     1.25622f,  1.61805f,  2.06901f,  2.73259f
};

// Exact decision midpoints between adjacent centroids (15 thresholds)
__device__ __constant__ float kLloyd4Bounds[15] = {
    -2.40080f, -1.84353f, -1.43714f, -1.09928f,
    -0.79955f, -0.52241f, -0.25823f,  0.00000f,
     0.25823f,  0.52241f,  0.79955f,  1.09928f,
     1.43714f,  1.84353f,  2.40080f
};

__device__ __forceinline__ float rademacher_sign(int idx) {
    uint32_t x = (uint32_t)idx * 0x9E3779B1u + 0x85EBCA77u;
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    x ^= x >> 12;
    return (x & 1u) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void apply_rademacher(float (&v)[8], int lane) {
    const int base = lane * 8;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        v[d] *= rademacher_sign(base + d);
    }
}

// Self-inverse orthogonal 256-point Walsh-Hadamard Transform across 32 warp lanes (8 floats/lane).
// Satisfies H_256^T = H_256 and H_256^2 = I_256.
__device__ __forceinline__ void fwht256_warp(float (&v)[8], int lane) {
    // Stage 0 (stride 1)
#pragma unroll
    for (int d = 0; d < 8; d += 2) {
        float a = v[d], b = v[d + 1];
        v[d] = a + b; v[d + 1] = a - b;
    }
    // Stage 1 (stride 2)
#pragma unroll
    for (int d = 0; d < 8; d += 4) {
        float a0 = v[d], b0 = v[d + 2];
        float a1 = v[d + 1], b1 = v[d + 3];
        v[d] = a0 + b0; v[d + 2] = a0 - b0;
        v[d + 1] = a1 + b1; v[d + 3] = a1 - b1;
    }
    // Stage 2 (stride 4)
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        float a = v[d], b = v[d + 4];
        v[d] = a + b; v[d + 4] = a - b;
    }
    // Stages 3..7 (strides 8, 16, 32, 64, 128 across warp lanes)
#pragma unroll
    for (int xor_l = 1; xor_l <= 16; xor_l <<= 1) {
        const bool hi = (lane & xor_l) != 0;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            float o = __shfl_xor_sync(~0u, v[d], xor_l);
            v[d] = hi ? (o - v[d]) : (v[d] + o);
        }
    }
    // Normalize by 1 / sqrt(256) = 1/16
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        v[d] *= 0.0625f;
    }
}

__device__ __forceinline__ uint32_t quantize_lloyd4(float x) {
    // 4-step branchless binary search over 15 thresholds -> index in [0..15]
    int lo = 0;
    if (x >= kLloyd4Bounds[7]) lo = 8;
    if (x >= kLloyd4Bounds[lo + 3]) lo += 4;
    if (x >= kLloyd4Bounds[lo + 1]) lo += 2;
    if (lo < 15 && x >= kLloyd4Bounds[lo]) lo += 1;
    return (uint32_t)lo;
}

__device__ __forceinline__ void encode_vec256_tq4(const B* src_row, uint32_t* dst_q4_row, __half* dst_scale, int lane) {
    uint4 raw = *reinterpret_cast<const uint4*>(src_row + lane * 8);
    const B* bp = reinterpret_cast<const B*>(&raw);
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        float f = float(bp[d]);
        v[d] = f;
        sq = fmaf(f, f, sq);
    }
#pragma unroll
    for (int r = 16; r; r >>= 1) sq += __shfl_xor_sync(~0u, sq, r);

    // Coordinate std of rotated vector on S^255 is ||v||_2 / sqrt(256) = sqrt(sq) / 16
    float scale = sqrtf(sq) * 0.0625f;
    float inv_scale = (scale > 1e-7f) ? (1.0f / scale) : 0.0f;

    // Forward orthogonal rotation R(v) = H_256(diag(s) * v)
    apply_rademacher(v, lane);
    fwht256_warp(v, lane);

    uint32_t packed = 0u;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        uint32_t q = quantize_lloyd4(v[d] * inv_scale);
        packed |= (q << (4 * d));
    }
    dst_q4_row[lane] = packed;
    if (lane == 0) *dst_scale = __float2half(scale);
}

static __global__ void k_kv_cache_append_tq4(const B* __restrict__ k, const B* __restrict__ v,
                                             uint32_t* __restrict__ k_q4, __half* __restrict__ k_scale,
                                             uint32_t* __restrict__ v_q4, __half* __restrict__ v_scale,
                                             int pos_start, const int* live) {
    if (live) pos_start = *live;
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    const int pos = pos_start + t;
    encode_vec256_tq4(k + (int64_t)t * 256, k_q4 + (int64_t)pos * 32, k_scale + pos, lane);
    encode_vec256_tq4(v + (int64_t)t * 256, v_q4 + (int64_t)pos * 32, v_scale + pos, lane);
}

inline void nc_kv_cache_append_tq4(const B* k, const B* v,
                                   uint32_t* k_q4, __half* k_scale,
                                   uint32_t* v_q4, __half* v_scale,
                                   int pos_start, int T, cudaStream_t stream, const int* live = nullptr) {
    if (T <= 0) return;
    k_kv_cache_append_tq4<<<T, 32, 0, stream>>>(k, v, k_q4, k_scale, v_q4, v_scale, pos_start, live);
}

// Pre-rotate Q once per query head (1 warp/head) so split_tq4 performs ZERO FWHTs and stays low-VGPR.
static __global__ void k_rotate_q_tq4(const B* __restrict__ q_in, B* __restrict__ q_rot) {
    const int h = blockIdx.x;
    const int l = threadIdx.x;
    uint4 raw = *reinterpret_cast<const uint4*>(q_in + (int64_t)h * 256 + l * 8);
    const B* bp = reinterpret_cast<const B*>(&raw);
    float v[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) v[d] = float(bp[d]);
    apply_rademacher(v, l);
    fwht256_warp(v, l);
    B* dst = q_rot + (int64_t)h * 256 + l * 8;
#pragma unroll
    for (int d = 0; d < 8; ++d) dst[d] = B(v[d]);
}

// TurboQuant-4 MQA Split-K Attention (D=256, 1 KV head, H=4/16 Q heads)
// Expects pre-rotated Q when PreRotated=true (decode T<=6, zero FWHT inside split loop!).
template <int G, int W, bool PreRotated>
static __global__ void split_tq4(const B* __restrict__ q,
                                 const uint32_t* __restrict__ k_q4, const __half* __restrict__ k_scale,
                                 const uint32_t* __restrict__ v_q4, const __half* __restrict__ v_scale,
                                 const int* __restrict__ idx, int top,
                                 float* __restrict__ o, float2* __restrict__ ml,
                                 int pos, int H, const int* live, B* __restrict__ dst = nullptr) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = kLloyd4Centroids[threadIdx.x];
    __syncthreads();

    const int l = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int b = blockIdx.x * G;
    const int S = gridDim.y;
    const int t = b / H;
    const int start = (live ? *live : pos) + 1;
    const int n = idx ? top : start + (b + G - 1) / H;

    float Q[G][8], a[G][8] = {}, m[G], s[G] = {};
#pragma unroll
    for (int j = 0; j < G; ++j) {
        uint4 raw = *reinterpret_cast<const uint4*>(q + (int64_t)(b + j) * 256 + l * 8);
        const B* bp = reinterpret_cast<const B*>(&raw);
#pragma unroll
        for (int d = 0; d < 8; ++d) Q[j][d] = float(bp[d]);
        if constexpr (!PreRotated) {
            apply_rademacher(Q[j], l);
            fwht256_warp(Q[j], l);
        }
        m[j] = -FLT_MAX;
    }

    for (int i = blockIdx.y * W + w; i < n; i += S * W) {
        int p = idx ? idx[(int64_t)t * top + i] : i;
        if (p < 0) continue;
        const uint32_t pk = k_q4[(int64_t)p * 32 + l];
        const float ks = __half2float(k_scale[p]) * 0.0625f; // fuse 1/sqrt(256) attention scale with k_scale!
        const uint32_t pv = v_q4[(int64_t)p * 32 + l];
        const float vs = __half2float(v_scale[p]);

        float K[8], V[8];
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            K[d] = s_lut[(pk >> (4 * d)) & 0xFu];
            V[d] = s_lut[(pv >> (4 * d)) & 0xFu];
        }

#pragma unroll
        for (int j = 0; j < G; ++j) {
            float x = 0.0f;
#pragma unroll
            for (int d = 0; d < 8; ++d) x = fmaf(Q[j][d], K[d], x);
#pragma unroll
            for (int r = 16; r; r >>= 1) x += __shfl_xor_sync(~0u, x, r);
            x *= ks;
            float u = fmaxf(m[j], x);
            float r = __expf(m[j] - u);
            float y = __expf(x - u);
            m[j] = u;
            s[j] = fmaf(s[j], r, y);
            const float yv = y * vs;
#pragma unroll
            for (int d = 0; d < 8; ++d) a[j][d] = fmaf(a[j][d], r, yv * V[d]);
        }
    }

    __shared__ float tmp[G][W][8][32];
    __shared__ float2 stats[G][W];
#pragma unroll
    for (int j = 0; j < G; ++j) {
        if (l == 0) stats[j][w] = make_float2(m[j], s[j]);
#pragma unroll
        for (int d = 0; d < 8; ++d) tmp[j][w][d][l] = a[j][d];
    }
    __syncthreads();

    for (int j = w; j < G; j += W) {
        float mx = -FLT_MAX, z = 0.0f, val[8] = {};
#pragma unroll
        for (int u = 0; u < W; ++u) mx = fmaxf(mx, stats[j][u].x);
#pragma unroll
        for (int u = 0; u < W; ++u) {
            float r = (stats[j][u].y > 0.0f) ? __expf(stats[j][u].x - mx) : 0.0f;
            z += stats[j][u].y * r;
#pragma unroll
            for (int d = 0; d < 8; ++d) val[d] += tmp[j][u][d][l] * r;
        }
        const int off = (b + j) * S + blockIdx.y;
        if (dst) {
            const float inv_z = z ? (1.0f / z) : 0.0f;
#pragma unroll
            for (int d = 0; d < 8; ++d) val[d] *= inv_z;
            // Inverse orthogonal rotation R^T = diag(s) * H_256
            fwht256_warp(val, l);
            apply_rademacher(val, l);
#pragma unroll
            for (int d = 0; d < 8; ++d) dst[(int64_t)off * 256 + l * 8 + d] = B(val[d]);
            continue;
        }
        if (l == 0) ml[off] = make_float2(mx, z);
#pragma unroll
        for (int d = 0; d < 8; ++d) o[(int64_t)off * 256 + l * 8 + d] = val[d];
    }
}

// 1 warp (32 lanes, 8 floats/lane) per head: merges S splits + applies inverse R^T in registers!
static __global__ void merge_tq4(const float* __restrict__ a, const float2* __restrict__ ml,
                                 B* __restrict__ out, int S) {
    const int h = blockIdx.x;
    const int l = threadIdx.x; // 0..31
    float2 st = (l < S) ? ml[(int64_t)h * S + l] : make_float2(-FLT_MAX, 0.0f);
    float mx = st.x;
#pragma unroll
    for (int r = 16; r; r >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, r));
    float u = (st.y > 0.0f) ? __expf(st.x - mx) : 0.0f;
    float sum = st.y * u;
#pragma unroll
    for (int r = 16; r; r >>= 1) sum += __shfl_xor_sync(~0u, sum, r);

    float x[8] = {};
    for (int j = 0; j < S; ++j) {
        const float wj = __shfl_sync(~0u, u, j);
        const float* base = a + ((int64_t)h * S + j) * 256 + l * 8;
#pragma unroll
        for (int d = 0; d < 8; ++d) x[d] = fmaf(base[d], wj, x[d]);
    }
    const float inv_sum = sum ? (1.0f / sum) : 0.0f;
#pragma unroll
    for (int d = 0; d < 8; ++d) x[d] *= inv_sum;

    // Inverse orthogonal rotation R^T = diag(s) * H_256
    fwht256_warp(x, l);
    apply_rademacher(x, l);

    B* dst = out + (int64_t)h * 256 + l * 8;
#pragma unroll
    for (int d = 0; d < 8; ++d) dst[d] = B(x[d]);
}

inline void nc_mqa_fast_tq4(const B* q,
                            const uint32_t* k_q4, const __half* k_scale,
                            const uint32_t* v_q4, const __half* v_scale,
                            const int* idx, int top,
                            B* out, float* a, float* ml,
                            int pos, int T, int H, cudaStream_t stream,
                            const int* live = nullptr, int S = 8) {
    if (T > 6) {
        split_tq4<4, 4, false><<<T * H / 4, 128, 0, stream>>>(
            q, k_q4, k_scale, v_q4, v_scale, idx, top, nullptr, nullptr, pos, H, live, out);
        return;
    }
    // Pre-rotate Q into `out` (free until merge_tq4 writes it), then run low-VGPR split_tq4
    k_rotate_q_tq4<<<T * H, 32, 0, stream>>>(q, out);
    auto* stats = reinterpret_cast<float2*>(ml);
    split_tq4<4, 4, true><<<dim3(T * H / 4, S), 128, 0, stream>>>(
        out, k_q4, k_scale, v_q4, v_scale, idx, top, a, stats, pos, H, live, nullptr);
    merge_tq4<<<T * H, 32, 0, stream>>>(a, stats, out, S);
}

// ============================================================================
// Quest Non-Eviction Page-Pruned DSA Indexer (Page=64, Keep=128 pages = 8192 toks)
// ============================================================================
constexpr int QUEST_PAGE = 64;
constexpr int QUEST_KEEP_PAGES = 128;   // 8,192 candidate tokens = 4x dsa_topk(2048)
constexpr int QUEST_RECENT_PAGES = 16;  // 1,024 most recent tokens always retained
constexpr int QUEST_CAND_TOKS = QUEST_KEEP_PAGES * QUEST_PAGE;

// Recompute exact Min/Max over valid tokens in each touched page (100% rollback-safe!)
static __global__ void k_quest_update_pages(const B* __restrict__ idx_k_cache,
                                            B* __restrict__ idx_k_min,
                                            B* __restrict__ idx_k_max,
                                            int page0, int valid_end) {
    const int page = page0 + blockIdx.x;
    const int d = threadIdx.x; // 0..127
    const int t0 = page * QUEST_PAGE;
    const int t1 = min(t0 + QUEST_PAGE, valid_end);
    if (t0 >= t1) return;
    float mn = FLT_MAX;
    float mx = -FLT_MAX;
    for (int j = t0; j < t1; ++j) {
        float v = float(idx_k_cache[(int64_t)j * 128 + d]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    idx_k_min[(int64_t)page * 128 + d] = B(mn);
    idx_k_max[(int64_t)page * 128 + d] = B(mx);
}

inline void quest_update_pages(const B* idx_k_cache, B* idx_k_min, B* idx_k_max,
                               int pos_start, int T, cudaStream_t stream) {
    if (T <= 0) return;
    const int valid_end = pos_start + T;
    const int p0 = pos_start / QUEST_PAGE;
    const int p1 = (valid_end - 1) / QUEST_PAGE;
    k_quest_update_pages<<<p1 - p0 + 1, 128, 0, stream>>>(idx_k_cache, idx_k_min, idx_k_max, p0, valid_end);
}

// Compute Quest exact upper bound for every page p < n_pages
static __global__ void k_quest_page_ub(const B* __restrict__ q_idx,
                                       const B* __restrict__ w_idx,
                                       const B* __restrict__ idx_k_min,
                                       const B* __restrict__ idx_k_max,
                                       float* __restrict__ page_scores,
                                       int pos_start, int n_pages, int idx_heads, float w_scale) {
    const int t = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p = blockIdx.x * 4 + wid;
    if (p >= n_pages) return;
    const int q_page = (pos_start + t) / QUEST_PAGE;
    if (p > q_page) {
        if (lane == 0) page_scores[(int64_t)t * n_pages + p] = -FLT_MAX;
        return;
    }

    const B* mn_row = idx_k_min + (int64_t)p * 128;
    const B* mx_row = idx_k_max + (int64_t)p * 128;
    const B* q_tok  = q_idx + (int64_t)t * idx_heads * 128;
    const B* w_tok  = w_idx + (int64_t)t * idx_heads;

    float mn0 = float(mn_row[lane]),      mx0 = float(mx_row[lane]);
    float mn1 = float(mn_row[lane + 32]), mx1 = float(mx_row[lane + 32]);
    float mn2 = float(mn_row[lane + 64]), mx2 = float(mx_row[lane + 64]);
    float mn3 = float(mn_row[lane + 96]), mx3 = float(mx_row[lane + 96]);

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const B* qh = q_tok + h * 128;
        float q0 = float(qh[lane]), q1 = float(qh[lane + 32]);
        float q2 = float(qh[lane + 64]), q3 = float(qh[lane + 96]);
        float dot = fmaxf(q0 * mn0, q0 * mx0)
                  + fmaxf(q1 * mn1, q1 * mx1)
                  + fmaxf(q2 * mn2, q2 * mx2)
                  + fmaxf(q3 * mn3, q3 * mx3);
#pragma unroll
        for (int r = 16; r; r >>= 1) dot += __shfl_xor_sync(~0u, dot, r);
        if (lane == 0) {
            float wh = float(w_tok[h]) * w_scale;
            if (wh > 0.0f) total = fmaf(wh, fmaxf(0.0f, dot), total);
        }
    }
    if (lane == 0) page_scores[(int64_t)t * n_pages + p] = total;
}

__device__ __forceinline__ uint32_t q_ord_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Select QUEST_KEEP_PAGES = 128 pages per token: always keeps recent 16 pages + Top-112 older pages
static __global__ void k_quest_select_pages(const float* __restrict__ page_scores,
                                            int32_t* __restrict__ out_pages,
                                            int pos_start, int n_pages) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int q_page = (pos_start + t) / QUEST_PAGE;
    const int valid_pages = min(n_pages, q_page + 1);
    const int recent_start = max(0, valid_pages - QUEST_RECENT_PAGES);
    const int n_recent = valid_pages - recent_start;
    const int need_old = QUEST_KEEP_PAGES - n_recent;
    int32_t* dst = out_pages + (int64_t)t * QUEST_KEEP_PAGES;
    const float* srow = page_scores + (int64_t)t * n_pages;

    if (valid_pages <= QUEST_KEEP_PAGES) {
        for (int i = tid; i < QUEST_KEEP_PAGES; i += blockDim.x)
            dst[i] = (i < valid_pages) ? i : -1;
        return;
    }

    // Write recent pages into tail slots [need_old .. QUEST_KEEP_PAGES-1]
    for (int i = tid; i < n_recent; i += blockDim.x)
        dst[need_old + i] = recent_start + i;

    // 4-pass 8-bit radix threshold over [0 .. recent_start) to pick Top-`need_old` older pages
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_rem, s_cnt;
    if (tid == 0) { s_prefix = 0u; s_rem = (uint32_t)need_old; s_cnt = 0u; }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t pfx = s_prefix;
        for (int p = tid; p < recent_start; p += blockDim.x) {
            uint32_t o = q_ord_u32(srow[p]);
            if ((o & mask) == pfx) atomicAdd(&hist[(o >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t b = 255u;
            for (int k = 255; k >= 0; --k) {
                uint32_t c = hist[k];
                if (c >= rem) { b = (uint32_t)k; break; }
                rem -= c;
            }
            s_prefix = pfx | (b << shift);
            s_rem = rem;
        }
        __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    for (int p = tid; p < recent_start; p += blockDim.x) {
        if (q_ord_u32(srow[p]) > thresh) {
            uint32_t pos = atomicAdd(&s_cnt, 1u);
            if ((int)pos < need_old) dst[pos] = p;
        }
    }
    __syncthreads();
    for (int p = tid; p < recent_start; p += blockDim.x) {
        if (q_ord_u32(srow[p]) == thresh) {
            uint32_t pos = atomicAdd(&s_cnt, 1u);
            if ((int)pos < need_old) dst[pos] = p;
        }
    }
}

// Exact DSA scoring ONLY on the 128 selected pages (8,192 candidate tokens instead of 64K-128K!)
static __global__ void k_quest_fine_scores(const B* __restrict__ q_idx,
                                           const B* __restrict__ w_idx,
                                           const B* __restrict__ idx_k_cache,
                                           const int32_t* __restrict__ sel_pages,
                                           float* __restrict__ cand_scores,
                                           int32_t* __restrict__ cand_ids,
                                           int pos_start, int idx_heads, float w_scale) {
    const int t = blockIdx.y;
    const int q_pos = pos_start + t;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cid = blockIdx.x * 4 + wid; // 0..8191
    if (cid >= QUEST_CAND_TOKS) return;

    const int pg = sel_pages[(int64_t)t * QUEST_KEEP_PAGES + (cid / QUEST_PAGE)];
    const int j = (pg >= 0) ? (pg * QUEST_PAGE + (cid % QUEST_PAGE)) : -1;
    if (j < 0 || j > q_pos) {
        if (lane == 0) {
            cand_scores[(int64_t)t * QUEST_CAND_TOKS + cid] = -FLT_MAX;
            cand_ids[(int64_t)t * QUEST_CAND_TOKS + cid] = -1;
        }
        return;
    }

    const B* k_row = idx_k_cache + (int64_t)j * 128;
    const B* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const B* w_tok = w_idx + (int64_t)t * idx_heads;

    float k0 = float(k_row[lane]),      k1 = float(k_row[lane + 32]);
    float k2 = float(k_row[lane + 64]), k3 = float(k_row[lane + 96]);

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const B* qh = q_tok + h * 128;
        float dot = float(qh[lane])      * k0
                  + float(qh[lane + 32]) * k1
                  + float(qh[lane + 64]) * k2
                  + float(qh[lane + 96]) * k3;
#pragma unroll
        for (int r = 16; r; r >>= 1) dot += __shfl_xor_sync(~0u, dot, r);
        if (lane == 0) {
            float wh = float(w_tok[h]) * w_scale;
            total = fmaf(wh, fmaxf(0.0f, dot), total);
        }
    }
    if (lane == 0) {
        cand_scores[(int64_t)t * QUEST_CAND_TOKS + cid] = total;
        cand_ids[(int64_t)t * QUEST_CAND_TOKS + cid] = j;
    }
}

// Fast radix Top-K over compact 8,192 candidates -> scatters original token IDs into topk_out
static __global__ void k_quest_compact_topk(const float* __restrict__ cand_scores,
                                            const int32_t* __restrict__ cand_ids,
                                            int32_t* __restrict__ topk_out,
                                            int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* srow = cand_scores + (int64_t)t * QUEST_CAND_TOKS;
    const int32_t* irow = cand_ids + (int64_t)t * QUEST_CAND_TOKS;
    int32_t* dst = topk_out + (int64_t)t * topk;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_rem, s_cnt;
    if (tid == 0) { s_prefix = 0u; s_rem = (uint32_t)topk; s_cnt = 0u; }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t pfx = s_prefix;
        for (int c = tid; c < QUEST_CAND_TOKS; c += blockDim.x) {
            uint32_t o = q_ord_u32(srow[c]);
            if ((o & mask) == pfx) atomicAdd(&hist[(o >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t b = 255u;
            for (int k = 255; k >= 0; --k) {
                uint32_t c = hist[k];
                if (c >= rem) { b = (uint32_t)k; break; }
                rem -= c;
            }
            s_prefix = pfx | (b << shift);
            s_rem = rem;
        }
        __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    for (int c = tid; c < QUEST_CAND_TOKS; c += blockDim.x) {
        if (q_ord_u32(srow[c]) > thresh) {
            uint32_t pos = atomicAdd(&s_cnt, 1u);
            if ((int)pos < topk) dst[pos] = irow[c];
        }
    }
    __syncthreads();
    for (int c = tid; c < QUEST_CAND_TOKS; c += blockDim.x) {
        if (q_ord_u32(srow[c]) == thresh) {
            uint32_t pos = atomicAdd(&s_cnt, 1u);
            if ((int)pos < topk) dst[pos] = irow[c];
        }
    }
}

inline void quest_dsa_indexer_topk(const B* q_idx, const B* w_idx,
                                   const B* idx_k_cache, const B* idx_k_min, const B* idx_k_max,
                                   float* score_scratch, int32_t* page_scratch, int32_t* cand_id_scratch,
                                   int32_t* topk_out,
                                   int pos_start, int T, int idx_heads, int idx_dim, int topk,
                                   cudaStream_t stream) {
    const int n_pages = (pos_start + T + QUEST_PAGE - 1) / QUEST_PAGE;
    const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    k_quest_page_ub<<<dim3((n_pages + 3) / 4, T), 128, 0, stream>>>(
        q_idx, w_idx, idx_k_min, idx_k_max, score_scratch, pos_start, n_pages, idx_heads, w_scale);
    k_quest_select_pages<<<T, 256, 0, stream>>>(score_scratch, page_scratch, pos_start, n_pages);
    k_quest_fine_scores<<<dim3(QUEST_CAND_TOKS / 4, T), 128, 0, stream>>>(
        q_idx, w_idx, idx_k_cache, page_scratch, score_scratch, cand_id_scratch, pos_start, idx_heads, w_scale);
    k_quest_compact_topk<<<T, 256, 0, stream>>>(score_scratch, cand_id_scratch, topk_out, topk);
}

// ============================================================================
// Phase 3 Step 8: IndexServe Symmetric INT8 K_index Quantization (arXiv:2611.41127)
// Halves K_index VRAM (256 B/tok -> 130 B/tok) and doubles indexer HBM throughput.
// Also supports zero-copy mapped Host-RAM pointers for page-level Host offload.
// ============================================================================
static __global__ void k_idx_k_cache_append_q8(const B* __restrict__ k_idx,
                                               int8_t* __restrict__ idx_k_q8,
                                               __half* __restrict__ idx_k_scale,
                                               int pos_start, int T, const int* live) {
    if (live) pos_start = *live;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int lane = threadIdx.x; // 0..31, 4 elements/lane = 128 dims
    const B* src = k_idx + (int64_t)t * 128;
    const float v0 = float(src[lane]);
    const float v1 = float(src[lane + 32]);
    const float v2 = float(src[lane + 64]);
    const float v3 = float(src[lane + 96]);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int r = 16; r; r >>= 1) amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, r));
    const __half h_scale = __float2half(fmaxf(amax / 127.0f, 6.2e-5f));
    const float inv_s = 1.0f / __half2float(h_scale);
    const int dst_pos = pos_start + t;
    if (lane == 0) idx_k_scale[dst_pos] = h_scale;
    int8_t* dst = idx_k_q8 + (int64_t)dst_pos * 128;
    auto qclamp = [&](float x) -> int8_t {
        int q = __float2int_rn(x * inv_s);
        return (int8_t)max(-127, min(127, q));
    };
    dst[lane]      = qclamp(v0);
    dst[lane + 32] = qclamp(v1);
    dst[lane + 64] = qclamp(v2);
    dst[lane + 96] = qclamp(v3);
}

inline void idx_k_cache_append_q8(const B* k_idx, int8_t* idx_k_q8, __half* idx_k_scale,
                                  int pos_start, int T, cudaStream_t stream, const int* live = nullptr) {
    if (T <= 0) return;
    k_idx_k_cache_append_q8<<<T, 32, 0, stream>>>(k_idx, idx_k_q8, idx_k_scale, pos_start, T, live);
}

// Full-context DSA indexer scores directly from IndexServe INT8 K_index
static __global__ void k_dsa_indexer_scores_q8(const B* __restrict__ q_idx,
                                               const B* __restrict__ w_idx,
                                               const int8_t* __restrict__ idx_k_q8,
                                               const __half* __restrict__ idx_k_scale,
                                               float* __restrict__ scores,
                                               int pos_start, int score_stride, int idx_heads, float w_scale,
                                               const int* live) {
    if (live) pos_start = *live;
    const int t = blockIdx.y;
    const int q_pos = pos_start + t;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + wid;
    if (j > q_pos) return;

    const float sc = __half2float(idx_k_scale[j]);
    const int8_t* k_row = idx_k_q8 + (int64_t)j * 128;
    const B* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const B* w_tok = w_idx + (int64_t)t * idx_heads;

    const float k0 = (float)k_row[lane]      * sc;
    const float k1 = (float)k_row[lane + 32] * sc;
    const float k2 = (float)k_row[lane + 64] * sc;
    const float k3 = (float)k_row[lane + 96] * sc;

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const B* qh = q_tok + h * 128;
        float dot = float(qh[lane])      * k0
                  + float(qh[lane + 32]) * k1
                  + float(qh[lane + 64]) * k2
                  + float(qh[lane + 96]) * k3;
#pragma unroll
        for (int r = 16; r; r >>= 1) dot += __shfl_xor_sync(~0u, dot, r);
        if (lane == 0) {
            const float wh = float(w_tok[h]) * w_scale;
            total = fmaf(wh, fmaxf(0.0f, dot), total);
        }
    }
    if (lane == 0) scores[(int64_t)t * score_stride + j] = total;
}

inline void dsa_indexer_scores_q8(const B* q_idx, const B* w_idx,
                                  const int8_t* idx_k_q8, const __half* idx_k_scale,
                                  float* scores, int pos_start, int T, int score_stride,
                                  int idx_heads, float w_scale, cudaStream_t stream, const int* live = nullptr) {
    dim3 grid((score_stride + 3) / 4, T);
    k_dsa_indexer_scores_q8<<<grid, 128, 0, stream>>>(
        q_idx, w_idx, idx_k_q8, idx_k_scale, scores, pos_start, score_stride, idx_heads, w_scale, live);
}

} // namespace strata::nemochonk::sm86::tq4
