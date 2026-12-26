// engine/src/nemochonk/nc_lsa_indexserve.cuh
// Phase 3 Step 8: LongCat Sparse Attention (LSA-16) + IndexServe K_index GPU kernels.
// Split from nc_hip_dsa_opt.cuh so core DSA Prefill/Decode stays isolated.
#pragma once

#include "nc_hip_dsa_opt.cuh"
#include <cuda_fp16.h>

namespace strata::nemochonk::hip_dsa {

// ============================================================================
// 5. Phase 3 Step 8: LongCat Sparse Attention / LSA (arXiv:2608.01662)
//    16-token fine-grained conservative INT8 page envelopes + exact pos/neg upper bound
//    Pinned Sink [0..sink-1] + 2-Stage Coarse/Fine Distant + Pinned SWA [q_pos-swa+1..q_pos]
//    Merged into topk unique causal indices for online-softmax MQA attention.
//    Supports both BF16 and IndexServe INT8 K_index (VRAM or mapped Host-RAM).
// ============================================================================
constexpr int LSA_PAGE       = 16;                        // 4x finer than 64-tok Quest boxes -> eliminates needle page eviction
constexpr int LSA_KEEP_PAGES = 512;                       // 512 * 16 = 8,192 distant candidate tokens (~5.8x distant topk)
constexpr int LSA_CAND_TOKS  = LSA_KEEP_PAGES * LSA_PAGE;

// Update 16-token conservative INT8 envelopes from BF16 K_index (floor on min, ceil on max => strict superset)
static __global__ void k_lsa_update_pages_bf16(const __nv_bfloat16* __restrict__ idx_k_cache,
                                               int8_t* __restrict__ lsa_min_q8,
                                               int8_t* __restrict__ lsa_max_q8,
                                               __half* __restrict__ lsa_env_scale,
                                               int page0, int valid_end) {
    const int page = page0 + blockIdx.x;
    const int d = threadIdx.x; // 0..127
    const int lane = d & 31;
    const int wid = d >> 5;
    const int t0 = page * LSA_PAGE;
    const int t1 = min(t0 + LSA_PAGE, valid_end);
    if (t0 >= t1) return;

    float mn = 3.402823466e+38f;
    float mx = -3.402823466e+38f;
    for (int j = t0; j < t1; ++j) {
        const float v = __bfloat162float(idx_k_cache[(int64_t)j * 128 + d]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    float amax = fmaxf(fabsf(mn), fabsf(mx));
    #pragma unroll
    for (int r = 16; r; r >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, r));
    __shared__ float s_wmax[4];
    if (lane == 0) s_wmax[wid] = amax;
    __syncthreads();
    const float p_amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    const __half h_sc = __float2half(fmaxf(p_amax / 127.0f, 6.2e-5f));
    const float inv_sc = 1.0f / __half2float(h_sc);
    if (d == 0) lsa_env_scale[page] = h_sc;
    const int q_mn = max(-127, min(127, (int)floorf(mn * inv_sc)));
    const int q_mx = max(-127, min(127, (int)ceilf(mx * inv_sc)));
    lsa_min_q8[(int64_t)page * 128 + d] = (int8_t)q_mn;
    lsa_max_q8[(int64_t)page * 128 + d] = (int8_t)q_mx;
}

inline void lsa_update_pages_bf16(const __nv_bfloat16* idx_k_cache,
                                  int8_t* lsa_min_q8, int8_t* lsa_max_q8, __half* lsa_env_scale,
                                  int pos_start, int T, cudaStream_t stream) {
    if (T <= 0) return;
    const int valid_end = pos_start + T;
    const int p0 = pos_start / LSA_PAGE;
    const int p1 = (valid_end - 1) / LSA_PAGE;
    k_lsa_update_pages_bf16<<<p1 - p0 + 1, 128, 0, stream>>>(
        idx_k_cache, lsa_min_q8, lsa_max_q8, lsa_env_scale, p0, valid_end);
}

// Update 16-token conservative INT8 envelopes from INT8 K_index (VRAM or mapped Host-RAM)
static __global__ void k_lsa_update_pages_q8(const int8_t* __restrict__ idx_k_q8,
                                             const __half* __restrict__ idx_k_scale,
                                             int8_t* __restrict__ lsa_min_q8,
                                             int8_t* __restrict__ lsa_max_q8,
                                             __half* __restrict__ lsa_env_scale,
                                             int page0, int valid_end) {
    const int page = page0 + blockIdx.x;
    const int d = threadIdx.x; // 0..127
    const int lane = d & 31;
    const int wid = d >> 5;
    const int t0 = page * LSA_PAGE;
    const int t1 = min(t0 + LSA_PAGE, valid_end);
    if (t0 >= t1) return;

    float mn = 3.402823466e+38f;
    float mx = -3.402823466e+38f;
    for (int j = t0; j < t1; ++j) {
        const float sc = __half2float(idx_k_scale[j]);
        const float v = (float)idx_k_q8[(int64_t)j * 128 + d] * sc;
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    float amax = fmaxf(fabsf(mn), fabsf(mx));
    #pragma unroll
    for (int r = 16; r; r >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, r));
    __shared__ float s_wmax[4];
    if (lane == 0) s_wmax[wid] = amax;
    __syncthreads();
    const float p_amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    const __half h_sc = __float2half(fmaxf(p_amax / 127.0f, 6.2e-5f));
    const float inv_sc = 1.0f / __half2float(h_sc);
    if (d == 0) lsa_env_scale[page] = h_sc;
    const int q_mn = max(-127, min(127, (int)floorf(mn * inv_sc)));
    const int q_mx = max(-127, min(127, (int)ceilf(mx * inv_sc)));
    lsa_min_q8[(int64_t)page * 128 + d] = (int8_t)q_mn;
    lsa_max_q8[(int64_t)page * 128 + d] = (int8_t)q_mx;
}

inline void lsa_update_pages_q8(const int8_t* idx_k_q8, const __half* idx_k_scale,
                                int8_t* lsa_min_q8, int8_t* lsa_max_q8, __half* lsa_env_scale,
                                int pos_start, int T, cudaStream_t stream) {
    if (T <= 0) return;
    const int valid_end = pos_start + T;
    const int p0 = pos_start / LSA_PAGE;
    const int p1 = (valid_end - 1) / LSA_PAGE;
    k_lsa_update_pages_q8<<<p1 - p0 + 1, 128, 0, stream>>>(
        idx_k_q8, idx_k_scale, lsa_min_q8, lsa_max_q8, lsa_env_scale, p0, valid_end);
}

// Exact upper bound over 16-token INT8 envelopes, handling BOTH wh > 0 (dot_ub) and wh < 0 (dot_lb)!
static __global__ void k_lsa_page_ub_q8(const __nv_bfloat16* __restrict__ q_idx,
                                        const __nv_bfloat16* __restrict__ w_idx,
                                        const int8_t* __restrict__ lsa_min_q8,
                                        const int8_t* __restrict__ lsa_max_q8,
                                        const __half* __restrict__ lsa_env_scale,
                                        float* __restrict__ page_scores,
                                        int pos_start, int n_pages, int sink_tokens, int swa_tokens,
                                        int idx_heads, float w_scale) {
    const int t = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p = blockIdx.x * 4 + wid;
    if (p >= n_pages) return;

    const int q_pos = pos_start + t;
    const int dist_start = sink_tokens;
    const int dist_end = max(dist_start, q_pos + 1 - swa_tokens);
    const int p_t0 = p * LSA_PAGE;
    const int p_t1 = p_t0 + LSA_PAGE;
    if (p_t1 <= dist_start || p_t0 >= dist_end) {
        if (lane == 0) page_scores[(int64_t)t * n_pages + p] = -3.402823466e+38f;
        return;
    }

    const float sc = __half2float(lsa_env_scale[p]);
    const int8_t* mn_row = lsa_min_q8 + (int64_t)p * 128;
    const int8_t* mx_row = lsa_max_q8 + (int64_t)p * 128;
    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;

    const float mn0 = (float)mn_row[lane]      * sc, mx0 = (float)mx_row[lane]      * sc;
    const float mn1 = (float)mn_row[lane + 32] * sc, mx1 = (float)mx_row[lane + 32] * sc;
    const float mn2 = (float)mn_row[lane + 64] * sc, mx2 = (float)mx_row[lane + 64] * sc;
    const float mn3 = (float)mn_row[lane + 96] * sc, mx3 = (float)mx_row[lane + 96] * sc;

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const __nv_bfloat16* qh = q_tok + h * 128;
        const float q0 = __bfloat162float(qh[lane]);
        const float q1 = __bfloat162float(qh[lane + 32]);
        const float q2 = __bfloat162float(qh[lane + 64]);
        const float q3 = __bfloat162float(qh[lane + 96]);
        const float p0a = q0 * mn0, p0b = q0 * mx0;
        const float p1a = q1 * mn1, p1b = q1 * mx1;
        const float p2a = q2 * mn2, p2b = q2 * mx2;
        const float p3a = q3 * mn3, p3b = q3 * mx3;
        float dot_ub = fmaxf(p0a, p0b) + fmaxf(p1a, p1b) + fmaxf(p2a, p2b) + fmaxf(p3a, p3b);
        float dot_lb = fminf(p0a, p0b) + fminf(p1a, p1b) + fminf(p2a, p2b) + fminf(p3a, p3b);
        #pragma unroll
        for (int r = 16; r; r >>= 1) {
            dot_ub += __shfl_xor_sync(0xffffffffu, dot_ub, r);
            dot_lb += __shfl_xor_sync(0xffffffffu, dot_lb, r);
        }
        if (lane == 0) {
            const float wh = __bfloat162float(w_tok[h]) * w_scale;
            if (wh > 0.0f)      total = fmaf(wh, fmaxf(0.0f, dot_ub), total);
            else if (wh < 0.0f) total = fmaf(wh, fmaxf(0.0f, dot_lb), total);
        }
    }
    if (lane == 0) page_scores[(int64_t)t * n_pages + p] = total;
}

static __global__ void k_lsa_select_pages(const float* __restrict__ page_scores,
                                          int32_t* __restrict__ out_pages,
                                          int pos_start, int n_pages, int sink_tokens, int swa_tokens) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int q_pos = pos_start + t;
    const int dist_start = sink_tokens;
    const int dist_end = max(dist_start, q_pos + 1 - swa_tokens);
    int32_t* dst = out_pages + (int64_t)t * LSA_KEEP_PAGES;
    const float* srow = page_scores + (int64_t)t * n_pages;

    if (dist_end <= dist_start) {
        for (int i = tid; i < LSA_KEEP_PAGES; i += blockDim.x) dst[i] = -1;
        return;
    }
    const int p_first = dist_start / LSA_PAGE;
    const int p_last  = min(n_pages - 1, (dist_end - 1) / LSA_PAGE);
    const int n_dist_pages = p_last - p_first + 1;

    if (n_dist_pages <= LSA_KEEP_PAGES) {
        for (int i = tid; i < LSA_KEEP_PAGES; i += blockDim.x)
            dst[i] = (i < n_dist_pages) ? (p_first + i) : -1;
        return;
    }

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_rem, s_cnt;
    if (tid == 0) { s_prefix = 0u; s_rem = (uint32_t)LSA_KEEP_PAGES; s_cnt = 0u; }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t pfx = s_prefix;
        for (int p = p_first + tid; p <= p_last; p += blockDim.x) {
            const uint32_t o = ord_u32(srow[p]);
            if ((o & mask) == pfx) atomicAdd(&hist[(o >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t b = 255u;
            for (int k = 255; k >= 0; --k) {
                const uint32_t c = hist[k];
                if (c >= rem) { b = (uint32_t)k; break; }
                rem -= c;
            }
            s_prefix = pfx | (b << shift);
            s_rem = rem;
        }
        __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    for (int p = p_first + tid; p <= p_last; p += blockDim.x) {
        if (ord_u32(srow[p]) > thresh) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if ((int)pos < LSA_KEEP_PAGES) dst[pos] = p;
        }
    }
    __syncthreads();
    for (int p = p_first + tid; p <= p_last; p += blockDim.x) {
        if (ord_u32(srow[p]) == thresh) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if ((int)pos < LSA_KEEP_PAGES) dst[pos] = p;
        }
    }
}

static __global__ void k_lsa_fine_scores_bf16(const __nv_bfloat16* __restrict__ q_idx,
                                              const __nv_bfloat16* __restrict__ w_idx,
                                              const __nv_bfloat16* __restrict__ idx_k_cache,
                                              const int32_t* __restrict__ sel_pages,
                                              float* __restrict__ cand_scores,
                                              int32_t* __restrict__ cand_ids,
                                              int pos_start, int sink_tokens, int swa_tokens,
                                              int idx_heads, float w_scale) {
    const int t = blockIdx.y;
    const int q_pos = pos_start + t;
    const int dist_start = sink_tokens;
    const int dist_end = max(dist_start, q_pos + 1 - swa_tokens);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cid = blockIdx.x * 4 + wid;
    if (cid >= LSA_CAND_TOKS) return;

    const int pg = sel_pages[(int64_t)t * LSA_KEEP_PAGES + (cid / LSA_PAGE)];
    const int j = (pg >= 0) ? (pg * LSA_PAGE + (cid % LSA_PAGE)) : -1;
    if (j < dist_start || j >= dist_end) {
        if (lane == 0) {
            cand_scores[(int64_t)t * LSA_CAND_TOKS + cid] = -3.402823466e+38f;
            cand_ids[(int64_t)t * LSA_CAND_TOKS + cid] = -1;
        }
        return;
    }

    const __nv_bfloat16* k_row = idx_k_cache + (int64_t)j * 128;
    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;

    const float k0 = __bfloat162float(k_row[lane]);
    const float k1 = __bfloat162float(k_row[lane + 32]);
    const float k2 = __bfloat162float(k_row[lane + 64]);
    const float k3 = __bfloat162float(k_row[lane + 96]);

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const __nv_bfloat16* qh = q_tok + h * 128;
        float dot = __bfloat162float(qh[lane])      * k0
                  + __bfloat162float(qh[lane + 32]) * k1
                  + __bfloat162float(qh[lane + 64]) * k2
                  + __bfloat162float(qh[lane + 96]) * k3;
        #pragma unroll
        for (int r = 16; r; r >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, r);
        if (lane == 0) {
            const float wh = __bfloat162float(w_tok[h]) * w_scale;
            total = fmaf(wh, fmaxf(0.0f, dot), total);
        }
    }
    if (lane == 0) {
        cand_scores[(int64_t)t * LSA_CAND_TOKS + cid] = total;
        cand_ids[(int64_t)t * LSA_CAND_TOKS + cid] = j;
    }
}

static __global__ void k_lsa_fine_scores_q8(const __nv_bfloat16* __restrict__ q_idx,
                                            const __nv_bfloat16* __restrict__ w_idx,
                                            const int8_t* __restrict__ idx_k_q8,
                                            const __half* __restrict__ idx_k_scale,
                                            const int32_t* __restrict__ sel_pages,
                                            float* __restrict__ cand_scores,
                                            int32_t* __restrict__ cand_ids,
                                            int pos_start, int sink_tokens, int swa_tokens,
                                            int idx_heads, float w_scale) {
    const int t = blockIdx.y;
    const int q_pos = pos_start + t;
    const int dist_start = sink_tokens;
    const int dist_end = max(dist_start, q_pos + 1 - swa_tokens);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cid = blockIdx.x * 4 + wid;
    if (cid >= LSA_CAND_TOKS) return;

    const int pg = sel_pages[(int64_t)t * LSA_KEEP_PAGES + (cid / LSA_PAGE)];
    const int j = (pg >= 0) ? (pg * LSA_PAGE + (cid % LSA_PAGE)) : -1;
    if (j < dist_start || j >= dist_end) {
        if (lane == 0) {
            cand_scores[(int64_t)t * LSA_CAND_TOKS + cid] = -3.402823466e+38f;
            cand_ids[(int64_t)t * LSA_CAND_TOKS + cid] = -1;
        }
        return;
    }

    const float sc = __half2float(idx_k_scale[j]);
    const int8_t* k_row = idx_k_q8 + (int64_t)j * 128;
    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;

    const float k0 = (float)k_row[lane]      * sc;
    const float k1 = (float)k_row[lane + 32] * sc;
    const float k2 = (float)k_row[lane + 64] * sc;
    const float k3 = (float)k_row[lane + 96] * sc;

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const __nv_bfloat16* qh = q_tok + h * 128;
        float dot = __bfloat162float(qh[lane])      * k0
                  + __bfloat162float(qh[lane + 32]) * k1
                  + __bfloat162float(qh[lane + 64]) * k2
                  + __bfloat162float(qh[lane + 96]) * k3;
        #pragma unroll
        for (int r = 16; r; r >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, r);
        if (lane == 0) {
            const float wh = __bfloat162float(w_tok[h]) * w_scale;
            total = fmaf(wh, fmaxf(0.0f, dot), total);
        }
    }
    if (lane == 0) {
        cand_scores[(int64_t)t * LSA_CAND_TOKS + cid] = total;
        cand_ids[(int64_t)t * LSA_CAND_TOKS + cid] = j;
    }
}

// Merge pinned Sink [0..sink-1] + Top-(topk-sink-swa) distant + pinned SWA [q_pos-swa+1..q_pos]
static __global__ void k_lsa_merge_topk(const float* __restrict__ cand_scores,
                                        const int32_t* __restrict__ cand_ids,
                                        int32_t* __restrict__ topk_out,
                                        int pos_start, int sink_tokens, int swa_tokens, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int q_pos = pos_start + t;
    const int kv_len = q_pos + 1;
    int32_t* dst = topk_out + (int64_t)t * topk;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += blockDim.x) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const int n_sink = min(sink_tokens, topk / 4);
    const int swa_start = max(n_sink, kv_len - min(swa_tokens, topk / 2));
    const int n_swa = kv_len - swa_start;
    const int need_dist = topk - n_sink - n_swa;

    // 1. Pinned head sink tokens
    for (int i = tid; i < n_sink; i += blockDim.x) dst[i] = i;
    // 2. Pinned recent SWA tokens
    for (int i = tid; i < n_swa; i += blockDim.x) dst[n_sink + need_dist + i] = swa_start + i;
    if (need_dist <= 0) return;

    // 3. 4-pass radix Top-need_dist over distant candidates into dst[n_sink .. n_sink + need_dist - 1]
    const float* srow = cand_scores + (int64_t)t * LSA_CAND_TOKS;
    const int32_t* irow = cand_ids + (int64_t)t * LSA_CAND_TOKS;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_rem, s_cnt;
    if (tid == 0) { s_prefix = 0u; s_rem = (uint32_t)need_dist; s_cnt = 0u; }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t pfx = s_prefix;
        for (int c = tid; c < LSA_CAND_TOKS; c += blockDim.x) {
            const uint32_t o = ord_u32(srow[c]);
            if ((o & mask) == pfx) atomicAdd(&hist[(o >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t b = 255u;
            for (int k = 255; k >= 0; --k) {
                const uint32_t c = hist[k];
                if (c >= rem) { b = (uint32_t)k; break; }
                rem -= c;
            }
            s_prefix = pfx | (b << shift);
            s_rem = rem;
        }
        __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    for (int c = tid; c < LSA_CAND_TOKS; c += blockDim.x) {
        if (irow[c] >= 0 && ord_u32(srow[c]) > thresh) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if ((int)pos < need_dist) dst[n_sink + pos] = irow[c];
        }
    }
    __syncthreads();
    for (int c = tid; c < LSA_CAND_TOKS; c += blockDim.x) {
        if (irow[c] >= 0 && ord_u32(srow[c]) == thresh) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if ((int)pos < need_dist) dst[n_sink + pos] = irow[c];
        }
    }
    __syncthreads();
    // Safety fill if fewer valid distant candidates than need_dist (should not happen when kv_len > topk)
    for (int i = (int)s_cnt + tid; i < need_dist; i += blockDim.x) {
        dst[n_sink + i] = -1;
    }
}

inline void lsa_dsa_indexer_topk_bf16(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                      const __nv_bfloat16* idx_k_cache,
                                      const int8_t* lsa_min_q8, const int8_t* lsa_max_q8,
                                      const __half* lsa_env_scale,
                                      float* score_scratch, int32_t* page_scratch, int32_t* cand_id_scratch,
                                      int32_t* topk_out,
                                      int pos_start, int T, int sink_tokens, int swa_tokens,
                                      int idx_heads, int idx_dim, int topk, cudaStream_t stream) {
    const int n_pages = (pos_start + T + LSA_PAGE - 1) / LSA_PAGE;
    const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    const int eff_sink = max(0, min(sink_tokens, topk / 4));
    const int eff_swa  = max(0, min(swa_tokens, topk / 2));
    k_lsa_page_ub_q8<<<dim3((n_pages + 3) / 4, T), 128, 0, stream>>>(
        q_idx, w_idx, lsa_min_q8, lsa_max_q8, lsa_env_scale,
        score_scratch, pos_start, n_pages, eff_sink, eff_swa, idx_heads, w_scale);
    k_lsa_select_pages<<<T, 256, 0, stream>>>(score_scratch, page_scratch, pos_start, n_pages, eff_sink, eff_swa);
    k_lsa_fine_scores_bf16<<<dim3(LSA_CAND_TOKS / 4, T), 128, 0, stream>>>(
        q_idx, w_idx, idx_k_cache, page_scratch, score_scratch, cand_id_scratch,
        pos_start, eff_sink, eff_swa, idx_heads, w_scale);
    k_lsa_merge_topk<<<T, 256, 0, stream>>>(score_scratch, cand_id_scratch, topk_out,
                                            pos_start, eff_sink, eff_swa, topk);
}

inline void lsa_dsa_indexer_topk_q8(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                    const int8_t* idx_k_q8, const __half* idx_k_scale,
                                    const int8_t* lsa_min_q8, const int8_t* lsa_max_q8,
                                    const __half* lsa_env_scale,
                                    float* score_scratch, int32_t* page_scratch, int32_t* cand_id_scratch,
                                    int32_t* topk_out,
                                    int pos_start, int T, int sink_tokens, int swa_tokens,
                                    int idx_heads, int idx_dim, int topk, cudaStream_t stream) {
    const int n_pages = (pos_start + T + LSA_PAGE - 1) / LSA_PAGE;
    const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    const int eff_sink = max(0, min(sink_tokens, topk / 4));
    const int eff_swa  = max(0, min(swa_tokens, topk / 2));
    k_lsa_page_ub_q8<<<dim3((n_pages + 3) / 4, T), 128, 0, stream>>>(
        q_idx, w_idx, lsa_min_q8, lsa_max_q8, lsa_env_scale,
        score_scratch, pos_start, n_pages, eff_sink, eff_swa, idx_heads, w_scale);
    k_lsa_select_pages<<<T, 256, 0, stream>>>(score_scratch, page_scratch, pos_start, n_pages, eff_sink, eff_swa);
    k_lsa_fine_scores_q8<<<dim3(LSA_CAND_TOKS / 4, T), 128, 0, stream>>>(
        q_idx, w_idx, idx_k_q8, idx_k_scale, page_scratch, score_scratch, cand_id_scratch,
        pos_start, eff_sink, eff_swa, idx_heads, w_scale);
    k_lsa_merge_topk<<<T, 256, 0, stream>>>(score_scratch, cand_id_scratch, topk_out,
                                            pos_start, eff_sink, eff_swa, topk);
}

}  // namespace strata::nemochonk::hip_dsa
