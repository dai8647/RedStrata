// engine/src/nemochonk/nc_hip_dsa_opt.cuh
// Ported from upstream Strata v0.2.44 (commit 0f97bb8b, MIT):
//   1. k_dsa_indexer_scores_hip_wmma: 32Q x 64K 4-warp Wave32 BF16 WMMA DSA indexer (gfx11 & gfx12)
//   2. k_mqa_prefill_hip_wmma<Sparse>: Whole-Row 4-warp D-split Wave32 BF16 WMMA MQA Prefill (H=16, D=256)
//   3. k_topk_det_fast: 11+11+10-bit single-block deterministic radix Top-K (ascending index order)
//   4. launch_topk_par: Multi-block ordered parallel exact radix Top-K for long-context decode/verify (T<=8, pos>=16K)
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::nemochonk::hip_dsa {

// ============================================================================
// Runtime arch detection & env knobs
// ============================================================================
inline int hip_arch_gen() {
#if defined(__HIP_PLATFORM_AMD__)
    static const int gen = []() -> int {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return 0;
        const char* g = prop.gcnArchName;
        if (!g) return 0;
        if (g[0] == 'g' && g[1] == 'f' && g[2] == 'x') {
            if (g[3] == '1' && g[4] == '2') return 12;
            if (g[3] == '1' && g[4] == '1') return 11;
            if (g[3] == '1' && g[4] == '0') return 10;
        }
        return 0;
    }();
    return gen;
#else
    return 0;
#endif
}

inline bool dsa_wmma_enabled() {
#if defined(__HIP_PLATFORM_AMD__)
    static const bool on = []() {
        const char* e = std::getenv("STRATA_HIP_DSA_WMMA");
        return !(e && e[0] == '0');
    }();
    return on && hip_arch_gen() >= 11;
#else
    return false;
#endif
}

inline bool mqa_wmma_enabled() {
#if defined(__HIP_PLATFORM_AMD__)
    static const bool on = []() {
        const char* e = std::getenv("STRATA_HIP_MQA_WMMA");
        return !(e && e[0] == '0');
    }();
    return on && dsa_wmma_enabled();
#else
    return false;
#endif
}

inline bool topk_fast_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("STRATA_HIP_TOPK_PAR");
        return !(e && e[0] == '0');
    }();
    return on;
}

// ============================================================================
// Shared deterministic radix Top-K primitives
// ============================================================================
__device__ __forceinline__ uint32_t ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ uint32_t warp_inc_scan(uint32_t v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
#if defined(__HIP_PLATFORM_AMD__)
        const uint32_t n = __shfl_up(v, off, 32);
#else
        const uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
#endif
        if (lane >= off) v += n;
    }
    return v;
}

template <int N_BINS>
__device__ __forceinline__ void find_bin_desc(const uint32_t* s_hist, uint32_t* s_grp, int tid, uint32_t rem_in,
                                              uint32_t& bin_out, uint32_t& rem_out, uint32_t& cnt_out) {
    constexpr int BPT = N_BINS / 256;
    const int b_hi = (N_BINS - 1) - tid * BPT;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = rem_in;
        uint32_t chosen = 0;
        for (int g = 0; g < 256; ++g) {
            const uint32_t gs = s_grp[g];
            if (gs >= rem) {
                const int bh = (N_BINS - 1) - g * BPT;
                for (int k = 0; k < BPT; ++k) {
                    const uint32_t c = s_hist[bh - k];
                    if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        bin_out = chosen;
        rem_out = rem;
        cnt_out = s_hist[chosen];
    }
    __syncthreads();
}

// ============================================================================
// 1. Fast single-block 11+11+10-bit deterministic radix Top-K
// ============================================================================
static __global__ void __launch_bounds__(256, 4) k_topk_det_fast(
    const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (size_t)t * topk;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += 256) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const float* s_row = scores + (size_t)t * stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_cand[1024];
    __shared__ uint32_t s_wgt[8], s_weq[8];
    __shared__ uint32_t s_bin, s_rem, s_cnt, s_pref, s_ccnt, s_bmin, s_bmax, s_out, s_ties;

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
    __syncthreads();

    const int n4 = kv_len >> 2;
    const bool aligned4 = (((uintptr_t)s_row & 15u) == 0u);
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += 256) {
            const float4 v = __ldg(r4 + j4);
            atomicAdd(&s_hist[ord_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.w) >> 21], 1u);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += 256) {
            atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    } else {
        for (int j = tid; j < kv_len; j += 256) {
            atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    }
    __syncthreads();

    find_bin_desc<2048>(s_hist, s_grp, tid, (uint32_t)topk, s_bin, s_rem, s_cnt);
    const uint32_t b1 = s_bin;
    const uint32_t b1_cnt = s_cnt;
    const uint32_t rem1 = s_rem;
    uint32_t thresh = b1 << 21;
    uint32_t need_ties = rem1;

    if (b1_cnt > 1u) {
        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
        if (tid == 0) { s_ccnt = 0; s_bmin = 0xFFFFFFFFu; s_bmax = 0u; }
        __syncthreads();

        const bool cache_cand = (b1_cnt <= 1024u);
        uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
        auto proc_p2 = [&](float fv) {
            const uint32_t k = ord_u32(fv);
            if ((k >> 21) == b1) {
                atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
                if (k < lmin) lmin = k;
                if (k > lmax) lmax = k;
                if (cache_cand) {
                    const uint32_t ci = atomicAdd(&s_ccnt, 1u);
                    if (ci < 1024u) s_cand[ci] = k;
                }
            }
        };
        if (aligned4) {
            const float4* r4 = reinterpret_cast<const float4*>(s_row);
            for (int j4 = tid; j4 < n4; j4 += 256) {
                const float4 v = __ldg(r4 + j4);
                proc_p2(v.x); proc_p2(v.y); proc_p2(v.z); proc_p2(v.w);
            }
            for (int j = (n4 << 2) + tid; j < kv_len; j += 256) proc_p2(__ldg(s_row + j));
        } else {
            for (int j = tid; j < kv_len; j += 256) proc_p2(__ldg(s_row + j));
        }
        if (lmin != 0xFFFFFFFFu) atomicMin(&s_bmin, lmin);
        if (lmax != 0u) atomicMax(&s_bmax, lmax);
        __syncthreads();

        if (s_bmin == s_bmax) {
            thresh = s_bmin;
            need_ties = rem1;
        } else {
            find_bin_desc<2048>(s_hist, s_grp, tid, rem1, s_bin, s_rem, s_cnt);
            const uint32_t b2 = s_bin;
            const uint32_t b2_cnt = s_cnt;
            const uint32_t rem2 = s_rem;
            const uint32_t pref2 = (b1 << 21) | (b2 << 10);
            thresh = pref2;
            need_ties = rem2;

            if (b2_cnt > 1u) {
                for (int b = tid; b < 1024; b += 256) s_hist[b] = 0;
                __syncthreads();

                if (cache_cand) {
                    const uint32_t nc = min(s_ccnt, 1024u);
                    for (uint32_t ci = (uint32_t)tid; ci < nc; ci += 256u) {
                        const uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    }
                } else {
                    auto proc_p3 = [&](float fv) {
                        const uint32_t k = ord_u32(fv);
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    };
                    if (aligned4) {
                        const float4* r4 = reinterpret_cast<const float4*>(s_row);
                        for (int j4 = tid; j4 < n4; j4 += 256) {
                            const float4 v = __ldg(r4 + j4);
                            proc_p3(v.x); proc_p3(v.y); proc_p3(v.z); proc_p3(v.w);
                        }
                        for (int j = (n4 << 2) + tid; j < kv_len; j += 256) proc_p3(__ldg(s_row + j));
                    } else {
                        for (int j = tid; j < kv_len; j += 256) proc_p3(__ldg(s_row + j));
                    }
                }
                __syncthreads();

                find_bin_desc<1024>(s_hist, s_grp, tid, rem2, s_bin, s_rem, s_cnt);
                thresh = pref2 | s_bin;
                need_ties = s_rem;
            } else {
                if (tid == 0) s_pref = pref2;
                __syncthreads();
                if (cache_cand) {
                    const uint32_t nc = min(s_ccnt, 1024u);
                    for (uint32_t ci = (uint32_t)tid; ci < nc; ci += 256u) {
                        const uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                } else {
                    for (int j = tid; j < kv_len; j += 256) {
                        const uint32_t k = ord_u32(__ldg(s_row + j));
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                }
                __syncthreads();
                thresh = s_pref;
                need_ties = 1u;
            }
        }
    } else {
        if (tid == 0) s_pref = thresh;
        __syncthreads();
        for (int j = tid; j < kv_len; j += 256) {
            const uint32_t k = ord_u32(__ldg(s_row + j));
            if ((k >> 21) == b1) s_pref = k;
        }
        __syncthreads();
        thresh = s_pref;
        need_ties = 1u;
    }

    if (tid == 0) { s_out = 0; s_ties = 0; }
    __syncthreads();

    for (int base = 0; base < kv_len; base += 1024) {
        const uint32_t cur_ties = s_ties;
        const uint32_t cur_out = s_out;
        if (cur_out >= (uint32_t)topk) break;
        const int j0 = base + tid * 4;
        uint32_t gt_m = 0u, eq_m = 0u;
        if (aligned4 && j0 + 3 < kv_len) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(s_row + j0));
            const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
            gt_m = (uint32_t)(k0 > thresh) | ((uint32_t)(k1 > thresh) << 1) | ((uint32_t)(k2 > thresh) << 2) | ((uint32_t)(k3 > thresh) << 3);
            eq_m = (uint32_t)(k0 == thresh) | ((uint32_t)(k1 == thresh) << 1) | ((uint32_t)(k2 == thresh) << 2) | ((uint32_t)(k3 == thresh) << 3);
        } else {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (j0 + m < kv_len) {
                    const uint32_t k = ord_u32(__ldg(s_row + j0 + m));
                    if (k > thresh) gt_m |= (1u << m);
                    else if (k == thresh) eq_m |= (1u << m);
                }
            }
        }
        const uint32_t n_eq = (uint32_t)__popc(eq_m);
        const uint32_t eq_inc = warp_inc_scan(n_eq, lane);
        if (lane == 31) s_weq[warp] = eq_inc;
        __syncthreads();

        uint32_t eq_before = cur_ties + (eq_inc - n_eq);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) eq_before += s_weq[w];

        uint32_t sel_m = gt_m;
        uint32_t e_cur = eq_before;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (eq_m & (1u << m)) {
                if (e_cur < need_ties) sel_m |= (1u << m);
                ++e_cur;
            }
        }
        const uint32_t n_sel = (uint32_t)__popc(sel_m);
        const uint32_t sel_inc = warp_inc_scan(n_sel, lane);
        if (lane == 31) s_wgt[warp] = sel_inc;
        __syncthreads();

        uint32_t out_pos = cur_out + (sel_inc - n_sel);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) out_pos += s_wgt[w];

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (sel_m & (1u << m)) {
                if ((int)out_pos < topk) dst[out_pos] = j0 + m;
                ++out_pos;
            }
        }
        if (tid == 0) {
            uint32_t teq = 0, tsel = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { teq += s_weq[w]; tsel += s_wgt[w]; }
            s_ties = cur_ties + teq;
            s_out = cur_out + tsel;
        }
        __syncthreads();
    }
}

// ============================================================================
// 2. Multi-block parallel exact radix Top-K (long-context decode/verify T<=8)
// ============================================================================
constexpr int TKP_CHUNK = 4096;
constexpr int TKP_MAX_CHUNKS = 256;
constexpr int TKP_ROW_WORDS = 2048 + 8 + 2 * TKP_MAX_CHUNKS;

template <int PASS>
static __global__ void __launch_bounds__(256) k_tkp_hist(
    const float* __restrict__ scores, int stride, int pos_start, uint32_t* __restrict__ scratch) {
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int kv_len = pos_start + t + 1;
    const int end = min((c + 1) * TKP_CHUNK, kv_len);
    const float* s_row = scores + (size_t)t * stride;
    uint32_t* row = scratch + (size_t)t * TKP_ROW_WORDS;
    __shared__ uint32_t s_hist[2048];
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();
    const uint32_t pre = PASS == 0 ? 0u : row[2048];
    for (int j = c * TKP_CHUNK + tid; j < end; j += 256) {
        const uint32_t k = ord_u32(__ldg(s_row + j));
        if constexpr (PASS == 0) atomicAdd(&s_hist[k >> 21], 1u);
        else if constexpr (PASS == 1) { if ((k >> 21) == (pre >> 21)) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u); }
        else { if ((k >> 10) == (pre >> 10)) atomicAdd(&s_hist[k & 0x3FFu], 1u); }
    }
    __syncthreads();
    for (int b = tid; b < 2048; b += 256) {
        const uint32_t cnt = s_hist[b];
        if (cnt) atomicAdd(&row[b], cnt);
    }
}

template <int PASS>
static __global__ void __launch_bounds__(256) k_tkp_find(uint32_t* __restrict__ scratch, int topk) {
    const int tid = threadIdx.x;
    uint32_t* row = scratch + (size_t)blockIdx.x * TKP_ROW_WORDS;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_bin, s_rem, s_cnt;
    for (int b = tid; b < 2048; b += 256) { s_hist[b] = row[b]; row[b] = 0u; }
    __syncthreads();
    find_bin_desc<PASS == 2 ? 1024 : 2048>(s_hist, s_grp, tid, PASS == 0 ? (uint32_t)topk : row[2049], s_bin, s_rem, s_cnt);
    if (tid == 0) {
        row[2048] = PASS == 0 ? (s_bin << 21) : (row[2048] | (PASS == 1 ? (s_bin << 10) : s_bin));
        row[2049] = s_rem;
    }
}

static __global__ void __launch_bounds__(256) k_tkp_count(
    const float* __restrict__ scores, int stride, int pos_start, uint32_t* __restrict__ scratch) {
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int end = min((c + 1) * TKP_CHUNK, pos_start + t + 1);
    const float* s_row = scores + (size_t)t * stride;
    uint32_t* row = scratch + (size_t)t * TKP_ROW_WORDS;
    const uint32_t thresh = row[2048];
    __shared__ uint32_t s_gt, s_eq;
    if (tid == 0) { s_gt = 0u; s_eq = 0u; }
    __syncthreads();
    uint32_t gt = 0u, eq = 0u;
    for (int j = c * TKP_CHUNK + tid; j < end; j += 256) {
        const uint32_t k = ord_u32(__ldg(s_row + j));
        gt += (uint32_t)(k > thresh);
        eq += (uint32_t)(k == thresh);
    }
    if (gt) atomicAdd(&s_gt, gt);
    if (eq) atomicAdd(&s_eq, eq);
    __syncthreads();
    if (tid == 0) { row[2056 + c] = s_gt; row[2056 + TKP_MAX_CHUNKS + c] = s_eq; }
}

static __global__ void __launch_bounds__(256) k_tkp_scan(uint32_t* __restrict__ scratch, int chunks) {
    const int tid = threadIdx.x;
    uint32_t* row = scratch + (size_t)blockIdx.x * TKP_ROW_WORDS;
    __shared__ uint32_t s_gt[TKP_MAX_CHUNKS], s_eq[TKP_MAX_CHUNKS];
    if (tid < chunks) { s_gt[tid] = row[2056 + tid]; s_eq[tid] = row[2056 + TKP_MAX_CHUNKS + tid]; }
    __syncthreads();
    if (tid == 0) {
        const uint32_t need = row[2049];
        uint32_t out = 0u, ties = 0u;
        for (int c = 0; c < chunks; ++c) {
            const uint32_t g = s_gt[c], q = s_eq[c];
            s_gt[c] = out;
            s_eq[c] = ties;
            out += g + (ties < need ? min(q, need - ties) : 0u);
            ties += q;
        }
    }
    __syncthreads();
    if (tid < chunks) { row[2056 + tid] = s_gt[tid]; row[2056 + TKP_MAX_CHUNKS + tid] = s_eq[tid]; }
}

static __global__ void __launch_bounds__(256) k_tkp_emit(
    const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk,
    const uint32_t* __restrict__ scratch) {
    constexpr int EPT = TKP_CHUNK / 256;
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kv_len = pos_start + t + 1;
    const float* s_row = scores + (size_t)t * stride;
    const uint32_t* row = scratch + (size_t)t * TKP_ROW_WORDS;
    int32_t* dst = topk_out + (size_t)t * topk;
    const uint32_t thresh = row[2048], need = row[2049];
    const uint32_t out0 = row[2056 + c], ties0 = row[2056 + TKP_MAX_CHUNKS + c];
    __shared__ uint32_t s_w[8], s_o[8];
    const int j0 = c * TKP_CHUNK + tid * EPT;
    uint32_t sel = 0u, eq = 0u;
    for (int m = 0; m < EPT; ++m) {
        if (j0 + m >= kv_len) break;
        const uint32_t k = ord_u32(__ldg(s_row + j0 + m));
        if (k > thresh) sel |= 1u << m;
        else if (k == thresh) eq |= 1u << m;
    }
    const uint32_t n_eq = (uint32_t)__popc(eq), eq_inc = warp_inc_scan(n_eq, lane);
    if (lane == 31) s_w[warp] = eq_inc;
    __syncthreads();
    uint32_t e = ties0 + eq_inc - n_eq;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) e += s_w[w];
    for (uint32_t q = eq; q && e < need; q &= q - 1u, ++e) sel |= q & (0u - q);
    const uint32_t n_sel = (uint32_t)__popc(sel), sel_inc = warp_inc_scan(n_sel, lane);
    if (lane == 31) s_o[warp] = sel_inc;
    __syncthreads();
    uint32_t o = out0 + sel_inc - n_sel;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) o += s_o[w];
    for (; sel && o < (uint32_t)topk; sel &= sel - 1u, ++o) dst[o] = j0 + (__ffs((int)sel) - 1);
}

inline bool launch_topk_par(
    const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk,
    uint32_t* scratch, size_t scratch_words, cudaStream_t st) {
    if (!topk_fast_enabled()) return false;
    const int chunks = (pos_start + T + TKP_CHUNK - 1) / TKP_CHUNK;
    if (T <= 0 || T > 8 || topk <= 0 || pos_start < 4 * TKP_CHUNK || pos_start < topk || chunks > TKP_MAX_CHUNKS ||
        !scratch || scratch_words < (size_t)T * TKP_ROW_WORDS) return false;
    const dim3 grid(chunks, T);
    (void)cudaMemsetAsync(scratch, 0, (size_t)T * TKP_ROW_WORDS * sizeof(uint32_t), st);
    k_tkp_hist<0><<<grid, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_tkp_find<0><<<T, 256, 0, st>>>(scratch, topk);
    k_tkp_hist<1><<<grid, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_tkp_find<1><<<T, 256, 0, st>>>(scratch, topk);
    k_tkp_hist<2><<<grid, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_tkp_find<2><<<T, 256, 0, st>>>(scratch, topk);
    k_tkp_count<<<grid, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_tkp_scan<<<T, 256, 0, st>>>(scratch, chunks);
    k_tkp_emit<<<grid, 256, 0, st>>>(scores, stride, topk_out, pos_start, topk, scratch);
    return true;
}

// ============================================================================
// 3 & 4. Wave32 BF16 WMMA DSA Indexer & MQA Prefill (RDNA3 gfx11 & RDNA4 gfx12)
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__)
typedef short dsa_b16 __attribute__((ext_vector_type(16)));
typedef short dsa_b8  __attribute__((ext_vector_type(8)));
typedef float dsa_f8  __attribute__((ext_vector_type(8)));

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
#define NC_DSA_HAS_WMMA 12
__device__ __forceinline__ dsa_b8 dsa_load_b8(const uint16_t* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    dsa_b8 r;
    __builtin_memcpy(&r, &v, 16);
    return r;
}
__device__ __forceinline__ dsa_f8 dsa_wmma_bf16(dsa_b8 a, dsa_b8 b, dsa_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ int dsa_wmma_row(int hi, int i) { return hi * 8 + i; }
#elif defined(__HIP_DEVICE_COMPILE__) && ( \
      defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
#define NC_DSA_HAS_WMMA 11
__device__ __forceinline__ dsa_b16 dsa_load_b16(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    dsa_b16 r;
    __builtin_memcpy(&r, w, 32);
    return r;
}
__device__ __forceinline__ dsa_f8 dsa_wmma_bf16(dsa_b16 a, dsa_b16 b, dsa_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
__device__ __forceinline__ int dsa_wmma_row(int hi, int i) { return 2 * i + hi; }
#else
#define NC_DSA_HAS_WMMA 0
#endif

static __global__ void __launch_bounds__(128, 2) k_dsa_indexer_scores_hip_wmma(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if NC_DSA_HAS_WMMA != 0
    constexpr int KSTR = 136;
    const int t0 = static_cast<int>(blockIdx.x) * 32;
    const int j0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(64, (pos_start + t0 + tc) - j0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wq = wid >> 1;
    const int wk = wid & 1;
    const int q_m0 = wq * 16;
    const int k_n0 = wk * 32;

    __shared__ __align__(16) uint16_t sK[64][KSTR];
    __shared__ __align__(16) uint16_t sQ[32][KSTR];
    __shared__ float sW[32][8];

    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(w_idx[(size_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const uint4 v = (jr < jc)
            ? *reinterpret_cast<const uint4*>(idx_k_cache + (size_t)(j0 + jr) * 128 + kc)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sK[jr][kc]) = v;
    }

    dsa_f8 tot0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    dsa_f8 tot1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint4 v = (qr < tc)
                ? *reinterpret_cast<const uint4*>(q_idx + ((size_t)(t0 + qr) * idx_heads + h) * 128 + kc)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sQ[qr][kc]) = v;
        }
        __syncthreads();

        dsa_f8 d0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        dsa_f8 d1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
#if NC_DSA_HAS_WMMA == 12
            const int kh = k0 + hi * 8;
            const dsa_b8 aq = dsa_load_b8(&sQ[q_m0 + l16][kh]);
            const dsa_b8 bk0 = dsa_load_b8(&sK[k_n0 + l16][kh]);
            const dsa_b8 bk1 = dsa_load_b8(&sK[k_n0 + 16 + l16][kh]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#else
            const dsa_b16 aq = dsa_load_b16(&sQ[q_m0 + l16][k0]);
            const dsa_b16 bk0 = dsa_load_b16(&sK[k_n0 + l16][k0]);
            const dsa_b16 bk1 = dsa_load_b16(&sK[k_n0 + 16 + l16][k0]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#endif
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float wh = sW[q_m0 + dsa_wmma_row(hi, i)][h];
            tot0[i] = fmaf(wh, fmaxf(0.0f, d0[i]), tot0[i]);
            tot1[i] = fmaf(wh, fmaxf(0.0f, d1[i]), tot1[i]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    const int col0 = j0 + k_n0 + l16;
    const int col1 = col0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qr = q_m0 + dsa_wmma_row(hi, i);
        if (qr < tc) {
            const int lim = pos_start + t0 + qr;
            float* srow = scores + (size_t)(t0 + qr) * score_stride;
            if (col0 <= lim) srow[col0] = tot0[i];
            if (col1 <= lim) srow[col1] = tot1[i];
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

template <bool Sparse>
static __global__ void __launch_bounds__(128, 3) k_mqa_prefill_hip_wmma(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const int32_t* __restrict__ idx,
    int top, __nv_bfloat16* __restrict__ o,
    int pos, int H, int T) {
#if NC_DSA_HAS_WMMA != 0
    constexpr int STRIDE = 264;
    __shared__ __align__(16) uint16_t sm_k[16][STRIDE];
    __shared__ __align__(16) uint16_t sm_v[16][STRIDE];
    __shared__ float sm_qk[4][16][17];
#if NC_DSA_HAS_WMMA == 11
    __shared__ __align__(16) uint16_t sm_p_hi[16][16];
    __shared__ __align__(16) uint16_t sm_p_lo[16][16];
#endif
    __shared__ float sm_m[16];
    __shared__ float sm_s[16];
    __shared__ float sm_sc[16];

    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= T) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int d_base = wid * 64;
    const int q_base = tok * H;
    const int kv_len = Sparse ? top : (pos + tok + 1);
    const int32_t* sp_row = Sparse ? (idx + (size_t)tok * top) : nullptr;

    if (tid < 16) {
        sm_m[tid] = -3.402823466e+38f;
        sm_s[tid] = 0.0f;
    }

    const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(q + (size_t)(q_base + l16) * 256 + d_base);
#if NC_DSA_HAS_WMMA == 12
    dsa_b8 qreg[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) qreg[ks] = dsa_load_b8(q_ptr + ks * 16 + hi * 8);
#else
    dsa_b16 qreg[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) qreg[ks] = dsa_load_b16(q_ptr + ks * 16);
#endif

    dsa_f8 acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = dsa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int tile = 0; tile < kv_len; tile += 16) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = tid + it * 128;
            const int row = j >> 5;
            const int col8 = (j & 31) * 8;
            const int i = tile + row;
            const int p = (i < kv_len) ? (Sparse ? sp_row[i] : i) : -1;
            *reinterpret_cast<uint4*>(&sm_k[row][col8]) =
                (p >= 0) ? *reinterpret_cast<const uint4*>(k + (size_t)p * 256 + col8) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_v[row][col8]) =
                (p >= 0) ? *reinterpret_cast<const uint4*>(v + (size_t)p * 256 + col8) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        dsa_f8 zp = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#if NC_DSA_HAS_WMMA == 12
            const dsa_b8 kf = dsa_load_b8(&sm_k[l16][d_base + ks * 16 + hi * 8]);
            zp = dsa_wmma_bf16(kf, qreg[ks], zp);
#else
            const dsa_b16 kf = dsa_load_b16(&sm_k[l16][d_base + ks * 16]);
            zp = dsa_wmma_bf16(kf, qreg[ks], zp);
#endif
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm_qk[wid][l16][dsa_wmma_row(hi, i)] = zp[i];
        }
        __syncthreads();

        float zv[8];
        float mx = -3.402823466e+38f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int kv = dsa_wmma_row(hi, i);
            const int p = tile + kv;
            const bool ok = Sparse ? (p < top && sp_row[p] >= 0) : (p < kv_len);
            const float val = sm_qk[0][l16][kv] + sm_qk[1][l16][kv] + sm_qk[2][l16][kv] + sm_qk[3][l16][kv];
            zv[i] = ok ? (val * 0.0625f) : -3.402823466e+38f;
            mx = fmaxf(mx, zv[i]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16, 32));
        const float prev_m = sm_m[l16];
        const float new_m = fmaxf(prev_m, mx);
        const float sc = (prev_m <= -3.0e38f) ? 0.0f : __expf(prev_m - new_m);
        float ex[8];
        float den = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ex[i] = (zv[i] <= -3.0e38f) ? 0.0f : __expf(zv[i] - new_m);
            den += ex[i];
        }
        den += __shfl_xor_sync(0xffffffffu, den, 16, 32);
        if (wid == 0 && hi == 0) {
            sm_m[l16] = new_m;
            sm_s[l16] = fmaf(sm_s[l16], sc, den);
            sm_sc[l16] = sc;
        }

#if NC_DSA_HAS_WMMA == 12
        uint16_t phi_u[8], plo_u[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 b_hi = __float2bfloat16(ex[i]);
            const __nv_bfloat16 b_lo = __float2bfloat16(ex[i] - __bfloat162float(b_hi));
            phi_u[i] = __bfloat16_as_ushort(b_hi);
            plo_u[i] = __bfloat16_as_ushort(b_lo);
        }
        dsa_b8 p_hi, p_lo;
        __builtin_memcpy(&p_hi, phi_u, 16);
        __builtin_memcpy(&p_lo, plo_u, 16);
#else
        if (wid == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int kv = 2 * i + hi;
                const __nv_bfloat16 b_hi = __float2bfloat16(ex[i]);
                const __nv_bfloat16 b_lo = __float2bfloat16(ex[i] - __bfloat162float(b_hi));
                sm_p_hi[l16][kv] = __bfloat16_as_ushort(b_hi);
                sm_p_lo[l16][kv] = __bfloat16_as_ushort(b_lo);
            }
        }
#endif
        __syncthreads();

        float sc_r[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) sc_r[i] = sm_sc[dsa_wmma_row(hi, i)];

#if NC_DSA_HAS_WMMA == 11
        const dsa_b16 p_hi = dsa_load_b16(&sm_p_hi[l16][0]);
        const dsa_b16 p_lo = dsa_load_b16(&sm_p_lo[l16][0]);
#endif
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d_col = d_base + j * 16 + l16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[j][i] *= sc_r[i];
#if NC_DSA_HAS_WMMA == 12
            uint16_t vu[8];
            #pragma unroll
            for (int k_i = 0; k_i < 8; ++k_i) vu[k_i] = sm_v[hi * 8 + k_i][d_col];
            dsa_b8 vf;
            __builtin_memcpy(&vf, vu, 16);
            acc[j] = dsa_wmma_bf16(p_hi, vf, acc[j]);
            acc[j] = dsa_wmma_bf16(p_lo, vf, acc[j]);
#else
            uint16_t vu[16];
            #pragma unroll
            for (int k_i = 0; k_i < 16; ++k_i) vu[k_i] = sm_v[k_i][d_col];
            dsa_b16 vf;
            __builtin_memcpy(&vf, vu, 32);
            acc[j] = dsa_wmma_bf16(p_hi, vf, acc[j]);
            acc[j] = dsa_wmma_bf16(p_lo, vf, acc[j]);
#endif
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = dsa_wmma_row(hi, i);
        const float inv_s = (sm_s[h] > 0.0f) ? (1.0f / sm_s[h]) : 0.0f;
        __nv_bfloat16* orow = o + (size_t)(q_base + h) * 256 + d_base + l16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            orow[j * 16] = __float2bfloat16(acc[j][i] * inv_s);
        }
    }
#else
    (void)q; (void)k; (void)v; (void)idx; (void)top; (void)o; (void)pos; (void)H; (void)T;
#endif
}

inline bool launch_dsa_indexer_scores_hip_wmma(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache,
    float* scores, int pos_start, int T, int score_stride, int idx_heads, int idx_dim, float w_scale,
    cudaStream_t st) {
    if (!dsa_wmma_enabled() || T < 16 || idx_dim != 128 || idx_heads <= 0 || idx_heads > 8) return false;
    const int max_kv = pos_start + T;
    dim3 grid((T + 31) / 32, (max_kv + 63) / 64);
    k_dsa_indexer_scores_hip_wmma<<<grid, 128, 0, st>>>(
        q_idx, w_idx, idx_k_cache, scores, pos_start, T, score_stride, idx_heads, w_scale);
    return true;
}

inline bool launch_mqa_prefill_hip_wmma(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
    int pos_start, int T, int n_heads, int head_dim, cudaStream_t st) {
    if (!mqa_wmma_enabled() || T <= 6 || n_heads != 16 || head_dim != 256) return false;
    if (sparse_idx != nullptr) {
        k_mqa_prefill_hip_wmma<true><<<T, 128, 0, st>>>(q, k, v, sparse_idx, topk, out, pos_start, n_heads, T);
    } else {
        k_mqa_prefill_hip_wmma<false><<<T, 128, 0, st>>>(q, k, v, nullptr, 0, out, pos_start, n_heads, T);
    }
    return true;
}
#endif  // __HIP_PLATFORM_AMD__

}  // namespace strata::nemochonk::hip_dsa
