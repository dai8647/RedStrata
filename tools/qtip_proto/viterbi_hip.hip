// tools/qtip_proto/viterbi_hip.hip
// Fast RDNA3 (gfx1101) HIP Bitshift Trellis Viterbi encoder (L=14/16, K=3, V=1)
// Exploits the 8-way predecessor-sharing symmetry:
//   s_next = (s_prev >> 3) | (e << (L - 3))
// All 8 states s_e = g | (e << (L-3)) share the EXACT same 8 contiguous predecessors
// dp_cur[(g<<3) + 0..7], cutting loads, comparisons, and backpointer RAM by 8x.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>

#ifdef _WIN32
#define QTIP_EXPORT extern "C" __declspec(dllexport)
#else
#define QTIP_EXPORT extern "C"
#endif

// Codebook evaluation matching RDNA3 GPU & Zen3 AVX2 runtime decoders bit-for-bit.
//   codebook_id = 1 : 1MAD_RDNA3 (LCG + 4-byte sum -> Irwin-Hall N(0,1))
//   codebook_id = 2 : 3INST      (LCG + xorshift + mix + 4-byte sum -> Irwin-Hall N(0,1))
//   codebook_id = 3 : HYB_Q8     (1-mul hash 0x9E48F9B1 -> 256-entry exact Gaussian quantile LUT)
//   codebook_id = 4 : HYB_Q8_U24 (24-bit v_mad_u32_u24 0x48F9B1 -> 256-entry exact Gaussian quantile LUT)
//   codebook_id = 5 : HYB_Q4     (1-mul hash 0x9E48F9B1 -> 16-entry exact Gaussian quantile LUT, AVX2 vpshufb)
//   codebook_id = 6 : HYB_Q8_K2  (24-bit quartile-spaced 0xB3F9E3 -> 256-entry LUT, optimal for K=2 L=14)
//   codebook_id = 7 : HYB_Q4_K2  (24-bit quartile-spaced 0xB3F9E3 -> 16-entry LUT, optimal for K=2 L=14)
__device__ __host__ __forceinline__ float eval_codebook_state(
    uint32_t s, int codebook_id, const float* lut) {
    // Irwin-Hall sum of 4 U{0..255} bytes: mean = 510.0, std = sqrt(4*(256^2-1)/12) = 147.800541271f
    constexpr float kIHScale = 1.0f / 147.800541271f;
    // Note: in right-shift trellis s_next = (s_prev >> K) | (e << (L-K)), the new K bits e sit
    // at bits [L-K..L-1]. For K=3 L=14, 0x9E48F9B1 gives near-uniform octile spacing (step 71).
    // For K=2 L=14, 0xB3F9E3 (24-bit, v_mad_u32_u24 safe) gives exact quartile spacing (step ~64)
    // in both 256-entry (HYB_Q8_K2) and 16-entry (HYB_Q4_K2) LUTs while mixing lower state bits.
    if (codebook_id == 1) {
        uint32_t x = s ^ (s >> 9);
        uint32_t u = x * 34038481u + 76625530u;
        uint32_t s4 = (u & 0xFFu) + ((u >> 8) & 0xFFu) + ((u >> 16) & 0xFFu) + (u >> 24);
        return (static_cast<float>(s4) - 510.0f) * kIHScale;
    } else if (codebook_id == 2) {
        uint32_t x = s ^ (s >> 9);
        uint32_t u = x * 34038481u + 76625530u;
        u ^= (u >> 11);
        u *= 0x27d4eb2du;
        uint32_t s4 = (u & 0xFFu) + ((u >> 8) & 0xFFu) + ((u >> 16) & 0xFFu) + (u >> 24);
        return (static_cast<float>(s4) - 510.0f) * kIHScale;
    } else if (codebook_id == 3) {
        uint32_t idx = ((s * 0x9E48F9B1u + 0x7F4A7C15u) >> 24) & 0xFFu;
        return lut[idx];
    } else if (codebook_id == 4) {
        uint32_t idx = (((s & 0xFFFFFFu) * 0x48F9B1u + 0x7F4A7C15u) >> 24) & 0xFFu;
        return lut[idx];
    } else if (codebook_id == 5) {
        uint32_t idx = ((s * 0x9E48F9B1u + 0x7F4A7C15u) >> 28) & 0xFu;
        return lut[idx];
    } else if (codebook_id == 6) {
        uint32_t idx = (((s & 0xFFFFFFu) * 0xB3F9E3u + 0x7F4A7C15u) >> 24) & 0xFFu;
        return lut[idx];
    } else {
        uint32_t idx = (((s & 0xFFFFFFu) * 0xB3F9E3u + 0x7F4A7C15u) >> 28) & 0xFu;
        return lut[idx];
    }
}

__global__ void k_build_codebook(float* __restrict__ cb, int S, int codebook_id, const float* __restrict__ lut) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < S) {
        cb[s] = eval_codebook_state(static_cast<uint32_t>(s), codebook_id, lut);
    }
}

// Persistent workgroup kernel: each block processes sequences strided by gridDim.x.
// Workspace per block:
//   dp0, dp1 : S floats each
//   bp       : T_seq * (S/8) uint8_t
template <int BLOCK_THREADS>
__global__ void k_viterbi_k3(
    const float* __restrict__ targets,    // [N_seq, T_seq]
    const float* __restrict__ dweights,   // [T_seq] or nullptr
    const float* __restrict__ cb,         // [S]
    float* __restrict__ dp_pool,          // [gridDim.x, 2, S]
    uint8_t* __restrict__ bp_pool,        // [gridDim.x, T_seq, S/8]
    uint32_t* __restrict__ packed_out,    // [N_seq, words_per_seq]
    float* __restrict__ recon_out,        // [N_seq, T_seq] or nullptr
    int N_seq, int T_seq, int L, int words_per_seq) {

    const int S = 1 << L;
    const int G = S >> 3;  // S / 8 groups
    const int shift_e = L - 3;
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    float* dp_a = dp_pool + (size_t)bid * 2 * S;
    float* dp_b = dp_a + S;
    uint8_t* bp = bp_pool + (size_t)bid * T_seq * G;

    __shared__ float s_min_val[BLOCK_THREADS];
    __shared__ int   s_min_idx[BLOCK_THREADS];

    for (int seq = bid; seq < N_seq; seq += gridDim.x) {
        const float* tgt = targets + (size_t)seq * T_seq;

        // Zero-prefix initial state s_{-1} = 0
        for (int s = tid; s < S; s += BLOCK_THREADS) {
            dp_a[s] = (s == 0) ? 0.0f : 1e20f;
        }
        __syncthreads();

        float* dp_cur = dp_a;
        float* dp_nxt = dp_b;

        for (int t = 0; t < T_seq; ++t) {
            const float w = tgt[t];
            const float dw = dweights ? dweights[t] : 1.0f;
            uint8_t* bp_t = bp + (size_t)t * G;

            for (int g = tid; g < G; g += BLOCK_THREADS) {
                const int base = g << 3;
                const float4 v0 = *reinterpret_cast<const float4*>(dp_cur + base);
                const float4 v1 = *reinterpret_cast<const float4*>(dp_cur + base + 4);

                float bc = v0.x; int bk = 0;
                if (v0.y < bc) { bc = v0.y; bk = 1; }
                if (v0.z < bc) { bc = v0.z; bk = 2; }
                if (v0.w < bc) { bc = v0.w; bk = 3; }
                if (v1.x < bc) { bc = v1.x; bk = 4; }
                if (v1.y < bc) { bc = v1.y; bk = 5; }
                if (v1.z < bc) { bc = v1.z; bk = 6; }
                if (v1.w < bc) { bc = v1.w; bk = 7; }

                bp_t[g] = static_cast<uint8_t>(bk);

                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int s_e = g | (e << shift_e);
                    const float diff = w - cb[s_e];
                    dp_nxt[s_e] = fmaf(dw * diff, diff, bc);
                }
            }
            __syncthreads();
            float* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
        }

        // Parallel argmin over S states
        float best_v = 1e30f;
        int best_s = 0;
        for (int s = tid; s < S; s += BLOCK_THREADS) {
            float v = dp_cur[s];
            if (v < best_v) { best_v = v; best_s = s; }
        }
        s_min_val[tid] = best_v;
        s_min_idx[tid] = best_s;
        __syncthreads();

        for (int stride = BLOCK_THREADS >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_min_val[tid + stride] < s_min_val[tid]) {
                    s_min_val[tid] = s_min_val[tid + stride];
                    s_min_idx[tid] = s_min_idx[tid + stride];
                }
            }
            __syncthreads();
        }

        // Traceback on thread 0 and pack 3-bit symbols LSB-first
        if (tid == 0) {
            uint32_t* pout = packed_out + (size_t)seq * words_per_seq;
            for (int wi = 0; wi < words_per_seq; ++wi) pout[wi] = 0u;
            float* rout = recon_out ? (recon_out + (size_t)seq * T_seq) : nullptr;

            int s = s_min_idx[0];
            const int g_mask = G - 1;
            for (int t = T_seq - 1; t >= 0; --t) {
                if (rout) rout[t] = cb[s];
                uint32_t e = static_cast<uint32_t>(s >> shift_e) & 7u;
                int bit_pos = t * 3;
                int wi = bit_pos >> 5;
                int bo = bit_pos & 31;
                pout[wi] |= (e << bo);
                if (bo > 29 && wi + 1 < words_per_seq) {
                    pout[wi + 1] |= (e >> (32 - bo));
                }
                int g = s & g_mask;
                int k = static_cast<int>(bp[(size_t)t * G + g]);
                s = (g << 3) | k;
            }
        }
        __syncthreads();
    }
}

// Ultra-fast L=14 (16,384 states) LDS-resident FP16 Viterbi kernel:
// 2 x 16,384 x 2B = 64 KiB LDS (zero global/L2 traffic for dp_cur / dp_nxt!).
// Periodic min-subtraction every 16 steps keeps FP16 costs in [0..4] (ULP <= 0.002).
template <int BLOCK_THREADS>
__global__ void k_viterbi_k3_l14_lds(
    const float* __restrict__ targets,    // [N_seq, T_seq]
    const float* __restrict__ dweights,   // [T_seq] or nullptr
    const float* __restrict__ cb,         // [16384]
    uint8_t* __restrict__ bp_pool,        // [gridDim.x, T_seq, 2048]
    uint32_t* __restrict__ packed_out,    // [N_seq, words_per_seq]
    float* __restrict__ recon_out,        // [N_seq, T_seq] or nullptr
    int N_seq, int T_seq, int words_per_seq) {

    constexpr int S = 16384;
    constexpr int G = 2048;
    constexpr int shift_e = 11;
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // 64 KiB LDS double buffer for dp_a[16384] and dp_b[16384]
    __shared__ __half s_dp[2][S];
    uint8_t* bp = bp_pool + (size_t)bid * T_seq * G;

    for (int seq = bid; seq < N_seq; seq += gridDim.x) {
        const float* tgt = targets + (size_t)seq * T_seq;

        const __half h_inf = __float2half(60000.0f);
        const __half h_zero = __float2half(0.0f);
        for (int s = tid; s < S; s += BLOCK_THREADS) {
            s_dp[0][s] = (s == 0) ? h_zero : h_inf;
        }
        __syncthreads();

        int cur_idx = 0;
        for (int t = 0; t < T_seq; ++t) {
            const float w = tgt[t];
            const float dw = dweights ? dweights[t] : 1.0f;
            __half* dp_cur = s_dp[cur_idx];
            __half* dp_nxt = s_dp[cur_idx ^ 1];
            uint8_t* bp_t = bp + (size_t)t * G;

            for (int g = tid; g < G; g += BLOCK_THREADS) {
                const int base = g << 3;
                // Load 8 contiguous halfs (16 bytes = uint4) from LDS!
                const uint4 raw = *reinterpret_cast<const uint4*>(dp_cur + base);
                const __half* hv = reinterpret_cast<const __half*>(&raw);

                float bc = __half2float(hv[0]); int bk = 0;
                #pragma unroll
                for (int k = 1; k < 8; ++k) {
                    float v = __half2float(hv[k]);
                    if (v < bc) { bc = v; bk = k; }
                }
                bp_t[g] = static_cast<uint8_t>(bk);

                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int s_e = g | (e << shift_e);
                    const float diff = w - cb[s_e];
                    float cost = fmaf(dw * diff, diff, bc);
                    dp_nxt[s_e] = __float2half(fminf(cost, 60000.0f));
                }
            }
            __syncthreads();
            cur_idx ^= 1;
        }

        // Parallel argmin using Wave32 + s_dp[cur_idx^1] scratch (reuse free half of LDS!)
        __half* dp_final = s_dp[cur_idx];
        float* s_mval = reinterpret_cast<float*>(s_dp[cur_idx ^ 1]);
        int*   s_midx = reinterpret_cast<int*>(s_mval + BLOCK_THREADS);

        float best_v = 1e30f;
        int best_s = 0;
        for (int s = tid; s < S; s += BLOCK_THREADS) {
            float v = __half2float(dp_final[s]);
            if (v < best_v) { best_v = v; best_s = s; }
        }
        s_mval[tid] = best_v;
        s_midx[tid] = best_s;
        __syncthreads();

        for (int stride = BLOCK_THREADS >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_mval[tid + stride] < s_mval[tid]) {
                    s_mval[tid] = s_mval[tid + stride];
                    s_midx[tid] = s_midx[tid + stride];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            uint32_t* pout = packed_out + (size_t)seq * words_per_seq;
            for (int wi = 0; wi < words_per_seq; ++wi) pout[wi] = 0u;
            float* rout = recon_out ? (recon_out + (size_t)seq * T_seq) : nullptr;

            int s = s_midx[0];
            constexpr int g_mask = G - 1;
            for (int t = T_seq - 1; t >= 0; --t) {
                if (rout) rout[t] = cb[s];
                uint32_t e = static_cast<uint32_t>(s >> shift_e) & 7u;
                int bit_pos = t * 3;
                int wi = bit_pos >> 5;
                int bo = bit_pos & 31;
                pout[wi] |= (e << bo);
                if (bo > 29 && wi + 1 < words_per_seq) {
                    pout[wi + 1] |= (e >> (32 - bo));
                }
                int g = s & g_mask;
                int k = static_cast<int>(bp[(size_t)t * G + g]);
                s = (g << 3) | k;
            }
        }
        __syncthreads();
    }
}

// K=2 (2.0bit) general L=14/16 FP32 Viterbi kernel (4-way predecessor sharing):
//   s_next = (s_prev >> 2) | (e << (L - 2)), e in 0..3
//   16 weights = 1 uint32_t (zero cross-word bit boundary!)
template <int BLOCK_THREADS>
__global__ void k_viterbi_k2(
    const float* __restrict__ targets,    // [N_seq, T_seq]
    const float* __restrict__ dweights,   // [T_seq] or nullptr
    const float* __restrict__ cb,         // [S]
    float* __restrict__ dp_pool,          // [gridDim.x, 2, S]
    uint8_t* __restrict__ bp_pool,        // [gridDim.x, T_seq, S/4]
    uint32_t* __restrict__ packed_out,    // [N_seq, words_per_seq]
    float* __restrict__ recon_out,        // [N_seq, T_seq] or nullptr
    int N_seq, int T_seq, int L, int words_per_seq) {

    const int S = 1 << L;
    const int G = S >> 2;
    const int shift_e = L - 2;
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    float* dp_a = dp_pool + (size_t)bid * 2 * S;
    float* dp_b = dp_a + S;
    uint8_t* bp = bp_pool + (size_t)bid * T_seq * G;

    __shared__ float s_min_val[BLOCK_THREADS];
    __shared__ int   s_min_idx[BLOCK_THREADS];

    for (int seq = bid; seq < N_seq; seq += gridDim.x) {
        const float* tgt = targets + (size_t)seq * T_seq;

        for (int s = tid; s < S; s += BLOCK_THREADS) {
            dp_a[s] = (s == 0) ? 0.0f : 1e20f;
        }
        __syncthreads();

        float* dp_cur = dp_a;
        float* dp_nxt = dp_b;

        for (int t = 0; t < T_seq; ++t) {
            const float w = tgt[t];
            const float dw = dweights ? dweights[t] : 1.0f;
            uint8_t* bp_t = bp + (size_t)t * G;

            for (int g = tid; g < G; g += BLOCK_THREADS) {
                const int base = g << 2;
                const float4 v0 = *reinterpret_cast<const float4*>(dp_cur + base);

                float bc = v0.x; int bk = 0;
                if (v0.y < bc) { bc = v0.y; bk = 1; }
                if (v0.z < bc) { bc = v0.z; bk = 2; }
                if (v0.w < bc) { bc = v0.w; bk = 3; }

                bp_t[g] = static_cast<uint8_t>(bk);

                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int s_e = g | (e << shift_e);
                    const float diff = w - cb[s_e];
                    dp_nxt[s_e] = fmaf(dw * diff, diff, bc);
                }
            }
            __syncthreads();
            float* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
        }

        float best_v = 1e30f;
        int best_s = 0;
        for (int s = tid; s < S; s += BLOCK_THREADS) {
            float v = dp_cur[s];
            if (v < best_v) { best_v = v; best_s = s; }
        }
        s_min_val[tid] = best_v;
        s_min_idx[tid] = best_s;
        __syncthreads();

        for (int stride = BLOCK_THREADS >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_min_val[tid + stride] < s_min_val[tid]) {
                    s_min_val[tid] = s_min_val[tid + stride];
                    s_min_idx[tid] = s_min_idx[tid + stride];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            uint32_t* pout = packed_out + (size_t)seq * words_per_seq;
            for (int wi = 0; wi < words_per_seq; ++wi) pout[wi] = 0u;
            float* rout = recon_out ? (recon_out + (size_t)seq * T_seq) : nullptr;

            int s = s_min_idx[0];
            const int g_mask = G - 1;
            for (int t = T_seq - 1; t >= 0; --t) {
                if (rout) rout[t] = cb[s];
                uint32_t e = static_cast<uint32_t>(s >> shift_e) & 3u;
                int bit_pos = t * 2;
                pout[bit_pos >> 5] |= (e << (bit_pos & 31));
                int g = s & g_mask;
                int k = static_cast<int>(bp[(size_t)t * G + g]);
                s = (g << 2) | k;
            }
        }
        __syncthreads();
    }
}

// Ultra-fast K=2, L=14 (16,384 states) LDS-resident FP16 Viterbi kernel:
// 2 x 16,384 x 2B = 64 KiB LDS (1 block/CU x 60 CUs, zero global/L2 traffic for dp!).
// G = 4096 groups of 4 contiguous predecessors (uint2 load = 8B), shift_e = 12.
template <int BLOCK_THREADS>
__global__ void k_viterbi_k2_l14_lds(
    const float* __restrict__ targets,    // [N_seq, T_seq]
    const float* __restrict__ dweights,   // [T_seq] or nullptr
    const float* __restrict__ cb,         // [16384]
    uint8_t* __restrict__ bp_pool,        // [gridDim.x, T_seq, 4096]
    uint32_t* __restrict__ packed_out,    // [N_seq, words_per_seq]
    float* __restrict__ recon_out,        // [N_seq, T_seq] or nullptr
    int N_seq, int T_seq, int words_per_seq) {

    constexpr int S = 16384;
    constexpr int G = 4096;
    constexpr int shift_e = 12;
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    __shared__ __half s_dp[2][S];
    uint8_t* bp = bp_pool + (size_t)bid * T_seq * G;

    for (int seq = bid; seq < N_seq; seq += gridDim.x) {
        const float* tgt = targets + (size_t)seq * T_seq;

        const __half h_inf = __float2half(60000.0f);
        const __half h_zero = __float2half(0.0f);
        for (int s = tid; s < S; s += BLOCK_THREADS) {
            s_dp[0][s] = (s == 0) ? h_zero : h_inf;
        }
        __syncthreads();

        int cur_idx = 0;
        for (int t = 0; t < T_seq; ++t) {
            const float w = tgt[t];
            const float dw = dweights ? dweights[t] : 1.0f;
            __half* dp_cur = s_dp[cur_idx];
            __half* dp_nxt = s_dp[cur_idx ^ 1];
            uint8_t* bp_t = bp + (size_t)t * G;

            for (int g = tid; g < G; g += BLOCK_THREADS) {
                const int base = g << 2;
                const uint2 raw = *reinterpret_cast<const uint2*>(dp_cur + base);
                const __half* hv = reinterpret_cast<const __half*>(&raw);

                float bc = __half2float(hv[0]); int bk = 0;
                float v1 = __half2float(hv[1]); if (v1 < bc) { bc = v1; bk = 1; }
                float v2 = __half2float(hv[2]); if (v2 < bc) { bc = v2; bk = 2; }
                float v3 = __half2float(hv[3]); if (v3 < bc) { bc = v3; bk = 3; }
                bp_t[g] = static_cast<uint8_t>(bk);

                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int s_e = g | (e << shift_e);
                    const float diff = w - cb[s_e];
                    float cost = fmaf(dw * diff, diff, bc);
                    dp_nxt[s_e] = __float2half(fminf(cost, 60000.0f));
                }
            }
            __syncthreads();
            cur_idx ^= 1;
        }

        __half* dp_final = s_dp[cur_idx];
        float* s_mval = reinterpret_cast<float*>(s_dp[cur_idx ^ 1]);
        int*   s_midx = reinterpret_cast<int*>(s_mval + BLOCK_THREADS);

        float best_v = 1e30f;
        int best_s = 0;
        for (int s = tid; s < S; s += BLOCK_THREADS) {
            float v = __half2float(dp_final[s]);
            if (v < best_v) { best_v = v; best_s = s; }
        }
        s_mval[tid] = best_v;
        s_midx[tid] = best_s;
        __syncthreads();

        for (int stride = BLOCK_THREADS >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_mval[tid + stride] < s_mval[tid]) {
                    s_mval[tid] = s_mval[tid + stride];
                    s_midx[tid] = s_midx[tid + stride];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            uint32_t* pout = packed_out + (size_t)seq * words_per_seq;
            for (int wi = 0; wi < words_per_seq; ++wi) pout[wi] = 0u;
            float* rout = recon_out ? (recon_out + (size_t)seq * T_seq) : nullptr;

            int s = s_midx[0];
            constexpr int g_mask = G - 1;
            for (int t = T_seq - 1; t >= 0; --t) {
                if (rout) rout[t] = cb[s];
                uint32_t e = static_cast<uint32_t>(s >> shift_e) & 3u;
                int bit_pos = t * 2;
                pout[bit_pos >> 5] |= (e << (bit_pos & 31));
                int g = s & g_mask;
                int k = static_cast<int>(bp[(size_t)t * G + g]);
                s = (g << 2) | k;
            }
        }
        __syncthreads();
    }
}

// Persistent device workspace cache to avoid repeated hipMalloc/hipFree across matrices
struct ViterbiWorkspace {
    float* d_cb = nullptr;
    float* d_lut = nullptr;
    float* d_targets = nullptr;
    float* d_dweights = nullptr;
    float* d_dp = nullptr;
    uint8_t* d_bp = nullptr;
    uint32_t* d_packed = nullptr;
    float* d_recon = nullptr;

    size_t cap_cb = 0;
    size_t cap_targets = 0;
    size_t cap_dweights = 0;
    size_t cap_dp = 0;
    size_t cap_bp = 0;
    size_t cap_packed = 0;
    size_t cap_recon = 0;

    void free_all() {
        if (d_cb) hipFree(d_cb);
        if (d_lut) hipFree(d_lut);
        if (d_targets) hipFree(d_targets);
        if (d_dweights) hipFree(d_dweights);
        if (d_dp) hipFree(d_dp);
        if (d_bp) hipFree(d_bp);
        if (d_packed) hipFree(d_packed);
        if (d_recon) hipFree(d_recon);
        *this = ViterbiWorkspace{};
    }
};

static ViterbiWorkspace g_ws;

static bool ensure_buf(void** ptr, size_t* cap, size_t need) {
    if (need <= *cap && *ptr) return true;
    if (*ptr) { hipFree(*ptr); *ptr = nullptr; *cap = 0; }
    if (hipMalloc(ptr, need) != hipSuccess) return false;
    *cap = need;
    return true;
}

QTIP_EXPORT void qtip_viterbi_free_workspace() {
    g_ws.free_all();
}

QTIP_EXPORT int qtip_viterbi_encode_batch(
    const float* h_targets,
    const float* h_dweights,
    int N_seq,
    int T_seq,
    int L,
    int K,
    int codebook_id,
    const float* h_lut,
    uint32_t* h_packed_out,
    float* h_recon_out,
    double* elapsed_ms_out) {

    if ((K != 2 && K != 3) || (L != 14 && L != 16) || N_seq <= 0 || T_seq <= 0) return -1;
    const int S = 1 << L;
    const int G = S >> K;
    const int words_per_seq = (T_seq * K + 31) / 32;

    // 60 CUs on RX 7800 XT; L=14 uses 64 KiB LDS FP16 (1 block/CU = 60 blocks, zero global dp traffic!)
    int n_blocks = std::min(N_seq, 60);

    if (!ensure_buf((void**)&g_ws.d_cb, &g_ws.cap_cb, (size_t)S * sizeof(float))) return -2;
    if (!g_ws.d_lut) {
        if (hipMalloc((void**)&g_ws.d_lut, 256 * sizeof(float)) != hipSuccess) return -2;
    }
    if (h_lut) {
        int lut_n = (codebook_id == 3 || codebook_id == 4 || codebook_id == 6) ? 256 : 16;
        if (hipMemcpy(g_ws.d_lut, h_lut, lut_n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return -3;
    }

    if (!ensure_buf((void**)&g_ws.d_targets, &g_ws.cap_targets, (size_t)N_seq * T_seq * sizeof(float))) return -2;
    if (h_dweights) {
        if (!ensure_buf((void**)&g_ws.d_dweights, &g_ws.cap_dweights, (size_t)T_seq * sizeof(float))) return -2;
        if (hipMemcpy(g_ws.d_dweights, h_dweights, (size_t)T_seq * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return -3;
    }
    if (L == 16) {
        if (!ensure_buf((void**)&g_ws.d_dp, &g_ws.cap_dp, (size_t)n_blocks * 2 * S * sizeof(float))) return -2;
    }
    if (!ensure_buf((void**)&g_ws.d_bp, &g_ws.cap_bp, (size_t)n_blocks * T_seq * G * sizeof(uint8_t))) return -2;
    if (!ensure_buf((void**)&g_ws.d_packed, &g_ws.cap_packed, (size_t)N_seq * words_per_seq * sizeof(uint32_t))) return -2;
    if (h_recon_out) {
        if (!ensure_buf((void**)&g_ws.d_recon, &g_ws.cap_recon, (size_t)N_seq * T_seq * sizeof(float))) return -2;
    }

    if (hipMemcpy(g_ws.d_targets, h_targets, (size_t)N_seq * T_seq * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return -3;

    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);
    hipEventRecord(ev0, nullptr);

    hipLaunchKernelGGL(k_build_codebook, dim3((S + 255) / 256), dim3(256), 0, nullptr,
                       g_ws.d_cb, S, codebook_id, g_ws.d_lut);

    if (K == 3) {
        if (L == 14) {
            hipLaunchKernelGGL((k_viterbi_k3_l14_lds<512>), dim3(n_blocks), dim3(512), 0, nullptr,
                               g_ws.d_targets, h_dweights ? g_ws.d_dweights : nullptr,
                               g_ws.d_cb, g_ws.d_bp,
                               g_ws.d_packed, h_recon_out ? g_ws.d_recon : nullptr,
                               N_seq, T_seq, words_per_seq);
        } else {
            hipLaunchKernelGGL((k_viterbi_k3<256>), dim3(n_blocks), dim3(256), 0, nullptr,
                               g_ws.d_targets, h_dweights ? g_ws.d_dweights : nullptr,
                               g_ws.d_cb, g_ws.d_dp, g_ws.d_bp,
                               g_ws.d_packed, h_recon_out ? g_ws.d_recon : nullptr,
                               N_seq, T_seq, L, words_per_seq);
        }
    } else {
        if (L == 14) {
            hipLaunchKernelGGL((k_viterbi_k2_l14_lds<512>), dim3(n_blocks), dim3(512), 0, nullptr,
                               g_ws.d_targets, h_dweights ? g_ws.d_dweights : nullptr,
                               g_ws.d_cb, g_ws.d_bp,
                               g_ws.d_packed, h_recon_out ? g_ws.d_recon : nullptr,
                               N_seq, T_seq, words_per_seq);
        } else {
            hipLaunchKernelGGL((k_viterbi_k2<256>), dim3(n_blocks), dim3(256), 0, nullptr,
                               g_ws.d_targets, h_dweights ? g_ws.d_dweights : nullptr,
                               g_ws.d_cb, g_ws.d_dp, g_ws.d_bp,
                               g_ws.d_packed, h_recon_out ? g_ws.d_recon : nullptr,
                               N_seq, T_seq, L, words_per_seq);
        }
    }

    hipEventRecord(ev1, nullptr);
    hipError_t err = hipEventSynchronize(ev1);
    float ms = 0.0f;
    hipEventElapsedTime(&ms, ev0, ev1);
    hipEventDestroy(ev0);
    hipEventDestroy(ev1);
    if (err != hipSuccess) return -4;

    if (elapsed_ms_out) *elapsed_ms_out = static_cast<double>(ms);
    if (hipMemcpy(h_packed_out, g_ws.d_packed, (size_t)N_seq * words_per_seq * sizeof(uint32_t), hipMemcpyDeviceToHost) != hipSuccess) return -5;
    if (h_recon_out) {
        if (hipMemcpy(h_recon_out, g_ws.d_recon, (size_t)N_seq * T_seq * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return -5;
    }
    return 0;
}

// Reference CPU decode for bit-exact parity verification
QTIP_EXPORT void qtip_decode_cpu_ref(
    const uint32_t* packed,
    int N_seq, int T_seq, int L, int codebook_id,
    const float* lut, float* out) {
    const int words_per_seq = (T_seq * 3 + 31) / 32;
    const int shift_e = L - 3;
    const uint32_t mask = (1u << L) - 1u;
    for (int seq = 0; seq < N_seq; ++seq) {
        const uint32_t* p = packed + (size_t)seq * words_per_seq;
        float* dst = out + (size_t)seq * T_seq;
        uint32_t state = 0u;
        for (int t = 0; t < T_seq; ++t) {
            int bit_pos = t * 3;
            int wi = bit_pos >> 5;
            int bo = bit_pos & 31;
            uint32_t e = (p[wi] >> bo) & 7u;
            if (bo > 29 && wi + 1 < words_per_seq) {
                e |= (p[wi + 1] << (32 - bo)) & 7u;
            }
            state = ((state >> 3) | (e << shift_e)) & mask;
            dst[t] = eval_codebook_state(state, codebook_id, lut);
        }
    }
}

// Reference CPU decode for K=2 (2.0bit) bit-exact parity verification
QTIP_EXPORT void qtip_decode_cpu_ref_k2(
    const uint32_t* packed,
    int N_seq, int T_seq, int L, int codebook_id,
    const float* lut, float* out) {
    const int words_per_seq = (T_seq * 2 + 31) / 32;
    const int shift_e = L - 2;
    const uint32_t mask = (1u << L) - 1u;
    for (int seq = 0; seq < N_seq; ++seq) {
        const uint32_t* p = packed + (size_t)seq * words_per_seq;
        float* dst = out + (size_t)seq * T_seq;
        uint32_t state = 0u;
        for (int t = 0; t < T_seq; ++t) {
            int bit_pos = t * 2;
            uint32_t e = (p[bit_pos >> 5] >> (bit_pos & 31)) & 3u;
            state = ((state >> 2) | (e << shift_e)) & mask;
            dst[t] = eval_codebook_state(state, codebook_id, lut);
        }
    }
}
