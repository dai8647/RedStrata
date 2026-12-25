// engine/src/nemochonk/nc_cpu_qtip_avx2.cpp
// Zen 3 AVX2+FMA QTIP 3.0bit & 2.0bit (L=14/16, K=2/3, V=1, T_seq=256) CPU decoder, had128, and 4-row unrolled GEMV.
// K=2 HYB_Q4 uses register-only vpermps + vblendvps (3 instructions for 8 exact FP32 weights, zero vpgatherdps!).
// Also provides a portable scalar reference for bit-exact parity testing.

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
#include <immintrin.h>
#define NC_QTIP_HAS_AVX2 1
#endif

namespace strata::nemochonk {

static inline float qtip_fp16_to_f32(uint16_t h) noexcept {
#if defined(NC_QTIP_HAS_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
#endif
}

// Exact Sylvester 128-point FWHT with input sign vector su[K]
void nc_qtip_had128_su_cpu(const float* src, const float* su, float* dst, int K) noexcept {
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    for (int off = 0; off < K; off += 128) {
        float tmp[128];
        for (int i = 0; i < 128; ++i) tmp[i] = src[off + i] * su[off + i];
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    float a = tmp[i + j];
                    float b = tmp[i + j + len];
                    tmp[i + j]       = a + b;
                    tmp[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; ++i) dst[off + i] = tmp[i] * kInvSqrt128;
    }
}

static inline float eval_qtip_state_scalar(uint32_t state, int codebook_id, const float* lut) noexcept {
    constexpr float kScale = 1.0f / 147.800541271f;
    constexpr float kBias  = -510.0f / 147.800541271f;
    if (codebook_id == 3) {
        uint32_t idx = (state * 0x9E48F9B1u + 0x7F4A7C15u) >> 24;
        return lut[idx];
    } else if (codebook_id == 4) {
        uint32_t idx = ((state & 0xFFFFFFu) * 0x48F9B1u + 0x7F4A7C15u) >> 24;
        return lut[idx];
    } else if (codebook_id == 5) {
        uint32_t idx = (state * 0x9E48F9B1u + 0x7F4A7C15u) >> 28;
        return lut[idx];
    } else {
        uint32_t x = state ^ (state >> 9);
        uint32_t u = x * 34038481u + 76625530u;
        uint32_t s4 = (u & 0xFFu) + ((u >> 8) & 0xFFu) + ((u >> 16) & 0xFFu) + (u >> 24);
        return (float)s4 * kScale + kBias;
    }
}

// Scalar reference QTIP (K=2 or K=3) GEMV: out[r] = sv[r] * dot(decode(W[r]), x_rot)
void nc_qtip_gemv_scalar_ref(
    const uint32_t* W_trellis, const uint16_t* sv_fp16,
    const float* x_rot, float* out,
    int R, int K, int L_bits, int codebook_id, const float* lut, int K_bits) noexcept {

    const int n_blk = K / 256;
    const int words_per_blk = (K_bits == 2) ? 16 : 24;
    const int shift_e = L_bits - K_bits;
    const uint32_t mask = (1u << L_bits) - 1u;

    for (int r = 0; r < R; ++r) {
        const uint32_t* wrow = W_trellis + (size_t)r * (size_t)(n_blk * words_per_blk);
        double acc = 0.0;
        for (int b = 0; b < n_blk; ++b) {
            const uint32_t* bp = wrow + b * words_per_blk;
            const float* xb = x_rot + b * 256;
            uint32_t state = 0u;
            if (K_bits == 2) {
                for (int t = 0; t < 256; ++t) {
                    int bit_pos = t * 2;
                    uint32_t e = (bp[bit_pos >> 5] >> (bit_pos & 31)) & 3u;
                    state = ((state >> 2) | (e << shift_e)) & mask;
                    acc += (double)eval_qtip_state_scalar(state, codebook_id, lut) * (double)xb[t];
                }
            } else {
                for (int t = 0; t < 256; ++t) {
                    int bit_pos = t * 3;
                    int wi = bit_pos >> 5;
                    int bo = bit_pos & 31;
                    uint32_t e = (bp[wi] >> bo) & 7u;
                    if (bo > 29 && wi + 1 < 24) e |= (bp[wi + 1] << (32 - bo)) & 7u;
                    state = ((state >> 3) | (e << shift_e)) & mask;
                    acc += (double)eval_qtip_state_scalar(state, codebook_id, lut) * (double)xb[t];
                }
            }
        }
        out[r] = (float)acc * qtip_fp16_to_f32(sv_fp16[r]);
    }
}

#if defined(NC_QTIP_HAS_AVX2)
static inline float hsum256_ps_qtip(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// AVX2 4-row unrolled QTIP 3.0bit HYB_Q8 GEMV using vpsrlvd 8-state extraction + L1 gather + FMA.
void nc_qtip_gemv_avx2_4r(
    const uint32_t* W_trellis, const uint16_t* sv_fp16,
    const float* x_rot, float* out,
    int R, int K, int L_bits, const float* lut) noexcept {

    const int n_blk = K / 256;
    const size_t row_words = (size_t)n_blk * 24;
    const uint32_t mask_u = (1u << L_bits) - 1u;
    const int pre_bits = L_bits - 3;

    const __m256i v_mask   = _mm256_set1_epi32((int)mask_u);
    const __m256i v_mul    = _mm256_set1_epi32((int)0x9E48F9B1u);
    const __m256i v_add    = _mm256_set1_epi32((int)0x7F4A7C15u);
    const __m256i v_sh_lo  = _mm256_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9);

    int r = 0;
    for (; r + 3 < R; r += 4) {
        const uint32_t* p0 = W_trellis + (size_t)(r + 0) * row_words;
        const uint32_t* p1 = W_trellis + (size_t)(r + 1) * row_words;
        const uint32_t* p2 = W_trellis + (size_t)(r + 2) * row_words;
        const uint32_t* p3 = W_trellis + (size_t)(r + 3) * row_words;

        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();

        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* b0 = reinterpret_cast<const uint8_t*>(p0 + b * 24);
            const uint8_t* b1 = reinterpret_cast<const uint8_t*>(p1 + b * 24);
            const uint8_t* b2 = reinterpret_cast<const uint8_t*>(p2 + b * 24);
            const uint8_t* b3 = reinterpret_cast<const uint8_t*>(p3 + b * 24);
            const float* xb = x_rot + b * 256;

            for (int g = 0; g < 32; ++g) {
                const __m256 vx = _mm256_loadu_ps(xb + g * 8);
                const int bit_start = g * 24 - pre_bits;

                auto step = [&](const uint8_t* bp, __m256& acc) {
                    uint64_t raw;
                    if (bit_start < 0) {
                        uint32_t w0;
                        std::memcpy(&w0, bp, 4);
                        raw = static_cast<uint64_t>(w0) << (-bit_start);
                    } else {
                        int byte_off = bit_start >> 3;
                        int bit_rem  = bit_start & 7;
                        if (byte_off <= 88) {
                            std::memcpy(&raw, bp + byte_off, 8);
                        } else {
                            raw = 0;
                            std::memcpy(&raw, bp + byte_off, 96 - byte_off);
                        }
                        raw >>= bit_rem;
                    }
                    uint32_t lo32 = static_cast<uint32_t>(raw);
                    uint32_t hi32 = static_cast<uint32_t>(raw >> 12);
                    __m128i vlo = _mm_set1_epi32((int)lo32);
                    __m128i vhi = _mm_set1_epi32((int)hi32);
                    __m256i vraw = _mm256_inserti128_si256(_mm256_castsi128_si256(vlo), vhi, 1);
                    __m256i vst  = _mm256_and_si256(_mm256_srlv_epi32(vraw, v_sh_lo), v_mask);
                    __m256i vh   = _mm256_add_epi32(_mm256_mullo_epi32(vst, v_mul), v_add);
                    __m256i vidx = _mm256_srli_epi32(vh, 24);
                    __m256  vw   = _mm256_i32gather_ps(lut, vidx, 4);
                    acc = _mm256_fmadd_ps(vw, vx, acc);
                };
                step(b0, a0);
                step(b1, a1);
                step(b2, a2);
                step(b3, a3);
            }
        }
        out[r + 0] = hsum256_ps_qtip(a0) * qtip_fp16_to_f32(sv_fp16[r + 0]);
        out[r + 1] = hsum256_ps_qtip(a1) * qtip_fp16_to_f32(sv_fp16[r + 1]);
        out[r + 2] = hsum256_ps_qtip(a2) * qtip_fp16_to_f32(sv_fp16[r + 2]);
        out[r + 3] = hsum256_ps_qtip(a3) * qtip_fp16_to_f32(sv_fp16[r + 3]);
    }
    if (r < R) {
        nc_qtip_gemv_scalar_ref(W_trellis + (size_t)r * row_words, sv_fp16 + r,
                                x_rot, out + r, R - r, K, L_bits, 3, lut, 3);
    }
}

// Zen 3 AVX2+FMA QTIP 2.0bit HYB_Q4 (16-entry exact FP32 LUT via vpermps + vblendvps, ZERO vpgatherdps!)
// Supports multi-token cnt in 1..8 sharing a single weight read (out_row_major[r * cnt + m]).
// 8 consecutive K=2 states (L=14/16) fit inside ONE uint32_t with constant shift bit_rem = 16 - (L - 2)!
template <int CNT_T>
static inline void qtip_k2_hybq4_avx2_core(
    const uint32_t* W_trellis, const uint16_t* sv_fp16,
    const float* const* x_ptrs, int cnt, float* out_row_major,
    int R, int K, int L_bits, const float* lut16) noexcept {

    const int n_blk = K / 256;
    const size_t row_words = (size_t)n_blk * 16;
    const uint32_t mask_u = (1u << L_bits) - 1u;
    const int pre_bits = L_bits - 2;      // 12 for L=14, 14 for L=16
    const int bit_rem  = 16 - pre_bits;   // 4 for L=14, 2 for L=16

    const __m256i v_mask = _mm256_set1_epi32((int)mask_u);
    const __m256i v_mul  = _mm256_set1_epi32((int)0x9E48F9B1u);
    const __m256i v_add  = _mm256_set1_epi32((int)0x7F4A7C15u);
    const __m256i v_sh   = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256  lut_lo = _mm256_loadu_ps(lut16);
    const __m256  lut_hi = _mm256_loadu_ps(lut16 + 8);

    auto decode8_q4 = [&](uint32_t raw32) -> __m256 {
        __m256i vraw = _mm256_set1_epi32((int)raw32);
        __m256i vst  = _mm256_and_si256(_mm256_srlv_epi32(vraw, v_sh), v_mask);
        __m256i vh   = _mm256_add_epi32(_mm256_mullo_epi32(vst, v_mul), v_add);
        __m256i vidx = _mm256_srli_epi32(vh, 28);
        __m256  vlo  = _mm256_permutevar8x32_ps(lut_lo, vidx);
        __m256  vhi  = _mm256_permutevar8x32_ps(lut_hi, vidx);
        // Bit 31 of vh is bit 3 of (vh >> 28), i.e., idx >= 8 -> exact blend mask!
        return _mm256_blendv_ps(vlo, vhi, _mm256_castsi256_ps(vh));
    };

    if constexpr (CNT_T == 1) {
        const float* x0 = x_ptrs[0];
        int r = 0;
        for (; r + 3 < R; r += 4) {
            const uint8_t* p0 = reinterpret_cast<const uint8_t*>(W_trellis + (size_t)(r + 0) * row_words);
            const uint8_t* p1 = reinterpret_cast<const uint8_t*>(W_trellis + (size_t)(r + 1) * row_words);
            const uint8_t* p2 = reinterpret_cast<const uint8_t*>(W_trellis + (size_t)(r + 2) * row_words);
            const uint8_t* p3 = reinterpret_cast<const uint8_t*>(W_trellis + (size_t)(r + 3) * row_words);
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();

            for (int b = 0; b < n_blk; ++b) {
                const uint8_t* b0 = p0 + b * 64;
                const uint8_t* b1 = p1 + b * 64;
                const uint8_t* b2 = p2 + b * 64;
                const uint8_t* b3 = p3 + b * 64;
                const float* xb = x0 + b * 256;

                // g = 0: zero-prefix state (first 16 bits << pre_bits)
                {
                    const __m256 vx = _mm256_loadu_ps(xb);
                    uint16_t u0, u1, u2, u3;
                    std::memcpy(&u0, b0, 2); std::memcpy(&u1, b1, 2);
                    std::memcpy(&u2, b2, 2); std::memcpy(&u3, b3, 2);
                    a0 = _mm256_fmadd_ps(decode8_q4((uint32_t)u0 << pre_bits), vx, a0);
                    a1 = _mm256_fmadd_ps(decode8_q4((uint32_t)u1 << pre_bits), vx, a1);
                    a2 = _mm256_fmadd_ps(decode8_q4((uint32_t)u2 << pre_bits), vx, a2);
                    a3 = _mm256_fmadd_ps(decode8_q4((uint32_t)u3 << pre_bits), vx, a3);
                }
                // g = 1..31: branchless 4-byte read at (g*2 - 2) >> bit_rem (always within 64B block!)
                for (int g = 1; g < 32; ++g) {
                    const __m256 vx = _mm256_loadu_ps(xb + g * 8);
                    const int boff = g * 2 - 2;
                    uint32_t w0, w1, w2, w3;
                    std::memcpy(&w0, b0 + boff, 4); std::memcpy(&w1, b1 + boff, 4);
                    std::memcpy(&w2, b2 + boff, 4); std::memcpy(&w3, b3 + boff, 4);
                    a0 = _mm256_fmadd_ps(decode8_q4(w0 >> bit_rem), vx, a0);
                    a1 = _mm256_fmadd_ps(decode8_q4(w1 >> bit_rem), vx, a1);
                    a2 = _mm256_fmadd_ps(decode8_q4(w2 >> bit_rem), vx, a2);
                    a3 = _mm256_fmadd_ps(decode8_q4(w3 >> bit_rem), vx, a3);
                }
            }
            out_row_major[r + 0] = hsum256_ps_qtip(a0) * qtip_fp16_to_f32(sv_fp16[r + 0]);
            out_row_major[r + 1] = hsum256_ps_qtip(a1) * qtip_fp16_to_f32(sv_fp16[r + 1]);
            out_row_major[r + 2] = hsum256_ps_qtip(a2) * qtip_fp16_to_f32(sv_fp16[r + 2]);
            out_row_major[r + 3] = hsum256_ps_qtip(a3) * qtip_fp16_to_f32(sv_fp16[r + 3]);
        }
        for (; r < R; ++r) {
            nc_qtip_gemv_scalar_ref(W_trellis + (size_t)r * row_words, sv_fp16 + r,
                                    x0, out_row_major + r, 1, K, L_bits, 5, lut16, 2);
        }
    } else {
        // Multi-token path (cnt in 2..8): decode each weight ONCE, FMA across all `cnt` tokens!
        const int M = (CNT_T > 0) ? CNT_T : cnt;
        int r = 0;
        for (; r + 1 < R; r += 2) {
            const uint8_t* p0 = reinterpret_cast<const uint8_t*>(W_trellis + (size_t)(r + 0) * row_words);
            const uint8_t* p1 = reinterpret_cast<const uint8_t*>(W_trellis + (size_t)(r + 1) * row_words);
            __m256 a0[8], a1[8];
            for (int m = 0; m < M; ++m) { a0[m] = _mm256_setzero_ps(); a1[m] = _mm256_setzero_ps(); }

            for (int b = 0; b < n_blk; ++b) {
                const uint8_t* b0 = p0 + b * 64;
                const uint8_t* b1 = p1 + b * 64;
                const int koff = b * 256;
                {
                    uint16_t u0, u1;
                    std::memcpy(&u0, b0, 2); std::memcpy(&u1, b1, 2);
                    __m256 vw0 = decode8_q4((uint32_t)u0 << pre_bits);
                    __m256 vw1 = decode8_q4((uint32_t)u1 << pre_bits);
                    for (int m = 0; m < M; ++m) {
                        __m256 vx = _mm256_loadu_ps(x_ptrs[m] + koff);
                        a0[m] = _mm256_fmadd_ps(vw0, vx, a0[m]);
                        a1[m] = _mm256_fmadd_ps(vw1, vx, a1[m]);
                    }
                }
                for (int g = 1; g < 32; ++g) {
                    const int boff = g * 2 - 2;
                    uint32_t w0, w1;
                    std::memcpy(&w0, b0 + boff, 4); std::memcpy(&w1, b1 + boff, 4);
                    __m256 vw0 = decode8_q4(w0 >> bit_rem);
                    __m256 vw1 = decode8_q4(w1 >> bit_rem);
                    const int xg = koff + g * 8;
                    for (int m = 0; m < M; ++m) {
                        __m256 vx = _mm256_loadu_ps(x_ptrs[m] + xg);
                        a0[m] = _mm256_fmadd_ps(vw0, vx, a0[m]);
                        a1[m] = _mm256_fmadd_ps(vw1, vx, a1[m]);
                    }
                }
            }
            const float sv0 = qtip_fp16_to_f32(sv_fp16[r + 0]);
            const float sv1 = qtip_fp16_to_f32(sv_fp16[r + 1]);
            for (int m = 0; m < M; ++m) {
                out_row_major[(size_t)(r + 0) * M + m] = hsum256_ps_qtip(a0[m]) * sv0;
                out_row_major[(size_t)(r + 1) * M + m] = hsum256_ps_qtip(a1[m]) * sv1;
            }
        }
        for (; r < R; ++r) {
            for (int m = 0; m < M; ++m) {
                float v = 0.0f;
                nc_qtip_gemv_scalar_ref(W_trellis + (size_t)r * row_words, sv_fp16 + r,
                                        x_ptrs[m], &v, 1, K, L_bits, 5, lut16, 2);
                out_row_major[(size_t)r * M + m] = v;
            }
        }
    }
}

void nc_qtip_k2_hybq4_avx2_4r(
    const uint32_t* W_trellis, const uint16_t* sv_fp16,
    const float* const* x_ptrs, int cnt, float* out_row_major,
    int R, int K, int L_bits, const float* lut16) noexcept {
    if (cnt == 1)      qtip_k2_hybq4_avx2_core<1>(W_trellis, sv_fp16, x_ptrs, 1, out_row_major, R, K, L_bits, lut16);
    else if (cnt == 2) qtip_k2_hybq4_avx2_core<2>(W_trellis, sv_fp16, x_ptrs, 2, out_row_major, R, K, L_bits, lut16);
    else if (cnt == 3) qtip_k2_hybq4_avx2_core<3>(W_trellis, sv_fp16, x_ptrs, 3, out_row_major, R, K, L_bits, lut16);
    else if (cnt == 4) qtip_k2_hybq4_avx2_core<4>(W_trellis, sv_fp16, x_ptrs, 4, out_row_major, R, K, L_bits, lut16);
    else               qtip_k2_hybq4_avx2_core<0>(W_trellis, sv_fp16, x_ptrs, cnt, out_row_major, R, K, L_bits, lut16);
}

// AVX2 K=2 HYB_Q8 (256-entry LUT) fallback for Phase 1/testing
void nc_qtip_k2_hybq8_avx2_4r(
    const uint32_t* W_trellis, const uint16_t* sv_fp16,
    const float* const* x_ptrs, int cnt, float* out_row_major,
    int R, int K, int L_bits, const float* lut256) noexcept {

    const int n_blk = K / 256;
    const size_t row_words = (size_t)n_blk * 16;
    const uint32_t mask_u = (1u << L_bits) - 1u;
    const int pre_bits = L_bits - 2;
    const int bit_rem  = 16 - pre_bits;

    const __m256i v_mask = _mm256_set1_epi32((int)mask_u);
    const __m256i v_mul  = _mm256_set1_epi32((int)0x9E48F9B1u);
    const __m256i v_add  = _mm256_set1_epi32((int)0x7F4A7C15u);
    const __m256i v_sh   = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);

    auto decode8_q8 = [&](uint32_t raw32) -> __m256 {
        __m256i vraw = _mm256_set1_epi32((int)raw32);
        __m256i vst  = _mm256_and_si256(_mm256_srlv_epi32(vraw, v_sh), v_mask);
        __m256i vh   = _mm256_add_epi32(_mm256_mullo_epi32(vst, v_mul), v_add);
        __m256i vidx = _mm256_srli_epi32(vh, 24);
        return _mm256_i32gather_ps(lut256, vidx, 4);
    };

    for (int r = 0; r < R; ++r) {
        const uint8_t* p0 = reinterpret_cast<const uint8_t*>(W_trellis + (size_t)r * row_words);
        __m256 acc[8];
        for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* b0 = p0 + b * 64;
            const int koff = b * 256;
            {
                uint16_t u0;
                std::memcpy(&u0, b0, 2);
                __m256 vw = decode8_q8((uint32_t)u0 << pre_bits);
                for (int m = 0; m < cnt; ++m) acc[m] = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x_ptrs[m] + koff), acc[m]);
            }
            for (int g = 1; g < 32; ++g) {
                uint32_t w0;
                std::memcpy(&w0, b0 + g * 2 - 2, 4);
                __m256 vw = decode8_q8(w0 >> bit_rem);
                const int xg = koff + g * 8;
                for (int m = 0; m < cnt; ++m) acc[m] = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x_ptrs[m] + xg), acc[m]);
            }
        }
        const float sv = qtip_fp16_to_f32(sv_fp16[r]);
        for (int m = 0; m < cnt; ++m) {
            out_row_major[(size_t)r * cnt + m] = hsum256_ps_qtip(acc[m]) * sv;
        }
    }
}
#else
void nc_qtip_gemv_avx2_4r(
    const uint32_t* W_trellis, const uint16_t* sv_fp16,
    const float* x_rot, float* out,
    int R, int K, int L_bits, const float* lut) noexcept {
    nc_qtip_gemv_scalar_ref(W_trellis, sv_fp16, x_rot, out, R, K, L_bits, 3, lut, 3);
}
void nc_qtip_k2_hybq4_avx2_4r(
    const uint32_t* W_trellis, const uint16_t* sv_fp16,
    const float* const* x_ptrs, int cnt, float* out_row_major,
    int R, int K, int L_bits, const float* lut16) noexcept {
    for (int m = 0; m < cnt; ++m) {
        std::vector<float> tmp((size_t)R);
        nc_qtip_gemv_scalar_ref(W_trellis, sv_fp16, x_ptrs[m], tmp.data(), R, K, L_bits, 5, lut16, 2);
        for (int r = 0; r < R; ++r) out_row_major[(size_t)r * cnt + m] = tmp[(size_t)r];
    }
}
void nc_qtip_k2_hybq8_avx2_4r(
    const uint32_t* W_trellis, const uint16_t* sv_fp16,
    const float* const* x_ptrs, int cnt, float* out_row_major,
    int R, int K, int L_bits, const float* lut256) noexcept {
    for (int m = 0; m < cnt; ++m) {
        std::vector<float> tmp((size_t)R);
        nc_qtip_gemv_scalar_ref(W_trellis, sv_fp16, x_ptrs[m], tmp.data(), R, K, L_bits, 3, lut256, 2);
        for (int r = 0; r < R; ++r) out_row_major[(size_t)r * cnt + m] = tmp[(size_t)r];
    }
}
#endif

} // namespace strata::nemochonk
