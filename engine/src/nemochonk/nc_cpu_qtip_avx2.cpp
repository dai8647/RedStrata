// engine/src/nemochonk/nc_cpu_qtip_avx2.cpp
// Zen 3 AVX2+FMA QTIP 3.0bit (L=14/16, K=3, V=1, T_seq=256) CPU decoder, had128, and 4-row unrolled GEMV.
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

// Scalar reference QTIP 3.0bit GEMV: out[r] = sv[r] * dot(decode(W[r]), x_rot)
void nc_qtip_gemv_scalar_ref(
    const uint32_t* W_trellis, const uint16_t* sv_fp16,
    const float* x_rot, float* out,
    int R, int K, int L_bits, int codebook_id, const float* lut) noexcept {

    const int n_blk = K / 256;
    const int shift_e = L_bits - 3;
    const uint32_t mask = (1u << L_bits) - 1u;
    constexpr float kScale = 1.0f / 147.800541271f;
    constexpr float kBias  = -510.0f / 147.800541271f;

    for (int r = 0; r < R; ++r) {
        const uint32_t* wrow = W_trellis + (size_t)r * (n_blk * 24);
        double acc = 0.0;
        for (int b = 0; b < n_blk; ++b) {
            const uint32_t* bp = wrow + b * 24;
            const float* xb = x_rot + b * 256;
            uint32_t state = 0u;
            for (int t = 0; t < 256; ++t) {
                int bit_pos = t * 3;
                int wi = bit_pos >> 5;
                int bo = bit_pos & 31;
                uint32_t e = (bp[wi] >> bo) & 7u;
                if (bo > 29 && wi + 1 < 24) e |= (bp[wi + 1] << (32 - bo)) & 7u;
                state = ((state >> 3) | (e << shift_e)) & mask;
                float wv;
                if (codebook_id == 3) {
                    uint32_t idx = (state * 0x9E48F9B1u + 0x7F4A7C15u) >> 24;
                    wv = lut[idx];
                } else {
                    uint32_t x = state ^ (state >> 9);
                    uint32_t u = x * 34038481u + 76625530u;
                    uint32_t s4 = (u & 0xFFu) + ((u >> 8) & 0xFFu) + ((u >> 16) & 0xFFu) + (u >> 24);
                    wv = (float)s4 * kScale + kBias;
                }
                acc += (double)wv * (double)xb[t];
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
// Processes 8 consecutive weights (24 bits = 3 bytes) per vector iteration.
void nc_qtip_gemv_avx2_4r(
    const uint32_t* W_trellis, const uint16_t* sv_fp16,
    const float* x_rot, float* out,
    int R, int K, int L_bits, const float* lut) noexcept {

    const int n_blk = K / 256;
    const size_t row_words = (size_t)n_blk * 24;
    const uint32_t mask_u = (1u << L_bits) - 1u;
    const int pre_bits = L_bits - 3; // 11 for L=14, 13 for L=16

    const __m256i v_mask   = _mm256_set1_epi32((int)mask_u);
    const __m256i v_mul    = _mm256_set1_epi32((int)0x9E48F9B1u);
    const __m256i v_add    = _mm256_set1_epi32((int)0x7F4A7C15u);
    // Shifts for 8 consecutive 3-bit steps in two 32-bit halves (0,3,6,9 in lo; 0,3,6,9 in hi shifted by 12)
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

            // 32 groups of 8 weights (each group = 3 bytes = 24 bits)
            for (int g = 0; g < 32; ++g) {
                const __m256 vx = _mm256_loadu_ps(xb + g * 8);
                const int bit_start = g * 24 - pre_bits; // may be < 0 for g == 0

                auto step = [&](const uint8_t* bp, __m256& acc) {
                    uint64_t raw;
                    if (bit_start < 0) {
                        uint32_t w0;
                        std::memcpy(&w0, bp, 4);
                        raw = static_cast<uint64_t>(w0) << (-bit_start);
                    } else {
                        int byte_off = bit_start >> 3;
                        int bit_rem  = bit_start & 7;
                        // Safe 8-byte read within 96B block (for last group g=31, byte_off=91 -> read 5 bytes)
                        if (byte_off <= 88) {
                            std::memcpy(&raw, bp + byte_off, 8);
                        } else {
                            raw = 0;
                            std::memcpy(&raw, bp + byte_off, 96 - byte_off);
                        }
                        raw >>= bit_rem;
                    }
                    // Extract 8 states: lanes 0..3 from lo32 = (uint32_t)raw, lanes 4..7 from hi32 = (uint32_t)(raw >> 12)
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
                                x_rot, out + r, R - r, K, L_bits, 3, lut);
    }
}
#else
void nc_qtip_gemv_avx2_4r(
    const uint32_t* W_trellis, const uint16_t* sv_fp16,
    const float* x_rot, float* out,
    int R, int K, int L_bits, const float* lut) noexcept {
    nc_qtip_gemv_scalar_ref(W_trellis, sv_fp16, x_rot, out, R, K, L_bits, 3, lut);
}
#endif

} // namespace strata::nemochonk
