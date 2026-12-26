// engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp - Isolated AVX2+FMA MXFP4 micro-kernels (ZERO static initializers).
// Compiled with -mavx2 -mfma -mf16c (or MSVC /arch:AVX2) and ONLY reached behind runtime CPUID nc_cpu_has_avx2().
#include "nc_cpu_mxfp4.hpp"

#include <cmath>
#include <cstring>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

namespace strata::nemochonk {

static inline float e8m0_to_f32_avx2(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float v;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
static inline float hsum256_ps_avx2(__m256 v) noexcept {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 s = _mm_add_ps(h, _mm_movehdup_ps(h));
    s = _mm_add_ss(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(s);
}
#endif

float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept {
    const int n_blocks = K >> 5;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 total_acc = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m256 vscale = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo_i8 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi_i8 = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0_15  = _mm_unpacklo_epi8(lo_i8, hi_i8);
        const __m128i q16_31 = _mm_unpackhi_epi8(lo_i8, hi_i8);
        const float* xb = x + (b << 5);
        __m256 bacc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_15)), _mm256_loadu_ps(xb + 0));
        bacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_15, 8))), _mm256_loadu_ps(xb + 8), bacc);
        bacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16_31)), _mm256_loadu_ps(xb + 16), bacc);
        bacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q16_31, 8))), _mm256_loadu_ps(xb + 24), bacc);
        total_acc = _mm256_fmadd_ps(bacc, vscale, total_acc);
    }
    return hsum256_ps_avx2(total_acc);
#else
    (void)packed_row; (void)scale_row; (void)x; (void)n_blocks;
    return 0.0f;
#endif
}

void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + (b << 5);
        const __m256 x0 = _mm256_loadu_ps(xb + 0),  x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16), x3 = _mm256_loadu_ps(xb + 24);
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc) {
            if (e == 0) return;
            const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi), q1 = _mm_unpackhi_epi8(lo, hi);
            __m256 ba = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), x0);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), x1, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), x2, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), x3, ba);
            acc = _mm256_fmadd_ps(ba, vs, acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = hsum256_ps_avx2(acc0); out4[1] = hsum256_ps_avx2(acc1);
    out4[2] = hsum256_ps_avx2(acc2); out4[3] = hsum256_ps_avx2(acc3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)x; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vs);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vs);

        const int off = b << 5;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x_ptrs[m] + off;
            __m256 a = acc[m];
            a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0),  a);
            a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8),  a);
            a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a);
            a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum256_ps_avx2(acc[m]);
#else
    (void)packed_row; (void)scale_row; (void)x_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

}  // namespace strata::nemochonk

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace strata::nemochonk {
void pack_cpu_q8(const float* src, CpuQ8* dst, int n) noexcept {
    for(int b=0;b<n/32;b++,src+=32){
        __m256 hi=_mm256_setzero_ps(), x[4];
        for(int j=0;j<4;j++){
            x[j]=_mm256_loadu_ps(src+8*j);
            hi=_mm256_max_ps(hi,_mm256_andnot_ps(_mm256_set1_ps(-0.f),x[j]));
        }
        hi=_mm256_max_ps(hi,_mm256_permute2f128_ps(hi,hi,1));
        hi=_mm256_max_ps(hi,_mm256_permute_ps(hi,0x4e));
        hi=_mm256_max_ps(hi,_mm256_permute_ps(hi,0xb1));
        float m=_mm_cvtss_f32(_mm256_castps256_ps128(hi));
        dst[b].scale=m/127.f;
        auto inv=_mm256_set1_ps(m>1.e-30f?127.f/m:0.f);
        __m256i q[4];
        for(int j=0;j<4;j++)q[j]=_mm256_cvtps_epi32(_mm256_mul_ps(x[j],inv));
        auto v=_mm256_packs_epi16(_mm256_packs_epi32(q[0],q[1]),_mm256_packs_epi32(q[2],q[3]));
        v=_mm256_permutevar8x32_epi32(v,_mm256_setr_epi32(0,4,1,5,2,6,3,7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[b].q),v);
    }
}

// Decode a packed row once for up to 8 activations. Each pair is bounded
// by 2*127*12, so the saturating vpmaddubsw cannot lose information.
static inline float e8m0_half_f32(uint8_t e) noexcept {
    static const struct Lut {
        float v[256];
        Lut() {
            v[0] = 0.0f;
            v[1] = 0.5f * 5.877471754111438e-39f; // 0.5 * 2^-126
            for (int i = 2; i < 255; ++i) {
                uint32_t bits = static_cast<uint32_t>(i - 1) << 23;
                std::memcpy(&v[i], &bits, sizeof(float));
            }
            v[255] = 0.0f;
        }
    } kLut;
    return kLut.v[e];
}

template<int M>
static void dot_q8(const uint8_t* p,const uint8_t* s,const CpuQ8* const* x,
                   int count,int blocks,float* out) noexcept {
    const auto lut=_mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12));
    const auto mask=_mm256_set1_epi8(15);
    const auto ones=_mm256_set1_epi16(1);
    __m256 acc[M]={};
    for(int b=0;b<blocks;b++){
        bool any_nz=false;
        for(int j=0;j<M;j++){ if(j>=count)break; if(x[j][b].scale!=0.f){any_nz=true;break;} }
        if(!any_nz)continue;
        if(b+4<blocks) _mm_prefetch(reinterpret_cast<const char*>(p+(b+4)*16), _MM_HINT_T0);
        // Each 0x00HL becomes 0x0H0L. Preserve the original dot lane and FMA order.
        auto raw=_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+b*16)));
        auto pair=_mm256_or_si256(raw,_mm256_slli_epi16(raw,4));
        auto w=_mm256_shuffle_epi8(lut,_mm256_and_si256(pair,mask));
        auto aw=_mm256_abs_epi8(w);
        float scale=e8m0_half_f32(s[b]);
        for(int j=0;j<M;j++){
            if(j>=count)break;
            const auto& a=x[j][b];
            if(a.scale==0.f)continue;
            auto q=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.q));
            auto h=_mm256_maddubs_epi16(aw,_mm256_sign_epi8(q,w));
            auto d=_mm256_madd_epi16(h,ones);
            acc[j]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(d),_mm256_set1_ps(scale*a.scale),acc[j]);
        }
    }
    for(int j=0;j<count;j++)out[j]=hsum256_ps_avx2(acc[j]);
}

// 4-row unrolled Q8 MXFP4 GEMV: loads each activation block ONCE per 4 weight rows,
// breaks FMA latency chains across 4 rows, prefetches DDR4 lines, and skips ReLU^2 zero blocks.
// out layout: out[r * count + j] for r in 0..3, j in 0..count-1.
template<int M>
static void dot_q8_4r(const uint8_t* p0, size_t pstride, const uint8_t* s0, size_t sstride,
                      const CpuQ8* const* x, int count, int blocks, float* out) noexcept {
    const auto lut=_mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12));
    const auto mask=_mm256_set1_epi8(15);
    const auto ones=_mm256_set1_epi16(1);
    const uint8_t* p1 = p0 + pstride;
    const uint8_t* p2 = p1 + pstride;
    const uint8_t* p3 = p2 + pstride;
    const uint8_t* s1 = s0 + sstride;
    const uint8_t* s2 = s1 + sstride;
    const uint8_t* s3 = s2 + sstride;

    if constexpr (M == 1) {
        const CpuQ8* x0 = x[0];
        __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps(), a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
        for(int b=0;b<blocks;b++){
            const float xs = x0[b].scale;
            if(xs==0.f)continue;
            if(b+4<blocks){
                const int po = (b+4)*16;
                _mm_prefetch(reinterpret_cast<const char*>(p0+po), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p1+po), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p2+po), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p3+po), _MM_HINT_T0);
            }
            const auto q=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[b].q));
            auto step = [&](const uint8_t* pr, uint8_t se, __m256& acc) {
                auto raw=_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pr+b*16)));
                auto pair=_mm256_or_si256(raw,_mm256_slli_epi16(raw,4));
                auto w=_mm256_shuffle_epi8(lut,_mm256_and_si256(pair,mask));
                auto h=_mm256_maddubs_epi16(_mm256_abs_epi8(w),_mm256_sign_epi8(q,w));
                auto d=_mm256_madd_epi16(h,ones);
                acc=_mm256_fmadd_ps(_mm256_cvtepi32_ps(d),_mm256_set1_ps(e8m0_half_f32(se)*xs),acc);
            };
            step(p0, s0[b], a0);
            step(p1, s1[b], a1);
            step(p2, s2[b], a2);
            step(p3, s3[b], a3);
        }
        out[0]=hsum256_ps_avx2(a0);
        out[1]=hsum256_ps_avx2(a1);
        out[2]=hsum256_ps_avx2(a2);
        out[3]=hsum256_ps_avx2(a3);
        return;
    }

    // M = 2..4: process 2 rows at a time (keeps all 2*M <= 8 YMM accumulators in registers with zero spills)
    for(int pair_r=0; pair_r<2; ++pair_r){
        const uint8_t* pa = pair_r ? p2 : p0;
        const uint8_t* pb = pair_r ? p3 : p1;
        const uint8_t* sa = pair_r ? s2 : s0;
        const uint8_t* sb = pair_r ? s3 : s1;
        __m256 accA[M]={}, accB[M]={};
        for(int b=0;b<blocks;b++){
            bool any_nz=false;
            for(int j=0;j<M;j++){ if(j>=count)break; if(x[j][b].scale!=0.f){any_nz=true;break;} }
            if(!any_nz)continue;
            if(b+4<blocks){
                const int po=(b+4)*16;
                _mm_prefetch(reinterpret_cast<const char*>(pa+po), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pb+po), _MM_HINT_T0);
            }
            auto rawA=_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pa+b*16)));
            auto wA=_mm256_shuffle_epi8(lut,_mm256_and_si256(_mm256_or_si256(rawA,_mm256_slli_epi16(rawA,4)),mask));
            auto awA=_mm256_abs_epi8(wA);
            float scA=e8m0_half_f32(sa[b]);

            auto rawB=_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pb+b*16)));
            auto wB=_mm256_shuffle_epi8(lut,_mm256_and_si256(_mm256_or_si256(rawB,_mm256_slli_epi16(rawB,4)),mask));
            auto awB=_mm256_abs_epi8(wB);
            float scB=e8m0_half_f32(sb[b]);

            for(int j=0;j<M;j++){
                if(j>=count)break;
                const auto& a=x[j][b];
                if(a.scale==0.f)continue;
                auto q=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.q));
                auto dA=_mm256_madd_epi16(_mm256_maddubs_epi16(awA,_mm256_sign_epi8(q,wA)),ones);
                auto dB=_mm256_madd_epi16(_mm256_maddubs_epi16(awB,_mm256_sign_epi8(q,wB)),ones);
                accA[j]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(dA),_mm256_set1_ps(scA*a.scale),accA[j]);
                accB[j]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(dB),_mm256_set1_ps(scB*a.scale),accB[j]);
            }
        }
        float* outA = out + (pair_r * 2) * count;
        float* outB = out + (pair_r * 2 + 1) * count;
        for(int j=0;j<count;j++){
            outA[j]=hsum256_ps_avx2(accA[j]);
            outB[j]=hsum256_ps_avx2(accB[j]);
        }
    }
}

void dot_cpu_q8(const uint8_t* p,const uint8_t* s,const CpuQ8* const* x,
                int count,int blocks,float* out) noexcept {
    if(count==1)dot_q8<1>(p,s,x,1,blocks,out);
    else if(count==2)dot_q8<2>(p,s,x,2,blocks,out);
    else if(count==3)dot_q8<3>(p,s,x,3,blocks,out);
    else if(count==4)dot_q8<4>(p,s,x,4,blocks,out);
    else dot_q8<8>(p,s,x,count,blocks,out);
}

void dot_cpu_q8_4rows(const uint8_t* p, size_t pstride, const uint8_t* s, size_t sstride,
                      const CpuQ8* const* x, int count, int blocks, float* out) noexcept {
    if(count==1)      dot_q8_4r<1>(p,pstride,s,sstride,x,1,blocks,out);
    else if(count==2) dot_q8_4r<2>(p,pstride,s,sstride,x,2,blocks,out);
    else if(count==3) dot_q8_4r<3>(p,pstride,s,sstride,x,3,blocks,out);
    else if(count==4) dot_q8_4r<4>(p,pstride,s,sstride,x,4,blocks,out);
    else {
        for(int r=0;r<4;r++) dot_q8<8>(p+r*pstride,s+r*sstride,x,count,blocks,out+r*count);
    }
}

// Eigen rational tanh approximation (clamped at +-7.9053) + BF16 rounding for clamped ReLU^2
static inline __m256 tanh8_avx2(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(7.90531110763549805f)), _mm256_set1_ps(-7.90531110763549805f));
    const __m256 x2 = _mm256_mul_ps(x, x);
    __m256 p = _mm256_fmadd_ps(x2, _mm256_set1_ps(-2.76076847742355e-16f), _mm256_set1_ps(2.00018790482477e-13f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-8.60467152213735e-11f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(5.12229709037114e-08f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.48572235717979e-05f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(6.37261928875436e-04f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(4.89352455891786e-03f));
    p = _mm256_mul_ps(p, x);
    __m256 q = _mm256_fmadd_ps(x2, _mm256_set1_ps(1.19825839466702e-06f), _mm256_set1_ps(1.18534705686654e-04f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(2.26843463243900e-03f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(4.89352518554385e-03f));
    const __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    const __m256 tiny = _mm256_cmp_ps(ax, _mm256_set1_ps(0.0004f), _CMP_LT_OQ);
    return _mm256_blendv_ps(_mm256_div_ps(p, q), x, tiny);
}

static inline __m256 bf16_round8_avx2(__m256 v) noexcept {
    __m256i u = _mm256_castps_si256(v);
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    u = _mm256_add_epi32(u, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb));
    u = _mm256_and_si256(u, _mm256_set1_epi32(static_cast<int>(0xFFFF0000u)));
    return _mm256_castsi256_ps(u);
}

void nc_clamped_relu2_avx2_impl(float* x, int n, float clamp_scale) noexcept {
    const __m256 z = _mm256_setzero_ps();
    const __m256 vc = _mm256_set1_ps(clamp_scale);
    const __m256 vinv = _mm256_set1_ps(1.0f / clamp_scale);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        if (_mm256_movemask_ps(_mm256_cmp_ps(v, z, _CMP_GT_OQ)) == 0) {
            _mm256_storeu_ps(x + i, z);
        } else {
            __m256 pos = _mm256_max_ps(v, z);
            __m256 c = bf16_round8_avx2(_mm256_mul_ps(vc, tanh8_avx2(_mm256_mul_ps(pos, vinv))));
            __m256 r = bf16_round8_avx2(_mm256_mul_ps(c, c));
            _mm256_storeu_ps(x + i, _mm256_and_ps(r, _mm256_cmp_ps(c, z, _CMP_GT_OQ)));
        }
    }
    for (; i < n; ++i) {
        float v = x[i];
        if (v <= 0.0f) { x[i] = 0.0f; continue; }
        float c = clamp_scale * std::tanh(v / clamp_scale);
        uint32_t u; std::memcpy(&u, &c, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        std::memcpy(&c, &u, 4);
        float sq = c > 0.0f ? c * c : 0.0f;
        std::memcpy(&u, &sq, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        std::memcpy(&x[i], &u, 4);
    }
}

// ReLU^2-sparse MXFP4 32-weight block dot product: skips zero 8-float quarters (bit-exact with dense FP32!)
static inline __m256 mx_blk_sp_avx2(const uint8_t* wp, const float* xs, uint8_t qmask, __m128i lut, __m128i m0f) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp));
    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
    __m256 a = _mm256_setzero_ps(), b = _mm256_setzero_ps();
    if (qmask & 3u) {
        const __m128i e0 = _mm_unpacklo_epi8(lo, hi);
        if (qmask & 1u) a = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0)), _mm256_loadu_ps(xs));
        if (qmask & 2u) b = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e0, 8))), _mm256_loadu_ps(xs + 8));
    }
    if (qmask & 12u) {
        const __m128i e1 = _mm_unpackhi_epi8(lo, hi);
        if (qmask & 4u) a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e1)), _mm256_loadu_ps(xs + 16), a);
        if (qmask & 8u) b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e1, 8))), _mm256_loadu_ps(xs + 24), b);
    }
    return _mm256_add_ps(a, b);
}

template <int R>
static void rows_mx_sp_r(const uint8_t* p0, size_t pstride, const uint8_t* s0, size_t sstride,
                         int nb, const float* x, const uint8_t* nz4, float* out) noexcept {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc[R];
    const uint8_t* wr[R];
    const uint8_t* sr[R];
    for (int r = 0; r < R; ++r) {
        acc[r] = _mm256_setzero_ps();
        wr[r] = p0 + (size_t)r * pstride;
        sr[r] = s0 + (size_t)r * sstride;
    }
    for (int b = 0; b < nb; ++b) {
        const uint8_t m = nz4[b];
        if (!m) continue;
        if (b + 4 < nb) {
            for (int r = 0; r < R; ++r) _mm_prefetch(reinterpret_cast<const char*>(wr[r] + (b + 4) * 16), _MM_HINT_T0);
        }
        const float* xb = x + (b << 5);
        for (int r = 0; r < R; ++r) {
            const uint8_t e = sr[r][b];
            if (e == 0) continue;
            acc[r] = _mm256_fmadd_ps(mx_blk_sp_avx2(wr[r] + (b << 4), xb, m, lut, m0f),
                                     _mm256_set1_ps(e8m0_half_f32(e)), acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum256_ps_avx2(acc[r]);
}

void nc_mxfp4_rows_sparse_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                    const uint8_t* scale_base, size_t scale_stride,
                                    int nrows, int K, const float* x, float* out) noexcept {
    const int nb = K >> 5;
    uint8_t nz4[256];
    const __m256 z = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        uint8_t m = 0;
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 0),  z, _CMP_NEQ_OQ))) m |= 1u;
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 8),  z, _CMP_NEQ_OQ))) m |= 2u;
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 16), z, _CMP_NEQ_OQ))) m |= 4u;
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 24), z, _CMP_NEQ_OQ))) m |= 8u;
        nz4[b] = m;
    }
    int r = 0;
    for (; r + 4 <= nrows; r += 4) {
        rows_mx_sp_r<4>(packed_base + (size_t)r * packed_stride, packed_stride,
                        scale_base + (size_t)r * scale_stride, scale_stride, nb, x, nz4, out + r);
    }
    for (; r + 2 <= nrows; r += 2) {
        rows_mx_sp_r<2>(packed_base + (size_t)r * packed_stride, packed_stride,
                        scale_base + (size_t)r * scale_stride, scale_stride, nb, x, nz4, out + r);
    }
    if (r < nrows) {
        rows_mx_sp_r<1>(packed_base + (size_t)r * packed_stride, packed_stride,
                        scale_base + (size_t)r * scale_stride, scale_stride, nb, x, nz4, out + r);
    }
}

template <int M>
static void rows_mx_sp_m(const uint8_t* packed_base, size_t packed_stride,
                         const uint8_t* scale_base, size_t scale_stride,
                         int nrows, int nb, const float* const* xs,
                         const uint8_t nz4_m[][256], const uint8_t* nz4_u,
                         float* out_row_major, int out_stride) noexcept {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    int r = 0;
    if constexpr (M == 2) {
        for (; r + 2 <= nrows; r += 2) {
            const uint8_t* wr0 = packed_base + (size_t)r * packed_stride;
            const uint8_t* sr0 = scale_base + (size_t)r * scale_stride;
            const uint8_t* wr1 = wr0 + packed_stride;
            const uint8_t* sr1 = sr0 + scale_stride;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t um = nz4_u[b];
                if (!um) continue;
                const uint8_t e0 = sr0[b], e1 = sr1[b];
                if ((e0 | e1) == 0) continue;
                if (b + 4 < nb) {
                    _mm_prefetch(reinterpret_cast<const char*>(wr0 + (b + 4) * 16), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(wr1 + (b + 4) * 16), _MM_HINT_T0);
                }
                const int off = b << 5;
                const uint8_t m0 = nz4_m[0][b], m1 = nz4_m[1][b];
                const float* x0 = xs[0] + off;
                const float* x1 = xs[1] + off;
                auto do_row = [&](const uint8_t* wr, uint8_t e, __m256& c0, __m256& c1) {
                    if (e == 0) return;
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + (b << 4)));
                    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
                    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
                    const __m256 sc = _mm256_set1_ps(e8m0_half_f32(e));
                    __m256 w0, w1, w2, w3;
                    if (um & 3u) {
                        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
                        if (um & 1u) w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), sc);
                        if (um & 2u) w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), sc);
                    }
                    if (um & 12u) {
                        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);
                        if (um & 4u) w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), sc);
                        if (um & 8u) w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), sc);
                    }
                    if (m0) {
                        if (m0 & 1u) c0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + 0), c0);
                        if (m0 & 2u) c0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + 8), c0);
                        if (m0 & 4u) c0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x0 + 16), c0);
                        if (m0 & 8u) c0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x0 + 24), c0);
                    }
                    if (m1) {
                        if (m1 & 1u) c1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + 0), c1);
                        if (m1 & 2u) c1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + 8), c1);
                        if (m1 & 4u) c1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x1 + 16), c1);
                        if (m1 & 8u) c1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x1 + 24), c1);
                    }
                };
                do_row(wr0, e0, a00, a01);
                do_row(wr1, e1, a10, a11);
            }
            float* d0 = out_row_major + (size_t)r * out_stride;
            float* d1 = d0 + out_stride;
            d0[0] = hsum256_ps_avx2(a00); d0[1] = hsum256_ps_avx2(a01);
            d1[0] = hsum256_ps_avx2(a10); d1[1] = hsum256_ps_avx2(a11);
        }
    }
    for (; r < nrows; ++r) {
        const uint8_t* wr = packed_base + (size_t)r * packed_stride;
        const uint8_t* sr = scale_base + (size_t)r * scale_stride;
        __m256 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t um = nz4_u[b];
            if (!um) continue;
            const uint8_t e = sr[b];
            if (e == 0) continue;
            if (b + 4 < nb) _mm_prefetch(reinterpret_cast<const char*>(wr + (b + 4) * 16), _MM_HINT_T0);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
            const __m256 sc = _mm256_set1_ps(e8m0_half_f32(e));
            __m256 w0, w1, w2, w3;
            if (um & 3u) {
                const __m128i e0 = _mm_unpacklo_epi8(lo, hi);
                if (um & 1u) w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0)), sc);
                if (um & 2u) w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e0, 8))), sc);
            }
            if (um & 12u) {
                const __m128i e1 = _mm_unpackhi_epi8(lo, hi);
                if (um & 4u) w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e1)), sc);
                if (um & 8u) w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e1, 8))), sc);
            }
            const int off = b << 5;
            for (int m = 0; m < M; ++m) {
                const uint8_t mm = nz4_m[m][b];
                if (!mm) continue;
                const float* xb = xs[m] + off;
                __m256 a = acc[m];
                if (mm & 1u) a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0), a);
                if (mm & 2u) a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), a);
                if (mm & 4u) a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a);
                if (mm & 8u) a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a);
                acc[m] = a;
            }
        }
        float* dst = out_row_major + (size_t)r * out_stride;
        for (int m = 0; m < M; ++m) dst[m] = hsum256_ps_avx2(acc[m]);
    }
}

void nc_mxfp4_rows_sparse_multi_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                          const uint8_t* scale_base, size_t scale_stride,
                                          int nrows, int K, const float* const* x_ptrs,
                                          int cnt, float* out_row_major) noexcept {
    const int nb = K >> 5;
    const __m256 z = _mm256_setzero_ps();
    for (int m0 = 0; m0 < cnt; m0 += 4) {
        const int mc = (cnt - m0 < 4) ? (cnt - m0) : 4;
        if (mc == 1) {
            float tmp[64];
            for (int rr = 0; rr < nrows; rr += 64) {
                const int nr = (nrows - rr < 64) ? (nrows - rr) : 64;
                nc_mxfp4_rows_sparse_avx2_impl(packed_base + (size_t)rr * packed_stride, packed_stride,
                                               scale_base + (size_t)rr * scale_stride, scale_stride,
                                               nr, K, x_ptrs[m0], tmp);
                for (int i = 0; i < nr; ++i) out_row_major[(size_t)(rr + i) * cnt + m0] = tmp[i];
            }
            continue;
        }
        uint8_t nz4_m[4][256];
        uint8_t nz4_u[256];
        for (int b = 0; b < nb; ++b) {
            uint8_t u = 0;
            for (int m = 0; m < mc; ++m) {
                const float* xb = x_ptrs[m0 + m] + (b << 5);
                uint8_t mm = 0;
                if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 0),  z, _CMP_NEQ_OQ))) mm |= 1u;
                if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 8),  z, _CMP_NEQ_OQ))) mm |= 2u;
                if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 16), z, _CMP_NEQ_OQ))) mm |= 4u;
                if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(xb + 24), z, _CMP_NEQ_OQ))) mm |= 8u;
                nz4_m[m][b] = mm;
                u |= mm;
            }
            nz4_u[b] = u;
        }
        if (mc == 2)      rows_mx_sp_m<2>(packed_base, packed_stride, scale_base, scale_stride, nrows, nb, x_ptrs + m0, nz4_m, nz4_u, out_row_major + m0, cnt);
        else if (mc == 3) rows_mx_sp_m<3>(packed_base, packed_stride, scale_base, scale_stride, nrows, nb, x_ptrs + m0, nz4_m, nz4_u, out_row_major + m0, cnt);
        else              rows_mx_sp_m<4>(packed_base, packed_stride, scale_base, scale_stride, nrows, nb, x_ptrs + m0, nz4_m, nz4_u, out_row_major + m0, cnt);
    }
}

// ============================================================================
// Phase 3 Step 9: PRQuant C -> C+k Input Activation Gather + Single MXFP4 GEMM
// ============================================================================
void nc_prquant_gather_f32_avx2_impl(const float* src, float* dst, int orig_cols,
                                     const int32_t* perm_idx, const int32_t* tail_src_idx,
                                     int tail_k) noexcept {
    if (perm_idx) {
        int i = 0;
        for (; i + 8 <= orig_cols; i += 8) {
            const __m256i idx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(perm_idx + i));
            const __m256 v = _mm256_i32gather_ps(src, idx, 4);
            _mm256_storeu_ps(dst + i, v);
        }
        for (; i < orig_cols; ++i) dst[i] = src[perm_idx[i]];
    } else {
        std::memcpy(dst, src, (size_t)orig_cols * sizeof(float));
    }
    float* tail_dst = dst + orig_cols;
    for (int j = 0; j < tail_k; ++j) {
        const int32_t sidx = tail_src_idx[j];
        tail_dst[j] = (sidx >= 0) ? src[sidx] : 0.0f;
    }
}

void nc_prquant_mxfp4_gemm_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                     const uint8_t* scale_base, size_t scale_stride,
                                     int nrows, int orig_cols,
                                     const int32_t* perm_idx, const int32_t* tail_src_idx, int tail_k,
                                     const float* const* x_ptrs, int cnt,
                                     float* out_row_major) noexcept {
    const int ext_cols = orig_cols + tail_k;
    if (cnt <= 0 || nrows <= 0 || ext_cols <= 0 || (ext_cols & 31) != 0) return;
    std::vector<float> ext_buf((size_t)cnt * (size_t)ext_cols);
    std::vector<const float*> ext_ptrs((size_t)cnt);
    for (int m = 0; m < cnt; ++m) {
        float* dst = ext_buf.data() + (size_t)m * (size_t)ext_cols;
        nc_prquant_gather_f32_avx2_impl(x_ptrs[m], dst, orig_cols, perm_idx, tail_src_idx, tail_k);
        ext_ptrs[(size_t)m] = dst;
    }
    if (cnt == 1) {
        nc_mxfp4_rows_sparse_avx2_impl(packed_base, packed_stride, scale_base, scale_stride,
                                       nrows, ext_cols, ext_ptrs[0], out_row_major);
    } else {
        nc_mxfp4_rows_sparse_multi_avx2_impl(packed_base, packed_stride, scale_base, scale_stride,
                                             nrows, ext_cols, ext_ptrs.data(), cnt, out_row_major);
    }
}
}
#endif
