// engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp - Isolated AVX2+FMA MXFP4 micro-kernels (ZERO static initializers).
// Compiled with -mavx2 -mfma -mf16c (or MSVC /arch:AVX2) and ONLY reached behind runtime CPUID nc_cpu_has_avx2().
#include "nc_cpu_mxfp4.hpp"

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
    if (e <= 1) return e ? 0.5f * e8m0_to_f32_avx2(e) : 0.0f;
    uint32_t bits = static_cast<uint32_t>(e - 1) << 23;
    float v;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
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
}
#endif
