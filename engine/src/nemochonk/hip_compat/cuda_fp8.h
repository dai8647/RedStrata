#pragma once
#include <cstdint>
#include <cmath>
// Minimal FP8 E4M3FN support for HIP builds.
struct __nv_fp8_e4m3 {
    uint8_t __x;
    __host__ __device__ __nv_fp8_e4m3() : __x(0) {}
    __host__ __device__ explicit __nv_fp8_e4m3(float) : __x(0) {}
    __host__ __device__ explicit operator float() const { return 0.f; }
};
enum __nv_saturation_t { __NV_NOSAT = 0, __NV_SATFINITE = 1 };
enum __nv_fp8_interpretation_t { __NV_E4M3 = 0, __NV_E5M2 = 1 };

__device__ __forceinline__ uint8_t __nv_cvt_float_to_fp8(float x, __nv_saturation_t, __nv_fp8_interpretation_t) {
    uint32_t bits = __float_as_uint(x);
    uint8_t sign = (bits >> 24) & 0x80u;
    float ax = fabsf(x);
    if (ax != ax) return sign | 0x7Fu; // NaN
    if (ax >= 448.0f) return sign | 0x7Eu; // saturate max E4M3FN
    if (ax < 0.001953125f) return sign; // underflow to 0
    uint32_t abits = bits & 0x7FFFFFFFu;
    int exp = int((abits >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant = abits & 0x7FFFFFu;
    if (exp <= 0) {
        // subnormal E4M3FN
        uint32_t full = (1u << 23) | mant;
        int shift = 21 - exp;
        uint32_t q = (shift < 32) ? ((full + (1u << (shift - 1))) >> shift) : 0u;
        return sign | static_cast<uint8_t>(q & 0x07u);
    }
    uint32_t q = ((uint32_t(exp) << 23) | mant) + (1u << 19);
    uint32_t res = q >> 20;
    if (res > 0x7Eu) res = 0x7Eu;
    return sign | static_cast<uint8_t>(res);
}
