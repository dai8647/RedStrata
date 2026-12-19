#pragma once
#include <cstdint>
#include <cmath>
// Minimal FP8 E4M3FN support for HIP builds (full E4M3FN host/device conversion).
__host__ __device__ __forceinline__ uint8_t nc_hip_f32_to_e4m3fn(float x) {
    uint32_t bits = 0;
#ifdef __HIP_DEVICE_COMPILE__
    bits = __float_as_uint(x);
#else
    __builtin_memcpy(&bits, &x, sizeof(bits));
#endif
    uint8_t sign = (bits >> 24) & 0x80u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax != ax) return sign | 0x7Fu;         // NaN
    if (ax >= 448.0f) return sign | 0x7Eu;     // saturate max E4M3FN (448.0)
    if (ax < 0.001953125f) return sign;        // underflow to signed zero (2^-9)
    uint32_t abits = bits & 0x7FFFFFFFu;
    int exp = int((abits >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant = abits & 0x7FFFFFu;
    if (exp <= 0) {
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

__host__ __device__ __forceinline__ float nc_hip_e4m3fn_to_f32(uint8_t v) {
    uint32_t sign = (uint32_t(v & 0x80u)) << 24;
    uint32_t exp = (v >> 3) & 0x0Fu;
    uint32_t mant = v & 0x07u;
    uint32_t bits = 0;
    if (exp == 0x0Fu && mant == 0x07u) {
        bits = sign | 0x7FC00000u; // NaN
    } else if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal: (-1)^s * 2^-6 * (mant / 8) = (-1)^s * mant * 2^-9
            float val = static_cast<float>(mant) * (1.0f / 512.0f);
            return (v & 0x80u) ? -val : val;
        }
    } else {
        uint32_t f_exp = exp + (127u - 7u);
        bits = sign | (f_exp << 23) | (mant << 20);
    }
#ifdef __HIP_DEVICE_COMPILE__
    return __uint_as_float(bits);
#else
    float out = 0.0f;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

struct __nv_fp8_e4m3 {
    uint8_t __x;
    __host__ __device__ __nv_fp8_e4m3() : __x(0) {}
    __host__ __device__ explicit __nv_fp8_e4m3(float f) : __x(nc_hip_f32_to_e4m3fn(f)) {}
    __host__ __device__ explicit operator float() const { return nc_hip_e4m3fn_to_f32(__x); }
};
enum __nv_saturation_t { __NV_NOSAT = 0, __NV_SATFINITE = 1 };
enum __nv_fp8_interpretation_t { __NV_E4M3 = 0, __NV_E5M2 = 1 };

__device__ __forceinline__ uint8_t __nv_cvt_float_to_fp8(float x, __nv_saturation_t, __nv_fp8_interpretation_t) {
    return nc_hip_f32_to_e4m3fn(x);
}
