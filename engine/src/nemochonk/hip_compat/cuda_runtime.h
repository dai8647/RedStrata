#pragma once
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#ifdef __noinline__
#undef __noinline__
#endif

#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrClockRate hipDeviceAttributeClockRate
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeGlobalMemoryBusWidth
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceDisablePeerAccess hipDeviceDisablePeerAccess
#define cudaDeviceProp hipDeviceProp_t
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaErrorNoKernelImageForDevice hipErrorNoBinaryForGpu
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaErrorStreamCaptureUnsupported hipErrorStreamCaptureUnsupported
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaError_t hipError_t
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventQuery hipEventQuery
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEvent_t hipEvent_t
#define cudaFree hipFree
#if HIP_VERSION_MAJOR < 7
#define cudaFreeHost hipHostFree
#else
#define cudaFreeHost hipFreeHost
#endif
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaGraphInstantiate hipGraphInstantiate
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphUpload hipGraphUpload
#define cudaGraph_t hipGraph_t
#define cudaHostAlloc(...) (::strata::nc_hip::host_alloc(__VA_ARGS__))
#if HIP_VERSION_MAJOR < 7
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocPortable hipHostMallocPortable
#else
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaHostAllocMapped hipHostAllocMapped
#define cudaHostAllocPortable hipHostAllocPortable
#endif
#define cudaHostGetDevicePointer(...) (::strata::nc_hip::host_get_device_pointer(__VA_ARGS__))
#define cudaHostRegister hipHostRegister
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaHostRegisterReadOnly hipHostRegisterReadOnly
#define cudaHostUnregister hipHostUnregister
#define cudaLaunchHostFunc hipLaunchHostFunc
#define cudaMalloc hipMalloc
#define cudaMallocHost(...) (::strata::nc_hip::malloc_host(__VA_ARGS__))
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaMemcpyPeer hipMemcpyPeer
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaSetDevice hipSetDevice
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDefault hipStreamDefault
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamQuery hipStreamQuery
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess
#ifndef CUDART_CB
#define CUDART_CB
#endif

namespace strata::nc_hip {
inline bool mapped_coherent_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HIP_MAPPED_COHERENT");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}
template <typename T>
inline hipError_t host_alloc(T** pointer, size_t bytes, unsigned int flags = cudaHostAllocDefault) {
#if defined(_WIN32)
    if ((flags & cudaHostAllocMapped) != 0u && mapped_coherent_enabled()) {
        flags |= hipHostMallocCoherent;
    }
#endif
    return hipHostMalloc(reinterpret_cast<void**>(pointer), bytes, flags);
}
template <typename T>
inline hipError_t malloc_host(T** pointer, size_t bytes) {
    return hipHostMalloc(reinterpret_cast<void**>(pointer), bytes, hipHostMallocDefault);
}
template <typename T>
inline hipError_t host_get_device_pointer(T** dev_ptr, void* host_ptr, unsigned int flags) {
    return hipHostGetDevicePointer(reinterpret_cast<void**>(dev_ptr), host_ptr, flags);
}
} // namespace strata::nc_hip

#ifndef __grid_constant__
#define __grid_constant__
#endif

#if defined(__HIPCC__)
#ifndef __activemask
__device__ __forceinline__ unsigned long long nc_hip_activemask() {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<unsigned long long>(__ballot(1));
#else
    return 0xffffffffULL;
#endif
}
#define __activemask() nc_hip_activemask()
#endif
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    (void)a; (void)b; return c;
#endif
}
__device__ __forceinline__ void __nanosleep(unsigned int ns) {
    (void)ns;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_sleep(1);
#endif
}
__device__ __forceinline__ void __trap() {
#if defined(__HIP_DEVICE_COMPILE__)
    abort();
#endif
}
#define __ballot_sync(m, p)      __ballot_sync(static_cast<unsigned long long>(static_cast<unsigned int>(m)), (p))
#define __shfl_sync(m, ...)      __shfl_sync(static_cast<unsigned long long>(static_cast<unsigned int>(m)), __VA_ARGS__)
#define __shfl_down_sync(m, ...) __shfl_down_sync(static_cast<unsigned long long>(static_cast<unsigned int>(m)), __VA_ARGS__)
#define __shfl_up_sync(m, ...)   __shfl_up_sync(static_cast<unsigned long long>(static_cast<unsigned int>(m)), __VA_ARGS__)

#ifndef STRATA_HIP_DPP
#define STRATA_HIP_DPP 1
#endif
namespace strata::nc_hip::dpp {
template <typename T>
__device__ __forceinline__ T shfl_xor_sync(unsigned long long mask, T value, int k, int width = 32) {
#if STRATA_HIP_DPP && defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__))
    if constexpr (sizeof(T) == 4) {
        if (__builtin_constant_p(k) && __builtin_constant_p(width) && width == 32 &&
            (k == 1 || k == 2 || k == 4 || k == 8 || k == 16)) {
            unsigned int u, r;
            __builtin_memcpy(&u, &value, 4);
            if (k == 16) r = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false);
            else if (k == 8) r = __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false);
            else if (k == 4) r = __builtin_amdgcn_mov_dpp8(u, 4 | (5 << 3) | (6 << 6) | (7 << 9) | (0 << 12) | (1 << 15) | (2 << 18) | (3 << 21));
            else if (k == 2) r = __builtin_amdgcn_mov_dpp8(u, 2 | (3 << 3) | (0 << 6) | (1 << 9) | (6 << 12) | (7 << 15) | (4 << 18) | (5 << 21));
            else r = __builtin_amdgcn_mov_dpp8(u, 1 | (0 << 3) | (3 << 6) | (2 << 9) | (5 << 12) | (4 << 15) | (7 << 18) | (6 << 21));
            T out;
            __builtin_memcpy(&out, &r, 4);
            return out;
        }
    }
#endif
    return ::__shfl_xor_sync(static_cast<unsigned long long>(static_cast<unsigned int>(mask)), value, k, width);
}
} // namespace strata::nc_hip::dpp
#define __shfl_xor_sync(...) (::strata::nc_hip::dpp::shfl_xor_sync(__VA_ARGS__))
#endif
