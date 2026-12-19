#pragma once
#include "cuda_runtime.h"
#include <hipblas/hipblas.h>

using cublasHandle_t = hipblasHandle_t;
using cublasStatus_t = hipblasStatus_t;

#define CUBLAS_STATUS_SUCCESS       HIPBLAS_STATUS_SUCCESS
#define CUBLAS_STATUS_INVALID_VALUE HIPBLAS_STATUS_INVALID_VALUE
#define CUBLAS_STATUS_ARCH_MISMATCH HIPBLAS_STATUS_ARCH_MISMATCH
#define CUBLAS_OP_N                 HIPBLAS_OP_N
#define CUBLAS_OP_T                 HIPBLAS_OP_T

#define CUBLAS_COMPUTE_32F          HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT

#define CUDA_R_32F  HIP_R_32F
#define CUDA_R_16F  HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF

#define CUBLAS_DEFAULT_MATH  0
#define CUBLAS_PEDANTIC_MATH 1

inline cublasStatus_t cublasCreate(cublasHandle_t* h) { return hipblasCreate(h); }
inline cublasStatus_t cublasDestroy(cublasHandle_t h) { return hipblasDestroy(h); }
inline cublasStatus_t cublasSetStream(cublasHandle_t h, cudaStream_t s) { return hipblasSetStream(h, s); }
inline cublasStatus_t cublasSetMathMode(cublasHandle_t, int) { return HIPBLAS_STATUS_SUCCESS; }

inline cublasStatus_t cublasGemmEx(
    cublasHandle_t handle,
    hipblasOperation_t transa, hipblasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, hipDataType Atype, int lda,
    const void* B, hipDataType Btype, int ldb,
    const void* beta,
    void* C, hipDataType Ctype, int ldc,
    hipblasComputeType_t computeType,
    hipblasGemmAlgo_t algo) {
    return hipblasGemmEx(handle, transa, transb, m, n, k,
                         alpha, A, Atype, lda, B, Btype, ldb,
                         beta, C, Ctype, ldc, computeType, algo);
}

inline cublasStatus_t cublasSgemmStridedBatched(
    cublasHandle_t handle,
    hipblasOperation_t transa, hipblasOperation_t transb,
    int m, int n, int k,
    const float* alpha,
    const float* A, int lda, long long int strideA,
    const float* B, int ldb, long long int strideB,
    const float* beta,
    float* C, int ldc, long long int strideC,
    int batchCount) {
    return hipblasSgemmStridedBatched(handle, transa, transb, m, n, k,
                                      alpha, A, lda, strideA, B, ldb, strideB,
                                      beta, C, ldc, strideC, batchCount);
}
