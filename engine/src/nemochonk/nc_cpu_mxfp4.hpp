// engine/src/nemochonk/nc_cpu_mxfp4.hpp - Runtime-dispatched AVX2+FMA / ARM64 NEON / scalar MXFP4 + Strata S_K CPU expert engine.
#pragma once

#include "strata/quant/sk_codecs.hpp"

#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

namespace strata::nemochonk {

enum class ExpertFmt : uint8_t {
    MXFP4 = 0, // Official OCP MXFP4 (E2M1 nibbles + UE8M0/32w scales)
    S4_K  = 1, // Strata S4_K (134 B / 256w, fwht64)
    S3_K  = 2, // Strata S3_K (102 B / 256w, fwht64)
    S2_K  = 3, // Strata S2_K (70  B / 256w, fwht64)
    QTIP3 = 4, // Phase 4 QTIP 3.0bit Bitshift Trellis (L=14/16, K=3, T_seq=256, had128)
};

// A grouped CPU expert job: ONE expert evaluated across `count` (1..8) tokens in one pass over weight bytes!
struct CpuExpertGroup {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    const uint8_t* w1_packed = nullptr;  // MXFP4 w1, S_K w1, or QTIP3 w1_trellis bytes
    const uint8_t* w1_scale  = nullptr;  // MXFP4 w1 UE8M0 scales, or QTIP3 w1_sv_fp16 (null for S_K)
    const uint8_t* w2_packed = nullptr;  // MXFP4 w2, S_K w2, or QTIP3 w2_trellis bytes
    const uint8_t* w2_scale  = nullptr;  // MXFP4 w2 UE8M0 scales, or QTIP3 w2_sv_fp16 (null for S_K)
    const float* qtip_su_w1  = nullptr;
    const float* qtip_su_w2  = nullptr;
    const float* qtip_lut    = nullptr;
    int qtip_L_bits          = 14;
    int qtip_cb              = 3;
    int qtip_k_w1            = 3; // 2 (2.0bit) or 3 (3.0bit)
    int qtip_k_w2            = 3; // 2 (2.0bit) or 3 (3.0bit)
    int count = 0;                       // 1..8 tokens hitting this expert
    int token_idx[8] = {};
    float weight[8]  = {};
};

// Backwards-compatible single-token task helper (used by unit tests)
struct CpuExpertTask {
    const uint8_t* w1_packed = nullptr;
    const uint8_t* w1_scale  = nullptr;
    const uint8_t* w2_packed = nullptr;
    const uint8_t* w2_scale  = nullptr;
    const float*   latent_in = nullptr;
    float          weight    = 1.0f;
    int            token_idx = 0;
};

// Active CPU MXFP4 ISA name ("avx2-fma", "neon", or "scalar")
const char* active_mxfp4_cpu_isa() noexcept;
bool nc_cpu_has_avx2() noexcept;

struct CpuQ8 {
    int8_t q[32];
    float scale;
};
#if defined(NC_HAVE_AVX2_TU)
void pack_cpu_q8(const float*, CpuQ8*, int) noexcept;
void dot_cpu_q8(const uint8_t*, const uint8_t*, const CpuQ8* const*, int, int, float*) noexcept;
void dot_cpu_q8_4rows(const uint8_t*, size_t, const uint8_t*, size_t, const CpuQ8* const*, int, int, float*) noexcept;
void nc_clamped_relu2_avx2_impl(float* x, int n, float clamp_scale) noexcept;
void nc_mxfp4_rows_sparse_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                    const uint8_t* scale_base, size_t scale_stride,
                                    int nrows, int K, const float* x, float* out) noexcept;
void nc_mxfp4_rows_sparse_multi_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                          const uint8_t* scale_base, size_t scale_stride,
                                          int nrows, int K, const float* const* x_ptrs,
                                          int cnt, float* out_row_major) noexcept;
// Phase 3 Step 9: PRQuant C -> C+k input activation gather + single extended MXFP4 GEMM
void nc_prquant_gather_f32_avx2_impl(const float* src, float* dst, int orig_cols,
                                     const int32_t* perm_idx, const int32_t* tail_src_idx,
                                     int tail_k) noexcept;
void nc_prquant_mxfp4_gemm_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                     const uint8_t* scale_base, size_t scale_stride,
                                     int nrows, int orig_cols,
                                     const int32_t* perm_idx, const int32_t* tail_src_idx, int tail_k,
                                     const float* const* x_ptrs, int cnt,
                                     float* out_row_major) noexcept;
#endif
void nc_qtip_had128_su_cpu(const float* src, const float* su, float* dst, int K) noexcept;
void nc_qtip_gemv_scalar_ref(const uint32_t* W_trellis, const uint16_t* sv_fp16,
                             const float* x_rot, float* out,
                             int R, int K, int L_bits, int codebook_id, const float* lut,
                             int K_bits = 3) noexcept;
void nc_qtip_gemv_avx2_4r(const uint32_t* W_trellis, const uint16_t* sv_fp16,
                          const float* x_rot, float* out,
                          int R, int K, int L_bits, const float* lut) noexcept;
void nc_qtip_k2_hybq4_avx2_4r(const uint32_t* W_trellis, const uint16_t* sv_fp16,
                              const float* const* x_ptrs, int cnt, float* out_row_major,
                              int R, int K, int L_bits, const float* lut16) noexcept;
void nc_qtip_k2_hybq8_avx2_4r(const uint32_t* W_trellis, const uint16_t* sv_fp16,
                              const float* const* x_ptrs, int cnt, float* out_row_major,
                              int R, int K, int L_bits, const float* lut256) noexcept;

class CpuMxfp4Pool {
public:
    explicit CpuMxfp4Pool(int num_threads = 0, bool stable = false, bool q8 = false);
    ~CpuMxfp4Pool();

    CpuMxfp4Pool(const CpuMxfp4Pool&) = delete;
    CpuMxfp4Pool& operator=(const CpuMxfp4Pool&) = delete;

    int num_threads() const { return num_threads_; }

    // Fast grouped execution (1..8 tokens per expert read): supports MXFP4 + S4_K + S3_K + S2_K!
    // latent_in_all: [n_tokens, latent_dim] FP32
    // out_accum:     [n_tokens, latent_dim] FP32 (caller zeroes before call)
    void run_groups(const CpuExpertGroup* groups, int n_groups,
                    const float* latent_in_all, float* out_accum, int n_tokens,
                    int latent_dim, int inter_dim, float clamp_scale);

    // Zero-syscall async dispatch on persistent coordinator thread (avoids pthread_create per MoE layer)
    void start_groups_async(const CpuExpertGroup* groups, int n_groups,
                            const float* latent_in_all, float* out_accum, int n_tokens,
                            int latent_dim, int inter_dim, float clamp_scale);
    void wait_groups_async();

    // Single-task convenience wrapper (unit tests)
    void run_tasks(const CpuExpertTask* tasks, int n_tasks,
                   float* out_accum, int n_tokens,
                   int latent_dim, int inter_dim, float clamp_scale);

private:
    void worker_loop(int tid);
    void async_loop();
    void run_single_range(int tid);

    int num_threads_ = 1;
    bool stable_ = false;
    bool q8_ = false, use_q8_ = false;
    std::vector<CpuQ8> q8_input_, q8_inter_;
    std::vector<float> partial_;
    bool use_avx2_ = false;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> done_count_{0};

    const CpuExpertGroup* cur_groups_ = nullptr;
    int cur_n_groups_ = 0;
    const float* cur_latent_all_ = nullptr;
    float* cur_out_ = nullptr;
    int cur_n_tokens_ = 0;
    int cur_latent_dim_ = 768;
    int cur_inter_dim_ = 4096;
    float cur_clamp_ = 16.0f;

    // Pre-transformed Q8_1_G64 fwht64 activations for S_K experts [n_tokens * (latent_dim/64)]
    bool has_sk_groups_ = false;
    bool has_qtip_groups_ = false;
    std::vector<float> qtip_x_rot_;
    std::vector<strata::quant::sk::BlockQ8_1_G64> sk_x_q8_;
    std::vector<int> grp_inter_off_; // starting slot in inter_buf_ per group
    std::vector<float> inter_buf_;   // [total_group_toks * inter_dim]
    std::vector<float> tls_out_;     // [num_threads * n_tokens * latent_dim]
    std::atomic<int> phase_{0};
    alignas(64) std::atomic<int> next_work_{0};

    // Persistent async coordinator thread for GPU/CPU overlap
    std::thread async_thread_;
    alignas(64) std::atomic<uint64_t> async_epoch_{0};
    std::atomic<bool> async_done_{true};
    const CpuExpertGroup* async_groups_ = nullptr;
    int async_n_groups_ = 0;
    const float* async_latent_all_ = nullptr;
    float* async_out_ = nullptr;
    int async_n_tokens_ = 0;
    int async_latent_dim_ = 768;
    int async_inter_dim_ = 4096;
    float async_clamp_ = 16.0f;
};

// Runtime-dispatched single-row MXFP4 dot product (AVX2+FMA -> ARM64 NEON -> scalar)
float mxfp4_dot_f32_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                         const float* x, int K);

// Internal AVX2+FMA TU entry points (ONLY called when nc_cpu_has_avx2() is true; zero static initializers)
#if defined(NC_HAVE_AVX2_TU)
float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept;
void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept;
void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept;
#endif

}  // namespace strata::nemochonk
