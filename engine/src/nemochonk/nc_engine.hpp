// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::nemochonk {

// Borrowed for the callback only. Target is a trunk MoE ordinal, not a
// checkpoint layer. Confidence is normalized sigmoid mass, not P(hit).
struct NcExpertHint {
    int target, ahead, row;
    int ids[10];
    float confidence[10];
};
using NcHintSink = void (*)(void*, const NcExpertHint&);

struct NcEngineOpts {
    std::string model_dir;
    std::string dense_quant = "bf16";
    std::string placement = "auto";
    bool tp_replicate_shared = true;
    std::string tp_wire = "fp32";
    int tp_mx_q8 = -1;          // -1 follows q8all or Q6, 0 BF16 or 1 Q8 for routed decode and verification.
    bool tp_wy = true;
    bool tp_pack = true;
    bool tp_pack_relu = false;
    bool tp_parallel = true;
    bool tp_local = true;
    bool tp_wide = true;
    bool tp_wide_verify = true;
    bool tp_measure_launch = false;
    bool tp_rsag = false;
    bool tp_pp_bf16 = false;     // Only the long prefill exchanges.
    int tp_stripes = 32;
    bool graphs = false;
    bool stable = false;
    bool split_fast = false;
    bool split_early_cpu = false;
    int hint_ahead = 1;
    NcHintSink hint_sink = nullptr;
    void* hint_context = nullptr;
    bool split_pipe = false;
    int stage_min = 0;      // 0 disables staging, otherwise minimum prefill batch
    int stage_batch = 48;   // experts per double-buffered staging slab
    int stage_warm = 0;     // maximum replacements per layer per staged chunk
    int cache_warm = 0;     // cumulative prompt heat, D2D limit per staged layer/chunk
    int cache_budget = 0;   // async admissions per Base or draft+verify step, 0 disables
    bool freeze_cache = false; // override all promotion paths, not prefill arithmetic
    bool cpu_q8 = false;
    std::string expert_profile, route_trace;
    int fixed_slots = -1;
    int draft_slots = -1;   // override only the MTP MoE, not trunk placement
    int last_slots = -1;    // override trunk slots on the last split device
    float mtp_floor = 0;    // top-1 probability required to add a verification row
    bool reclaim_prefill = false;
    bool route_packet = false;
    bool split_segments = false;
    bool split_profile = false;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware PCIe mapped flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 8192;                 // max KV context length
    int max_chunk = 256;                // max prefill chunk size
    double vram_reserve_gib = 1.25;     // safety VRAM headroom per GPU
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    int mtp_depth = 3;                  // split 1..3, TP4 1..5 draft steps
    int draft_vocab = 0;                // FR-Spec JA-protected draft lm_head shortlist size (0 = full vocab)
    bool suffix_draft = false;          // SuffixDecoding VRAM-0 CPU hybrid drafter with lazy batched MTP KV catchup
    int suffix_min_match = 3;           // Minimum matching suffix length for SuffixDecoding (>=3)
    bool async_route = false;           // Zero-bubble async GPU pipeline: enqueue split_hot+mixer+shared before route sync
    bool specter_depth = false;         // Specter cost-model online dynamic MTP depth K* & floor
    EvictConfig evict{};                // Phase 2 Step 1: EVICT MoE cost-aware adaptive verification length
    SpAcConfig  spac{};                 // Phase 2 Step 2: MoE-SpAc verification-window-coupled cache & dispatch control
    SpHybriConfig sp_hybri{};           // Phase 2 Step 3: SP-MoE 3-way overlap + HybriMoE descending load scheduling
    PsrConfig   psr{};                  // Phase 2 Step 4: Prefetch-Steered Routing (exact <=2 in-flight H2D / steered)
    EatConfig   eat{};                  // Phase 2 Step 5: EAT entropy-driven early thinking termination
    CecarConfig cecar{};                // Phase 2B Step 6: CECAR ML eviction & cache-conditional pruning
    float cache_bias = 0.0f;            // Opt-in VRAM cache-biased MoE router tie-break (Strata PR #11523, decode T<=8, 0=lossless)
    MtiConfig   mti{};                  // Phase 2B Step 7: MTI sparse entropy-triggered CFG
    CusumConfig cusum{};                // Phase 2B Step 7: LoopBench internal-state CUSUM guard
    LsaIndexConfig lsa{};               // Phase 3 Step 8: LongCat Sparse Attention + IndexServe K_index
    bool fuse_ops = true;               // B-1 fused wide_write_read_rmsnorm + zero-copy mapped add_rmsnorm
    bool apto_steal = false;            // Stage 4 Apto Deque self-adaptive GPU work-stealing on T>=3 & M>=apto_min_cold
    int apto_min_cold = 12;             // Minimum cold experts per layer to trigger GPU slab work-stealing
    std::string kv_quant = "bf16";      // Phase 3 DSA KV cache format: bf16 (default) or tq4 (TurboQuant 4-bit FWHT+Lloyd-Max)
    bool quest_pages = false;           // Phase 3 Quest non-eviction page-pruned DSA indexer (64-tok pages, active >8K ctx)
    std::string expert_quant = "mxfp4"; // Phase 4 MoE expert format: mxfp4 (default), qtip3_vram_mxfp4_ram (Hybrid), qtip3
    std::string qtip_sidecar;           // Path to .ncqtip ("NCQTIP01") sidecar file
    std::string prquant_manifest;       // Phase 3 Step 9: optional PRQuant manifest (JSON or PRQMXFP4 binary; empty=existing path)
    std::string trunk_override;         // Optional compact GGUF path overriding matching trunk tensors (e.g., CHiPS abliteration)
    int prefix_cache_slots = 6;         // --serve Host-RAM hybrid prefix cache slots (0 disables)
    int prefix_cache_max_mb = 2048;     // --serve Host-RAM hybrid prefix cache byte budget (MiB)
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    std::string cvec_file;              // NCV1 projection after each wide residual write
    float cvec_scale = 1.0f;
    int cvec_first = 0, cvec_last = 1000000; // inclusive block indices
    bool quiet = false;

    void resolve_freeze() {
        if (freeze_cache) cache_budget = cache_warm = stage_warm = promote_thresh = 0;
    }
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t lru_promotions = 0;
    uint64_t cache_d2d = 0, cache_submits = 0, cache_commits = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t suffix_steps = 0;
    uint64_t suffix_drafted = 0;
    uint64_t suffix_accepted = 0;
    uint64_t apto_steals = 0;
    uint64_t apto_experts_gpu = 0;
    uint64_t cpu_groups = 0, draft_misses = 0, draft_lookups = 0, draft_calls = 0;
    uint64_t widths[4] = {}, reload_bytes = 0;
    double draft_ms = 0, verify_ms = 0, hot_ms = 0, wait_ms = 0, draft_wait_ms = 0;
    uint64_t four_windows = 0, four_misses = 0, four_groups = 0;
    double four_hot_ms = 0, four_verify_ms = 0;

    void reset() {
        *this = NcStats{};
    }
};

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU
    std::vector<double> kv_state_gib;  // per GPU
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
};

struct NcSampleOpts {
    float temp = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;
    uint64_t rng_state = 42;
};

// Complete host-RAM snapshot of NemoChonk's hybrid sequence state (GDP + DSA KV + Quest + MTP).
struct NcStateCheckpoint {
    std::vector<int> tokens;
    int pos = 0;
    int mtp_pos = 0;
    bool kv_tq4 = false;
    bool quest_pages = false;
    bool lsa_enable = false;
    bool idx_k_int8 = false;

    struct GdpLayerSnap {
        std::vector<uint16_t> q_conv, k_conv, v_conv;
        std::vector<float> ssm;
    };
    struct DsaLayerSnap {
        int len = 0;
        int n_pages = 0;
        std::vector<uint32_t> k_q4, v_q4;
        std::vector<uint16_t> k_scale, v_scale;
        std::vector<uint16_t> k_cache, v_cache;
        std::vector<uint16_t> idx_k_cache;
        std::vector<int8_t>   idx_k_q8;
        std::vector<uint16_t> idx_k_scale;
        std::vector<uint16_t> idx_k_min, idx_k_max;
    };

    std::vector<GdpLayerSnap> gdp;
    std::vector<DsaLayerSnap> dsa;      // trunk DSA layers [0..num_dsa_layers-1], plus optional MTP at back
    std::vector<uint16_t> saved_last_h; // bf16[dim]

    size_t ram_bytes() const {
        size_t b = tokens.size() * sizeof(int) + saved_last_h.size() * sizeof(uint16_t);
        for (const auto& g : gdp) {
            b += (g.q_conv.size() + g.k_conv.size() + g.v_conv.size()) * sizeof(uint16_t);
            b += g.ssm.size() * sizeof(float);
        }
        for (const auto& d : dsa) {
            b += (d.k_q4.size() + d.v_q4.size()) * sizeof(uint32_t);
            b += (d.k_scale.size() + d.v_scale.size() + d.k_cache.size() + d.v_cache.size() +
                  d.idx_k_cache.size() + d.idx_k_scale.size() + d.idx_k_min.size() + d.idx_k_max.size()) * sizeof(uint16_t);
            b += d.idx_k_q8.size() * sizeof(int8_t);
        }
        return b;
    }
};

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0)
    void reset_state();

    // Save/restore complete hybrid sequence state (GDP + DSA KV + Quest + MTP) for prefix caching.
    bool save_checkpoint(const std::vector<int>& committed_tokens, NcStateCheckpoint& out, std::string& err);
    bool restore_checkpoint(const NcStateCheckpoint& cp, bool& kv_reused_in_vram, std::string& err);

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err);
    bool step_mtp_sample(int last_token, int depth, NcSampleOpts& sample, std::vector<int>& out_tokens, std::string& err);
    bool set_mtp_floor(float floor);

    // Teacher-forced quality check. Run the actual draft+verify graph,
    // expose its first target distribution, and commit exactly one row.
    bool score_mtp(int token,int depth,std::vector<float>& logits,int& best,std::string& err);

    // Phase 2 Step 5 (EAT): evaluate a virtual probe token (e.g., [/THINK]) for 1 step WITHOUT
    // mutating KV cache, GDP recurrent states, or MTP state, returning 1-token Shannon entropy H_t.
    bool probe_virtual_token_entropy(int probe_tok, float& out_entropy, std::string& err);

    // Phase 2B Step 7 (MTI / CUSUM): zero-pass 4-byte GPU entropy of last step logits + optional 6 KiB hidden read.
    bool read_last_step_entropy_and_hidden(float& out_entropy, std::vector<float>* out_hidden_f32, std::string& err);

    // Phase 2B Step 7 (MTI): 1-step read-only weak-condition CFG pass reusing KV cache (zero KV/GDP mutation).
    bool eval_mti_cfg_token(int prev_tok, float gamma, NcSampleOpts* sample, int& out_guided_tok, std::string& err);

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void reset_stats() { stats_.reset(); }
    int cur_pos() const { return cur_pos_; }
    int max_ctx() const { return opts_.max_ctx; }

private:
    bool step_split(int token,int depth,std::vector<int>& out,std::string& err,
                    std::vector<float>* first_logits, NcSampleOpts* sample = nullptr);
    struct Tp;
    std::unique_ptr<Tp> tp_;
    struct Cvec;
    bool load_local(const NcEngineOpts&,int,std::string&,const Cvec* shared_cvec=nullptr);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
    std::vector<int> live_tokens_;
    int live_mtp_pos_ = 0;
};

}  // namespace strata::nemochonk
