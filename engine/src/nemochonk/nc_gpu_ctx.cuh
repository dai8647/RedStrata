// engine/src/nemochonk/nc_gpu_ctx.cuh - GPU/Peer contexts, weight containers, and KV/SSM caches.
#pragma once

namespace strata::nemochonk {

struct ExpertBytes {
    size_t w1_packed = 0; // inter * (latent / 2)
    size_t w1_scale  = 0; // inter * (latent / 32)
    size_t w2_packed = 0; // latent * (inter / 2)
    size_t w2_scale  = 0; // latent * (inter / 32)
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    bool has_fused_in = false;
    NcLinearWeight w_fused_in; // Stacked [wq; wk; wv; wo_gate; w_decay; w_beta] (6->1 launch, 1x x_in read!)
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    bool has_fused_in = false; // Stacked [wq; wk; wv; idx_wk; idx_w_proj] (5->1 launch!)
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Variable-size contiguous host RAM arena holding all 512 experts (MXFP4, S4_K, S3_K, or S2_K!)
    std::unique_ptr<uint8_t[]> host_arena;
    size_t host_arena_bytes = 0;
    bool registered = false;
    int* device_map = nullptr;
    int* decode_map = nullptr;
    uint8_t* borrowed = nullptr;
    std::vector<int> decode_slots, refill;
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or QTIP3 experts (each slot = vram_expert_bytes(eb))
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;

    // Phase 4 QTIP 3.0bit / v2 mixed-precision per-layer state (opt-in via --expert-quant + --qtip-sidecar)
    int moe_ordinal = -1;
    bool use_qtip_vram = false;
    bool use_qtip_cpu = false;
    bool use_qtip_v2 = false;
    QtipExpertLayout qtip_lay{};
    int qtip_L_bits = 14;
    int qtip_codebook_id = 3;
    float* d_qtip_su_w1 = nullptr;
    float* d_qtip_su_w2 = nullptr;
    uint16_t* d_qtip_lut_bf16 = nullptr;
    uint16_t* d_qtip_lut_q4_bf16 = nullptr;
    QtipSlotDesc* d_qtip_slots = nullptr;
    std::vector<QtipSlotDesc> h_qtip_slots;
    std::vector<float> h_qtip_su_w1;
    std::vector<float> h_qtip_su_w2;
    const float* h_qtip_lut_f32 = nullptr;
    const float* h_qtip_lut_q4_f32 = nullptr;
    std::unique_ptr<uint8_t[]> qtip_host_shadow;
    size_t qtip_host_shadow_bytes = 0;
    std::vector<size_t> qtip_exp_offs;
    std::vector<QtipV2ExpertMeta> qtip_exp_meta;
    int qtip_tier1_count = 0;      // count of vram_preferred (Tier-1) experts in sidecar for this layer
    int qtip_vram_k3_slots = 0;    // pinned Tier-1 slots [0..qtip_vram_k3_slots-1] in mixed layer (0 if uniform)
    size_t qtip_tier1_bytes = 0;   // Tier-1 expert payload bytes (e.g., 2,369,024 B)
    size_t qtip_tier2_bytes = 0;   // Tier-2 / uniform expert payload bytes (e.g., 1,582,592 B)
    size_t qtip_vram_pool_bytes = 0;
    bool qtip_registered = false;

    size_t qtip_exp_bytes(int e) const noexcept {
        return (use_qtip_v2 && (size_t)e < qtip_exp_meta.size())
            ? (size_t)qtip_exp_meta[(size_t)e].byte_size
            : qtip_lay.total();
    }
    bool qtip_can_promote_expert(int e) const noexcept {
        if (!use_qtip_v2 || qtip_vram_k3_slots <= 0) return true;
        return qtip_exp_bytes(e) == qtip_tier2_bytes;
    }
    size_t vram_expert_bytes(const ExpertBytes& eb) const noexcept {
        if (!use_qtip_vram) return eb.total();
        if (use_qtip_v2) return std::max(qtip_tier1_bytes, qtip_tier2_bytes);
        return qtip_lay.total();
    }
    size_t vram_promo_bytes(int e, const ExpertBytes& eb) const noexcept {
        return use_qtip_vram ? qtip_exp_bytes(e) : eb.total();
    }
    size_t vram_pool_bytes_for_slots(int n_slots, const ExpertBytes& eb, bool with_spare) const noexcept {
        if (!use_qtip_vram) return (size_t)(n_slots + (with_spare ? 1 : 0)) * eb.total();
        if (!use_qtip_v2)   return (size_t)(n_slots + (with_spare ? 1 : 0)) * qtip_lay.total();
        const int t1 = std::min(n_slots, qtip_tier1_count);
        const int t2 = std::max(0, n_slots - t1);
        const size_t sp_b = with_spare ? ((t2 > 0 || qtip_tier1_count == 0) ? qtip_tier2_bytes : qtip_tier1_bytes) : 0;
        return (size_t)t1 * qtip_tier1_bytes + (size_t)t2 * qtip_tier2_bytes + sp_b;
    }
    const uint8_t* vram_promo_src(int e) const noexcept {
        if (!use_qtip_vram) return host_w1_p(e);
        if (use_qtip_v2 && (size_t)e < qtip_exp_offs.size()) {
            return qtip_host_shadow.get() + qtip_exp_offs[(size_t)e];
        }
        return qtip_host_shadow.get() + (size_t)e * qtip_lay.total();
    }
    uint8_t* gpu_slot_ptr(int slot, const ExpertBytes& eb) const noexcept {
        if (use_qtip_v2 && (size_t)slot < h_qtip_slots.size()) {
            return d_expert_pool + (static_cast<size_t>(h_qtip_slots[(size_t)slot].off_256) << 8);
        }
        return d_expert_pool + (size_t)slot * vram_expert_bytes(eb);
    }

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    uint64_t lru_clock = 0;
    std::unique_ptr<live::Policy> adaptive;

    // Async g.copy_stream LRU promotion state (zero g.stream stall!)
    bool promo_in_flight = false;
    int  promo_cand = -1;
    int  promo_slot = -1;
    cudaEvent_t promo_ev = nullptr;

    const uint8_t* host_w1_p(int e) const { return host_arena.get() + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_arena.get() + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s2_off) : nullptr; }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const { return d_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    // Device-local NCV1 row: rank scales followed by rank basis vectors.
    const float* d_cvec = nullptr;
    int cvec_rank = 0;
    void project_streams(float* x, int n, int H, int R, cudaStream_t stream) const {
        if (cvec_rank)
            nc_cvec_project(x, d_cvec + cvec_rank, d_cvec, cvec_rank, n, H, R, stream);
    }

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
    // Phase 6B-2: Zero-History MTP verify fused buffer [4, 18528] (148 KiB/layer vs 3.55 MiB/layer)
    __nv_bfloat16* ver_fused = nullptr;
};

struct DsaCache {
    __nv_bfloat16* k_cache = nullptr;
    __nv_bfloat16* v_cache = nullptr;
    uint32_t*      k_q4 = nullptr;
    __half*        k_scale = nullptr;
    uint32_t*      v_q4 = nullptr;
    __half*        v_scale = nullptr;
    __nv_bfloat16* idx_k_cache = nullptr;      // BF16 K_index (VRAM or mapped Host RAM)
    int8_t*        idx_k_q8 = nullptr;         // IndexServe INT8 K_index [max_ctx, 128] (VRAM or mapped Host RAM)
    __half*        idx_k_scale = nullptr;      // IndexServe per-token scale [max_ctx]
    void*          h_idx_k_host = nullptr;     // Pinned host allocation when idx_k_host_offload=true
    void*          h_idx_k_scale_host = nullptr;
    bool           idx_k_is_int8 = false;
    bool           idx_k_is_host = false;
    __nv_bfloat16* idx_k_min = nullptr;
    __nv_bfloat16* idx_k_max = nullptr;
    // Phase 3 Step 8 (LSA-16): tight 16-token INT8 conservative envelopes in VRAM (~18 MiB total at 128K)
    int8_t*        lsa_min_q8 = nullptr;
    int8_t*        lsa_max_q8 = nullptr;
    __half*        lsa_env_scale = nullptr;
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
    DsaCache cache;
    int pos = 0;
};

struct GpuCtx {
    int8_t* act=nullptr;
    // Do not alias the two readers of the wide residual. A draft catch-up
    // may also use the attention slot before the verification head runs.
    enum class Slot {Attn, Shortcut, Ffn, Latent, Gdp, Head, Relu, Count};
    static constexpr int stride=4*4096*9/8;
    int8_t* packed=nullptr;
    bool pack_relu=false;
    int8_t* slot(Slot id,int rows) const {
        if(!packed||rows>4||(id==Slot::Relu&&!pack_relu))return nullptr;
        return packed+int(id)*stride;
    }
    NcLinearWeight prepared(NcLinearWeight w,Slot id,int rows) const {
        if(auto* src=slot(id,rows);src&&w.act&&w.bits!=4){
            w.act=src;
            w.prepacked=true;
        }
        return w;
    }
    static constexpr int PROMO_RING = 8;
    int dev_id = 0;
    __nv_bfloat16* table = nullptr;
    int* token_ids = nullptr;
    int slab_size = 48;
    int slab_cur = 0;
    uint8_t* slab[2]{};
    cudaEvent_t ready[2]{}, used[2]{};
    cudaEvent_t consumed = nullptr;
    int* live_pos = nullptr;
    cudaEvent_t handoff = nullptr;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    sm86::ahead::Packet *route_host = nullptr, *route_device = nullptr;
    cublasHandle_t cublas = nullptr;
    cublasHandle_t wy_handle = nullptr;
    sm86::gdp::Block* wy_blocks = nullptr;
#if defined(__HIP_PLATFORM_AMD__)
    hip_gdp_prefill::GdpCommitDesc* d_gdp_commit_descs = nullptr;
    int n_gdp_commit_descs = 0;
#endif
    size_t wy_bytes = 0, arena_bytes = 0, allocated = 0;
    size_t scratch = 0, block_bytes = 0, head_bytes = 0, draft_bytes = 0;
    cudaEvent_t hot_start = nullptr, hot_end = nullptr;
    cudaEvent_t route_ev = nullptr;
    cudaEvent_t cpu_add_done_ev = nullptr;
    bool cpu_add_pending = false;
    std::map<int,cudaGraphExec_t> segments;
    sm86::mx::Work mx_work{};
    sm86::qtip::QtipWork qtip_work{};
    uint16_t* d_qtip_lut_bf16 = nullptr;
    uint16_t* d_qtip_lut_q4_bf16 = nullptr;
    QtipSlotDesc* d_slab_qtip_slots[2] = {};
    QtipSlotDesc* h_slab_qtip_slots[2] = {};
    std::vector<void*> allocs;

    // Reusable scratch for FP8->BF16 dequant (sm_80+) OR Turing sm_75 BF16->FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t fp8_deq_bytes = 0;
    size_t max_fp8_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;

    // Phase 5: Ring of pinned host buffers for zero-stall Wave32 WMMA worklist upload
    static constexpr int WMMA_META_RING = 16;
    int*        h_wmma_meta_ring[WMMA_META_RING] = {};
    cudaEvent_t wmma_meta_ev[WMMA_META_RING] = {};
    size_t      wmma_meta_cap_ints = 0;
    int         wmma_meta_cur = 0;

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    int32_t*       d_idx_topk = nullptr;
    int32_t*       d_quest_pages = nullptr;
    int32_t*       d_quest_cand_ids = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_partial = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_latent_cpu_in = nullptr;
    float*         d_latent_cpu_mapped = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    int* h_cache_map = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    NcLinearWeight draft_output_w;
    std::vector<int32_t> h_draft_to_vocab;
    static constexpr int MTP_PENDING_MAX = 64;
    __nv_bfloat16* d_mtp_pending_h = nullptr;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_saved_last_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    float*         d_logits = nullptr;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocated += count*sizeof(T);
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all() {
        (void)cudaSetDevice(dev_id);
        if (copy_stream) (void)cudaStreamSynchronize(copy_stream);
        if (stream) (void)cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { (void)cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { (void)cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        for (int i = 0; i < WMMA_META_RING; ++i) {
            if (wmma_meta_ev[i])     { (void)cudaEventDestroy(wmma_meta_ev[i]); wmma_meta_ev[i] = nullptr; }
            if (h_wmma_meta_ring[i]) { (void)cudaFreeHost(h_wmma_meta_ring[i]); h_wmma_meta_ring[i] = nullptr; }
        }
        wmma_meta_cap_ints = 0;
        for(int i=0;i<2;i++){
            if(ready[i])(void)cudaEventDestroy(ready[i]);
            if(used[i])(void)cudaEventDestroy(used[i]);
        }
        if(consumed){(void)cudaEventDestroy(consumed);consumed=nullptr;}
        if(handoff){(void)cudaEventDestroy(handoff);handoff=nullptr;}
        if(hot_start)(void)cudaEventDestroy(hot_start);
        if(hot_end)(void)cudaEventDestroy(hot_end);
        if(route_ev)(void)cudaEventDestroy(route_ev);
        if(cpu_add_done_ev)(void)cudaEventDestroy(cpu_add_done_ev);
        cpu_add_pending = false;
        for(auto& s:segments)if(s.second)(void)cudaGraphExecDestroy(s.second);
        for (void* p : allocs) (void)cudaFree(p);
        allocs.clear();
        auto free_host = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_cache_map);
        free_host(route_host);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_slab_qtip_slots[0]); free_host(h_slab_qtip_slots[1]);
        if (wy_handle) { cublasDestroy(wy_handle); wy_handle=nullptr; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (copy_stream) { (void)cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { (void)cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging for peer inputs
    __nv_bfloat16* h_latent_in_bf16 = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Portable mapped host memory for zero-P2P direct hardware signaling (PR #7310)
    float* h_latent_out = nullptr;
    float* d_latent_out_peer = nullptr;
    float* d_latent_out_main = nullptr;
    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all() {
        if (dev_id >= 0) {
            (void)cudaSetDevice(dev_id);
            if (stream) (void)cudaStreamSynchronize(stream);
            for (void* p : allocs) (void)cudaFree(p);
            allocs.clear();
            if (done_ev) { (void)cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (stream) { (void)cudaStreamDestroy(stream); stream = nullptr; }
        }
        auto free_host = [](auto*& p) { if (p) { (void)cudaFreeHost((void*)p); p = nullptr; } };
        free_host(h_latent_in_bf16);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_latent_out);
        free_host(h_done_flag);
        d_latent_out_peer = d_latent_out_main = nullptr;
        d_done_flag_peer = d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

}  // namespace strata::nemochonk
