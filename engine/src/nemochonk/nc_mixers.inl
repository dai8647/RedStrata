// engine/src/nemochonk/nc_mixers.inl - DSA and GDP mixer execution (included inside NcEngine::Impl).
    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       bool kv_only = false, int dsa_layer_idx = -1) {
        auto live=capturing_step ? g.live_pos : nullptr;
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        if (d.has_fused_in) {
            nc_linear(g.cublas, x_in, g.prepared(d.w_fused_in,GpuCtx::Slot::Attn,T), g.d_dsa_fused, T, g.d_fp8_deq, g.stream);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream);
        }

        const bool use_quest = quest_pages && (c.idx_k_min != nullptr);
        const bool use_lsa   = lsa_enable && (c.lsa_min_q8 != nullptr);
        if (!mti_weak_pass) {
            if (kv_tq4 && c.k_q4) {
                sm86::tq4::nc_kv_cache_append_tq4(p_k, p_v, c.k_q4, c.k_scale, c.v_q4, c.v_scale, pos_start, T, g.stream, live);
            } else {
                nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, live);
            }
            nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
            if (c.idx_k_is_int8 && c.idx_k_q8) {
                sm86::tq4::idx_k_cache_append_q8(g.d_idx_kn, c.idx_k_q8, c.idx_k_scale, pos_start, T, g.stream, live);
                if (use_lsa && !live) {
                    hip_dsa::lsa_update_pages_q8(c.idx_k_q8, c.idx_k_scale, c.lsa_min_q8, c.lsa_max_q8, c.lsa_env_scale, pos_start, T, g.stream);
                }
            } else {
                nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream, live);
                if (use_quest && !live) {
                    sm86::tq4::quest_update_pages(c.idx_k_cache, c.idx_k_min, c.idx_k_max, pos_start, T, g.stream);
                }
                if (use_lsa && !live) {
                    hip_dsa::lsa_update_pages_bf16(c.idx_k_cache, c.lsa_min_q8, c.lsa_max_q8, c.lsa_env_scale, pos_start, T, g.stream);
                }
            }
        }
        if(kv_only)return;

        if (dsa_layer_idx < 0) cli_last_dsa_idx = -1; // MTP head must not alias trunk CLI cache
        const int32_t* sparse_ptr = nullptr;
        const int eff_pos_start = mti_weak_pass ? std::min(pos_start, 32) : pos_start;
        if (!mti_weak_pass && pos_start + T > cfg.dsa_topk) {
            // Phase 3 Step 8: LSA Cross-Layer Indexing (CLI, N<=2) on MTP verify token groups (T=2..4)
            const bool can_cli_reuse = lsa_enable && lsa_cli_depth >= 2 && !live &&
                                       (T >= 2 && T <= 4) && dsa_layer_idx >= 0 &&
                                       ((dsa_layer_idx % lsa_cli_depth) != 0) &&
                                       (cli_last_dsa_idx == dsa_layer_idx - 1) &&
                                       (cli_last_pos == pos_start) && (cli_last_T == T);
            if (!can_cli_reuse) {
                nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream);
                nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream);
                if (!d.has_fused_in) {
                    nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream);
                }
                if (use_lsa && !live) {
                    if (c.idx_k_is_int8 && c.idx_k_q8) {
                        hip_dsa::lsa_dsa_indexer_topk_q8(
                            g.d_idx_q, p_iw, c.idx_k_q8, c.idx_k_scale,
                            c.lsa_min_q8, c.lsa_max_q8, c.lsa_env_scale,
                            g.d_idx_scores, g.d_quest_pages, g.d_quest_cand_ids, g.d_idx_topk,
                            pos_start, T, lsa_sink_tokens, lsa_swa_tokens,
                            cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk, g.stream);
                    } else {
                        hip_dsa::lsa_dsa_indexer_topk_bf16(
                            g.d_idx_q, p_iw, c.idx_k_cache,
                            c.lsa_min_q8, c.lsa_max_q8, c.lsa_env_scale,
                            g.d_idx_scores, g.d_quest_pages, g.d_quest_cand_ids, g.d_idx_topk,
                            pos_start, T, lsa_sink_tokens, lsa_swa_tokens,
                            cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk, g.stream);
                    }
                } else if (quest_pages && c.idx_k_min && !c.idx_k_is_int8 && !live &&
                           (pos_start + T) > sm86::tq4::QUEST_CAND_TOKS) {
                    sm86::tq4::quest_dsa_indexer_topk(g.d_idx_q, p_iw, c.idx_k_cache, c.idx_k_min, c.idx_k_max,
                                                      g.d_idx_scores, g.d_quest_pages, g.d_quest_cand_ids, g.d_idx_topk,
                                                      pos_start, T, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk, g.stream);
                } else if (c.idx_k_is_int8 && c.idx_k_q8) {
                    nc_dsa_indexer_topk_q8(g.d_idx_q, p_iw, c.idx_k_q8, c.idx_k_scale,
                                           g.d_idx_scores, g.d_idx_topk,
                                           pos_start, T, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                           g.stream, live, capacity, stable);
                } else {
                    nc_dsa_indexer_topk(g.d_idx_q, p_iw, c.idx_k_cache,
                                        g.d_idx_scores, g.d_idx_topk,
                                        pos_start, T, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk, g.stream, live, capacity, stable);
                }
                if (dsa_layer_idx >= 0) {
                    cli_last_dsa_idx = dsa_layer_idx;
                    cli_last_pos = pos_start;
                    cli_last_T = T;
                }
            }
            sparse_ptr = g.d_idx_topk;
        }

        if (kv_tq4 && c.k_q4) {
            sm86::tq4::nc_mqa_fast_tq4(p_q, c.k_q4, c.k_scale, c.v_q4, c.v_scale, sparse_ptr, cfg.dsa_topk,
                g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml, eff_pos_start, T, cfg.n_heads,
                g.stream, live, rank >= 0 ? 32 : 8);
        } else if(rank>=0 || split_fast) {
            sm86::nc_mqa_fast_sm86(p_q,c.k_cache,c.v_cache,sparse_ptr,cfg.dsa_topk,
                g.d_dsa_o,g.d_attn_split_o,g.d_attn_split_ml,eff_pos_start,T,cfg.n_heads,
                cfg.head_dim,g.stream,live,rank>=0?32:8,nullptr,false);
        } else if(stable && T<=4 && eff_pos_start+1<128 && eff_pos_start+T>=128) {
            for(int i=0;i<T;i++)
                nc_mqa_attention(p_q+i*q_dim,c.k_cache,c.v_cache,nullptr,cfg.dsa_topk,
                    g.d_dsa_o+i*q_dim,g.d_attn_split_o,g.d_attn_split_ml,
                    eff_pos_start+i,1,cfg.n_heads,cfg.head_dim,g.stream);
        } else nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg.dsa_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         eff_pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, live);
        if(partial)nc_linear_f32(g.cublas,g.d_dsa_o,d.wo,partial,T,g.d_fp8_deq,g.stream);
        else nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream);
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        if (w.has_fused_in) {
            nc_linear(g.cublas, x_in, g.prepared(w.w_fused_in,GpuCtx::Slot::Attn,T), g.d_gdp_fused, T, g.d_fp8_deq, g.stream);
#if defined(__HIP_PLATFORM_AMD__)
            const bool hip_gdp_shape_ok = (cfg.gdp_n_v_heads == 24 && cfg.gdp_qk_head_dim == 128 &&
                                           cfg.gdp_v_head_dim == 64 && cfg.gdp_num_householder == 3);
            // Phase 6B-2: Zero-History MTP Verify Read-Only path (saves ~107 MiB VRAM across 32 GDP layers)
            if (split_fast && record_gdp_hist && T >= 1 && T <= 6 && hip_gdp_shape_ok &&
                st.ver_fused != nullptr && st.ssm_hist == nullptr) {
                (void)cudaMemcpyAsync(st.ver_fused, g.d_gdp_fused,
                                (size_t)T * hip_gdp_prefill::FUSED_STRIDE * sizeof(__nv_bfloat16),
                                cudaMemcpyDeviceToDevice, g.stream);
                hip_gdp_prefill::GdpCommitDesc desc{
                    st.ver_fused, w.q_conv1d, w.k_conv1d, w.v_conv1d,
                    w.A_log, w.dt_bias, st.q_conv, st.k_conv, st.v_conv, st.ssm
                };
                hip_gdp_prefill::launch_gdp_verify_ro(
                    desc, w.o_norm, g.d_gdp_o, g.d_gdp_onorm,
                    T, dd, cfg.gdp_decay_lower_bound, cfg.norm_eps, g.stream);
                nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream);
                return;
            }
            // Phase 6B-1: Zero-WY Prompt Prefill path (no rocBLAS, 0 B WY workspace, in-place conv + scan)
            if ((rank >= 0 || split_fast) && T > 8 && !record_gdp_hist && hip_gdp_shape_ok &&
                hip_gdp_prefill::prompt_enabled() && g.slot(GpuCtx::Slot::Gdp, T) == nullptr) {
                hip_gdp_prefill::launch_gdp_prefill_prompt(
                    g.d_gdp_fused,
                    w.q_conv1d, w.k_conv1d, w.v_conv1d,
                    w.A_log, w.dt_bias, w.o_norm,
                    st.q_conv, st.k_conv, st.v_conv, st.ssm,
                    g.d_gdp_o, g.d_gdp_onorm, g.d_gdp_k_c,
                    T, dd, cfg.gdp_decay_lower_bound, cfg.norm_eps, g.stream);
                if (split_fast) nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream);
                else nc_linear_f32(g.cublas, g.d_gdp_onorm, g.prepared(w.wo, GpuCtx::Slot::Gdp, T), partial, T, g.d_fp8_deq, g.stream);
                return;
            }
            if ((rank >= 0 || split_fast) && T <= 8 && hip_gdp::fused_gdp_enabled() &&
                cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 && cfg.gdp_num_householder == 3 &&
                g.slot(GpuCtx::Slot::Gdp, T) == nullptr) {
                const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
                hip_gdp::launch_hip_gdp_fused(
                    g.d_gdp_fused, T,
                    st.q_conv, w.q_conv1d,
                    st.k_conv, w.k_conv1d,
                    st.v_conv, w.v_conv1d,
                    w.A_log, w.dt_bias, st.ssm,
                    w.o_norm, g.d_gdp_onorm,
                    dd, cfg.gdp_decay_lower_bound, cfg.norm_eps,
                    rec ? st.q_conv_hist : nullptr,
                    rec ? st.k_conv_hist : nullptr,
                    rec ? st.v_conv_hist : nullptr,
                    rec ? st.ssm_hist : nullptr,
                    g.stream);
                if (split_fast) nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream);
                else nc_linear_f32(g.cublas, g.d_gdp_onorm, g.prepared(w.wo, GpuCtx::Slot::Gdp, T), partial, T, g.d_fp8_deq, g.stream);
                return;
            }
#endif
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream);
        }

        const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
        if(rank>=0 || split_fast) {
            sm86::nc_gdp_conv_sm86(
                {p_q,g.d_gdp_q_c,st.q_conv,w.q_conv1d,rec?st.q_conv_hist:nullptr},
                {p_k,g.d_gdp_k_c,st.k_conv,w.k_conv1d,rec?st.k_conv_hist:nullptr},
                {p_v,g.d_gdp_v_c,st.v_conv,w.v_conv1d,rec?st.v_conv_hist:nullptr},T,dd,g.stream);
            sm86::gdp::Args args{g.d_gdp_q_c,g.d_gdp_k_c,g.d_gdp_v_c,p_d,p_b,w.A_log,w.dt_bias,
                st.ssm,g.d_gdp_o,T,dd,cfg.gdp_decay_lower_bound,rec?st.ssm_hist:nullptr,
                p_g,w.o_norm,g.d_gdp_onorm,cfg.norm_eps,g.slot(GpuCtx::Slot::Gdp,T)};
            if(T>=64 && g.wy_blocks && !rec){
                if(sm86::nc_gdp_wy_sm86(args,g.wy_blocks,g.wy_handle,g.stream)!=CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("GDP WY GEMM failed");
            } else sm86::nc_gdp_decode_sm86(args,g.stream);
            if(split_fast) nc_linear(g.cublas,g.d_gdp_onorm,w.wo,x_out,T,g.d_fp8_deq,g.stream);
            else nc_linear_f32(g.cublas,g.d_gdp_onorm,g.prepared(w.wo,GpuCtx::Slot::Gdp,T),partial,T,g.d_fp8_deq,g.stream);
            return;
        }
        nc_gdp_conv1d_silu(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, T, dq, g.stream, rec ? st.q_conv_hist : nullptr);
        nc_gdp_conv1d_silu(p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, T, dk, g.stream, rec ? st.k_conv_hist : nullptr);
        nc_gdp_conv1d_silu(p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, T, dv, g.stream, rec ? st.v_conv_hist : nullptr);

        NcGdpGate gate{p_g,w.o_norm,g.d_gdp_onorm,rank>=0&&T<=6?gate_counts:nullptr,cfg.norm_eps};
        nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                          p_d, p_b,
                          w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                          T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                          cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream, rec ? st.ssm_hist : nullptr,gate);

        if(!gate.counters)nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream);

        if(partial)nc_linear_f32(g.cublas,g.d_gdp_onorm,w.wo,partial,T,g.d_fp8_deq,g.stream);
        else nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream);
    }

    // The next router D2H sync on this GPU fences reuse of the pinned map.
    void publish(GpuCtx& g, MoeLayerWeights& m) {
        std::copy_n(m.expert_to_slot.data(),512,g.h_cache_map);
        live::check(cudaMemcpyAsync(m.device_map,g.h_cache_map,512*sizeof(int),
                                    cudaMemcpyHostToDevice,g.stream));
        if (m.use_qtip_v2 && m.d_qtip_slots && !m.qtip_exp_meta.empty()) {
            for (size_t s = 0; s < m.slot_to_expert.size() && s < m.h_qtip_slots.size(); ++s) {
                int e = m.slot_to_expert[s];
                if (e >= 0 && (size_t)e < m.qtip_exp_meta.size()) {
                    const auto& em = m.qtip_exp_meta[(size_t)e];
                    m.h_qtip_slots[s].k_w1 = em.k_w1;
                    m.h_qtip_slots[s].k_w2 = em.k_w2;
                    m.h_qtip_slots[s].cb   = em.codebook_id;
                }
            }
            live::check(cudaMemcpyAsync(m.d_qtip_slots, m.h_qtip_slots.data(),
                                        m.h_qtip_slots.size() * sizeof(QtipSlotDesc),
                                        cudaMemcpyHostToDevice, g.stream));
        }
    }

    bool ensure_wmma_meta_ring(GpuCtx& g, size_t need_ints) {
        if (g.wmma_meta_cap_ints >= need_ints && g.h_wmma_meta_ring[0] != nullptr) return true;
        for (int i = 0; i < GpuCtx::WMMA_META_RING; ++i) {
            if (g.wmma_meta_ev[i]) { (void)cudaEventSynchronize(g.wmma_meta_ev[i]); (void)cudaEventDestroy(g.wmma_meta_ev[i]); g.wmma_meta_ev[i] = nullptr; }
            if (g.h_wmma_meta_ring[i]) { (void)cudaFreeHost(g.h_wmma_meta_ring[i]); g.h_wmma_meta_ring[i] = nullptr; }
        }
        size_t cap = std::max(need_ints, (size_t)65536);
        for (int i = 0; i < GpuCtx::WMMA_META_RING; ++i) {
            if (cudaMallocHost(&g.h_wmma_meta_ring[i], cap * sizeof(int)) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&g.wmma_meta_ev[i], cudaEventDisableTiming) != cudaSuccess) return false;
        }
        g.wmma_meta_cap_ints = cap;
        g.wmma_meta_cur = 0;
        return true;
    }

    // Phase 5 Wave32 WMMA MoE runner for both single-chunk staged() (T<=256) and Layer-First Macro Prefill (M_tok<=4096).
    // Uses zero extra VRAM by carving temporary scratch out of g.d_fp8_deq (idle during MoE!).
    bool run_wmma_moe_macro(
        GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
        const __nv_bfloat16* d_latent_in, float* d_latent_accum,
        const int* h_ids, const float* h_wts,
        int M_tok, int max_batch_pairs,
        uint8_t* scratch_base, size_t scratch_bytes,
        NcStats& stats, bool changed) {

        const int I = cfg.expert_hidden_dim;
        const size_t align256 = 256;
        auto bump = [&](size_t& off, size_t bytes) -> uint8_t* {
            off = (off + align256 - 1) & ~(align256 - 1);
            if (off + bytes > scratch_bytes) return nullptr;
            uint8_t* p = scratch_base + off;
            off += bytes;
            return p;
        };

        size_t soff = 0;
        hip_wmma::DeviceWorkBuf db{};
        db.d_inter = g.d_moe_inter;
        db.d_partial = g.d_partial;
        db.max_pairs = max_batch_pairs;
        db.d_meta_ints = hip_wmma::DeviceWorkBuf::meta_ints_needed(max_batch_pairs, M_tok);

        __nv_bfloat16* d_lat_rot = nullptr;
        if (m.use_qtip_vram) {
            d_lat_rot = reinterpret_cast<__nv_bfloat16*>(bump(soff, (size_t)M_tok * 768 * sizeof(__nv_bfloat16)));
            if (!d_lat_rot) return false;
        } else {
            db.d_aq_i8   = reinterpret_cast<int8_t*>(bump(soff, (size_t)max_batch_pairs * (size_t)I));
            db.d_asc_f32 = reinterpret_cast<float*>(bump(soff, (size_t)max_batch_pairs * (size_t)(I / 128) * sizeof(float)));
            if (!db.d_aq_i8 || !db.d_asc_f32) return false;
        }
        db.d_meta = reinterpret_cast<int*>(bump(soff, db.d_meta_ints * sizeof(int)));
        if (!db.d_meta) return false;
        if (!ensure_wmma_meta_ring(g, db.d_meta_ints)) return false;

        // Build per-expert pair lists [512] in deterministic (tok, k) order
        if (wmma_exp_pairs.size() != 512) wmma_exp_pairs.resize(512);
        for (int e = 0; e < 512; ++e) wmma_exp_pairs[(size_t)e].clear();

        int counts[512] = {};
        std::vector<int> cold;
        cold.reserve(512);
        for (int t = 0; t < M_tok; ++t) {
            for (int k = 0; k < 10; ++k) {
                const int idx = t * 10 + k;
                const int e = h_ids[idx];
                wmma_exp_pairs[(size_t)e].push_back({t, k, h_wts[idx]});
                if (++counts[e] == 1 && m.expert_to_slot[(size_t)e] < 0) cold.push_back(e);
                if (m.expert_to_slot[(size_t)e] < 0) --stats.vram_expert_hits;
            }
        }

        std::vector<int> victims;
        auto fill_evictable_victims = [&]() {
            victims.clear();
            const int s_beg = m.qtip_vram_k3_slots;
            if (s_beg < (int)m.slot_to_expert.size()) {
                victims.assign(m.slot_to_expert.begin() + s_beg, m.slot_to_expert.end());
            }
        };
        if (cache_warm && m.adaptive) {
            fill_evictable_victims();
            m.adaptive->rank(cold, victims);
        } else if (stage_warm) {
            fill_evictable_victims();
            std::stable_sort(cold.begin(), cold.end(), [&](int a, int b) { return counts[a] > counts[b]; });
            std::stable_sort(victims.begin(), victims.end(), [&](int a, int b) { return counts[a] < counts[b]; });
        }

        (void)cudaMemsetAsync(d_latent_accum, 0, (size_t)M_tok * 768 * sizeof(float), g.stream);
        if (m.use_qtip_vram) {
            sm86::qtip::k_had128_su_bf16<<<M_tok * (768 / 128), 32, 0, g.stream>>>(
                d_latent_in, m.d_qtip_su_w1, d_lat_rot, 768);
        }

        sm86::mx::Pool pool{m.d_expert_pool, eb.total(), eb.w1_packed,
                            eb.w1_packed + eb.w1_scale, eb.w1_packed + eb.w1_scale + eb.w2_packed};
        sm86::qtip::QtipPool qpool{
            m.d_expert_pool, m.qtip_lay.total(),
            m.qtip_lay.off_w1_sv(), m.qtip_lay.off_w2_trellis(), m.qtip_lay.off_w2_sv(),
            nullptr, m.d_qtip_su_w1, m.d_qtip_su_w2, m.d_qtip_lut_bf16,
            m.qtip_L_bits, m.qtip_codebook_id,
            m.d_qtip_lut_q4_bf16, m.use_qtip_v2 ? m.d_qtip_slots : nullptr
        };

        auto run_expert_list = [&](const std::vector<std::pair<int, int>>& list, const uint8_t* data_ptr,
                                   const QtipSlotDesc* slots_ptr) -> bool {
            pool.data = data_ptr;
            qpool.data = data_ptr;
            qpool.d_slots = slots_ptr;
            std::vector<std::pair<int, int>> sub;
            sub.reserve(list.size());
            int cur_p = 0;
            auto flush_sub = [&]() -> bool {
                if (sub.empty()) return true;
                hip_wmma::build_batch_worklist(
                    sub, wmma_exp_pairs, M_tok, wmma_wl,
                    wmma_tok_stamp, wmma_tok_to_aidx, wmma_tok_k_pair, wmma_stamp_gen,
                    m.use_qtip_vram && hip_wmma::wmma_nt8_enabled());
                if (wmma_wl.np > 0) {
                    const int ri = g.wmma_meta_cur;
                    g.wmma_meta_cur = (ri + 1) % GpuCtx::WMMA_META_RING;
                    (void)cudaEventSynchronize(g.wmma_meta_ev[ri]);
                    db.h_meta_pinned = g.h_wmma_meta_ring[ri];
                    bool ok = m.use_qtip_vram
                        ? hip_wmma::launch_qtip3_batch_wmma(qpool, d_lat_rot, d_latent_accum, wmma_wl, db, I, cfg.clamp_scale, g.stream)
                        : hip_wmma::launch_mxfp4_batch_wmma(pool, d_latent_in, d_latent_accum, wmma_wl, db, I, cfg.clamp_scale, g.stream);
                    if (!ok) return false;
                    (void)cudaEventRecord(g.wmma_meta_ev[ri], g.stream);
                }
                sub.clear();
                cur_p = 0;
                return true;
            };
            for (const auto& es : list) {
                const int c = counts[es.first];
                if (c <= 0) continue;
                if (c > max_batch_pairs) {
                    // Edge case: a single expert gets > max_batch_pairs tokens -> slice its pair vector temporarily
                    if (!flush_sub()) return false;
                    auto full_vec = std::move(wmma_exp_pairs[(size_t)es.first]);
                    for (size_t off = 0; off < full_vec.size(); off += (size_t)max_batch_pairs) {
                        size_t take = std::min<size_t>((size_t)max_batch_pairs, full_vec.size() - off);
                        wmma_exp_pairs[(size_t)es.first].assign(full_vec.begin() + off, full_vec.begin() + off + take);
                        sub.push_back(es);
                        if (!flush_sub()) { wmma_exp_pairs[(size_t)es.first] = std::move(full_vec); return false; }
                    }
                    wmma_exp_pairs[(size_t)es.first] = std::move(full_vec);
                    continue;
                }
                if (cur_p + c > max_batch_pairs) {
                    if (!flush_sub()) return false;
                }
                sub.push_back(es);
                cur_p += c;
            }
            return flush_sub();
        };

        const size_t ebytes = m.vram_expert_bytes(eb);
        const int batch = g.slab_size;
        const int n_cold = int(cold.size());
        static const bool s_slab_prefetch = []() {
            const char* env = std::getenv("STRATA_HIP_SLAB_PREFETCH");
            return !(env && env[0] == '0');
        }();
        auto enqueue_cold_batch = [&](int start_i, int b) {
            const int n = std::min(batch, n_cold - start_i);
            (void)cudaStreamWaitEvent(g.copy_stream, g.used[b], 0);
            for (int j = 0; j < n; ++j) {
                const int e = cold[(size_t)(start_i + j)];
                const size_t cbytes = m.vram_promo_bytes(e, eb);
                (void)cudaMemcpyAsync(g.slab[b] + (size_t)j * ebytes, m.vram_promo_src(e), cbytes,
                                cudaMemcpyHostToDevice, g.copy_stream);
                if (m.use_qtip_v2) {
                    const auto& em = m.qtip_exp_meta[(size_t)e];
                    g.h_slab_qtip_slots[b][j] = QtipSlotDesc{
                        static_cast<uint32_t>(((size_t)j * ebytes) >> 8),
                        em.k_w1, em.k_w2, em.codebook_id, 0
                    };
                }
            }
            if (m.use_qtip_v2 && n > 0) {
                (void)cudaMemcpyAsync(g.d_slab_qtip_slots[b], g.h_slab_qtip_slots[b],
                                (size_t)n * sizeof(QtipSlotDesc), cudaMemcpyHostToDevice, g.copy_stream);
            }
            (void)cudaEventRecord(g.ready[b], g.copy_stream);
#if defined(__HIP_PLATFORM_AMD__) && defined(_WIN32)
            (void)cudaStreamQuery(g.copy_stream);
#endif
        };

        // Prefetch cold batch 0 onto copy_stream BEFORE hot_list compute starts!
        if (s_slab_prefetch && n_cold > 0) {
            enqueue_cold_batch(0, 0);
        }

        // 1. Resident hot VRAM experts
        if (m.vram_slots > 0) {
            std::vector<std::pair<int, int>> hot_list;
            hot_list.reserve((size_t)m.vram_slots);
            for (int e = 0; e < 512; ++e) {
                if (counts[e] > 0 && m.expert_to_slot[(size_t)e] >= 0) {
                    hot_list.push_back({e, m.expert_to_slot[(size_t)e]});
                }
            }
            if (!hot_list.empty()) {
                if (!run_expert_list(hot_list, m.d_expert_pool, m.use_qtip_v2 ? m.d_qtip_slots : nullptr)) return false;
            }
        }

        // 2. Cold experts streamed through double-buffered g.slab[0..1]
        std::vector<std::pair<int, int>> slab_list;
        slab_list.reserve((size_t)batch);
        for (int i = 0; i < n_cold; i += batch) {
            const int b = (i / batch) % 2;
            const int n = std::min(batch, n_cold - i);
            if (!s_slab_prefetch) {
                enqueue_cold_batch(i, b);
            } else if (i + batch < n_cold) {
                // Overlap batch i+1 H2D copy with batch i GPU WMMA compute!
                enqueue_cold_batch(i + batch, 1 - b);
            }
            slab_list.clear();
            for (int j = 0; j < n; ++j) {
                slab_list.push_back({cold[(size_t)(i + j)], j});
            }
            (void)cudaStreamWaitEvent(g.stream, g.ready[b], 0);
            if (!run_expert_list(slab_list, g.slab[b], m.use_qtip_v2 ? g.d_slab_qtip_slots[b] : nullptr)) return false;

            for (int j = 0; j < n && i + j < (cache_warm ? cache_warm : stage_warm) && i + j < int(victims.size()); ++j) {
                int old = victims[(size_t)(i + j)], e = cold[(size_t)(i + j)];
                if (old < 0 || !m.qtip_can_promote_expert(e)) continue;
                if (cache_warm ? m.adaptive->warm_score(e) <= m.adaptive->warm_score(old) + 1
                               : counts[e] <= counts[old]) break;
                int slot = m.expert_to_slot[(size_t)old];
                if (slot < m.qtip_vram_k3_slots) continue;
                live::warm(m.gpu_slot_ptr(slot, eb), g.slab[b] + (size_t)j * ebytes, m.vram_promo_bytes(e, eb), g.stream,
                           old, e, m.expert_to_slot, m.slot_to_expert);
                changed = true;
                stats.lru_promotions++;
                stats.cache_d2d++;
            }
            (void)cudaEventRecord(g.used[b], g.stream);
#if defined(__HIP_PLATFORM_AMD__) && defined(_WIN32)
            (void)cudaStreamQuery(g.stream);
#endif
        }
        if (changed) publish(g, m);
        return true;
    }

    void staged(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg, int T, NcStats& stats,
                bool changed){
#if defined(__HIP_PLATFORM_AMD__)
        if (hip_wmma::wmma_enabled() && T >= 9 && g.d_fp8_deq != nullptr && g.fp8_deq_bytes > 0) {
            if (run_wmma_moe_macro(g, m, cfg, g.d_latent_in, g.d_latent_accum,
                                   g.h_topk_ids, g.h_topk_wts, T, T * 10,
                                   reinterpret_cast<uint8_t*>(g.d_fp8_deq), g.fp8_deq_bytes,
                                   stats, changed)) {
                return;
            }
        }
#endif
        using namespace sm86::mx;
        int counts[512]={};
        std::vector<int> cold;
        for(int i=0;i<T*10;i++){
            int e=g.h_topk_ids[i];
            if(++counts[e]==1 && m.expert_to_slot[e]<0)cold.push_back(e);
            if(m.expert_to_slot[e]<0)--stats.vram_expert_hits;
        }
        // Queue hottest misses first. Only displace a less frequent expert.
        std::vector<int> victims;
        auto fill_evictable_victims2 = [&]() {
            victims.clear();
            const int s_beg = m.qtip_vram_k3_slots;
            if (s_beg < (int)m.slot_to_expert.size()) {
                victims.assign(m.slot_to_expert.begin() + s_beg, m.slot_to_expert.end());
            }
        };
        if(cache_warm && m.adaptive){
            fill_evictable_victims2();
            m.adaptive->rank(cold,victims);
        } else if(stage_warm){
            fill_evictable_victims2();
            std::stable_sort(cold.begin(),cold.end(),[&](int a,int b){return counts[a]>counts[b];});
            std::stable_sort(victims.begin(),victims.end(),[&](int a,int b){return counts[a]<counts[b];});
        }
        const size_t ebytes = m.vram_expert_bytes(eb);
        Pool pool{m.d_expert_pool,eb.total(),eb.w1_packed,
                  eb.w1_packed+eb.w1_scale,eb.w1_packed+eb.w1_scale+eb.w2_packed};
        sm86::qtip::QtipPool qpool{
            m.d_expert_pool, m.qtip_lay.total(),
            m.qtip_lay.off_w1_sv(), m.qtip_lay.off_w2_trellis(), m.qtip_lay.off_w2_sv(),
            nullptr, m.d_qtip_su_w1, m.d_qtip_su_w2, m.d_qtip_lut_bf16,
            m.qtip_L_bits, m.qtip_codebook_id,
            m.d_qtip_lut_q4_bf16, m.use_qtip_v2 ? m.d_qtip_slots : nullptr
        };
        auto launch=[&](const SlabMap& map){
            if (m.use_qtip_vram) {
                sm86::qtip::slab_qtip(g.d_latent_in, qpool, g.d_topk_ids, g.d_topk_wts, g.qtip_work, T,
                                      cfg.expert_hidden_dim, g.stream, map, cfg.clamp_scale);
            } else {
                slab(g.d_latent_in,pool,g.d_topk_ids,g.d_topk_wts,g.mx_work,T,
                     cfg.expert_hidden_dim,g.stream,map,cfg.clamp_scale);
            }
        };
        SlabMap resident;
        std::copy_n(m.expert_to_slot.data(),512,resident.slot);
        if(m.vram_slots)launch(resident);
        const int batch=g.slab_size;
        for(int i=0;i<int(cold.size());i+=batch){
            int b=i/batch%2, n=std::min(batch,int(cold.size())-i);
            (void)cudaStreamWaitEvent(g.copy_stream,g.used[b],0);
            SlabMap map;
            std::fill_n(map.slot,512,short(-1));
            for(int j=0;j<n;j++){
                int e=cold[i+j];
                map.slot[e]=j;
                (void)cudaMemcpyAsync(g.slab[b]+j*ebytes,m.vram_promo_src(e),m.vram_promo_bytes(e, eb),
                                cudaMemcpyHostToDevice,g.copy_stream);
                if (m.use_qtip_v2) {
                    const auto& em = m.qtip_exp_meta[(size_t)e];
                    g.h_slab_qtip_slots[b][j] = QtipSlotDesc{
                        static_cast<uint32_t>(((size_t)j * ebytes) >> 8),
                        em.k_w1, em.k_w2, em.codebook_id, 0
                    };
                }
            }
            if (m.use_qtip_v2 && n > 0) {
                (void)cudaMemcpyAsync(g.d_slab_qtip_slots[b], g.h_slab_qtip_slots[b],
                                (size_t)n * sizeof(QtipSlotDesc), cudaMemcpyHostToDevice, g.copy_stream);
            }
            (void)cudaEventRecord(g.ready[b],g.copy_stream);
            (void)cudaStreamWaitEvent(g.stream,g.ready[b],0);
            pool.data=g.slab[b];
            qpool.data=g.slab[b];
            qpool.d_slots = m.use_qtip_v2 ? g.d_slab_qtip_slots[b] : nullptr;
            launch(map);
            for(int j=0;j<n && i+j<(cache_warm?cache_warm:stage_warm) && i+j<int(victims.size());j++){
                int old=victims[i+j], e=cold[i+j];
                if (old < 0 || !m.qtip_can_promote_expert(e)) continue;
                if(cache_warm ? m.adaptive->warm_score(e)<=m.adaptive->warm_score(old)+1
                              : counts[e]<=counts[old]) break;
                int slot=m.expert_to_slot[old];
                if (slot < m.qtip_vram_k3_slots) continue;
                live::warm(m.gpu_slot_ptr(slot,eb),g.slab[b]+j*ebytes,m.vram_promo_bytes(e,eb),g.stream,
                           old,e,m.expert_to_slot,m.slot_to_expert);
                changed=true;
                stats.lru_promotions++;
                stats.cache_d2d++;
            }
            (void)cudaEventRecord(g.used[b],g.stream);
        }
        if(changed)publish(g,m);
        // Every original slot has been written exactly once across all the slabs.
        reduce<<<dim3(6,T),128,0,g.stream>>>(g.mx_work.partial,g.d_latent_accum);
    }

