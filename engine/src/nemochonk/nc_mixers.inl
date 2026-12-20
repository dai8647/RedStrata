// engine/src/nemochonk/nc_mixers.inl - DSA and GDP mixer execution (included inside NcEngine::Impl).
    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,bool kv_only=false) {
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

        if (kv_tq4 && c.k_q4) {
            sm86::tq4::nc_kv_cache_append_tq4(p_k, p_v, c.k_q4, c.k_scale, c.v_q4, c.v_scale, pos_start, T, g.stream, live);
        } else {
            nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, live);
        }
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream, live);
        if (quest_pages && c.idx_k_min && !live) {
            sm86::tq4::quest_update_pages(c.idx_k_cache, c.idx_k_min, c.idx_k_max, pos_start, T, g.stream);
        }
        if(kv_only)return;

        const int32_t* sparse_ptr = nullptr;
        if (pos_start + T > cfg.dsa_topk) {
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream);
            if (!d.has_fused_in) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream);
            }
            if (quest_pages && c.idx_k_min && !live && (pos_start + T) > sm86::tq4::QUEST_CAND_TOKS) {
                sm86::tq4::quest_dsa_indexer_topk(g.d_idx_q, p_iw, c.idx_k_cache, c.idx_k_min, c.idx_k_max,
                                                  g.d_idx_scores, g.d_quest_pages, g.d_quest_cand_ids, g.d_idx_topk,
                                                  pos_start, T, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk, g.stream);
            } else {
                nc_dsa_indexer_topk(g.d_idx_q, p_iw, c.idx_k_cache,
                                    g.d_idx_scores, g.d_idx_topk,
                                    pos_start, T, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk, g.stream, live, capacity, stable);
            }
            sparse_ptr = g.d_idx_topk;
        }

        if (kv_tq4 && c.k_q4) {
            sm86::tq4::nc_mqa_fast_tq4(p_q, c.k_q4, c.k_scale, c.v_q4, c.v_scale, sparse_ptr, cfg.dsa_topk,
                g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml, pos_start, T, cfg.n_heads,
                g.stream, live, rank >= 0 ? 32 : 8);
        } else if(rank>=0 || split_fast) {
            sm86::nc_mqa_fast_sm86(p_q,c.k_cache,c.v_cache,sparse_ptr,cfg.dsa_topk,
                g.d_dsa_o,g.d_attn_split_o,g.d_attn_split_ml,pos_start,T,cfg.n_heads,
                cfg.head_dim,g.stream,live,rank>=0?32:8,nullptr,false);
        } else if(stable && T<=4 && pos_start+1<128 && pos_start+T>=128) {
            for(int i=0;i<T;i++)
                nc_mqa_attention(p_q+i*q_dim,c.k_cache,c.v_cache,nullptr,cfg.dsa_topk,
                    g.d_dsa_o+i*q_dim,g.d_attn_split_o,g.d_attn_split_ml,
                    pos_start+i,1,cfg.n_heads,cfg.head_dim,g.stream);
        } else nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg.dsa_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, live);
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
    }

    void staged(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg, int T, NcStats& stats,
                bool changed){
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
        if(cache_warm && m.adaptive){
            victims=m.slot_to_expert;
            m.adaptive->rank(cold,victims);
        } else if(stage_warm){
            victims=m.slot_to_expert;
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
            m.qtip_L_bits, m.qtip_codebook_id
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
            cudaStreamWaitEvent(g.copy_stream,g.used[b],0);
            SlabMap map;
            std::fill_n(map.slot,512,short(-1));
            for(int j=0;j<n;j++){
                int e=cold[i+j];
                map.slot[e]=j;
                cudaMemcpyAsync(g.slab[b]+j*ebytes,m.vram_promo_src(e),ebytes,
                                cudaMemcpyHostToDevice,g.copy_stream);
            }
            cudaEventRecord(g.ready[b],g.copy_stream);
            cudaStreamWaitEvent(g.stream,g.ready[b],0);
            pool.data=g.slab[b];
            qpool.data=g.slab[b];
            launch(map);
            for(int j=0;j<n && i+j<(cache_warm?cache_warm:stage_warm) && i+j<int(victims.size());j++){
                int old=victims[i+j], e=cold[i+j];
                if(cache_warm ? m.adaptive->warm_score(e)<=m.adaptive->warm_score(old)+1
                              : counts[e]<=counts[old]) break;
                int slot=m.expert_to_slot[old];
                live::warm(m.gpu_slot_ptr(slot,eb),g.slab[b]+j*ebytes,ebytes,g.stream,
                           old,e,m.expert_to_slot,m.slot_to_expert);
                changed=true;
                stats.lru_promotions++;
                stats.cache_d2d++;
            }
            cudaEventRecord(g.used[b],g.stream);
        }
        if(changed)publish(g,m);
        // Every original slot has been written exactly once across all the slabs.
        reduce<<<dim3(6,T),128,0,g.stream>>>(g.mx_work.partial,g.d_latent_accum);
    }

