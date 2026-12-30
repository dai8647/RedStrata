// engine/src/nemochonk/nc_moe_dispatch.inl - Hybrid GPU/CPU/Peer/Apto MoE dispatch (included inside NcEngine::Impl).
    struct MoeDispatchPlan {
        int target = -1;
        int n_gpu_tasks = 0;
        int n_gpu_groups = 0;
        int n_peer_tasks = 0;
        int n_peer_groups = 0;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool cpu_async_started = false;
        bool async_route_pending = false;
        bool async_use_extra = false;
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<int> promote_candidates;
    };

    static inline uint16_t host_f32_to_bf16(float x) noexcept {
        uint32_t u;
        std::memcpy(&u, &x, sizeof(float));
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    }

    static inline void fill_cpu_group_ptrs(const MoeLayerWeights& m, int e, CpuExpertGroup& cg) noexcept {
        if (m.use_qtip_cpu) {
            if (m.use_qtip_v2 && (size_t)e < m.qtip_exp_meta.size()) {
                const auto& em = m.qtip_exp_meta[(size_t)e];
                const auto lay = QtipExpertLayout::make((int)m.h_qtip_su_w2.size(), (int)m.h_qtip_su_w1.size(),
                                                        em.k_w1, em.k_w2);
                const uint8_t* base = m.qtip_host_shadow.get() + m.qtip_exp_offs[(size_t)e];
                cg.fmt        = ExpertFmt::QTIP3;
                cg.w1_packed  = base;
                cg.w1_scale   = base + lay.off_w1_sv();
                cg.w2_packed  = base + lay.off_w2_trellis();
                cg.w2_scale   = base + lay.off_w2_sv();
                cg.qtip_su_w1 = m.h_qtip_su_w1.data();
                cg.qtip_su_w2 = m.h_qtip_su_w2.data();
                cg.qtip_lut   = (em.codebook_id == QTIP_CODEBOOK_HYB_Q4) ? m.h_qtip_lut_q4_f32 : m.h_qtip_lut_f32;
                cg.qtip_L_bits= m.qtip_L_bits;
                cg.qtip_cb    = (int)em.codebook_id;
                cg.qtip_k_w1  = (int)em.k_w1;
                cg.qtip_k_w2  = (int)em.k_w2;
            } else {
                const uint8_t* base = m.qtip_host_shadow.get() + (size_t)e * m.qtip_lay.total();
                cg.fmt        = ExpertFmt::QTIP3;
                cg.w1_packed  = base;
                cg.w1_scale   = base + m.qtip_lay.off_w1_sv();
                cg.w2_packed  = base + m.qtip_lay.off_w2_trellis();
                cg.w2_scale   = base + m.qtip_lay.off_w2_sv();
                cg.qtip_su_w1 = m.h_qtip_su_w1.data();
                cg.qtip_su_w2 = m.h_qtip_su_w2.data();
                cg.qtip_lut   = m.h_qtip_lut_f32;
                cg.qtip_L_bits= m.qtip_L_bits;
                cg.qtip_cb    = m.qtip_codebook_id;
                cg.qtip_k_w1  = 3;
                cg.qtip_k_w2  = 3;
            }
        } else {
            cg.fmt       = m.slices[(size_t)e].fmt;
            cg.w1_packed = m.host_w1_p(e);
            cg.w1_scale  = m.host_w1_s(e);
            cg.w2_packed = m.host_w2_p(e);
            cg.w2_scale  = m.host_w2_s(e);
        }
    }

    inline void launch_split_hot_gpu(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                                     int T, bool use_extra) {
        const int* active_map = use_extra ? m.decode_map : m.device_map;
        if (m.use_qtip_vram) {
            sm86::qtip::QtipPool qpool{
                m.d_expert_pool, m.qtip_lay.total(),
                m.qtip_lay.off_w1_sv(), m.qtip_lay.off_w2_trellis(), m.qtip_lay.off_w2_sv(),
                use_extra ? m.borrowed : nullptr,
                m.d_qtip_su_w1, m.d_qtip_su_w2, m.d_qtip_lut_bf16,
                m.qtip_L_bits, m.qtip_codebook_id,
                m.d_qtip_lut_q4_bf16, m.use_qtip_v2 ? m.d_qtip_slots : nullptr
            };
            sm86::qtip::split_hot_qtip(g.d_latent_in, qpool, g.d_topk_ids, g.d_topk_wts,
                                       g.qtip_work, g.d_latent_accum, T, cfg.expert_hidden_dim,
                                       g.stream, active_map, cfg.clamp_scale);
        } else {
            sm86::mx::Pool pool{m.d_expert_pool, eb.total(), eb.w1_packed,
                eb.w1_packed + eb.w1_scale, eb.w1_packed + eb.w1_scale + eb.w2_packed};
            if (use_extra) pool.borrowed = m.borrowed;
            if (!m.device_map)
                sm86::nc_mxfp4_tc_sm86(g.d_latent_in, pool, g.d_topk_ids, g.d_topk_wts, g.mx_work,
                    g.d_latent_accum, T, cfg.expert_hidden_dim, g.stream,
                    mx_q8 && T <= 4 ? sm86::mx::Path::Q8 : sm86::mx::Path::Fast, cfg.clamp_scale);
            else
                sm86::mx::split_hot(g.d_latent_in, pool, g.d_topk_ids, g.d_topk_wts, g.mx_work,
                    g.d_latent_accum, T, cfg.expert_hidden_dim, g.stream, active_map, cfg.clamp_scale);
        }
    }

    void begin_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          bool overlap_cpu, int promote_thresh, NcStats& stats,
                          MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Commit completed async copy_stream LRU promotion (non-blocking poll, zero g.stream stall!)
        if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            m.expert_to_slot[(size_t)m.promo_cand] = m.promo_slot;
            m.slot_to_expert[(size_t)m.promo_slot] = m.promo_cand;
            m.slot_last_use[(size_t)m.promo_slot]  = ++m.lru_clock;
            m.promo_in_flight = false;
            m.promo_cand = -1;
            m.promo_slot = -1;
        }

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream);
        NcVramMask vram_mask{};
        float eff_cache_bias = 0.0f;
        if (cache_bias > 0.0f && T <= 8 && m.vram_slots < E && E <= 512) {
            const bool use_ex_m = arena.decoding && m.borrowed;
            const auto& sl_m = use_ex_m ? m.decode_slots : m.expert_to_slot;
            if ((int)sl_m.size() >= E) {
                for (int e = 0; e < E; ++e) {
                    if (sl_m[(size_t)e] >= 0) vram_mask.bits[e >> 6] |= (1ULL << (e & 63));
                }
                eff_cache_bias = cache_bias;
            }
        }
        nc_moe_router_topk(g.d_router_logits, m.router_biases, g.d_topk_ids, g.d_topk_wts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream,
                           {}, eff_cache_bias, vram_mask);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream);
        if(split_fast){
            // Cold and hot rows reduce independently, both in fixed order.
            // An all-resident layer always keeps identity slot order.
            stats.total_expert_lookups+=T*K;
            stats.vram_expert_hits+=T*K;
            const bool use_extra=arena.decoding && m.borrowed;
            const auto& slots=use_extra ? m.decode_slots : m.expert_to_slot;
            const bool packed=g.route_device && T<=4;
            const bool can_stage = stage_min && (!m.use_qtip_vram || m.qtip_host_shadow) && T >= stage_min;
            const bool can_async = async_route && packed && m.device_map && overlap_cpu &&
                                   !can_stage && !trace.is_open() &&
                                   plan.target < 0 && g.route_ev != nullptr;
            if (can_async) {
                auto* policy = m.adaptive.get();
                bool changed = false;
                if (policy && policy->poll(m.promo_ev, m.expert_to_slot, m.slot_to_expert)) {
                    changed = true;
                    ++stats.lru_promotions;
                    ++stats.cache_commits;
                }
                if (changed) publish(g, m);
                const int* active_map = use_extra ? m.decode_map : m.device_map;
                bool skip_hot = early_cpu && (!policy || policy->pending < 0);
                sm86::ahead::publish<<<T,256,0,g.stream>>>(g.route_device, g.d_topk_ids,
                    g.d_topk_wts, g.d_latent_in, skip_hot ? active_map : nullptr,
                    nullptr, g.d_task_wt);
                (void)cudaEventRecord(g.route_ev, g.stream);
                if (profile_split && T<=4) (void)cudaEventRecord(g.hot_start, g.stream);
                launch_split_hot_gpu(g, m, cfg, T, use_extra);
                if (profile_split && T<=4) (void)cudaEventRecord(g.hot_end, g.stream);
                plan.async_route_pending = true;
                plan.async_use_extra = use_extra;
                return;
            }
            if(m.device_map){
                if(packed){
                    // An admission can evict a current hit at the fence.
                    // Never elide that row's latent while a swap is pending.
                    const int* active_map=use_extra?m.decode_map:m.device_map;
                    bool skip_hot=early_cpu && (!m.adaptive || m.adaptive->pending<0);
                    sm86::ahead::publish<<<T,256,0,g.stream>>>(g.route_device,g.d_topk_ids,
                        g.d_topk_wts,g.d_latent_in,skip_hot?active_map:nullptr,
                        plan.target>=0?g.d_task_tok:nullptr,g.d_task_wt);
                }else{
                    (void)cudaMemcpyAsync(g.h_topk_ids,g.d_topk_ids,T*K*sizeof(int),cudaMemcpyDeviceToHost,g.stream);
                    (void)cudaMemcpyAsync(g.h_topk_wts,g.d_topk_wts,T*K*sizeof(float),cudaMemcpyDeviceToHost,g.stream);
                }
                live::check(cudaStreamSynchronize(g.stream));
                if(packed){
                    std::copy_n(g.route_host->id,T*K,g.h_topk_ids);
                    std::copy_n(g.route_host->weight,T*K,g.h_topk_wts);
                }
                auto* policy=m.adaptive.get();
                bool changed=false;
                SpAcWindowSensor spac_win;
                const bool use_spac = moe_spac && !prefill && T >= 2;
                const bool use_cecar = cecar_evict && !prefill;
                if (use_spac || use_cecar) spac_win.analyze(g.h_topk_ids, T * K);
                if(policy){
                    if(policy->poll(m.promo_ev,m.expert_to_slot,m.slot_to_expert)){
                        changed=true;
                        ++stats.lru_promotions;
                        ++stats.cache_commits;
                    }
                    if(prefill ? cache_warm : cache_budget) {
                        if (use_cecar) policy->observe_cecar(g.h_topk_ids, g.h_topk_wts, T*K, T, false, spac_win.win_cnt);
                        else if (use_spac) policy->observe_spac(g.h_topk_ids, T*K, T, false, spac_win.win_cnt);
                        else policy->observe(g.h_topk_ids,T*K,T,prefill);
                    }
                }
                if(trace.is_open()){
                    trace<<m.ckpt_prefix<<" "<<T;
                    for(int i=0;i<T*K;i++)trace<<" "<<g.h_topk_ids[i];
                    trace<<'\n';
                }
                if(stage_min && (!m.use_qtip_vram || m.qtip_host_shadow) && T>=stage_min){
                    // Slab kernels take their map by value. Coalesce any
                    // just-completed async admission and staged swaps into
                    // one pinned upload, never two writes per router fence.
                    staged(g,m,cfg,T,stats,changed);
                    return;
                }
                if(changed)publish(g,m);
                // Only touch the buckets actually needed by a small window.
                int active[512], count=0;
                for(int i=0;i<T*K;i++){
                    int e=g.h_topk_ids[i];
                    if(slots[e]<0){
                        if(cpu_buckets[e].empty())active[count++]=e;
                        cpu_buckets[e].push_back({i/K,g.h_topk_wts[i]});
                        --stats.vram_expert_hits;
                        ++stats.cpu_expert_misses;
                    }
                }
                bool admit=policy && !prefill && cache_budget && admissions.eligible();
                if(count){
                    if(!packed){
                        nc_bf16_to_f32(g.d_latent_in,g.d_latent_in_f32,T*L,g.stream);
                        (void)cudaMemcpyAsync(g.h_latent_in,g.d_latent_in_f32,T*L*sizeof(float),cudaMemcpyDeviceToHost,g.stream);
                    }
                    std::sort(active,active+count);
                    plan.cpu_groups.reserve(count);
                    for(int h=0;h<count;h++){
                        int e=active[h];
                        auto& b=cpu_buckets[e];
                        for(size_t i=0;i<b.size();i+=8){
                            CpuExpertGroup cg;
                            fill_cpu_group_ptrs(m, e, cg);
                            cg.count=std::min<size_t>(8,b.size()-i);
                            for(int j=0;j<cg.count;j++){
                                cg.token_idx[j]=b[i+j].first;
                                cg.weight[j]=b[i+j].second;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                        b.clear();
                    }
                    stats.cpu_groups+=plan.cpu_groups.size();
                    if(!packed)live::check(cudaStreamSynchronize(g.stream));
                    std::memset(g.h_latent_cpu,0,T*L*sizeof(float));
                    if(overlap_cpu){
                        cpu_pool->start_groups_async(plan.cpu_groups.data(),plan.cpu_groups.size(),
                            packed?g.route_host->latent:g.h_latent_in,g.h_latent_cpu,T,L,
                            cfg.expert_hidden_dim,cfg.clamp_scale);
                        plan.cpu_async_started=true;
                    }else if(packed){
                        std::copy_n(g.route_host->latent,T*L,g.h_latent_in);
                    }
                    if(admit && (!m.use_qtip_vram || m.qtip_host_shadow)){
                        const bool psr_ok = (psr_mode == PsrMode::Off) || psr_ctrl.can_submit(m.moe_ordinal);
                        int e = !psr_ok ? -1
                              : (use_cecar ? policy->choose_cecar(active, count, spac_win.win_cnt)
                              : (use_spac ? policy->choose_spac(active, count, spac_win.win_cnt)
                                          : policy->choose(active, count)));
                        const bool has_victim = (e >= 0) && (use_cecar
                            ? (policy->victim_cecar(m.slot_to_expert, e, spac_win.win_cnt[e]) >= 0)
                            : (use_spac
                                ? (policy->victim_spac(m.slot_to_expert, e, spac_win.win_cnt[e]) >= 0)
                                : (policy->victim(m.slot_to_expert, e) >= 0)));
                        if(e>=0 && m.qtip_can_promote_expert(e) && has_victim){
                            if (use_cecar) {
                                policy->submit_cecar(e, spac_win.win_cnt[e], m.gpu_slot_ptr(policy->spare,eb), m.vram_promo_src(e),
                                                     m.vram_promo_bytes(e,eb), g.copy_stream, m.promo_ev);
                            } else if (use_spac) {
                                policy->submit_spac(e, spac_win.win_cnt[e], m.gpu_slot_ptr(policy->spare,eb), m.vram_promo_src(e),
                                                    m.vram_promo_bytes(e,eb), g.copy_stream, m.promo_ev);
                            } else {
                                policy->submit(e,m.gpu_slot_ptr(policy->spare,eb),m.vram_promo_src(e),
                                               m.vram_promo_bytes(e,eb),g.copy_stream,m.promo_ev);
                            }
                            if (psr_mode != PsrMode::Off) psr_ctrl.register_submit(m.moe_ordinal, e, m.promo_ev);
#if defined(__HIP_PLATFORM_AMD__) && defined(_WIN32)
                            (void)cudaStreamQuery(g.copy_stream);
#endif
                            --admissions.left;
                            ++stats.cache_submits;
                        }
                    }
                }
            }
            if(profile_split && T<=4)(void)cudaEventRecord(g.hot_start,g.stream);
            launch_split_hot_gpu(g, m, cfg, T, use_extra);
            if(profile_split && T<=4)(void)cudaEventRecord(g.hot_end,g.stream);
#if defined(__HIP_PLATFORM_AMD__) && defined(_WIN32)
            else if(T<=4) (void)cudaStreamQuery(g.stream);
#endif
            return;
        }
        if (stable && m.vram_slots==E && T<=4) {
            // Official all-MXFP4 placement has slot == expert id. No host work list.
            prepare_tasks<<<(T*K+127)/128,128,0,g.stream>>>(m.d_expert_pool,eb.total(),
                eb.w1_packed,eb.w1_packed+eb.w1_scale,eb.w1_packed+eb.w1_scale+eb.w2_packed,
                g.d_topk_ids,K,T*K,g.d_w1_ptrs,g.d_s1_ptrs,g.d_w2_ptrs,g.d_s2_ptrs,g.d_task_tok);
            stats.total_expert_lookups+=T*K;
            stats.vram_expert_hits+=T*K;
            plan.n_gpu_tasks=T*K;
            return;
        }
        nc_bf16_to_f32(g.d_latent_in, g.d_latent_in_f32, (int64_t)T * L, g.stream);

        (void)cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
        (void)cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        (void)cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        (void)cudaStreamSynchronize(g.stream);

        (void)cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);

        plan.cpu_groups.clear();
        plan.promote_candidates.clear();
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > (stable ? 4 : 1));

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            for (int k = 0; k < T*K; ++k) {
                int e = g.h_topk_ids[k];
                float wt = g.h_topk_wts[k];
                stats.total_expert_lookups++;
                m.expert_hits[(size_t)e]++;
                int slot = m.expert_to_slot[(size_t)e];
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty()) ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                    g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, eb);
                    g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, eb);
                    g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, eb);
                    g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, eb);
                    g.h_task_tok[gcnt] = k/K;
                    g.h_task_wt[gcnt]  = wt;
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, eb);
                    peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, eb);
                    peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, eb);
                    peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, eb);
                    peer.h_task_tok[pcnt] = 0;
                    peer.h_task_wt[pcnt]  = wt;
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    CpuExpertGroup cg;
                    cg.fmt       = m.slices[(size_t)e].fmt;
                    cg.w1_packed = m.host_w1_p(e);
                    cg.w1_scale  = m.host_w1_s(e);
                    cg.w2_packed = m.host_w2_p(e);
                    cg.w2_scale  = m.host_w2_s(e);
                    cg.count     = 1;
                    cg.token_idx[0] = k/K;
                    cg.weight[0]    = wt;
                    plan.cpu_groups.push_back(cg);
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            if (gcnt > 0) {
                (void)cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                (void)cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                (void)cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                (void)cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                (void)cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                (void)cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
            }
        } else {
            // Prefill T>1: bucket GPU0, Peer GPU, and CPU tokens by expert ID
            for (int e = 0; e < E; ++e) {
                gpu_buckets[(size_t)e].clear();
                if (peer.active()) peer_buckets[(size_t)e].clear();
                cpu_buckets[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = g.h_topk_ids[t * K + k];
                    float wt = g.h_topk_wts[t * K + k];
                    stats.total_expert_lookups++;
                    int slot = m.expert_to_slot[(size_t)e];
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty()) ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        gpu_buckets[(size_t)e].push_back({t, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        peer_buckets[(size_t)e].push_back({t, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        cpu_buckets[(size_t)e].push_back({t, wt});
                        if (T <= 4 && promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) {
                            m.expert_hits[(size_t)e]++;
                            if ((int)m.expert_hits[(size_t)e] >= promote_thresh) plan.promote_candidates.push_back(e);
                        }
                    }
                }
            }
            const size_t max_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
            int tok_off = 0, grp_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0;
            for (int e = 0; e < E; ++e) {
                const auto& gb = gpu_buckets[(size_t)e];
                if (!gb.empty()) {
                    int slot = m.expert_to_slot[(size_t)e];
                    for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = m.gpu_w1_p(slot, eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, eb);
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        g.h_groups[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g.h_task_tok[tok_off + j] = gb[i + j].first;
                            g.h_task_wt[tok_off + j]  = gb[i + j].second;
                        }
                        tok_off += c;
                    }
                }
                if (peer.active()) {
                    const auto& pb = peer_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_gpu_g) {
                            int c = (int)std::min<size_t>(max_gpu_g, pb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
                            peer.h_groups[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                peer.h_task_tok[p_tok_off + j] = pb[i + j].first;
                                peer.h_task_wt[p_tok_off + j]  = pb[i + j].second;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                const auto& cb = cpu_buckets[(size_t)e];
                if (!cb.empty()) {
                    for (size_t i = 0; i < cb.size(); i += 8) {
                        int c = (int)std::min<size_t>(8, cb.size() - i);
                        CpuExpertGroup cg;
                        cg.fmt       = m.slices[(size_t)e].fmt;
                        cg.w1_packed = m.host_w1_p(e);
                        cg.w1_scale  = m.host_w1_s(e);
                        cg.w2_packed = m.host_w2_p(e);
                        cg.w2_scale  = m.host_w2_s(e);
                        cg.count     = c;
                        for (int j = 0; j < c; ++j) {
                            cg.token_idx[j] = cb[i + j].first;
                            cg.weight[j]    = cb[i + j].second;
                        }
                        plan.cpu_groups.push_back(cg);
                    }
                }
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            if (grp_cnt > 0) {
                (void)cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                (void)cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                (void)cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
            }
        }

        // Launch Peer GPU experts asynchronously in parallel with GPU0 mixer + shared + hot experts + CPU pool!
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_bf16);
            for (int i = 0; i < n_lat; ++i) dst_bf16[i] = host_f32_to_bf16(g.h_latent_in[i]);

            (void)cudaSetDevice(peer.dev_id);
            (void)cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            (void)cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_bf16, (size_t)n_lat * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, peer.stream);
            if (!plan.use_grouped_gpu) {
                int pcnt = plan.n_peer_tasks;
                (void)cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                (void)cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                (void)cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                (void)cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                (void)cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                (void)cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                nc_mxfp4_experts_gpu_batched(
                    peer.d_latent_in, peer.d_w1_ptrs, peer.d_s1_ptrs, peer.d_w2_ptrs, peer.d_s2_ptrs,
                    peer.d_task_tok, peer.d_task_wt, peer.d_moe_inter, peer.d_latent_accum,
                    pcnt, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
            } else {
                (void)cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                (void)cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                (void)cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                nc_mxfp4_experts_gpu_grouped(
                    peer.d_latent_in, peer.d_groups, plan.n_peer_groups,
                    peer.d_task_tok, peer.d_task_wt, peer.d_moe_inter, peer.d_latent_accum,
                    L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer, n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                (void)cudaMemcpyAsync(peer.h_latent_out, peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                (void)cudaEventRecord(peer.done_ev, peer.stream);
            }
            (void)cudaSetDevice(g.dev_id);
        }

        plan.cpu_async_started = false;
        // Peer GPU latent addition is deferred to finish_moe_routed() so peer work overlaps
        // with CPU/local GPU execution without double-adding into g.d_latent_accum (P0-3 fix).

        if (!plan.cpu_groups.empty()) {
            if (g.cpu_add_pending && g.cpu_add_done_ev) {
                (void)cudaEventSynchronize(g.cpu_add_done_ev);
                g.cpu_add_pending = false;
            }
            std::memset(g.h_latent_cpu, 0, (size_t)T * L * sizeof(float));
            if (overlap_cpu) {
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             g.h_latent_in, g.h_latent_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale);
                plan.cpu_async_started = true;
            }
        }
    }

    void finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out,
                           __nv_bfloat16* routed_out, int T, bool overlap_cpu,
                           NcStats& stats, MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const float* cpu_add_ptr = nullptr;

        nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream);
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream);
        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream);
#if defined(__HIP_PLATFORM_AMD__) && defined(_WIN32)
        if (plan.async_route_pending || (!plan.cpu_groups.empty() && plan.cpu_async_started)) (void)cudaStreamQuery(g.stream);
#endif
        if (plan.async_route_pending) {
            plan.async_route_pending = false;
            const int K = cfg.num_experts_per_tok;
            const auto& slots = plan.async_use_extra ? m.decode_slots : m.expert_to_slot;
            live::check(cudaEventSynchronize(g.route_ev));
            std::copy_n(g.route_host->id, T * K, g.h_topk_ids);
            std::copy_n(g.route_host->weight, T * K, g.h_topk_wts);
            auto* policy = m.adaptive.get();
            SpAcWindowSensor spac_win;
            const bool use_spac = moe_spac && !prefill && T >= 2;
            const bool use_cecar = cecar_evict && !prefill;
            if (use_spac || use_cecar) spac_win.analyze(g.h_topk_ids, T * K);
            if (policy && (prefill ? cache_warm : cache_budget)) {
                if (use_cecar) policy->observe_cecar(g.h_topk_ids, g.h_topk_wts, T * K, T, false, spac_win.win_cnt);
                else if (use_spac) policy->observe_spac(g.h_topk_ids, T * K, T, false, spac_win.win_cnt);
                else policy->observe(g.h_topk_ids, T * K, T, prefill);
            }
            int active[512], count = 0;
                for (int i = 0; i < T * K; ++i) {
                    int e = g.h_topk_ids[i];
                    if (slots[e] < 0) {
                        // Phase 2B Step 6 CECAR opt-in cache-conditional pruning: skip uncached cold expert with wt < thresh
                        if (cecar_prune_thresh > 0.0f && g.h_topk_wts[i] < cecar_prune_thresh) {
                            --stats.vram_expert_hits;
                            continue;
                        }
                        // Phase 2 Step 4 PSR steered (opt-in A/B only): skip ultra-low-weight cold tail expert
                        if (psr_mode == PsrMode::Steered && g.h_topk_wts[i] < psr_steer_wcap) {
                            --stats.vram_expert_hits;
                            continue;
                        }
                        if (cpu_buckets[e].empty()) active[count++] = e;
                        cpu_buckets[e].push_back({i / K, g.h_topk_wts[i]});
                        --stats.vram_expert_hits;
                        ++stats.cpu_expert_misses;
                    }
                }
            if (count > 0) {
                std::sort(active, active + count);
                plan.cpu_groups.clear();
                plan.cpu_groups.reserve(count);
                std::vector<std::pair<int, CpuExpertGroup>> deque_items;
                const bool do_apto = apto_steal && !reclaim_prefill && (!m.use_qtip_vram || m.qtip_host_shadow) && T >= 3 && T <= 4 &&
                                     count >= apto_min_cold && g.slab[0] != nullptr &&
                                     g.slab[1] != nullptr && g.slab_size >= 2;
                if (do_apto) deque_items.reserve(count);
                int prio_active[512], prio_cnt = 0;
                for (int h = 0; h < count; ++h) {
                    int e = active[h];
                    auto& b = cpu_buckets[e];
                    if (T >= 3 && (b.size() >= 2 || (!b.empty() && b[0].first == 0))) {
                        prio_active[prio_cnt++] = e;
                    }
                    for (size_t i = 0; i < b.size(); i += 8) {
                        CpuExpertGroup cg;
                        fill_cpu_group_ptrs(m, e, cg);
                        cg.count = std::min<size_t>(8, b.size() - i);
                        for (int j = 0; j < cg.count; ++j) {
                            cg.token_idx[j] = b[i + j].first;
                            cg.weight[j] = b[i + j].second;
                        }
                        if (do_apto) deque_items.push_back({e, cg});
                        else plan.cpu_groups.push_back(cg);
                    }
                    b.clear();
                }

                // Stage 4 Apto Deque / Phase 2 Step 3 HybriMoE descending load scheduler + SP-MoE 3-way overlap
                int apto_buf = -1;
                bool sp_cpu_async = false;
                if (do_apto && (int)deque_items.size() >= 6) {
                    const int total_items = (int)deque_items.size();
                    const int max_gpu = std::min(g.slab_size, total_items - 4);
                    std::vector<int> gpu_sel, cpu_sel;
                    if (hybrimoe_sched) {
                        std::vector<HybriMoEItem> hitems;
                        hitems.reserve((size_t)total_items);
                        for (int idx = 0; idx < total_items; ++idx) {
                            hitems.push_back(HybriMoEItem{deque_items[(size_t)idx].first,
                                                          deque_items[(size_t)idx].second.count, idx});
                        }
                        HybriMoEScheduler::partition(hitems, max_gpu, apto_gpu_share, 4, gpu_sel, cpu_sel);
                        if (use_spac && (int)gpu_sel.size() > 0) {
                            int n_multi = 0;
                            for (int idx : gpu_sel) if (deque_items[(size_t)idx].second.count >= 2) ++n_multi;
                            if (n_multi == 0 && total_items <= 10) {
                                cpu_sel.insert(cpu_sel.begin(), gpu_sel.begin(), gpu_sel.end());
                                gpu_sel.clear();
                            }
                        }
                    } else {
                        std::stable_sort(deque_items.begin(), deque_items.end(),
                                         [](const auto& a, const auto& b) { return a.second.count < b.second.count; });
                        int n_gpu = std::clamp((int)std::lround((float)total_items * apto_gpu_share), 2, std::max(2, max_gpu));
                        if (use_spac) {
                            int n_multi = 0;
                            for (int idx = total_items - 1; idx >= 0 && deque_items[(size_t)idx].second.count >= 2; --idx) {
                                ++n_multi;
                            }
                            if (n_multi >= 2) {
                                n_gpu = std::min(n_gpu, std::min(n_multi, max_gpu));
                            } else if (n_multi == 0 && total_items <= 10) {
                                n_gpu = 0;
                            }
                        }
                        const int n_cpu = total_items - n_gpu;
                        for (int j = 0; j < n_gpu; ++j) gpu_sel.push_back(n_cpu + j);
                        for (int j = 0; j < n_cpu; ++j) cpu_sel.push_back(j);
                    }

                    for (int idx : cpu_sel) plan.cpu_groups.push_back(deque_items[(size_t)idx].second);
                    const int n_gpu = (int)gpu_sel.size();

                    // Phase 2 Step 3 (SP-MoE): launch 6-core AVX2 CPU group ASYNCHRONOUSLY BEFORE DMA/slab enqueue
                    // so Hot VRAM GEMM (Stream 0), DMA H2D (copy_stream), and CPU AVX2 overlap in 3-way parallel!
                    if (sp_moe_overlap && overlap_cpu && !plan.cpu_groups.empty()) {
                        if (g.cpu_add_pending && g.cpu_add_done_ev) {
                            (void)cudaEventSynchronize(g.cpu_add_done_ev);
                            g.cpu_add_pending = false;
                        }
                        std::memset(g.h_latent_cpu, 0, (size_t)T * L * sizeof(float));
                        cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                                     g.route_host->latent, g.h_latent_cpu, T, L, I, cfg.clamp_scale);
                        sp_cpu_async = true;
                    }

                    if (n_gpu > 0) {
                    apto_buf = g.slab_cur;
                    g.slab_cur ^= 1;

                    // Priority PCIe H2D into g.slab[apto_buf] BEFORE background cache admission
                    (void)cudaStreamWaitEvent(g.copy_stream, g.used[apto_buf], 0);
                    sm86::mx::SlabMap smap;
                    std::fill_n(smap.slot, 512, short(-1));
                    const size_t apto_stride = m.vram_expert_bytes(eb);
                    for (int j = 0; j < n_gpu; ++j) {
                        int e = deque_items[(size_t)gpu_sel[(size_t)j]].first;
                        smap.slot[e] = (short)j;
                        const size_t cbytes = m.vram_promo_bytes(e, eb);
                        (void)cudaMemcpyAsync(g.slab[apto_buf] + (size_t)j * apto_stride, m.vram_promo_src(e), cbytes,
                                        cudaMemcpyHostToDevice, g.copy_stream);
                        if (m.use_qtip_v2) {
                            const auto& em = m.qtip_exp_meta[(size_t)e];
                            g.h_slab_qtip_slots[apto_buf][j] = QtipSlotDesc{
                                static_cast<uint32_t>(((size_t)j * apto_stride) >> 8),
                                em.k_w1, em.k_w2, em.codebook_id, 0
                            };
                        }
                    }
                    if (m.use_qtip_v2) {
                        (void)cudaMemcpyAsync(g.d_slab_qtip_slots[apto_buf], g.h_slab_qtip_slots[apto_buf],
                                        (size_t)n_gpu * sizeof(QtipSlotDesc), cudaMemcpyHostToDevice, g.copy_stream);
                    }
                    (void)cudaEventRecord(g.ready[apto_buf], g.copy_stream);
#if defined(__HIP_PLATFORM_AMD__) && defined(_WIN32)
                    (void)cudaStreamQuery(g.copy_stream);
#endif
                    (void)cudaStreamWaitEvent(g.stream, g.ready[apto_buf], 0);
                    if (m.use_qtip_vram) {
                        sm86::qtip::QtipPool slab_qpool{
                            g.slab[apto_buf], m.qtip_lay.total(),
                            m.qtip_lay.off_w1_sv(), m.qtip_lay.off_w2_trellis(), m.qtip_lay.off_w2_sv(),
                            nullptr, m.d_qtip_su_w1, m.d_qtip_su_w2, m.d_qtip_lut_bf16,
                            m.qtip_L_bits, m.qtip_codebook_id,
                            m.d_qtip_lut_q4_bf16, m.use_qtip_v2 ? g.d_slab_qtip_slots[apto_buf] : nullptr
                        };
                        sm86::qtip::split_slab_add_qtip(g.d_latent_in, slab_qpool, g.d_topk_ids, g.d_topk_wts, g.qtip_work,
                            g.d_latent_accum, T, cfg.expert_hidden_dim, g.stream, smap, cfg.clamp_scale);
                    } else {
                        sm86::mx::Pool slab_pool{g.slab[apto_buf], eb.total(), eb.w1_packed,
                            eb.w1_packed + eb.w1_scale, eb.w1_packed + eb.w1_scale + eb.w2_packed};
                        sm86::mx::split_slab_add(g.d_latent_in, slab_pool, g.d_topk_ids, g.d_topk_wts, g.mx_work,
                            g.d_latent_accum, T, cfg.expert_hidden_dim, g.stream, smap, cfg.clamp_scale);
                    }
                    (void)cudaEventRecord(g.used[apto_buf], g.stream);
#if defined(__HIP_PLATFORM_AMD__) && defined(_WIN32)
                    (void)cudaStreamQuery(g.stream);
#endif
                    stats.apto_steals += 1;
                    stats.apto_experts_gpu += (uint64_t)n_gpu;
                    }
                } else if (do_apto) {
                    for (auto& it : deque_items) plan.cpu_groups.push_back(it.second);
                }

                // HybriMoE LPT (descending token count) for non-Apto CPU groups as well (eliminates 6-core tail stragglers)
                if (hybrimoe_sched && !sp_cpu_async && plan.cpu_groups.size() > 1) {
                    std::stable_sort(plan.cpu_groups.begin(), plan.cpu_groups.end(),
                                     [](const CpuExpertGroup& a, const CpuExpertGroup& b) { return a.count > b.count; });
                }
                if (sp_moe_overlap && overlap_cpu && !sp_cpu_async && !plan.cpu_groups.empty()) {
                    if (g.cpu_add_pending && g.cpu_add_done_ev) {
                        (void)cudaEventSynchronize(g.cpu_add_done_ev);
                        g.cpu_add_pending = false;
                    }
                    std::memset(g.h_latent_cpu, 0, (size_t)T * L * sizeof(float));
                    cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                                 g.route_host->latent, g.h_latent_cpu, T, L, I, cfg.clamp_scale);
                    sp_cpu_async = true;
                }

                stats.cpu_groups += plan.cpu_groups.size();
                bool admit = policy && !prefill && cache_budget && admissions.eligible();
                if (admit && (!m.use_qtip_vram || m.qtip_host_shadow)) {
                    const bool psr_ok = (psr_mode == PsrMode::Off) || psr_ctrl.can_submit(m.moe_ordinal);
                    int e = -1;
                    bool has_victim = false;
                    if (psr_ok && use_cecar) {
                        e = policy->choose_cecar(active, count, spac_win.win_cnt);
                        has_victim = (e >= 0) && (policy->victim_cecar(m.slot_to_expert, e, spac_win.win_cnt[e]) >= 0);
                    } else if (psr_ok && use_spac) {
                        e = policy->choose_spac(active, count, spac_win.win_cnt);
                        has_victim = (e >= 0) && (policy->victim_spac(m.slot_to_expert, e, spac_win.win_cnt[e]) >= 0);
                    } else if (psr_ok) {
                        const int* cand_arr = (T >= 3 && prio_cnt > 0) ? prio_active : active;
                        const int  cand_cnt = (T >= 3 && prio_cnt > 0) ? prio_cnt : count;
                        e = policy->choose(cand_arr, cand_cnt);
                        has_victim = (e >= 0) && (policy->victim(m.slot_to_expert, e) >= 0);
                    }
                    if (e >= 0 && m.qtip_can_promote_expert(e) && has_victim) {
                        if (use_cecar) {
                            policy->submit_cecar(e, spac_win.win_cnt[e], m.gpu_slot_ptr(policy->spare, eb), m.vram_promo_src(e),
                                                 m.vram_promo_bytes(e, eb), g.copy_stream, m.promo_ev);
                        } else if (use_spac) {
                            policy->submit_spac(e, spac_win.win_cnt[e], m.gpu_slot_ptr(policy->spare, eb), m.vram_promo_src(e),
                                                m.vram_promo_bytes(e, eb), g.copy_stream, m.promo_ev);
                        } else {
                            policy->submit(e, m.gpu_slot_ptr(policy->spare, eb), m.vram_promo_src(e),
                                           m.vram_promo_bytes(e, eb), g.copy_stream, m.promo_ev);
                        }
                        if (psr_mode != PsrMode::Off) psr_ctrl.register_submit(m.moe_ordinal, e, m.promo_ev);
#if defined(__HIP_PLATFORM_AMD__) && defined(_WIN32)
                        (void)cudaStreamQuery(g.copy_stream);
#endif
                        --admissions.left;
                        ++stats.cache_submits;
                    }
                }
                auto w0 = profile_split ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (sp_cpu_async) {
                    cpu_pool->wait_groups_async();
                } else {
                    if (g.cpu_add_pending && g.cpu_add_done_ev) {
                        (void)cudaEventSynchronize(g.cpu_add_done_ev);
                        g.cpu_add_pending = false;
                    }
                    std::memset(g.h_latent_cpu, 0, (size_t)T * L * sizeof(float));
                    cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                         g.route_host->latent, g.h_latent_cpu, T, L, I, cfg.clamp_scale);
                }
                // Self-adaptive equilibrium feedback: check if PCIe finished before CPU
                if (apto_buf >= 0) {
                    if (cudaEventQuery(g.ready[apto_buf]) == cudaSuccess) {
                        apto_gpu_share = std::min(0.48f, apto_gpu_share + 0.025f);
                    } else {
                        apto_gpu_share = std::max(0.12f, apto_gpu_share - 0.035f);
                    }
                }
                if (profile_split) {
                    double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
                    stats.wait_ms += dt;
                    if (&m == &mtp.moe) stats.draft_wait_ms += dt;
                }
                plan.cpu_groups.clear();
                if (fuse_ops && g.d_latent_cpu_mapped) {
                    cpu_add_ptr = g.d_latent_cpu_mapped;
                } else {
                    (void)cudaMemcpyAsync(g.d_latent_cpu_in, g.h_latent_cpu, (size_t)T * L * sizeof(float),
                                    cudaMemcpyHostToDevice, g.stream);
                    nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
                }
            }
        }

        if (plan.n_gpu_tasks > 0) {
            const bool direct=stable && T<=4 && m.vram_slots==cfg.num_experts;
            if (!plan.use_grouped_gpu) {
                nc_mxfp4_experts_gpu_batched(
                    g.d_latent_in, g.d_w1_ptrs, g.d_s1_ptrs, g.d_w2_ptrs, g.d_s2_ptrs,
                    g.d_task_tok, direct ? g.d_topk_wts : g.d_task_wt, g.d_moe_inter, g.d_latent_accum,
                    plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream, g.d_partial);
            } else {
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, g.d_groups, plan.n_gpu_groups,
                    g.d_task_tok, direct ? g.d_topk_wts : g.d_task_wt, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream, g.d_partial);
            }
            if (stable)
                ordered_sum<<<dim3((L+127)/128,T),128,0,g.stream>>>(g.d_partial,g.d_latent_accum,
                    g.d_task_tok,plan.n_gpu_tasks,L,direct?cfg.num_experts_per_tok:0);
        }
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main, (int64_t)n_lat, g.stream);
            } else {
                (void)cudaEventSynchronize(peer.done_ev);
                (void)cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out, (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
        }

        if(profile_split && T<=4){
            float ms=0;
            (void)cudaEventSynchronize(g.hot_end);
            (void)cudaEventElapsedTime(&ms,g.hot_start,g.hot_end);
            stats.hot_ms+=ms;
        }
        if (!plan.cpu_groups.empty()) {
            auto start=profile_split ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (plan.cpu_async_started) {
                cpu_pool->wait_groups_async();
                plan.cpu_async_started = false;
            } else {
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     g.h_latent_in, g.h_latent_cpu, T, L, I, cfg.clamp_scale);
            }
            if(profile_split){
                double dt=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                stats.wait_ms+=dt;
                if(&m==&mtp.moe)stats.draft_wait_ms+=dt;
            }
            if (fuse_ops && g.d_latent_cpu_mapped) {
                cpu_add_ptr = g.d_latent_cpu_mapped;
            } else {
                (void)cudaMemcpyAsync(g.d_latent_cpu_in, g.h_latent_cpu, (size_t)T * L * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
            }
        }

        if (cpu_add_ptr != nullptr) {
            nc_add_rmsnorm_f32_to_bf16(g.d_latent_accum, cpu_add_ptr, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream);
            if (g.cpu_add_done_ev) {
                (void)cudaEventRecord(g.cpu_add_done_ev, g.stream);
                g.cpu_add_pending = true;
            }
        } else {
            nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream);
        }
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream);

        // Async non-blocking LRU promotion over pinned ring + g.copy_stream (zero g.stream compute stall!)
        if (!plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr &&
            (!m.use_qtip_vram || m.qtip_host_shadow)) {
            int cand = plan.promote_candidates[0];
            if (m.expert_to_slot[(size_t)cand] < 0 && m.qtip_can_promote_expert(cand)) {
                int ri = g.promo_ring_cur;
                if (g.h_promo_ring[ri] != nullptr && cudaEventQuery(g.promo_ring_ev[ri]) == cudaSuccess) {
                    int victim_slot = -1;
                    uint64_t best_ts = UINT64_MAX;
                    uint64_t cur_epoch_min = m.lru_clock > 40 ? (m.lru_clock - 40) : 0;
                    for (int sl = m.qtip_vram_k3_slots; sl < m.vram_slots; ++sl) {
                        if (m.slot_last_use[(size_t)sl] < best_ts && m.slot_last_use[(size_t)sl] < cur_epoch_min) {
                            best_ts = m.slot_last_use[(size_t)sl];
                            victim_slot = sl;
                        }
                    }
                    if (victim_slot >= 0) {
                        int old_e = m.slot_to_expert[(size_t)victim_slot];
                        if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                        m.slot_to_expert[(size_t)victim_slot] = -1;
                        const size_t pbytes = m.vram_promo_bytes(cand, eb);
                        std::memcpy(g.h_promo_ring[ri], m.vram_promo_src(cand), pbytes);
                        (void)cudaMemcpyAsync(m.gpu_slot_ptr(victim_slot, eb),
                                        g.h_promo_ring[ri], pbytes,
                                        cudaMemcpyHostToDevice, g.copy_stream);
                        (void)cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                        (void)cudaEventRecord(m.promo_ev, g.copy_stream);
                        g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                        m.promo_in_flight = true;
                        m.promo_cand = cand;
                        m.promo_slot = victim_slot;
                        m.expert_hits[(size_t)cand] = 0;
                        stats.lru_promotions++;
                    }
                }
            }
        }
    }

