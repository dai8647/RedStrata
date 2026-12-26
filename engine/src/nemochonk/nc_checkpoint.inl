// engine/src/nemochonk/nc_checkpoint.inl - Hybrid prefix state save/restore (included inside nc_engine.cu).

bool NcEngine::save_checkpoint(const std::vector<int>& committed_tokens, NcStateCheckpoint& out, std::string& err) {
    if (tp_) { err = "prefix checkpoint not supported in TP4 mode"; return false; }
    if (cur_pos_ <= 0 || (int)committed_tokens.size() != cur_pos_) {
        err = "invalid checkpoint state/length mismatch";
        return false;
    }
    if (impl_->mtp.loaded && !impl_->mtp_pending_toks.empty()) {
        auto& gl = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        impl_->flush_mtp_pending(gl, cfg_, opts_.max_ctx, opts_.max_chunk,
                                 impl_->split_fast && opts_.shortcut_overlap, stats_);
    }

    out = NcStateCheckpoint{};
    out.tokens = committed_tokens;
    out.pos = cur_pos_;
    out.mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
    out.kv_tq4 = impl_->kv_tq4;
    out.quest_pages = impl_->quest_pages;
    out.lsa_enable = impl_->lsa_enable;
    out.idx_k_int8 = impl_->idx_k_int8;

    const size_t q_elems = (size_t)cfg_.gdp_q_dim() * 3;
    const size_t k_elems = (size_t)cfg_.gdp_k_dim() * 3;
    const size_t v_elems = (size_t)cfg_.gdp_v_dim() * 3;
    const size_t s_elems = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;

    out.gdp.resize((size_t)cfg_.num_gdp_layers);
    out.dsa.resize((size_t)cfg_.num_dsa_layers + (impl_->mtp.loaded ? 1u : 0u));

    auto save_dsa = [&](const DsaCache& dc, int len, NcStateCheckpoint::DsaLayerSnap& dst, cudaStream_t stream) -> bool {
        dst.len = len;
        dst.n_pages = (len > 0) ? ((len + sm86::tq4::QUEST_PAGE - 1) / sm86::tq4::QUEST_PAGE) : 0;
        if (len <= 0) return true;
        if (impl_->kv_tq4) {
            dst.k_q4.resize((size_t)len * 32);
            dst.v_q4.resize((size_t)len * 32);
            dst.k_scale.resize((size_t)len);
            dst.v_scale.resize((size_t)len);
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.k_q4.data(), dc.k_q4, dst.k_q4.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.v_q4.data(), dc.v_q4, dst.v_q4.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.k_scale.data(), dc.k_scale, dst.k_scale.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.v_scale.data(), dc.v_scale, dst.v_scale.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        } else {
            dst.k_cache.resize((size_t)len * cfg_.head_dim);
            dst.v_cache.resize((size_t)len * cfg_.head_dim);
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.k_cache.data(), dc.k_cache, dst.k_cache.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.v_cache.data(), dc.v_cache, dst.v_cache.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        }
        if (impl_->idx_k_int8 && dc.idx_k_q8) {
            dst.idx_k_q8.resize((size_t)len * cfg_.dsa_head_dim);
            dst.idx_k_scale.resize((size_t)len);
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.idx_k_q8.data(), dc.idx_k_q8, dst.idx_k_q8.size() * sizeof(int8_t), cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.idx_k_scale.data(), dc.idx_k_scale, dst.idx_k_scale.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        } else {
            dst.idx_k_cache.resize((size_t)len * cfg_.dsa_head_dim);
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.idx_k_cache.data(), dc.idx_k_cache, dst.idx_k_cache.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        }
        if (impl_->quest_pages && dc.idx_k_min && dc.idx_k_max && dst.n_pages > 0) {
            dst.idx_k_min.resize((size_t)dst.n_pages * cfg_.dsa_head_dim);
            dst.idx_k_max.resize((size_t)dst.n_pages * cfg_.dsa_head_dim);
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.idx_k_min.data(), dc.idx_k_min, dst.idx_k_min.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.idx_k_max.data(), dc.idx_k_max, dst.idx_k_max.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        }
        return true;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (bw.spec.mixer == MixerKind::GDP) {
            const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            auto& dst = out.gdp[(size_t)bw.spec.gdp_idx];
            dst.q_conv.resize(q_elems);
            dst.k_conv.resize(k_elems);
            dst.v_conv.resize(v_elems);
            dst.ssm.resize(s_elems);
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.q_conv.data(), gs.q_conv, q_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.k_conv.data(), gs.k_conv, k_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.v_conv.data(), gs.v_conv, v_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst.ssm.data(), gs.ssm, s_elems * sizeof(float), cudaMemcpyDeviceToHost, g.stream));
        } else if (bw.spec.mixer == MixerKind::DSA_MQA) {
            if (!save_dsa(impl_->dsa_caches[(size_t)bw.spec.dsa_idx], cur_pos_,
                          out.dsa[(size_t)bw.spec.dsa_idx], g.stream)) return false;
        }
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    out.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(out.saved_last_h.data(), gl.d_saved_last_h,
                                  (size_t)cfg_.dim * sizeof(uint16_t), cudaMemcpyDeviceToHost, gl.stream));
    if (impl_->mtp.loaded) {
        auto& gm = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(gm.dev_id));
        if (!save_dsa(impl_->mtp.cache, impl_->mtp.pos, out.dsa.back(), gm.stream)) return false;
    }

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }
    live_tokens_ = committed_tokens;
    live_mtp_pos_ = out.mtp_pos;
    return true;
}

bool NcEngine::restore_checkpoint(const NcStateCheckpoint& cp, bool& kv_reused_in_vram, std::string& err) {
    kv_reused_in_vram = false;
    if (tp_) { err = "prefix checkpoint not supported in TP4 mode"; return false; }
    if (cp.pos <= 0 || cp.pos > opts_.max_ctx || (int)cp.tokens.size() != cp.pos ||
        cp.kv_tq4 != impl_->kv_tq4 || cp.quest_pages != impl_->quest_pages ||
        cp.lsa_enable != impl_->lsa_enable || cp.idx_k_int8 != impl_->idx_k_int8 ||
        (int)cp.gdp.size() != cfg_.num_gdp_layers ||
        cp.dsa.size() != (size_t)cfg_.num_dsa_layers + (impl_->mtp.loaded ? 1u : 0u) ||
        (int)cp.saved_last_h.size() != cfg_.dim) {
        err = "incompatible checkpoint";
        return false;
    }

    // Fast path: if GPU VRAM already holds this exact prefix [0..cp.pos-1], skip uploading KV tensors.
    const bool vram_kv_intact =
        (int)live_tokens_.size() >= cp.pos &&
        std::memcmp(live_tokens_.data(), cp.tokens.data(), (size_t)cp.pos * sizeof(int)) == 0 &&
        (!impl_->mtp.loaded || live_mtp_pos_ >= cp.mtp_pos);
    kv_reused_in_vram = vram_kv_intact;

    const size_t q_elems = (size_t)cfg_.gdp_q_dim() * 3;
    const size_t k_elems = (size_t)cfg_.gdp_k_dim() * 3;
    const size_t v_elems = (size_t)cfg_.gdp_v_dim() * 3;
    const size_t s_elems = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;

    auto restore_dsa = [&](DsaCache& dc, const NcStateCheckpoint::DsaLayerSnap& src, cudaStream_t stream) -> bool {
        if (src.len <= 0) return true;
        if (!vram_kv_intact) {
            if (impl_->kv_tq4) {
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.k_q4, src.k_q4.data(), src.k_q4.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.v_q4, src.v_q4.data(), src.v_q4.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.k_scale, src.k_scale.data(), src.k_scale.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.v_scale, src.v_scale.data(), src.v_scale.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            } else {
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.k_cache, src.k_cache.data(), src.k_cache.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.v_cache, src.v_cache.data(), src.v_cache.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            }
            if (impl_->idx_k_int8 && dc.idx_k_q8) {
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.idx_k_q8, src.idx_k_q8.data(), src.idx_k_q8.size() * sizeof(int8_t), cudaMemcpyHostToDevice, stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.idx_k_scale, src.idx_k_scale.data(), src.idx_k_scale.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            } else {
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.idx_k_cache, src.idx_k_cache.data(), src.idx_k_cache.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            }
        }
        // Always restore Quest page envelopes (last partial page may have been widened by later tokens).
        if (impl_->quest_pages && dc.idx_k_min && dc.idx_k_max && !src.idx_k_min.empty()) {
            NC_CUDA_CHECK(cudaMemcpyAsync(dc.idx_k_min, src.idx_k_min.data(), src.idx_k_min.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dc.idx_k_max, src.idx_k_max.data(), src.idx_k_max.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        }
        // Recompute exact 16-token LSA envelopes from restored K_index (rollback-safe, zero Host RAM overhead).
        if (impl_->lsa_enable && dc.lsa_min_q8 && src.len > 0) {
            if (impl_->idx_k_int8 && dc.idx_k_q8) {
                hip_dsa::lsa_update_pages_q8(dc.idx_k_q8, dc.idx_k_scale, dc.lsa_min_q8, dc.lsa_max_q8, dc.lsa_env_scale, 0, src.len, stream);
            } else {
                hip_dsa::lsa_update_pages_bf16(dc.idx_k_cache, dc.lsa_min_q8, dc.lsa_max_q8, dc.lsa_env_scale, 0, src.len, stream);
            }
        }
        return true;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            const auto& src = cp.gdp[(size_t)bw.spec.gdp_idx];
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.q_conv, src.q_conv.data(), q_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.k_conv, src.k_conv.data(), k_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.v_conv, src.v_conv.data(), v_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.ssm, src.ssm.data(), s_elems * sizeof(float), cudaMemcpyHostToDevice, g.stream));
        } else if (bw.spec.mixer == MixerKind::DSA_MQA) {
            if (!restore_dsa(impl_->dsa_caches[(size_t)bw.spec.dsa_idx],
                             cp.dsa[(size_t)bw.spec.dsa_idx], g.stream)) return false;
        }
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    NC_CUDA_CHECK(cudaMemcpyAsync(gl.d_saved_last_h, cp.saved_last_h.data(),
                                  (size_t)cfg_.dim * sizeof(uint16_t), cudaMemcpyHostToDevice, gl.stream));
    if (impl_->mtp.loaded) {
        auto& gm = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(gm.dev_id));
        if (!restore_dsa(impl_->mtp.cache, cp.dsa.back(), gm.stream)) return false;
        impl_->mtp.pos = cp.mtp_pos;
    }

    cur_pos_ = cp.pos;
    live_tokens_ = cp.tokens;
    live_mtp_pos_ = cp.mtp_pos;
    impl_->mtp_pending_toks.clear();
    impl_->suffix.clear();
    if (opts_.suffix_draft) impl_->suffix.append(cp.tokens.data(), (int)cp.tokens.size());
    impl_->specter.reset();
    impl_->evict.reset(opts_.evict.profile_steps);
    impl_->cli_last_dsa_idx = -1;

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }
    return true;
}
