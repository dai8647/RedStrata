// engine/src/nemochonk/nc_reasoning_guards.inl - EAT / MTI / internal-CUSUM read-only probes & CFG blend
// Included inside namespace strata::nemochonk in nc_engine.cu (zero virtual dispatch, zero hot-loop overhead).

namespace {
struct GdpProbeBackup {
    int idx;
    int gpu_slot;
    std::vector<uint16_t> qc, kc, vc;
    std::vector<float> ssm;
};
}  // namespace

// Shared read-only 1-token probe helper: backs up non-zero-hist GDP state, runs forward_tokens(..., need_full_logits=true)
// with record_gdp_hist=true (uses k_gdp_verify_ro on HIP zero-hist layers -> zero KV/GDP pollution), then restores state.
bool NcEngine::probe_virtual_token_entropy(int probe_tok, float& out_entropy, std::string& err) {
    out_entropy = 0.0f;
    if (!impl_ || impl_->gpus.empty() || cur_pos_ >= opts_.max_ctx - 1) {
        err = "engine not ready for virtual entropy probe";
        return false;
    }
    const int H = cfg_.dim;
    auto& gl = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = cur_pos_;
    const size_t saved_live_sz = live_tokens_.size();
    const bool saved_mtp_loaded = impl_->mtp.loaded;
    std::vector<uint16_t> saved_last_h((size_t)H);
    NC_CUDA_CHECK(cudaMemcpy(saved_last_h.data(), gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToHost));

    std::vector<GdpProbeBackup> gdp_backups;
    const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
    const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
    const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
    const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
#if defined(__HIP_PLATFORM_AMD__)
        if (impl_->split_fast && gs.ver_fused != nullptr && gs.ssm_hist == nullptr) continue;
#endif
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        GdpProbeBackup bk{bw.spec.gdp_idx, bw.gpu_slot,
                          std::vector<uint16_t>(q_sz), std::vector<uint16_t>(k_sz),
                          std::vector<uint16_t>(v_sz), std::vector<float>(s_sz)};
        NC_CUDA_CHECK(cudaMemcpy(bk.qc.data(), gs.q_conv, q_sz * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(bk.kc.data(), gs.k_conv, k_sz * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(bk.vc.data(), gs.v_conv, v_sz * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(bk.ssm.data(), gs.ssm, s_sz * 4, cudaMemcpyDeviceToHost));
        gdp_backups.push_back(std::move(bk));
    }

    impl_->mtp.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<float> probe_logits;
    bool ok = forward_tokens(&probe_tok, 1, /*need_full_logits=*/true, &probe_logits, nullptr, err);
    impl_->record_gdp_hist = false;
    impl_->mtp.loaded = saved_mtp_loaded;

    cur_pos_ = saved_pos;
    if (live_tokens_.size() > saved_live_sz) live_tokens_.resize(saved_live_sz);
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    NC_CUDA_CHECK(cudaMemcpy(gl.d_saved_last_h, saved_last_h.data(), (size_t)H * 2, cudaMemcpyHostToDevice));
    for (const auto& bk : gdp_backups) {
        auto& g = impl_->gpus[(size_t)bk.gpu_slot];
        auto& gs = impl_->gdp_states[(size_t)bk.idx];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaMemcpy(gs.q_conv, bk.qc.data(), q_sz * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(gs.k_conv, bk.kc.data(), k_sz * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(gs.v_conv, bk.vc.data(), v_sz * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(gs.ssm, bk.ssm.data(), s_sz * 4, cudaMemcpyHostToDevice));
    }

    if (ok && !probe_logits.empty()) {
        out_entropy = EatMonitor::shannon_entropy_f32(probe_logits.data(), (int)probe_logits.size());
    }
    return ok;
}

bool NcEngine::read_last_step_entropy_and_hidden(float& out_entropy, std::vector<float>* out_hidden_f32, std::string& err) {
    out_entropy = 0.0f;
    if (!impl_ || impl_->gpus.empty()) { err = "engine not loaded"; return false; }
    auto& gl = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int row = std::clamp(impl_->last_logits_row, 0, 3);
    const float* d_row_logits = gl.d_logits + (size_t)row * cfg_.vocab_size;
    // Reuse gl.d_router_logits (>= 512 floats) as 96-float scratch + 1 float output (zero extra VRAM)
    float* d_sc = gl.d_router_logits;
    float* d_out_h = gl.d_router_logits + 96;
    nc_logits_entropy_f32(d_row_logits, cfg_.vocab_size, d_sc, d_out_h, gl.stream);
    NC_CUDA_CHECK(cudaMemcpyAsync(&out_entropy, d_out_h, sizeof(float), cudaMemcpyDeviceToHost, gl.stream));

    std::vector<uint16_t> h_bf16;
    if (out_hidden_f32) {
        h_bf16.resize((size_t)cfg_.dim);
        NC_CUDA_CHECK(cudaMemcpyAsync(h_bf16.data(), gl.d_saved_last_h, (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, gl.stream));
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    if (out_hidden_f32) {
        out_hidden_f32->resize((size_t)cfg_.dim);
        for (int i = 0; i < cfg_.dim; ++i) {
            uint32_t u = (uint32_t)h_bf16[(size_t)i] << 16;
            float f;
            std::memcpy(&f, &u, 4);
            (*out_hidden_f32)[(size_t)i] = f;
        }
    }
    return true;
}

bool NcEngine::eval_mti_cfg_token(int prev_tok, float gamma, NcSampleOpts* sample, int& out_guided_tok, std::string& err) {
    if (!impl_ || impl_->gpus.empty() || cur_pos_ >= opts_.max_ctx - 1) {
        err = "engine not ready for MTI CFG";
        return false;
    }
    const int V = cfg_.vocab_size;
    const int H = cfg_.dim;
    auto& gl = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    // 1. Copy current conditional logits from last step's row
    const int row = std::clamp(impl_->last_logits_row, 0, 3);
    static thread_local std::vector<float> cond_logits, weak_logits, guided_logits;
    cond_logits.resize((size_t)V);
    NC_CUDA_CHECK(cudaMemcpy(cond_logits.data(), gl.d_logits + (size_t)row * V, (size_t)V * 4, cudaMemcpyDeviceToHost));

    // 2. Run 1-step read-only weak-condition pass (mti_weak_pass=true: skips KV append & distant DSA retrieval)
    const int saved_pos = cur_pos_;
    const size_t saved_live_sz = live_tokens_.size();
    const bool saved_mtp_loaded = impl_->mtp.loaded;
    std::vector<uint16_t> saved_last_h((size_t)H);
    NC_CUDA_CHECK(cudaMemcpy(saved_last_h.data(), gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToHost));

    std::vector<GdpProbeBackup> bks;
    const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3, k_sz = (size_t)cfg_.gdp_k_dim() * 3;
    const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
    const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
#if defined(__HIP_PLATFORM_AMD__)
        if (impl_->split_fast && gs.ver_fused != nullptr && gs.ssm_hist == nullptr) continue;
#endif
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        GdpProbeBackup bk{bw.spec.gdp_idx, bw.gpu_slot,
                          std::vector<uint16_t>(q_sz), std::vector<uint16_t>(k_sz),
                          std::vector<uint16_t>(v_sz), std::vector<float>(s_sz)};
        NC_CUDA_CHECK(cudaMemcpy(bk.qc.data(), gs.q_conv, q_sz * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(bk.kc.data(), gs.k_conv, k_sz * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(bk.vc.data(), gs.v_conv, v_sz * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(bk.ssm.data(), gs.ssm, s_sz * 4, cudaMemcpyDeviceToHost));
        bks.push_back(std::move(bk));
    }

    impl_->mtp.loaded = false;
    impl_->record_gdp_hist = true;
    impl_->mti_weak_pass = true;
    bool ok = forward_tokens(&prev_tok, 1, /*need_full_logits=*/true, &weak_logits, nullptr, err);
    impl_->mti_weak_pass = false;
    impl_->record_gdp_hist = false;
    impl_->mtp.loaded = saved_mtp_loaded;

    cur_pos_ = saved_pos;
    if (live_tokens_.size() > saved_live_sz) live_tokens_.resize(saved_live_sz);
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    NC_CUDA_CHECK(cudaMemcpy(gl.d_saved_last_h, saved_last_h.data(), (size_t)H * 2, cudaMemcpyHostToDevice));
    for (const auto& bk : bks) {
        auto& g = impl_->gpus[(size_t)bk.gpu_slot];
        auto& gs = impl_->gdp_states[(size_t)bk.idx];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaMemcpy(gs.q_conv, bk.qc.data(), q_sz * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(gs.k_conv, bk.kc.data(), k_sz * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(gs.v_conv, bk.vc.data(), v_sz * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(gs.ssm, bk.ssm.data(), s_sz * 4, cudaMemcpyHostToDevice));
    }
    if (!ok || (int)weak_logits.size() != V) return false;

    guided_logits.resize((size_t)V);
    MtiThrottle::blend_cfg_logits(cond_logits.data(), weak_logits.data(), V, gamma, guided_logits.data());
    if (sample && sample->temp > 0.0f) {
        bool acc_unused = false;
        out_guided_tok = sample_speculative_row(guided_logits.data(), V, *sample, -1, acc_unused);
    } else {
        int best_id = 0;
        float best_v = guided_logits[0];
        for (int i = 1; i < V; ++i) {
            if (guided_logits[(size_t)i] > best_v) { best_v = guided_logits[(size_t)i]; best_id = i; }
        }
        out_guided_tok = best_id;
    }
    return true;
}
