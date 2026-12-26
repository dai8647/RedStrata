// engine/src/nemochonk/nc_dsa_alloc.inl - Unified DSA/LSA-16/IndexServe cache allocation (included inside NcEngine::Impl).

    // Allocates KV (BF16 or TurboQuant-4), K_index (BF16 or IndexServe INT8, VRAM or mapped Host-RAM),
    // legacy Quest 64-tok envelopes, and LSA-16 conservative INT8 envelopes for one DSA layer (trunk or MTP).
    bool alloc_dsa_cache(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int max_ctx, std::string& err) {
        if (kv_tq4) {
            if (!(dc.k_q4    = g.dev_alloc<uint32_t>((size_t)max_ctx * 32, err))) return false;
            if (!(dc.k_scale = g.dev_alloc<__half>((size_t)max_ctx, err))) return false;
            if (!(dc.v_q4    = g.dev_alloc<uint32_t>((size_t)max_ctx * 32, err))) return false;
            if (!(dc.v_scale = g.dev_alloc<__half>((size_t)max_ctx, err))) return false;
        } else {
            if (!(dc.k_cache = g.dev_alloc<__nv_bfloat16>((size_t)max_ctx * cfg.head_dim, err))) return false;
            if (!(dc.v_cache = g.dev_alloc<__nv_bfloat16>((size_t)max_ctx * cfg.head_dim, err))) return false;
        }

        dc.idx_k_is_int8 = idx_k_int8;
        dc.idx_k_is_host = idx_k_host_offload;
        if (idx_k_int8) {
            const size_t q8_bytes = (size_t)max_ctx * cfg.dsa_head_dim * sizeof(int8_t);
            const size_t sc_bytes = (size_t)max_ctx * sizeof(__half);
            if (idx_k_host_offload) {
                NC_CUDA_CHECK(cudaHostAlloc(&dc.h_idx_k_host, q8_bytes, cudaHostAllocMapped));
                NC_CUDA_CHECK(cudaHostAlloc(&dc.h_idx_k_scale_host, sc_bytes, cudaHostAllocMapped));
                NC_CUDA_CHECK(cudaHostGetDevicePointer(&dc.idx_k_q8, dc.h_idx_k_host, 0));
                NC_CUDA_CHECK(cudaHostGetDevicePointer(&dc.idx_k_scale, dc.h_idx_k_scale_host, 0));
                idx_k_host_bytes_total += q8_bytes + sc_bytes;
            } else {
                if (!(dc.idx_k_q8    = g.dev_alloc<int8_t>((size_t)max_ctx * cfg.dsa_head_dim, err))) return false;
                if (!(dc.idx_k_scale = g.dev_alloc<__half>((size_t)max_ctx, err))) return false;
                idx_k_vram_bytes_total += q8_bytes + sc_bytes;
            }
        } else {
            const size_t bf_bytes = (size_t)max_ctx * cfg.dsa_head_dim * sizeof(__nv_bfloat16);
            if (idx_k_host_offload) {
                NC_CUDA_CHECK(cudaHostAlloc(&dc.h_idx_k_host, bf_bytes, cudaHostAllocMapped));
                NC_CUDA_CHECK(cudaHostGetDevicePointer(&dc.idx_k_cache, dc.h_idx_k_host, 0));
                idx_k_host_bytes_total += bf_bytes;
            } else {
                if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)max_ctx * cfg.dsa_head_dim, err))) return false;
                idx_k_vram_bytes_total += bf_bytes;
            }
        }

        if (quest_pages) {
            const size_t n_pg = ((size_t)max_ctx + sm86::tq4::QUEST_PAGE - 1) / sm86::tq4::QUEST_PAGE;
            if (!(dc.idx_k_min = g.dev_alloc<__nv_bfloat16>(n_pg * cfg.dsa_head_dim, err))) return false;
            if (!(dc.idx_k_max = g.dev_alloc<__nv_bfloat16>(n_pg * cfg.dsa_head_dim, err))) return false;
            idx_k_vram_bytes_total += 2 * n_pg * cfg.dsa_head_dim * sizeof(__nv_bfloat16);
        }

        if (lsa_enable) {
            const size_t n_pg = ((size_t)max_ctx + hip_dsa::LSA_PAGE - 1) / hip_dsa::LSA_PAGE;
            if (!(dc.lsa_min_q8    = g.dev_alloc<int8_t>(n_pg * cfg.dsa_head_dim, err))) return false;
            if (!(dc.lsa_max_q8    = g.dev_alloc<int8_t>(n_pg * cfg.dsa_head_dim, err))) return false;
            if (!(dc.lsa_env_scale = g.dev_alloc<__half>(n_pg, err))) return false;
            idx_k_vram_bytes_total += n_pg * (2 * (size_t)cfg.dsa_head_dim + sizeof(__half));
        }
        return true;
    }

    void free_dsa_host_caches() noexcept {
        for (auto& dc : dsa_caches) {
            if (dc.h_idx_k_host)       { (void)cudaFreeHost(dc.h_idx_k_host);       dc.h_idx_k_host = nullptr; }
            if (dc.h_idx_k_scale_host) { (void)cudaFreeHost(dc.h_idx_k_scale_host); dc.h_idx_k_scale_host = nullptr; }
        }
        if (mtp.cache.h_idx_k_host)       { (void)cudaFreeHost(mtp.cache.h_idx_k_host);       mtp.cache.h_idx_k_host = nullptr; }
        if (mtp.cache.h_idx_k_scale_host) { (void)cudaFreeHost(mtp.cache.h_idx_k_scale_host); mtp.cache.h_idx_k_scale_host = nullptr; }
    }
