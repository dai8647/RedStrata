// engine/src/nemochonk/nc_main.cpp - `strata-nemochonk` native Strata CLI, benchmark runner, and --serve protocol.
#include "nc_config.hpp"
#include "nc_engine.hpp"
#include "nc_gguf.hpp"
#include "nc_prefix_cache.hpp"
#include "nc_tekken.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.1.83"
#endif

using namespace strata::nemochonk;

namespace {

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

int sample_logits(const std::vector<float>& logits, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int V = (int)logits.size();
    auto safe_l = [&](int i) -> float {
        const float v = logits[(size_t)i];
        return std::isfinite(v) ? v : -1e30f;
    };
    if (temp <= 0.0f) {
        int best = 0;
        float bv = safe_l(0);
        for (int i = 1; i < V; ++i) {
            const float v = safe_l(i);
            if (v > bv) { bv = v; best = i; }
        }
        return best;
    }

    float max_l = safe_l(0);
    for (int i = 1; i < V; ++i) {
        const float v = safe_l(i);
        if (v > max_l) max_l = v;
    }
    const float inv_t = 1.0f / temp;

    // Pre-filter candidates using min_p in log-space for fast O(V) sampling over 262k vocab
    float min_logit_cut = -1e30f;
    if (min_p > 0.0f && min_p < 1.0f) {
        min_logit_cut = max_l + temp * std::log(min_p);
    }
    std::vector<std::pair<float, int>> cands;
    cands.reserve(4096);
    for (int i = 0; i < V; ++i) {
        float l = safe_l(i);
        if (l >= min_logit_cut) cands.push_back({l, i});
    }
    if (cands.empty()) {
        int best = 0;
        float bv = safe_l(0);
        for (int i = 1; i < V; ++i) {
            const float v = safe_l(i);
            if (v > bv) { bv = v; best = i; }
        }
        return best;
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize((size_t)top_k);

    double sum = 0.0;
    std::vector<double> probs(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp((double)((cands[i].first - max_l) * inv_t));
        sum += probs[i];
    }
    double inv_sum = 1.0 / sum;
    for (auto& p : probs) p *= inv_sum;

    size_t keep = probs.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= (double)top_p) { keep = i + 1; break; }
        }
    }
    double kept_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) kept_sum += probs[i];
    std::uniform_real_distribution<double> dist(0.0, kept_sum);
    double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return cands[i].second;
    }
    return cands[keep - 1].second;
}

void print_usage() {
    std::fprintf(stderr,
        "strata-nemochonk %s - Native Strata engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B)\n\n"
        "Usage:\n"
        "  strata-nemochonk --info --model DIR\n"
        "  strata-nemochonk --model DIR (--chat TEXT | --prompt TEXT | --ids 1,2,3) [--gen N] [options]\n"
        "  strata-nemochonk --model DIR --bench [--pp 512,2048,4096] [--tg 128] [--repeats 1] [options]\n"
        "  strata-nemochonk --model DIR --serve [options]\n\n"
        "Options:\n"
        "  --model DIR            HF checkpoint directory (params.json, tekken.json, consolidated-*.safetensors)\n"
        "  --chat TEXT            User message formatted with Mistral v15 chat + reasoning template\n"
        "  --system TEXT          Optional system prompt for --chat\n"
        "  --reasoning EFFORT     low | high | max | none (default: low)\n"
        "  --prompt TEXT          Raw text prompt (BOS + BPE, no chat tags)\n"
        "  --ids CSV              Comma-separated token IDs\n"
        "  --gen N                Max tokens to generate (default: 128)\n"
        "  --dense-quant MODE     bf16 (default), fp8, q8, head, fp8+q8, fp8+head, q8+head, all, q8all\n"
        "                         Q6 presets: q6gdp, q6trunk, q6all (+ LM head)\n"
        "  --split-fast           Official sm86 split kernels and fixed routing (implies stable)\n"
        "  --split-early-cpu      Publish verified sparse decode batches to the CPU in one pass\n"
        "  --split-pipe           Pipeline fully resident split prefill with --graphs\n"
        "  --stage-min N          Stage cold MXFP4 experts on GPU for batches >= N (N >= 5)\n"
        "  --stage-batch N        Experts per staging slab (1..48, default 48)\n"
        "  --stage-warm N         Experimental frequency warmup from staging, changes placement\n"
        "  --cache-warm N         Live D2D swaps/layer/chunk (requires --stage-min; default 0)\n"
        "  --cache-budget N       Live async swaps per decode step (0..28; default 0)\n"
        "  --freeze-cache         Disable all promotions, including --stage-warm and --promote\n"
        "  --cpu-q8               AVX2 Q8 activations for split CPU experts\n"
        "  --expert-profile FILE  Static counts, one layer prefix and 512 counts per line\n"
        "  --route-trace FILE     Record nonresident layer top-k IDs\n"
        "  --fixed-slots N        Require N expert slots per MoE in paired static tests\n"
        "  --last-slots N         Override last device trunk slots on split-fast\n"
        "  --draft-slots N        Reserve N slots for the draft MoE on split-fast\n"
        "  --mtp-floor F          Stop before a draft with top-1 probability below F (0..1)\n"
        "  --reclaim-prefill      Reuse WY and staging space for decode-only trunk slots\n"
        "  --route-packet         Single D2H of routes and latent for split decode\n"
        "  --split-segments       Capture GDP mixer segments on partial split\n"
        "  --split-profile        Log split allocation details and collect timing counters\n"
        "  --stable               Fixed ordering for MoE and DSA (freeze placement for exact tests)\n"
        "  --placement MODE       auto, split, tp4 (official Nano only)\n"
        "  --tp-replicate-shared  1 or 0 for replicated or sharded shared experts\n"
        "  --mtp-drafts K         TP4 draft count, 1..5 (default 3)\n"
        "  --tp-wire TYPE         fp32 or bf16 collective wire precision\n"
        "  --tp-mx-q8 0|1          Q8 routed decode and verify (auto with q8all and Q6)\n"
        "  --tp-wy 0|1             Chunked GDP prefill for 64+ tokens\n"
        "  --tp-pack 0|1           Pack Q8 at normalization epilogues\n"
        "  --tp-pack-relu 0|1      Also pack Q8 at W1 (experimental)\n"
        "  --tp-parallel 0|1       Pin four parallel launch threads with --graphs\n"
        "  --tp-local 0|1         Fuse shared expert update and next readers\n"
        "  --tp-wide 0|1           Fuse FP32 T=1 butterfly and wide read\n"
        "  --tp-wide-verify 0|1   Also fuse FP32 verification up to 4 rows\n"
        "  --tp-rsag 0|1           Reduce-scatter and all-gather at 256+ prefill rows\n"
        "  --tp-pp-bf16 0|1        BF16 prefill for chunks above 6 rows\n"
        "  --tp-stripes N          Prefill CTAs, 16, 32 or 64\n"
        "  --graphs               Full-resident CUDA graph decode and verify, implies --stable\n"
        "  --gpus N               Number of GPUs (1 to 8, default: 1)\n"
        "  --gpu-ids CSV          Explicit CUDA device IDs (e.g. 0 or 0,1)\n"
        "  --peer-device ID       Asymmetric Peer Experts GPU (keeps all dense/KV on GPU0, MoE tier on ID)\n"
        "  --peer-direct 0|1      Direct PCIe mapped-flag signal for --peer-device (default: env STRATA_PEER_DIRECT_SIGNAL)\n"
        "  --split B              Block split index for 2-GPU pipeline (default: auto=21)\n"
        "  --ctx N                Max KV context length (default: 8192)\n"
        "  --chunk N              Prefill chunk size (default: 256)\n"
        "  --vram-experts-gb F    Cap VRAM expert cache per GPU in GiB (-1 = auto fill)\n"
        "  --vram-reserve-gb F    VRAM headroom per GPU in GiB (default: 1.25)\n"
        "  --promote N            Dynamic LRU expert promotion threshold in decode (default: 3, 0 = off)\n"
        "  --overlap 0|1          Shortcut MoE CPU/GPU overlap (default: 1)\n"
        "  --cpu-threads N        AVX2 CPU cold-expert threads (default: auto)\n"
        "  --temp F               Sampling temperature (default: 0.0 greedy; recommended: 1.0)\n"
        "  --top-p F              Top-p nucleus sampling (default: 1.0)\n"
        "  --min-p F              Min-p threshold (default: 0.005)\n"
        "  --top-k N              Top-k cutoff (default: 0 = off)\n"
        "  --seed N               RNG seed (default: 42)\n"
        "  --mtp 0|1              Enable MTP speculative head (default: 0)\n"
        "  --mtp-depth K          Alias for --mtp-drafts, split supports 1..3\n"
        "  --draft-vocab N        FR-Spec JA-protected draft lm_head rows (0=full, e.g. 32768 or 49152)\n"
        "  --suffix-draft 0|1     Enable SuffixDecoding VRAM-0 CPU hybrid drafter (default: 0)\n"
        "  --suffix-min-match N   Minimum suffix match length for --suffix-draft (default: 3)\n"
        "  --async-route 0|1      Zero-bubble async route pipeline (overlap split_hot+mixer+shared with route sync)\n"
        "  --specter 0|1          Specter cost-model online dynamic MTP depth K* & floor (default: 0)\n"
        "  --fuse-ops 0|1         Enable B-1 fused wide_write_read_rmsnorm + zero-copy add_rmsnorm (default: 1)\n"
        "  --apto-steal 0|1       Enable Stage 4 Apto Deque self-adaptive GPU work-stealing (default: 0)\n"
        "  --apto-min-cold N      Min cold experts on T>=3 to trigger Apto GPU stealing (default: 12)\n"
        "  --kv-quant MODE        Phase 3 DSA KV format: bf16 (default) or tq4 (TurboQuant 4-bit, 4x smaller KV)\n"
        "  --quest-pages 0|1      Phase 3 Quest 64-tok page-pruned DSA indexer for >8K long context (default: 0)\n"
        "  --expert-quant MODE    Phase 4 MoE expert format: mxfp4 (default), qtip3_vram_mxfp4_ram (Hybrid), qtip3\n"
        "  --qtip-sidecar FILE    Path to .ncqtip (NCQTIP01) sidecar file for --expert-quant\n"
        "  --trunk-override FILE  Optional compact GGUF overriding matching trunk tensors (GGUF base only)\n"
        "  --prefix-cache-slots N Host-RAM hybrid prefix cache slots in --serve (default: 6, 0=off)\n"
        "  --prefix-cache-max-mb M Host-RAM hybrid prefix cache budget in MiB (default: 2048)\n"
        "  --eval-ppl FILE        Compute teacher-forced NLL/PPL on raw text file\n"
        "  --eval-logits-out FILE Dump per-token top-512 (id, logprob) binary for exact KL divergence\n"
        "  --dump-taps DIR        Dump FP32 layer taps & top-32 logits for parity verification\n"
        "  --cvec FILE            Project wide residual streams using an NCV1 basis\n"
        "  --cvec-scale F         Multiply per-direction strengths (default: 1.0)\n"
        "  --cvec-layers A B      Inclusive block range (default: all blocks)\n"
        "  --bench                Run official pp/tg benchmark sweep\n"
        "  --pp CSV               Prefill lengths for --bench (default: 512,2048)\n"
        "  --tg N                 Decode tokens for --bench (default: 128)\n"
        "  --repeats N            Benchmark repeats (default: 1)\n"
        "  --serve                Run Strata engine line protocol (stdin/stdout)\n"
        "  --version              Print version\n",
        NEMOCHONK_VERSION);
}

int run_info(const std::string& model_dir) {
    NcConfig cfg;
    std::string err;
    const bool is_gguf = GgufDir::is_gguf_path(model_dir);
    size_t n_shards = 0, n_tensors = 0;
    if (is_gguf) {
        GgufDir gd;
        if (!gd.open(model_dir, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        cfg = gd.cfg;
        n_shards = gd.shard_paths.size();
        n_tensors = gd.tensors.size();
    } else {
        if (!parse_nc_config(model_dir + "/params.json", cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        SafetensorsDir st;
        if (!st.open(model_dir, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = st.shard_paths.size();
        n_tensors = st.tensors.size();
    }
    std::printf("architecture:       MistralLarge5 / NemoChonk-Nano-95B-A7B\n");
    std::printf("sublayers:          %d -> %d fused blocks (%d GDP, %d DSA, %d MoE, %d Dense)\n",
                cfg.n_sublayers, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                cfg.num_moe_layers, cfg.num_dense_layers);
    std::printf("hidden_dim:         %d (dense_ffn=%d, vocab=%d)\n", cfg.dim, cfg.hidden_dim, cfg.vocab_size);
    std::printf("wide_residual:      %d streams (max_forget=%.3f)\n", cfg.num_residuals, cfg.wide_max_forget);
    std::printf("gdp:                heads=%d, qk_dim=%d, v_dim=%d, conv_k=%d, householder=%d\n",
                cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_conv_kernel, cfg.gdp_num_householder);
    std::printf("dsa_mqa:            q_heads=%d, kv_heads=%d, head_dim=%d, NoPE, topk=%d, idx_heads=%d, idx_dim=%d\n",
                cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa_topk, cfg.dsa_n_heads, cfg.dsa_head_dim);
    std::printf("latent_shortcut_moe: experts=%d, topk=%d, latent=%d, inter=%d, scale=%.2f, clamp=%.1f, MXFP4\n",
                cfg.num_experts, cfg.num_experts_per_tok, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                cfg.routed_scale, cfg.clamp_scale);
    std::printf("mtp:                %s (depth=%d, layers=%d, is_moe=%d, shortcut=%d)\n",
                cfg.has_mtp ? "present" : "none", cfg.mtp_depth, cfg.mtp_n_layers, (int)cfg.mtp_is_moe, (int)cfg.mtp_shortcut_moe);
    std::printf("%s:        %zu shards, %zu tensors\n", is_gguf ? "gguf" : "safetensors", n_shards, n_tensors);
    return 0;
}

static std::string base64_encode(const std::string& in) {
    static const char* kB64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    size_t i = 0;
    while (i + 3 <= in.size()) {
        uint32_t v = ((uint32_t)(uint8_t)in[i] << 16) | ((uint32_t)(uint8_t)in[i + 1] << 8) | (uint32_t)(uint8_t)in[i + 2];
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out.push_back(kB64[(v >> 6) & 63]);
        out.push_back(kB64[v & 63]);
        i += 3;
    }
    if (i < in.size()) {
        uint32_t v = (uint32_t)(uint8_t)in[i] << 16;
        if (i + 1 < in.size()) v |= (uint32_t)(uint8_t)in[i + 1] << 8;
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out.push_back((i + 1 < in.size()) ? kB64[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

int run_serve(NcEngine& eng, const TekkenTokenizer& tok_eng, const NcEngineOpts& opts) {
    const auto& cfg = eng.config();
    const auto& pl  = eng.placement();
#ifdef __HIP_PLATFORM_AMD__
    constexpr const char* kBackendName = "hip";
#else
    constexpr const char* kBackendName = "cuda";
#endif
    std::printf("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=%s gpus=%d blocks=%d vocab=%d chunk=%d vram_experts=%d/%d mtp=%d\n",
                kBackendName, pl.num_gpus, cfg.num_blocks(), cfg.vocab_size, opts.max_chunk,
                pl.total_vram_experts, pl.total_moe_experts, (int)pl.mtp_loaded);
    std::printf("READY %d 2\n", opts.max_ctx);
    std::fflush(stdout);

    NcPrefixCache pcache(opts.prefix_cache_slots,
                         size_t(std::max(0, opts.prefix_cache_max_mb)) << 20,
                         256);
    if (pcache.enabled() && !opts.quiet) {
        std::fprintf(stderr, "[nc] Hybrid prefix cache enabled: slots=%d max_mb=%d (min_tokens=%d)\n",
                     opts.prefix_cache_slots, opts.prefix_cache_max_mb, pcache.min_tokens());
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("ENC ", 0) == 0) {
            try {
                std::string b64 = line.substr(4);
                std::string plain = TekkenTokenizer::base64_decode(b64);
                auto enc_ids = tok_eng.encode_plain(plain);
                std::printf("IDS");
                if (!enc_ids.empty()) {
                    std::printf(" ");
                    for (size_t i = 0; i < enc_ids.size(); ++i) {
                        if (i) std::printf(",");
                        std::printf("%d", enc_ids[i]);
                    }
                }
                std::printf("\n");
            } catch (const std::exception& e) {
                std::printf("ERR enc_failed:%s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) == 0) {
            std::istringstream iss(line.substr(4));
            int max_new = 128;
            if (!(iss >> max_new) || max_new < 1) {
                std::printf("ERR invalid_max_new\n");
                std::fflush(stdout);
                continue;
            }
            float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
            int top_k = 0;
            bool emit_text = false;
            bool has_seed = false;
            uint64_t seed = 42;
            std::string tok_csv;
            std::string tok;
            bool bad_param = false;
            try {
                while (iss >> tok) {
                    if (tok.rfind("temperature=", 0) == 0) temp = std::stof(tok.substr(12));
                    else if (tok.rfind("top_p=", 0) == 0) top_p = std::stof(tok.substr(6));
                    else if (tok.rfind("min_p=", 0) == 0) min_p = std::stof(tok.substr(6));
                    else if (tok.rfind("top_k=", 0) == 0) top_k = std::stoi(tok.substr(6));
                    else if (tok.rfind("seed=", 0) == 0) { seed = std::stoull(tok.substr(5)); has_seed = true; }
                    else if (tok.rfind("text=", 0) == 0) emit_text = (tok.substr(5) != "0");
                    else tok_csv = tok;
                }
            } catch (const std::exception&) {
                bad_param = true;
            }
            if (!has_seed) {
                static std::atomic<uint64_t> s_seed_seq{0};
                uint64_t x = 0;
                try {
                    std::random_device rd;
                    x = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
                } catch (...) {
                    x = 0x9e3779b97f4a7c15ULL;
                }
                const uint64_t t_ns = static_cast<uint64_t>(
                    std::chrono::steady_clock::now().time_since_epoch().count());
                const uint64_t seq = s_seed_seq.fetch_add(1, std::memory_order_relaxed) + 1;
                x ^= t_ns ^ (seq * 0x9e3779b97f4a7c15ULL);
                x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
                x ^= x >> 27; x *= 0x94d049bb133111ebULL;
                x ^= x >> 31;
                seed = x;
            }
            if (bad_param) {
                std::printf("ERR invalid_param\n");
                std::fflush(stdout);
                continue;
            }
            auto ids = parse_csv_ints(tok_csv);
            if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }

            std::mt19937_64 rng(seed);
            NcSampleOpts samp{temp, top_p, min_p, top_k, seed ^ 0xA5A5A5A5A5A5A5A5ULL};
            std::vector<float> logits;
            int next_id = 0;
            std::string err;
            auto t0 = std::chrono::steady_clock::now();

            int prefix_hit = 0;
            bool vram_kv_reused = false;
            double restore_ms = 0.0;
            std::vector<int> committed_ids;
            if (const NcStateCheckpoint* best = pcache.find_best(ids)) {
                auto r0 = std::chrono::steady_clock::now();
                if (eng.restore_checkpoint(*best, vram_kv_reused, err)) {
                    auto r1 = std::chrono::steady_clock::now();
                    restore_ms = std::chrono::duration<double, std::milli>(r1 - r0).count();
                    prefix_hit = best->pos;
                    committed_ids = best->tokens;
                } else {
                    err.clear();
                    eng.reset_state();
                }
            } else {
                eng.reset_state();
            }

            // If this prompt has a Tekken v15 static header ([BOS]..before first [INST]) that is not yet cached,
            // prefill up to that boundary first and pin it so every new conversation reuses system+tools.
            int cur_start = prefix_hit;
            const int sys_end = pcache.enabled() ? NcPrefixCache::find_system_header_end(ids, pcache.min_tokens()) : 0;
            if (sys_end > cur_start && sys_end < (int)ids.size() && !pcache.has_exact(ids, sys_end)) {
                if (!eng.forward_tokens(ids.data() + cur_start, sys_end - cur_start,
                                        false, nullptr, nullptr, err)) {
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
                committed_ids.insert(committed_ids.end(), ids.begin() + cur_start, ids.begin() + sys_end);
                NcStateCheckpoint sys_cp;
                std::string cp_err;
                if (eng.save_checkpoint(committed_ids, sys_cp, cp_err)) {
                    pcache.insert(std::move(sys_cp), /*pinned=*/true);
                }
                cur_start = sys_end;
            }

            // Save prompt-end checkpoint at (ids.size() - 1) so BOTH:
            //   (a) next turn (even if DSH strips [THINK]) hits (N-1)/N2, AND
            //   (b) an exact retry of the same N-token prompt hits (N-1)/N (99.998%) instead of re-prefilling!
            const int prompt_cp_pos = (int)ids.size() - 1;
            const bool want_prompt_cp =
                pcache.enabled() &&
                prompt_cp_pos >= pcache.min_tokens() &&
                prompt_cp_pos > cur_start &&
                !pcache.has_exact(ids, prompt_cp_pos);
            if (want_prompt_cp) {
                if (!eng.forward_tokens(ids.data() + cur_start, prompt_cp_pos - cur_start,
                                        false, nullptr, nullptr, err)) {
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
                committed_ids.insert(committed_ids.end(), ids.begin() + cur_start, ids.begin() + prompt_cp_pos);
                NcStateCheckpoint prompt_cp;
                std::string cp_err;
                if (eng.save_checkpoint(committed_ids, prompt_cp, cp_err)) {
                    pcache.insert(std::move(prompt_cp), /*pinned=*/false);
                }
                cur_start = prompt_cp_pos;
            }

            const int suffix_len = (int)ids.size() - cur_start;
            if (!eng.forward_tokens(ids.data() + cur_start, suffix_len, temp > 0.0f,
                                    temp > 0.0f ? &logits : nullptr, &next_id, err)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            committed_ids.insert(committed_ids.end(), ids.begin() + cur_start, ids.end());
            if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
            auto t1 = std::chrono::steady_clock::now();
            double pp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (pcache.enabled() && !opts.quiet) {
                std::fprintf(stderr, "[nc-cache] hit=%d/%zu (%.1f%%, vram_kv=%d, restore=%.1fms) eval=%d pp=%.1fms slots=%zu ram=%.1fMiB\n",
                             prefix_hit, ids.size(),
                             ids.empty() ? 0.0 : (100.0 * prefix_hit / (double)ids.size()),
                             (int)vram_kv_reused, restore_ms, (int)ids.size() - prefix_hit, pp_ms,
                             pcache.size(), (double)pcache.total_bytes() / (1024.0 * 1024.0));
            }
            std::printf("PP %zu %.2f %d\n", ids.size(), pp_ms, prefix_hit);
            std::fflush(stdout);

            auto emit_tok = [&](int tid) {
                if (emit_text) {
                    std::string piece = tok_eng.decode_token(tid, false);
                    std::printf("TOK %d %s\n", tid, base64_encode(piece).c_str());
                } else {
                    std::printf("TOK %d\n", tid);
                }
                std::fflush(stdout);
            };

            int gen_cnt = 0;
            bool had_err = false;
            auto tg0 = std::chrono::steady_clock::now();
            while (gen_cnt < max_new) {
                emit_tok(next_id);
                gen_cnt++;
                if (next_id == TekkenTokenizer::ID_EOS) break;
                if (gen_cnt >= max_new) break;
                if (opts.load_mtp) {
                    const int fed_tok = next_id;
                    std::vector<int> step_toks;
                    bool ok_step = (temp <= 0.0f)
                        ? eng.step_mtp_greedy(fed_tok, opts.mtp_depth, step_toks, err)
                        : eng.step_mtp_sample(fed_tok, opts.mtp_depth, samp, step_toks, err);
                    if (!ok_step) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        had_err = true;
                        break;
                    }
                    committed_ids.push_back(fed_tok);
                    bool stop = false;
                    for (size_t si = 0; si < step_toks.size(); ++si) {
                        int tid = step_toks[si];
                        if (si + 1 < step_toks.size()) {
                            committed_ids.push_back(tid);
                            emit_tok(tid);
                            gen_cnt++;
                            if (tid == TekkenTokenizer::ID_EOS || gen_cnt >= max_new) { stop = true; break; }
                        } else {
                            next_id = tid;
                        }
                    }
                    if (stop) break;
                } else {
                    const int fed_tok = next_id;
                    if (!eng.forward_tokens(&fed_tok, 1, temp > 0.0f,
                                            temp > 0.0f ? &logits : nullptr, &next_id, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        had_err = true;
                        break;
                    }
                    committed_ids.push_back(fed_tok);
                    if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
                }
            }
            if (!had_err) {
                // Save turn-end checkpoint (handles verbatim multi-turn history without [THINK] stripping).
                if (pcache.enabled() && (int)committed_ids.size() == eng.cur_pos() &&
                    (int)committed_ids.size() >= (int)ids.size() + 8 &&
                    (int)committed_ids.size() >= pcache.min_tokens() &&
                    !pcache.has_exact(committed_ids, (int)committed_ids.size())) {
                    NcStateCheckpoint turn_cp;
                    std::string cp_err;
                    if (eng.save_checkpoint(committed_ids, turn_cp, cp_err)) {
                        pcache.insert(std::move(turn_cp), /*pinned=*/false);
                    }
                }
                auto tg1 = std::chrono::steady_clock::now();
                double tg_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
                std::printf("DONE %d %.2f\n", gen_cnt, tg_ms);
                std::fflush(stdout);
            }
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    NcEngineOpts opts;
    std::string chat_msg, system_msg, prompt_txt, ids_csv;
    std::string eval_ppl_file, eval_logits_out;
    std::string reasoning_effort = "low";
    std::string pp_csv = "512,2048";
    int gen_n = 128;
    int bench_tg = 128;
    int bench_repeats = 1;
    int num_gpus_flag = -1;
    float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    bool do_info = false, do_bench = false, do_serve = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        auto toggle=[&](auto& field){
            auto v=nx();
            if(v!="0" && v!="1"){ std::fprintf(stderr,"%s expects 0 or 1\n",a.c_str()); std::exit(1); }
            field=v=="1";
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version") { std::printf("strata-nemochonk %s\n", NEMOCHONK_VERSION); return 0; }
        else if (a == "--info") do_info = true;
        else if (a == "--dense-quant") opts.dense_quant = nx();
        else if (a == "--split-fast") opts.split_fast = true;
        else if (a == "--split-early-cpu") opts.split_early_cpu = true;
        else if (a == "--split-pipe") opts.split_pipe = true;
        else if (a == "--stage-min") opts.stage_min = std::stoi(nx());
        else if (a == "--stage-batch") opts.stage_batch = std::stoi(nx());
        else if (a == "--stage-warm") opts.stage_warm = std::stoi(nx());
        else if (a == "--cache-warm") opts.cache_warm = std::stoi(nx());
        else if (a == "--cache-budget") opts.cache_budget = std::stoi(nx());
        else if (a == "--freeze-cache") opts.freeze_cache = true;
        else if (a == "--cpu-q8") opts.cpu_q8 = true;
        else if (a == "--expert-profile") opts.expert_profile = nx();
        else if (a == "--route-trace") opts.route_trace = nx();
        else if (a == "--fixed-slots") opts.fixed_slots = std::stoi(nx());
        else if (a == "--last-slots") opts.last_slots = std::stoi(nx());
        else if (a == "--draft-slots") opts.draft_slots = std::stoi(nx());
        else if (a == "--mtp-floor") opts.mtp_floor = std::stof(nx());
        else if (a == "--reclaim-prefill") opts.reclaim_prefill = true;
        else if (a == "--route-packet") opts.route_packet = true;
        else if (a == "--split-segments") opts.split_segments = true;
        else if (a == "--split-profile") opts.split_profile = true;
        else if (a == "--stable") opts.stable = true;
        else if (a == "--placement") opts.placement = nx();
        else if (a == "--tp-wire") opts.tp_wire = nx();
        else if (a == "--tp-mx-q8") toggle(opts.tp_mx_q8);
        else if (a == "--tp-wy") toggle(opts.tp_wy);
        else if (a == "--tp-pack") toggle(opts.tp_pack);
        else if (a == "--tp-pack-relu") toggle(opts.tp_pack_relu);
        else if (a == "--tp-parallel") toggle(opts.tp_parallel);
        else if (a == "--tp-wide-verify") toggle(opts.tp_wide_verify);
        else if (a == "--tp-local") toggle(opts.tp_local);
        else if (a == "--tp-wide") toggle(opts.tp_wide);
        else if (a == "--tp-rsag") toggle(opts.tp_rsag);
        else if (a == "--tp-pp-bf16") toggle(opts.tp_pp_bf16);
        else if (a == "--tp-replicate-shared") toggle(opts.tp_replicate_shared);
        else if (a == "--tp-stripes") opts.tp_stripes = std::stoi(nx());
        else if (a == "--graphs") opts.graphs = opts.stable = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--model") opts.model_dir = nx();
        else if (a == "--chat") chat_msg = nx();
        else if (a == "--system") system_msg = nx();
        else if (a == "--reasoning") reasoning_effort = nx();
        else if (a == "--prompt") prompt_txt = nx();
        else if (a == "--ids") ids_csv = nx();
        else if (a == "--gen") gen_n = std::atoi(nx().c_str());
        else if (a == "--gpus") num_gpus_flag = std::atoi(nx().c_str());
        else if (a == "--gpu-ids") opts.gpu_ids = parse_csv_ints(nx());
        else if (a == "--peer-device") opts.peer_device = std::atoi(nx().c_str());
        else if (a == "--peer-direct") opts.peer_direct_signal = std::atoi(nx().c_str());
        else if (a == "--split") opts.split_block = std::atoi(nx().c_str());
        else if (a == "--ctx") opts.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk") opts.max_chunk = std::atoi(nx().c_str());
        else if (a == "--vram-experts-gb") opts.vram_experts_cap_gib = std::atof(nx().c_str());
        else if (a == "--vram-reserve-gb") opts.vram_reserve_gib = std::atof(nx().c_str());
        else if (a == "--promote") opts.promote_thresh = std::atoi(nx().c_str());
        else if (a == "--overlap") opts.shortcut_overlap = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx().c_str());
        else if (a == "--temp") temp = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-p") top_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--min-p") min_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-k") top_k = std::atoi(nx().c_str());
        else if (a == "--seed") seed = std::stoull(nx().c_str());
        else if (a == "--mtp") opts.load_mtp = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-depth" || a == "--mtp-drafts") opts.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--draft-vocab") opts.draft_vocab = std::atoi(nx().c_str());
        else if (a == "--suffix-draft") opts.suffix_draft = (std::atoi(nx().c_str()) != 0);
        else if (a == "--suffix-min-match") opts.suffix_min_match = std::atoi(nx().c_str());
        else if (a == "--async-route") opts.async_route = (std::atoi(nx().c_str()) != 0);
        else if (a == "--specter") opts.specter_depth = (std::atoi(nx().c_str()) != 0);
        else if (a == "--fuse-ops") opts.fuse_ops = (std::atoi(nx().c_str()) != 0);
        else if (a == "--apto-steal") opts.apto_steal = (std::atoi(nx().c_str()) != 0);
        else if (a == "--apto-min-cold") opts.apto_min_cold = std::atoi(nx().c_str());
        else if (a == "--kv-quant") opts.kv_quant = nx();
        else if (a == "--quest-pages") opts.quest_pages = (std::atoi(nx().c_str()) != 0);
        else if (a == "--expert-quant") opts.expert_quant = nx();
        else if (a == "--qtip-sidecar") opts.qtip_sidecar = nx();
        else if (a == "--trunk-override") opts.trunk_override = nx();
        else if (a == "--prefix-cache-slots") opts.prefix_cache_slots = std::atoi(nx().c_str());
        else if (a == "--prefix-cache-max-mb") opts.prefix_cache_max_mb = std::atoi(nx().c_str());
        else if (a == "--eval-ppl") eval_ppl_file = nx();
        else if (a == "--eval-logits-out") eval_logits_out = nx();
        else if (a == "--dump-taps") opts.dump_taps_dir = nx();
        else if (a == "--cvec") opts.cvec_file = nx();
        else if (a == "--cvec-scale") {
            auto value = nx();
            char* end = nullptr;
            opts.cvec_scale = std::strtof(value.c_str(), &end);
            if (end == value.c_str() || *end || !std::isfinite(opts.cvec_scale)) {
                std::fprintf(stderr, "--cvec-scale expects a finite number\n");
                return 2;
            }
        }
        else if (a == "--cvec-layers") {
            auto index = [](const std::string& v, int& out) {
                auto end = v.data() + v.size();
                auto r = std::from_chars(v.data(), end, out);
                return r.ec == std::errc{} && r.ptr == end && out >= 0;
            };
            if (!index(nx(), opts.cvec_first) || !index(nx(), opts.cvec_last) ||
                opts.cvec_first > opts.cvec_last) {
                std::fprintf(stderr, "--cvec-layers expects 0 <= A <= B\n");
                return 2;
            }
        }
        else if (a == "--pp") pp_csv = nx();
        else if (a == "--tg") bench_tg = std::atoi(nx().c_str());
        else if (a == "--repeats") bench_repeats = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 2; }
    }

    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model DIR is required\n");
        print_usage();
        return 2;
    }
    if (do_info) return run_info(opts.model_dir);

    if (num_gpus_flag > 0) {
        opts.gpu_ids.clear();
        for (int g = 0; g < num_gpus_flag; ++g) opts.gpu_ids.push_back(g);
    }

    // Load tokenizer when needed
    TekkenTokenizer tok;
    std::string err;
    if (do_serve || do_bench || !chat_msg.empty() || !prompt_txt.empty() || gen_n > 0) {
        auto tt0 = std::chrono::steady_clock::now();
        if (GgufDir::is_gguf_path(opts.model_dir)) {
            GgufDir gd;
            if (!gd.open(opts.model_dir, err) || !tok.load_from_gguf(gd.tok_tokens, gd.tok_types, err)) {
                std::fprintf(stderr, "ERROR loading GGUF tokenizer: %s\n", err.c_str());
                return 1;
            }
        } else {
            if (!tok.load(opts.model_dir + "/tekken.json", err)) {
                std::fprintf(stderr, "ERROR loading tekken.json: %s\n", err.c_str());
                return 1;
            }
        }
        double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        std::fprintf(stderr, "[nc] Tekken v15 tokenizer loaded (%d vocab) in %.2fs\n", tok.vocab_size, ts);
    }

    NcEngine eng;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "ERROR loading engine: %s\n", err.c_str());
        return 1;
    }

    if (do_serve) return run_serve(eng, tok, opts);

    if (do_bench) {
        auto pp_lens = parse_csv_ints(pp_csv);
        std::printf("\n| Mode | GPUs | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit%% | Promotes |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        // Build deterministic realistic English+code token sequence so MoE routing & MTP acceptance match real workloads
                std::string seed_text =
            "A hybrid Mixture-of-Experts language model combines linear-time Gated Delta Product recurrence layers "
            "with periodic DeepSeek Sparse Attention layers and latent routed experts quantized in OCP MXFP4. "
            "During inference on multi-GPU workstations, hot experts stay pinned in GPU VRAM while cold experts "
            "execute on multi-threaded AVX2 CPU cores overlapped with the mixer block. "
            "def fibonacci(n: int) -> int:\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n\n";
        std::vector<int> unit = tok.encode_plain(seed_text);
        if (unit.empty()) unit = {1500, 1600, 1700, 1800};
        std::vector<int> tail = tok.encode_plain(
            "Summarize the architecture and write a concise Python implementation of binary search.");
        auto make_prompt = [&](int pp_n) {
            std::vector<int> pr;
            pr.reserve((size_t)pp_n + 64);
            pr.push_back(TekkenTokenizer::ID_BOS);
            pr.push_back(TekkenTokenizer::ID_INST);
            while ((int)pr.size() + (int)tail.size() + 1 < pp_n) {
                pr.insert(pr.end(), unit.begin(), unit.end());
            }
            pr.resize((size_t)std::max(2, pp_n - (int)tail.size() - 1));
            pr.insert(pr.end(), tail.begin(), tail.end());
            pr.push_back(TekkenTokenizer::ID_INST_END);
            if ((int)pr.size() > pp_n) pr.resize((size_t)pp_n);
            return pr;
        };

        for (int pp_n : pp_lens) {
            if (pp_n + bench_tg > opts.max_ctx) {
                std::fprintf(stderr, "[bench] skipping pp=%d + tg=%d > ctx=%d\n", pp_n, bench_tg, opts.max_ctx);
                continue;
            }
            auto cur_prompt = make_prompt(pp_n);
            for (int rep = 0; rep < bench_repeats; ++rep) {
                eng.reset_state();
                eng.reset_stats();
                int next_id = 0;
                auto t0 = std::chrono::steady_clock::now();
                if (!eng.forward_tokens(cur_prompt.data(), pp_n, false, nullptr, &next_id, err)) {
                    std::fprintf(stderr, "BENCH ERROR (pp): %s\n", err.c_str());
                    return 1;
                }
                auto t1 = std::chrono::steady_clock::now();
                double pp_s = std::chrono::duration<double>(t1 - t0).count();
                double pp_tps = (double)pp_n / pp_s;

                eng.reset_stats();
                auto tg0 = std::chrono::steady_clock::now();
                int generated = 0;
                while (generated < bench_tg) {
                    if (next_id == TekkenTokenizer::ID_EOS) next_id = 1500 + (generated % 5000);
                    if (opts.load_mtp) {
                        std::vector<int> step_toks;
                        if (!eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)) {
                            std::fprintf(stderr, "BENCH ERROR (mtp): %s\n", err.c_str());
                            return 1;
                        }
                        generated += (int)step_toks.size();
                        next_id = step_toks.back();
                    } else {
                        if (!eng.forward_tokens(&next_id, 1, false, nullptr, &next_id, err)) {
                            std::fprintf(stderr, "BENCH ERROR (tg): %s\n", err.c_str());
                            return 1;
                        }
                        generated++;
                    }
                }
                auto tg1 = std::chrono::steady_clock::now();
                double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
                double tg_tps = (double)generated / tg_s;

                const auto& st = eng.stats();
                double hit_pct = st.total_expert_lookups > 0
                    ? (100.0 * (double)st.vram_expert_hits / (double)st.total_expert_lookups) : 0.0;
                std::printf("| %s | %d | %d | %d | %.2f | %.2f | %.1f%% | %llu |\n",
                            opts.load_mtp ? "MTP" : "Base",
                            eng.placement().num_gpus, pp_n, generated, pp_tps, tg_tps, hit_pct,
                            (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
        if (st.suffix_steps > 0) {
            std::fprintf(stderr, " | Suffix: steps=%llu acc=%llu/%llu (%.1f%%)",
                         (unsigned long long)st.suffix_steps,
                         (unsigned long long)st.suffix_accepted, (unsigned long long)st.suffix_drafted,
                         100.0 * (double)st.suffix_accepted / std::max<double>(1.0, (double)st.suffix_drafted));
        }
        if (st.apto_steals > 0) {
            std::fprintf(stderr, " | Apto: layers=%llu gpu_exp=%llu",
                         (unsigned long long)st.apto_steals, (unsigned long long)st.apto_experts_gpu);
        }
        std::fprintf(stderr, "\n");
    }
    if (opts.split_profile && st.mtp_steps > 0) {
        std::fprintf(stderr,
            "[profile] steps=%llu draft=%.1fms verify=%.1fms hot=%.1fms wait=%.1fms draft_wait=%.1fms widths=[%llu,%llu,%llu,%llu] 4w=%llu(%.1fms hot=%.1fms miss=%llu grp=%llu)\n",
            (unsigned long long)st.mtp_steps, st.draft_ms, st.verify_ms, st.hot_ms, st.wait_ms, st.draft_wait_ms,
            (unsigned long long)st.widths[0], (unsigned long long)st.widths[1],
            (unsigned long long)st.widths[2], (unsigned long long)st.widths[3],
            (unsigned long long)st.four_windows, st.four_verify_ms, st.four_hot_ms,
            (unsigned long long)st.four_misses, (unsigned long long)st.four_groups);
    }
                std::fflush(stdout);
            }
        }
        return 0;
    }

    if (!eval_ppl_file.empty()) {
        std::ifstream ifs(eval_ppl_file, std::ios::binary);
        if (!ifs) { std::fprintf(stderr, "ERROR: cannot open %s\n", eval_ppl_file.c_str()); return 1; }
        std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        std::vector<int> ids;
        ids.push_back(TekkenTokenizer::ID_BOS);
        auto enc = tok.encode_plain(text);
        ids.insert(ids.end(), enc.begin(), enc.end());
        const int N = (int)ids.size();
        if (N < 4) { std::fprintf(stderr, "ERROR: eval text too short (%d toks)\n", N); return 1; }
        std::ofstream lout;
        if (!eval_logits_out.empty()) {
            lout.open(eval_logits_out, std::ios::binary);
            int32_t hdr[2] = {N - 1, 512};
            lout.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        }
        double nll_sum = 0.0;
        int n_eval = 0, top1_hits = 0;
        std::vector<float> logits;
        int pred = 0;
        std::vector<std::pair<float, int>> topk;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N - 1; ++i) {
            if (!eng.forward_tokens(&ids[i], 1, true, &logits, &pred, err)) {
                std::fprintf(stderr, "ERROR in eval_ppl at pos %d: %s\n", i, err.c_str());
                return 1;
            }
            const int V = (int)logits.size();
            float max_l = logits[0];
            for (int v = 1; v < V; ++v) if (logits[(size_t)v] > max_l) max_l = logits[(size_t)v];
            double sum_exp = 0.0;
            for (int v = 0; v < V; ++v) sum_exp += std::exp((double)(logits[(size_t)v] - max_l));
            double lse = (double)max_l + std::log(sum_exp);
            int tgt = ids[i + 1];
            double lp = (double)logits[(size_t)tgt] - lse;
            nll_sum += -lp;
            ++n_eval;
            if (pred == tgt) ++top1_hits;
            if (lout.is_open()) {
                topk.resize((size_t)V);
                for (int v = 0; v < V; ++v) topk[(size_t)v] = {logits[(size_t)v], v};
                std::partial_sort(topk.begin(), topk.begin() + 512, topk.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                for (int k = 0; k < 512; ++k) {
                    int32_t id_k = topk[(size_t)k].second;
                    float lp_k = static_cast<float>((double)topk[(size_t)k].first - lse);
                    lout.write(reinterpret_cast<const char*>(&id_k), 4);
                    lout.write(reinterpret_cast<const char*>(&lp_k), 4);
                }
            }
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double mean_nll = nll_sum / n_eval;
        double ppl = std::exp(mean_nll);
        std::printf("[eval-ppl] tokens=%d nll=%.6f ppl=%.4f top1=%.2f%% time=%.2fs (%.2f tok/s)\n",
                    n_eval, mean_nll, ppl, 100.0 * top1_hits / n_eval, dt, n_eval / dt);
        return 0;
    }

    // Build prompt token IDs
    std::vector<int> prompt_ids;
    if (!ids_csv.empty()) {
        prompt_ids = parse_csv_ints(ids_csv);
    } else if (!chat_msg.empty()) {
        prompt_ids = tok.encode_chat_v15(chat_msg, system_msg, reasoning_effort);
    } else if (!prompt_txt.empty()) {
        prompt_ids.push_back(TekkenTokenizer::ID_BOS);
        auto e = tok.encode_plain(prompt_txt);
        prompt_ids.insert(prompt_ids.end(), e.begin(), e.end());
    } else {
        std::fprintf(stderr, "ERROR: provide --chat, --prompt, --ids, --bench, or --serve\n");
        return 2;
    }

    std::fprintf(stderr, "[nc] Prompt tokens (%zu):", prompt_ids.size());
    for (size_t i = 0; i < std::min<size_t>(24, prompt_ids.size()); ++i) std::fprintf(stderr, " %d", prompt_ids[i]);
    if (prompt_ids.size() > 24) std::fprintf(stderr, " ...");
    std::fprintf(stderr, "\n");

    std::mt19937_64 rng(seed);
    std::vector<float> logits;
    int next_id = 0;
    bool need_logits = (temp > 0.0f) || !opts.dump_taps_dir.empty();

    auto t_pp0 = std::chrono::steady_clock::now();
    if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), need_logits,
                            need_logits ? &logits : nullptr, &next_id, err)) {
        std::fprintf(stderr, "ERROR in prefill: %s\n", err.c_str());
        return 1;
    }
    auto t_pp1 = std::chrono::steady_clock::now();
    double pp_s = std::chrono::duration<double>(t_pp1 - t_pp0).count();

    if (!opts.dump_taps_dir.empty() && !logits.empty()) {
        std::vector<std::pair<float, int>> top;
        top.reserve(logits.size());
        for (int i = 0; i < (int)logits.size(); ++i) top.push_back({logits[(size_t)i], i});
        std::partial_sort(top.begin(), top.begin() + 32, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::ofstream ofs(opts.dump_taps_dir + "/logits_top32.txt");
        for (int i = 0; i < 32; ++i) {
            ofs << i << "\t" << top[(size_t)i].second << "\t" << top[(size_t)i].first
                << "\t" << tok.decode_token(top[(size_t)i].second, true) << "\n";
        }
        std::ofstream lbin(opts.dump_taps_dir + "/last_logits.bin", std::ios::binary);
        lbin.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
        std::fprintf(stderr, "[nc] Dumped parity taps + top-32 logits to %s\n", opts.dump_taps_dir.c_str());
    }

    if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);

    eng.reset_stats();
    auto t_tg0 = std::chrono::steady_clock::now();
    int gen_cnt = 0;
    std::vector<int> gen_ids;
    NcSampleOpts chat_samp{temp, top_p, min_p, top_k, seed ^ 0xA5A5A5A5A5A5A5A5ULL};
    while (gen_cnt < gen_n) {
        gen_ids.push_back(next_id);
        std::string piece = tok.decode_token(next_id, false);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        gen_cnt++;
        if (next_id == TekkenTokenizer::ID_EOS) break;
        if (gen_cnt >= gen_n) break;

        if (opts.load_mtp) {
            std::vector<int> step_toks;
            bool ok_step = (temp <= 0.0f)
                ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)
                : eng.step_mtp_sample(next_id, opts.mtp_depth, chat_samp, step_toks, err);
            if (!ok_step) {
                std::fprintf(stderr, "\nERROR in MTP decode: %s\n", err.c_str());
                return 1;
            }
            for (size_t si = 0; si + 1 < step_toks.size() && gen_cnt < gen_n; ++si) {
                int tid = step_toks[si];
                gen_ids.push_back(tid);
                std::string sp = tok.decode_token(tid, false);
                std::fwrite(sp.data(), 1, sp.size(), stdout);
                std::fflush(stdout);
                gen_cnt++;
                if (tid == TekkenTokenizer::ID_EOS) { next_id = tid; break; }
            }
            if (next_id == TekkenTokenizer::ID_EOS || gen_cnt >= gen_n) break;
            next_id = step_toks.back();
        } else {
            if (!eng.forward_tokens(&next_id, 1, temp > 0.0f,
                                    temp > 0.0f ? &logits : nullptr, &next_id, err)) {
                std::fprintf(stderr, "\nERROR in decode: %s\n", err.c_str());
                return 1;
            }
            if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
        }
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();

    const auto& st = eng.stats();
    double hit_pct = st.total_expert_lookups > 0
        ? (100.0 * (double)st.vram_expert_hits / (double)st.total_expert_lookups) : 0.0;
    std::fprintf(stderr, "\n[nc] pp: %zu tok in %.3fs (%.2f tok/s) | tg: %d tok in %.3fs (%.2f tok/s) | VRAM expert hits: %.1f%% (%llu/%llu, promos=%llu)\n",
                 prompt_ids.size(), pp_s, (double)prompt_ids.size() / std::max(pp_s, 1e-9),
                 gen_cnt, tg_s, (double)std::max(0, gen_cnt - 1) / std::max(tg_s, 1e-9),
                 hit_pct, (unsigned long long)st.vram_expert_hits,
                 (unsigned long long)st.total_expert_lookups,
                 (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
        if (st.suffix_steps > 0) {
            std::fprintf(stderr, " | Suffix: steps=%llu acc=%llu/%llu (%.1f%%)",
                         (unsigned long long)st.suffix_steps,
                         (unsigned long long)st.suffix_accepted, (unsigned long long)st.suffix_drafted,
                         100.0 * (double)st.suffix_accepted / std::max<double>(1.0, (double)st.suffix_drafted));
        }
        if (st.apto_steals > 0) {
            std::fprintf(stderr, " | Apto: layers=%llu gpu_exp=%llu",
                         (unsigned long long)st.apto_steals, (unsigned long long)st.apto_experts_gpu);
        }
        std::fprintf(stderr, "\n");
    }
    if (opts.split_profile && st.mtp_steps > 0) {
        std::fprintf(stderr,
            "[profile] steps=%llu draft=%.1fms verify=%.1fms hot=%.1fms wait=%.1fms draft_wait=%.1fms widths=[%llu,%llu,%llu,%llu] 4w=%llu(%.1fms hot=%.1fms miss=%llu grp=%llu)\n",
            (unsigned long long)st.mtp_steps, st.draft_ms, st.verify_ms, st.hot_ms, st.wait_ms, st.draft_wait_ms,
            (unsigned long long)st.widths[0], (unsigned long long)st.widths[1],
            (unsigned long long)st.widths[2], (unsigned long long)st.widths[3],
            (unsigned long long)st.four_windows, st.four_verify_ms, st.four_hot_ms,
            (unsigned long long)st.four_misses, (unsigned long long)st.four_groups);
    }
    return 0;
}
