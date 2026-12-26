// engine/src/nemochonk/nc_config.hpp - NemoChonk (Mistral Large 5 Nano) configuration and 72-sublayer -> 40-block spec.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::nemochonk {

enum class MixerKind : uint8_t {
    GDP = 0,       // Gated Delta Product linear attention (M)
    DSA_MQA = 1,   // Full/Sparse MQA NoPE attention with DSA lightning indexer (*)
};

enum class FfnKind : uint8_t {
    NONE = 0,      // Mixer-only block
    DENSE = 1,     // Clamped squared-ReLU dense FFN (-)
    MOE = 2,       // Shortcut Latent MXFP4 MoE + Shared Expert (E)
};

struct BlockSpec {
    int block_idx = 0;       // 0..39
    int mixer_sublayer = 0;  // sublayer index in consolidated checkpoint: layers.{mixer_sublayer}.*
    int ffn_sublayer = -1;   // for DENSE: layers.{ffn_sublayer}.*; for MOE: stored under layers.{mixer_sublayer}.*
    MixerKind mixer = MixerKind::GDP;
    FfnKind ffn = FfnKind::NONE;
    bool has_dsa_indexer = false;
    int gdp_idx = -1;        // 0..31 index into GDP recurrent/conv state pool
    int dsa_idx = -1;        // 0..7  index into DSA KV & indexer-K cache pool
    int moe_idx = -1;        // 0..27 index into MoE expert table
};

struct NcConfig {
    // Core dimensions
    int dim = 3072;
    int n_sublayers = 72;
    int hidden_dim = 12288;
    int vocab_size = 262144;
    int max_position_embeddings = 1048576;
    float norm_eps = 1e-5f;
    bool tied_embeddings = false;
    bool unemb_logits_in_fp32 = true;

    // Full Attention + DSA
    int n_heads = 16;
    int n_kv_heads = 1;
    int head_dim = 256;
    int dsa_topk = 2048;
    int dsa_n_heads = 4;
    int dsa_head_dim = 128;
    float dsa_norm_eps = 1e-6f;
    std::string dsa_sharing;

    // GDP linear attention
    int gdp_n_qk_heads = 24;
    int gdp_n_v_heads = 24;
    int gdp_qk_head_dim = 128;
    int gdp_v_head_dim = 64;
    int gdp_conv_kernel = 4;
    int gdp_num_householder = 3;
    bool has_gdp_decay_lower_bound = false;
    float gdp_decay_lower_bound = -1e30f;

    // Wide residual
    int num_residuals = 3;
    float wide_max_forget = 0.1f;

    // Latent Shortcut MoE + activation
    int num_experts = 512;
    int num_experts_per_tok = 10;
    float routed_scale = 3.16f;
    int expert_hidden_dim = 4096;
    int expert_latent_dim = 768;
    int num_shared_experts = 1;
    bool shortcut_moe_pos1 = true;
    bool use_load_balancing_bias = true;
    bool router_bias_in_score_space = true; // true: sigmoid(logits)+bias, false: logits+bias
    float clamp_scale = 16.0f;

    // MTP
    bool has_mtp = true;
    int mtp_depth = 3;
    int mtp_n_layers = 1;
    bool mtp_is_moe = true;
    bool mtp_shortcut_moe = false;
    int mtp_dsa_topk = 2048;
    int mtp_dsa_n_heads = 4;
    int mtp_dsa_head_dim = 128;
    float mtp_dsa_norm_eps = 1e-6f;

    // Hybrid pattern & derived 40 blocks
    std::string hybrid_layer_pattern;
    std::vector<BlockSpec> blocks;
    int num_gdp_layers = 0;
    int num_dsa_layers = 0;
    int num_moe_layers = 0;
    int num_dense_layers = 0;

    int gdp_q_dim() const { return gdp_n_qk_heads * gdp_qk_head_dim; }
    int gdp_k_dim() const { return gdp_n_qk_heads * gdp_num_householder * gdp_qk_head_dim; }
    int gdp_v_dim() const { return gdp_n_v_heads * gdp_num_householder * gdp_v_head_dim; }
    int gdp_o_dim() const { return gdp_n_v_heads * gdp_v_head_dim; }
    int gdp_conv_dim() const { return gdp_q_dim() + gdp_k_dim() + gdp_v_dim(); }
    int num_blocks() const { return (int)blocks.size(); }
};

// Phase 2 runtime optimization configs (all CLI-toggleable, default off for bit-exact reversibility)
struct EvictConfig {
    bool adaptive_k = false;       // --evict-adaptive-k: MoE cost-aware adaptive verification length (arXiv:2605.00342)
    int  profile_steps = 32;       // --evict-profile-steps N: warmup profiling window for C(k, hit_bucket)
};

struct SpAcConfig {
    bool enabled = false;          // --moe-spac: verification-window-coupled MoE cache & dispatch control (arXiv:2603.09983)
};

struct SpHybriConfig {
    bool sp_moe = false;           // --sp-moe: 3-way Hot/DMA/CPU split & async overlap (arXiv:2510.10302)
    bool hybrimoe = false;         // --hybrimoe: token-load-descending GPU/CPU LPT scheduling (arXiv:2504.05897)
};

enum class PsrMode : uint8_t {
    Off = 0,
    Exact = 1,                     // --psr-mode exact: 100% lossless, logical/physical decoupled, <=2 in-flight H2D
    Steered = 2,                   // --psr-mode steered: opt-in A/B prefetch-steered routing
};

struct PsrConfig {
    PsrMode mode = PsrMode::Off;
    int max_inflight = 2;          // deterministic cap on concurrent H2D prefetches across all layers (<= 2)
    float steer_weight_cap = 0.04f; // steered-only: max router weight eligible for resident substitution
};

// Phase 2 Step 5: EAT (Entropy-Driven Early Stopping of Thinking / arXiv:2509.26522)
struct EatConfig {
    bool  enabled = false;         // --eat-enable
    float var_thresh = 0.05f;      // --eat-var-thresh: stop thinking when EMA variance of H_t < thresh
    int   min_think_tokens = 128;  // --eat-min-think-tokens: minimum thinking tokens before probing
    float ema_alpha = 0.50f;       // EMA smoothing factor for H_t mean & variance
};

// Phase 2B Step 6: CECAR (Cache-Conditional Pruning + ML Eviction / arXiv:2611.20119)
struct CecarConfig {
    bool  evict_ml = false;        // --cecar-evict: lossless ML-feature eviction (recency + layer + gate weight + prior)
    float prune_thresh = 0.0f;     // --cecar-prune-thresh: opt-in skip uncached cold experts with wt < thresh (0.0 = off)
};

// Phase 2B Step 7: MTI (Sparse Entropy-Triggered CFG / arXiv:2510.13940)
struct MtiConfig {
    bool  enabled = false;         // --mti-enable
    float entropy_thresh = 1.50f;  // --mti-entropy-thresh: fire weak-condition CFG only when H_t > thresh
    float gamma = 1.35f;           // --mti-gamma: CFG scale weak + gamma*(cond - weak)
    float max_fire_rate = 0.08f;   // --mti-max-fire-rate: hard throttle <= 8% tokens (speed drop <= 3%)
};

struct MtiThrottle {
    MtiConfig cfg{};
    int total_tokens = 0;
    int fired_tokens = 0;

    void reset(const MtiConfig& c) {
        cfg = c;
        total_tokens = 0;
        fired_tokens = 0;
    }

    inline bool should_fire(float entropy_nats) noexcept {
        ++total_tokens;
        if (!cfg.enabled || entropy_nats <= cfg.entropy_thresh) return false;
        // Strictly enforce fire_rate <= max_fire_rate (with min window 12 so token 1 doesn't violate cap)
        const double max_allowed = (double)cfg.max_fire_rate * (double)std::max(12, total_tokens);
        if ((double)(fired_tokens + 1) > max_allowed + 1e-9) return false;
        ++fired_tokens;
        return true;
    }

    inline float fire_rate() const noexcept {
        return total_tokens > 0 ? ((float)fired_tokens / (float)total_tokens) : 0.0f;
    }

    static inline void blend_cfg_logits(const float* cond, const float* weak, int V, float gamma, float* out) noexcept {
        for (int i = 0; i < V; ++i) {
            out[i] = weak[i] + gamma * (cond[i] - weak[i]);
        }
    }
};

// Phase 2B Step 7: LoopBench Internal-State CUSUM Guard (arXiv:2601.05693)
struct CusumConfig {
    bool  internal_guard = false;  // --cusum-internal-guard: hidden cos-sim surge + entropy collapse -> [/THINK]
    float thresh = 6.0f;           // --cusum-thresh: CUSUM alarm threshold S_t >= thresh (raised from 4.0 to avoid cutting normal agent debugging)
    float cos_mu0 = 0.86f;         // baseline high-similarity knee (catches period 1..8 thinking loops)
    float ent_mu0 = 0.45f;         // entropy collapse knee (nats)
    float drift_k = 0.12f;         // slack / drift allowance per step
    int   min_think_tokens = 256;  // minimum think tokens before guard can trip (avoid premature cut during short tool-retry analysis)
};

// Phase 3 Step 8: LongCat Sparse Attention (arXiv:2608.01662) + IndexServe K_index (arXiv:2611.41127)
struct LsaIndexConfig {
    bool        lsa_enable = false;          // --lsa-enable: Sink + 2-stage coarse/fine distant + SWA
    int         sink_tokens = 128;           // --lsa-sink-tokens: pinned head sink tokens
    int         swa_tokens = 512;            // --lsa-swa-tokens: pinned recent SWA tokens
    int         cli_depth = 1;               // --lsa-cli-depth: Cross-Layer Indexing group size (1=off default, 2=share on MTP verify)
    std::string idx_k_quant = "bf16";        // --idx-k-quant: bf16 | int8
    bool        idx_k_host_offload = false;  // --idx-k-host-offload: page-level Host-RAM backing for idx_k
    int         idx_k_vram_pages = 0;        // --idx-k-vram-pages: optional VRAM hot-page budget when host-offloaded
    double      min_experts_vram_gib = 0.0;  // --min-experts-vram-gib: hard floor protecting Experts VRAM (e.g. 7.46)

    inline bool idx_k_int8() const noexcept {
        return idx_k_quant == "int8" || idx_k_quant == "q8" || idx_k_quant == "fp8";
    }
};

struct InternalCusumGuard {
    static constexpr int RING = 8;
    CusumConfig cfg{};
    std::vector<float> ring_h[RING];
    int ring_pos = 0;
    int ring_filled = 0;
    std::vector<float> ema_h;
    float s_stat = 0.0f;
    float last_cos = 0.0f;
    float last_ent = 0.0f;
    int   steps = 0;
    bool  triggered = false;

    void reset(const CusumConfig& c) {
        cfg = c;
        for (int i = 0; i < RING; ++i) ring_h[i].clear();
        ring_pos = 0;
        ring_filled = 0;
        ema_h.clear();
        s_stat = 0.0f;
        last_cos = 0.0f;
        last_ent = 0.0f;
        steps = 0;
        triggered = false;
    }

    static inline float cosine_sim(const float* a, const float* b, size_t n) noexcept {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            dot += (double)a[i] * (double)b[i];
            na += (double)a[i] * (double)a[i];
            nb += (double)b[i] * (double)b[i];
        }
        const double denom = std::sqrt(na * nb);
        return (denom > 1e-12) ? (float)(dot / denom) : 0.0f;
    }

    // Feed normalized hidden state h_t and next-token entropy H_t; returns true iff CUSUM alarm trips.
    inline bool observe(const float* h_t, size_t dim, float ent_t, int think_toks) {
        last_ent = ent_t;
        ++steps;
        if (ring_filled == 0 || ema_h.size() != dim) {
            ring_h[0].assign(h_t, h_t + dim);
            ring_pos = 1;
            ring_filled = 1;
            ema_h.assign(h_t, h_t + dim);
            last_cos = 0.0f;
            return false;
        }
        float max_c = cosine_sim(h_t, ema_h.data(), dim);
        for (int i = 0; i < ring_filled; ++i) {
            if (ring_h[i].size() == dim) {
                max_c = std::max(max_c, cosine_sim(h_t, ring_h[i].data(), dim));
            }
        }
        last_cos = max_c;

        ring_h[ring_pos].assign(h_t, h_t + dim);
        ring_pos = (ring_pos + 1) % RING;
        if (ring_filled < RING) ++ring_filled;
        for (size_t i = 0; i < dim; ++i) {
            ema_h[i] = 0.85f * ema_h[i] + 0.15f * h_t[i];
        }

        // CUSUM increment: hidden state cosine surge (lag 1..8 or EMA) + entropy drop lock-in signal
        const float cos_exc = std::max(0.0f, last_cos - cfg.cos_mu0) * 12.0f;
        const float ent_exc = std::max(0.0f, cfg.ent_mu0 - ent_t) * 2.5f;
        const float z = (cos_exc > 0.0f ? (cos_exc + ent_exc) : 0.0f) - cfg.drift_k;
        s_stat = std::max(0.0f, s_stat + z);

        if (think_toks >= cfg.min_think_tokens && s_stat >= cfg.thresh) {
            triggered = true;
            return true;
        }
        return false;
    }
};

struct EatMonitor {
    EatConfig cfg{};
    int   probes = 0;
    float ema_mean = 0.0f;
    float ema_var = 1.0f;
    float last_h = 0.0f;
    bool  triggered = false;

    void reset(const EatConfig& c) {
        cfg = c;
        probes = 0;
        ema_mean = 0.0f;
        ema_var = 1.0f;
        last_h = 0.0f;
        triggered = false;
    }

    // Numerically stable 1-token Shannon entropy H = -sum_v p(v) * ln(p(v)) in nats
    static inline float shannon_entropy_f32(const float* logits, int V) noexcept {
        if (!logits || V <= 1) return 0.0f;
        float max_l = logits[0];
        for (int i = 1; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];
        double sum_exp = 0.0;
        double sum_x_exp = 0.0;
        for (int i = 0; i < V; ++i) {
            const double d = (double)(logits[i] - max_l);
            if (d < -30.0) continue; // exp(-30) < 1e-13 contributes negligible entropy
            const double e = std::exp(d);
            sum_exp += e;
            sum_x_exp += d * e;
        }
        if (sum_exp <= 0.0) return 0.0f;
        const double h = std::log(sum_exp) - (sum_x_exp / sum_exp);
        return (float)std::max(0.0, h);
    }

    // Feed a new virtual-</think> entropy probe H_t; returns true iff EAT triggers </think> injection.
    inline bool observe(float h_t) noexcept {
        last_h = h_t;
        ++probes;
        if (probes == 1) {
            ema_mean = h_t;
            ema_var = 1.0f;
            return false;
        }
        const float a = std::clamp(cfg.ema_alpha, 0.05f, 0.95f);
        const float diff = h_t - ema_mean;
        ema_mean += a * diff;
        if (probes == 2) {
            ema_var = diff * diff;
        } else {
            ema_var = (1.0f - a) * (ema_var + a * diff * diff);
        }
        if (probes >= 2 && ema_var < cfg.var_thresh) {
            triggered = true;
            return true;
        }
        return false;
    }
};

namespace detail {

inline bool read_file_text(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

// Tiny scoped JSON extractor for params.json (zero external dependencies)
struct JsonCursor {
    const std::string& s;
    size_t i = 0;
    void ws() { while (i < s.size() && std::isspace((unsigned char)s[i])) ++i; }
    bool match(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    bool parse_string(std::string& out) {
        ws();
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                char c = s[++i];
                if (c == 'n') out.push_back('\n');
                else if (c == 't') out.push_back('\t');
                else if (c == 'r') out.push_back('\r');
                else out.push_back(c);
                ++i;
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i >= s.size()) return false;
        ++i;
        return true;
    }
    bool parse_number(double& out) {
        ws();
        size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        while (i < s.size() && (std::isdigit((unsigned char)s[i]) || s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '+' || s[i] == '-')) {
            if ((s[i] == '+' || s[i] == '-') && i > start && s[i - 1] != 'e' && s[i - 1] != 'E') break;
            ++i;
        }
        if (i == start) return false;
        out = std::strtod(s.substr(start, i - start).c_str(), nullptr);
        return true;
    }
    bool parse_bool(bool& out) {
        ws();
        if (s.compare(i, 4, "true") == 0) { i += 4; out = true; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; out = false; return true; }
        return false;
    }
    bool skip_value() {
        ws();
        if (i >= s.size()) return false;
        char c = s[i];
        if (c == '"') { std::string tmp; return parse_string(tmp); }
        if (c == '{' || c == '[') {
            char open = c, close = (c == '{') ? '}' : ']';
            int depth = 0;
            bool in_str = false;
            while (i < s.size()) {
                char ch = s[i++];
                if (in_str) {
                    if (ch == '\\' && i < s.size()) { ++i; continue; }
                    if (ch == '"') in_str = false;
                } else {
                    if (ch == '"') in_str = true;
                    else if (ch == open) ++depth;
                    else if (ch == close && --depth == 0) return true;
                }
            }
            return false;
        }
        if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; return true; }
        if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
        double d = 0;
        return parse_number(d);
    }
    bool extract_raw_object(std::string& out) {
        ws();
        if (i >= s.size() || s[i] != '{') return false;
        size_t start = i;
        if (!skip_value()) return false;
        out = s.substr(start, i - start);
        return true;
    }
};

template <typename Fn>
inline bool walk_object(const std::string& json_obj, Fn&& fn) {
    JsonCursor cur{json_obj, 0};
    if (!cur.match('{')) return false;
    if (cur.match('}')) return true;
    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.match(':')) return false;
        size_t before = cur.i;
        if (!fn(key, cur)) {
            cur.i = before;
            if (!cur.skip_value()) return false;
        }
        if (cur.match(',')) continue;
        return cur.match('}');
    }
}

}  // namespace detail

inline bool parse_nc_config(const std::string& params_json_path, NcConfig& cfg, std::string& err) {
    std::string text;
    if (!detail::read_file_text(params_json_path, text)) {
        err = "cannot read params.json at " + params_json_path;
        return false;
    }
    std::string dsa_obj, moe_obj, gdp_obj, resid_obj, mtp_obj;
    bool ok = detail::walk_object(text, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
        double v = 0;
        bool b = false;
        std::string sv;
        if (k == "dim" && cur.parse_number(v)) { cfg.dim = (int)v; return true; }
        if (k == "n_layers" && cur.parse_number(v)) { cfg.n_sublayers = (int)v; return true; }
        if (k == "head_dim" && cur.parse_number(v)) { cfg.head_dim = (int)v; return true; }
        if (k == "hidden_dim" && cur.parse_number(v)) { cfg.hidden_dim = (int)v; return true; }
        if (k == "n_heads" && cur.parse_number(v)) { cfg.n_heads = (int)v; return true; }
        if (k == "n_kv_heads" && cur.parse_number(v)) { cfg.n_kv_heads = (int)v; return true; }
        if (k == "norm_eps" && cur.parse_number(v)) { cfg.norm_eps = (float)v; return true; }
        if (k == "vocab_size" && cur.parse_number(v)) { cfg.vocab_size = (int)v; return true; }
        if (k == "tied_embeddings" && cur.parse_bool(b)) { cfg.tied_embeddings = b; return true; }
        if (k == "max_position_embeddings" && cur.parse_number(v)) { cfg.max_position_embeddings = (int)v; return true; }
        if (k == "hybrid_layer_pattern" && cur.parse_string(sv)) { cfg.hybrid_layer_pattern = sv; return true; }
        if (k == "squared_relu_tanh_clamp_scale" && cur.parse_number(v)) { cfg.clamp_scale = (float)v; return true; }
        if (k == "unemb_logits_in_fp32" && cur.parse_bool(b)) { cfg.unemb_logits_in_fp32 = b; return true; }
        if (k == "dsa" && cur.extract_raw_object(dsa_obj)) return true;
        if (k == "moe" && cur.extract_raw_object(moe_obj)) return true;
        if (k == "gdp" && cur.extract_raw_object(gdp_obj)) return true;
        if (k == "residual" && cur.extract_raw_object(resid_obj)) return true;
        if (k == "mtp" && cur.extract_raw_object(mtp_obj)) return true;
        return false;
    });
    if (!ok) {
        err = "failed to parse params.json";
        return false;
    }

    if (!dsa_obj.empty()) {
        detail::walk_object(dsa_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            double v = 0; std::string sv;
            if (k == "topk" && cur.parse_number(v)) { cfg.dsa_topk = (int)v; return true; }
            if (k == "n_heads" && cur.parse_number(v)) { cfg.dsa_n_heads = (int)v; return true; }
            if (k == "head_dim" && cur.parse_number(v)) { cfg.dsa_head_dim = (int)v; return true; }
            if (k == "norm_eps" && cur.parse_number(v)) { cfg.dsa_norm_eps = (float)v; return true; }
            if (k == "sharing" && cur.parse_string(sv)) { cfg.dsa_sharing = sv; return true; }
            return false;
        });
    }
    if (!moe_obj.empty()) {
        detail::walk_object(moe_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            double v = 0; bool b = false; std::string sv;
            if (k == "num_experts" && cur.parse_number(v)) { cfg.num_experts = (int)v; return true; }
            if (k == "num_experts_per_tok" && cur.parse_number(v)) { cfg.num_experts_per_tok = (int)v; return true; }
            if (k == "routed_scale" && cur.parse_number(v)) { cfg.routed_scale = (float)v; return true; }
            if (k == "expert_hidden_dim" && cur.parse_number(v)) { cfg.expert_hidden_dim = (int)v; return true; }
            if (k == "expert_latent_dim" && cur.parse_number(v)) { cfg.expert_latent_dim = (int)v; return true; }
            if (k == "num_shared_experts" && cur.parse_number(v)) { cfg.num_shared_experts = (int)v; return true; }
            if (k == "shortcut_moe_pos1" && cur.parse_bool(b)) { cfg.shortcut_moe_pos1 = b; return true; }
            if (k == "use_load_balancing_bias" && cur.parse_bool(b)) { cfg.use_load_balancing_bias = b; return true; }
            if (k == "router_bias_space" && cur.parse_string(sv)) { cfg.router_bias_in_score_space = (sv == "score"); return true; }
            return false;
        });
    }
    if (!gdp_obj.empty()) {
        std::string decay_obj;
        detail::walk_object(gdp_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            double v = 0;
            if (k == "n_qk_heads" && cur.parse_number(v)) { cfg.gdp_n_qk_heads = (int)v; return true; }
            if (k == "n_v_heads" && cur.parse_number(v)) { cfg.gdp_n_v_heads = (int)v; return true; }
            if (k == "qk_head_dim" && cur.parse_number(v)) { cfg.gdp_qk_head_dim = (int)v; return true; }
            if (k == "v_head_dim" && cur.parse_number(v)) { cfg.gdp_v_head_dim = (int)v; return true; }
            if (k == "conv_kernel_size" && cur.parse_number(v)) { cfg.gdp_conv_kernel = (int)v; return true; }
            if (k == "num_householder" && cur.parse_number(v)) { cfg.gdp_num_householder = (int)v; return true; }
            if (k == "decay" && cur.extract_raw_object(decay_obj)) return true;
            return false;
        });
        if (!decay_obj.empty()) {
            detail::walk_object(decay_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
                double v = 0;
                if (k == "lower_bound" && cur.parse_number(v)) {
                    cfg.has_gdp_decay_lower_bound = true;
                    cfg.gdp_decay_lower_bound = (float)v;
                    return true;
                }
                return false;
            });
        }
    }
    if (!resid_obj.empty()) {
        std::string wr_obj, ret_obj;
        detail::walk_object(resid_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            if (k == "wide_residual" && cur.extract_raw_object(wr_obj)) return true;
            return false;
        });
        if (!wr_obj.empty()) {
            detail::walk_object(wr_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
                double v = 0;
                if (k == "num_residuals" && cur.parse_number(v)) { cfg.num_residuals = (int)v; return true; }
                if (k == "retention" && cur.extract_raw_object(ret_obj)) return true;
                return false;
            });
        }
        if (!ret_obj.empty()) {
            detail::walk_object(ret_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
                double v = 0;
                if (k == "max_forget" && cur.parse_number(v)) { cfg.wide_max_forget = (float)v; return true; }
                return false;
            });
        }
    }
    if (!mtp_obj.empty()) {
        cfg.has_mtp = true;
        std::string mtp_dsa;
        detail::walk_object(mtp_obj, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
            double v = 0; bool b = false;
            if (k == "n_layers" && cur.parse_number(v)) { cfg.mtp_n_layers = (int)v; return true; }
            if (k == "depth" && cur.parse_number(v)) { cfg.mtp_depth = (int)v; return true; }
            if (k == "is_moe" && cur.parse_bool(b)) { cfg.mtp_is_moe = b; return true; }
            if (k == "shortcut_moe" && cur.parse_bool(b)) { cfg.mtp_shortcut_moe = b; return true; }
            if (k == "dsa" && cur.extract_raw_object(mtp_dsa)) return true;
            return false;
        });
        if (!mtp_dsa.empty()) {
            detail::walk_object(mtp_dsa, [&](const std::string& k, detail::JsonCursor& cur) -> bool {
                double v = 0;
                if (k == "topk" && cur.parse_number(v)) { cfg.mtp_dsa_topk = (int)v; return true; }
                if (k == "n_heads" && cur.parse_number(v)) { cfg.mtp_dsa_n_heads = (int)v; return true; }
                if (k == "head_dim" && cur.parse_number(v)) { cfg.mtp_dsa_head_dim = (int)v; return true; }
                if (k == "norm_eps" && cur.parse_number(v)) { cfg.mtp_dsa_norm_eps = (float)v; return true; }
                return false;
            });
        }
    }

    std::vector<std::string> share_modes;
    if (!cfg.dsa_sharing.empty()) {
        std::stringstream ss(cfg.dsa_sharing);
        std::string item;
        while (std::getline(ss, item, ',')) share_modes.push_back(item);
    }

    if (cfg.hybrid_layer_pattern.empty()) {
        err = "missing hybrid_layer_pattern in params.json";
        return false;
    }
    cfg.blocks.clear();
    cfg.num_gdp_layers = 0;
    cfg.num_dsa_layers = 0;
    cfg.num_moe_layers = 0;
    cfg.num_dense_layers = 0;

    for (int i = 0; i < (int)cfg.hybrid_layer_pattern.size(); ++i) {
        char ch = cfg.hybrid_layer_pattern[(size_t)i];
        if (ch == 'M' || ch == '*') {
            BlockSpec b;
            b.block_idx = (int)cfg.blocks.size();
            b.mixer_sublayer = i;
            if (ch == 'M') {
                b.mixer = MixerKind::GDP;
                b.gdp_idx = cfg.num_gdp_layers++;
            } else {
                b.mixer = MixerKind::DSA_MQA;
                b.dsa_idx = cfg.num_dsa_layers++;
                b.has_dsa_indexer = (i < (int)share_modes.size()) ? (share_modes[(size_t)i] == "full") : true;
            }
            cfg.blocks.push_back(b);
        } else if (ch == '-' || ch == 'E') {
            if (cfg.blocks.empty() || cfg.blocks.back().ffn != FfnKind::NONE) {
                err = "invalid hybrid_layer_pattern at pos " + std::to_string(i);
                return false;
            }
            auto& b = cfg.blocks.back();
            if (ch == '-') {
                b.ffn = FfnKind::DENSE;
                b.ffn_sublayer = i;
                cfg.num_dense_layers++;
            } else {
                b.ffn = FfnKind::MOE;
                b.ffn_sublayer = b.mixer_sublayer;
                b.moe_idx = cfg.num_moe_layers++;
            }
        } else {
            err = std::string("unknown symbol in hybrid_layer_pattern: ") + ch;
            return false;
        }
    }
    return true;
}

}  // namespace strata::nemochonk
