// include/strata/core/reasoning_guards.hpp - Internal-State CUSUM Loop Guard (arXiv:2601.05693)
// and EAT Entropy-Driven Early Stopping of Thinking (arXiv:2509.26522) for Qwen4 / Flash-Next.
// Header-only, zero hot-loop overhead when disabled (default OFF).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {

struct ReasoningGuardConfig {
    // Internal-State CUSUM Loop Guard (arXiv:2601.05693)
    bool cusum_enable = false;       // --cusum-internal-guard
    float cusum_thresh = 6.0f;       // --cusum-thresh: S_t >= thresh -> inject </think>
    float cusum_cos_mu0 = 0.86f;     // hidden cosine-similarity knee (period 1..8 loops)
    float cusum_ent_mu0 = 0.45f;     // next-token Shannon entropy collapse knee (nats)
    float cusum_drift_k = 0.12f;     // per-step slack / drift allowance
    int cusum_min_think = 256;       // --cusum-min-think-tokens

    // EAT: Entropy-Driven Early Stopping of Thinking (arXiv:2509.26522)
    bool eat_enable = false;         // --eat-enable
    float eat_var_thresh = 0.05f;    // --eat-var-thresh: stop when EMA var of virtual-</think> H_t < thresh
    int eat_min_think = 128;         // --eat-min-think-tokens
    float eat_ema_alpha = 0.50f;     // EMA smoothing factor for H_t mean & variance

    // Shared <think> / </think> token IDs (Qwen4 & Qwen3.8-Flash-Next default: 248068 / 248069)
    int32_t think_start_id = 248068; // --guard-think-ids START END
    int32_t think_end_id = 248069;

    inline bool any_enabled() const noexcept { return cusum_enable || eat_enable; }
};

struct InternalCusumGuard {
    static constexpr int kRing = 8;

    ReasoningGuardConfig cfg{};
    std::vector<float> ring_h[kRing];
    int ring_pos = 0;
    int ring_filled = 0;
    std::vector<float> ema_h;
    float s_stat = 0.0f;
    float last_cos = 0.0f;
    float last_ent = 0.0f;
    int steps = 0;
    bool triggered = false;

    void reset(const ReasoningGuardConfig& c) {
        cfg = c;
        for (int i = 0; i < kRing; ++i) ring_h[i].clear();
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
            const double ai = (double) a[i];
            const double bi = (double) b[i];
            dot += ai * bi;
            na += ai * ai;
            nb += bi * bi;
        }
        const double denom = std::sqrt(na * nb);
        return (denom > 1e-12) ? (float) (dot / denom) : 0.0f;
    }

    // Observe post-mixer final hidden state h_t and next-token Shannon entropy ent_t (nats).
    // Returns true iff CUSUM alarm trips at or past cusum_min_think.
    inline bool observe(const float* h_t, size_t dim, float ent_t, int think_toks) {
        last_ent = ent_t;
        ++steps;
        if (h_t == nullptr || dim == 0) return false;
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
        ring_pos = (ring_pos + 1) % kRing;
        if (ring_filled < kRing) ++ring_filled;
        for (size_t i = 0; i < dim; ++i) {
            ema_h[i] = 0.85f * ema_h[i] + 0.15f * h_t[i];
        }

        const float cos_exc = std::max(0.0f, last_cos - cfg.cusum_cos_mu0) * 12.0f;
        const float ent_exc = std::max(0.0f, cfg.cusum_ent_mu0 - ent_t) * 2.5f;
        const float z = (cos_exc > 0.0f ? (cos_exc + ent_exc) : 0.0f) - cfg.cusum_drift_k;
        s_stat = std::max(0.0f, s_stat + z);

        if (think_toks >= cfg.cusum_min_think && s_stat >= cfg.cusum_thresh) {
            triggered = true;
            return true;
        }
        return false;
    }
};

struct EatMonitor {
    ReasoningGuardConfig cfg{};
    int probes = 0;
    float ema_mean = 0.0f;
    float ema_var = 1.0f;
    float last_h = 0.0f;
    bool triggered = false;

    void reset(const ReasoningGuardConfig& c) {
        cfg = c;
        probes = 0;
        ema_mean = 0.0f;
        ema_var = 1.0f;
        last_h = 0.0f;
        triggered = false;
    }

    // Numerically stable 1-token Shannon entropy H = -sum_v p(v) * ln(p(v)) in nats.
    static inline float shannon_entropy_f32(const float* logits, int V) noexcept {
        if (logits == nullptr || V <= 1) return 0.0f;
        float max_l = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > max_l) max_l = logits[i];
        }
        double sum_exp = 0.0;
        double sum_x_exp = 0.0;
        for (int i = 0; i < V; ++i) {
            const double d = (double) (logits[i] - max_l);
            if (d < -30.0) continue;
            const double e = std::exp(d);
            sum_exp += e;
            sum_x_exp += d * e;
        }
        if (sum_exp <= 0.0) return 0.0f;
        const double h = std::log(sum_exp) - (sum_x_exp / sum_exp);
        return (float) std::max(0.0, h);
    }

    // Observe virtual-</think> entropy probe H_t; returns true iff EAT should inject </think>.
    inline bool observe(float h_t) noexcept {
        last_h = h_t;
        ++probes;
        if (probes == 1) {
            ema_mean = h_t;
            ema_var = 1.0f;
            return false;
        }
        const float a = std::clamp(cfg.eat_ema_alpha, 0.05f, 0.95f);
        const float diff = h_t - ema_mean;
        ema_mean += a * diff;
        if (probes == 2) {
            ema_var = diff * diff;
        } else {
            ema_var = (1.0f - a) * (ema_var + a * diff * diff);
        }
        if (probes >= 2 && ema_var < cfg.eat_var_thresh) {
            triggered = true;
            return true;
        }
        return false;
    }
};

struct ThinkSpanTracker {
    bool in_thinking = false;
    int think_tokens = 0;
    int32_t prev_token = -1;
    bool pending_eat_probe = false;
    int eat_fires = 0;
    int cusum_fires = 0;

    void reset() noexcept {
        in_thinking = false;
        think_tokens = 0;
        prev_token = -1;
        pending_eat_probe = false;
        eat_fires = 0;
        cusum_fires = 0;
    }

    // Initialize in_thinking from prompt tokens (e.g., Qwen chat template ending with <think>\n).
    template <typename IntT>
    void init_from_prompt(const IntT* ids, size_t n, const ReasoningGuardConfig& cfg) noexcept {
        reset();
        if (ids == nullptr || n == 0) return;
        for (size_t i = 0; i < n; ++i) {
            const int32_t t = (int32_t) ids[i];
            if (t == cfg.think_start_id) {
                in_thinking = true;
                think_tokens = 0;
            } else if (t == cfg.think_end_id) {
                in_thinking = false;
                think_tokens = 0;
            }
            prev_token = t;
        }
    }

    // Qwen4 / Qwen3.8-Flash-Next ByteLevel BPE paragraph-break tokens (\n\n = 271, \n = 198, plus multi-\n tokens).
    static inline bool is_paragraph_break(int32_t tok, int32_t prev_tok) noexcept {
        if (tok == 271) return true;
        if (tok == 198 && prev_tok == 198) return true;
        switch (tok) {
            case 987:    // ĊĊĊĊ
            case 1358:   // ĊĊĊ
            case 4558:   // ĠĊĊ
            case 4969:   // ĊĊĊĊĊĊ
            case 5773:   // ĊĊĊĊĊĊĊĊ
            case 14200:  // ĊĊĊĊĊ
            case 14305:  // ĠĊĊĊ
            case 14379:  // ĠĠĠĠĊĊ
            case 15334:  // ĉĊĊ
            case 18050:  // ĠĠĊĊ
                return true;
            default:
                return false;
        }
    }

    inline void on_token(int32_t tok, const ReasoningGuardConfig& cfg) noexcept {
        if (tok == cfg.think_start_id) {
            in_thinking = true;
            think_tokens = 0;
            pending_eat_probe = false;
        } else if (tok == cfg.think_end_id) {
            in_thinking = false;
            pending_eat_probe = false;
        } else if (in_thinking) {
            ++think_tokens;
            if (cfg.eat_enable && think_tokens >= cfg.eat_min_think && is_paragraph_break(tok, prev_token)) {
                pending_eat_probe = true;
            }
        }
        prev_token = tok;
    }
};

}  // namespace strata::core
