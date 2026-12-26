// engine/src/nemochonk/nc_speculative.hpp - Exact temp>0 speculative sampling primitives.
#pragma once

#include "nc_engine.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace strata::nemochonk {

static inline double nc_next_u01(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

// Exact speculative sampling against a deterministic greedy draft token `draft_id` (q(draft_id)=1):
// accepts draft_id with probability p_target(draft_id), otherwise samples from the exact residual
// distribution p_target(x) / (1 - p_target(draft_id)) over x != draft_id.
// When draft_id < 0 (bonus token), samples directly from p_target.
inline int sample_speculative_row(const float* logits, int V, NcSampleOpts& s,
                                  int draft_id, bool& accepted_out) {
    accepted_out = false;
    float max_l = logits[0];
    int best_id = 0;
    for (int i = 1; i < V; ++i) {
        if (logits[i] > max_l) { max_l = logits[i]; best_id = i; }
    }
    const float inv_t = 1.0f / s.temp;
    const bool use_min_p = (s.min_p > 0.0f && s.min_p < 1.0f);
    const float cut = use_min_p ? (max_l + s.temp * std::log(s.min_p)) : 0.0f;

    static thread_local std::vector<std::pair<float, int>> cands;
    static thread_local std::vector<double> probs;
    cands.clear();
    if (cands.capacity() < 4096) cands.reserve(4096);
    for (int i = 0; i < V; ++i) {
        float l = logits[i];
        if (!use_min_p || l >= cut) cands.emplace_back(l, i);
    }
    if (cands.empty()) {
        if (draft_id >= 0 && best_id == draft_id) accepted_out = true;
        return best_id;
    }
    if (s.top_k > 0 && (int)cands.size() > s.top_k) {
        std::nth_element(cands.begin(), cands.begin() + s.top_k, cands.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cands.resize((size_t)s.top_k);
    }
    std::sort(cands.begin(), cands.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    probs.resize(cands.size());
    double sum = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        double p = std::exp((double)((cands[i].first - max_l) * inv_t));
        probs[i] = p;
        sum += p;
    }
    const double inv_sum = 1.0 / std::max(sum, 1e-30);
    for (double& p : probs) p *= inv_sum;

    size_t keep = probs.size();
    if (s.top_p > 0.0f && s.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= (double)s.top_p) { keep = i + 1; break; }
        }
    }
    double kept_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) kept_sum += probs[i];
    const double norm = 1.0 / std::max(kept_sum, 1e-30);
    for (size_t i = 0; i < keep; ++i) probs[i] *= norm;

    if (draft_id >= 0) {
        int draft_idx = -1;
        double p_draft = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            if (cands[i].second == draft_id) { draft_idx = (int)i; p_draft = probs[i]; break; }
        }
        double u = nc_next_u01(s.rng_state);
        if (u < p_draft) {
            accepted_out = true;
            return draft_id;
        }
        // Reject: sample from residual p_target with draft_id zeroed out
        double rem = 1.0 - p_draft;
        if (rem <= 1e-12) {
            accepted_out = (draft_idx == 0);
            return cands[0].second;
        }
        double r = nc_next_u01(s.rng_state) * rem;
        double acc = 0.0;
        int last_valid = cands[0].second;
        for (size_t i = 0; i < keep; ++i) {
            if ((int)i == draft_idx) continue;
            last_valid = cands[i].second;
            acc += probs[i];
            if (r <= acc) return last_valid;
        }
        return last_valid;
    }

    double r = nc_next_u01(s.rng_state);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return cands[i].second;
    }
    return cands[keep - 1].second;
}

// ============================================================================
// Phase 2 Step 1: EVICT (arXiv:2605.00342)
// MoE Cost-Aware Adaptive Verification Length Model:
//   - Profiles empirical verification cost table C(k, hit_rate_bucket) for k = 0..6
//     across 3 VRAM hit-rate buckets: [0: <65%], [1: 65..80%], [2: >=80%].
//   - Computes exact expected accepted length E[A(T_k)] = 1 + sum_{j=1..k} prod_{i=0..j-1} p_i
//     from the live draft confidence sequence.
//   - Selects k* = argmax_k ( E[A(T_k)] / (T_draft(k) + C(k, bucket)) ) (100% lossless).
// ============================================================================
struct EvictCostModel {
    static constexpr int MAX_K = 6;       // supports draft length k = 0..6 (verify batch Vlen = 1..7)
    static constexpr int N_BUCKETS = 3;   // 0: low (<0.65), 1: mid [0.65, 0.80), 2: high (>=0.80)

    // Empirical verify latency C(bucket, k) in ms (k = 0..MAX_K => Vlen = k + 1)
    float cost_ms[N_BUCKETS][MAX_K + 1] = {};
    int   obs_cnt[N_BUCKETS][MAX_K + 1] = {};
    int   k_obs[MAX_K + 1] = {};
    float t_draft_tok = 0.55f;            // ms per MTP draft token
    float conf_cal = 1.0f;                // online calibration multiplier: p_eff = clamp(conf * conf_cal)
    int   total_steps = 0;
    int   profile_steps = 32;
    bool  calibrated_scale = false;

    EvictCostModel() { reset(32); }

    void reset(int prof_steps = 32) {
        profile_steps = std::max(4, prof_steps);
        // Hardware-calibrated priors for RX 7800 XT 16GB QTIPv2-Hybrid + Apto Deque (activates at Vlen>=3):
        // Notice the flat slope from k=1(V2, Apto off) -> k=2(V3, Apto on) -> k=3(V4, Apto on).
        static constexpr float kPrior[N_BUCKETS][MAX_K + 1] = {
            // k=0(V1) k=1(V2) k=2(V3) k=3(V4) k=4(V5) k=5(V6) k=6(V7)
            { 19.5f,  25.0f,  27.5f,  31.0f,  35.5f,  40.0f,  44.5f }, // bucket 0 (<65% hit)
            { 17.5f,  21.5f,  23.2f,  25.5f,  28.5f,  31.5f,  34.5f }, // bucket 1 (65-80% hit)
            { 15.5f,  18.5f,  19.8f,  21.5f,  23.8f,  26.2f,  28.6f }, // bucket 2 (>=80% hit)
        };
        for (int b = 0; b < N_BUCKETS; ++b) {
            for (int k = 0; k <= MAX_K; ++k) {
                cost_ms[b][k] = kPrior[b][k];
                obs_cnt[b][k] = 0;
            }
        }
        for (int k = 0; k <= MAX_K; ++k) k_obs[k] = 0;
        t_draft_tok = 0.55f;
        conf_cal = 0.95f;
        total_steps = 0;
        calibrated_scale = false;
    }

    static inline int hit_bucket(float hit_rate) noexcept {
        if (hit_rate < 0.65f) return 0;
        if (hit_rate < 0.80f) return 1;
        return 2;
    }

    inline float cal_prob(float raw_p) const noexcept {
        return std::clamp(raw_p * conf_cal, 0.01f, 0.995f);
    }

    // E[A(T_k)] = 1 + sum_{j=1..k} prod_{i=0..j-1} p_i
    inline float expected_accepted(const float* confs, int k) const noexcept {
        float prod = 1.0f;
        float e = 1.0f;
        for (int i = 0; i < k; ++i) {
            prod *= cal_prob(confs[i]);
            e += prod;
        }
        return e;
    }

    inline float verify_cost(int k, float hit_rate) const noexcept {
        const int b = hit_bucket(hit_rate);
        const int kc = std::clamp(k, 0, MAX_K);
        // Physical non-decreasing cost curve respecting Apto Deque amortization at k>=2
        static constexpr float kMinSlope[N_BUCKETS] = { 1.8f, 1.2f, 0.9f };
        float c = std::max(1.0f, cost_ms[b][0]);
        for (int ki = 1; ki <= kc; ++ki) {
            c = std::max(cost_ms[b][ki], c + kMinSlope[b]);
        }
        return c;
    }

    // Passive profiling during first profile_steps: never forces suboptimal k or unguarded drafts.
    // Returns -1 (use live confidence-driven k* immediately while C(k, bucket) calibrates online).
    inline int warmup_probe_k(int max_k) const noexcept {
        (void)max_k;
        return -1;
    }

    // Online decision after drafting token d (0-indexed, conf_d just measured):
    // Keep draft d if throughput with k = d + 1 exceeds throughput with k = d.
    inline bool should_keep_draft(int d, float conf_d, const float* prev_confs,
                                  float draft_ms_so_far, float hit_rate, bool suffix_mode) const noexcept {
        if (d < 0 || d >= MAX_K) return false;
        float tmp[MAX_K];
        for (int i = 0; i < d; ++i) tmp[i] = prev_confs[i];
        tmp[d] = conf_d;
        const float e_cur = expected_accepted(tmp, d);
        const float e_nxt = expected_accepted(tmp, d + 1);
        const float dr_base = suffix_mode ? 0.05f : std::max(0.0f, draft_ms_so_far);
        const float c_cur = dr_base + verify_cost(d, hit_rate);
        const float c_nxt = dr_base + verify_cost(d + 1, hit_rate);
        return (e_nxt / c_nxt) > (e_cur / c_cur);
    }

    // Choose k* in [0..drafted] maximizing E[A(T_k)] / (draft_ms + C(k, bucket))
    inline int choose_k_star(const float* confs, int drafted, float draft_ms,
                             float hit_rate, bool suffix_mode) const noexcept {
        const int md = std::clamp(drafted, 0, MAX_K);
        const float dr_base = suffix_mode ? 0.05f : std::max(0.0f, draft_ms);
        int best_k = 0;
        float best_score = 1.0f / (dr_base + verify_cost(0, hit_rate));
        for (int k = 1; k <= md; ++k) {
            const float e = expected_accepted(confs, k);
            const float c = dr_base + verify_cost(k, hit_rate);
            const float sc = e / c;
            if (sc > best_score) {
                best_score = sc;
                best_k = k;
            }
        }
        return best_k;
    }

    // Update C(k, bucket) and confidence calibration from an observed verify step
    inline void update(int k, int accepted, double draft_ms, double verify_ms,
                       float hit_rate, const float* confs, bool used_suffix, bool flushed_pending) noexcept {
        if (k < 0 || k > MAX_K || verify_ms <= 0.1) return;
        const int b = hit_bucket(hit_rate);
        const float vms = (float)verify_ms;

        // First observation rescales all unobserved priors proportionally to actual GPU/CPU speed
        if (!calibrated_scale && cost_ms[b][k] > 0.1f) {
            const float ratio = std::clamp(vms / cost_ms[b][k], 0.25f, 4.0f);
            for (int bi = 0; bi < N_BUCKETS; ++bi) {
                for (int ki = 0; ki <= MAX_K; ++ki) {
                    if (obs_cnt[bi][ki] == 0) cost_ms[bi][ki] *= ratio;
                }
            }
            calibrated_scale = true;
        }

        const bool in_prof = (total_steps < profile_steps);
        // Blend with scaled prior on first obs (0.45) to prevent single noisy step from inverting C(b,k)
        const float alpha = (obs_cnt[b][k] == 0) ? 0.45f : (in_prof ? 0.25f : 0.08f);
        cost_ms[b][k] = (1.0f - alpha) * cost_ms[b][k] + alpha * vms;
        obs_cnt[b][k]++;
        k_obs[k]++;
        total_steps++;

        // Enforce gentle monotonicity only for unobserved neighbors
        for (int ki = k + 1; ki <= MAX_K; ++ki) {
            if (obs_cnt[b][ki] == 0 && cost_ms[b][ki] < cost_ms[b][ki - 1] + 0.4f) {
                cost_ms[b][ki] = cost_ms[b][ki - 1] + 0.8f;
            }
        }
        for (int ki = k - 1; ki >= 0; --ki) {
            if (obs_cnt[b][ki] == 0 && cost_ms[b][ki] > cost_ms[b][ki + 1] - 0.4f) {
                cost_ms[b][ki] = std::max(1.0f, cost_ms[b][ki + 1] - 0.8f);
            }
        }

        if (!used_suffix && !flushed_pending && k > 0 && draft_ms > 0.0) {
            const float per_tok = (float)(draft_ms / k);
            t_draft_tok = 0.85f * t_draft_tok + 0.15f * per_tok;
        }

        // Gently calibrate draft confidence -> empirical acceptance probability
        if (confs && k > 0) {
            float pred_sum = 0.0f;
            const int n_eval = std::min(accepted + 1, k);
            for (int i = 0; i < n_eval; ++i) pred_sum += std::clamp(confs[i], 0.05f, 0.995f);
            if (pred_sum > 0.05f) {
                const float ratio = std::clamp((float)accepted / pred_sum, 0.60f, 1.35f);
                conf_cal = std::clamp(0.92f * conf_cal + 0.08f * ratio, 0.65f, 1.25f);
            }
        }
    }
};

// ============================================================================
// Phase 2 Step 2: MoE-SpAc (arXiv:2603.09983)
// Verification-Window-Coupled MoE Lookahead Sensor:
//   - Aggregates per-expert activation multiplicity win_cnt[e] across the k-token
//     SD verification window (T * K router selections).
//   - Distinguishes multi-hit experts (win_cnt >= 2, high GPU/VRAM reuse value)
//     from single-hit low-load experts (win_cnt == 1, CPU-preferred).
// ============================================================================
struct SpAcWindowSensor {
    uint8_t win_cnt[512] = {};
    int     multi_hit_experts = 0;
    int     single_hit_experts = 0;

    inline void analyze(const int* topk_ids, int n) noexcept {
        std::fill_n(win_cnt, 512, uint8_t(0));
        multi_hit_experts = 0;
        single_hit_experts = 0;
        for (int i = 0; i < n; ++i) {
            const int e = topk_ids[i];
            if ((unsigned)e < 512u && win_cnt[e] < 255u) {
                const uint8_t c = ++win_cnt[e];
                if (c == 1) ++single_hit_experts;
                else if (c == 2) { --single_hit_experts; ++multi_hit_experts; }
            }
        }
    }

    // Real-time window bonus added to Strata28x512 prior + heat score
    static inline unsigned window_bonus(uint8_t cnt) noexcept {
        return (cnt >= 2u) ? (6u * (unsigned)(cnt - 1u)) : 0u;
    }

    inline bool is_multi_hit(int e) const noexcept {
        return (unsigned)e < 512u && win_cnt[e] >= 2u;
    }
};

}  // namespace strata::nemochonk
