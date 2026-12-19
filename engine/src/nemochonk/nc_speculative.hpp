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

}  // namespace strata::nemochonk
