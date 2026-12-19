// engine/src/nemochonk/nc_specter.hpp - Online throughput-maximizing Specter K* cost model.
#pragma once

#include <algorithm>
#include <cmath>

namespace strata::nemochonk {

struct SpecterCostModel {
    float p_cond[3] = {0.60f, 0.55f, 0.50f};
    float t_verify[5] = {0.f, 16.f, 18.f, 20.f, 23.f}; // Vlen=1..4 prior (ms)
    float t_draft_tok = 0.55f;
    int   obs[5] = {};
    int   k_star = 3;
    int   steps_since_probe = 0;
    int   probe_rr = 0;
    int   pending_k = -1;
    int   win_streak = 0;
    bool  cold_shock = false;

    void reset() { *this = SpecterCostModel{}; }

    float expected_acc(int K, float& p_all_out) const {
        float prod = 1.0f, sum = 0.0f;
        for (int d = 0; d < K; ++d) { prod *= p_cond[d]; sum += prod; }
        p_all_out = prod;
        return sum;
    }

    float score_k(int K, bool suffix_mode) const {
        float p_all = 1.0f;
        float e_acc = expected_acc(K, p_all);
        float t_dr = suffix_mode ? 0.05f : (K + p_all) * t_draft_tok;
        float t_tot = std::max(0.5f, t_dr + t_verify[K + 1]);
        return (1.0f + e_acc) / t_tot;
    }

    int choose_depth(int max_k, bool suffix_mode) {
        if (max_k <= 1) return max_k;
        // Warmup in order K = 1 -> 2 -> 3 so Vlen=4 isn't unfairly poisoned by Step 1 cold-start misses
        for (int k = 1; k <= max_k; ++k) {
            if (obs[k + 1] == 0) return k;
        }
        int best_k = std::min(k_star, max_k);
        float best_j = score_k(best_k, suffix_mode);
        for (int k = 1; k <= max_k; ++k) {
            float j = score_k(k, suffix_mode);
            if (j > best_j * 1.02f) { best_j = j; best_k = k; }
        }
        if (best_k != k_star) {
            if (best_k == pending_k) {
                if (++win_streak >= 2) { k_star = best_k; win_streak = 0; pending_k = -1; }
            } else { pending_k = best_k; win_streak = 1; }
        } else { win_streak = 0; pending_k = -1; }

        // Round-robin probe across ALL K in {1..max_k} every 12 steps (or on shock)
        // so K=3 is always re-measured once expert cache warms up
        if (++steps_since_probe >= 12 || cold_shock) {
            steps_since_probe = 0;
            cold_shock = false;
            for (int tries = 0; tries < max_k; ++tries) {
                int cand = (probe_rr++ % max_k) + 1;
                if (cand != k_star) return cand;
            }
        }
        return std::min(k_star, max_k);
    }

    float dynamic_floor(int d, float user_floor) const {
        if (d < 0 || d >= 3 || obs[d + 2] == 0 || obs[d + 1] == 0) return user_floor;
        float p_all = 1.0f;
        float n_cur = 1.0f + expected_acc(d, p_all);
        float t_cur = std::max(0.5f, (d + p_all) * t_draft_tok + t_verify[d + 1]);
        float dt_v  = std::max(0.05f, t_verify[d + 2] - t_verify[d + 1]);
        float dyn   = std::clamp((n_cur * dt_v) / t_cur, 0.08f, 0.55f);
        return std::max(user_floor, dyn);
    }

    void update(int Vlen, int drafted, int accepted, double draft_ms, double verify_ms,
                bool used_suffix, bool flushed_pending, float cur_hit, float ema_hit) {
        if (Vlen < 1 || Vlen > 4) return;
        bool shock = (std::fabs(cur_hit - ema_hit) > 0.10f || cur_hit < 0.58f);
        if (shock) cold_shock = true;
        float alpha_t = shock ? 0.35f : 0.15f;
        if (obs[Vlen] == 0) t_verify[Vlen] = (float)verify_ms;
        else t_verify[Vlen] = (1.0f - alpha_t) * t_verify[Vlen] + alpha_t * (float)verify_ms;
        obs[Vlen]++;

        if (!used_suffix && !flushed_pending && drafted > 0 && draft_ms > 0.0) {
            float per_tok = (float)(draft_ms / drafted);
            t_draft_tok = 0.85f * t_draft_tok + 0.15f * per_tok;
        }
        float alpha_p = shock ? 0.25f : 0.12f;
        for (int d = 0; d < std::min(accepted, drafted) && d < 3; ++d)
            p_cond[d] = (1.0f - alpha_p) * p_cond[d] + alpha_p * 1.0f;
        if (accepted < drafted && accepted < 3)
            p_cond[accepted] = (1.0f - alpha_p) * p_cond[accepted];
    }
};

}  // namespace strata::nemochonk
