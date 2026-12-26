#pragma once

#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strata::nemochonk::live {

inline void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

// One host dispatch thread owns both maps. In split-fast the router D2H
// barrier retires all earlier reads before an old slot can become scratch.
struct Policy {
    std::array<unsigned,512> prompt{}, heat{};
    std::array<uint64_t,512> last{};
    std::array<uint8_t,512>  prior_tier{}; // Strata28x512 static prior tier (0..4) for MoE-SpAc / CECAR
    std::array<float,512>    ema_gate_wt{}; // Phase 2B Step 6 (CECAR): EMA router gate weight per expert
    int layer_ordinal = 0;                 // MoE layer index (0..27) for layer-position feature
    uint64_t rows = 0;
    int spare = -1, pending = -1;
    bool pending_spac = false;
    bool pending_cecar = false;
    uint8_t pending_wcnt = 0;
    int pinned_slots = 0; // slots [0 .. pinned_slots-1] are never evicted (QTIP v2 Tier-1 3.0bit)

    void observe(const int* ids, int n, int tokens, bool prefill) {
        if (prefill) {
            for (int i=0; i<n; ++i) ++prompt[ids[i]];
            return;
        }
        if (rows/128 != (rows+tokens)/128)
            for (auto& h : heat) h >>= 1;
        rows += tokens;
        for (int i=0; i<n; ++i) {
            ++heat[ids[i]];
            last[ids[i]] = rows;
        }
    }

    // Retain some decode history when a new, possibly repetitive prompt
    // arrives. Ties preserve the calibrated order (evict the tail first).
    unsigned warm_score(int e) const { return prompt[e] + 2*heat[e]; }
    void rank(std::vector<int>& cold, std::vector<int>& victims) const {
        victims.erase(std::remove(victims.begin(),victims.end(),-1),victims.end());
        std::reverse(victims.begin(),victims.end());
        std::stable_sort(cold.begin(),cold.end(),[&](int a,int b){return warm_score(a)>warm_score(b);});
        std::stable_sort(victims.begin(),victims.end(),[&](int a,int b){return warm_score(a)<warm_score(b);});
    }

    int choose(const int* misses, int count) const {
        if (!count || pending>=0) return -1;
        int best = misses[0];
        for (int i=1;i<count;i++) if (heat[misses[i]]>heat[best]) best=misses[i];
        return heat[best]>=2 ? best : -1;
    }

    int victim(const std::vector<int>& slots, int cand) const {
        int old=-1;
        for (int s = (int)slots.size() - 1; s >= pinned_slots; --s) {
            int e = slots[(size_t)s];
            if (e<0 || last[e]==rows) continue;
            if (old<0 || heat[e]<heat[old] || (heat[e]==heat[old] && last[e]<last[old]))
                old=e;
        }
        return old>=0 && heat[cand]>heat[old] ? old : -1;
    }

    // Phase 2 Step 2 (MoE-SpAc): window-coupled observation & promotion scoring.
    // Boosts experts hit by >=2 tokens in the SD verification window and integrates Strata28x512 prior_tier.
    void observe_spac(const int* ids, int n, int tokens, bool prefill, const uint8_t* win_cnt) {
        if (prefill) {
            for (int i = 0; i < n; ++i) ++prompt[ids[i]];
            return;
        }
        if (rows / 128 != (rows + tokens) / 128)
            for (auto& h : heat) h >>= 1;
        rows += tokens;
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            const unsigned bonus = (win_cnt && win_cnt[e] >= 2u) ? 2u : 1u;
            heat[e] += bonus;
            last[e] = rows;
        }
    }

    unsigned spac_score(int e, uint8_t wcnt) const noexcept {
        const unsigned w_bonus = (wcnt >= 2u) ? (6u * (unsigned)(wcnt - 1u)) : 0u;
        return w_bonus + 2u * heat[e] + (unsigned)prior_tier[e];
    }

    // Select best cold expert for VRAM promotion: strongly favors multi-token window hits (wcnt >= 2),
    // and filters out low-load 1-hit speculative transients (steered to CPU instead of wasting PCIe).
    int choose_spac(const int* misses, int count, const uint8_t* win_cnt) const {
        if (!count || pending >= 0) return -1;
        int best = -1;
        unsigned best_sc = 0;
        for (int i = 0; i < count; ++i) {
            const int e = misses[i];
            const uint8_t wc = win_cnt ? win_cnt[e] : 1u;
            // Single-hit misses must already have strong cumulative heat (>= 3) to justify PCIe promotion
            if (wc < 2u && heat[e] < 3u) continue;
            const unsigned sc = spac_score(e, wc);
            if (best < 0 || sc > best_sc) {
                best = e;
                best_sc = sc;
            }
        }
        return best;
    }

    int victim_spac(const std::vector<int>& slots, int cand, uint8_t cand_wcnt) const {
        int old = -1;
        unsigned old_sc = UINT32_MAX;
        for (int s = (int)slots.size() - 1; s >= pinned_slots; --s) {
            const int e = slots[(size_t)s];
            if (e < 0 || last[e] == rows) continue;
            const unsigned sc = 2u * heat[e] + (unsigned)prior_tier[e];
            if (old < 0 || sc < old_sc || (sc == old_sc && last[e] < last[old])) {
                old = e;
                old_sc = sc;
            }
        }
        const unsigned cand_sc = spac_score(cand, cand_wcnt);
        return (old >= 0 && cand_sc > old_sc + 1u) ? old : -1;
    }

    // Phase 2B Step 6 (CECAR): lossless ML-weighted eviction scoring combining:
    //   (1) recency-decayed frequency (heat + recency),
    //   (2) layer position (deeper MoE layers exhibit stronger temporal locality),
    //   (3) EMA router gate weight (higher contribution experts retained longer),
    //   (4) Strata28x512 static prior_tier + optional window multiplicity bonus.
    void observe_cecar(const int* ids, const float* wts, int n, int tokens, bool prefill, const uint8_t* win_cnt) {
        if (prefill) {
            for (int i = 0; i < n; ++i) {
                const int e = ids[i];
                ++prompt[e];
                if (wts) ema_gate_wt[e] = (ema_gate_wt[e] == 0.0f) ? wts[i] : (0.90f * ema_gate_wt[e] + 0.10f * wts[i]);
            }
            return;
        }
        if (rows / 128 != (rows + tokens) / 128)
            for (auto& h : heat) h >>= 1;
        rows += tokens;
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            const unsigned bonus = (win_cnt && win_cnt[e] >= 2u) ? 2u : 1u;
            heat[e] += bonus;
            last[e] = rows;
            if (wts) {
                const float w = wts[i] > 0.0f ? wts[i] : 0.0f;
                ema_gate_wt[e] = (ema_gate_wt[e] == 0.0f) ? w : (0.80f * ema_gate_wt[e] + 0.20f * w);
            }
        }
    }

    float cecar_score(int e, uint8_t wcnt) const noexcept {
        const float age = (rows >= last[e]) ? (float)(rows - last[e]) : 0.0f;
        const float recency = 1.0f / (1.0f + age * (1.0f / 32.0f));
        // Deeper layers (0..27 -> depth_norm 0..1) rely more on recent semantic locality & gate mass
        const float depth_norm = std::clamp((float)layer_ordinal / 27.0f, 0.0f, 1.0f);
        const float w_freq   = 1.6f + 0.6f * depth_norm;
        const float w_rec    = 2.2f + 1.4f * depth_norm;
        const float w_gate   = 6.0f + 4.0f * depth_norm;
        const float w_prior  = 1.4f - 0.5f * depth_norm;
        const float w_win    = (wcnt >= 2u) ? (4.5f * (float)(wcnt - 1u)) : 0.0f;
        return w_win + w_freq * (float)heat[e] + w_rec * recency + w_gate * ema_gate_wt[e] + w_prior * (float)prior_tier[e];
    }

    int choose_cecar(const int* misses, int count, const uint8_t* win_cnt) const {
        if (!count || pending >= 0) return -1;
        int best = -1;
        float best_sc = -1.0f;
        for (int i = 0; i < count; ++i) {
            const int e = misses[i];
            const uint8_t wc = win_cnt ? win_cnt[e] : 1u;
            if (wc < 2u && heat[e] < 2u) continue;
            const float sc = cecar_score(e, wc);
            if (best < 0 || sc > best_sc) {
                best = e;
                best_sc = sc;
            }
        }
        return best;
    }

    int victim_cecar(const std::vector<int>& slots, int cand, uint8_t cand_wcnt) const {
        int old = -1;
        float old_sc = 1e30f;
        for (int s = (int)slots.size() - 1; s >= pinned_slots; --s) {
            const int e = slots[(size_t)s];
            if (e < 0 || last[e] == rows) continue;
            const float sc = cecar_score(e, 0);
            if (old < 0 || sc < old_sc || (sc == old_sc && last[e] < last[old])) {
                old = e;
                old_sc = sc;
            }
        }
        const float cand_sc = cecar_score(cand, cand_wcnt);
        return (old >= 0 && cand_sc > old_sc + 0.75f) ? old : -1;
    }

    void submit_cecar(int e, uint8_t wcnt, void* dst, const void* src, size_t bytes, cudaStream_t copy, cudaEvent_t ready) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, copy));
        check(cudaEventRecord(ready, copy));
        pending = e;
        pending_spac = false;
        pending_cecar = true;
        pending_wcnt = wcnt;
    }

    void submit(int e, void* dst, const void* src, size_t bytes, cudaStream_t copy, cudaEvent_t ready) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, copy));
        check(cudaEventRecord(ready,copy));
        pending=e;
        pending_spac=false;
        pending_cecar=false;
        pending_wcnt=0;
    }

    void submit_spac(int e, uint8_t wcnt, void* dst, const void* src, size_t bytes, cudaStream_t copy, cudaEvent_t ready) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, copy));
        check(cudaEventRecord(ready, copy));
        pending = e;
        pending_spac = true;
        pending_cecar = false;
        pending_wcnt = wcnt;
    }

    // Not ready means keep using the previous mapping, including CPU misses.
    // A staged prefill can have admitted the candidate in the meantime.
    bool poll(cudaEvent_t ready, std::vector<int>& map, std::vector<int>& slots) {
        if (pending<0) return false;
        auto status=cudaEventQuery(ready);
        if (status==cudaErrorNotReady) return false;
        check(status);
        int e=pending;
        const bool was_spac = pending_spac;
        const bool was_cecar = pending_cecar;
        const uint8_t wcnt = pending_wcnt;
        pending=-1;
        pending_spac=false;
        pending_cecar=false;
        pending_wcnt=0;
        if (map[e]>=0) return false;
        int old = was_cecar ? victim_cecar(slots, e, wcnt)
                : (was_spac ? victim_spac(slots, e, wcnt) : victim(slots, e));
        if (old<0) return false;
        int next=map[old];
        slots[next]=-1;
        map[old]=-1;
        slots[spare]=e;
        map[e]=spare;
        spare=next;
        return true;
    }
};

// Called on the compute stream after resident and slab reads and before
// recording slab reuse. No transfer from the host or post-PP warm pass.
inline void warm(void* dst, const void* src, size_t bytes, cudaStream_t compute,
                 int old, int e, std::vector<int>& map, std::vector<int>& slots) {
    check(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,compute));
    slots[map[old]]=e;
    map[e]=map[old];
    map[old]=-1;
}

// Spread copy opportunities over the entire model instead of always filling
// the budget with early layers. Empty opportunities carry forward this step.
struct Round {
    int limit=0, left=0, visit=0, offset=0;
    void begin(int budget) {
        limit=left=budget;
        visit=0;
        offset=(offset+1)%28;
    }
    bool eligible() {
        int i=visit++;
        return left>0 && i*limit + offset >= (limit-left+1)*28 - limit;
    }
};

// ============================================================================
// Phase 2 Step 4: Prefetch-Steered Routing / PSR Controller (arXiv:2610.34721)
// Decouples logical cache reservation from physical H2D completion and strictly
// bounds concurrent in-flight H2D prefetches globally to <= 2 (eliminating PCIe
// copy_stream queue buildup & Apto slab stalls).
// ============================================================================
struct PsrPrefetchController {
    static constexpr int MAX_SLOTS = 2;
    struct Entry {
        int layer = -1;
        int expert = -1;
        cudaEvent_t ev = nullptr;
        bool active = false;
    };
    Entry slots[MAX_SLOTS] = {};
    int cap = MAX_SLOTS;
    uint64_t submits = 0;
    uint64_t throttled = 0;
    uint64_t completed = 0;

    void reset(int max_inflight = MAX_SLOTS) {
        cap = std::clamp(max_inflight, 1, MAX_SLOTS);
        for (int i = 0; i < MAX_SLOTS; ++i) slots[i] = Entry{};
        submits = throttled = completed = 0;
    }

    // Non-blocking poll of physical H2D completion; retires finished entries from logical in-flight table.
    int poll_completed() {
        int retired = 0;
        for (int i = 0; i < cap; ++i) {
            if (!slots[i].active) continue;
            if (!slots[i].ev || cudaEventQuery(slots[i].ev) == cudaSuccess) {
                slots[i].active = false;
                slots[i].layer = -1;
                slots[i].expert = -1;
                slots[i].ev = nullptr;
                ++completed;
                ++retired;
            }
        }
        return retired;
    }

    int inflight_count() const noexcept {
        int n = 0;
        for (int i = 0; i < cap; ++i) if (slots[i].active) ++n;
        return n;
    }

    bool is_layer_inflight(int layer) const noexcept {
        for (int i = 0; i < cap; ++i) if (slots[i].active && slots[i].layer == layer) return true;
        return false;
    }

    bool can_submit(int layer) {
        poll_completed();
        if (is_layer_inflight(layer) || inflight_count() >= cap) {
            ++throttled;
            return false;
        }
        return true;
    }

    bool register_submit(int layer, int expert, cudaEvent_t ev) {
        poll_completed();
        for (int i = 0; i < cap; ++i) {
            if (!slots[i].active) {
                slots[i] = Entry{layer, expert, ev, true};
                ++submits;
                return true;
            }
        }
        ++throttled;
        return false;
    }
};

} // namespace strata::nemochonk::live
