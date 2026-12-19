// engine/src/nemochonk/nc_suffix_draft.hpp - Zero-VRAM CPU SuffixDecoding hybrid drafter (lossless).
#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace strata::nemochonk {

// Fast O(1) 3-gram hash-indexed longest-suffix matcher over the current sequence
// (prompt + committed decode tokens). Keeps up to 8 most recent occurrences per 3-gram
// in a fixed-size inline ring to avoid heap churn on the decode hot path.
class NcSuffixDrafter {
public:
    static constexpr int MAX_OCC = 8;
    static constexpr int MAX_BACK = 24;

    struct PosRing {
        int pos[MAX_OCC] = {};
        uint8_t count = 0;
        uint8_t next = 0;

        void push(int p) noexcept {
            pos[next] = p;
            next = (uint8_t)((next + 1) % MAX_OCC);
            if (count < MAX_OCC) ++count;
        }
    };

    void clear() {
        seq_.clear();
        idx_.clear();
    }

    void reserve(size_t n) {
        seq_.reserve(n);
        if (idx_.bucket_count() < 4096) idx_.reserve(4096);
    }

    void append(const int* toks, int n) {
        if (!toks || n <= 0) return;
        const size_t old_sz = seq_.size();
        seq_.insert(seq_.end(), toks, toks + n);
        const size_t new_sz = seq_.size();
        for (size_t i = std::max<size_t>(2, old_sz); i < new_sz; ++i) {
            const uint64_t k = key3(seq_[i - 2], seq_[i - 1], seq_[i]);
            idx_[k].push((int)i);
        }
    }

    void append_one(int tok) {
        append(&tok, 1);
    }

    size_t size() const noexcept { return seq_.size(); }

    // Query longest suffix match for virtual sequence [seq_..., last_token].
    // Returns matched suffix length (0 if no match meets min_match).
    // Fills `out` with up to `depth` continuation tokens immediately following the match.
    int draft_after(int last_token, int depth, int min_match, std::vector<int>& out) const {
        out.clear();
        if (depth <= 0 || seq_.size() < 4) return 0;
        const int eff_min = std::max(3, min_match);
        const int n = (int)seq_.size();
        const int t2 = seq_[(size_t)(n - 2)];
        const int t1 = seq_[(size_t)(n - 1)];
        const uint64_t k = key3(t2, t1, last_token);

        auto it = idx_.find(k);
        if (it == idx_.end()) return 0;

        const PosRing& ring = it->second;
        int best_len = 0;
        int best_pos = -1;

        for (uint8_t j = 0; j < ring.count; ++j) {
            // Walk from most recent to oldest
            const int slot = (int)((ring.next + MAX_OCC - 1 - j) % MAX_OCC);
            const int p = ring.pos[slot];
            // Must have at least 1 continuation token strictly before current end
            if (p < 2 || p + 1 >= n) continue;
            // Verify exact 3-gram (guard against 64-bit hash collision)
            if (seq_[(size_t)p] != last_token ||
                seq_[(size_t)(p - 1)] != t1 ||
                seq_[(size_t)(p - 2)] != t2) {
                continue;
            }
            int len = 3;
            const int max_ext = std::min({MAX_BACK, p - 2, n - 2});
            for (int e = 1; e <= max_ext; ++e) {
                if (seq_[(size_t)(p - 2 - e)] != seq_[(size_t)(n - 2 - e)]) break;
                ++len;
            }
            if (len > best_len || (len == best_len && p > best_pos)) {
                best_len = len;
                best_pos = p;
            }
        }

        if (best_pos < 0 || best_len < eff_min) return 0;

        const int avail = std::min(depth, n - 1 - best_pos);
        // For borderline 3-gram hits, require >=2 continuation tokens so we don't replace
        // a 3-token neural MTP draft with a single weak 3-gram guess.
        if (best_len == eff_min && avail < 2 && depth >= 2) return 0;
        if (avail <= 0) return 0;

        out.reserve((size_t)avail);
        for (int i = 1; i <= avail; ++i) {
            out.push_back(seq_[(size_t)(best_pos + i)]);
        }
        return best_len;
    }

private:
    static inline uint64_t key3(int a, int b, int c) noexcept {
        // 21-bit packed 3-gram (fits up to 2M vocab losslessly with zero collision)
        return ((uint64_t)(uint32_t)(a & 0x1FFFFF) << 42) |
               ((uint64_t)(uint32_t)(b & 0x1FFFFF) << 21) |
               (uint64_t)(uint32_t)(c & 0x1FFFFF);
    }

    std::vector<int> seq_;
    std::unordered_map<uint64_t, PosRing> idx_;
};

}  // namespace strata::nemochonk
