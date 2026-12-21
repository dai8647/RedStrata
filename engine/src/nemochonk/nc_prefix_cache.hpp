// engine/src/nemochonk/nc_prefix_cache.hpp - Host-RAM Hybrid State Prefix Cache (GDP + DSA KV + MTP).
#pragma once

#include "nc_engine.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace strata::nemochonk {

class NcPrefixCache {
public:
    struct Entry {
        NcStateCheckpoint cp;
        bool pinned = false;
        uint64_t last_use = 0;
        size_t bytes = 0;
    };

    explicit NcPrefixCache(int max_slots = 6, size_t max_bytes = size_t(2048) << 20,
                           int min_tokens = 256, int max_pinned = 2)
        : max_slots_(max_slots), max_bytes_(max_bytes), min_tokens_(min_tokens), max_pinned_(max_pinned) {}

    bool enabled() const { return max_slots_ > 0 && max_bytes_ > 0; }
    int min_tokens() const { return min_tokens_; }
    size_t size() const { return entries_.size(); }
    size_t total_bytes() const { return total_bytes_; }

    void clear() {
        entries_.clear();
        total_bytes_ = 0;
    }

    // Find the longest checkpoint strictly shorter than prompt_ids whose tokens match byte-for-byte.
    const NcStateCheckpoint* find_best(const std::vector<int>& prompt_ids) {
        if (!enabled() || prompt_ids.size() <= 1) return nullptr;
        int best_idx = -1;
        int best_len = 0;
        for (int i = 0; i < (int)entries_.size(); ++i) {
            const auto& t = entries_[(size_t)i].cp.tokens;
            const int n = (int)t.size();
            if (n <= best_len || n >= (int)prompt_ids.size()) continue;
            if (std::memcmp(t.data(), prompt_ids.data(), (size_t)n * sizeof(int)) == 0) {
                best_len = n;
                best_idx = i;
            }
        }
        if (best_idx < 0) return nullptr;
        entries_[(size_t)best_idx].last_use = ++clock_;
        return &entries_[(size_t)best_idx].cp;
    }

    bool has_exact(const std::vector<int>& ids, int len) const {
        if (len <= 0 || len > (int)ids.size()) return false;
        for (const auto& e : entries_) {
            if ((int)e.cp.tokens.size() == len &&
                std::memcmp(e.cp.tokens.data(), ids.data(), (size_t)len * sizeof(int)) == 0) {
                return true;
            }
        }
        return false;
    }

    // Insert a checkpoint into the LRU cache. Up to max_pinned_ entries stay pinned
    // (e.g. main agent system+tools header AND tool-less compaction header coexist without evicting each other).
    bool insert(NcStateCheckpoint&& cp, bool pinned) {
        if (!enabled() || (int)cp.tokens.size() < min_tokens_) return false;
        const size_t nb = cp.ram_bytes();
        if (nb > max_bytes_) return false;

        // Deduplicate exact token sequence match
        for (auto& e : entries_) {
            if (e.cp.tokens.size() == cp.tokens.size() &&
                std::memcmp(e.cp.tokens.data(), cp.tokens.data(), cp.tokens.size() * sizeof(int)) == 0) {
                e.last_use = ++clock_;
                if (pinned && !e.pinned) {
                    enforce_pinned_limit(max_pinned_ - 1, &e);
                    e.pinned = true;
                }
                return true;
            }
        }

        if (pinned) {
            enforce_pinned_limit(max_pinned_ - 1, nullptr);
        }

        // Evict until within slot count and byte budget.
        while (!entries_.empty() &&
               ((int)entries_.size() >= max_slots_ || total_bytes_ + nb > max_bytes_)) {
            int vic = pick_victim(pinned);
            if (vic < 0) return false;
            total_bytes_ -= entries_[(size_t)vic].bytes;
            entries_.erase(entries_.begin() + vic);
        }
        if ((int)entries_.size() >= max_slots_ || total_bytes_ + nb > max_bytes_) return false;

        Entry e;
        e.cp = std::move(cp);
        e.pinned = pinned;
        e.last_use = ++clock_;
        e.bytes = nb;
        total_bytes_ += nb;
        entries_.push_back(std::move(e));
        return true;
    }

    // Find Tekken v15 static header end: token index right before the first [INST] (ID=3).
    static int find_system_header_end(const std::vector<int>& ids, int min_tokens = 256) {
        constexpr int ID_INST = 3;
        for (int i = 0; i < (int)ids.size(); ++i) {
            if (ids[(size_t)i] == ID_INST) {
                return (i >= min_tokens && i < (int)ids.size()) ? i : 0;
            }
        }
        return 0;
    }

private:
    void enforce_pinned_limit(int keep_max, const Entry* exclude) {
        int lim = std::max(0, keep_max);
        while (true) {
            int count = 0;
            int oldest_idx = -1;
            uint64_t oldest_use = UINT64_MAX;
            for (int i = 0; i < (int)entries_.size(); ++i) {
                if (&entries_[(size_t)i] == exclude || !entries_[(size_t)i].pinned) continue;
                count++;
                if (entries_[(size_t)i].last_use < oldest_use) {
                    oldest_use = entries_[(size_t)i].last_use;
                    oldest_idx = i;
                }
            }
            if (count <= lim || oldest_idx < 0) break;
            entries_[(size_t)oldest_idx].pinned = false;
        }
    }

    int pick_victim(bool allow_pinned) const {
        int vic = -1;
        uint64_t oldest = UINT64_MAX;
        for (int i = 0; i < (int)entries_.size(); ++i) {
            if (!allow_pinned && entries_[(size_t)i].pinned) continue;
            if (entries_[(size_t)i].last_use < oldest) {
                oldest = entries_[(size_t)i].last_use;
                vic = i;
            }
        }
        return vic;
    }

    int max_slots_ = 6;
    size_t max_bytes_ = size_t(2048) << 20;
    int min_tokens_ = 256;
    int max_pinned_ = 2;
    uint64_t clock_ = 0;
    size_t total_bytes_ = 0;
    std::vector<Entry> entries_;
};

}  // namespace strata::nemochonk
