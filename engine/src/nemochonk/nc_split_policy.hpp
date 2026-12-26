#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace strata::nemochonk {

// Changing ownership invalidates every borrowed slot. Long prompts keep
// their ownership through short final chunks and MTP boundary calls.
struct SplitArena {
    bool decoding = false;
    bool enter(int rows) {
        bool was = decoding;
        decoding = rows <= 4;
        return decoding && !was;
    }
    static int extra(size_t bytes, size_t stride, int layers, int fixed) {
        return layers > 0 ? std::min(512-fixed, int(bytes/stride/layers)) : 0;
    }
};

inline bool draft_allowed(float probability, float floor) {
    return floor == 0 || probability >= floor;
}

// ============================================================================
// Phase 2 Step 3: SP-MoE (arXiv:2510.10302) + HybriMoE (arXiv:2504.05897)
//   - SpMoePartition: classifies top-k experts into Hot (VRAM), DMA (PCIe slab), CPU (AVX2).
//   - HybriMoEScheduler: sorts cold experts descending by token load (LPT):
//       heavy multi-token experts -> GPU DMA slab (amortized H2D + WMMA),
//       light 1-2 token experts   -> 6-core AVX2 CPU in descending load order (eliminates tail stragglers).
// ============================================================================
struct SpMoePartition {
    int hot_tasks = 0;
    int dma_experts = 0;
    int cpu_experts = 0;
};

struct HybriMoEItem {
    int expert_id = -1;
    int tok_count = 0;
    int orig_idx = 0;
};

struct HybriMoEScheduler {
    // Partition cold items into GPU DMA (heavy token concentration) and CPU AVX2 (light, LPT descending).
    // Preserves 100% determinism via (tok_count DESC, expert_id ASC) tie-breaking.
    static inline void partition(std::vector<HybriMoEItem>& items,
                                 int max_gpu_slots,
                                 float gpu_share,
                                 int min_cpu_keep,
                                 std::vector<int>& out_gpu_orig_idx,
                                 std::vector<int>& out_cpu_orig_idx) {
        out_gpu_orig_idx.clear();
        out_cpu_orig_idx.clear();
        if (items.empty()) return;

        // Sort descending by token load; tie-break ascending by expert_id for determinism
        std::stable_sort(items.begin(), items.end(), [](const HybriMoEItem& a, const HybriMoEItem& b) {
            if (a.tok_count != b.tok_count) return a.tok_count > b.tok_count;
            return a.expert_id < b.expert_id;
        });

        const int total = (int)items.size();
        int n_gpu = 0;
        if (max_gpu_slots > 0 && total > min_cpu_keep) {
            // Count heavy multi-token experts (>=2 tokens) that strongly benefit from GPU slab
            int n_heavy = 0;
            for (const auto& it : items) {
                if (it.tok_count >= 2) ++n_heavy;
                else break;
            }
            const int cap = std::min(max_gpu_slots, total - min_cpu_keep);
            int target = (int)std::lround((float)total * gpu_share);
            if (n_heavy >= 2) {
                // Prioritize taking heavy multi-token experts up to cap, avoiding stealing 1-tok experts unnecessarily
                target = std::max(target, std::min(n_heavy, cap));
                // Don't steal 1-token experts onto PCIe if heavy experts already fill >=2 slots
                target = std::min(target, std::max(n_heavy, 2));
            }
            n_gpu = std::clamp(target, 0, cap);
        }

        out_gpu_orig_idx.reserve((size_t)n_gpu);
        out_cpu_orig_idx.reserve((size_t)(total - n_gpu));
        for (int i = 0; i < n_gpu; ++i) out_gpu_orig_idx.push_back(items[(size_t)i].orig_idx);
        // CPU items remain sorted descending by tok_count (LPT) to eliminate 6-core straggler tail
        for (int i = n_gpu; i < total; ++i) out_cpu_orig_idx.push_back(items[(size_t)i].orig_idx);
    }
};

} // namespace strata::nemochonk
