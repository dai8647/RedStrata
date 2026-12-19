// engine/src/nemochonk/nc_frspec.hpp - JA-protected FR-Spec draft vocabulary packer.
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace strata::nemochonk {

inline std::vector<int32_t> build_ja_protected_draft_vocab(
        const std::vector<std::string>& tok_tokens, int vocab_size, int target_n,
        int& out_ja_count, int& out_partial_count, int& out_ascii_count) {
    out_ja_count = out_partial_count = out_ascii_count = 0;
    int n = std::min(vocab_size, std::max(2048, (target_n / 64) * 64));
    if (n >= vocab_size) {
        std::vector<int32_t> all((size_t)vocab_size);
        std::iota(all.begin(), all.end(), 0);
        return all;
    }
    if ((int)tok_tokens.size() < vocab_size) {
        std::vector<int32_t> pref((size_t)n);
        std::iota(pref.begin(), pref.end(), 0);
        return pref;
    }

    // GPT-2 unicode codepoint -> byte inverse table (matches nc_tekken.hpp)
    int u2b[512];
    for (int i = 0; i < 512; ++i) u2b[i] = -1;
    for (int b = 33; b <= 126; ++b) u2b[b] = b;
    for (int b = 161; b <= 172; ++b) u2b[b] = b;
    for (int b = 174; b <= 255; ++b) u2b[b] = b;
    int n_extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (u2b[b] < 0) { u2b[256 + n_extra] = b; ++n_extra; }
    }
    auto decode_gpt2 = [&](const std::string& s, std::string& raw) {
        raw.clear();
        raw.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            uint32_t cp = 0;
            unsigned char c = (unsigned char)s[i];
            if (c < 0x80) { cp = c; i += 1; }
            else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
                cp = ((uint32_t)(c & 0x1F) << 6) | (uint32_t)((unsigned char)s[i + 1] & 0x3F);
                i += 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
                cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
                     (uint32_t)((unsigned char)s[i + 2] & 0x3F);
                i += 3;
            } else {
                raw.push_back((char)c);
                i += 1;
                continue;
            }
            if (cp < 512 && u2b[cp] >= 0) raw.push_back((char)(uint8_t)u2b[cp]);
            else raw.push_back((char)s[i - 1]);
        }
    };

    std::vector<uint8_t> sel((size_t)vocab_size, 0);
    int chosen = 0;
    auto pick = [&](int id) {
        if (chosen < n && !sel[(size_t)id]) {
            sel[(size_t)id] = 1;
            ++chosen;
            return true;
        }
        return false;
    };

    // Tier 1: Special tokens (0..999) + single bytes (1000..1255)
    for (int id = 0; id < std::min(1256, vocab_size); ++id) pick(id);

    // Classify tokens [1256..vocab_size)
    std::vector<int32_t> ascii_ids;
    ascii_ids.reserve((size_t)vocab_size / 2);
    std::string raw;
    for (int id = 1256; id < vocab_size; ++id) {
        decode_gpt2(tok_tokens[(size_t)id], raw);
        bool valid_utf8 = true;
        bool has_ja_cjk = false;
        bool all_ascii = true;
        size_t j = 0;
        while (j < raw.size()) {
            unsigned char c = (unsigned char)raw[j];
            uint32_t cp = 0;
            if (c < 0x80) {
                cp = c;
                j += 1;
            } else {
                all_ascii = false;
                if ((c & 0xE0) == 0xC0 && j + 1 < raw.size() && ((unsigned char)raw[j + 1] & 0xC0) == 0x80) {
                    cp = ((uint32_t)(c & 0x1F) << 6) | (uint32_t)((unsigned char)raw[j + 1] & 0x3F);
                    j += 2;
                } else if ((c & 0xF0) == 0xE0 && j + 2 < raw.size() &&
                           ((unsigned char)raw[j + 1] & 0xC0) == 0x80 &&
                           ((unsigned char)raw[j + 2] & 0xC0) == 0x80) {
                    cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)((unsigned char)raw[j + 1] & 0x3F) << 6) |
                         (uint32_t)((unsigned char)raw[j + 2] & 0x3F);
                    j += 3;
                } else if ((c & 0xF8) == 0xF0 && j + 3 < raw.size() &&
                           ((unsigned char)raw[j + 1] & 0xC0) == 0x80 &&
                           ((unsigned char)raw[j + 2] & 0xC0) == 0x80 &&
                           ((unsigned char)raw[j + 3] & 0xC0) == 0x80) {
                    cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)((unsigned char)raw[j + 1] & 0x3F) << 12) |
                         ((uint32_t)((unsigned char)raw[j + 2] & 0x3F) << 6) |
                         (uint32_t)((unsigned char)raw[j + 3] & 0x3F);
                    j += 4;
                } else {
                    valid_utf8 = false;
                    break;
                }
            }
            if ((cp >= 0x3000 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
                (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xFF00 && cp <= 0xFFEF)) {
                has_ja_cjk = true;
            }
        }
        if (!valid_utf8) {
            if (pick(id)) ++out_partial_count;
        } else if (has_ja_cjk) {
            if (pick(id)) ++out_ja_count;
        } else if (all_ascii) {
            ascii_ids.push_back(id);
        }
    }
    // Tier 2: Highest-frequency ASCII / English / Code tokens (lowest BPE IDs)
    for (int id : ascii_ids) {
        if (chosen >= n) break;
        if (pick(id)) ++out_ascii_count;
    }
    // Tier 3: Fill any remaining slots with lowest-ID other UTF-8 tokens
    for (int id = 1256; id < vocab_size && chosen < n; ++id) pick(id);

    std::vector<int32_t> out;
    out.reserve((size_t)chosen);
    for (int id = 0; id < vocab_size; ++id) {
        if (sel[(size_t)id]) out.push_back(id);
    }
    return out;
}

}  // namespace strata::nemochonk
