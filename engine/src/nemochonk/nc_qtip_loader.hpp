// engine/src/nemochonk/nc_qtip_loader.hpp
// Sidecar .ncqtip ("NCQTIP01" v1 and "NCQTIP02" v2 mixed-precision 2.0/2.5/3.0bit) reader & validator.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace strata::nemochonk {

// Unified codebook IDs across viterbi_hip.hip, nc_qtip_sm86.cuh, nc_hip_wmma_moe.cuh, and nc_cpu_qtip_avx2.cpp:
static constexpr uint32_t QTIP_CODEBOOK_1MAD_RDNA3 = 1;
static constexpr uint32_t QTIP_CODEBOOK_3INST      = 2;
static constexpr uint32_t QTIP_CODEBOOK_HYB_Q8     = 3; // 0x9E48F9B1 >> 24 -> 256-entry Gaussian LUT
static constexpr uint32_t QTIP_CODEBOOK_HYB_Q8_U24 = 4; // 0x48F9B1 (24-bit) >> 24 -> 256-entry LUT
static constexpr uint32_t QTIP_CODEBOOK_HYB_Q4     = 5; // 0x9E48F9B1 >> 28 -> 16-entry LUT (GPU LDS / AVX2 vpermps)

static constexpr uint32_t QTIP_RHT_W1_IN           = (1u << 0);
static constexpr uint32_t QTIP_RHT_W1_OUT          = (1u << 1);
static constexpr uint32_t QTIP_RHT_W2_IN           = (1u << 2);
static constexpr uint32_t QTIP_RHT_W2_OUT          = (1u << 3);
static constexpr uint32_t QTIP_RHT_LAYER_SHARED_SU = (1u << 4);

static constexpr uint8_t QTIP_EXP_FLAG_VRAM_PREFERRED = (1u << 0);
static constexpr uint8_t QTIP_EXP_FLAG_TAIL_BITING    = (1u << 1);

static constexpr size_t QTIP_SU_PADDED_BYTES = 20480; // 768*4 + 4096*4 = 19456 -> 5*4096

#pragma pack(push, 1)
struct NcQtipHeader {
    char     magic[8];          // "NCQTIP01"
    uint32_t version;           // 1
    uint32_t codebook_id;       // 1=1MAD_RDNA3, 2=3INST, 3=HYB_Q8
    uint32_t trellis_L;         // 14 or 16
    uint32_t trellis_K_x2;      // 6 (= 3.0 bpw)
    uint32_t seq_len;           // 256 (96 B = 24 uint32_t per K-block)
    uint32_t had_block_size;    // 128
    uint32_t rht_flags;         // bit0:w1_in, bit2:w2_in, bit4:layer_shared_su
    uint32_t num_moe_layers;    // 29
    uint32_t num_experts;       // 512
    uint32_t latent_dim;        // 768
    uint32_t inter_dim;         // 4096
    uint32_t layer_mask;        // bitmask of MoE ordinals present in this sidecar
    uint32_t reserved;          // 0
    uint64_t lut_offset;        // offset to float[256] LUT (1024 B)
    uint64_t index_offset;      // offset to uint64_t layer_offsets[num_moe_layers]
    uint8_t  source_sha256[32]; // first 64KB SHA-256 of shard-1 GGUF
};

struct QtipV2Header {
    char     magic[8];          // "NCQTIP02"
    uint32_t version;           // 2
    uint32_t n_moe_layers;      // 29
    uint32_t n_experts;         // 512
    uint32_t latent_dim;        // 768
    uint32_t inter_dim;         // 4096
    uint32_t seq_len;           // 256
    uint32_t had_block_size;    // 128
    uint32_t trellis_L;         // 14 (default) or 16
    uint32_t rht_flags;         // 0x15 (w1_in | w2_in | layer_shared_su)
    uint32_t default_cb_vram;   // 3 (HYB_Q8) or 5 (HYB_Q4)
    uint32_t default_cb_ram;    // 5 (HYB_Q4)
    uint32_t layer_mask;        // bitmask of MoE ordinals present in this sidecar
    uint32_t reserved0;         // 0
    uint64_t lut_table_offset;  // float lut_q8[256] (1024B) + float lut_q4[16] (64B)
    uint64_t exp_meta_offset;   // QtipV2ExpertMeta[n_moe_layers * n_experts]
    uint64_t su_table_offset;   // uint64_t su_offsets[n_moe_layers] -> su_w1[L] + su_w2[I]
    uint64_t data_offset;       // expert data base offset (4096B aligned)
    uint8_t  source_sha256[32]; // first 64KB SHA-256 of shard-1 GGUF
    uint8_t  reserved[4];
};

struct QtipV2ExpertMeta {
    uint64_t byte_offset;   // relative to data_offset (256B aligned)
    uint32_t byte_size;     // exact expert payload bytes (w1 + sv1 + w2 + sv2)
    uint8_t  k_w1;          // 2 (2.0bit) or 3 (3.0bit)
    uint8_t  k_w2;          // 2 (2.0bit) or 3 (3.0bit)
    uint8_t  codebook_id;   // 3 (HYB_Q8), 4 (HYB_Q8_U24), or 5 (HYB_Q4)
    uint8_t  flags;         // bit0: vram_preferred, bit1: tail_biting
};
#pragma pack(pop)

static_assert(sizeof(NcQtipHeader) == 108, "NcQtipHeader must be 108 bytes");
static_assert(sizeof(QtipV2Header) == 128, "QtipV2Header must be 128 bytes");
static_assert(sizeof(QtipV2ExpertMeta) == 16, "QtipV2ExpertMeta must be 16 bytes");

// Compact 8-byte per-VRAM-slot descriptor for zero-divergence mixed K=2/K=3 & HYB_Q8/HYB_Q4 dispatch.
struct alignas(8) QtipSlotDesc {
    uint32_t off_256;       // byte offset from pool.data divided by 256 (supports up to 1 TiB!)
    uint8_t  k_w1;          // 2 or 3
    uint8_t  k_w2;          // 2 or 3
    uint8_t  cb;            // 1, 3, 4, or 5
    uint8_t  pad;
};
static_assert(sizeof(QtipSlotDesc) == 8, "QtipSlotDesc must be 8 bytes");

struct QtipExpertLayout {
    size_t w1_trellis = 0; // K=3: 4096*288=1,179,648 B | K=2: 4096*192=786,432 B
    size_t w1_sv      = 0; // inter * 2                = 8,192 B
    size_t w2_trellis = 0; // K=3: 768*1536=1,179,648 B | K=2: 768*1024=786,432 B
    size_t w2_sv      = 0; // latent * 2               = 1,536 B

    static QtipExpertLayout make(int inter, int latent, int k_w1 = 3, int k_w2 = 3) noexcept {
        QtipExpertLayout l;
        l.w1_trellis = (size_t)inter  * ((size_t)latent * (size_t)k_w1 / 8u);
        l.w1_sv      = (size_t)inter  * 2u;
        l.w2_trellis = (size_t)latent * ((size_t)inter  * (size_t)k_w2 / 8u);
        l.w2_sv      = (size_t)latent * 2u;
        return l;
    }
    size_t off_w1_sv()      const noexcept { return w1_trellis; }
    size_t off_w2_trellis() const noexcept { return w1_trellis + w1_sv; }
    size_t off_w2_sv()      const noexcept { return w1_trellis + w1_sv + w2_trellis; }
    size_t total()          const noexcept { return w1_trellis + w1_sv + w2_trellis + w2_sv; }
};

class NcQtipSidecar {
public:
    std::string path;
    int format_version = 0; // 1 ("NCQTIP01") or 2 ("NCQTIP02")
    NcQtipHeader hdr{};     // populated for BOTH v1 and v2 (common fields)
    QtipV2Header hdr2{};
    float lut[256] = {};
    float lut_q4[16] = {};
    std::vector<uint64_t> layer_offsets; // v1: layer base; v2: su_offsets[moe_ord]
    std::vector<QtipV2ExpertMeta> exp_meta; // [n_moe_layers * n_experts] (populated for both v1 and v2!)
    bool loaded = false;

    bool open(const std::string& file_path, std::string& err) {
        path = file_path;
        std::ifstream ifs(file_path, std::ios::binary);
        if (!ifs) {
            err = "Cannot open .ncqtip sidecar: " + file_path;
            return false;
        }
        char magic[8] = {};
        ifs.read(magic, 8);
        if (!ifs) {
            err = "Short read on .ncqtip magic: " + file_path;
            return false;
        }
        ifs.seekg(0);

        if (std::memcmp(magic, "NCQTIP01", 8) == 0) {
            ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!ifs || hdr.version != 1 || hdr.trellis_K_x2 != 6 ||
                (hdr.trellis_L != 14 && hdr.trellis_L != 16)) {
                err = "Unsupported .ncqtip v1 version/trellis config";
                return false;
            }
            if (hdr.seq_len != 256 || hdr.had_block_size != 128) {
                err = "Unsupported .ncqtip seq_len/had_block_size (expected 256/128)";
                return false;
            }
            if (hdr.lut_offset > 0) {
                ifs.seekg(static_cast<std::streamoff>(hdr.lut_offset));
                ifs.read(reinterpret_cast<char*>(lut), sizeof(lut));
                if (!ifs) { err = "Failed reading .ncqtip v1 LUT"; return false; }
            }
            layer_offsets.assign(hdr.num_moe_layers, 0);
            ifs.seekg(static_cast<std::streamoff>(hdr.index_offset));
            ifs.read(reinterpret_cast<char*>(layer_offsets.data()),
                     static_cast<std::streamsize>(hdr.num_moe_layers * sizeof(uint64_t)));
            if (!ifs) { err = "Failed reading .ncqtip v1 layer index"; return false; }

            // Synthesize uniform v2 expert metadata for seamless downstream handling
            const auto lay = QtipExpertLayout::make((int)hdr.inter_dim, (int)hdr.latent_dim, 3, 3);
            exp_meta.assign((size_t)hdr.num_moe_layers * hdr.num_experts, QtipV2ExpertMeta{});
            for (uint32_t l = 0; l < hdr.num_moe_layers; ++l) {
                if (!((hdr.layer_mask & (1u << l)) && layer_offsets[l] != 0)) continue;
                for (uint32_t e = 0; e < hdr.num_experts; ++e) {
                    auto& em = exp_meta[(size_t)l * hdr.num_experts + e];
                    em.byte_offset = (uint64_t)e * lay.total();
                    em.byte_size   = (uint32_t)lay.total();
                    em.k_w1        = 3;
                    em.k_w2        = 3;
                    em.codebook_id = (uint8_t)hdr.codebook_id;
                    em.flags       = 0;
                }
            }
            format_version = 1;
            loaded = true;
            return true;
        }

        if (std::memcmp(magic, "NCQTIP02", 8) == 0) {
            ifs.read(reinterpret_cast<char*>(&hdr2), sizeof(hdr2));
            if (!ifs || hdr2.version != 2 || (hdr2.trellis_L != 14 && hdr2.trellis_L != 16)) {
                err = "Unsupported .ncqtip v2 version/trellis config";
                return false;
            }
            if (hdr2.seq_len != 256 || hdr2.had_block_size != 128) {
                err = "Unsupported .ncqtip v2 seq_len/had_block_size (expected 256/128)";
                return false;
            }
            // Populate common v1 header view
            std::memcpy(hdr.magic, hdr2.magic, 8);
            hdr.version        = hdr2.version;
            hdr.codebook_id    = hdr2.default_cb_vram;
            hdr.trellis_L      = hdr2.trellis_L;
            hdr.trellis_K_x2   = 0; // mixed per-expert
            hdr.seq_len        = hdr2.seq_len;
            hdr.had_block_size = hdr2.had_block_size;
            hdr.rht_flags      = hdr2.rht_flags;
            hdr.num_moe_layers = hdr2.n_moe_layers;
            hdr.num_experts    = hdr2.n_experts;
            hdr.latent_dim     = hdr2.latent_dim;
            hdr.inter_dim      = hdr2.inter_dim;
            hdr.layer_mask     = hdr2.layer_mask;
            std::memcpy(hdr.source_sha256, hdr2.source_sha256, 32);

            if (hdr2.lut_table_offset > 0) {
                ifs.seekg(static_cast<std::streamoff>(hdr2.lut_table_offset));
                ifs.read(reinterpret_cast<char*>(lut), sizeof(lut));
                ifs.read(reinterpret_cast<char*>(lut_q4), sizeof(lut_q4));
                if (!ifs) { err = "Failed reading .ncqtip v2 LUT table"; return false; }
            }
            layer_offsets.assign(hdr2.n_moe_layers, 0);
            ifs.seekg(static_cast<std::streamoff>(hdr2.su_table_offset));
            ifs.read(reinterpret_cast<char*>(layer_offsets.data()),
                     static_cast<std::streamsize>(hdr2.n_moe_layers * sizeof(uint64_t)));
            if (!ifs) { err = "Failed reading .ncqtip v2 SU table"; return false; }

            exp_meta.resize((size_t)hdr2.n_moe_layers * hdr2.n_experts);
            ifs.seekg(static_cast<std::streamoff>(hdr2.exp_meta_offset));
            ifs.read(reinterpret_cast<char*>(exp_meta.data()),
                     static_cast<std::streamsize>(exp_meta.size() * sizeof(QtipV2ExpertMeta)));
            if (!ifs) { err = "Failed reading .ncqtip v2 expert metadata table"; return false; }

            // Validate metadata for present layers
            for (uint32_t l = 0; l < hdr2.n_moe_layers; ++l) {
                if (!((hdr2.layer_mask & (1u << l)) && layer_offsets[l] != 0)) continue;
                for (uint32_t e = 0; e < hdr2.n_experts; ++e) {
                    const auto& em = exp_meta[(size_t)l * hdr2.n_experts + e];
                    if ((em.k_w1 != 2 && em.k_w1 != 3) || (em.k_w2 != 2 && em.k_w2 != 3)) {
                        err = "Invalid k_w1/k_w2 in .ncqtip v2 layer " + std::to_string(l);
                        return false;
                    }
                    const auto lay = QtipExpertLayout::make((int)hdr2.inter_dim, (int)hdr2.latent_dim, em.k_w1, em.k_w2);
                    if (em.byte_size != lay.total()) {
                        err = "Mismatched byte_size in .ncqtip v2 layer " + std::to_string(l);
                        return false;
                    }
                }
            }
            format_version = 2;
            loaded = true;
            return true;
        }

        err = "Invalid .ncqtip magic in " + file_path;
        return false;
    }

    bool has_layer(int moe_ord) const noexcept {
        if (!loaded || moe_ord < 0 || moe_ord >= (int)layer_offsets.size()) return false;
        return ((hdr.layer_mask & (1u << moe_ord)) != 0u) && (layer_offsets[(size_t)moe_ord] != 0u);
    }

    const QtipV2ExpertMeta& expert_meta(int moe_ord, int e) const noexcept {
        return exp_meta[(size_t)moe_ord * hdr.num_experts + (size_t)e];
    }

    size_t layer_payload_bytes(int moe_ord) const noexcept {
        if (!has_layer(moe_ord)) return 0;
        size_t total = 0;
        for (uint32_t e = 0; e < hdr.num_experts; ++e) {
            total += (size_t)expert_meta(moe_ord, (int)e).byte_size;
        }
        return total;
    }

    // Legacy v1 read_layer (uniform K=3)
    bool read_layer(int moe_ord, std::vector<float>& su_w1, std::vector<float>& su_w2,
                    uint8_t* dst_experts, size_t dst_bytes, std::string& err) const {
        std::vector<size_t> offs;
        std::vector<QtipV2ExpertMeta> metas;
        return read_layer_any(moe_ord, su_w1, su_w2, dst_experts, dst_bytes, offs, metas, err);
    }

    // Unified v1/v2 layer loader: packs all E experts contiguously (256B-aligned) into dst_experts
    // and fills out_offs[e] (byte offset in dst_experts) & out_meta[e].
    bool read_layer_any(int moe_ord, std::vector<float>& su_w1, std::vector<float>& su_w2,
                        uint8_t* dst_experts, size_t dst_bytes,
                        std::vector<size_t>& out_offs,
                        std::vector<QtipV2ExpertMeta>& out_meta,
                        std::string& err) const {
        if (!has_layer(moe_ord)) {
            err = "Layer not present in .ncqtip sidecar";
            return false;
        }
        const uint32_t E = hdr.num_experts;
        const size_t need = layer_payload_bytes(moe_ord);
        if (dst_bytes < need) {
            err = "Destination buffer too small for .ncqtip layer";
            return false;
        }
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            err = "Cannot reopen .ncqtip sidecar: " + path;
            return false;
        }
        const uint64_t su_base = layer_offsets[(size_t)moe_ord];
        ifs.seekg(static_cast<std::streamoff>(su_base));
        su_w1.resize(hdr.latent_dim);
        su_w2.resize(hdr.inter_dim);
        ifs.read(reinterpret_cast<char*>(su_w1.data()), (std::streamsize)(hdr.latent_dim * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(su_w2.data()), (std::streamsize)(hdr.inter_dim * sizeof(float)));
        if (!ifs) { err = "Short read on .ncqtip SU vectors"; return false; }

        out_offs.resize(E);
        out_meta.resize(E);
        if (format_version == 1) {
            const auto lay = QtipExpertLayout::make((int)hdr.inter_dim, (int)hdr.latent_dim, 3, 3);
            for (uint32_t e = 0; e < E; ++e) {
                out_meta[e] = expert_meta(moe_ord, (int)e);
                out_offs[e] = (size_t)e * lay.total();
            }
            ifs.seekg(static_cast<std::streamoff>(su_base + QTIP_SU_PADDED_BYTES));
            ifs.read(reinterpret_cast<char*>(dst_experts), (std::streamsize)need);
            if (!ifs) { err = "Short read loading .ncqtip v1 layer " + std::to_string(moe_ord); return false; }
            return true;
        }

        // v2: check if experts are contiguous on disk (fast single sequential read!)
        bool contiguous = true;
        uint64_t first_off = expert_meta(moe_ord, 0).byte_offset;
        uint64_t cur_disk = first_off;
        size_t cur_mem = 0;
        for (uint32_t e = 0; e < E; ++e) {
            const auto& em = expert_meta(moe_ord, (int)e);
            out_meta[e] = em;
            out_offs[e] = cur_mem;
            if (em.byte_offset != cur_disk) contiguous = false;
            cur_disk += em.byte_size;
            cur_mem  += em.byte_size;
        }
        if (contiguous) {
            ifs.seekg(static_cast<std::streamoff>(hdr2.data_offset + first_off));
            ifs.read(reinterpret_cast<char*>(dst_experts), (std::streamsize)need);
            if (!ifs) { err = "Short read loading .ncqtip v2 contiguous layer " + std::to_string(moe_ord); return false; }
        } else {
            for (uint32_t e = 0; e < E; ++e) {
                const auto& em = out_meta[e];
                ifs.seekg(static_cast<std::streamoff>(hdr2.data_offset + em.byte_offset));
                ifs.read(reinterpret_cast<char*>(dst_experts + out_offs[e]), (std::streamsize)em.byte_size);
                if (!ifs) { err = "Short read loading .ncqtip v2 expert " + std::to_string(e); return false; }
            }
        }
        return true;
    }
};

} // namespace strata::nemochonk
