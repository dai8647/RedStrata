// engine/src/nemochonk/nc_qtip_loader.hpp
// Sidecar .ncqtip ("NCQTIP01") reader & header validator for Phase 4 QTIP 3.0bit MoE experts.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace strata::nemochonk {

static constexpr uint32_t QTIP_CODEBOOK_1MAD_RDNA3 = 1;
static constexpr uint32_t QTIP_CODEBOOK_3INST      = 2;
static constexpr uint32_t QTIP_CODEBOOK_HYB_Q8     = 3;

static constexpr uint32_t QTIP_RHT_W1_IN           = (1u << 0);
static constexpr uint32_t QTIP_RHT_W1_OUT          = (1u << 1);
static constexpr uint32_t QTIP_RHT_W2_IN           = (1u << 2);
static constexpr uint32_t QTIP_RHT_W2_OUT          = (1u << 3);
static constexpr uint32_t QTIP_RHT_LAYER_SHARED_SU = (1u << 4);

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
#pragma pack(pop)
static_assert(sizeof(NcQtipHeader) == 108, "NcQtipHeader must be 108 bytes");

struct QtipExpertLayout {
    size_t w1_trellis = 0; // inter * (latent * 3 / 8) = 4096 * 288 = 1,179,648 B
    size_t w1_sv      = 0; // inter * 2                = 8,192 B
    size_t w2_trellis = 0; // latent * (inter * 3 / 8) = 768 * 1536 = 1,179,648 B
    size_t w2_sv      = 0; // latent * 2               = 1,536 B

    static QtipExpertLayout make(int inter, int latent) noexcept {
        QtipExpertLayout l;
        l.w1_trellis = (size_t)inter  * ((size_t)latent * 3 / 8);
        l.w1_sv      = (size_t)inter  * 2;
        l.w2_trellis = (size_t)latent * ((size_t)inter  * 3 / 8);
        l.w2_sv      = (size_t)latent * 2;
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
    NcQtipHeader hdr{};
    float lut[256] = {};
    std::vector<uint64_t> layer_offsets;
    bool loaded = false;

    bool open(const std::string& file_path, std::string& err) {
        path = file_path;
        std::ifstream ifs(file_path, std::ios::binary);
        if (!ifs) {
            err = "Cannot open .ncqtip sidecar: " + file_path;
            return false;
        }
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs || std::memcmp(hdr.magic, "NCQTIP01", 8) != 0) {
            err = "Invalid .ncqtip magic in " + file_path;
            return false;
        }
        if (hdr.version != 1 || hdr.trellis_K_x2 != 6 || (hdr.trellis_L != 14 && hdr.trellis_L != 16)) {
            err = "Unsupported .ncqtip version/trellis config";
            return false;
        }
        if (hdr.seq_len != 256 || hdr.had_block_size != 128) {
            err = "Unsupported .ncqtip seq_len/had_block_size (expected 256/128)";
            return false;
        }
        if (hdr.lut_offset > 0) {
            ifs.seekg(static_cast<std::streamoff>(hdr.lut_offset));
            ifs.read(reinterpret_cast<char*>(lut), sizeof(lut));
            if (!ifs) {
                err = "Failed reading .ncqtip LUT";
                return false;
            }
        }
        layer_offsets.assign(hdr.num_moe_layers, 0);
        ifs.seekg(static_cast<std::streamoff>(hdr.index_offset));
        ifs.read(reinterpret_cast<char*>(layer_offsets.data()),
                 static_cast<std::streamsize>(hdr.num_moe_layers * sizeof(uint64_t)));
        if (!ifs) {
            err = "Failed reading .ncqtip layer index";
            return false;
        }
        loaded = true;
        return true;
    }

    bool has_layer(int moe_ord) const noexcept {
        if (!loaded || moe_ord < 0 || moe_ord >= (int)layer_offsets.size()) return false;
        return ((hdr.layer_mask & (1u << moe_ord)) != 0u) && (layer_offsets[(size_t)moe_ord] != 0u);
    }

    // Read layer-shared su_w1[latent], su_w2[inter], and all 512 experts into dst_experts (size = num_experts * layout.total()).
    bool read_layer(int moe_ord, std::vector<float>& su_w1, std::vector<float>& su_w2,
                    uint8_t* dst_experts, size_t dst_bytes, std::string& err) const {
        if (!has_layer(moe_ord)) {
            err = "Layer not present in .ncqtip sidecar";
            return false;
        }
        const auto lay = QtipExpertLayout::make((int)hdr.inter_dim, (int)hdr.latent_dim);
        const size_t need = (size_t)hdr.num_experts * lay.total();
        if (dst_bytes < need) {
            err = "Destination buffer too small for .ncqtip layer";
            return false;
        }
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            err = "Cannot reopen .ncqtip sidecar: " + path;
            return false;
        }
        const uint64_t base = layer_offsets[(size_t)moe_ord];
        ifs.seekg(static_cast<std::streamoff>(base));
        su_w1.resize(hdr.latent_dim);
        su_w2.resize(hdr.inter_dim);
        ifs.read(reinterpret_cast<char*>(su_w1.data()), (std::streamsize)(hdr.latent_dim * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(su_w2.data()), (std::streamsize)(hdr.inter_dim * sizeof(float)));
        ifs.seekg(static_cast<std::streamoff>(base + QTIP_SU_PADDED_BYTES));
        ifs.read(reinterpret_cast<char*>(dst_experts), (std::streamsize)need);
        if (!ifs) {
            err = "Short read loading .ncqtip layer " + std::to_string(moe_ord);
            return false;
        }
        return true;
    }
};

} // namespace strata::nemochonk
