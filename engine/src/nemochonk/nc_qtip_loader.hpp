// engine/src/nemochonk/nc_qtip_loader.hpp
// Sidecar .ncqtip ("NCQTIP01" v1 and "NCQTIP02" v2 mixed-precision 2.0/2.5/3.0bit) reader & validator.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

// ============================================================================
// Phase 3 Step 9: PRQuant Runtime Input Gather Manifest (arXiv:2609.22106)
// Loads JSON or compact binary ("PRQMXFP4") manifests emitted by prquant_mxfp4.py
// describing channel permutation (perm_idx) and tail channel duplication (tail_src_idx)
// for C -> C+k extended single-GEMM MXFP4 execution.
// ============================================================================
struct PrQuantSpec {
    std::string name;                  // Tensor/layer identifier (e.g. "blk.10.ffn_gate_exps.e42")
    int orig_cols = 0;                 // C
    int ext_cols = 0;                  // C + k (multiple of 32 for MXFP4)
    std::vector<int32_t> perm_idx;     // Optional length C permutation (empty => identity 0..C-1)
    std::vector<int32_t> tail_src_idx; // Length k source channel indices in [-1, C) (-1 => zero pad)

    int tail_k() const noexcept { return (int)tail_src_idx.size(); }

    bool validate(std::string& err) const {
        if (orig_cols <= 0) { err = "PRQuant orig_cols must be > 0"; return false; }
        const int k = (int)tail_src_idx.size();
        if (ext_cols != orig_cols + k) {
            err = "PRQuant ext_cols (" + std::to_string(ext_cols) + ") != orig_cols + k (" +
                  std::to_string(orig_cols + k) + ")";
            return false;
        }
        if ((ext_cols % 32) != 0) {
            err = "PRQuant ext_cols (" + std::to_string(ext_cols) + ") must be a multiple of 32 for MXFP4";
            return false;
        }
        if (!perm_idx.empty()) {
            if ((int)perm_idx.size() != orig_cols) {
                err = "PRQuant perm_idx size mismatch";
                return false;
            }
            for (int32_t idx : perm_idx) {
                if (idx < 0 || idx >= orig_cols) {
                    err = "PRQuant perm_idx out of range";
                    return false;
                }
            }
        }
        for (int32_t idx : tail_src_idx) {
            if (idx < -1 || idx >= orig_cols) {
                err = "PRQuant tail_src_idx out of range";
                return false;
            }
        }
        return true;
    }
};

class PrQuantManifest {
public:
    std::string path;
    std::vector<PrQuantSpec> specs;
    bool loaded = false;

    bool empty() const noexcept { return !loaded || specs.empty(); }

    const PrQuantSpec* find(const std::string& key) const noexcept {
        for (const auto& s : specs) {
            if (s.name == key) return &s;
        }
        return nullptr;
    }

    // Write compact binary manifest ("PRQMXFP4", version=1) for fast loading & tests
    bool save_binary(const std::string& file_path, std::string& err) const {
        std::ofstream ofs(file_path, std::ios::binary);
        if (!ofs) { err = "Cannot create PRQuant binary manifest: " + file_path; return false; }
        const char magic[8] = {'P','R','Q','M','X','F','P','4'};
        const uint32_t ver = 1u;
        const uint32_t n = (uint32_t)specs.size();
        ofs.write(magic, 8);
        ofs.write(reinterpret_cast<const char*>(&ver), 4);
        ofs.write(reinterpret_cast<const char*>(&n), 4);
        for (const auto& s : specs) {
            const uint32_t nlen = (uint32_t)s.name.size();
            const uint32_t oc = (uint32_t)s.orig_cols;
            const uint32_t ec = (uint32_t)s.ext_cols;
            const uint32_t plen = (uint32_t)s.perm_idx.size();
            const uint32_t tlen = (uint32_t)s.tail_src_idx.size();
            ofs.write(reinterpret_cast<const char*>(&nlen), 4);
            if (nlen) ofs.write(s.name.data(), nlen);
            ofs.write(reinterpret_cast<const char*>(&oc), 4);
            ofs.write(reinterpret_cast<const char*>(&ec), 4);
            ofs.write(reinterpret_cast<const char*>(&plen), 4);
            ofs.write(reinterpret_cast<const char*>(&tlen), 4);
            if (plen) ofs.write(reinterpret_cast<const char*>(s.perm_idx.data()), (std::streamsize)(plen * sizeof(int32_t)));
            if (tlen) ofs.write(reinterpret_cast<const char*>(s.tail_src_idx.data()), (std::streamsize)(tlen * sizeof(int32_t)));
        }
        if (!ofs) { err = "Write error saving PRQuant binary manifest"; return false; }
        return true;
    }

    bool open(const std::string& file_path, std::string& err) {
        specs.clear();
        loaded = false;
        path = file_path;
        std::ifstream ifs(file_path, std::ios::binary);
        if (!ifs) { err = "Cannot open PRQuant manifest: " + file_path; return false; }
        std::string data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (data.size() < 2) { err = "Empty PRQuant manifest: " + file_path; return false; }

        if (data.size() >= 16 && std::memcmp(data.data(), "PRQMXFP4", 8) == 0) {
            return parse_binary(data, err);
        }
        return parse_json(data, err);
    }

private:
    bool parse_binary(const std::string& data, std::string& err) {
        size_t off = 8;
        auto rd = [&](void* dst, size_t n) -> bool {
            if (off + n > data.size()) return false;
            std::memcpy(dst, data.data() + off, n);
            off += n;
            return true;
        };
        uint32_t ver = 0, n = 0;
        if (!rd(&ver, 4) || !rd(&n, 4) || ver != 1u) {
            err = "Unsupported PRQuant binary manifest version";
            return false;
        }
        specs.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            PrQuantSpec s;
            uint32_t nlen = 0, oc = 0, ec = 0, plen = 0, tlen = 0;
            if (!rd(&nlen, 4)) { err = "Truncated PRQuant binary entry name len"; return false; }
            s.name.resize(nlen);
            if (nlen && !rd(&s.name[0], nlen)) { err = "Truncated PRQuant binary entry name"; return false; }
            if (!rd(&oc, 4) || !rd(&ec, 4) || !rd(&plen, 4) || !rd(&tlen, 4)) {
                err = "Truncated PRQuant binary entry header";
                return false;
            }
            s.orig_cols = (int)oc;
            s.ext_cols = (int)ec;
            s.perm_idx.resize(plen);
            s.tail_src_idx.resize(tlen);
            if (plen && !rd(s.perm_idx.data(), plen * sizeof(int32_t))) { err = "Truncated perm_idx"; return false; }
            if (tlen && !rd(s.tail_src_idx.data(), tlen * sizeof(int32_t))) { err = "Truncated tail_src_idx"; return false; }
            if (!s.validate(err)) return false;
            specs.push_back(std::move(s));
        }
        loaded = true;
        return true;
    }

    // Zero-dependency JSON parser for prquant_mxfp4.py output:
    // Supports either a single spec object {"orig_cols":C,"ext_cols":C+k,"perm_idx":[...],"tail_src_idx":[...]}
    // or a container {"entries": [ ... ]} / {"layers": [ ... ]} / {"tensors": { "name": { ... } }}.
    bool parse_json(const std::string& s, std::string& err) {
        size_t i = 0;
        auto ws = [&]() {
            while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
        };
        auto match = [&](char c) -> bool {
            ws();
            if (i < s.size() && s[i] == c) { ++i; return true; }
            return false;
        };
        auto parse_str = [&](std::string& out) -> bool {
            ws();
            if (i >= s.size() || s[i] != '"') return false;
            ++i;
            out.clear();
            while (i < s.size() && s[i] != '"') {
                if (s[i] == '\\' && i + 1 < s.size()) { ++i; }
                out.push_back(s[i++]);
            }
            if (i >= s.size()) return false;
            ++i;
            return true;
        };
        auto parse_int = [&](int32_t& out) -> bool {
            ws();
            size_t st = i;
            if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            if (i == st) return false;
            out = (int32_t)std::strtol(s.substr(st, i - st).c_str(), nullptr, 10);
            return true;
        };
        auto parse_int_arr = [&](std::vector<int32_t>& arr) -> bool {
            arr.clear();
            if (!match('[')) return false;
            if (match(']')) return true;
            while (true) {
                int32_t v = 0;
                if (!parse_int(v)) return false;
                arr.push_back(v);
                if (match(',')) continue;
                return match(']');
            }
        };
        auto skip_val = [&]() -> bool {
            ws();
            if (i >= s.size()) return false;
            if (s[i] == '"') { std::string tmp; return parse_str(tmp); }
            if (s[i] == '{' || s[i] == '[') {
                char op = s[i], cl = (op == '{') ? '}' : ']';
                int depth = 0;
                bool ins = false;
                while (i < s.size()) {
                    char ch = s[i++];
                    if (ins) {
                        if (ch == '\\' && i < s.size()) { ++i; continue; }
                        if (ch == '"') ins = false;
                    } else {
                        if (ch == '"') ins = true;
                        else if (ch == op) ++depth;
                        else if (ch == cl && --depth == 0) return true;
                    }
                }
                return false;
            }
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
                   s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') ++i;
            return true;
        };

        auto parse_spec_obj = [&](PrQuantSpec& sp) -> bool {
            if (!match('{')) return false;
            if (match('}')) return true;
            while (true) {
                std::string k;
                if (!parse_str(k) || !match(':')) return false;
                int32_t iv = 0;
                std::string sv;
                if ((k == "name" || k == "tensor" || k == "layer") && parse_str(sv)) {
                    sp.name = sv;
                } else if ((k == "orig_cols" || k == "C" || k == "in_features") && parse_int(iv)) {
                    sp.orig_cols = iv;
                } else if ((k == "ext_cols" || k == "C_ext" || k == "out_cols") && parse_int(iv)) {
                    sp.ext_cols = iv;
                } else if (k == "perm_idx" && parse_int_arr(sp.perm_idx)) {
                } else if (k == "tail_src_idx" && parse_int_arr(sp.tail_src_idx)) {
                } else {
                    if (!skip_val()) return false;
                }
                if (match(',')) continue;
                if (!match('}')) return false;
                if (sp.ext_cols == 0 && sp.orig_cols > 0) {
                    sp.ext_cols = sp.orig_cols + (int)sp.tail_src_idx.size();
                }
                return true;
            }
        };

        ws();
        if (!match('{')) { err = "PRQuant JSON manifest must start with '{'"; return false; }
        PrQuantSpec root_spec;
        bool has_root_fields = false;
        if (!match('}')) {
            while (true) {
                std::string k;
                if (!parse_str(k) || !match(':')) { err = "Malformed PRQuant JSON key"; return false; }
                ws();
                if ((k == "entries" || k == "layers" || k == "specs") && i < s.size() && s[i] == '[') {
                    ++i;
                    if (!match(']')) {
                        while (true) {
                            PrQuantSpec sp;
                            if (!parse_spec_obj(sp)) { err = "Malformed PRQuant JSON entry"; return false; }
                            if (!sp.validate(err)) return false;
                            specs.push_back(std::move(sp));
                            if (match(',')) continue;
                            if (!match(']')) { err = "Expected ']' in PRQuant JSON array"; return false; }
                            break;
                        }
                    }
                } else if (k == "tensors" && i < s.size() && s[i] == '{') {
                    ++i;
                    if (!match('}')) {
                        while (true) {
                            std::string tname;
                            if (!parse_str(tname) || !match(':')) { err = "Malformed tensors map"; return false; }
                            PrQuantSpec sp;
                            if (!parse_spec_obj(sp)) { err = "Malformed tensor spec"; return false; }
                            if (sp.name.empty()) sp.name = tname;
                            if (!sp.validate(err)) return false;
                            specs.push_back(std::move(sp));
                            if (match(',')) continue;
                            if (!match('}')) { err = "Expected '}' in tensors map"; return false; }
                            break;
                        }
                    }
                } else if (k == "name" || k == "tensor") {
                    if (!parse_str(root_spec.name)) { err = "Bad string"; return false; }
                } else if (k == "orig_cols" || k == "C" || k == "in_features") {
                    int32_t iv = 0;
                    if (!parse_int(iv)) { err = "Bad orig_cols"; return false; }
                    root_spec.orig_cols = iv;
                    has_root_fields = true;
                } else if (k == "ext_cols" || k == "C_ext") {
                    int32_t iv = 0;
                    if (!parse_int(iv)) { err = "Bad ext_cols"; return false; }
                    root_spec.ext_cols = iv;
                    has_root_fields = true;
                } else if (k == "perm_idx") {
                    if (!parse_int_arr(root_spec.perm_idx)) { err = "Bad perm_idx"; return false; }
                    has_root_fields = true;
                } else if (k == "tail_src_idx") {
                    if (!parse_int_arr(root_spec.tail_src_idx)) { err = "Bad tail_src_idx"; return false; }
                    has_root_fields = true;
                } else {
                    if (!skip_val()) { err = "Failed to skip JSON field " + k; return false; }
                }
                if (match(',')) continue;
                if (!match('}')) { err = "Expected '}' at end of PRQuant JSON"; return false; }
                break;
            }
        }
        if (specs.empty() && has_root_fields) {
            if (root_spec.ext_cols == 0 && root_spec.orig_cols > 0) {
                root_spec.ext_cols = root_spec.orig_cols + (int)root_spec.tail_src_idx.size();
            }
            if (!root_spec.validate(err)) return false;
            specs.push_back(std::move(root_spec));
        }
        if (specs.empty()) {
            err = "PRQuant manifest contains no entries";
            return false;
        }
        loaded = true;
        return true;
    }
};

} // namespace strata::nemochonk
