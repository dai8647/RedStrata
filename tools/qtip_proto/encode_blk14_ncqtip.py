# tools/qtip_proto/encode_blk14_ncqtip.py
# Encodes all 512 experts of blk.14 (MoE ordinal 9) from MXFP4 -> QTIP 3.0bit
# (L=14, K=3, V=1, T_seq=256, HYB_Q8, Empirical-Bayes Shrunk Block-Schur LDLQ + Output Gain Correction)
# Writes NCQTIP01 sidecar file and reports full 512-expert reconstruction & real blk.14 MoE output metrics.

import os
import sys
import time
import math
import struct
import ctypes
import hashlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qtip_requant_probe as qp
from collect_hessian import GgufReader, GGUF_SHARD1, OUT_DIR, bf16_round_np

MOE_ORDINAL_BLK14 = 9
L_BITS = 14
T_SEQ = 256
CODEBOOK_ID = 3  # HYB_Q8
CB_SCALE = 1.10
SIGMA_REG = 1.50


def compute_gguf_header_sha256(path: str) -> bytes:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(65536))
    return h.digest()


def build_schur_plan(H: np.ndarray, su: np.ndarray, t_seq: int, sigma_reg: float):
    K = H.shape[0]
    nb = K // t_seq
    Hrot = qp.rotate_hessian_had128(H, su).astype(np.float64)
    Hrot = 0.5 * (Hrot + Hrot.T) + sigma_reg * float(np.mean(np.diag(Hrot))) * np.eye(K)
    dws, Kmats = [None] * nb, [None] * nb
    for b in range(nb - 1, -1, -1):
        c0, c1 = b * t_seq, (b + 1) * t_seq
        dw = np.diag(Hrot[c0:c1, c0:c1]).astype(np.float32)
        dws[b] = np.ascontiguousarray(dw / max(float(np.mean(dw)), 1e-12))
        if b > 0:
            Kmats[b] = np.linalg.solve(Hrot[:c0, :c0], Hrot[:c0, c0:c1]).T.astype(np.float32)
    return dws, Kmats


def encode_matrix_schur(dll, W: np.ndarray, su: np.ndarray, dws, Kmats, lut: np.ndarray, L_b: int, t_seq: int):
    R, K = W.shape
    nb = K // t_seq
    words_per_seq = (t_seq * 3 + 31) // 32  # 24 for t_seq=256
    Wt = qp.apply_had128_right(W * su[None, :])
    row_rms = np.sqrt(np.mean(Wt * Wt, axis=1, keepdims=True) + 1e-12).astype(np.float32)

    W_work = Wt.copy()
    Wt_hat = np.empty_like(Wt)
    packed_blocks = np.empty((nb, R, words_per_seq), dtype=np.uint32)
    tot_ms = 0.0

    for b in range(nb - 1, -1, -1):
        c0, c1 = b * t_seq, (b + 1) * t_seq
        tgt = np.ascontiguousarray(W_work[:, c0:c1] / row_rms)
        p = np.empty((R, words_per_seq), dtype=np.uint32)
        r = np.empty((R, t_seq), dtype=np.float32)
        ms = ctypes.c_double(0.0)
        rc = dll.qtip_viterbi_encode_batch(
            tgt.ctypes.data, dws[b].ctypes.data, R, t_seq, L_b, 3, CODEBOOK_ID,
            lut.ctypes.data, p.ctypes.data, r.ctypes.data, ctypes.byref(ms)
        )
        assert rc == 0, f"Viterbi failed rc={rc}"
        tot_ms += ms.value
        packed_blocks[b] = p
        Wt_hat[:, c0:c1] = r * row_rms
        if b > 0:
            W_work[:, :c0] += (W_work[:, c0:c1] - Wt_hat[:, c0:c1]) @ Kmats[b]

    W_hat = qp.apply_had128_right(Wt_hat) * su[None, :]
    # Output Gain Correction (unweighted, zero overfitting, folded into per-row FP16 scale)
    gamma = np.clip(
        np.sum(W * W_hat, axis=1) / (np.sum(W_hat * W_hat, axis=1) + 1e-12),
        0.90, 1.10
    ).astype(np.float32)
    W_hat = W_hat * gamma[:, None]
    sv_fp16 = (row_rms[:, 0] * gamma).astype(np.float16)
    # Row-major packed: [R, nb * words_per_seq] -> [4096, 72] uint32 (288 B/row) or [768, 384] uint32 (1536 B/row)
    packed = np.ascontiguousarray(packed_blocks.transpose(1, 0, 2).reshape(R, nb * words_per_seq))
    return W_hat, packed, sv_fp16, tot_ms


def main():
    dll = qp.load_viterbi_dll()
    lut = (qp.make_gauss_lut(256) * CB_SCALE).astype(np.float32)

    cal = np.load(os.path.join(OUT_DIR, "blk14_calib.npz"))
    latent_in = cal["latent_in"]      # (512, 768)
    topk_ids  = cal["topk_ids"]       # (512, 10)
    topk_wts  = cal["topk_wts"]       # (512, 10)
    H_w1_layer = cal["H_w1_layer"]    # (768, 768)
    H_w2_layer = cal["H_w2_layer"]    # (4096, 4096)
    y_moe_ref  = cal["y_moe_ref"]     # (512, 768)
    T = int(cal["T"])

    rng = np.random.default_rng(20261219)
    su_w1 = rng.choice([-1.0, 1.0], size=768).astype(np.float32)
    su_w2 = rng.choice([-1.0, 1.0], size=4096).astype(np.float32)

    print("[encode_blk14] Precomputing Block-Schur LDLQ plans (sigma_reg=%.2f)..." % SIGMA_REG, flush=True)
    dws_w1, Kmats_w1 = build_schur_plan(H_w1_layer, su_w1, T_SEQ, SIGMA_REG)
    dws_w2, Kmats_w2 = build_schur_plan(H_w2_layer, su_w2, T_SEQ, SIGMA_REG)

    gd = GgufReader(GGUF_SHARD1)
    out_path = os.path.join(OUT_DIR, "blk14.ncqtip")

    # Header layout (4096 B reserved for header + LUT + index table)
    #   [0..107]     : NcQtipHeader (108 bytes)
    #   [1024..2047] : float lut[256] (1024 bytes)
    #   [2048..2279] : uint64_t layer_offsets[29] (232 bytes)
    #   [4096..]     : layer data (su_w1[768] + su_w2[4096] padded to 20480 B, then 512 experts * 2,369,024 B)
    LUT_OFFSET = 1024
    INDEX_OFFSET = 2048
    LAYER_DATA_OFFSET = 4096
    SU_PADDED_BYTES = 20480  # 3072 + 16384 = 19456 -> pad to 5 * 4096
    EXPERT_BYTES = 4096 * 288 + 4096 * 2 + 768 * 1536 + 768 * 2  # 2,369,024 B
    assert EXPERT_BYTES == 2369024

    sha256 = compute_gguf_header_sha256(GGUF_SHARD1)
    layer_mask = 1 << MOE_ORDINAL_BLK14
    rht_flags = (1 << 0) | (1 << 2) | (1 << 4)  # w1_in | w2_in | layer_shared_su
    header = struct.pack(
        "<8sIIIIIIIIIIIIIQQ32s",
        b"NCQTIP01",
        1,              # version
        CODEBOOK_ID,    # 3 = HYB_Q8
        L_BITS,         # 14
        6,              # K_x2 = 3.0 bpw
        T_SEQ,          # 256
        128,            # had_block_size
        rht_flags,
        29,             # num_moe_layers
        512,            # num_experts
        768,            # latent_dim
        4096,           # inter_dim
        layer_mask,
        0,              # reserved
        LUT_OFFSET,
        INDEX_OFFSET,
        sha256,
    )
    assert len(header) == 108, f"Header size {len(header)}"

    layer_offsets = [0] * 29
    layer_offsets[MOE_ORDINAL_BLK14] = LAYER_DATA_OFFSET

    # Map expert -> active token list for full 512-expert real MoE output fidelity check
    exp_toks = [[] for _ in range(512)]
    for t in range(T):
        for k in range(10):
            exp_toks[int(topk_ids[t, k])].append((t, float(topk_wts[t, k])))

    y_moe_qtip = np.zeros((T, 768), dtype=np.float32)
    w1_cos_all, w1_sqnr_all, w2_cos_all, w2_sqnr_all = [], [], [], []
    tot_gpu_ms = 0.0
    t_start = time.time()

    with open(out_path, "wb") as f:
        # Write 4096-byte header page
        page = bytearray(LAYER_DATA_OFFSET)
        page[0:len(header)] = header
        page[LUT_OFFSET:LUT_OFFSET + 1024] = lut.tobytes()
        page[INDEX_OFFSET:INDEX_OFFSET + 29 * 8] = struct.pack("<29Q", *layer_offsets)
        f.write(page)

        # Write layer SU vectors (padded to 20480 B)
        su_buf = bytearray(SU_PADDED_BYTES)
        su_buf[0:768 * 4] = su_w1.tobytes()
        su_buf[768 * 4:768 * 4 + 4096 * 4] = su_w2.tobytes()
        f.write(su_buf)

        for e in range(512):
            W1 = gd.read_mxfp4_expert("blk.14.ffn_up_exps.weight", e)
            W2 = gd.read_mxfp4_expert("blk.14.ffn_down_exps.weight", e)

            W1_hat, p1, sv1, ms1 = encode_matrix_schur(dll, W1, su_w1, dws_w1, Kmats_w1, lut, L_BITS, T_SEQ)
            W2_hat, p2, sv2, ms2 = encode_matrix_schur(dll, W2, su_w2, dws_w2, Kmats_w2, lut, L_BITS, T_SEQ)
            tot_gpu_ms += ms1 + ms2

            # Write exact expert record (2,369,024 B)
            f.write(p1.tobytes())
            f.write(sv1.tobytes())
            f.write(p2.tobytes())
            f.write(sv2.tobytes())

            _, c1, s1 = qp.weight_metrics(W1, W1_hat)
            _, c2, s2 = qp.weight_metrics(W2, W2_hat)
            w1_cos_all.append(c1); w1_sqnr_all.append(s1)
            w2_cos_all.append(c2); w2_sqnr_all.append(s2)

            if exp_toks[e]:
                t_idx = [x[0] for x in exp_toks[e]]
                wts = [x[1] for x in exp_toks[e]]
                h = latent_in[t_idx] @ W1_hat.T
                c = np.where(h > 0, bf16_round_np(16.0 * np.tanh(h / 16.0)), 0.0)
                a = np.where(c > 0, bf16_round_np(c * c), 0.0)
                out_e = a @ W2_hat.T
                for i_row, t_pos in enumerate(t_idx):
                    y_moe_qtip[t_pos] += wts[i_row] * out_e[i_row]

            if (e + 1) % 64 == 0:
                el = time.time() - t_start
                print(
                    f"  [{e+1:3d}/512] elapsed={el:5.1f}s | W1 cos={np.mean(w1_cos_all):.5f} ({np.mean(w1_sqnr_all):.2f} dB) | "
                    f"W2 cos={np.mean(w2_cos_all):.5f} ({np.mean(w2_sqnr_all):.2f} dB) | gpu_ms/exp={tot_gpu_ms/(e+1):.1f}",
                    flush=True
                )

    elapsed = time.time() - t_start
    # Full 512-expert blk.14 MoE layer output fidelity
    yr = y_moe_ref.astype(np.float64)
    yq = y_moe_qtip.astype(np.float64)
    out_cos = float(np.sum(yr * yq) / (np.linalg.norm(yr) * np.linalg.norm(yq) + 1e-30))
    rel_err = float(np.linalg.norm(yr - yq) / (np.linalg.norm(yr) + 1e-30))
    fsize = os.path.getsize(out_path)

    print("\n=== FULL blk.14 (512/512 experts) QTIP 3.0bit SUMMARY ===", flush=True)
    print(f"  File       : {out_path} ({fsize / (1024**3):.3f} GiB, {EXPERT_BYTES/1024:.1f} KiB/expert)", flush=True)
    print(f"  Wall time  : {elapsed:.1f}s ({elapsed/512*1000:.1f} ms/exp wall, {tot_gpu_ms/512:.1f} ms/exp GPU)", flush=True)
    print(f"  Projected  : 14,848 experts (all 29 MoE layers) = {elapsed/512*14848/3600:.2f} hours", flush=True)
    print(f"  W1 (4096x768)  mean cos={np.mean(w1_cos_all):.5f}, min={np.min(w1_cos_all):.5f}, SQNR={np.mean(w1_sqnr_all):.2f} dB", flush=True)
    print(f"  W2 (768x4096)  mean cos={np.mean(w2_cos_all):.5f}, min={np.min(w2_cos_all):.5f}, SQNR={np.mean(w2_sqnr_all):.2f} dB", flush=True)
    print(f"  blk.14 MoE Out cos={out_cos:.5f}, RelErr={rel_err:.4f} (over all T={T} tokens, 5120 expert evals)", flush=True)
    dll.qtip_viterbi_free_workspace()


if __name__ == "__main__":
    main()
