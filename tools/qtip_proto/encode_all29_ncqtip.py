# tools/qtip_proto/encode_all29_ncqtip.py
# Full 29-MoE-layer (14,848 experts) MXFP4 -> QTIP 3.0bit (.ncqtip "NCQTIP01") converter.
# Uses 64 KiB LDS FP16 L=14 Viterbi (232 ms/exp GPU), batched Block-Schur LDLQ (sigma_reg=1.50),
# orthogonal-domain Output Gain Correction, and real per-layer Hessians from taps_cal/block_XX_streams.bin.

import os
import sys
import glob
import time
import struct
import ctypes
import hashlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qtip_requant_probe as qp
from collect_hessian import GgufReader, dequant_mxfp4_raw, bf16_round_np, OUT_DIR

MODEL_DIR   = r"C:\Users\dai86\.lmstudio\models\synthetic0x\NemoChonk-Nano-95B-A7B-Heretic-GGUF"
OUT_NCQTIP  = os.path.join(MODEL_DIR, "NemoChonk-Nano-95B-A7B-Heretic-QTIP3-L14.ncqtip")
TAPS_DIR    = os.path.join(OUT_DIR, "taps_cal")

MOE_BLOCKS = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37, 40]
assert len(MOE_BLOCKS) == 29

L_BITS = 14
T_SEQ = 256
CODEBOOK_ID = 3  # HYB_Q8
CB_SCALE = 1.10
SIGMA_REG = 1.50
BATCH_EXP = 4    # batch 4 experts per GPU call (16,384 seqs for w1, 3,072 seqs for w2 -> saturates all 60 CUs)

LUT_OFFSET = 1024
INDEX_OFFSET = 2048
LAYER_DATA_OFFSET = 4096
SU_PADDED_BYTES = 20480
EXPERT_BYTES = 4096 * 288 + 4096 * 2 + 768 * 1536 + 768 * 2  # 2,369,024 B
LAYER_TOTAL_BYTES = SU_PADDED_BYTES + 512 * EXPERT_BYTES     # 1,212,960,768 B (exact 4096B multiple? pad to 4096B!)
LAYER_STRIDE_BYTES = ((LAYER_TOTAL_BYTES + 4095) // 4096) * 4096


class MultiGgufReader:
    def __init__(self, model_dir: str):
        self.shards = sorted(glob.glob(os.path.join(model_dir, "*.gguf")))
        assert len(self.shards) >= 1, f"No GGUF in {model_dir}"
        self.readers = [GgufReader(p) for p in self.shards]
        self.tmap = {}
        for r in self.readers:
            for name in r.tensors:
                self.tmap[name] = r

    def read_tensor_f32(self, name: str) -> np.ndarray:
        return self.tmap[name].read_tensor_f32(name)

    def read_mxfp4_experts_batch(self, name: str, e0: int, cnt: int) -> np.ndarray:
        """Read `cnt` contiguous experts [cnt, rows, cols] in one single sequential fread()."""
        r = self.tmap[name]
        dims, ttype, off = r.tensors[name]
        assert ttype == 39
        cols, rows, n_exp = int(dims[0]), int(dims[1]), int(dims[2])
        assert 0 <= e0 and e0 + cnt <= n_exp
        nb_per_exp = (rows * cols) // 32
        exp_bytes = nb_per_exp * 17
        with open(r.path, "rb") as f:
            f.seek(r.data_offset + off + e0 * exp_bytes)
            raw = np.frombuffer(f.read(cnt * exp_bytes), dtype=np.uint8).reshape(cnt * nb_per_exp, 17)
        return dequant_mxfp4_raw(raw).reshape(cnt, rows, cols)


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


def compute_layer_hessians(mg: MultiGgufReader, blk: int):
    """Fast exact per-layer H_w1 (768x768) and top-64-expert H_w2 (4096x4096) from taps_cal."""
    streams_path = os.path.join(TAPS_DIR, f"block_{blk - 1:02d}_streams.bin")
    if blk == 40 or not os.path.exists(streams_path):
        return None, None
    streams = np.fromfile(streams_path, dtype=np.float32)
    T = streams.size // (3 * 3072)
    streams = streams.reshape(T, 3, 3072)

    bp = f"blk.{blk}"
    hc_moe_read = mg.read_tensor_f32(f"{bp}.hc_moe_read.weight").reshape(3)
    pre_norm_w  = mg.read_tensor_f32(f"{bp}.ffn_pre_exp_norm.weight").reshape(3072)
    gate_w      = mg.read_tensor_f32(f"{bp}.ffn_gate_inp.weight")
    router_bias = mg.read_tensor_f32(f"{bp}.exp_probs_b.bias").reshape(512)
    down_proj_w = mg.read_tensor_f32(f"{bp}.ffn_latent_down.weight")

    factors = 1.0 / (1.0 + np.exp(-hc_moe_read))
    mixed = bf16_round_np(np.tensordot(streams, factors, axes=([1], [0])))
    inv_rms = 1.0 / np.sqrt(np.mean(mixed * mixed, axis=1, keepdims=True) + 1e-5)
    shortcut_in = bf16_round_np(mixed * inv_rms * pre_norm_w[None, :])

    router_logits = shortcut_in @ gate_w.T
    sig = 1.0 / (1.0 + np.exp(-router_logits))
    scores = sig + router_bias[None, :]
    topk_ids = np.argpartition(-scores, 10, axis=1)[:, :10]
    latent_in = bf16_round_np(shortcut_in @ down_proj_w.T)

    H_w1 = (latent_in.astype(np.float64).T @ latent_in.astype(np.float64)) / float(T)

    # Top-64 most active experts for fast, representative H_w2 (~4s/layer)
    counts = np.bincount(topk_ids.ravel(), minlength=512)
    top_e = np.argsort(-counts)[:64]
    exp_toks = {int(e): [] for e in top_e if counts[e] > 0}
    for t in range(T):
        for k in range(10):
            e = int(topk_ids[t, k])
            if e in exp_toks:
                exp_toks[e].append(t)

    H_w2 = np.zeros((4096, 4096), dtype=np.float64)
    n_tot = 0
    for e, t_idx in exp_toks.items():
        W1_e = mg.read_mxfp4_experts_batch(f"{bp}.ffn_up_exps.weight", e, 1)[0]
        h = latent_in[t_idx] @ W1_e.T
        c = np.where(h > 0.0, bf16_round_np(16.0 * np.tanh(h * (1.0 / 16.0))), 0.0)
        a = np.where(c > 0.0, bf16_round_np(c * c), 0.0).astype(np.float64)
        H_w2 += a.T @ a
        n_tot += a.shape[0]
    H_w2 /= float(max(n_tot, 1))
    return H_w1.astype(np.float32), H_w2.astype(np.float32)


def encode_batch_matrices(dll, W_batch: np.ndarray, su: np.ndarray, dws, Kmats, lut: np.ndarray):
    """
    Encode `B` matrices [B, R, K] in one batched GPU pipeline.
    Returns packed [B, R, K*3//32] uint32, sv_fp16 [B, R] float16, gpu_ms.
    Uses orthogonal-domain Output Gain Correction (0 inverse Hadamard needed!).
    """
    B, R, K = W_batch.shape
    BR = B * R
    nb = K // T_SEQ
    words_per_seq = (T_SEQ * 3 + 31) // 32  # 24

    # Incoherence RHT on all B*R rows at once
    Wt = qp.apply_had128_right(W_batch.reshape(BR, K) * su[None, :])
    row_rms = np.sqrt(np.mean(Wt * Wt, axis=1, keepdims=True) + 1e-12).astype(np.float32)
    packed_blocks = np.empty((nb, BR, words_per_seq), dtype=np.uint32)
    Wt_hat = np.empty_like(Wt)
    tot_ms = 0.0

    if dws is None:
        # Data-free (MTP layer): single giant GPU launch!
        tgt = np.ascontiguousarray((Wt / row_rms).reshape(BR, nb, T_SEQ).transpose(1, 0, 2).reshape(nb * BR, T_SEQ))
        p = np.empty((nb * BR, words_per_seq), dtype=np.uint32)
        r = np.empty((nb * BR, T_SEQ), dtype=np.float32)
        ms = ctypes.c_double(0.0)
        rc = dll.qtip_viterbi_encode_batch(
            tgt.ctypes.data, 0, nb * BR, T_SEQ, L_BITS, 3, CODEBOOK_ID,
            lut.ctypes.data, p.ctypes.data, r.ctypes.data, ctypes.byref(ms)
        )
        assert rc == 0, f"Viterbi failed rc={rc}"
        tot_ms = ms.value
        packed_blocks = p.reshape(nb, BR, words_per_seq)
        Wt_hat = r.reshape(nb, BR, T_SEQ).transpose(1, 0, 2).reshape(BR, K) * row_rms
    else:
        W_work = Wt.copy()
        for b in range(nb - 1, -1, -1):
            c0, c1 = b * T_SEQ, (b + 1) * T_SEQ
            tgt = np.ascontiguousarray(W_work[:, c0:c1] / row_rms)
            p = np.empty((BR, words_per_seq), dtype=np.uint32)
            r = np.empty((BR, T_SEQ), dtype=np.float32)
            ms = ctypes.c_double(0.0)
            rc = dll.qtip_viterbi_encode_batch(
                tgt.ctypes.data, dws[b].ctypes.data, BR, T_SEQ, L_BITS, 3, CODEBOOK_ID,
                lut.ctypes.data, p.ctypes.data, r.ctypes.data, ctypes.byref(ms)
            )
            assert rc == 0, f"Viterbi failed rc={rc}"
            tot_ms += ms.value
            packed_blocks[b] = p
            Wt_hat_b = r * row_rms
            Wt_hat[:, c0:c1] = Wt_hat_b
            if b > 0:
                W_work[:, :c0] += (W_work[:, c0:c1] - Wt_hat_b) @ Kmats[b]

    # Exact Output Gain Correction in orthogonal RHT domain (W.W_hat == Wt.Wt_hat!)
    num = np.sum(Wt * Wt_hat, axis=1)
    den = np.sum(Wt_hat * Wt_hat, axis=1) + 1e-12
    gamma = np.clip(num / den, 0.90, 1.10).astype(np.float32)
    sv_fp16 = (row_rms[:, 0] * gamma).astype(np.float16).reshape(B, R)

    # Global weight cosine in orthogonal domain (exact!)
    w_cos = float(np.sum(num * gamma) / (np.linalg.norm(Wt.astype(np.float64)) * np.linalg.norm((Wt_hat * gamma[:, None]).astype(np.float64)) + 1e-30))

    packed = np.ascontiguousarray(packed_blocks.transpose(1, 0, 2).reshape(B, R, nb * words_per_seq))
    return packed, sv_fp16, tot_ms, w_cos


def write_header_page(f, layer_mask: int, layer_offsets: list, lut: np.ndarray, sha256: bytes):
    rht_flags = (1 << 0) | (1 << 2) | (1 << 4)
    header = struct.pack(
        "<8sIIIIIIIIIIIIIQQ32s",
        b"NCQTIP01", 1, CODEBOOK_ID, L_BITS, 6, T_SEQ, 128, rht_flags,
        29, 512, 768, 4096, layer_mask, 0,
        LUT_OFFSET, INDEX_OFFSET, sha256
    )
    page = bytearray(LAYER_DATA_OFFSET)
    page[0:len(header)] = header
    page[LUT_OFFSET:LUT_OFFSET + 1024] = lut.tobytes()
    page[INDEX_OFFSET:INDEX_OFFSET + 29 * 8] = struct.pack("<29Q", *layer_offsets)
    f.seek(0)
    f.write(page)
    f.flush()


def main():
    dll = qp.load_viterbi_dll()
    mg = MultiGgufReader(MODEL_DIR)
    lut = (qp.make_gauss_lut(256) * CB_SCALE).astype(np.float32)
    sha256 = compute_gguf_header_sha256(mg.shards[0])

    # Resume support: inspect existing header if OUT_NCQTIP already exists
    layer_mask = 0
    layer_offsets = [0] * 29
    if os.path.exists(OUT_NCQTIP) and os.path.getsize(OUT_NCQTIP) >= LAYER_DATA_OFFSET:
        with open(OUT_NCQTIP, "rb") as f:
            hdr_raw = f.read(108)
            if hdr_raw[:8] == b"NCQTIP01":
                fields = struct.unpack("<8sIIIIIIIIIIIIIQQ32s", hdr_raw)
                layer_mask = int(fields[12])
                f.seek(INDEX_OFFSET)
                layer_offsets = list(struct.unpack("<29Q", f.read(29 * 8)))
                print(f"[encode_all29] Resuming existing sidecar: layer_mask=0x{layer_mask:08x}", flush=True)

    mode = "r+b" if os.path.exists(OUT_NCQTIP) and layer_mask != 0 else "w+b"
    t_all0 = time.time()
    done_now = 0

    with open(OUT_NCQTIP, mode) as f:
        if mode == "w+b":
            write_header_page(f, layer_mask, layer_offsets, lut, sha256)

        for ord_i, blk in enumerate(MOE_BLOCKS):
            if (layer_mask & (1 << ord_i)) != 0 and layer_offsets[ord_i] != 0:
                print(f"[ord {ord_i:2d}/28 | blk.{blk:2d}] Already encoded, skipping.", flush=True)
                continue

            t_l0 = time.time()
            rng = np.random.default_rng(20261219 + ord_i * 1009)
            su_w1 = rng.choice([-1.0, 1.0], size=768).astype(np.float32)
            su_w2 = rng.choice([-1.0, 1.0], size=4096).astype(np.float32)

            H_w1, H_w2 = compute_layer_hessians(mg, blk)
            if H_w1 is not None:
                dws_w1, Kmats_w1 = build_schur_plan(H_w1, su_w1, T_SEQ, SIGMA_REG)
                dws_w2, Kmats_w2 = build_schur_plan(H_w2, su_w2, T_SEQ, SIGMA_REG)
                cal_tag = "Schur"
            else:
                dws_w1 = Kmats_w1 = dws_w2 = Kmats_w2 = None
                cal_tag = "DF+Gain"
            t_cal = time.time() - t_l0

            layer_off = LAYER_DATA_OFFSET + ord_i * LAYER_STRIDE_BYTES
            f.seek(layer_off)
            su_buf = bytearray(SU_PADDED_BYTES)
            su_buf[0:768 * 4] = su_w1.tobytes()
            su_buf[768 * 4:768 * 4 + 4096 * 4] = su_w2.tobytes()
            f.write(su_buf)

            bp = f"blk.{blk}"
            gpu_ms_sum = 0.0
            c1_list, c2_list = [], []
            for e0 in range(0, 512, BATCH_EXP):
                W1_b = mg.read_mxfp4_experts_batch(f"{bp}.ffn_up_exps.weight", e0, BATCH_EXP)
                W2_b = mg.read_mxfp4_experts_batch(f"{bp}.ffn_down_exps.weight", e0, BATCH_EXP)
                p1, sv1, ms1, c1 = encode_batch_matrices(dll, W1_b, su_w1, dws_w1, Kmats_w1, lut)
                p2, sv2, ms2, c2 = encode_batch_matrices(dll, W2_b, su_w2, dws_w2, Kmats_w2, lut)
                gpu_ms_sum += ms1 + ms2
                c1_list.append(c1); c2_list.append(c2)
                for j in range(BATCH_EXP):
                    f.write(p1[j].tobytes())
                    f.write(sv1[j].tobytes())
                    f.write(p2[j].tobytes())
                    f.write(sv2[j].tobytes())

            # Pad to 4096B boundary
            pad = LAYER_STRIDE_BYTES - LAYER_TOTAL_BYTES
            if pad > 0:
                f.write(bytes(pad))

            layer_offsets[ord_i] = layer_off
            layer_mask |= (1 << ord_i)
            write_header_page(f, layer_mask, layer_offsets, lut, sha256)

            done_now += 1
            dt_l = time.time() - t_l0
            rem = 29 - bin(layer_mask).count("1")
            avg_l = (time.time() - t_all0) / done_now
            eta_min = (rem * avg_l) / 60.0
            print(
                f"[ord {ord_i:2d}/28 | blk.{blk:2d} | {cal_tag:7s}] {dt_l:5.1f}s (cal={t_cal:4.1f}s, gpu={gpu_ms_sum/512:5.1f}ms/exp) | "
                f"W1={np.mean(c1_list):.5f} W2={np.mean(c2_list):.5f} | ETA={eta_min:4.1f} min",
                flush=True
            )

    tot_min = (time.time() - t_all0) / 60.0
    fsize = os.path.getsize(OUT_NCQTIP) / (1024 ** 3)
    print(f"\n=== ALL 29 MoE LAYERS COMPLETE: {OUT_NCQTIP} ({fsize:.2f} GiB) in {tot_min:.1f} min ===", flush=True)
    dll.qtip_viterbi_free_workspace()


if __name__ == "__main__":
    main()
