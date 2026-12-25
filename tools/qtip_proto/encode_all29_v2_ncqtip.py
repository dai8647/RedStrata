# tools/qtip_proto/encode_all29_v2_ncqtip.py
# Full 29-MoE-layer (14,848 experts) Plan C 3-Tier Mixed-Precision .ncqtip v2 ("NCQTIP02") converter:
#   - Protected 4 layers (blk.3, blk.4, blk.37, blk.40[draft]):
#       512/512 = K=3 HYB_Q8(3) [copied bit-exact from existing QTIP3-L14.ncqtip]
#   - Other 25 trunk layers (ord 2..26):
#       Tier-1 (Top-32 prior)       : K=3 HYB_Q8(3) s=1.10 [VRAM_PREFERRED, copied bit-exact from QTIP3-L14]
#       Tier-2 (Prior ranks 32..159): K=2 HYB_Q8(3) s=1.00 (folded into shared lut_q8*1.10, VRAM quality!)
#       Tier-3 (Prior ranks 160..511): K=2 HYB_Q4(5) s=1.00 (Zen 3 AVX2 vpermps, zero vpgatherdps!)
# Total size: ~23.8 GiB (vs 32.76 GiB QTIP3, 46.22 GiB MXFP4).
# Encodes only 12,000 K=2 experts (~42 min on RX 7800 XT), with per-layer resume support.

import os
import re
import sys
import time
import struct
import ctypes
import subprocess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qtip_requant_probe as qp
from collect_hessian import CALIB_PROMPT, OUT_DIR, ENGINE_EXE, LIB_DIR_1, LIB_DIR_2, TENSILE_DIR
from encode_all29_ncqtip import (
    MODEL_DIR, MOE_BLOCKS, MultiGgufReader,
    compute_gguf_header_sha256, build_schur_plan, compute_layer_hessians,
)

PRIOR_HPP      = r"C:\Users\dai86\Strata-nemochonk-lab\engine\src\nemochonk\nc_gguf_prior.hpp"
SRC_QTIP3_PATH = os.path.join(MODEL_DIR, "NemoChonk-Nano-95B-A7B-Heretic-QTIP3-L14.ncqtip")
OUT_QTIP2_PATH = os.path.join(MODEL_DIR, "NemoChonk-Nano-95B-A7B-Heretic-QTIPv2-L14.ncqtip")
TAPS_DIR       = os.path.join(OUT_DIR, "taps_cal")

PROTECTED_ORDS = {0, 1, 27, 28}  # blk.3, blk.4, blk.37, blk.40 (MTP draft)
TIER1_TOP_K    = 32              # Top-32 prior = K=3 HYB_Q8 (VRAM_PREFERRED)
TIER2_END_K    = 160             # Ranks 32..159 (128 experts) = K=2 HYB_Q8 (VRAM Tier-2)
# Ranks 160..511 (352 experts) = K=2 HYB_Q4 (RAM cold CPU AVX2 vpermps)

L_BITS          = 14
T_SEQ           = 256
BATCH_EXP       = 4
SU_PADDED_BYTES = 20480
EXPERT_BYTES_K3 = 2369024
EXPERT_BYTES_K2 = 1582592

N_LAY    = 29
N_EXP    = 512
LUT_OFF  = 256
SU_TBL   = 2048
META_OFF = 4096
DATA_OFF = 4096 + ((N_LAY * N_EXP * 16 + 4095) // 4096) * 4096  # 245,760

V1_LUT_OFFSET = 1024
V1_INDEX_OFFSET = 2048


def load_prior_table():
    txt = open(PRIOR_HPP, "r", encoding="utf-8").read()
    m = re.search(r"kNemoChonkPriorU16\[[^\]]*\]\s*=\s*\{([^}]+)\}", txt, re.S)
    assert m, "Could not parse kNemoChonkPriorU16"
    nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
    assert len(nums) == 28 * 512
    return np.array(nums, dtype=np.uint16).reshape(28, 512)


def ensure_taps_cal(gguf_shard1: str):
    if os.path.exists(os.path.join(TAPS_DIR, "block_02_streams.bin")) and \
       os.path.exists(os.path.join(TAPS_DIR, "block_35_streams.bin")):
        print(f"[taps_cal] Reusing existing calibration taps in {TAPS_DIR}", flush=True)
        return
    os.makedirs(TAPS_DIR, exist_ok=True)
    prompt_path = os.path.join(TAPS_DIR, "calib_prompt.txt")
    with open(prompt_path, "w", encoding="utf-8") as f:
        f.write(CALIB_PROMPT)
    env = os.environ.copy()
    env["PATH"] = f"{LIB_DIR_1};{LIB_DIR_2};" + env.get("PATH", "")
    env["ROCBLAS_TENSILE_LIBPATH"] = TENSILE_DIR
    cmd = [
        ENGINE_EXE,
        "--model", gguf_shard1,
        "--ctx", "2048",
        "--dense-quant", "q6all",
        "--stable",
        "--tp-wy", "1",
        "--placement", "split",
        "--split-fast",
        "--cpu-q8",
        "--cpu-threads", "6",
        "--chunk", "512",
        "--vram-reserve-gb", "3.0",
        "--gpus", "1",
        "--gen", "0",
        "--prompt", CALIB_PROMPT,
        "--dump-taps", TAPS_DIR,
    ]
    print(f"[taps_cal] Dumping all-layer calibration streams to {TAPS_DIR}...", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        print(p.stdout[-1500:])
        print(p.stderr[-1500:])
        raise RuntimeError(f"--dump-taps failed rc={p.returncode}")
    print(f"[taps_cal] Done in {time.time() - t0:.1f}s", flush=True)


def read_v1_header_and_layer(src_path: str):
    with open(src_path, "rb") as f:
        hdr = f.read(108)
        assert hdr[:8] == b"NCQTIP01", f"Bad v1 magic in {src_path}"
        f.seek(V1_LUT_OFFSET)
        lut_q8 = np.frombuffer(f.read(1024), dtype=np.float32).copy()
        f.seek(V1_INDEX_OFFSET)
        v1_offs = list(struct.unpack("<29Q", f.read(29 * 8)))
    return lut_q8, v1_offs


def read_v1_layer_su_and_experts(f_v1, v1_off: int, expert_ids: list):
    f_v1.seek(v1_off)
    su_w1 = np.frombuffer(f_v1.read(768 * 4), dtype=np.float32).copy()
    su_w2 = np.frombuffer(f_v1.read(4096 * 4), dtype=np.float32).copy()
    exps = {}
    base = v1_off + SU_PADDED_BYTES
    if len(expert_ids) == 512:
        f_v1.seek(base)
        blob = f_v1.read(512 * EXPERT_BYTES_K3)
        for e in range(512):
            exps[e] = blob[e * EXPERT_BYTES_K3 : (e + 1) * EXPERT_BYTES_K3]
    else:
        for e in expert_ids:
            f_v1.seek(base + e * EXPERT_BYTES_K3)
            exps[e] = f_v1.read(EXPERT_BYTES_K3)
    return su_w1, su_w2, exps


def encode_batch_k2(dll, W_batch: np.ndarray, su: np.ndarray, dws, Kmats,
                    lut: np.ndarray, cb_id: int, lut_scale_ratio: float):
    """
    Encode B matrices [B, R, K] at K=2.
    lut_scale_ratio = desired_eff_scale / actual_lut_scale (e.g., 1.00 / 1.10 for HYB_Q8, 1.00 for HYB_Q4).
    Folding into scale_eff makes Viterbi & reconstruction mathematically identical to effective scale 1.00!
    """
    B, R, K = W_batch.shape
    BR = B * R
    nb = K // T_SEQ
    wps = 16  # 256 * 2 / 32

    Wt = qp.apply_had128_right(W_batch.reshape(BR, K) * su[None, :])
    row_rms = np.sqrt(np.mean(Wt * Wt, axis=1, keepdims=True) + 1e-12).astype(np.float32)
    scale_eff = (row_rms * lut_scale_ratio).astype(np.float32)

    W_work = Wt.copy()
    Wt_hat = np.empty_like(Wt)
    packed_blocks = np.empty((nb, BR, wps), dtype=np.uint32)
    tot_ms = 0.0

    for b in range(nb - 1, -1, -1):
        c0, c1 = b * T_SEQ, (b + 1) * T_SEQ
        tgt = np.ascontiguousarray(W_work[:, c0:c1] / scale_eff)
        p = np.empty((BR, wps), dtype=np.uint32)
        r = np.empty((BR, T_SEQ), dtype=np.float32)
        ms = ctypes.c_double(0.0)
        rc = dll.qtip_viterbi_encode_batch(
            tgt.ctypes.data, dws[b].ctypes.data, BR, T_SEQ, L_BITS, 2, cb_id,
            lut.ctypes.data, p.ctypes.data, r.ctypes.data, ctypes.byref(ms)
        )
        assert rc == 0, f"Viterbi K=2 failed rc={rc}"
        tot_ms += ms.value
        packed_blocks[b] = p
        Wt_hat_b = r * scale_eff
        Wt_hat[:, c0:c1] = Wt_hat_b
        if b > 0:
            W_work[:, :c0] += (W_work[:, c0:c1] - Wt_hat_b) @ Kmats[b]

    num = np.sum(Wt * Wt_hat, axis=1)
    den = np.sum(Wt_hat * Wt_hat, axis=1) + 1e-12
    gamma = np.clip(num / den, 0.88, 1.15).astype(np.float32)
    sv_fp16 = (scale_eff[:, 0] * gamma).astype(np.float16).reshape(B, R)
    w_cos = float(np.sum(num * gamma) / (np.linalg.norm(Wt.astype(np.float64)) * np.linalg.norm((Wt_hat * gamma[:, None]).astype(np.float64)) + 1e-30))
    packed = np.ascontiguousarray(packed_blocks.transpose(1, 0, 2).reshape(B, R, nb * wps))
    return packed, sv_fp16, tot_ms, w_cos


def layer_plan_bytes(ord_i: int) -> int:
    if ord_i in PROTECTED_ORDS:
        raw = SU_PADDED_BYTES + 512 * EXPERT_BYTES_K3
    else:
        raw = SU_PADDED_BYTES + TIER1_TOP_K * EXPERT_BYTES_K3 + (512 - TIER1_TOP_K) * EXPERT_BYTES_K2
    return ((raw + 4095) // 4096) * 4096


def write_v2_header(f, layer_mask: int, su_offsets: list, meta_table: bytearray,
                    lut_q8: np.ndarray, lut_q4: np.ndarray, sha256: bytes):
    hdr = struct.pack(
        "<8sIIIIIIIIIIIIIQQQQ32s4s",
        b"NCQTIP02", 2, N_LAY, N_EXP, 768, 4096, T_SEQ, 128, L_BITS, 0x15,
        3, 5, layer_mask, 0,
        LUT_OFF, META_OFF, SU_TBL, DATA_OFF, sha256, b"\x00\x00\x00\x00",
    )
    assert len(hdr) == 128
    head_buf = bytearray(DATA_OFF)
    head_buf[0:128] = hdr
    head_buf[LUT_OFF:LUT_OFF + 1024] = lut_q8.tobytes()
    head_buf[LUT_OFF + 1024:LUT_OFF + 1088] = lut_q4.tobytes()
    head_buf[SU_TBL:SU_TBL + N_LAY * 8] = struct.pack(f"<{N_LAY}Q", *su_offsets)
    head_buf[META_OFF:META_OFF + len(meta_table)] = meta_table
    f.seek(0)
    f.write(head_buf)
    f.flush()


def main():
    assert os.path.exists(SRC_QTIP3_PATH), f"Missing source QTIP3 sidecar: {SRC_QTIP3_PATH}"
    mg = MultiGgufReader(MODEL_DIR)
    ensure_taps_cal(mg.shards[0])

    dll = qp.load_viterbi_dll()
    prior_tbl = load_prior_table()
    lut_q8, v1_offs = read_v1_header_and_layer(SRC_QTIP3_PATH)
    lut_q4 = (qp.make_gauss_lut(16) * 1.00).astype(np.float32)
    sha256 = compute_gguf_header_sha256(mg.shards[0])

    # Precompute deterministic 4096B-aligned layer offsets so layers can resume in any order
    planned_layer_abs = []
    cur_abs = DATA_OFF
    for ord_i in range(N_LAY):
        planned_layer_abs.append(cur_abs)
        cur_abs += layer_plan_bytes(ord_i)
    print(f"[encode_all29_v2] Planned sidecar size: {cur_abs / (1024**3):.2f} GiB -> {OUT_QTIP2_PATH}", flush=True)

    # Resume support
    layer_mask = 0
    su_offsets = [0] * N_LAY
    meta_table = bytearray(N_LAY * N_EXP * 16)
    if os.path.exists(OUT_QTIP2_PATH) and os.path.getsize(OUT_QTIP2_PATH) >= DATA_OFF:
        with open(OUT_QTIP2_PATH, "rb") as f:
            raw_h = f.read(128)
            if raw_h[:8] == b"NCQTIP02":
                fields = struct.unpack("<8sIIIIIIIIIIIIIQQQQ32s4s", raw_h)
                layer_mask = int(fields[12])
                f.seek(SU_TBL)
                su_offsets = list(struct.unpack(f"<{N_LAY}Q", f.read(N_LAY * 8)))
                f.seek(META_OFF)
                meta_table = bytearray(f.read(N_LAY * N_EXP * 16))
                print(f"[encode_all29_v2] Resuming existing sidecar: layer_mask=0x{layer_mask:08x} ({bin(layer_mask).count('1')}/29 done)", flush=True)

    mode = "r+b" if os.path.exists(OUT_QTIP2_PATH) and layer_mask != 0 else "w+b"
    t_all0 = time.time()
    encoded_layers = 0

    with open(SRC_QTIP3_PATH, "rb") as f_v1, open(OUT_QTIP2_PATH, mode) as f_out:
        if mode == "w+b":
            write_v2_header(f_out, layer_mask, su_offsets, meta_table, lut_q8, lut_q4, sha256)

        for ord_i, blk in enumerate(MOE_BLOCKS):
            if (layer_mask & (1 << ord_i)) != 0 and su_offsets[ord_i] != 0:
                print(f"[ord {ord_i:2d}/28 | blk.{blk:2d}] Already done, skipping.", flush=True)
                continue

            t_l0 = time.time()
            layer_abs = planned_layer_abs[ord_i]
            layer_rel_base = layer_abs - DATA_OFF

            if ord_i in PROTECTED_ORDS:
                # Copy all 512 K=3 experts verbatim from QTIP3-L14.ncqtip!
                su_w1, su_w2, exps = read_v1_layer_su_and_experts(f_v1, v1_offs[ord_i], list(range(512)))
                f_out.seek(layer_abs)
                su_buf = bytearray(SU_PADDED_BYTES)
                su_buf[0:768 * 4] = su_w1.tobytes()
                su_buf[768 * 4:768 * 4 + 4096 * 4] = su_w2.tobytes()
                f_out.write(su_buf)
                cur_rel = layer_rel_base + SU_PADDED_BYTES
                for e in range(512):
                    pay = exps[e]
                    f_out.write(pay)
                    struct.pack_into("<QIBBBB", meta_table, (ord_i * N_EXP + e) * 16,
                                     cur_rel, EXPERT_BYTES_K3, 3, 3, 3, 0)
                    cur_rel += EXPERT_BYTES_K3
                pad = layer_plan_bytes(ord_i) - (SU_PADDED_BYTES + 512 * EXPERT_BYTES_K3)
                if pad > 0:
                    f_out.write(bytes(pad))
                su_offsets[ord_i] = layer_abs
                layer_mask |= (1 << ord_i)
                write_v2_header(f_out, layer_mask, su_offsets, meta_table, lut_q8, lut_q4, sha256)
                print(f"[ord {ord_i:2d}/28 | blk.{blk:2d} | PROT K3] Copied 512/512 K=3 verbatim in {time.time()-t_l0:.1f}s", flush=True)
                continue

            # Mixed 3-Tier trunk layer:
            #   Tier-1 (Top-32 prior)        : K=3 HYB_Q8(3) copied from QTIP3-L14
            #   Tier-2 (Prior ranks 32..159) : K=2 HYB_Q8(3) s=1.00 (ratio=1.00/1.10, reg=1.50)
            #   Tier-3 (Prior ranks 160..511): K=2 HYB_Q4(5) s=1.00 (ratio=1.00, reg=1.25)
            order = list(np.argsort(-prior_tbl[ord_i], kind="stable"))
            tier1_set = set(int(e) for e in order[:TIER1_TOP_K])
            tier2_list = [int(e) for e in order[TIER1_TOP_K:TIER2_END_K]]
            tier3_list = [int(e) for e in order[TIER2_END_K:]]

            su_w1, su_w2, t1_exps = read_v1_layer_su_and_experts(f_v1, v1_offs[ord_i], sorted(tier1_set))
            H_w1, H_w2 = compute_layer_hessians(mg, blk)
            assert H_w1 is not None and H_w2 is not None, f"Missing taps_cal Hessian for blk.{blk}"
            dws1_150, Km1_150 = build_schur_plan(H_w1, su_w1, T_SEQ, 1.50)
            dws2_150, Km2_150 = build_schur_plan(H_w2, su_w2, T_SEQ, 1.50)
            dws1_125, Km1_125 = build_schur_plan(H_w1, su_w1, T_SEQ, 1.25)
            dws2_125, Km2_125 = build_schur_plan(H_w2, su_w2, T_SEQ, 1.25)
            t_cal = time.time() - t_l0

            payloads = [None] * 512
            metas_512 = [None] * 512
            for e, pay in t1_exps.items():
                payloads[e] = pay
                metas_512[e] = (3, 3, 3, 1)  # bit0: VRAM_PREFERRED

            bp = f"blk.{blk}"
            # Read all 512 experts' W1 & W2 sequentially in 16-expert chunks? Even faster: read per batch of 4!
            gpu_ms_sum = 0.0
            c1_q8, c2_q8, c1_q4, c2_q4 = [], [], [], []

            # Encode Tier-2 (128 experts, K=2 HYB_Q8(3), folded scale ratio 1.00/1.10)
            for i in range(0, len(tier2_list), BATCH_EXP):
                es = tier2_list[i:i + BATCH_EXP]
                W1_b = np.stack([mg.read_mxfp4_experts_batch(f"{bp}.ffn_up_exps.weight", e, 1)[0] for e in es], axis=0)
                W2_b = np.stack([mg.read_mxfp4_experts_batch(f"{bp}.ffn_down_exps.weight", e, 1)[0] for e in es], axis=0)
                p1, sv1, m1, c1 = encode_batch_k2(dll, W1_b, su_w1, dws1_150, Km1_150, lut_q8, 3, 1.00 / 1.10)
                p2, sv2, m2, c2 = encode_batch_k2(dll, W2_b, su_w2, dws2_150, Km2_150, lut_q8, 3, 1.00 / 1.10)
                gpu_ms_sum += m1 + m2
                c1_q8.append(c1); c2_q8.append(c2)
                for j, e in enumerate(es):
                    payloads[e] = p1[j].tobytes() + sv1[j].tobytes() + p2[j].tobytes() + sv2[j].tobytes()
                    metas_512[e] = (2, 2, 3, 0)

            # Encode Tier-3 (352 experts, K=2 HYB_Q4(5), s=1.00)
            for i in range(0, len(tier3_list), BATCH_EXP):
                es = tier3_list[i:i + BATCH_EXP]
                W1_b = np.stack([mg.read_mxfp4_experts_batch(f"{bp}.ffn_up_exps.weight", e, 1)[0] for e in es], axis=0)
                W2_b = np.stack([mg.read_mxfp4_experts_batch(f"{bp}.ffn_down_exps.weight", e, 1)[0] for e in es], axis=0)
                p1, sv1, m1, c1 = encode_batch_k2(dll, W1_b, su_w1, dws1_125, Km1_125, lut_q4, 5, 1.00)
                p2, sv2, m2, c2 = encode_batch_k2(dll, W2_b, su_w2, dws2_125, Km2_125, lut_q4, 5, 1.00)
                gpu_ms_sum += m1 + m2
                c1_q4.append(c1); c2_q4.append(c2)
                for j, e in enumerate(es):
                    payloads[e] = p1[j].tobytes() + sv1[j].tobytes() + p2[j].tobytes() + sv2[j].tobytes()
                    metas_512[e] = (2, 2, 5, 0)

            # Write layer contiguously in expert ID order 0..511 (single sequential fread at runtime!)
            f_out.seek(layer_abs)
            su_buf = bytearray(SU_PADDED_BYTES)
            su_buf[0:768 * 4] = su_w1.tobytes()
            su_buf[768 * 4:768 * 4 + 4096 * 4] = su_w2.tobytes()
            f_out.write(su_buf)

            cur_rel = layer_rel_base + SU_PADDED_BYTES
            written_payload = 0
            for e in range(512):
                pay = payloads[e]
                kw1, kw2, cb, fl = metas_512[e]
                f_out.write(pay)
                struct.pack_into("<QIBBBB", meta_table, (ord_i * N_EXP + e) * 16,
                                 cur_rel, len(pay), kw1, kw2, cb, fl)
                cur_rel += len(pay)
                written_payload += len(pay)
            pad = layer_plan_bytes(ord_i) - (SU_PADDED_BYTES + written_payload)
            if pad > 0:
                f_out.write(bytes(pad))

            su_offsets[ord_i] = layer_abs
            layer_mask |= (1 << ord_i)
            write_v2_header(f_out, layer_mask, su_offsets, meta_table, lut_q8, lut_q4, sha256)

            encoded_layers += 1
            dt_l = time.time() - t_l0
            rem_mixed = sum(1 for o in range(N_LAY) if o not in PROTECTED_ORDS and ((layer_mask & (1 << o)) == 0))
            avg_l = (time.time() - t_all0) / max(encoded_layers, 1)
            eta_min = (rem_mixed * avg_l) / 60.0
            print(
                f"[ord {ord_i:2d}/28 | blk.{blk:2d} | 3-Tier] {dt_l:5.1f}s (cal={t_cal:4.1f}s, gpu={gpu_ms_sum/480:5.1f}ms/k2) | "
                f"Q8 W1={np.mean(c1_q8):.4f}/W2={np.mean(c2_q8):.4f} | Q4 W1={np.mean(c1_q4):.4f}/W2={np.mean(c2_q4):.4f} | "
                f"ETA={eta_min:4.1f} min",
                flush=True
            )

    tot_min = (time.time() - t_all0) / 60.0
    fsize = os.path.getsize(OUT_QTIP2_PATH) / (1024 ** 3)
    print(f"\n=== ALL 29 MoE LAYERS COMPLETE: {OUT_QTIP2_PATH} ({fsize:.2f} GiB) in {tot_min:.1f} min ===", flush=True)
    dll.qtip_viterbi_free_workspace()


if __name__ == "__main__":
    main()
