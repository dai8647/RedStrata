# tools/qtip_proto/eval_blk14_v2_gate.py
# Real NemoChonk-Nano-95B-A7B-Heretic Step 1b + Step 2 Go/No-Go Gate:
#   1. Encodes blk.14 (512/512 experts) into NCQTIP02 sidecars:
#      - blk14_k2_hybq4.ncqtip  (all 512 = K=2 HYB_Q4(5) s=1.00 reg=1.25)
#      - blk14_k2_hybq8.ncqtip  (all 512 = K=2 HYB_Q8(3) s=1.00 reg=1.50)
#      - blk14_mix_top32.ncqtip (Plan C: Top-32 prior = K=3 HYB_Q8(3) s=1.10 [vram_preferred], 480 = K=2 HYB_Q4(5) s=1.00)
#   2. Runs real 95B --eval-ppl (Held-out JA+EN+Code PPL & exact top-512 KL vs MXFP4 & QTIP3)
#   3. Runs 10-case Tekken v15 OpenAI tool-calling JSON gate on :18088 for Plan C mixed sidecar (qtip2 & qtip2_vram_mxfp4_ram)

import os
import re
import sys
import json
import time
import math
import struct
import ctypes
import hashlib
import subprocess
import urllib.request
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qtip_requant_probe as qp
from collect_hessian import GgufReader, GGUF_SHARD1, OUT_DIR, bf16_round_np
from eval_step1_gate import (
    ENGINE_EXE, EVAL_TEXT, TOOL_CASES, SERVER_SCRIPT,
    make_env, run_eval_ppl, compute_kl_from_top512,
)

PRIOR_HPP = r"C:\Users\dai86\Strata-nemochonk-lab\engine\src\nemochonk\nc_gguf_prior.hpp"
MOE_ORDINAL_BLK14 = 9
L_BITS = 14
T_SEQ = 256
SU_PADDED_BYTES = 20480
BATCH_EXP = 4


def load_prior_table():
    txt = open(PRIOR_HPP, "r", encoding="utf-8").read()
    m = re.search(r"kNemoChonkPriorU16\[[^\]]*\]\s*=\s*\{([^}]+)\}", txt, re.S)
    assert m, "Could not parse kNemoChonkPriorTable"
    nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
    assert len(nums) == 28 * 512, f"Expected 14336 prior entries, got {len(nums)}"
    return np.array(nums, dtype=np.uint16).reshape(28, 512)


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


def encode_batch_k(dll, W_batch: np.ndarray, su: np.ndarray, dws, Kmats, lut: np.ndarray, K_bits: int, cb_id: int):
    B, R, K = W_batch.shape
    BR = B * R
    nb = K // T_SEQ
    wps = (T_SEQ * K_bits + 31) // 32
    Wt = qp.apply_had128_right(W_batch.reshape(BR, K) * su[None, :])
    row_rms = np.sqrt(np.mean(Wt * Wt, axis=1, keepdims=True) + 1e-12).astype(np.float32)
    W_work = Wt.copy()
    Wt_hat = np.empty_like(Wt)
    packed_blocks = np.empty((nb, BR, wps), dtype=np.uint32)
    tot_ms = 0.0
    for b in range(nb - 1, -1, -1):
        c0, c1 = b * T_SEQ, (b + 1) * T_SEQ
        tgt = np.ascontiguousarray(W_work[:, c0:c1] / row_rms)
        p = np.empty((BR, wps), dtype=np.uint32)
        r = np.empty((BR, T_SEQ), dtype=np.float32)
        ms = ctypes.c_double(0.0)
        rc = dll.qtip_viterbi_encode_batch(
            tgt.ctypes.data, dws[b].ctypes.data, BR, T_SEQ, L_BITS, K_bits, cb_id,
            lut.ctypes.data, p.ctypes.data, r.ctypes.data, ctypes.byref(ms)
        )
        assert rc == 0, f"Viterbi failed rc={rc}"
        tot_ms += ms.value
        packed_blocks[b] = p
        Wt_hat[:, c0:c1] = r * row_rms
        if b > 0:
            W_work[:, :c0] += (W_work[:, c0:c1] - Wt_hat[:, c0:c1]) @ Kmats[b]

    # Orthogonal-domain Output Gain Correction (norm-preserving under H128*su!)
    gamma = np.clip(
        np.sum(Wt * Wt_hat, axis=1) / (np.sum(Wt_hat * Wt_hat, axis=1) + 1e-12),
        0.88, 1.15
    ).astype(np.float32)
    sv_fp16 = (row_rms[:, 0] * gamma).astype(np.float16).reshape(B, R)
    packed = np.ascontiguousarray(packed_blocks.transpose(1, 0, 2).reshape(B, R, nb * wps))
    return packed, sv_fp16, tot_ms


def write_ncqtip_v2_single_layer(
    out_path: str,
    moe_ord: int,
    su_w1: np.ndarray,
    su_w2: np.ndarray,
    lut_q8: np.ndarray,
    lut_q4: np.ndarray,
    payloads: list,   # list[512] of bytes
    metas_512: list,  # list[512] of (k_w1, k_w2, cb_id, flags)
    default_cb_vram: int,
    default_cb_ram: int,
    sha256: bytes,
):
    N_LAY = 29
    N_EXP = 512
    # Layout:
    #   [0..127]       : QtipV2Header (128 B)
    #   [256..1343]    : lut_q8[256] (1024 B) + lut_q4[16] (64 B)
    #   [2048..2279]   : su_offsets[29] (232 B)
    #   [4096..241663] : QtipV2ExpertMeta[29 * 512] (237,568 B = 58 * 4096)
    #   [245760..]     : data_offset (4096-aligned): SU block (20480 B) + 512 expert payloads
    LUT_OFF  = 256
    SU_TBL   = 2048
    META_OFF = 4096
    DATA_OFF = 4096 + ((N_LAY * N_EXP * 16 + 4095) // 4096) * 4096  # 245,760

    su_offsets = [0] * N_LAY
    su_offsets[moe_ord] = DATA_OFF

    meta_table = bytearray(N_LAY * N_EXP * 16)
    cur_rel = SU_PADDED_BYTES
    for e in range(N_EXP):
        pay = payloads[e]
        kw1, kw2, cb, fl = metas_512[e]
        assert cur_rel % 256 == 0 and len(pay) % 256 == 0
        idx = (moe_ord * N_EXP + e) * 16
        struct.pack_into("<QIBBBB", meta_table, idx, cur_rel, len(pay), kw1, kw2, cb, fl)
        cur_rel += len(pay)

    hdr = struct.pack(
        "<8sIIIIIIIIIIIIIQQQQ32s4s",
        b"NCQTIP02",
        2,              # version
        N_LAY,          # n_moe_layers
        N_EXP,          # n_experts
        768,            # latent_dim
        4096,           # inter_dim
        T_SEQ,          # seq_len
        128,            # had_block_size
        L_BITS,         # trellis_L
        0x15,           # rht_flags
        default_cb_vram,
        default_cb_ram,
        1 << moe_ord,   # layer_mask
        0,              # reserved0
        LUT_OFF,
        META_OFF,
        SU_TBL,
        DATA_OFF,
        sha256,
        b"\x00\x00\x00\x00",
    )
    assert len(hdr) == 128

    with open(out_path, "wb") as f:
        head_buf = bytearray(DATA_OFF)
        head_buf[0:128] = hdr
        head_buf[LUT_OFF:LUT_OFF + 1024] = lut_q8.tobytes()
        head_buf[LUT_OFF + 1024:LUT_OFF + 1088] = lut_q4.tobytes()
        head_buf[SU_TBL:SU_TBL + N_LAY * 8] = struct.pack(f"<{N_LAY}Q", *su_offsets)
        head_buf[META_OFF:META_OFF + len(meta_table)] = meta_table
        f.write(head_buf)

        su_buf = bytearray(SU_PADDED_BYTES)
        su_buf[0:768 * 4] = su_w1.tobytes()
        su_buf[768 * 4:768 * 4 + 4096 * 4] = su_w2.tobytes()
        f.write(su_buf)

        for pay in payloads:
            f.write(pay)


def encode_all512(dll, gd, su_w1, su_w2, dws1, Km1, dws2, Km2, lut, K_bits, cb_id, label):
    payloads = [None] * 512
    t0 = time.time()
    gpu_ms = 0.0
    for e0 in range(0, 512, BATCH_EXP):
        W1b = np.stack([gd.read_mxfp4_expert("blk.14.ffn_up_exps.weight", e) for e in range(e0, e0 + BATCH_EXP)], axis=0)
        W2b = np.stack([gd.read_mxfp4_expert("blk.14.ffn_down_exps.weight", e) for e in range(e0, e0 + BATCH_EXP)], axis=0)
        p1, sv1, m1 = encode_batch_k(dll, W1b, su_w1, dws1, Km1, lut, K_bits, cb_id)
        p2, sv2, m2 = encode_batch_k(dll, W2b, su_w2, dws2, Km2, lut, K_bits, cb_id)
        gpu_ms += m1 + m2
        for j in range(BATCH_EXP):
            payloads[e0 + j] = p1[j].tobytes() + sv1[j].tobytes() + p2[j].tobytes() + sv2[j].tobytes()
    dt = time.time() - t0
    print(f"  [encode {label}] 512/512 done in {dt:.1f}s ({gpu_ms/512:.1f} ms/exp GPU, {len(payloads[0])/1024:.1f} KiB/exp)", flush=True)
    return payloads


def run_tool_gate_v2(sidecar_path: str, mode: str, tag: str):
    PORT = 18088
    cfg_path = os.path.join(OUT_DIR, f"tmp_v2_{tag}.json")
    log_path = os.path.join(OUT_DIR, f"tmp_v2_{tag}.log")
    base_cfg = json.load(open(r"C:\Users\dai86\Strata\strata-nemochonk-95b-heretic.json", "r", encoding="utf-8"))
    base_cfg["exe"] = ENGINE_EXE
    base_cfg["log"] = log_path
    # Strip any existing --expert-quant / --qtip-sidecar
    args = []
    i = 0
    while i < len(base_cfg["args"]):
        if base_cfg["args"][i] in ("--expert-quant", "--qtip-sidecar"):
            i += 2
            continue
        args.append(base_cfg["args"][i])
        i += 1
    args += ["--expert-quant", mode, "--qtip-sidecar", sidecar_path]
    base_cfg["args"] = args
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(base_cfg, f, indent=2)

    print(f"\n[Part B] Tool-Calling Gate ({tag}: {mode}) on :{PORT}...", flush=True)
    proc = subprocess.Popen(
        [sys.executable, SERVER_SCRIPT, "--config", cfg_path, "--port", str(PORT)],
        cwd=r"C:\Users\dai86\Strata",
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 180:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200 and b"ok" in r.read():
                        ready = True
                        break
            except Exception:
                pass
            if proc.poll() is not None:
                break
            time.sleep(1.0)
        if not ready:
            tail = open(log_path, "r", encoding="utf-8", errors="replace").read()[-2000:] if os.path.exists(log_path) else ""
            raise RuntimeError(f"Server failed to start ({tag}). Log tail:\n{tail}")
        print(f"  Server READY in {time.time()-t0:.1f}s", flush=True)

        passed = 0
        json_errors = 0
        speeds = []
        for idx, (label, prompt, tools, exp_name, req_keys) in enumerate(TOOL_CASES, 1):
            payload = {
                "model": "NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE",
                "messages": [{"role": "user", "content": prompt}],
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0.0,
                "max_tokens": 256,
                "stream": False,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t_req = time.time()
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt_req = time.time() - t_req
            msg = data["choices"][0]["message"]
            tcs = msg.get("tool_calls") or []
            toks = data.get("usage", {}).get("completion_tokens", 0)
            tps = toks / max(dt_req, 1e-6)
            speeds.append(tps)

            ok = False
            detail = ""
            if tcs:
                fn = tcs[0]["function"]
                fname = fn.get("name", "")
                raw_args = fn.get("arguments", "")
                try:
                    parsed = json.loads(raw_args)
                    missing = [k for k in req_keys if k not in parsed]
                    if fname == exp_name and not missing:
                        ok = True
                        detail = f"{fname}({raw_args[:65]})"
                    else:
                        detail = f"mismatch name={fname} missing={missing}"
                except Exception as ex:
                    json_errors += 1
                    detail = f"JSON_ERROR: {ex}"
            else:
                detail = f"NO_TOOL_CALL content={str(msg.get('content',''))[:65]}"
            if ok:
                passed += 1
            print(f"  [{idx:2d}/10] {'PASS' if ok else 'FAIL'} | {label:22s} | {tps:5.1f} tok/s | {detail}", flush=True)
        print(f"  => Tool-Calling Summary ({tag}): {passed}/10 PASS, JSON err={json_errors}, avg={np.mean(speeds):.1f} tok/s", flush=True)
        return passed, json_errors, float(np.mean(speeds))
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(30):
            chk = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-Process -Name 'strata-nemochonk' -ErrorAction SilentlyContinue).Count"],
                                 capture_output=True, text=True)
            if chk.stdout.strip() in ("", "0"):
                break
            time.sleep(0.5)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    eval_txt = os.path.join(OUT_DIR, "eval_heldout.txt")
    with open(eval_txt, "w", encoding="utf-8") as f:
        f.write(EVAL_TEXT)

    dll = qp.load_viterbi_dll()
    cal = np.load(os.path.join(OUT_DIR, "blk14_calib.npz"))
    H_w1, H_w2 = cal["H_w1_layer"], cal["H_w2_layer"]
    rng = np.random.default_rng(20261219)
    su_w1 = rng.choice([-1.0, 1.0], size=768).astype(np.float32)
    su_w2 = rng.choice([-1.0, 1.0], size=4096).astype(np.float32)

    lut_q8_100 = (qp.make_gauss_lut(256) * 1.00).astype(np.float32)
    lut_q8_110 = (qp.make_gauss_lut(256) * 1.10).astype(np.float32)
    lut_q4_100 = (qp.make_gauss_lut(16)  * 1.00).astype(np.float32)
    sha256 = compute_gguf_header_sha256(GGUF_SHARD1)
    gd = GgufReader(GGUF_SHARD1)

    p_q4  = os.path.join(OUT_DIR, "blk14_k2_hybq4.ncqtip")
    p_q8  = os.path.join(OUT_DIR, "blk14_k2_hybq8.ncqtip")
    p_mix = os.path.join(OUT_DIR, "blk14_mix_top32.ncqtip")

    print("=== [Step 1b] Encoding blk.14 (512/512 experts) into NCQTIP02 sidecars ===", flush=True)
    dws1_125, Km1_125 = build_schur_plan(H_w1, su_w1, T_SEQ, 1.25)
    dws2_125, Km2_125 = build_schur_plan(H_w2, su_w2, T_SEQ, 1.25)
    dws1_150, Km1_150 = build_schur_plan(H_w1, su_w1, T_SEQ, 1.50)
    dws2_150, Km2_150 = build_schur_plan(H_w2, su_w2, T_SEQ, 1.50)

    pay_q4 = encode_all512(dll, gd, su_w1, su_w2, dws1_125, Km1_125, dws2_125, Km2_125, lut_q4_100, 2, 5, "K2 HYB_Q4(5)")
    write_ncqtip_v2_single_layer(
        p_q4, MOE_ORDINAL_BLK14, su_w1, su_w2, lut_q8_110, lut_q4_100,
        pay_q4, [(2, 2, 5, 0)] * 512, 5, 5, sha256
    )

    pay_q8 = encode_all512(dll, gd, su_w1, su_w2, dws1_150, Km1_150, dws2_150, Km2_150, lut_q8_100, 2, 3, "K2 HYB_Q8(3)")
    write_ncqtip_v2_single_layer(
        p_q8, MOE_ORDINAL_BLK14, su_w1, su_w2, lut_q8_100, lut_q4_100,
        pay_q8, [(2, 2, 3, 0)] * 512, 3, 3, sha256
    )

    # Plan C Mixed sidecar: Top-32 prior experts = K=3 HYB_Q8(3) s=1.10 [VRAM_PREFERRED], remaining 480 = K=2 HYB_Q4(5) s=1.00
    prior = load_prior_table()[MOE_ORDINAL_BLK14]
    top32 = set(int(e) for e in np.argsort(-prior, kind="stable")[:32])
    pay_mix = list(pay_q4)
    meta_mix = [(2, 2, 5, 0)] * 512
    top32_list = sorted(top32)
    t0 = time.time()
    for i in range(0, 32, BATCH_EXP):
        es = top32_list[i:i + BATCH_EXP]
        W1b = np.stack([gd.read_mxfp4_expert("blk.14.ffn_up_exps.weight", e) for e in es], axis=0)
        W2b = np.stack([gd.read_mxfp4_expert("blk.14.ffn_down_exps.weight", e) for e in es], axis=0)
        p1, sv1, _ = encode_batch_k(dll, W1b, su_w1, dws1_150, Km1_150, lut_q8_110, 3, 3)
        p2, sv2, _ = encode_batch_k(dll, W2b, su_w2, dws2_150, Km2_150, lut_q8_110, 3, 3)
        for j, e in enumerate(es):
            pay_mix[e] = p1[j].tobytes() + sv1[j].tobytes() + p2[j].tobytes() + sv2[j].tobytes()
            meta_mix[e] = (3, 3, 3, 1)  # bit0: VRAM_PREFERRED
    print(f"  [encode Top-32 K3 HYB_Q8(3)] 32/32 done in {time.time()-t0:.1f}s", flush=True)
    write_ncqtip_v2_single_layer(
        p_mix, MOE_ORDINAL_BLK14, su_w1, su_w2, lut_q8_110, lut_q4_100,
        pay_mix, meta_mix, 3, 5, sha256
    )
    dll.qtip_viterbi_free_workspace()

    # Part A: Real 95B --eval-ppl & exact KL(P_mxfp4 || P_cand)
    b_bin   = os.path.join(OUT_DIR, "logits_mxfp4.bin")
    q3_bin  = os.path.join(OUT_DIR, "logits_qtip3_pure.bin")
    b_q4    = os.path.join(OUT_DIR, "logits_v2_k2_hybq4.bin")
    b_q8    = os.path.join(OUT_DIR, "logits_v2_k2_hybq8.bin")
    b_mix_c2= os.path.join(OUT_DIR, "logits_v2_mix_c2.bin")
    b_mix_c1= os.path.join(OUT_DIR, "logits_v2_mix_c1.bin")

    r_base = run_eval_ppl("MXFP4_baseline", ["--expert-quant", "mxfp4"], eval_txt, b_bin)
    r_q4   = run_eval_ppl("K2_HYBQ4_pure_blk14", ["--expert-quant", "qtip2", "--qtip-sidecar", p_q4], eval_txt, b_q4)
    r_q8   = run_eval_ppl("K2_HYBQ8_pure_blk14", ["--expert-quant", "qtip2", "--qtip-sidecar", p_q8], eval_txt, b_q8)
    r_mc2  = run_eval_ppl("PlanC_Mix_C2_blk14",  ["--expert-quant", "qtip2", "--qtip-sidecar", p_mix], eval_txt, b_mix_c2)
    r_mc1  = run_eval_ppl("PlanC_Mix_C1_blk14",  ["--expert-quant", "qtip2_vram_mxfp4_ram", "--qtip-sidecar", p_mix], eval_txt, b_mix_c1)

    kl_q3 = compute_kl_from_top512(b_bin, q3_bin)[0] if os.path.exists(q3_bin) else float("nan")
    print("\n=== PART A: REAL NemoChonk-Nano-95B-A7B blk.14 QTIP v2 PPL & KL SUMMARY ===", flush=True)
    print(f"  MXFP4 baseline         : PPL={r_base['ppl']:.4f} (NLL={r_base['nll']:.5f}, top1={r_base['top1']:.2f}%)", flush=True)
    if not math.isnan(kl_q3):
        print(f"  QTIP3 pure (ref)       : KL={kl_q3:.5f} (25L est {kl_q3*25:.4f})", flush=True)
    for name, res, bpath in [
        ("K2 HYB_Q4 pure (512)",  r_q4,  b_q4),
        ("K2 HYB_Q8 pure (512)",  r_q8,  b_q8),
        ("PlanC Mix C2 (all v2)", r_mc2, b_mix_c2),
        ("PlanC Mix C1 (RAM MX)", r_mc1, b_mix_c1),
    ]:
        kl, kl_max, agr = compute_kl_from_top512(b_bin, bpath)
        dppl = (res["ppl"] / r_base["ppl"] - 1.0) * 100.0
        dkl = (kl - kl_q3) if not math.isnan(kl_q3) else float("nan")
        print(f"  {name:22s} : PPL={res['ppl']:.4f} (dPPL={dppl:+.3f}%) | KL={kl:.5f} (dKL_vs_Q3={dkl:+.5f}, max={kl_max:.4f}) | top1-agr={agr:.1f}% | 25L_est={kl*25:.4f}", flush=True)

    # Part B: 10-case Tekken v15 Tool-Calling JSON gate on Plan C Mixed (both C2 pure v2 and C1 hybrid)
    p_c2, e_c2, s_c2 = run_tool_gate_v2(p_mix, "qtip2", "mix_c2")
    p_c1, e_c1, s_c1 = run_tool_gate_v2(p_mix, "qtip2_vram_mxfp4_ram", "mix_c1")

    print("\n=== FINAL STEP 1b + STEP 2 GO/NO-GO VERDICT ===", flush=True)
    print(f"  Plan C Mix C2 (qtip2)               : tools={p_c2}/10 (JSON err={e_c2}), avg={s_c2:.1f} tok/s", flush=True)
    print(f"  Plan C Mix C1 (qtip2_vram_mxfp4_ram): tools={p_c1}/10 (JSON err={e_c1}), avg={s_c1:.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()
