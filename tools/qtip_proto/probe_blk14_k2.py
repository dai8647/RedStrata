# tools/qtip_proto/probe_blk14_k2.py
# Step 1a: Parity test + speed benchmark + blk.14 quality sweep for K=2 (2.0bit) & 2.5bit
# Tests codebook_id 3(HYB_Q8), 4(HYB_Q8_U24), 5(HYB_Q4), 6(HYB_Q8_K2), 7(HYB_Q4_K2),
# SIGMA_REG (1.00, 1.25, 1.50), CB_SCALE (0.95, 1.00, 1.05, 1.10), and 2.5bit (w1=K2, w2=K3).

import os
import sys
import time
import ctypes
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qtip_requant_probe as qp
from collect_hessian import GgufReader, GGUF_SHARD1, OUT_DIR, bf16_round_np

L_BITS = 14
T_SEQ = 256


def load_dll():
    dll = qp.load_viterbi_dll()
    dll.qtip_decode_cpu_ref_k2.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p
    ]
    dll.qtip_decode_cpu_ref_k2.restype = None
    return dll


def test_k2_parity(dll):
    print("=== [1] K=2 L=14 Bit-Exact Parity & Raw Viterbi Speed ===", flush=True)
    rng = np.random.default_rng(42)
    N = 4096
    tgt = rng.standard_normal((N, T_SEQ)).astype(np.float32)
    dw = np.ones(T_SEQ, dtype=np.float32)
    for cb_id, name, lut_n in [
        (3, "HYB_Q8(0x9E48F9B1)", 256),
        (4, "HYB_Q8_U24(0x48F9B1)", 256),
        (5, "HYB_Q4(0x9E48F9B1)", 16),
        (6, "HYB_Q8_K2(0xB3F9E3)", 256),
        (7, "HYB_Q4_K2(0xB3F9E3)", 16),
    ]:
        lut = qp.make_gauss_lut(lut_n).astype(np.float32)
        p = np.empty((N, 16), dtype=np.uint32)
        r = np.empty((N, T_SEQ), dtype=np.float32)
        ms = ctypes.c_double(0.0)
        rc = dll.qtip_viterbi_encode_batch(
            tgt.ctypes.data, dw.ctypes.data, N, T_SEQ, L_BITS, 2, cb_id,
            lut.ctypes.data, p.ctypes.data, r.ctypes.data, ctypes.byref(ms)
        )
        assert rc == 0, f"K=2 encode failed rc={rc}"
        ref = np.empty((N, T_SEQ), dtype=np.float32)
        dll.qtip_decode_cpu_ref_k2(p.ctypes.data, N, T_SEQ, L_BITS, cb_id, lut.ctypes.data, ref.ctypes.data)
        max_err = float(np.max(np.abs(r - ref)))
        mse = float(np.mean((tgt - r) ** 2))
        sqnr = 10.0 * np.log10(float(np.mean(tgt ** 2)) / max(mse, 1e-12))
        print(f"  cb={cb_id} {name:22s}: max_err={max_err:.1e} | Gaussian MSE={mse:.5f} (SQNR={sqnr:.2f} dB) | 4096 seqs={ms.value:.2f} ms", flush=True)
        assert max_err == 0.0, f"Parity mismatch on cb={cb_id}: {max_err}"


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


def encode_mat(dll, W: np.ndarray, su: np.ndarray, dws, Kmats, lut: np.ndarray, K_bits: int, cb_id: int):
    R, K = W.shape
    nb = K // T_SEQ
    wps = (T_SEQ * K_bits + 31) // 32
    Wt = qp.apply_had128_right(W * su[None, :])
    row_rms = np.sqrt(np.mean(Wt * Wt, axis=1, keepdims=True) + 1e-12).astype(np.float32)
    W_work = Wt.copy()
    Wt_hat = np.empty_like(Wt)
    tot_ms = 0.0
    for b in range(nb - 1, -1, -1):
        c0, c1 = b * T_SEQ, (b + 1) * T_SEQ
        tgt = np.ascontiguousarray(W_work[:, c0:c1] / row_rms)
        p = np.empty((R, wps), dtype=np.uint32)
        r = np.empty((R, T_SEQ), dtype=np.float32)
        ms = ctypes.c_double(0.0)
        rc = dll.qtip_viterbi_encode_batch(
            tgt.ctypes.data, dws[b].ctypes.data, R, T_SEQ, L_BITS, K_bits, cb_id,
            lut.ctypes.data, p.ctypes.data, r.ctypes.data, ctypes.byref(ms)
        )
        assert rc == 0
        tot_ms += ms.value
        Wt_hat[:, c0:c1] = r * row_rms
        if b > 0:
            W_work[:, :c0] += (W_work[:, c0:c1] - Wt_hat[:, c0:c1]) @ Kmats[b]
    W_hat = qp.apply_had128_right(Wt_hat) * su[None, :]
    gamma = np.clip(
        np.sum(W * W_hat, axis=1) / (np.sum(W_hat * W_hat, axis=1) + 1e-12),
        0.88, 1.15
    ).astype(np.float32)
    W_hat = W_hat * gamma[:, None]
    return W_hat, tot_ms


def eval_config(dll, label, exp_list, W1s, W2s, exp_toks, latent_in, y_ref_sub,
                su_w1, su_w2, schur_cache, H_w1, H_w2,
                k_w1, k_w2, cb_w1, cb_w2, cb_scale, sigma_reg):
    if sigma_reg not in schur_cache:
        schur_cache[sigma_reg] = (
            build_schur_plan(H_w1, su_w1, T_SEQ, sigma_reg),
            build_schur_plan(H_w2, su_w2, T_SEQ, sigma_reg),
        )
    (dws1, Km1), (dws2, Km2) = schur_cache[sigma_reg]
    lut1 = (qp.make_gauss_lut(256 if cb_w1 in (3, 4, 6) else 16) * cb_scale).astype(np.float32)
    lut2 = (qp.make_gauss_lut(256 if cb_w2 in (3, 4, 6) else 16) * cb_scale).astype(np.float32)

    T = latent_in.shape[0]
    y_q = np.zeros((T, 768), dtype=np.float32)
    c1s, s1s, c2s, s2s = [], [], [], []
    gpu_ms = 0.0
    t0 = time.time()
    for idx, e in enumerate(exp_list):
        W1_hat, m1 = encode_mat(dll, W1s[idx], su_w1, dws1, Km1, lut1, k_w1, cb_w1)
        W2_hat, m2 = encode_mat(dll, W2s[idx], su_w2, dws2, Km2, lut2, k_w2, cb_w2)
        gpu_ms += m1 + m2
        _, c1, s1 = qp.weight_metrics(W1s[idx], W1_hat)
        _, c2, s2 = qp.weight_metrics(W2s[idx], W2_hat)
        c1s.append(c1); s1s.append(s1); c2s.append(c2); s2s.append(s2)
        if exp_toks[e]:
            t_idx = [x[0] for x in exp_toks[e]]
            wts = [x[1] for x in exp_toks[e]]
            h = latent_in[t_idx] @ W1_hat.T
            c = np.where(h > 0, bf16_round_np(16.0 * np.tanh(h / 16.0)), 0.0)
            a = np.where(c > 0, bf16_round_np(c * c), 0.0)
            out_e = a @ W2_hat.T
            for i_r, tp in enumerate(t_idx):
                y_q[tp] += wts[i_r] * out_e[i_r]
    dt = time.time() - t0
    yr = y_ref_sub.astype(np.float64)
    yq = y_q.astype(np.float64)
    out_cos = float(np.sum(yr * yq) / (np.linalg.norm(yr) * np.linalg.norm(yq) + 1e-30))
    rel_err = float(np.linalg.norm(yr - yq) / (np.linalg.norm(yr) + 1e-30))
    print(f"  {label:34s} | W1 {np.mean(c1s):.5f} ({np.mean(s1s):5.2f}dB) | "
          f"W2 {np.mean(c2s):.5f} ({np.mean(s2s):5.2f}dB) | "
          f"MoEOut cos={out_cos:.5f} rel={rel_err:.4f} | gpu={gpu_ms/len(exp_list):5.1f}ms/exp ({dt:.1f}s)", flush=True)


def main():
    dll = load_dll()
    test_k2_parity(dll)

    cal = np.load(os.path.join(OUT_DIR, "blk14_calib.npz"))
    latent_in = cal["latent_in"]
    topk_ids  = cal["topk_ids"]
    topk_wts  = cal["topk_wts"]
    H_w1      = cal["H_w1_layer"]
    H_w2      = cal["H_w2_layer"]
    T         = int(cal["T"])

    # Pick Top-24 most active experts in blk.14 calibration (~18s/config)
    counts = np.bincount(topk_ids.ravel(), minlength=512)
    exp_list = [int(e) for e in np.argsort(-counts)[:24]]
    exp_set = set(exp_list)
    exp_toks = {e: [] for e in exp_list}
    for t in range(T):
        for k in range(10):
            e = int(topk_ids[t, k])
            if e in exp_set:
                exp_toks[e].append((t, float(topk_wts[t, k])))

    gd = GgufReader(GGUF_SHARD1)
    W1s, W2s = [], []
    y_ref_sub = np.zeros((T, 768), dtype=np.float32)
    for e in exp_list:
        w1 = gd.read_mxfp4_expert("blk.14.ffn_up_exps.weight", e)
        w2 = gd.read_mxfp4_expert("blk.14.ffn_down_exps.weight", e)
        W1s.append(w1); W2s.append(w2)
        t_idx = [x[0] for x in exp_toks[e]]
        wts = [x[1] for x in exp_toks[e]]
        h = latent_in[t_idx] @ w1.T
        c = np.where(h > 0, bf16_round_np(16.0 * np.tanh(h / 16.0)), 0.0)
        a = np.where(c > 0, bf16_round_np(c * c), 0.0)
        out_e = a @ w2.T
        for i_r, tp in enumerate(t_idx):
            y_ref_sub[tp] += wts[i_r] * out_e[i_r]

    rng = np.random.default_rng(20261219)
    su_w1 = rng.choice([-1.0, 1.0], size=768).astype(np.float32)
    su_w2 = rng.choice([-1.0, 1.0], size=4096).astype(np.float32)
    schur_cache = {}

    print("\n=== [2] blk.14 Top-24 Active Experts Quality Sweep (HYB_Q8 & HYB_Q4) ===", flush=True)
    configs = [
        ("K3 HYB_Q8(3)  s=1.10 reg=1.50 [REF]", 3, 3, 3, 3, 1.10, 1.50),
        # CB_SCALE sweep on K2 HYB_Q8(3)
        ("K2 HYB_Q8(3)  s=0.95 reg=1.50",       2, 2, 3, 3, 0.95, 1.50),
        ("K2 HYB_Q8(3)  s=1.00 reg=1.50",       2, 2, 3, 3, 1.00, 1.50),
        ("K2 HYB_Q8(3)  s=1.05 reg=1.50",       2, 2, 3, 3, 1.05, 1.50),
        ("K2 HYB_Q8(3)  s=1.10 reg=1.50",       2, 2, 3, 3, 1.10, 1.50),
        # SIGMA_REG sweep on K2 HYB_Q8(3)
        ("K2 HYB_Q8(3)  s=1.05 reg=1.00",       2, 2, 3, 3, 1.05, 1.00),
        ("K2 HYB_Q8(3)  s=1.05 reg=1.25",       2, 2, 3, 3, 1.05, 1.25),
        # HYB_Q4(5) (AVX2 vpshufb) best scale/reg
        ("K2 HYB_Q4(5)  s=1.00 reg=1.25",       2, 2, 5, 5, 1.00, 1.25),
        ("K2 HYB_Q4(5)  s=1.05 reg=1.25",       2, 2, 5, 5, 1.05, 1.25),
        ("K2 HYB_Q4(5)  s=1.05 reg=1.50",       2, 2, 5, 5, 1.05, 1.50),
        # 2.5bit (w1=K2, w2=K3)
        ("K2.5 w1=K2(3) w2=K3(3) s=1.05/1.50",  2, 3, 3, 3, 1.05, 1.50),
        ("K2.5 w1=K2(5) w2=K3(3) s=1.05/1.50",  2, 3, 5, 3, 1.05, 1.50),
    ]
    for cfg in configs:
        eval_config(dll, cfg[0], exp_list, W1s, W2s, exp_toks, latent_in, y_ref_sub,
                    su_w1, su_w2, schur_cache, H_w1, H_w2, *cfg[1:])
    dll.qtip_viterbi_free_workspace()


if __name__ == "__main__":
    main()
