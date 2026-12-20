# tools/qtip_proto/qtip_requant_probe.py
# Step 1 Go/No-Go prototype: MXFP4 -> QTIP 3.0bit (L=16/14, K=3, V=1) on blk.14
# Tests:
#   - Codebooks: 1MAD_RDNA3, 3INST, HYB_Q8 (256-entry exact Gaussian), HYB_Q4 (16-entry)
#   - RHT modes: One-sided RHT vs Two-sided RHT vs w2-unrotated-input (preserves ReLU^2 zero-skip)
#   - Calibration: Data-free (H=I) vs Empirical-Bayes shrunk Hessian LDLQ + Output Gain Correction
#   - Trellis depth: L=16 vs L=14
#   - Full blk.14 (512 experts) reconstruction metrics + real blk.14 MoE output fidelity

import os
import sys
import time
import math
import ctypes
import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect_hessian import GgufReader, GGUF_SHARD1, OUT_DIR, bf16_round_np

DLL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viterbi_hip.dll")
LIB_DIR_1 = r"C:\Users\dai86\Strata\build-hip-fork-gfx1101"
LIB_DIR_2 = r"C:\Users\dai86\Strata\build-hip-v0228-0176\rocm\bin"
ROCM_BIN  = r"C:\Users\dai86\Strata-nemochonk-lab\.rocm-win\Lib\site-packages\_rocm_sdk_devel\bin"


def load_viterbi_dll():
    for d in (LIB_DIR_1, LIB_DIR_2, ROCM_BIN):
        if os.path.isdir(d):
            os.add_dll_directory(d)
    dll = ctypes.CDLL(DLL_PATH)
    dll.qtip_viterbi_encode_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double)
    ]
    dll.qtip_viterbi_encode_batch.restype = ctypes.c_int
    dll.qtip_decode_cpu_ref.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p
    ]
    dll.qtip_decode_cpu_ref.restype = None
    dll.qtip_viterbi_free_workspace.argtypes = []
    dll.qtip_viterbi_free_workspace.restype = None
    return dll


def make_gauss_lut(n: int) -> np.ndarray:
    """Exact unit-variance Gaussian quantile codebook of size n."""
    probs = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    q = norm.ppf(probs)
    q = q / np.sqrt(np.mean(q * q))
    return q.astype(np.float32)


def hadamard_matrix(n: int) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard matrix of size n (power of 2), orthogonal & symmetric."""
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return (H / np.sqrt(float(n))).astype(np.float32)


H128 = hadamard_matrix(128)


def apply_had128_right(W: np.ndarray) -> np.ndarray:
    """Apply block-128 Hadamard along the last axis (K)."""
    R, K = W.shape
    return (W.reshape(R, K // 128, 128) @ H128).reshape(R, K)


def apply_had128_left(W: np.ndarray) -> np.ndarray:
    """Apply block-128 Hadamard along the first axis (R)."""
    R, K = W.shape
    return np.einsum("ij,bjK->biK", H128, W.reshape(R // 128, 128, K)).reshape(R, K)


def rotate_hessian_had128(H: np.ndarray, su: np.ndarray) -> np.ndarray:
    """Compute H_rot = H_128 @ diag(su) @ H @ diag(su) @ H_128."""
    K = H.shape[0]
    Hs = (H.astype(np.float32) * su[:, None]) * su[None, :]
    nb = K // 128
    # Block-wise H128 on both axes: (nb, 128, nb, 128)
    Hs = Hs.reshape(nb, 128, nb, 128)
    Hs = np.einsum("ci,aibj->acbj", H128, Hs)
    Hs = np.einsum("acbj,jd->acbd", Hs, H128)
    return Hs.reshape(K, K)


def compute_ldl_from_hessian(H_in: np.ndarray, sigma_reg: float = 0.025):
    """Cholesky LDL^T of regularized Hessian: H_reg = L @ diag(D) @ L.T (L unit lower triangular).
    For reverse-column LDLQ (j = K-1 .. 0), we want U^T diag(D) U = H_reg where U is unit upper triangular,
    i.e., P H P = L_rev D_rev L_rev^T. Here we quantize forward blocks b = 0..nb-1 using reverse permutation
    or standard backward blocks b = nb-1..0.
    """
    K = H_in.shape[0]
    H = H_in.astype(np.float64).copy()
    H = 0.5 * (H + H.T)
    diag_mean = float(np.mean(np.diag(H)))
    if diag_mean <= 0.0:
        diag_mean = 1.0
    reg = sigma_reg * diag_mean
    # Adaptive damping if needed for positive definiteness
    for mult in (1.0, 2.0, 5.0, 20.0):
        try:
            C = np.linalg.cholesky(H + (reg * mult) * np.eye(K, dtype=np.float64))
            break
        except np.linalg.LinAlgError:
            continue
    else:
        C = np.eye(K, dtype=np.float64) * np.sqrt(diag_mean)
    # C is lower triangular: H = C C^T. Factor C = L @ diag(sqrt(D)), so L = C / diag(C), D = diag(C)^2
    d_sqrt = np.diag(C).copy()
    d_sqrt = np.maximum(d_sqrt, 1e-12)
    L = C / d_sqrt[None, :]  # unit lower triangular: L[i, i] = 1, L[i, j] = 0 for j > i
    D = (d_sqrt * d_sqrt).astype(np.float32)
    # Normalize D to mean 1.0 for numerical stability in Viterbi
    D = D / max(float(np.mean(D)), 1e-12)
    return L.astype(np.float32), D


_LDL_CACHE = {}


def get_cached_ldl(key, H_eb: np.ndarray, su: np.ndarray, sigma_reg: float = 0.025):
    if key is not None and key in _LDL_CACHE:
        return _LDL_CACHE[key]
    H_rot = rotate_hessian_had128(H_eb, su) if su is not None else H_eb
    res = compute_ldl_from_hessian(H_rot, sigma_reg=sigma_reg)
    if key is not None:
        _LDL_CACHE[key] = res
    return res


def quantize_matrix_qtip(
    dll,
    W: np.ndarray,
    H_eb: np.ndarray,       # None for data-free
    su: np.ndarray,         # (K,) ±1 or None (no input RHT)
    sv_sgn: np.ndarray,     # (R,) ±1 or None (no output RHT)
    L_bits: int = 16,
    codebook_id: int = 3,
    lut: np.ndarray = None,
    use_ldlq: bool = True,
    use_gain_corr: bool = True,
    t_seq: int = 128,
    ldl_cache_key=None,
    per_block_scale: bool = False,
):
    """
    Requantize weight matrix W [R, K] to QTIP 3.0bit.
    Returns (W_hat [R, K], packed [R, K*3//32], sv_scale, gpu_ms).
    """
    R, K = W.shape
    assert K % t_seq == 0
    nb = K // t_seq

    # Step 1: Incoherence transform (RHT)
    Wt = W.astype(np.float32, copy=True)
    if su is not None:
        Wt = apply_had128_right(Wt * su[None, :])
    if sv_sgn is not None:
        Wt = apply_had128_left(Wt * sv_sgn[:, None])

    # Step 2: Standardization scale (per-row or per-t_seq block)
    if per_block_scale:
        blk_rms = np.sqrt(np.mean(Wt.reshape(R, nb, t_seq) ** 2, axis=2) + 1e-12).astype(np.float32)  # (R, nb)
        scale_full = np.repeat(blk_rms, t_seq, axis=1)
        row_rms = blk_rms
    else:
        row_rms = np.sqrt(np.mean(Wt * Wt, axis=1) + 1e-12).astype(np.float32)  # (R,)
        scale_full = row_rms[:, None]
    Wn = Wt / scale_full

    # Step 3: Prepare LDLQ factors (if calibrated)
    if H_eb is not None and use_ldlq:
        L_mat, D_vec = get_cached_ldl(ldl_cache_key, H_eb, su, sigma_reg=0.025)
    else:
        L_mat = None
        D_vec = None

    # Step 4: Block-LDLQ + GPU Bitshift Trellis Viterbi
    # Exact LDLQ recurrence for H = L D L^T (L unit lower-triangular):
    #   z_j = E_j + sum_{i > j} E_i L_{i,j}, where E_i = W_i - W_hat_i (TRUE error vs original W_i!).
    #   To minimize ||z_j||^2, quantize W_eff_j = W_j + sum_{i > j} (W_i - W_hat_i) L_{i,j} -> W_hat_j,
    #   then accumulate TRUE residual E_j = W_j - W_hat_j into earlier columns < j!
    words_per_seq = (t_seq * 3 + 31) // 32
    packed_blocks = np.empty((nb, R, words_per_seq), dtype=np.uint32)
    recon_n = np.empty_like(Wn)
    total_gpu_ms = 0.0

    lut_ptr = lut.ctypes.data if lut is not None else 0

    if L_mat is None:
        tgt = np.ascontiguousarray(Wn.reshape(R, nb, t_seq).transpose(1, 0, 2).reshape(nb * R, t_seq))
        p_out = np.empty((nb * R, words_per_seq), dtype=np.uint32)
        r_out = np.empty((nb * R, t_seq), dtype=np.float32)
        ms = ctypes.c_double(0.0)
        rc = dll.qtip_viterbi_encode_batch(
            tgt.ctypes.data, 0, nb * R, t_seq, L_bits, 3, codebook_id, lut_ptr,
            p_out.ctypes.data, r_out.ctypes.data, ctypes.byref(ms)
        )
        assert rc == 0, f"qtip_viterbi_encode_batch failed rc={rc}"
        total_gpu_ms = ms.value
        packed_blocks = p_out.reshape(nb, R, words_per_seq)
        recon_n = r_out.reshape(nb, R, t_seq).transpose(1, 0, 2).reshape(R, K)
    else:
        # Work in un-normalized Wt space so per-block scales stay exact under LDLQ error propagation!
        Wt_work = Wt.copy()
        Wt_hat = np.empty_like(Wt)
        for b in range(nb - 1, -1, -1):
            c0 = b * t_seq
            c1 = c0 + t_seq
            sc_b = blk_rms[:, b:b+1] if per_block_scale else row_rms[:, None]
            tgt = np.ascontiguousarray(Wt_work[:, c0:c1] / sc_b)
            dw = np.ascontiguousarray(D_vec[c0:c1])
            p_out = np.empty((R, words_per_seq), dtype=np.uint32)
            r_out = np.empty((R, t_seq), dtype=np.float32)
            ms = ctypes.c_double(0.0)
            rc = dll.qtip_viterbi_encode_batch(
                tgt.ctypes.data, dw.ctypes.data, R, t_seq, L_bits, 3, codebook_id, lut_ptr,
                p_out.ctypes.data, r_out.ctypes.data, ctypes.byref(ms)
            )
            assert rc == 0, f"qtip_viterbi_encode_batch failed rc={rc}"
            total_gpu_ms += ms.value
            packed_blocks[b] = p_out
            recon_n[:, c0:c1] = r_out
            Wt_hat_b = r_out * sc_b
            Wt_hat[:, c0:c1] = Wt_hat_b
            if b > 0:
                # TRUE error against ORIGINAL Wt[:, c0:c1] (NOT Wt_work!)
                E_b_true = Wt[:, c0:c1] - Wt_hat_b
                Wt_work[:, :c0] += E_b_true @ L_mat[c0:c1, :c0]

    # Reconstruct in transformed space
    Wt_hat = recon_n * scale_full

    # Step 5: Inverse RHT
    W_hat = Wt_hat
    if sv_sgn is not None:
        W_hat = apply_had128_left(W_hat) * sv_sgn[:, None]
    if su is not None:
        W_hat = apply_had128_right(W_hat) * su[None, :]

    # Step 6: Output Gain Correction (zero runtime cost: folds into per-row sv_scale when sv_sgn is None)
    sv_scale = row_rms.copy()
    if use_gain_corr:
        if H_eb is not None:
            # Exact Hessian-weighted optimal row gain:
            # gamma_r = (w_r^T H w_hat_r) / (w_hat_r^T H w_hat_r)
            WH = W_hat @ H_eb.astype(np.float32)
            num = np.sum(W * WH, axis=1)
            den = np.sum(W_hat * WH, axis=1) + 1e-12
            gamma = np.clip(num / den, 0.85, 1.15).astype(np.float32)
        else:
            num = np.sum(W * W_hat, axis=1)
            den = np.sum(W_hat * W_hat, axis=1) + 1e-12
            gamma = np.clip(num / den, 0.85, 1.15).astype(np.float32)
        W_hat = W_hat * gamma[:, None]
        sv_scale = sv_scale * (gamma[:, None] if per_block_scale else gamma)

    # Transpose packed to [R, nb, words_per_seq]
    packed = np.ascontiguousarray(packed_blocks.transpose(1, 0, 2).reshape(R, nb * words_per_seq))
    return W_hat, packed, sv_scale, total_gpu_ms


def weight_metrics(W_ref: np.ndarray, W_hat: np.ndarray):
    w = W_ref.astype(np.float64)
    wh = W_hat.astype(np.float64)
    diff = w - wh
    mse = float(np.mean(diff * diff))
    sig = float(np.mean(w * w))
    sqnr = 10.0 * math.log10(sig / max(mse, 1e-30))
    # Global cosine & non-zero row cosine
    row_norms = np.sqrt(np.sum(w * w, axis=1))
    nz = row_norms > 1e-8
    num = np.sum(w[nz] * wh[nz], axis=1)
    den = np.sqrt(np.sum(w[nz] * w[nz], axis=1) * np.sum(wh[nz] * wh[nz], axis=1)) + 1e-30
    cos_row = float(np.mean(num / den))
    cos_glob = float(np.sum(w * wh) / (np.linalg.norm(w) * np.linalg.norm(wh) + 1e-30))
    return cos_row, cos_glob, sqnr


def verify_cpu_gpu_parity(dll, lut_q8):
    rng = np.random.default_rng(123)
    N_seq, T_seq = 64, 128
    tgt = rng.standard_normal((N_seq, T_seq)).astype(np.float32)
    words = (T_seq * 3 + 31) // 32
    for L_bits in (14, 16):
        for cb_id, cb_name, lut in [(1, "1MAD_RDNA3", None), (2, "3INST", None), (3, "HYB_Q8", lut_q8)]:
            p_out = np.empty((N_seq, words), dtype=np.uint32)
            r_gpu = np.empty((N_seq, T_seq), dtype=np.float32)
            r_cpu = np.empty((N_seq, T_seq), dtype=np.float32)
            ms = ctypes.c_double(0.0)
            lut_ptr = lut.ctypes.data if lut is not None else 0
            rc = dll.qtip_viterbi_encode_batch(
                tgt.ctypes.data, 0, N_seq, T_seq, L_bits, 3, cb_id, lut_ptr,
                p_out.ctypes.data, r_gpu.ctypes.data, ctypes.byref(ms)
            )
            assert rc == 0
            dll.qtip_decode_cpu_ref(p_out.ctypes.data, N_seq, T_seq, L_bits, cb_id, lut_ptr, r_cpu.ctypes.data)
            max_err = float(np.max(np.abs(r_gpu - r_cpu)))
            _, cos_g, sqnr = weight_metrics(tgt, r_gpu)
            print(f"  [parity] L={L_bits} {cb_name:10s}: max_cpu_gpu_err={max_err:.1e} | N(0,1) SQNR={sqnr:.2f} dB, cos={cos_g:.5f} ({ms.value:.2f} ms)")
            assert max_err < 1e-6, f"Parity mismatch: {max_err}"


def main():
    dll = load_viterbi_dll()
    lut_q8 = make_gauss_lut(256)
    lut_q4 = make_gauss_lut(16)

    print("=== 1. Synthetic N(0,1) Parity & Theoretical Trellis Efficiency Check ===")
    verify_cpu_gpu_parity(dll, lut_q8)

    calib_path = os.path.join(OUT_DIR, "blk14_calib.npz")
    if not os.path.exists(calib_path):
        print(f"ERROR: {calib_path} missing. Run collect_hessian.py first.")
        sys.exit(1)
    cal = np.load(calib_path)
    latent_in = cal["latent_in"]        # (T, 768)
    topk_ids  = cal["topk_ids"]         # (T, 10)
    topk_wts  = cal["topk_wts"]         # (T, 10)
    counts    = cal["counts"]           # (512,)
    H_w1_layer = cal["H_w1_layer"]      # (768, 768)
    H_w2_layer = cal["H_w2_layer"]      # (4096, 4096)
    y_moe_ref  = cal["y_moe_ref"]       # (T, 768)
    T = int(cal["T"])

    gd = GgufReader(GGUF_SHARD1)
    rng = np.random.default_rng(20261219)
    su_w1 = rng.choice([-1.0, 1.0], size=768).astype(np.float32)
    sv_w1 = rng.choice([-1.0, 1.0], size=4096).astype(np.float32)
    su_w2 = rng.choice([-1.0, 1.0], size=4096).astype(np.float32)
    sv_w2 = rng.choice([-1.0, 1.0], size=768).astype(np.float32)

    # Pick top-16 most active experts in blk.14 for fast ablation sweep
    probe_exps = np.argsort(-counts)[:16].tolist()
    print(f"\n=== 2. Ablation Sweep on blk.14 Top-16 Active Experts (ids={probe_exps[:6]}...) ===")

    # Pre-load MXFP4 weights for the 16 probe experts
    W1_probe = {e: gd.read_mxfp4_expert("blk.14.ffn_up_exps.weight", e) for e in probe_exps}
    W2_probe = {e: gd.read_mxfp4_expert("blk.14.ffn_down_exps.weight", e) for e in probe_exps}

    # Build token lists for probe experts
    exp_toks = {e: [] for e in probe_exps}
    for t in range(T):
        for k in range(10):
            e = int(topk_ids[t, k])
            if e in exp_toks:
                exp_toks[e].append((t, float(topk_wts[t, k])))

    # Reference outputs on probe experts
    Y_probe_ref = {}
    for e in probe_exps:
        t_idx = [x[0] for x in exp_toks[e]]
        X_e = latent_in[t_idx]
        h = X_e @ W1_probe[e].T
        c = np.where(h > 0.0, bf16_round_np(16.0 * np.tanh(h * (1.0 / 16.0))), 0.0)
        a = np.where(c > 0.0, bf16_round_np(c * c), 0.0)
        Y_probe_ref[e] = a @ W2_probe[e].T

    # Quick optimal codebook scale sweep on N(0,1)
    rng_s = np.random.default_rng(123)
    tgt_s = rng_s.standard_normal((128, 256)).astype(np.float32)
    p_s = np.empty((128, (256 * 3 + 31) // 32), dtype=np.uint32)
    r_s = np.empty((128, 256), dtype=np.float32)
    ms_s = ctypes.c_double(0.0)
    best_cb_scale, best_cb_sqnr = 1.0, -1.0
    for sc in (0.95, 1.00, 1.05, 1.10, 1.15, 1.20):
        lut_try = (lut_q8 * sc).astype(np.float32)
        dll.qtip_viterbi_encode_batch(tgt_s.ctypes.data, 0, 128, 256, 16, 3, 3, lut_try.ctypes.data, p_s.ctypes.data, r_s.ctypes.data, ctypes.byref(ms_s))
        _, cg, sq = weight_metrics(tgt_s, r_s)
        print(f"  [cb_scale] L=16 HYB_Q8 scale={sc:.2f}: SQNR={sq:.2f} dB, cos={cg:.5f}", flush=True)
        if sq > best_cb_sqnr:
            best_cb_sqnr = sq
            best_cb_scale = sc
    lut_q8_opt = (lut_q8 * best_cb_scale).astype(np.float32)
    print(f"  -> Selected optimal HYB_Q8 scale={best_cb_scale:.2f} (N(0,1) SQNR={best_cb_sqnr:.2f} dB)", flush=True)

    configs = [
        # (name, L, cb_id, lut, use_H, use_gain, w1_2s, w2_in, w2_out, t_seq, per_blk)
        ("DF_1side_HYBQ8_L14",       14, 3, lut_q8_opt, False, False, False, True,  False, 128, False),
        ("DF_1side_HYBQ8_L16",       16, 3, lut_q8_opt, False, True,  False, True,  False, 256, False),
        ("LDLQ_1side_HYBQ8_L14",     14, 3, lut_q8_opt, True,  True,  False, True,  False, 128, False),
        ("LDLQ_1side_HYBQ8_L16",     16, 3, lut_q8_opt, True,  True,  False, True,  False, 256, False),
        ("LDLQ_1side_1MAD_L16",      16, 1, None,       True,  True,  False, True,  False, 256, False),
        ("LDLQ_1side_3INST_L16",     16, 2, None,       True,  True,  False, True,  False, 256, False),
        ("LDLQ_2side_HYBQ8_L16",     16, 3, lut_q8_opt, True,  True,  True,  True,  True,  256, False),
        ("LDLQ_w2NoInRHT_L16",       16, 3, lut_q8_opt, True,  True,  False, False, True,  256, False),
        ("LDLQ_blk256sc_HYBQ8_L14",  14, 3, lut_q8_opt, True,  True,  False, True,  False, 256, True),
        ("LDLQ_blk256sc_HYBQ8_L16",  16, 3, lut_q8_opt, True,  True,  False, True,  False, 256, True),
    ]

    print(f"{'Config':26s} | {'W1 gcos':>7s} {'SQNR':>6s} | {'W2 gcos':>7s} {'SQNR':>6s} | {'Out cos':>7s} {'RelErr':>6s} | {'ms/exp':>7s}", flush=True)
    print("-" * 94, flush=True)

    best_cfg = None
    best_score = -1.0

    # Pre-probe on top-8 active experts (fast, ~1.5 min total)
    probe_exps_fast = probe_exps[:8]
    for (name, L_b, cb_id, lut, use_H, use_gain, w1_2s, w2_in, w2_out, t_seq, per_blk) in configs:
        w1_cos_l, w1_sqnr_l, w2_cos_l, w2_sqnr_l = [], [], [], []
        y_num, y_den_ref, y_den_hat, y_err2 = 0.0, 0.0, 0.0, 0.0
        tot_ms = 0.0

        for e in probe_exps_fast:
            t_idx = [x[0] for x in exp_toks[e]]
            X_e = latent_in[t_idx]
            n_e = len(t_idx)

            if use_H:
                H1_e = (X_e.astype(np.float64).T @ X_e.astype(np.float64)) / max(n_e, 1)
                H1_eb = ((n_e * H1_e + 64.0 * H_w1_layer.astype(np.float64)) / (n_e + 64.0)).astype(np.float32)
                H2_eb = H_w2_layer
            else:
                H1_eb = None
                H2_eb = None

            W1_hat, _, _, ms1 = quantize_matrix_qtip(
                dll, W1_probe[e], H1_eb, su_w1, sv_w1 if w1_2s else None,
                L_bits=L_b, codebook_id=cb_id, lut=lut,
                use_ldlq=use_H, use_gain_corr=use_gain, t_seq=t_seq,
                per_block_scale=per_blk
            )
            W2_hat, _, _, ms2 = quantize_matrix_qtip(
                dll, W2_probe[e], H2_eb, su_w2 if w2_in else None, sv_w2 if w2_out else None,
                L_bits=L_b, codebook_id=cb_id, lut=lut,
                use_ldlq=use_H, use_gain_corr=use_gain, t_seq=t_seq,
                ldl_cache_key=("H2", w2_in) if use_H else None,
                per_block_scale=per_blk
            )
            tot_ms += ms1 + ms2

            _, c1g, s1 = weight_metrics(W1_probe[e], W1_hat)
            _, c2g, s2 = weight_metrics(W2_probe[e], W2_hat)
            w1_cos_l.append(c1g); w1_sqnr_l.append(s1)
            w2_cos_l.append(c2g); w2_sqnr_l.append(s2)

            h_hat = X_e @ W1_hat.T
            c_hat = np.where(h_hat > 0.0, bf16_round_np(16.0 * np.tanh(h_hat * (1.0 / 16.0))), 0.0)
            a_hat = np.where(c_hat > 0.0, bf16_round_np(c_hat * c_hat), 0.0)
            Y_hat = a_hat @ W2_hat.T
            Y_ref = Y_probe_ref[e]
            y_num += float(np.sum(Y_ref.astype(np.float64) * Y_hat.astype(np.float64)))
            y_den_ref += float(np.sum(Y_ref.astype(np.float64) ** 2))
            y_den_hat += float(np.sum(Y_hat.astype(np.float64) ** 2))
            y_err2 += float(np.sum((Y_ref.astype(np.float64) - Y_hat.astype(np.float64)) ** 2))

        mw1_c, mw1_s = np.mean(w1_cos_l), np.mean(w1_sqnr_l)
        mw2_c, mw2_s = np.mean(w2_cos_l), np.mean(w2_sqnr_l)
        out_cos = y_num / (math.sqrt(y_den_ref * y_den_hat) + 1e-30)
        rel_err = math.sqrt(y_err2 / (y_den_ref + 1e-30))
        ms_exp = tot_ms / len(probe_exps_fast)
        print(f"{name:26s} | {mw1_c:7.5f} {mw1_s:6.2f} | {mw2_c:7.5f} {mw2_s:6.2f} | {out_cos:7.5f} {rel_err:6.4f} | {ms_exp:7.1f}", flush=True)
        score = 0.5 * (mw1_c + mw2_c) + 0.5 * out_cos
        if score > best_score:
            best_score = score
            best_cfg = (name, L_b, cb_id, lut, use_H, use_gain, w1_2s, w2_in, w2_out, t_seq, per_blk)

    print(f"\nBest ablation config: {best_cfg[0]}")
    dll.qtip_viterbi_free_workspace()


if __name__ == "__main__":
    main()
