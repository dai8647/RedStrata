# tools/qtip_proto/collect_hessian.py
# Collects real blk.14 MoE input activations, Clamped ReLU^2 sparsity, and
# Empirical-Bayes shrunk Hessians from NemoChonk-Nano-95B-A7B via --dump-taps
# (zero modifications to the existing engine).

import os
import sys
import time
import struct
import subprocess
import numpy as np

GGUF_SHARD1 = r"C:\Users\dai86\.lmstudio\models\synthetic0x\NemoChonk-Nano-95B-A7B-Heretic-GGUF\NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf"
ENGINE_EXE  = r"C:\Users\dai86\Strata\build-hip-fork-gfx1101\strata-nemochonk.exe"
LIB_DIR_1   = r"C:\Users\dai86\Strata\build-hip-fork-gfx1101"
LIB_DIR_2   = r"C:\Users\dai86\Strata\build-hip-v0228-0176\rocm\bin"
TENSILE_DIR = r"C:\Users\dai86\Strata\build-hip-v0228-0176\rocm\bin\rocblas\library"

OUT_DIR = r"C:\Users\dai86\.gemini\antigravity\brain\3539f310-aa1c-497c-af39-0ac5116d1788\scratch\qtip_step1"

# Rich calibration text covering JA technical prose, Python/C++ code, and Tekken v15 tool-calling JSON
CALIB_PROMPT = (
    "以下はAMD RDNA3アーキテクチャ（RX 7800 XT, gfx1101）における大規模MoE言語モデルの推論最適化に関する技術解説です。"
    "NemoChonk-Nano-95B-A7Bは28層のトランクMoEと1層のMTP MoEを備え、各層512エキスパートのうちトークンごとにTop-10を選択します。"
    "Latent MoE構造により次元3072から768へ圧縮された後、w1(768->4096)とClamped ReLU二乗活性化を経てw2(4096->768)へ射影されます。"
    "VRAM容量16GBの制約下では、量子化ビット幅を4.25bpwのMXFP4から3.0bpwのBitshift Trellisへ圧縮することで、常駐エキスパート数を85から119へ約40%拡大できます。\n\n"
    "```python\n"
    "import numpy as np\n"
    "def hadamard_128(x: np.ndarray) -> np.ndarray:\n"
    "    h = x.reshape(-1, 128).copy()\n"
    "    step = 1\n"
    "    while step < 128:\n"
    "        h = h.reshape(-1, 128 // (2 * step), 2, step)\n"
    "        a, b = h[:, :, 0, :].copy(), h[:, :, 1, :].copy()\n"
    "        h[:, :, 0, :] = a + b\n"
    "        h[:, :, 1, :] = a - b\n"
    "        step *= 2\n"
    "    return h.reshape(x.shape) * (1.0 / np.sqrt(128.0))\n"
    "```\n\n"
    "ユーザーからの依頼: サーバーのGPU温度と空きVRAM容量を確認し、閾値を超えていれば警告ログを出力してください。\n"
    "Available tool schema: {\"type\":\"function\",\"function\":{\"name\":\"get_gpu_status\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"gpu_index\":{\"type\":\"integer\"},\"include_vram\":{\"type\":\"boolean\"}},\"required\":[\"gpu_index\"]}}}\n"
    "Tool call JSON: {\"name\": \"get_gpu_status\", \"arguments\": {\"gpu_index\": 0, \"include_vram\": true}}\n"
    "Tool result JSON: {\"gpu_index\": 0, \"temp_c\": 58, \"vram_free_mib\": 3412, \"status\": \"healthy\"}\n"
    "回答: GPU 0の温度は58℃、空きVRAMは3,412 MiBであり、ステータスはhealthy（正常）です。閾値内であるため警告ログの出力は不要です。\n\n"
    "In numerical linear algebra, LDLQ quantization minimizes the Hessian-weighted squared error "
    "tr((W - W_hat) H (W - W_hat)^T) by decomposing H = L D L^T and propagating quantization residuals "
    "across columns. When combined with randomized Hadamard incoherence processing (RHT) and a bitshift "
    "trellis codebook, the weight distribution approaches isotropic Gaussian, enabling near-Shannon-limit "
    "rate-distortion performance at 3.0 bits per weight while keeping runtime decoding simple."
)


class GgufReader:
    """Minimal zero-dependency GGUF v3 reader for NemoChonk tensors."""
    def __init__(self, path: str):
        self.path = path
        self.tensors = {}
        self.data_offset = 0
        self._parse()

    @staticmethod
    def _read_str(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    @staticmethod
    def _skip_val(f, vt: int):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if vt in sizes:
            f.seek(sizes[vt], 1)
        elif vt == 8:
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)
        elif vt == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et in sizes:
                f.seek(cnt * sizes[et], 1)
            elif et == 8:
                for _ in range(cnt):
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, 1)
            else:
                for _ in range(cnt):
                    GgufReader._skip_val(f, et)
        else:
            raise ValueError(f"Unknown GGUF val type {vt}")

    def _parse(self):
        with open(self.path, "rb") as f:
            magic = f.read(4)
            assert magic == b"GGUF", f"Bad magic: {magic}"
            ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            alignment = 32
            for _ in range(n_kv):
                k = self._read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                if k == "general.alignment" and vt == 4:
                    alignment = struct.unpack("<I", f.read(4))[0]
                else:
                    self._skip_val(f, vt)
            for _ in range(n_tensors):
                name = self._read_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                ttype, off = struct.unpack("<IQ", f.read(12))
                self.tensors[name] = (dims, ttype, off)
            pos = f.tell()
            self.data_offset = (pos + alignment - 1) // alignment * alignment

    def read_tensor_f32(self, name: str) -> np.ndarray:
        dims, ttype, off = self.tensors[name]
        # GGML dims are (ne0, ne1, ne2, ...) -> NumPy shape reversed (..., ne1, ne0)
        shape = tuple(reversed([d for d in dims if d > 1] or [1]))
        n_elems = 1
        for d in dims:
            n_elems *= d
        with open(self.path, "rb") as f:
            f.seek(self.data_offset + off)
            if ttype == 0:  # F32
                arr = np.frombuffer(f.read(n_elems * 4), dtype=np.float32).copy()
            elif ttype == 1:  # F16
                arr = np.frombuffer(f.read(n_elems * 2), dtype=np.float16).astype(np.float32)
            elif ttype == 8:  # Q8_0 (34 bytes per 32 elems: 2B fp16 d + 32B int8 qs)
                nb = n_elems // 32
                raw = np.frombuffer(f.read(nb * 34), dtype=np.uint8).reshape(nb, 34)
                d = raw[:, :2].copy().view(np.float16).astype(np.float32)  # (nb, 1)
                qs = raw[:, 2:].view(np.int8).astype(np.float32)          # (nb, 32)
                arr = (d * qs).reshape(-1)
            elif ttype == 39:  # MXFP4 (17 bytes per 32 elems: 1B e8m0 + 16B nibbles)
                nb = n_elems // 32
                raw = np.frombuffer(f.read(nb * 17), dtype=np.uint8).reshape(nb, 17)
                arr = dequant_mxfp4_raw(raw)
            else:
                raise NotImplementedError(f"Unsupported ggml_type {ttype} for {name}")
        return arr.reshape(shape)

    def read_mxfp4_expert(self, name: str, expert_idx: int) -> np.ndarray:
        """Read a single expert slice [rows, cols] from a 3D MXFP4 tensor (cols, rows, 512, 1)."""
        dims, ttype, off = self.tensors[name]
        assert ttype == 39, f"Expected MXFP4 (39), got {ttype}"
        cols, rows, n_exp = int(dims[0]), int(dims[1]), int(dims[2])
        assert 0 <= expert_idx < n_exp
        nb_per_exp = (rows * cols) // 32
        exp_bytes = nb_per_exp * 17
        with open(self.path, "rb") as f:
            f.seek(self.data_offset + off + expert_idx * exp_bytes)
            raw = np.frombuffer(f.read(exp_bytes), dtype=np.uint8).reshape(nb_per_exp, 17)
        return dequant_mxfp4_raw(raw).reshape(rows, cols)


_E2M1_LUT = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
], dtype=np.float32)


def dequant_mxfp4_raw(raw_nb17: np.ndarray) -> np.ndarray:
    """Bit-exact match to nc_gguf.hpp:436-451."""
    nb = raw_nb17.shape[0]
    e = raw_nb17[:, 0].astype(np.uint32)
    sc_bits = np.where(e != 0, e << np.uint32(23), np.uint32(0))
    sc = sc_bits.view(np.float32)[:, None]  # (nb, 1)
    qs = raw_nb17[:, 1:]                    # (nb, 16)
    lo = _E2M1_LUT[qs & 0x0F]
    hi = _E2M1_LUT[qs >> 4]
    out = np.empty((nb, 32), dtype=np.float32)
    out[:, :16] = lo * sc
    out[:, 16:] = hi * sc
    return out.reshape(-1)


def bf16_round_np(x: np.ndarray) -> np.ndarray:
    """Bit-exact round-to-nearest-even FP32 -> BF16 -> FP32."""
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u_r = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return u_r.view(np.float32)


def run_dump_taps(taps_dir: str):
    os.makedirs(taps_dir, exist_ok=True)
    b13 = os.path.join(taps_dir, "block_13_streams.bin")
    if os.path.exists(b13) and os.path.getsize(b13) > 0:
        print(f"[collect_hessian] Reusing existing {b13} ({os.path.getsize(b13)} B)")
        return
    env = os.environ.copy()
    env["PATH"] = f"{LIB_DIR_1};{LIB_DIR_2};" + env.get("PATH", "")
    env["ROCBLAS_TENSILE_LIBPATH"] = TENSILE_DIR
    cmd = [
        ENGINE_EXE,
        "--model", GGUF_SHARD1,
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
        "--dump-taps", taps_dir,
    ]
    print("[collect_hessian] Running strata-nemochonk --dump-taps ...")
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(f"[collect_hessian] Finished in {time.time()-t0:.1f}s rc={p.returncode}")
    if p.returncode != 0:
        print("STDOUT:", p.stdout[-1500:])
        print("STDERR:", p.stderr[-1500:])
        raise RuntimeError(f"strata-nemochonk failed with rc={p.returncode}")
    for line in p.stderr.splitlines():
        if any(k in line for k in ["Prompt tokens", "Dumped parity", "slots", "VRAM", "split"]):
            print("  ", line)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    taps_dir = os.path.join(OUT_DIR, "taps_cal")
    run_dump_taps(taps_dir)

    b13_path = os.path.join(taps_dir, "block_13_streams.bin")
    streams = np.fromfile(b13_path, dtype=np.float32)
    H = 3072
    R = 3
    assert streams.size % (R * H) == 0, f"Unexpected streams size {streams.size}"
    T = streams.size // (R * H)
    streams = streams.reshape(T, R, H)
    print(f"[collect_hessian] Loaded block_13_streams.bin: T={T}, shape={streams.shape}")

    gd = GgufReader(GGUF_SHARD1)
    hc_moe_read = gd.read_tensor_f32("blk.14.hc_moe_read.weight").reshape(R)
    pre_norm_w  = gd.read_tensor_f32("blk.14.ffn_pre_exp_norm.weight").reshape(H)
    gate_w      = gd.read_tensor_f32("blk.14.ffn_gate_inp.weight")     # (512, 3072)
    router_bias = gd.read_tensor_f32("blk.14.exp_probs_b.bias").reshape(512)
    down_proj_w = gd.read_tensor_f32("blk.14.ffn_latent_down.weight")  # (768, 3072)

    # Exact k_wide_read_rmsnorm (nc_kernels.cu:174-224)
    factors = 1.0 / (1.0 + np.exp(-hc_moe_read))
    mixed = bf16_round_np(np.tensordot(streams, factors, axes=([1], [0])))  # (T, 3072)
    inv_rms = 1.0 / np.sqrt(np.mean(mixed * mixed, axis=1, keepdims=True) + 1e-5)
    shortcut_in = bf16_round_np(mixed * inv_rms * pre_norm_w[None, :])      # (T, 3072)

    # Router top-10 (sigmoid(logits) + bias, weights = norm(sigmoid) * 3.16)
    router_logits = shortcut_in @ gate_w.T  # (T, 512)
    sig = 1.0 / (1.0 + np.exp(-router_logits))
    scores = sig + router_bias[None, :]
    topk_ids = np.argpartition(-scores, 10, axis=1)[:, :10]
    # Sort each row's top-10 by descending score
    row_idx = np.arange(T)[:, None]
    order = np.argsort(-scores[row_idx, topk_ids], axis=1)
    topk_ids = topk_ids[row_idx, order].astype(np.int32)
    raw_wts = sig[row_idx, topk_ids]
    topk_wts = (raw_wts / np.sum(raw_wts, axis=1, keepdims=True) * 3.16).astype(np.float32)

    # Latent down projection
    latent_in = bf16_round_np(shortcut_in @ down_proj_w.T)  # (T, 768)
    print(f"[collect_hessian] latent_in: shape={latent_in.shape}, std={latent_in.std():.4f}, amax={np.abs(latent_in).max():.4f}")

    # Expert activation histogram
    counts = np.bincount(topk_ids.ravel(), minlength=512)
    n_active_exp = int(np.sum(counts > 0))
    top_exps = np.argsort(-counts)[:16]
    print(f"[collect_hessian] blk.14 active experts: {n_active_exp}/512, top-5 counts={counts[top_exps[:5]].tolist()}, top-5 ids={top_exps[:5].tolist()}")

    # Layer-wide H_w1 (768, 768)
    H_w1_layer = (latent_in.astype(np.float64).T @ latent_in.astype(np.float64)) / float(T)

    # Compute exact w1 -> Clamped ReLU^2 -> w2 for all active experts to measure:
    #   1) Real Clamped ReLU^2 element-wise & 32-element block zero sparsity
    #   2) Layer-wide H_w2 (4096, 4096) & per-expert diagonal H_w2
    #   3) Reference blk.14 routed MoE output Y_ref (T, 768)
    H_w2_layer = np.zeros((4096, 4096), dtype=np.float64)
    H_w2_diag_exp = np.zeros((512, 4096), dtype=np.float32)
    H_w1_diag_exp = np.zeros((512, 768), dtype=np.float32)
    y_moe_ref = np.zeros((T, 768), dtype=np.float32)

    total_inter_vecs = 0
    total_elem_zeros = 0
    total_blk32_zeros = 0
    total_blk32_count = 0

    t0 = time.time()
    # Map each expert -> list of (t, wt)
    exp_tokens = [[] for _ in range(512)]
    for t in range(T):
        for k in range(10):
            exp_tokens[int(topk_ids[t, k])].append((t, float(topk_wts[t, k])))

    for e in range(512):
        toks = exp_tokens[e]
        if not toks:
            continue
        t_idx = np.array([x[0] for x in toks], dtype=np.int32)
        wts = np.array([x[1] for x in toks], dtype=np.float32)
        X_e = latent_in[t_idx]  # (n_e, 768)
        H_w1_diag_exp[e] = np.mean(X_e * X_e, axis=0)

        W1_e = gd.read_mxfp4_expert("blk.14.ffn_up_exps.weight", e)    # (4096, 768)
        W2_e = gd.read_mxfp4_expert("blk.14.ffn_down_exps.weight", e)  # (768, 4096)

        h = X_e @ W1_e.T  # (n_e, 4096)
        # Exact d_clamped_relu2 (clamp=16.0): nc_kernels.cu:109-114
        pos = h > 0.0
        c = np.where(pos, bf16_round_np(16.0 * np.tanh(h * (1.0 / 16.0))), 0.0)
        a = np.where(c > 0.0, bf16_round_np(c * c), 0.0)  # (n_e, 4096)

        # Measure real sparsity
        total_inter_vecs += a.shape[0]
        total_elem_zeros += int(np.sum(a == 0.0))
        a_blk = a.reshape(a.shape[0], 128, 32)
        blk_max = np.max(np.abs(a_blk), axis=2)
        total_blk32_zeros += int(np.sum(blk_max == 0.0))
        total_blk32_count += blk_max.size

        a64 = a.astype(np.float64)
        H_w2_layer += a64.T @ a64
        H_w2_diag_exp[e] = np.mean(a * a, axis=0)

        out_e = a @ W2_e.T  # (n_e, 768)
        for i_row, t_pos in enumerate(t_idx):
            y_moe_ref[t_pos] += wts[i_row] * out_e[i_row]

    H_w2_layer /= float(max(total_inter_vecs, 1))
    elem_sp = 100.0 * total_elem_zeros / max(total_inter_vecs * 4096, 1)
    blk32_sp = 100.0 * total_blk32_zeros / max(total_blk32_count, 1)
    print(f"[collect_hessian] Processed {n_active_exp} active experts ({total_inter_vecs} evals) in {time.time()-t0:.1f}s")
    print(f"[collect_hessian] REAL Clamped ReLU^2 sparsity: element-zero={elem_sp:.2f}%, 32-elem block-zero={blk32_sp:.2f}%")
    print(f"[collect_hessian] y_moe_ref std={y_moe_ref.std():.4f}, norm_mean={np.linalg.norm(y_moe_ref, axis=1).mean():.4f}")

    out_npz = os.path.join(OUT_DIR, "blk14_calib.npz")
    np.savez(
        out_npz,
        T=T,
        latent_in=latent_in,
        topk_ids=topk_ids,
        topk_wts=topk_wts,
        counts=counts,
        H_w1_layer=H_w1_layer.astype(np.float32),
        H_w2_layer=H_w2_layer.astype(np.float32),
        H_w1_diag_exp=H_w1_diag_exp,
        H_w2_diag_exp=H_w2_diag_exp,
        y_moe_ref=y_moe_ref,
        elem_sparsity_pct=np.float32(elem_sp),
        blk32_sparsity_pct=np.float32(blk32_sp),
    )
    print(f"[collect_hessian] Saved {out_npz}")


if __name__ == "__main__":
    main()
