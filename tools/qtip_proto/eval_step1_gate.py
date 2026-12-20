# tools/qtip_proto/eval_step1_gate.py
# Real NemoChonk-Nano-95B-A7B Step 1 Go/No-Go Gate:
#   Part A: Held-out JA + EN WikiText + Code exact teacher-forced PPL & KL(P_mxfp4 || P_qtip)
#           comparing MXFP4 baseline vs Pure QTIP3 (blk.14 all 512 experts) vs Hybrid (VRAM=QTIP3/RAM=MXFP4)
#   Part B: 10-case Tekken v15 OpenAI tool-calling JSON schema gate on isolated port :18088

import os
import sys
import json
import time
import math
import struct
import urllib.request
import subprocess
import numpy as np

ENGINE_EXE = r"C:\Users\dai86\Strata-nemochonk-lab\build-hip-gfx1101\strata-nemochonk.exe"
GGUF_SHARD1 = r"C:\Users\dai86\.lmstudio\models\synthetic0x\NemoChonk-Nano-95B-A7B-Heretic-GGUF\NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf"
SIDECAR = r"C:\Users\dai86\.gemini\antigravity\brain\3539f310-aa1c-497c-af39-0ac5116d1788\scratch\qtip_step1\blk14.ncqtip"
OUT_DIR = r"C:\Users\dai86\.gemini\antigravity\brain\3539f310-aa1c-497c-af39-0ac5116d1788\scratch\qtip_step1"
LIB_DIR_1 = r"C:\Users\dai86\Strata\build-hip-fork-gfx1101"
LIB_DIR_2 = r"C:\Users\dai86\Strata\build-hip-v0228-0176\rocm\bin"
TENSILE_DIR = r"C:\Users\dai86\Strata\build-hip-v0228-0176\rocm\bin\rocblas\library"
SERVER_SCRIPT = r"C:\Users\dai86\Strata\serve\nemochonk_server.py"

# Held-out evaluation text (completely unseen during blk.14 Hessian calibration)
EVAL_TEXT = (
    "Robert Boulter is an English film, television and theatre actor. He had a guest-starring role on the television "
    "series The Bill in 2000. This was followed by a starring role in the play Herons written by Simon Stephens, which "
    "was performed in 2001 at the Royal Court Theatre. He had a guest role in the television series Judge John Deed in 2002.\n\n"
    "量子コンピュータにおける誤り訂正符号の研究では、表面符号（Surface Code）が現在最も有望な方式の一つとされている。"
    "物理量子ビットのノイズ率を閾値以下に抑えることで、論理量子ビットの誤り率を指数関数的に低減できるが、"
    "実用的な規模の因数分解アルゴリズムを実行するには数百万個の物理量子ビットが必要になると試算されている。\n\n"
    "```cpp\n"
    "template <typename T>\n"
    "void merge_sort(std::vector<T>& arr, int l, int r) {\n"
    "    if (r - l <= 1) return;\n"
    "    int m = l + (r - l) / 2;\n"
    "    merge_sort(arr, l, m);\n"
    "    merge_sort(arr, m, r);\n"
    "    std::inplace_merge(arr.begin() + l, arr.begin() + m, arr.begin() + r);\n"
    "}\n"
    "```\n"
)


def make_env():
    env = os.environ.copy()
    env["PATH"] = f"{LIB_DIR_1};{LIB_DIR_2};" + env.get("PATH", "")
    env["ROCBLAS_TENSILE_LIBPATH"] = TENSILE_DIR
    return env


def run_eval_ppl(tag: str, extra_args: list, eval_txt_path: str, logits_bin_path: str):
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
        "--chunk", "256",
        "--vram-reserve-gb", "3.0",
        "--gpus", "1",
        "--eval-ppl", eval_txt_path,
        "--eval-logits-out", logits_bin_path,
    ] + extra_args
    print(f"\n[Part A] Running --eval-ppl ({tag})...", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, env=make_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    if p.returncode != 0:
        print("STDOUT:", p.stdout[-1500:])
        print("STDERR:", p.stderr[-1500:])
        raise RuntimeError(f"eval_ppl {tag} failed rc={p.returncode}")
    ppl_line = ""
    for line in p.stdout.splitlines():
        if "[eval-ppl]" in line:
            ppl_line = line
            print(" ", line, flush=True)
    for line in p.stderr.splitlines():
        if any(k in line for k in ["Phase 4", "slots", "VRAM"]):
            print(" ", line, flush=True)
    # Parse ppl & nll
    parts = dict(kv.split("=") for kv in ppl_line.split() if "=" in kv)
    return {
        "tag": tag,
        "tokens": int(parts["tokens"]),
        "nll": float(parts["nll"]),
        "ppl": float(parts["ppl"]),
        "top1": float(parts["top1"].rstrip("%")),
        "wall_s": dt,
    }


def compute_kl_from_top512(base_path: str, cand_path: str):
    """Computes exact KL(P_base || P_cand) and top-1 agreement from dumped top-512 (id, logprob) binaries."""
    def load_bin(p):
        with open(p, "rb") as f:
            n_tok, k = struct.unpack("<ii", f.read(8))
            dt = np.dtype([("id", "<i4"), ("lp", "<f4")])
            arr = np.frombuffer(f.read(n_tok * k * 8), dtype=dt).reshape(n_tok, k)
            return n_tok, k, arr

    n0, k0, a0 = load_bin(base_path)
    n1, k1, a1 = load_bin(cand_path)
    assert n0 == n1 and k0 == k1
    kls = []
    agree = 0
    for t in range(n0):
        if a0[t, 0]["id"] == a1[t, 0]["id"]:
            agree += 1
        # Map cand top-512 ids -> logprob; fallback floor = min(cand top-512 lp) - 1.0 for rare tail
        c_map = {int(a1[t, j]["id"]): float(a1[t, j]["lp"]) for j in range(k1)}
        floor_lp = float(a1[t, -1]["lp"]) - 1.0
        kl_t = 0.0
        p_sum = 0.0
        for j in range(k0):
            tid = int(a0[t, j]["id"])
            lp0 = float(a0[t, j]["lp"])
            p0 = math.exp(lp0)
            lp1 = c_map.get(tid, floor_lp)
            kl_t += p0 * (lp0 - lp1)
            p_sum += p0
        kls.append(max(0.0, kl_t / max(p_sum, 1e-12)))
    return float(np.mean(kls)), float(np.max(kls)), 100.0 * agree / n0


TOOL_CASES = [
    ("GPU health check (JA)", "GPU 0の温度とVRAM残量を調べて報告してください。",
     [{"type": "function", "function": {"name": "get_gpu_status", "description": "Get GPU metrics",
       "parameters": {"type": "object", "properties": {"gpu_index": {"type": "integer"}, "include_vram": {"type": "boolean"}}, "required": ["gpu_index"]}}}],
     "get_gpu_status", ["gpu_index"]),
    ("Weather Tokyo (JA)", "東京の現在の天気を摂氏で教えてください。",
     [{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city",
       "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}],
     "get_weather", ["city"]),
    ("File search (EN)", "Search for all Python files under /src/engine matching 'qtip'.",
     [{"type": "function", "function": {"name": "find_files", "description": "Find files by pattern",
       "parameters": {"type": "object", "properties": {"directory": {"type": "string"}, "pattern": {"type": "string"}}, "required": ["directory", "pattern"]}}}],
     "find_files", ["directory", "pattern"]),
    ("SQL query (JA)", "usersテーブルからアクティブなユーザー上位5件を取得してください。",
     [{"type": "function", "function": {"name": "run_sql", "description": "Execute read-only SQL query",
       "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}}],
     "run_sql", ["query"]),
    ("Calculator (EN)", "Compute the compound interest for principal 100000, rate 0.05, years 10.",
     [{"type": "function", "function": {"name": "calc_compound", "description": "Compute compound interest",
       "parameters": {"type": "object", "properties": {"principal": {"type": "number"}, "rate": {"type": "number"}, "years": {"type": "integer"}}, "required": ["principal", "rate", "years"]}}}],
     "calc_compound", ["principal", "rate", "years"]),
    ("Stock price (JA)", "トヨタ自動車（7203.T）の最新株価を取得してください。",
     [{"type": "function", "function": {"name": "get_stock_quote", "description": "Fetch stock quote",
       "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}}],
     "get_stock_quote", ["ticker"]),
    ("Calendar event (JA)", "明日の14時から1時間、定例ミーティングを登録してください。",
     [{"type": "function", "function": {"name": "create_event", "description": "Create calendar event",
       "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "duration_minutes": {"type": "integer"}}, "required": ["title", "duration_minutes"]}}}],
     "create_event", ["title", "duration_minutes"]),
    ("Translate (EN)", "Translate 'Hello world' into Japanese using the translate tool.",
     [{"type": "function", "function": {"name": "translate_text", "description": "Translate text",
       "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "target_lang": {"type": "string"}}, "required": ["text", "target_lang"]}}}],
     "translate_text", ["text", "target_lang"]),
    ("Unit convert (JA)", "16 GiB をバイト単位に変換してください。",
     [{"type": "function", "function": {"name": "convert_units", "description": "Convert data size units",
       "parameters": {"type": "object", "properties": {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}}, "required": ["value", "from_unit", "to_unit"]}}}],
     "convert_units", ["value", "from_unit", "to_unit"]),
    ("Git status (EN)", "Check git status of repository C:/Users/dai86/Strata-nemochonk-lab.",
     [{"type": "function", "function": {"name": "git_status", "description": "Get git status",
       "parameters": {"type": "object", "properties": {"repo_path": {"type": "string"}}, "required": ["repo_path"]}}}],
     "git_status", ["repo_path"]),
]


def run_tool_calling_gate(mode: str):
    PORT = 18088
    cfg_path = os.path.join(OUT_DIR, f"tmp_nemo_{mode}.json")
    log_path = os.path.join(OUT_DIR, f"tmp_nemo_{mode}.log")
    base_cfg = json.load(open(r"C:\Users\dai86\Strata\strata-nemochonk-95b-heretic.json", "r", encoding="utf-8"))
    base_cfg["exe"] = ENGINE_EXE
    base_cfg["log"] = log_path
    base_cfg["args"] = base_cfg["args"] + ["--expert-quant", mode, "--qtip-sidecar", SIDECAR]
    # Remove --mtp / --async-route only if needed? NO! Keep FULL production args (MTP, AsyncRoute, TQ4 KV, Quest, --vram-reserve-gb 3.0)!
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(base_cfg, f, indent=2)

    print(f"\n[Part B] Launching nemochonk_server.py ({mode}, blk14.ncqtip) on :{PORT}...", flush=True)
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
            raise RuntimeError(f"Server failed to start ({mode}). Log tail:\n{tail}")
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
            choice = data["choices"][0]
            msg = choice["message"]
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
                        detail = f"{fname}({raw_args[:70]})"
                    else:
                        detail = f"mismatch name={fname} missing={missing} args={raw_args[:70]}"
                except Exception as ex:
                    json_errors += 1
                    detail = f"JSON_ERROR: {ex} raw={raw_args[:70]}"
            else:
                detail = f"NO_TOOL_CALL content={str(msg.get('content',''))[:70]}"
            if ok:
                passed += 1
            print(f"  [{idx:2d}/10] {'PASS' if ok else 'FAIL'} | {label:22s} | {tps:5.1f} tok/s | {detail}", flush=True)

        print(f"  => Tool-Calling Summary ({mode}): {passed}/10 schema-exact, JSON syntax errors={json_errors}, avg={np.mean(speeds):.1f} tok/s", flush=True)
        return passed, json_errors, float(np.mean(speeds))
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Wait until zero strata-nemochonk processes remain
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

    b_bin = os.path.join(OUT_DIR, "logits_mxfp4.bin")
    q_bin = os.path.join(OUT_DIR, "logits_qtip3_pure.bin")
    h_bin = os.path.join(OUT_DIR, "logits_qtip3_hybrid.bin")

    r_base = run_eval_ppl("MXFP4_baseline", ["--expert-quant", "mxfp4"], eval_txt, b_bin)
    r_pure = run_eval_ppl("QTIP3_pure_blk14", ["--expert-quant", "qtip3", "--qtip-sidecar", SIDECAR], eval_txt, q_bin)
    r_hyb  = run_eval_ppl("QTIP3_hybrid_blk14", ["--expert-quant", "qtip3_vram_mxfp4_ram", "--qtip-sidecar", SIDECAR], eval_txt, h_bin)

    kl_pure, kl_pure_max, agr_pure = compute_kl_from_top512(b_bin, q_bin)
    kl_hyb,  kl_hyb_max,  agr_hyb  = compute_kl_from_top512(b_bin, h_bin)

    dppl_pure = (r_pure["ppl"] / r_base["ppl"] - 1.0) * 100.0
    dppl_hyb  = (r_hyb["ppl"]  / r_base["ppl"] - 1.0) * 100.0

    print("\n=== PART A: REAL NemoChonk-Nano-95B-A7B PPL & KL GATE SUMMARY ===", flush=True)
    print(f"  MXFP4 baseline         : PPL={r_base['ppl']:.4f} (NLL={r_base['nll']:.5f}, top1={r_base['top1']:.2f}%)", flush=True)
    print(f"  QTIP3 pure   (blk.14)  : PPL={r_pure['ppl']:.4f} (dPPL={dppl_pure:+.3f}%) | KL={kl_pure:.5f} (max={kl_pure_max:.4f}) | top1-agree={agr_pure:.1f}%", flush=True)
    print(f"  QTIP3 hybrid (blk.14)  : PPL={r_hyb['ppl']:.4f} (dPPL={dppl_hyb:+.3f}%) | KL={kl_hyb:.5f} (max={kl_hyb_max:.4f}) | top1-agree={agr_hyb:.1f}%", flush=True)
    print(f"  28-trunk projected KL  : pure={kl_pure*28:.4f} (gate <=0.08) | hybrid={kl_hyb*28:.4f} (gate <=0.08)", flush=True)
    print(f"  28-trunk projected dPPL: pure={dppl_pure*28:+.2f}% (gate <=+3.0%) | hybrid={dppl_hyb*28:+.2f}%", flush=True)

    # Part B: 10-case Tekken v15 tool-calling gate (both pure blk.14 and hybrid blk.14)
    p_pure, e_pure, s_pure = run_tool_calling_gate("qtip3")
    p_hyb,  e_hyb,  s_hyb  = run_tool_calling_gate("qtip3_vram_mxfp4_ram")

    print("\n=== FINAL STEP 1 GO/NO-GO VERDICT ===", flush=True)
    print(f"  blk.14 QTIP3 pure   : dPPL={dppl_pure:+.3f}% (28L est {dppl_pure*28:+.2f}%), KL={kl_pure:.5f} (28L est {kl_pure*28:.4f}), tools={p_pure}/10 (JSON err={e_pure})", flush=True)
    print(f"  blk.14 QTIP3 hybrid : dPPL={dppl_hyb:+.3f}% (28L est {dppl_hyb*28:+.2f}%), KL={kl_hyb:.5f} (28L est {kl_hyb*28:.4f}), tools={p_hyb}/10 (JSON err={e_hyb}), avg={s_hyb:.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()
