# tools/qtip_proto/eval_step4_ab.py
# Step 4 Full 29-Layer Live A/B Evaluation on RX 7800 XT 16GB + Ryzen 5 5500 + 96GB RAM:
#   Baseline : Production MXFP4 (--dense-quant q6all --vram-reserve-gb 3.0 --expert-quant mxfp4)
#   Candidate: Full 29-layer Hybrid (--expert-quant qtip3_vram_mxfp4_ram --qtip-sidecar ...QTIP3-L14.ncqtip)
# Measures:
#   1. Exact 29-layer held-out PPL & KL(P_mxfp4 || P_hybrid) on 313 JA+EN+Code tokens
#   2. VRAM resident slots (85 -> ~127/512) & boot stability
#   3. Live HTTP E2E speed & quality: JA 512T (T=0.7), Code (Python/C++), 2-turn Tekken v15 Tool Calling

import os
import sys
import json
import time
import urllib.request
import subprocess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_step1_gate import (
    ENGINE_EXE, GGUF_SHARD1, OUT_DIR, SERVER_SCRIPT, EVAL_TEXT,
    make_env, run_eval_ppl, compute_kl_from_top512,
)

FULL_SIDECAR = r"C:\Users\dai86\.lmstudio\models\synthetic0x\NemoChonk-Nano-95B-A7B-Heretic-GGUF\NemoChonk-Nano-95B-A7B-Heretic-QTIP3-L14.ncqtip"
PROD_JSON    = r"C:\Users\dai86\Strata\strata-nemochonk-95b-heretic.json"
PORT         = 18088


def kill_strata():
    for _ in range(30):
        chk = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-Process -Name 'strata-nemochonk' -ErrorAction SilentlyContinue | Stop-Process -Force; (Get-Process -Name 'strata-nemochonk' -ErrorAction SilentlyContinue).Count"],
            capture_output=True, text=True
        )
        if chk.stdout.strip() in ("", "0"):
            break
        time.sleep(0.5)


def http_chat(payload: dict, timeout: int = 180):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.time() - t0
    return data, dt


def run_live_suite(tag: str, extra_args: list):
    cfg_path = os.path.join(OUT_DIR, f"step4_{tag}.json")
    log_path = os.path.join(OUT_DIR, f"step4_{tag}.log")
    if os.path.exists(log_path):
        os.remove(log_path)
    cfg = json.load(open(PROD_JSON, "r", encoding="utf-8"))
    cfg["exe"] = ENGINE_EXE
    cfg["log"] = log_path
    cfg["args"] = cfg["args"] + extra_args
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"\n[Step 4 E2E] Starting {tag} on :{PORT}...", flush=True)
    proc = subprocess.Popen(
        [sys.executable, SERVER_SCRIPT, "--config", cfg_path, "--port", str(PORT)],
        cwd=r"C:\Users\dai86\Strata",
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 240:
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
        boot_s = time.time() - t0
        if not ready:
            tail = open(log_path, "r", encoding="utf-8", errors="replace").read()[-3000:] if os.path.exists(log_path) else ""
            raise RuntimeError(f"Server {tag} failed to start. Log tail:\n{tail}")
        print(f"  READY in {boot_s:.1f}s", flush=True)
        # Extract VRAM slots line from log
        log_txt = open(log_path, "r", encoding="utf-8", errors="replace").read()
        for line in log_txt.splitlines():
            if any(k in line for k in ["Phase 4", "slots/MoE", "Total VRAM experts", "[split]"]):
                print(" ", line, flush=True)

        # 1) JA 512T (T=0.7, matching production baseline benchmark)
        ja_data, ja_dt = http_chat({
            "model": cfg["model_name"],
            "messages": [{"role": "user", "content": "大規模言語モデルにおけるMoE（Mixture of Experts）のルーティング最適化とVRAMオフロード技術について、実務エンジニア向けに日本語で500文字程度で詳しく解説してください。"}],
            "temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.01,
            "max_tokens": 512, "stream": False,
        })
        ja_tim = ja_data.get("timings", {})
        ja_tps = ja_tim.get("predicted_per_second", ja_data["usage"]["completion_tokens"] / max(ja_dt, 1e-6))
        ja_n   = ja_data["usage"]["completion_tokens"]
        ja_txt = ja_data["choices"][0]["message"].get("content", "")
        print(f"  [1] JA 512T (T=0.7): {ja_tps:5.2f} tok/s ({ja_n} toks, wall={ja_dt:.2f}s) | preview={ja_txt[:60].replace(chr(10),' ')}", flush=True)

        # 2) Python Code Gen (T=0.0)
        code_data, code_dt = http_chat({
            "model": cfg["model_name"],
            "messages": [{"role": "user", "content": "Write a clean Python function `lru_cache_sim(capacity: int, ops: list)` that implements an O(1) LRU cache with get/put operations using OrderedDict, and include 3 assert tests."}],
            "temperature": 0.0, "max_tokens": 512, "stream": False,
        })
        code_tim = code_data.get("timings", {})
        code_tps = code_tim.get("predicted_per_second", code_data["usage"]["completion_tokens"] / max(code_dt, 1e-6))
        code_n   = code_data["usage"]["completion_tokens"]
        print(f"  [2] Code 512T (T=0): {code_tps:5.2f} tok/s ({code_n} toks, wall={code_dt:.2f}s)", flush=True)

        # 3) 2-Turn Tekken v15 Tool Calling (T=0.0)
        tools = [{
            "type": "function",
            "function": {
                "name": "get_gpu_status",
                "description": "Return current GPU temperature, free VRAM in MiB, and health status.",
                "parameters": {
                    "type": "object",
                    "properties": {"gpu_index": {"type": "integer"}},
                    "required": ["gpu_index"],
                },
            },
        }]
        t1_data, t1_dt = http_chat({
            "model": cfg["model_name"],
            "messages": [{"role": "user", "content": "GPU 0の現在の温度・空きVRAM・ステータスを確認して日本語で簡潔に報告してください。"}],
            "tools": tools, "tool_choice": "auto", "temperature": 0.0, "max_tokens": 256, "stream": False,
        })
        t1_msg = t1_data["choices"][0]["message"]
        tcs = t1_msg.get("tool_calls") or []
        tc_ok = False
        tc_id = "call_001"
        if tcs:
            fn = tcs[0]["function"]
            tc_id = tcs[0].get("id", "call_001")
            try:
                args = json.loads(fn["arguments"])
                tc_ok = (fn["name"] == "get_gpu_status" and args.get("gpu_index") == 0)
            except Exception:
                tc_ok = False
        t1_tps = t1_data.get("timings", {}).get("predicted_per_second", t1_data["usage"]["completion_tokens"] / max(t1_dt, 1e-6))

        t2_data, t2_dt = http_chat({
            "model": cfg["model_name"],
            "messages": [
                {"role": "user", "content": "GPU 0の現在の温度・空きVRAM・ステータスを確認して日本語で簡潔に報告してください。"},
                t1_msg,
                {"role": "tool", "tool_call_id": tc_id, "name": "get_gpu_status",
                 "content": json.dumps({"gpu_index": 0, "temp_c": 58, "vram_free_mib": 3412, "status": "healthy"})},
            ],
            "tools": tools, "temperature": 0.0, "max_tokens": 256, "stream": False,
        })
        t2_ans = t2_data["choices"][0]["message"].get("content", "")
        t2_tps = t2_data.get("timings", {}).get("predicted_per_second", t2_data["usage"]["completion_tokens"] / max(t2_dt, 1e-6))
        t2_ok = ("58" in t2_ans and ("3,412" in t2_ans or "3412" in t2_ans))
        print(f"  [3] Tool 2-turn    : T1_ok={tc_ok} ({t1_tps:5.2f} tok/s) | T2_ok={t2_ok} ({t2_tps:5.2f} tok/s) | ans={t2_ans[:60].replace(chr(10),' ')}", flush=True)

        # Print VRAM hit rate from server log if logged
        log_txt = open(log_path, "r", encoding="utf-8", errors="replace").read()
        for line in log_txt.splitlines()[-20:]:
            if "hits" in line or "VRAM" in line or "apto" in line.lower():
                print("  [log]", line, flush=True)

        return {
            "tag": tag, "boot_s": boot_s,
            "ja_tps": ja_tps, "code_tps": code_tps,
            "t1_tps": t1_tps, "t2_tps": t2_tps,
            "tool_ok": tc_ok and t2_ok,
        }
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        kill_strata()


def main():
    assert os.path.exists(FULL_SIDECAR), f"Missing full sidecar: {FULL_SIDECAR}"
    eval_txt = os.path.join(OUT_DIR, "eval_heldout.txt")
    with open(eval_txt, "w", encoding="utf-8") as f:
        f.write(EVAL_TEXT)

    # Part 1: Full 29-layer exact PPL & KL
    b_bin = os.path.join(OUT_DIR, "step4_logits_mxfp4.bin")
    h_bin = os.path.join(OUT_DIR, "step4_logits_qtip29_hybrid.bin")
    r_base = run_eval_ppl("MXFP4_baseline", ["--expert-quant", "mxfp4"], eval_txt, b_bin)
    r_hyb  = run_eval_ppl("QTIP3_29L_hybrid", ["--expert-quant", "qtip3_vram_mxfp4_ram", "--qtip-sidecar", FULL_SIDECAR], eval_txt, h_bin)
    kl_mean, kl_max, top1_agree = compute_kl_from_top512(b_bin, h_bin)
    dppl = (r_hyb["ppl"] / r_base["ppl"] - 1.0) * 100.0

    print("\n=== STEP 4 PART 1: FULL 29-LAYER REAL PPL & KL ===", flush=True)
    print(f"  MXFP4 baseline         : PPL={r_base['ppl']:.4f} (NLL={r_base['nll']:.5f}, top1={r_base['top1']:.2f}%)", flush=True)
    print(f"  QTIP3 29L Hybrid       : PPL={r_hyb['ppl']:.4f} (dPPL={dppl:+.3f}%) | KL={kl_mean:.5f} (max={kl_max:.4f}) | top1-agree={top1_agree:.1f}%", flush=True)

    # Part 2: Live HTTP E2E A/B (Baseline MXFP4 vs 29-layer Hybrid QTIP3)
    e2e_base = run_live_suite("mxfp4_baseline", ["--expert-quant", "mxfp4"])
    e2e_hyb  = run_live_suite("qtip29_hybrid",  ["--expert-quant", "qtip3_vram_mxfp4_ram", "--qtip-sidecar", FULL_SIDECAR])

    print("\n=== STEP 4 FINAL A/B SUMMARY ===", flush=True)
    print(f"  PPL / KL (29L Hybrid)  : dPPL={dppl:+.3f}% (gate <=+3.0%), KL={kl_mean:.5f} (gate <=0.08), top1-agree={top1_agree:.1f}%", flush=True)
    print(f"  JA 512T (T=0.7)        : MXFP4={e2e_base['ja_tps']:.2f} vs QTIP3_Hybrid={e2e_hyb['ja_tps']:.2f} tok/s ({(e2e_hyb['ja_tps']/e2e_base['ja_tps']-1)*100:+.1f}%)", flush=True)
    print(f"  Code 512T (T=0.0)      : MXFP4={e2e_base['code_tps']:.2f} vs QTIP3_Hybrid={e2e_hyb['code_tps']:.2f} tok/s ({(e2e_hyb['code_tps']/e2e_base['code_tps']-1)*100:+.1f}%)", flush=True)
    print(f"  Tool 2-turn T2 (T=0.0) : MXFP4={e2e_base['t2_tps']:.2f} vs QTIP3_Hybrid={e2e_hyb['t2_tps']:.2f} tok/s ({(e2e_hyb['t2_tps']/e2e_base['t2_tps']-1)*100:+.1f}%), tool_ok={e2e_hyb['tool_ok']}", flush=True)


if __name__ == "__main__":
    main()
