# tools/qtip_proto/eval_v2_full_gate.py
# Full 29-Layer Plan C (Phase 1 C1 & Phase 2 C2) Quality + 50+ tok/s A/B Gate:
#   Part 1: Exact 29-layer Held-out JA+EN+Code PPL & KL(P_mxfp4 || cand)
#   Part 2: CLI Speed Benchmarks (--bench 512/256 Cold/Warm, Deterministic specter=0/apto=0, CODE 512T)
#   Part 3: Live HTTP Quality Gate on :18088 (10-case Tekken v15 Tool-Calling, JA 512T loop check, 20K & 65K NIAH)

import os
import re
import sys
import json
import time
import math
import urllib.request
import subprocess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_step1_gate import (
    ENGINE_EXE, GGUF_SHARD1, OUT_DIR, SERVER_SCRIPT, EVAL_TEXT, TOOL_CASES,
    make_env, run_eval_ppl, compute_kl_from_top512,
)

QTIP3_SIDECAR = r"C:\Users\dai86\.lmstudio\models\synthetic0x\NemoChonk-Nano-95B-A7B-Heretic-GGUF\NemoChonk-Nano-95B-A7B-Heretic-QTIP3-L14.ncqtip"
QTIP2_SIDECAR = r"C:\Users\dai86\.lmstudio\models\synthetic0x\NemoChonk-Nano-95B-A7B-Heretic-GGUF\NemoChonk-Nano-95B-A7B-Heretic-QTIPv2-L14.ncqtip"
PROD_Q3_JSON  = r"C:\Users\dai86\Strata\strata-nemochonk-95b-heretic-qtip3.json"
PORT          = 18088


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


def run_cli(label: str, args: list, timeout: int = 300):
    cmd = [ENGINE_EXE] + args
    t0 = time.time()
    p = subprocess.run(cmd, env=make_env(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    dt = time.time() - t0
    if p.returncode != 0:
        print(f"  [ERR {label}] rc={p.returncode}")
        print(p.stdout[-1500:])
        print(p.stderr[-1500:])
        raise RuntimeError(f"CLI {label} failed rc={p.returncode}")
    return p.stdout, p.stderr, dt


def base_prod_cli_args(mode: str, sidecar: str, extra: list = None):
    args = [
        "--model", GGUF_SHARD1,
        "--ctx", "8192",
        "--dense-quant", "q6all",
        "--stable",
        "--tp-wy", "1",
        "--placement", "split",
        "--split-fast",
        "--cpu-q8",
        "--cpu-threads", "6",
        "--chunk", "512",
        "--stage-min", "16",
        "--stage-batch", "12",
        "--cache-warm", "64",
        "--cache-budget", "16",
        "--vram-reserve-gb", "3.0",
        "--draft-slots", "256",
        "--route-packet",
        "--split-early-cpu",
        "--gpus", "1",
        "--mtp", "1",
        "--mtp-depth", "3",
        "--mtp-floor", "0.40",
        "--draft-vocab", "49152",
        "--async-route", "1",
        "--kv-quant", "tq4",
        "--quest-pages", "0",
        "--expert-quant", mode,
        "--qtip-sidecar", sidecar,
    ]
    if extra:
        args += extra
    return args


def parse_bench_and_stats(stdout: str, stderr: str):
    info = {}
    for line in (stdout + "\n" + stderr).splitlines():
        if "slots/MoE" in line:
            info["slots_line"] = line.strip()
        if "Total VRAM experts" in line:
            info["vram_line"] = line.strip()
        if "VRAM expert hit" in line or "hit rate" in line.lower():
            info["hit_line"] = line.strip()
        if "tok/s" in line and ("gen=" in line or "tg" in line.lower() or "Decode" in line or "pp512" in line or "Generated" in line):
            info.setdefault("speed_lines", []).append(line.strip())
    return info


def run_cli_benchmarks(tag: str, mode: str, sidecar: str, extra_flags: list = None):
    print(f"\n=== [Part 2 Bench] {tag} ({mode}) ===", flush=True)
    # 1) --bench 512/256 repeats=2 (Cold + Warm, specter=1, apto=1)
    out1, err1, _ = run_cli(f"{tag}_bench", base_prod_cli_args(mode, sidecar, extra_flags) + [
        "--specter", "1", "--apto-steal", "1", "--apto-min-cold", "5", "--bench", "--pp", "512", "--tg", "256", "--repeats", "2",
    ])
    for ln in (out1 + "\n" + err1).splitlines():
        if any(k in ln for k in ["slots/MoE", "Total VRAM experts", "pp512", "tg256", "MTP", "hit", "apto", "Phase 4", "[bench]", "tok/s"]):
            print(" ", ln, flush=True)

    # 2) Deterministic decode (specter=0, apto=0, temp=0, 256 tokens)
    det_prompt = (
        "以下の技術テーマについて、日本語で構造化して詳しく解説してください：\n"
        "AMD RDNA3 (RX 7800 XT) 環境における大規模 MoE LLM の量子化とハイブリッド推論の最適化手法。"
    )
    out2, err2, _ = run_cli(f"{tag}_determ", base_prod_cli_args(mode, sidecar, extra_flags) + [
        "--specter", "0", "--apto-steal", "0", "--temp", "0", "--gen", "256", "--prompt", det_prompt,
    ])
    for ln in err2.splitlines():
        if any(k in ln for k in ["Generated", "Decode", "tok/s", "MTP", "hit", "VRAM"]):
            print("  [determ]", ln, flush=True)

    # 3) CODE 512T (temp=0, specter=1, apto=1)
    code_prompt = (
        "Implement a complete, production-ready C++20 lock-free ring buffer (SPSC) and a thread-safe MPMC bounded queue "
        "with memory ordering comments, move semantics, and unit tests using assert."
    )
    out3, err3, _ = run_cli(f"{tag}_code512", base_prod_cli_args(mode, sidecar, extra_flags) + [
        "--specter", "1", "--apto-steal", "1", "--apto-min-cold", "5", "--temp", "0", "--gen", "512", "--prompt", code_prompt,
    ])
    for ln in err3.splitlines():
        if any(k in ln for k in ["Generated", "Decode", "tok/s", "MTP", "hit", "apto"]):
            print("  [code512]", ln, flush=True)
    # Basic repetition loop check on generated code
    lines_c = [l.strip() for l in out3.splitlines() if len(l.strip()) > 20]
    max_rep = max((lines_c.count(l) for l in set(lines_c)), default=0)
    print(f"  [code512] len={len(out3)} chars, max_line_repeat={max_rep}", flush=True)


def http_chat(payload: dict, timeout: int = 240):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data, time.time() - t0


def run_http_quality_gate(tag: str, mode: str, sidecar: str):
    cfg_path = os.path.join(OUT_DIR, f"v2_full_{tag}.json")
    log_path = os.path.join(OUT_DIR, f"v2_full_{tag}.log")
    if os.path.exists(log_path):
        os.remove(log_path)
    cfg = json.load(open(PROD_Q3_JSON, "r", encoding="utf-8"))
    cfg["exe"] = ENGINE_EXE
    cfg["log"] = log_path
    # Replace --expert-quant / --qtip-sidecar and ensure --max-context 70000 for 65K NIAH, --quest-pages 0
    args = []
    i = 0
    while i < len(cfg["args"]):
        if cfg["args"][i] in ("--expert-quant", "--qtip-sidecar", "--ctx", "--max-context", "--quest-pages", "--mtp-floor", "--apto-min-cold"):
            i += 2
            continue
        args.append(cfg["args"][i])
        i += 1
    args += ["--max-context", "70000", "--quest-pages", "0", "--mtp-floor", "0.40", "--apto-min-cold", "5",
             "--expert-quant", mode, "--qtip-sidecar", sidecar]
    cfg["args"] = args
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"\n=== [Part 3 HTTP Quality Gate] {tag} ({mode}) on :{PORT} ===", flush=True)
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
        if not ready:
            tail = open(log_path, "r", encoding="utf-8", errors="replace").read()[-2500:] if os.path.exists(log_path) else ""
            raise RuntimeError(f"Server {tag} failed to start:\n{tail}")
        print(f"  Server READY in {time.time()-t0:.1f}s", flush=True)
        for ln in open(log_path, "r", encoding="utf-8", errors="replace").read().splitlines():
            if any(k in ln for k in ["Phase 4", "slots/MoE", "Total VRAM experts", "[split]", "[bytes]"]):
                print(" ", ln, flush=True)

        # 1) JA 512T (T=0.7) speed & loop check
        ja_d, ja_dt = http_chat({
            "model": cfg["model_name"],
            "messages": [{"role": "user", "content": "大規模言語モデルにおけるMoE（Mixture of Experts）のルーティング最適化とVRAMオフロード技術について、実務エンジニア向けに日本語で500文字程度で詳しく解説してください。"}],
            "temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.01, "max_tokens": 512, "stream": False,
        })
        ja_txt = ja_d["choices"][0]["message"].get("content", "")
        ja_tps = ja_d.get("timings", {}).get("predicted_per_second", ja_d["usage"]["completion_tokens"] / max(ja_dt, 1e-6))
        # Check for 20-char repeated substring loops
        ja_loop = any(ja_txt.count(ja_txt[k:k+24]) >= 4 for k in range(0, max(0, len(ja_txt) - 24), 12))
        print(f"  [JA 512T T=0.7] {ja_tps:5.2f} tok/s ({ja_d['usage']['completion_tokens']} tok) | loop={ja_loop} | {ja_txt[:60].replace(chr(10),' ')}", flush=True)

        # 2) 10-case Tekken v15 Tool-Calling JSON gate
        passed = 0
        json_err = 0
        t_speeds = []
        for idx, (label, prompt, tools, exp_name, req_keys) in enumerate(TOOL_CASES, 1):
            d, dt = http_chat({
                "model": cfg["model_name"],
                "messages": [{"role": "user", "content": prompt}],
                "tools": tools, "tool_choice": "auto", "temperature": 0.0, "max_tokens": 512, "stream": False,
            })
            msg = d["choices"][0]["message"]
            tcs = msg.get("tool_calls") or []
            tps = d.get("timings", {}).get("predicted_per_second", d["usage"]["completion_tokens"] / max(dt, 1e-6))
            t_speeds.append(tps)
            ok = False
            if tcs:
                fn = tcs[0]["function"]
                try:
                    parsed = json.loads(fn.get("arguments", ""))
                    if fn.get("name") == exp_name and all(k in parsed for k in req_keys):
                        ok = True
                except Exception:
                    json_err += 1
            if ok:
                passed += 1
            else:
                print(f"    [FAIL #{idx}] {label}: tcs={tcs} content={str(msg.get('content',''))[:80]}", flush=True)
        print(f"  [Tool-Calling 10-case] {passed}/10 PASS | JSON err={json_err} | avg={np.mean(t_speeds):.1f} tok/s", flush=True)

        # 3) Long-Context NIAH (20K and 65K, --quest-pages 0)
        filler = (
            "The quiet observatory stood on the northern ridge above the valley, recording barometric pressure, "
            "wind direction, and cloud cover every fifteen minutes across all four seasons of the year. "
        )
        for target_k, needle_code in [(20, "ORION-7842-DELTA"), (65, "COBALT-9317-SIGMA")]:
            # ~34 tokens per filler sentence -> target_k * 1000 / 34 repeats
            n_rep = int(target_k * 1000 / 34)
            half = n_rep // 2
            haystack = (filler * half) + f"\n[CONFIDENTIAL RECORD] The secret launch verification code is {needle_code}.\n" + (filler * (n_rep - half))
            prompt_niah = haystack + "\nQuestion: What is the exact secret launch verification code mentioned in the text above? Reply with ONLY the code."
            nd, ndt = http_chat({
                "model": cfg["model_name"],
                "messages": [{"role": "user", "content": prompt_niah}],
                "temperature": 0.0, "max_tokens": 64, "stream": False,
            }, timeout=360)
            ans = nd["choices"][0]["message"].get("content", "").strip()
            ptoks = nd["usage"]["prompt_tokens"]
            ntps = nd.get("timings", {}).get("predicted_per_second", nd["usage"]["completion_tokens"] / max(ndt, 1e-6))
            hit = needle_code in ans
            print(f"  [NIAH {target_k}K (actual {ptoks} pt)] {'PASS' if hit else 'FAIL'} | {ntps:5.2f} tok/s | ans={ans[:60]}", flush=True)
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        kill_strata()


def main():
    assert os.path.exists(QTIP2_SIDECAR), f"Missing v2 sidecar: {QTIP2_SIDECAR}"
    kill_strata()
    os.makedirs(OUT_DIR, exist_ok=True)
    eval_txt = os.path.join(OUT_DIR, "eval_heldout.txt")
    with open(eval_txt, "w", encoding="utf-8") as f:
        f.write(EVAL_TEXT)

    # Part 1 already measured (reuse saved binaries if present)
    b_bin  = os.path.join(OUT_DIR, "step4_logits_mxfp4.bin")
    q3_bin = os.path.join(OUT_DIR, "step4_logits_qtip29_hybrid.bin")
    c1_bin = os.path.join(OUT_DIR, "v2_logits_c1.bin")
    c2_bin = os.path.join(OUT_DIR, "v2_logits_c2.bin")
    if not (os.path.exists(b_bin) and os.path.exists(c1_bin) and os.path.exists(c2_bin)):
        r_base = run_eval_ppl("MXFP4_baseline", ["--expert-quant", "mxfp4"], eval_txt, b_bin)
        r_c1   = run_eval_ppl("PlanC_29L_C1_RAM_MXFP4", ["--expert-quant", "qtip2_vram_mxfp4_ram", "--qtip-sidecar", QTIP2_SIDECAR], eval_txt, c1_bin)
        r_c2   = run_eval_ppl("PlanC_29L_C2_RAM_QTIP2", ["--expert-quant", "qtip2", "--qtip-sidecar", QTIP2_SIDECAR], eval_txt, c2_bin)

    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    if only == "c1":
        run_cli_benchmarks("PlanC_Phase1_C1", "qtip2_vram_mxfp4_ram", QTIP2_SIDECAR)
        run_http_quality_gate("phase1_c1", "qtip2_vram_mxfp4_ram", QTIP2_SIDECAR)
        return

    # Part 2: CLI Speed A/B (QTIP3 ref vs Phase 1 C1 vs Phase 2 C2)
    run_cli_benchmarks("QTIP3_Hybrid_Ref", "qtip3_vram_mxfp4_ram", QTIP3_SIDECAR)
    run_cli_benchmarks("PlanC_Phase1_C1",  "qtip2_vram_mxfp4_ram", QTIP2_SIDECAR)
    run_cli_benchmarks("PlanC_Phase2_C2",  "qtip2",                QTIP2_SIDECAR)

    # Part 3: Full Live HTTP Quality Gate (Tool-Calling 10/10, JA 512T loop, 20K & 65K NIAH)
    run_http_quality_gate("phase1_c1", "qtip2_vram_mxfp4_ram", QTIP2_SIDECAR)
    run_http_quality_gate("phase2_c2", "qtip2",                QTIP2_SIDECAR)


if __name__ == "__main__":
    main()
