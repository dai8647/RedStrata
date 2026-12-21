#!/usr/bin/env python3
"""OpenAI-compatible HTTP server wrapping strata-nemochonk --serve (RedStrata / AMD HIP).

Zero third-party dependencies (Python stdlib only). Matches Strata serve.server CLI:
  python serve/nemochonk_server.py --engine strata --config <config.json> --port 8080
"""

import argparse
import atexit
import base64
import codecs
import contextlib
import ctypes
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

_WIN_JOB_OBJECT_EXTENDED_LIMIT_INFO = 9
_WIN_JOB_LIMIT_KILL_ON_JOB_CLOSE = 0x2000


def _create_win_kill_job() -> Optional[int]:
    if os.name != "nt":
        return None
    try:
        k32 = ctypes.windll.kernel32
        k32.CreateJobObjectW.restype = ctypes.c_void_p
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        hjob = k32.CreateJobObjectW(None, None)
        if not hjob:
            return None

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _BASIC_LIMIT(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class _EXT_LIMIT(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BASIC_LIMIT),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = _EXT_LIMIT()
        info.BasicLimitInformation.LimitFlags = _WIN_JOB_LIMIT_KILL_ON_JOB_CLOSE
        k32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        k32.SetInformationJobObject.restype = ctypes.c_int
        ok = k32.SetInformationJobObject(
            hjob,
            _WIN_JOB_OBJECT_EXTENDED_LIMIT_INFO,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            k32.CloseHandle(ctypes.c_void_p(hjob))
            return None
        return int(hjob)
    except Exception:
        return None


def _assign_proc_to_win_job(hjob: Optional[int], proc: subprocess.Popen) -> bool:
    if os.name != "nt" or not hjob:
        return False
    try:
        handle = getattr(proc, "_handle", None)
        if not handle:
            return False
        k32 = ctypes.windll.kernel32
        k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        k32.AssignProcessToJobObject.restype = ctypes.c_int
        return bool(k32.AssignProcessToJobObject(ctypes.c_void_p(hjob), ctypes.c_void_p(int(handle))))
    except Exception:
        return False


def _close_win_handle(handle: Optional[int]) -> None:
    if os.name != "nt" or not handle:
        return
    try:
        ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(handle))
    except Exception:
        pass

ID_BOS = 1
ID_EOS = 2
ID_INST = 3
ID_INST_END = 4
ID_AVAILABLE_TOOLS = 5
ID_AVAILABLE_TOOLS_END = 6
ID_TOOL_RESULTS = 7
ID_TOOL_RESULTS_END = 8
ID_TOOL_CALLS = 9
ID_SYS = 17
ID_SYS_END = 18
ID_ARGS = 32
ID_CALL_ID = 33
ID_THINK = 34
ID_THINK_END = 35
ID_SETTINGS = 36
ID_SETTINGS_END = 37


def _normalize_tools(tools: Any, tool_choice: Any = None) -> List[Dict[str, Any]]:
    if not tools or not isinstance(tools, list):
        return []
    if isinstance(tool_choice, str) and tool_choice.strip().lower() == "none":
        return []
    forced_name: Optional[str] = None
    if isinstance(tool_choice, dict):
        tc_type = str(tool_choice.get("type") or "").strip().lower()
        if tc_type == "none":
            return []
        if tc_type == "function" and isinstance(tool_choice.get("function"), dict):
            fn_name = tool_choice["function"].get("name")
            if isinstance(fn_name, str) and fn_name.strip():
                forced_name = fn_name.strip()
        elif isinstance(tool_choice.get("name"), str) and tool_choice["name"].strip():
            forced_name = tool_choice["name"].strip()

    normalized: List[Dict[str, Any]] = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        spec: Dict[str, Any] = {
            "name": name.strip(),
            "description": str(fn.get("description") or ""),
            "parameters": fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {},
        }
        normalized.append({"type": "function", "function": spec})

    if forced_name:
        matched = [t for t in normalized if t["function"]["name"] == forced_name]
        if matched:
            return matched
    return normalized


def _make_tool_call_id(raw_id: str = "") -> str:
    cleaned = raw_id.strip()
    if cleaned:
        return cleaned
    return f"call_{uuid.uuid4().hex[:9]}"


def _extract_json_schema(req: Dict[str, Any]) -> Any:
    rf = req.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        js = rf.get("json_schema")
        if isinstance(js, dict) and "schema" in js:
            return js["schema"]
        if js is not None:
            return js
    return None


def _normalize_reasoning_effort(raw: Any) -> str:
    if raw is None:
        return "low"
    s = str(raw).strip().lower()
    if s in ("off", "none", "false", "0", "disabled"):
        return "none"
    if s in ("low", "minimal"):
        return "low"
    if s in ("medium", "med", "high"):
        return "high"
    if s in ("xhigh", "max"):
        return "max"
    return "low"


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "".join(parts)
    return str(content)


class NemoChonkEngine:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.exe = cfg["exe"]
        self.cwd = cfg.get("cwd") or os.path.dirname(self.exe)
        self.model_name = cfg.get("model_name") or "NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE"
        self.sampling = dict(cfg.get("sampling") or {})
        self.default_reasoning = _normalize_reasoning_effort(cfg.get("reasoning_effort", "low"))
        self.log_path = cfg.get("log")
        self.max_ctx = 8192
        self.proc: Optional[subprocess.Popen] = None
        self.ready = False
        self.load_error: Optional[str] = None
        self.lock = threading.Lock()
        self._stderr_thread: Optional[threading.Thread] = None
        self._log_fp = None
        self._win_job: Optional[int] = _create_win_kill_job()
        self._drain_timeout_sec: float = float(cfg.get("drain_timeout_sec", 15.0))

    def _build_cmd_and_env(self) -> Tuple[List[str], Dict[str, str]]:
        raw_args = list(self.cfg.get("args") or [])
        args: List[str] = []
        i = 0
        has_serve = False
        while i < len(raw_args):
            a = str(raw_args[i])
            if a == "--serve":
                has_serve = True
                args.append(a)
                i += 1
            elif a == "--max-context" and i + 1 < len(raw_args):
                # Translate LlamaDock's --max-context override to strata-nemochonk's --ctx
                val = str(raw_args[i + 1])
                try:
                    self.max_ctx = int(val)
                except ValueError:
                    pass
                args.extend(["--ctx", val])
                i += 2
            elif a == "--ctx" and i + 1 < len(raw_args):
                val = str(raw_args[i + 1])
                try:
                    self.max_ctx = int(val)
                except ValueError:
                    pass
                args.extend([a, val])
                i += 2
            else:
                args.append(a)
                i += 1
        if not has_serve:
            args.append("--serve")

        env = os.environ.copy()
        lib_dirs = [str(d) for d in (self.cfg.get("lib_dirs") or []) if d]
        if lib_dirs:
            env["PATH"] = os.pathsep.join(lib_dirs) + os.pathsep + env.get("PATH", "")
        for k, v in (self.cfg.get("env") or {}).items():
            env[str(k)] = str(v)
        return [self.exe] + args, env

    def _cleanup_proc_only(self) -> None:
        proc = self.proc
        self.proc = None
        self.ready = False
        if proc is not None:
            if proc.poll() is None:
                try:
                    if proc.stdin:
                        proc.stdin.write(b"QUIT\n")
                        proc.stdin.flush()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=3)
                    except Exception:
                        pass
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass

    def _force_kill_proc(self, proc: Optional[subprocess.Popen]) -> None:
        if proc is not None and proc.poll() is None:
            self._log("[nemochonk_server] WARN: drain timeout; terminating engine process for clean restart")
            try:
                proc.kill()
            except Exception:
                pass

    def start_locked(self) -> None:
        with self.lock:
            self.start()

    def start(self) -> None:
        self._cleanup_proc_only()
        self.load_error = None
        cmd, env = self._build_cmd_and_env()
        if self.log_path and self._log_fp is None:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
            self._log_fp = open(self.log_path, "a", encoding="utf-8", errors="replace", buffering=1)
        self._log(f"[nemochonk_server] launching: {' '.join(cmd)}")

        proc = subprocess.Popen(
            cmd,
            cwd=self.cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.proc = proc
        if self._win_job:
            if not _assign_proc_to_win_job(self._win_job, proc):
                self._log("[nemochonk_server] WARN: AssignProcessToJobObject failed")

        def _pump_stderr(p: subprocess.Popen):
            if not p.stderr:
                return
            try:
                for raw in p.stderr:
                    line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                    self._log(line)
            except Exception:
                pass

        self._stderr_thread = threading.Thread(target=_pump_stderr, args=(proc,), daemon=True)
        self._stderr_thread.start()

        assert proc.stdout
        while True:
            raw = proc.stdout.readline()
            if not raw:
                rc = proc.poll()
                self.load_error = f"strata-nemochonk exited before READY (rc={rc})"
                self._log(f"[nemochonk_server] ERROR: {self.load_error}")
                self._cleanup_proc_only()
                return
            line = raw.decode("utf-8", errors="replace").strip()
            self._log(f"[engine] {line}")
            if line.startswith("READY "):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        self.max_ctx = int(parts[1])
                    except ValueError:
                        pass
                self.ready = True
                self._log(f"[nemochonk_server] READY max_ctx={self.max_ctx} model={self.model_name}")
                return

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        try:
            sys.stderr.write(line + "\n")
            sys.stderr.flush()
        except Exception:
            pass
        if self._log_fp:
            try:
                self._log_fp.write(line + "\n")
            except Exception:
                pass

    def _ensure_alive(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self.ready = False
            self.start()
            if not self.ready:
                raise RuntimeError(self.load_error or "engine failed to start")

    def encode_plain(self, text: str) -> List[int]:
        if not text:
            return []
        assert self.proc and self.proc.stdin and self.proc.stdout
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        self.proc.stdin.write(f"ENC {b64}\n".encode("ascii"))
        self.proc.stdin.flush()
        while True:
            raw = self.proc.stdout.readline()
            if not raw:
                self._cleanup_proc_only()
                raise RuntimeError("engine closed pipe during ENC")
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("IDS"):
                rest = line[3:].strip()
                if not rest:
                    return []
                return [int(x) for x in rest.split(",") if x]
            if line.startswith("ERR "):
                raise RuntimeError(f"ENC failed: {line[4:]}")

    def build_prompt_ids(
        self,
        messages: List[Dict[str, Any]],
        reasoning_effort: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
        json_schema: Any = None,
    ) -> List[int]:
        ids: List[int] = [ID_BOS]
        tool_specs = _normalize_tools(tools, tool_choice)
        emitted_header = False

        def emit_tools_and_settings() -> None:
            nonlocal emitted_header
            if emitted_header:
                return
            emitted_header = True
            if tool_specs:
                ids.append(ID_AVAILABLE_TOOLS)
                ids.extend(self.encode_plain(json.dumps(tool_specs, ensure_ascii=False)))
                ids.append(ID_AVAILABLE_TOOLS_END)
            if (reasoning_effort and reasoning_effort != "none") or json_schema is not None:
                settings: Dict[str, Any] = {}
                if json_schema is not None:
                    settings["json_schema"] = json_schema
                eff = reasoning_effort if (reasoning_effort and reasoning_effort != "none") else "low"
                settings["reasoning_effort"] = eff
                ids.append(ID_SETTINGS)
                ids.extend(self.encode_plain(json.dumps(settings, ensure_ascii=False)))
                ids.append(ID_SETTINGS_END)

        # Render multi-turn Mistral 5 / Tekken v15 conversation faithfully to GGUF chat_template
        norm_msgs: List[Dict[str, Any]] = []
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = (m.get("role") or "user").lower()
            if role == "developer":
                role = "system"
            norm_msgs.append({"role": role, "raw": m})

        last_calls: List[Dict[str, Any]] = []
        idx = 0
        while idx < len(norm_msgs):
            role = norm_msgs[idx]["role"]
            m = norm_msgs[idx]["raw"]

            if role == "system":
                text = _flatten_content(m.get("content"))
                if text:
                    ids.append(ID_SYS)
                    ids.extend(self.encode_plain(text))
                    ids.append(ID_SYS_END)
                idx += 1
                continue

            if role == "user":
                emit_tools_and_settings()
                chunks: List[str] = []
                while idx < len(norm_msgs) and norm_msgs[idx]["role"] == "user":
                    t = _flatten_content(norm_msgs[idx]["raw"].get("content"))
                    if t:
                        chunks.append(t)
                    idx += 1
                ids.append(ID_INST)
                if chunks:
                    ids.extend(self.encode_plain("\n\n".join(chunks)))
                ids.append(ID_INST_END)
                continue

            if role == "assistant":
                emit_tools_and_settings()
                group_calls: List[Dict[str, Any]] = []
                prefix_flag = False
                while idx < len(norm_msgs) and norm_msgs[idx]["role"] == "assistant":
                    am = norm_msgs[idx]["raw"]
                    rc = am.get("reasoning_content")
                    if isinstance(rc, str) and rc:
                        ids.append(ID_THINK)
                        ids.extend(self.encode_plain(rc))
                        ids.append(ID_THINK_END)
                    content_val = am.get("content")
                    if isinstance(content_val, list):
                        for part in content_val:
                            if isinstance(part, dict) and part.get("type") == "thinking":
                                ttxt = str(part.get("thinking") or "")
                                ids.append(ID_THINK)
                                if ttxt:
                                    ids.extend(self.encode_plain(ttxt))
                                if part.get("closed", True):
                                    ids.append(ID_THINK_END)
                            elif isinstance(part, dict) and part.get("type") == "text":
                                ptxt = str(part.get("text") or "")
                                if ptxt:
                                    ids.extend(self.encode_plain(ptxt))
                            elif isinstance(part, str) and part:
                                ids.extend(self.encode_plain(part))
                    else:
                        txt = _flatten_content(content_val)
                        if txt:
                            ids.extend(self.encode_plain(txt))
                    tcs = am.get("tool_calls")
                    if isinstance(tcs, list):
                        for tc in tcs:
                            if isinstance(tc, dict):
                                group_calls.append(tc)
                    prefix_flag = bool(am.get("prefix", False))
                    idx += 1

                for call in group_calls:
                    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                    fn_name = str(fn.get("name") or "").strip()
                    fn_args = fn.get("arguments")
                    if fn_args is None:
                        args_str = "{}"
                    elif isinstance(fn_args, str):
                        args_str = fn_args if fn_args.strip() else "{}"
                    else:
                        args_str = json.dumps(fn_args, ensure_ascii=False)
                    ids.append(ID_TOOL_CALLS)
                    if fn_name:
                        ids.extend(self.encode_plain(fn_name))
                    ids.append(ID_ARGS)
                    if args_str:
                        ids.extend(self.encode_plain(args_str))
                last_calls = group_calls
                if not prefix_flag:
                    ids.append(ID_EOS)
                continue

            if role == "tool":
                emit_tools_and_settings()
                tool_results: List[Dict[str, Any]] = []
                while idx < len(norm_msgs) and norm_msgs[idx]["role"] == "tool":
                    tool_results.append(norm_msgs[idx]["raw"])
                    idx += 1

                # Order tool results to match preceding assistant tool_calls ids first (exact Tekken v15 template)
                ordered_results: List[Dict[str, Any]] = []
                call_ids = [str(c.get("id")) for c in last_calls if isinstance(c, dict) and c.get("id")]
                call_id_set = set(call_ids)
                for cid_match in call_ids:
                    for res in tool_results:
                        if str(res.get("tool_call_id") or "") == cid_match:
                            ordered_results.append(res)
                for res in tool_results:
                    tcid = str(res.get("tool_call_id") or "")
                    if not tcid or tcid not in call_id_set:
                        ordered_results.append(res)

                for res in ordered_results:
                    res_text = _flatten_content(res.get("content"))
                    ids.append(ID_TOOL_RESULTS)
                    if res_text:
                        ids.extend(self.encode_plain(res_text))
                    ids.append(ID_TOOL_RESULTS_END)
                last_calls = []
                continue

            idx += 1

        # Ensure prompt ends ready for assistant reply (tool results already prime assistant directly)
        non_sys = [x for x in norm_msgs if x["role"] != "system"]
        if not non_sys or (non_sys[-1]["role"] == "assistant" and not bool(non_sys[-1]["raw"].get("prefix", False))):
            emit_tools_and_settings()
            ids.append(ID_INST)
            ids.append(ID_INST_END)
        return ids

    def generate(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        temp: float,
        top_p: float,
        min_p: float,
        top_k: int,
        seed: int,
    ):
        assert self.proc and self.proc.stdin and self.proc.stdout
        proc = self.proc
        csv = ",".join(str(x) for x in prompt_ids)
        cmd = (
            f"GEN {max_tokens} temperature={temp:.4f} top_p={top_p:.4f} "
            f"min_p={min_p:.5f} top_k={top_k} seed={seed} text=1 {csv}\n"
        )
        proc.stdin.write(cmd.encode("ascii"))
        proc.stdin.flush()

        pp_ms = 0.0
        tg_ms = 0.0
        cached_tokens = 0
        finished = False
        line_q: "queue.Queue[Optional[bytes]]" = queue.Queue()

        def _reader() -> None:
            try:
                while True:
                    raw_ln = proc.stdout.readline()
                    line_q.put(raw_ln)
                    if not raw_ln:
                        break
                    s = raw_ln.decode("utf-8", errors="replace").strip()
                    if s.startswith("DONE ") or s.startswith("ERR "):
                        break
            except Exception:
                line_q.put(b"")

        reader_t = threading.Thread(target=_reader, daemon=True)
        reader_t.start()

        try:
            while True:
                try:
                    raw = line_q.get(timeout=15.0)
                except queue.Empty:
                    yield ("keepalive",)
                    continue
                if not raw:
                    finished = True
                    self._cleanup_proc_only()
                    raise RuntimeError("engine closed pipe during GEN")
                line = raw.decode("utf-8", errors="replace").strip()
                if line.startswith("PP "):
                    parts = line.split()
                    if len(parts) >= 3:
                        pp_ms = float(parts[2])
                    if len(parts) >= 4:
                        try:
                            cached_tokens = int(parts[3])
                        except ValueError:
                            cached_tokens = 0
                elif line.startswith("TOK "):
                    parts = line.split(" ", 2)
                    tid = int(parts[1])
                    piece = base64.b64decode(parts[2]) if len(parts) >= 3 and parts[2] else b""
                    yield ("tok", tid, piece)
                elif line.startswith("DONE "):
                    parts = line.split()
                    if len(parts) >= 3:
                        tg_ms = float(parts[2])
                    finished = True
                    yield ("done", pp_ms, tg_ms, cached_tokens)
                    return
                elif line.startswith("ERR "):
                    finished = True
                    raise RuntimeError(line[4:])
        finally:
            if not finished:
                # Drain remaining TOK lines until DONE/ERR/EOF so stdout never desyncs on client abort or stop-break.
                timer = threading.Timer(self._drain_timeout_sec, self._force_kill_proc, args=(proc,))
                timer.daemon = True
                timer.start()
                drained_ok = False
                try:
                    while True:
                        raw = line_q.get()
                        if not raw:
                            break
                        line = raw.decode("utf-8", errors="replace").strip()
                        if line.startswith("DONE ") or line.startswith("ERR "):
                            drained_ok = True
                            break
                except Exception:
                    drained_ok = False
                finally:
                    timer.cancel()
                if not drained_ok:
                    self._cleanup_proc_only()

    def shutdown(self) -> None:
        self._cleanup_proc_only()
        if self._log_fp:
            try:
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None
        if self._win_job:
            _close_win_handle(self._win_job)
            self._win_job = None


def make_handler(engine: NemoChonkEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            engine._log(f"[http] {self.address_string()} {fmt % args}")

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/healthz"):
                if engine.ready:
                    self._send_json(200, {"status": "ok"})
                elif engine.load_error:
                    self._send_json(500, {"status": "error", "error": engine.load_error})
                else:
                    self._send_json(503, {"status": "loading model"})
                return
            if path in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "redstrata-nemochonk",
                                "meta": {"n_ctx": engine.max_ctx, "n_ctx_train": engine.max_ctx},
                            }
                        ],
                    },
                )
                return
            if path == "/props":
                self._send_json(
                    200,
                    {
                        "default_generation_settings": {"n_ctx": engine.max_ctx},
                        "total_slots": 1,
                        "model_path": engine.model_name,
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"Not found: {path}"}})
                return

            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length < 0:
                    raise ValueError("negative Content-Length")
            except ValueError as exc:
                self._send_json(400, {"error": {"message": f"invalid Content-Length: {exc}"}})
                return
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw_body.decode("utf-8"))
                if not isinstance(req, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"invalid JSON: {exc}"}})
                return

            if not engine.ready:
                self._send_json(503, {"error": {"message": "model is still loading"}})
                return

            messages = req.get("messages") or []
            stream = bool(req.get("stream", False))
            try:
                max_tokens_raw = req.get("max_completion_tokens")
                if max_tokens_raw is None:
                    max_tokens_raw = req.get("max_tokens", 4096)
                max_tokens = max(1, int(max_tokens_raw))

                samp = engine.sampling
                temp = float(req["temperature"]) if req.get("temperature") is not None else float(samp.get("temperature", 0.7))
                top_p = float(req["top_p"]) if req.get("top_p") is not None else float(samp.get("top_p", 0.95))
                min_p = float(req["min_p"]) if req.get("min_p") is not None else float(samp.get("min_p", 0.01))
                top_k = int(req["top_k"]) if req.get("top_k") is not None else int(samp.get("top_k", 20))
                seed = int(req["seed"]) if req.get("seed") is not None else int(time.time_ns() & 0xFFFFFFFF)
            except (TypeError, ValueError) as exc:
                self._send_json(400, {"error": {"message": f"invalid sampling parameter: {exc}"}})
                return

            effort = req.get("reasoning_effort")
            if effort is None and isinstance(req.get("chat_template_kwargs"), dict):
                ctk = req["chat_template_kwargs"]
                if ctk.get("enable_thinking") is False:
                    effort = "none"
                elif "reasoning_effort" in ctk:
                    effort = ctk["reasoning_effort"]
            reasoning_effort = _normalize_reasoning_effort(effort) if effort is not None else engine.default_reasoning

            stops = req.get("stop")
            stop_list: List[str] = []
            if isinstance(stops, str) and stops:
                stop_list = [stops]
            elif isinstance(stops, list):
                stop_list = [str(s) for s in stops if s]

            tools = req.get("tools")
            tool_choice = req.get("tool_choice")
            json_schema = _extract_json_schema(req)

            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            headers_sent = False
            with engine.lock:
                try:
                    engine._ensure_alive()
                    prompt_ids = engine.build_prompt_ids(
                        messages,
                        reasoning_effort,
                        tools=tools,
                        tool_choice=tool_choice,
                        json_schema=json_schema,
                    )
                    avail = engine.max_ctx - len(prompt_ids) - 2
                    if avail < 1:
                        self._send_json(
                            400,
                            {
                                "error": {
                                    "message": f"prompt length ({len(prompt_ids)}) exceeds context window ({engine.max_ctx})",
                                    "type": "invalid_request_error",
                                    "code": "context_length_exceeded",
                                }
                            },
                        )
                        return
                    if max_tokens > avail:
                        max_tokens = avail

                    if stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        headers_sent = True

                        def send_sse(payload: Dict[str, Any]) -> None:
                            chunk = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                            self.wfile.write(chunk)
                            self.wfile.flush()

                        send_sse(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": engine.model_name,
                                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                            }
                        )

                        mode = "content"  # content | think | tc_name | tc_call_id | tc_args
                        dec = codecs.getincrementaldecoder("utf-8")("replace")
                        comp_tokens = 0
                        finish_reason = "length"
                        pp_ms = 0.0
                        tg_ms = 0.0
                        holdback = max((len(s) for s in stop_list), default=0) - 1 if stop_list else 0
                        pending_content = ""
                        hit_stop = False
                        tc_count = 0
                        tc_active = False
                        tc_header_sent = False
                        tc_index = -1
                        tc_id_buf: List[str] = []
                        tc_name_buf: List[str] = []
                        tc_args_has_text = False

                        def emit_content_text(chunk_txt: str) -> bool:
                            nonlocal pending_content, finish_reason, hit_stop
                            if not chunk_txt:
                                return False
                            if not stop_list:
                                send_sse(
                                    {
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": engine.model_name,
                                        "choices": [{"index": 0, "delta": {"content": chunk_txt}, "finish_reason": None}],
                                    }
                                )
                                return False
                            pending_content += chunk_txt
                            earliest = -1
                            for s in stop_list:
                                pos = pending_content.find(s)
                                if pos >= 0 and (earliest < 0 or pos < earliest):
                                    earliest = pos
                            if earliest >= 0:
                                to_emit = pending_content[:earliest]
                                pending_content = ""
                                if to_emit:
                                    send_sse(
                                        {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": engine.model_name,
                                            "choices": [{"index": 0, "delta": {"content": to_emit}, "finish_reason": None}],
                                        }
                                    )
                                finish_reason = "stop"
                                hit_stop = True
                                return True
                            if holdback == 0:
                                to_emit = pending_content
                                pending_content = ""
                            elif len(pending_content) > holdback:
                                to_emit = pending_content[:-holdback]
                                pending_content = pending_content[-holdback:]
                            else:
                                to_emit = ""
                            if to_emit:
                                send_sse(
                                    {
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": engine.model_name,
                                        "choices": [{"index": 0, "delta": {"content": to_emit}, "finish_reason": None}],
                                    }
                                )
                            return False

                        def flush_pending_content_before_special() -> None:
                            nonlocal pending_content
                            if pending_content and not hit_stop:
                                send_sse(
                                    {
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": engine.model_name,
                                        "choices": [{"index": 0, "delta": {"content": pending_content}, "finish_reason": None}],
                                    }
                                )
                                pending_content = ""

                        def send_tc_header(initial_args: str = "") -> None:
                            nonlocal tc_header_sent, tc_count
                            if tc_header_sent:
                                return
                            tc_header_sent = True
                            tc_count += 1
                            send_sse(
                                {
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": engine.model_name,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {
                                                "tool_calls": [
                                                    {
                                                        "index": tc_index,
                                                        "id": _make_tool_call_id("".join(tc_id_buf)),
                                                        "type": "function",
                                                        "function": {
                                                            "name": "".join(tc_name_buf).strip(),
                                                            "arguments": initial_args,
                                                        },
                                                    }
                                                ]
                                            },
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                            )

                        def finalize_active_tc() -> None:
                            nonlocal tc_active, tc_args_has_text
                            if not tc_active:
                                return
                            tail_tc = dec.decode(b"", final=True)
                            if tail_tc:
                                if mode == "tc_name":
                                    tc_name_buf.append(tail_tc)
                                elif mode == "tc_call_id":
                                    tc_id_buf.append(tail_tc)
                                elif mode == "tc_args":
                                    send_tc_header()
                                    tc_args_has_text = True
                                    send_sse(
                                        {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": engine.model_name,
                                            "choices": [
                                                {
                                                    "index": 0,
                                                    "delta": {
                                                        "tool_calls": [
                                                            {
                                                                "index": tc_index,
                                                                "function": {"arguments": tail_tc},
                                                            }
                                                        ]
                                                    },
                                                    "finish_reason": None,
                                                }
                                            ],
                                        }
                                    )
                            if not tc_header_sent:
                                if "".join(tc_name_buf).strip():
                                    send_tc_header("{}")
                            elif not tc_args_has_text:
                                send_sse(
                                    {
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": engine.model_name,
                                        "choices": [
                                            {
                                                "index": 0,
                                                "delta": {
                                                    "tool_calls": [
                                                        {
                                                            "index": tc_index,
                                                            "function": {"arguments": "{}"},
                                                        }
                                                    ]
                                                },
                                                "finish_reason": None,
                                            }
                                        ],
                                    }
                                )
                            tc_active = False

                        cached_tokens = 0
                        with contextlib.closing(
                            engine.generate(prompt_ids, max_tokens, temp, top_p, min_p, top_k, seed)
                        ) as gen:
                            for ev in gen:
                                if ev[0] == "keepalive":
                                    self.wfile.write(b": keepalive\n\n")
                                    self.wfile.flush()
                                    continue
                                if ev[0] == "done":
                                    pp_ms, tg_ms = ev[1], ev[2]
                                    cached_tokens = ev[3] if len(ev) > 3 else 0
                                    break
                                _, tid, piece = ev
                                if tid == ID_EOS:
                                    finish_reason = "stop"
                                    continue
                                comp_tokens += 1
                                if tid == ID_THINK:
                                    if tc_active:
                                        finalize_active_tc()
                                    else:
                                        tail_c = dec.decode(b"", final=True)
                                        if tail_c and mode == "content":
                                            emit_content_text(tail_c)
                                        flush_pending_content_before_special()
                                    dec = codecs.getincrementaldecoder("utf-8")("replace")
                                    mode = "think"
                                    continue
                                if tid == ID_THINK_END:
                                    tail = dec.decode(b"", final=True)
                                    if tail and mode == "think":
                                        send_sse(
                                            {
                                                "id": cid,
                                                "object": "chat.completion.chunk",
                                                "created": created,
                                                "model": engine.model_name,
                                                "choices": [{"index": 0, "delta": {"reasoning_content": tail}, "finish_reason": None}],
                                            }
                                        )
                                    dec = codecs.getincrementaldecoder("utf-8")("replace")
                                    mode = "content"
                                    continue
                                if tid == ID_TOOL_CALLS:
                                    if tc_active:
                                        finalize_active_tc()
                                    else:
                                        tail_pre = dec.decode(b"", final=True)
                                        if tail_pre:
                                            if mode == "think":
                                                send_sse(
                                                    {
                                                        "id": cid,
                                                        "object": "chat.completion.chunk",
                                                        "created": created,
                                                        "model": engine.model_name,
                                                        "choices": [{"index": 0, "delta": {"reasoning_content": tail_pre}, "finish_reason": None}],
                                                    }
                                                )
                                            elif mode == "content":
                                                if emit_content_text(tail_pre):
                                                    break
                                        flush_pending_content_before_special()
                                    dec = codecs.getincrementaldecoder("utf-8")("replace")
                                    tc_active = True
                                    tc_header_sent = False
                                    tc_index += 1
                                    tc_id_buf = []
                                    tc_name_buf = []
                                    tc_args_has_text = False
                                    mode = "tc_name"
                                    continue
                                if tid == ID_CALL_ID and tc_active:
                                    tail_cid = dec.decode(b"", final=True)
                                    if tail_cid and mode == "tc_name":
                                        tc_name_buf.append(tail_cid)
                                    dec = codecs.getincrementaldecoder("utf-8")("replace")
                                    mode = "tc_call_id"
                                    continue
                                if tid == ID_ARGS and tc_active:
                                    tail_arg = dec.decode(b"", final=True)
                                    if tail_arg:
                                        if mode == "tc_name":
                                            tc_name_buf.append(tail_arg)
                                        elif mode == "tc_call_id":
                                            tc_id_buf.append(tail_arg)
                                    dec = codecs.getincrementaldecoder("utf-8")("replace")
                                    mode = "tc_args"
                                    send_tc_header()
                                    continue
                                text = dec.decode(piece, final=False)
                                if not text:
                                    continue
                                if mode == "think":
                                    send_sse(
                                        {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": engine.model_name,
                                            "choices": [{"index": 0, "delta": {"reasoning_content": text}, "finish_reason": None}],
                                        }
                                    )
                                elif mode == "tc_name":
                                    tc_name_buf.append(text)
                                elif mode == "tc_call_id":
                                    tc_id_buf.append(text)
                                elif mode == "tc_args":
                                    send_tc_header()
                                    tc_args_has_text = True
                                    send_sse(
                                        {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": engine.model_name,
                                            "choices": [
                                                {
                                                    "index": 0,
                                                    "delta": {
                                                        "tool_calls": [
                                                            {
                                                                "index": tc_index,
                                                                "function": {"arguments": text},
                                                            }
                                                        ]
                                                    },
                                                    "finish_reason": None,
                                                }
                                            ],
                                        }
                                    )
                                else:
                                    if emit_content_text(text):
                                        break

                        if not hit_stop:
                            if tc_active:
                                finalize_active_tc()
                            else:
                                tail = dec.decode(b"", final=True)
                                if tail:
                                    if mode == "think":
                                        send_sse(
                                            {
                                                "id": cid,
                                                "object": "chat.completion.chunk",
                                                "created": created,
                                                "model": engine.model_name,
                                                "choices": [{"index": 0, "delta": {"reasoning_content": tail}, "finish_reason": None}],
                                            }
                                        )
                                    else:
                                        emit_content_text(tail)
                                if not hit_stop and pending_content:
                                    send_sse(
                                        {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": engine.model_name,
                                            "choices": [{"index": 0, "delta": {"content": pending_content}, "finish_reason": None}],
                                        }
                                    )
                                    pending_content = ""

                        if tc_count > 0:
                            finish_reason = "tool_calls"

                        tps = (comp_tokens / (tg_ms / 1000.0)) if tg_ms > 0 else 0.0
                        engine._log(
                            f"[gen] pt={len(prompt_ids)} cached={cached_tokens} ct={comp_tokens} pp={pp_ms:.0f}ms tg={tg_ms:.0f}ms ({tps:.2f} tok/s) tc={tc_count}"
                        )
                        send_sse(
                            {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": engine.model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                                "usage": {
                                    "prompt_tokens": len(prompt_ids),
                                    "completion_tokens": comp_tokens,
                                    "total_tokens": len(prompt_ids) + comp_tokens,
                                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                                },
                                "timings": {
                                    "prompt_n": len(prompt_ids),
                                    "cache_n": cached_tokens,
                                    "prompt_ms": pp_ms,
                                    "predicted_n": comp_tokens,
                                    "predicted_ms": tg_ms,
                                    "predicted_per_second": round(tps, 2),
                                },
                            }
                        )
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return

                    # Non-streaming response
                    mode = "content"
                    dec = codecs.getincrementaldecoder("utf-8")("replace")
                    think_buf: List[str] = []
                    content_buf: List[str] = []
                    tool_calls_out: List[Dict[str, Any]] = []
                    tc_active = False
                    tc_id_buf = []
                    tc_name_buf = []
                    tc_args_buf: List[str] = []
                    comp_tokens = 0
                    finish_reason = "length"
                    pp_ms = 0.0
                    tg_ms = 0.0

                    def flush_nonstream_tc() -> None:
                        nonlocal tc_active
                        if not tc_active:
                            return
                        tail_tc = dec.decode(b"", final=True)
                        if tail_tc:
                            if mode == "tc_name":
                                tc_name_buf.append(tail_tc)
                            elif mode == "tc_call_id":
                                tc_id_buf.append(tail_tc)
                            elif mode == "tc_args":
                                tc_args_buf.append(tail_tc)
                        fn_name = "".join(tc_name_buf).strip()
                        if fn_name:
                            raw_args = "".join(tc_args_buf).strip()
                            tool_calls_out.append(
                                {
                                    "id": _make_tool_call_id("".join(tc_id_buf)),
                                    "type": "function",
                                    "function": {
                                        "name": fn_name,
                                        "arguments": raw_args if raw_args else "{}",
                                    },
                                }
                            )
                        tc_active = False

                    cached_tokens = 0
                    with contextlib.closing(
                        engine.generate(prompt_ids, max_tokens, temp, top_p, min_p, top_k, seed)
                    ) as gen:
                        for ev in gen:
                            if ev[0] == "keepalive":
                                continue
                            if ev[0] == "done":
                                pp_ms, tg_ms = ev[1], ev[2]
                                cached_tokens = ev[3] if len(ev) > 3 else 0
                                break
                            _, tid, piece = ev
                            if tid == ID_EOS:
                                finish_reason = "stop"
                                continue
                            comp_tokens += 1
                            if tid == ID_THINK:
                                if tc_active:
                                    flush_nonstream_tc()
                                else:
                                    tail_p = dec.decode(b"", final=True)
                                    if tail_p and mode == "content":
                                        content_buf.append(tail_p)
                                dec = codecs.getincrementaldecoder("utf-8")("replace")
                                mode = "think"
                                continue
                            if tid == ID_THINK_END:
                                tail = dec.decode(b"", final=True)
                                if tail and mode == "think":
                                    think_buf.append(tail)
                                dec = codecs.getincrementaldecoder("utf-8")("replace")
                                mode = "content"
                                continue
                            if tid == ID_TOOL_CALLS:
                                if tc_active:
                                    flush_nonstream_tc()
                                else:
                                    tail_p = dec.decode(b"", final=True)
                                    if tail_p:
                                        (think_buf if mode == "think" else content_buf).append(tail_p)
                                dec = codecs.getincrementaldecoder("utf-8")("replace")
                                tc_active = True
                                tc_id_buf = []
                                tc_name_buf = []
                                tc_args_buf = []
                                mode = "tc_name"
                                continue
                            if tid == ID_CALL_ID and tc_active:
                                tail_cid = dec.decode(b"", final=True)
                                if tail_cid and mode == "tc_name":
                                    tc_name_buf.append(tail_cid)
                                dec = codecs.getincrementaldecoder("utf-8")("replace")
                                mode = "tc_call_id"
                                continue
                            if tid == ID_ARGS and tc_active:
                                tail_arg = dec.decode(b"", final=True)
                                if tail_arg:
                                    if mode == "tc_name":
                                        tc_name_buf.append(tail_arg)
                                    elif mode == "tc_call_id":
                                        tc_id_buf.append(tail_arg)
                                dec = codecs.getincrementaldecoder("utf-8")("replace")
                                mode = "tc_args"
                                continue
                            text = dec.decode(piece, final=False)
                            if not text:
                                continue
                            if mode == "think":
                                think_buf.append(text)
                            elif mode == "tc_name":
                                tc_name_buf.append(text)
                            elif mode == "tc_call_id":
                                tc_id_buf.append(text)
                            elif mode == "tc_args":
                                tc_args_buf.append(text)
                            else:
                                content_buf.append(text)

                    if tc_active:
                        flush_nonstream_tc()
                    else:
                        tail = dec.decode(b"", final=True)
                        if tail:
                            (think_buf if mode == "think" else content_buf).append(tail)

                    content_str = "".join(content_buf)
                    for s in stop_list:
                        pos = content_str.find(s)
                        if pos >= 0:
                            content_str = content_str[:pos]
                            finish_reason = "stop"
                    think_str = "".join(think_buf)
                    if tool_calls_out:
                        finish_reason = "tool_calls"

                    tps = (comp_tokens / (tg_ms / 1000.0)) if tg_ms > 0 else 0.0
                    engine._log(
                        f"[gen] pt={len(prompt_ids)} cached={cached_tokens} ct={comp_tokens} pp={pp_ms:.0f}ms tg={tg_ms:.0f}ms ({tps:.2f} tok/s) tc={len(tool_calls_out)}"
                    )

                    msg_obj: Dict[str, Any] = {
                        "role": "assistant",
                        "content": None if (tool_calls_out and not content_str) else content_str,
                    }
                    if think_str:
                        msg_obj["reasoning_content"] = think_str
                    if tool_calls_out:
                        msg_obj["tool_calls"] = tool_calls_out

                    self._send_json(
                        200,
                        {
                            "id": cid,
                            "object": "chat.completion",
                            "created": created,
                            "model": engine.model_name,
                            "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
                            "usage": {
                                "prompt_tokens": len(prompt_ids),
                                "completion_tokens": comp_tokens,
                                "total_tokens": len(prompt_ids) + comp_tokens,
                                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                            },
                            "timings": {
                                "prompt_n": len(prompt_ids),
                                "cache_n": cached_tokens,
                                "prompt_ms": pp_ms,
                                "predicted_n": comp_tokens,
                                "predicted_ms": tg_ms,
                                "predicted_per_second": round(tps, 2),
                            },
                        },
                    )
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as exc:
                    engine._log(f"[nemochonk_server] client disconnected: {exc}")
                except Exception as exc:
                    engine._log(f"[nemochonk_server] ERROR: {exc}")
                    if not headers_sent:
                        try:
                            self._send_json(500, {"error": {"message": str(exc)}})
                        except Exception:
                            pass

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="strata")
    ap.add_argument("--config", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    engine = NemoChonkEngine(cfg)
    atexit.register(engine.shutdown)
    t_load = threading.Thread(target=engine.start_locked, daemon=True)
    t_load.start()

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(engine))

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception:
        pass

    engine._log(f"[nemochonk_server] listening on http://{args.host}:{args.port} (loading model...)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        engine.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
