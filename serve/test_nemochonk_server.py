#!/usr/bin/env python3
"""Unit tests for nemochonk_server.py protocol hardening (P0-1, P1-2, P1-3, P2-1)."""

import base64
import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer

SERVE_DIR = os.path.dirname(os.path.abspath(__file__))
if SERVE_DIR not in sys.path:
    sys.path.insert(0, SERVE_DIR)

import nemochonk_server as ns


MOCK_ENGINE_SCRIPT = r"""
import base64, sys, time

sys.stdout.write("INFO engine=mock backend=hip\n")
sys.stdout.write("READY 64 2\n")
sys.stdout.flush()

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line in ("QUIT", "EXIT"):
        break
    if line.startswith("ENC "):
        b64 = line[4:]
        txt = base64.b64decode(b64).decode("utf-8", errors="replace")
        if "TRIGGER_ENC_ERR" in txt:
            sys.stdout.write("ERR mock_enc_error\n")
            sys.stdout.flush()
            continue
        if "TRIGGER_LONG_PROMPT" in txt:
            ids = ",".join(str(100 + i) for i in range(70))
            sys.stdout.write(f"IDS {ids}\n")
            sys.stdout.flush()
            continue
        ids = ",".join(str(100 + (ord(c) % 50)) for c in txt[:8]) or "101"
        sys.stdout.write(f"IDS {ids}\n")
        sys.stdout.flush()
        continue
    if line.startswith("GEN "):
        parts = line.split()
        max_new = int(parts[1])
        # Decode marker from seed: seed=111 -> abort stream test, seed=222 -> cross-token stop test,
        # seed=333 -> normal clean tag, seed=444 -> mid-stream ERR
        seed = 0
        for p in parts:
            if p.startswith("seed="):
                seed = int(p.split("=", 1)[1])
        sys.stdout.write("PP 4 1.00\n")
        sys.stdout.flush()
        if seed == 111:
            tokens = [f"OLD_{i} " for i in range(min(max_new, 20))]
        elif seed == 222:
            tokens = ["Hello ", "wo", "rld! ST", "OP_HERE", " trailing_junk"]
        elif seed == 444:
            sys.stdout.write(f"TOK 200 {base64.b64encode(b'partial').decode('ascii')}\n")
            sys.stdout.write("ERR mock_gen_error\n")
            sys.stdout.flush()
            continue
        elif seed == 555:
            # Emit [THINK]plan[/THINK][TOOL_CALLS]get_weather[ARGS]{"city":"Tokyo"}
            seq = [
                (34, b""),
                (301, b"plan"),
                (35, b""),
                (9, b""),
                (302, b"get_"),
                (303, b"weather"),
                (32, b""),
                (304, b'{"city":'),
                (305, b'"Tokyo"}'),
                (2, b""),
            ]
            for tid, raw_b in seq:
                b = base64.b64encode(raw_b).decode("ascii") if raw_b else ""
                sys.stdout.write(f"TOK {tid} {b}\n")
            sys.stdout.write(f"DONE {len(seq)} 5.00\n")
            sys.stdout.flush()
            continue
        elif seed == 666:
            # Parallel tool calls: read_file + list_dir
            seq = [
                (9, b""), (301, b"read_file"), (32, b""), (302, b'{"path":"a.py"}'),
                (9, b""), (303, b"list_dir"), (32, b""), (304, b'{"path":"."}'),
                (2, b""),
            ]
            for tid, raw_b in seq:
                b = base64.b64encode(raw_b).decode("ascii") if raw_b else ""
                sys.stdout.write(f"TOK {tid} {b}\n")
            sys.stdout.write(f"DONE {len(seq)} 5.00\n")
            sys.stdout.flush()
            continue
        else:
            tokens = ["FRESH_", "OK"]
        for i, tok in enumerate(tokens):
            b = base64.b64encode(tok.encode("utf-8")).decode("ascii")
            sys.stdout.write(f"TOK {300 + i} {b}\n")
            sys.stdout.flush()
            if seed == 111:
                time.sleep(0.01)
        sys.stdout.write(f"TOK {ns_eos} \n" if False else "TOK 2 \n")
        sys.stdout.write(f"DONE {len(tokens) + 1} 5.00\n")
        sys.stdout.flush()
"""


class TestNemoChonkServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8")
        cls.tmp.write(MOCK_ENGINE_SCRIPT)
        cls.tmp.close()
        cfg = {
            "exe": sys.executable,
            "cwd": SERVE_DIR,
            "args": ["-u", cls.tmp.name],
            "model_name": "mock-nemochonk",
            "drain_timeout_sec": 5.0,
        }
        cls.engine = ns.NemoChonkEngine(cfg)
        cls.engine.start_locked()
        assert cls.engine.ready, f"mock engine not ready: {cls.engine.load_error}"
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), ns.make_handler(cls.engine))
        cls.port = cls.httpd.server_address[1]
        cls.t = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.t.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.engine.shutdown()
        try:
            os.unlink(cls.tmp.name)
        except OSError:
            pass

    def _post(self, payload, extra_headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        body = json.dumps(payload).encode("utf-8")
        hdrs = {"Content-Type": "application/json", "Content-Length": str(len(body))}
        if extra_headers:
            hdrs.update(extra_headers)
        conn.request("POST", "/v1/chat/completions", body=body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp.status, data

    def test_p0_1_stream_abort_drains_cleanly(self):
        # 1. Start streaming request with 20 tokens and abruptly close TCP socket after first chunk
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        body = json.dumps({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "max_tokens": 20,
            "seed": 111,
        }).encode("utf-8")
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode("ascii") + body
        s.sendall(req)
        chunk = s.recv(512)
        self.assertIn(b"200 OK", chunk)
        s.close()  # Abrupt client disconnect!

        # 2. Immediately send next request — must receive ONLY FRESH_OK, zero OLD_ tokens!
        status, data = self._post({
            "messages": [{"role": "user", "content": "next"}],
            "stream": False,
            "max_tokens": 10,
            "seed": 333,
        })
        self.assertEqual(status, 200)
        obj = json.loads(data.decode("utf-8"))
        content = obj["choices"][0]["message"]["content"]
        self.assertEqual(content, "FRESH_OK")
        self.assertNotIn("OLD_", content)

    def test_p1_2_streaming_stop_sequence_trims_and_drains(self):
        status, data = self._post({
            "messages": [{"role": "user", "content": "stop test"}],
            "stream": True,
            "max_tokens": 20,
            "seed": 222,
            "stop": ["STOP_HERE"],
        })
        self.assertEqual(status, 200)
        text = data.decode("utf-8")
        emitted = []
        finish_reason = None
        for line in text.splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            ch = ev["choices"][0]
            if "content" in ch.get("delta", {}):
                emitted.append(ch["delta"]["content"])
            if ch.get("finish_reason") is not None:
                finish_reason = ch["finish_reason"]
        full = "".join(emitted)
        self.assertEqual(full, "Hello world! ")
        self.assertNotIn("STOP_HERE", full)
        self.assertNotIn("trailing_junk", full)
        self.assertEqual(finish_reason, "stop")

        # Follow-up request must remain completely synchronized
        status2, data2 = self._post({
            "messages": [{"role": "user", "content": "after stop"}],
            "stream": False,
            "seed": 333,
        })
        self.assertEqual(status2, 200)
        self.assertEqual(json.loads(data2)["choices"][0]["message"]["content"], "FRESH_OK")

    def test_p1_3_enc_err_no_hang(self):
        status, data = self._post({
            "messages": [{"role": "user", "content": "TRIGGER_ENC_ERR"}],
            "stream": False,
            "seed": 333,
        })
        self.assertEqual(status, 500)
        self.assertIn("mock_enc_error", data.decode("utf-8"))

    def test_p2_1_validation_400(self):
        # Context overflow -> 400
        status, data = self._post({
            "messages": [{"role": "user", "content": "TRIGGER_LONG_PROMPT"}],
            "stream": False,
        })
        self.assertEqual(status, 400)
        self.assertIn("context_length_exceeded", data.decode("utf-8"))

        # Invalid sampling param -> 400
        status2, _ = self._post({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": "not_a_float",
        })
        self.assertEqual(status2, 400)

        # Invalid Content-Length -> 400
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        s.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Length: abc\r\n\r\n"
        )
        raw = s.recv(1024)
        s.close()
        self.assertIn(b"400 Bad Request", raw)

    def test_midstream_err_recovers(self):
        status, data = self._post({
            "messages": [{"role": "user", "content": "err"}],
            "stream": False,
            "seed": 444,
        })
        self.assertEqual(status, 500)
        self.assertIn("mock_gen_error", data.decode("utf-8"))

        status2, data2 = self._post({
            "messages": [{"role": "user", "content": "ok"}],
            "stream": False,
            "seed": 333,
        })
        self.assertEqual(status2, 200)
        self.assertEqual(json.loads(data2)["choices"][0]["message"]["content"], "FRESH_OK")

    def test_tool_calls_nonstream_single_and_parallel(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather by city",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]
        status, data = self._post({
            "messages": [{"role": "user", "content": "Tokyo weather?"}],
            "tools": tools,
            "stream": False,
            "seed": 555,
        })
        self.assertEqual(status, 200)
        obj = json.loads(data.decode("utf-8"))
        ch = obj["choices"][0]
        self.assertEqual(ch["finish_reason"], "tool_calls")
        msg = ch["message"]
        self.assertIsNone(msg["content"])
        self.assertEqual(msg["reasoning_content"], "plan")
        self.assertEqual(len(msg["tool_calls"]), 1)
        tc = msg["tool_calls"][0]
        self.assertEqual(tc["type"], "function")
        self.assertTrue(tc["id"].startswith("call_"))
        self.assertEqual(tc["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"city": "Tokyo"})

        # Parallel tool calls
        status2, data2 = self._post({
            "messages": [{"role": "user", "content": "read & list"}],
            "tools": tools,
            "stream": False,
            "seed": 666,
        })
        self.assertEqual(status2, 200)
        obj2 = json.loads(data2.decode("utf-8"))
        tcs = obj2["choices"][0]["message"]["tool_calls"]
        self.assertEqual(obj2["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual([c["function"]["name"] for c in tcs], ["read_file", "list_dir"])
        self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"path": "a.py"})
        self.assertEqual(json.loads(tcs[1]["function"]["arguments"]), {"path": "."})

    def test_tool_calls_streaming_sse_single_and_parallel(self):
        status, data = self._post({
            "messages": [{"role": "user", "content": "stream parallel"}],
            "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
            "stream": True,
            "seed": 666,
        })
        self.assertEqual(status, 200)
        assembled = {}
        finish_reason = None
        for line in data.decode("utf-8").splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            ch = ev["choices"][0]
            if ch.get("finish_reason") is not None:
                finish_reason = ch["finish_reason"]
            for tc in ch.get("delta", {}).get("tool_calls", []):
                idx = tc["index"]
                ent = assembled.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if "id" in tc:
                    ent["id"] = tc["id"]
                fn = tc.get("function") or {}
                if "name" in fn:
                    ent["name"] += fn["name"]
                if "arguments" in fn:
                    ent["arguments"] += fn["arguments"]
        self.assertEqual(finish_reason, "tool_calls")
        self.assertEqual(len(assembled), 2)
        self.assertEqual(assembled[0]["name"], "read_file")
        self.assertEqual(json.loads(assembled[0]["arguments"]), {"path": "a.py"})
        self.assertEqual(assembled[1]["name"], "list_dir")
        self.assertEqual(json.loads(assembled[1]["arguments"]), {"path": "."})

    def test_prompt_ids_tool_ordering_and_models_meta(self):
        # Verify Tekken v15 special token ordering for tools + assistant tool_calls + out-of-order tool results
        with self.engine.lock:
            ids = self.engine.build_prompt_ids(
                messages=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "fn1", "arguments": "{}"}},
                            {"id": "c2", "type": "function", "function": {"name": "fn2", "arguments": "{}"}},
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c2", "content": "res2"},
                    {"role": "tool", "tool_call_id": "c1", "content": "res1"},
                ],
                reasoning_effort="low",
                tools=[{"type": "function", "function": {"name": "fn1", "description": "d", "parameters": {}}}],
            )
        self.assertIn(ns.ID_AVAILABLE_TOOLS, ids)
        self.assertIn(ns.ID_AVAILABLE_TOOLS_END, ids)
        self.assertEqual(ids.count(ns.ID_TOOL_CALLS), 2)
        self.assertEqual(ids.count(ns.ID_ARGS), 2)
        self.assertEqual(ids.count(ns.ID_TOOL_RESULTS), 2)
        self.assertEqual(ids.count(ns.ID_TOOL_RESULTS_END), 2)
        # Must end directly at [/TOOL_RESULTS] (no trailing [INST][/INST])
        self.assertEqual(ids[-1], ns.ID_TOOL_RESULTS_END)

        # tool_choice="none" must omit [AVAILABLE_TOOLS]
        with self.engine.lock:
            ids_none = self.engine.build_prompt_ids(
                messages=[{"role": "user", "content": "u"}],
                reasoning_effort="low",
                tools=[{"type": "function", "function": {"name": "fn1", "parameters": {}}}],
                tool_choice="none",
            )
        self.assertNotIn(ns.ID_AVAILABLE_TOOLS, ids_none)

        # /v1/models must expose meta.n_ctx for LlamaDock reuse check
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        conn.close()
        self.assertEqual(resp.status, 200)
        self.assertEqual(body["data"][0]["meta"]["n_ctx"], 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
