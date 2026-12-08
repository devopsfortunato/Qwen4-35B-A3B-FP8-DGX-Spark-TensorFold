#!/usr/bin/env python3
"""Offline unit & mock-server tests for proxy/qwen4_consensus_proxy.py (stdlib only)."""
import http.server
import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_consensus_proxy as P  # noqa: E402


class TestPureHelpers(unittest.TestCase):
    def test_canonicalize_tools_and_tool_calls(self):
        body = {
            "model": "Qwen4-35B-A3B-FP8",
            "tools": [
                {"type": "function", "function": {"name": "z_tool", "parameters": {"b": 2, "a": 1}}},
                {"type": "function", "function": {"name": "a_tool", "parameters": {"d": 4, "c": 3}}},
            ],
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "1", "type": "function", "function": {"name": "a_tool", "arguments": '{"z": 1, "a": 2}'}}
                    ],
                },
            ],
        }
        out, changed = P._canonicalize_request(body)
        self.assertTrue(changed)
        self.assertEqual([t["function"]["name"] for t in out["tools"]], ["a_tool", "z_tool"])
        self.assertEqual(list(out["tools"][0]["function"]["parameters"].keys()), ["c", "d"])
        self.assertEqual(out["messages"][1]["tool_calls"][0]["function"]["arguments"], '{"a":2,"z":1}')
        out2, changed2 = P._canonicalize_request(out)
        self.assertFalse(changed2)
        self.assertEqual(out2, out)

        # Regression: already-sorted tool list with unsorted dict keys must still canonicalize
        body_same_order = {
            "model": "Qwen4-35B-A3B-FP8",
            "tools": [
                {"type": "function", "function": {"name": "a_tool", "description": "A", "parameters": {"z": 1, "a": 2}}},
            ],
        }
        out3, changed3 = P._canonicalize_request(body_same_order)
        self.assertTrue(changed3)
        self.assertEqual(list(out3["tools"][0]["function"].keys()), ["description", "name", "parameters"])
        self.assertEqual(list(out3["tools"][0]["function"]["parameters"].keys()), ["a", "z"])

    def test_normalize_qwen4_reasoning_effort_none(self):
        body = {"model": "Qwen4-35B-A3B-FP8", "reasoning_effort": "none", "messages": [{"role": "user", "content": "ok"}]}
        out, changed = P._normalize_qwen4_request(body)
        self.assertTrue(changed)
        self.assertNotIn("reasoning_effort", out)
        self.assertEqual(out["chat_template_kwargs"], {"enable_thinking": False})

        # Explicit enable_thinking is respected
        body2 = {
            "model": "Qwen4-35B-A3B-FP8",
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": True},
        }
        out2, changed2 = P._normalize_qwen4_request(body2)
        self.assertTrue(changed2)
        self.assertTrue(out2["chat_template_kwargs"]["enable_thinking"])

        # Non-'none' effort is untouched
        body3 = {"model": "Qwen4-35B-A3B-FP8", "reasoning_effort": "high"}
        out3, changed3 = P._normalize_qwen4_request(body3)
        self.assertFalse(changed3)
        self.assertEqual(out3["reasoning_effort"], "high")

    def test_prefix_preserving_compaction_and_clamp(self):
        msgs = [{"role": "system", "content": "SYS " + ("S" * 5000)}]
        for i in range(6):
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"HEAD_{i} " + ("X" * 12000) + f" TAIL_{i}"})
        for i in range(8):
            msgs.append({"role": "user", "content": f"RECENT_{i} " + ("R" * 5000)})
        body = {"model": "Qwen4-35B-A3B-FP8", "messages": msgs, "max_tokens": 32768}

        compacted, freed, n_msgs = P._compact_context(body, target_free=30000)
        self.assertGreater(freed, 30000)
        self.assertGreaterEqual(n_msgs, 3)
        # System message and last 8 messages must remain 100% verbatim
        self.assertEqual(compacted["messages"][0], msgs[0])
        self.assertEqual(compacted["messages"][-8:], msgs[-8:])
        self.assertIn("compacted", compacted["messages"][1]["content"])

        # Reactive 400 recovery: overflow -> compact; roomy avail -> clamp
        rec_ovf, did_compact = P._recover_from_400(body, "rendered prompt has 270000 tokens; exceeds the context window")
        self.assertTrue(did_compact)
        self.assertIsNotNone(rec_ovf)

        rec_clamp, did_compact2 = P._recover_from_400(
            {"model": "Qwen4-35B-A3B-FP8", "messages": msgs[:2], "max_tokens": 32768, "thinking_budget": 20000},
            "request at most 8192 reply tokens",
        )
        self.assertFalse(did_compact2)
        self.assertEqual(rec_clamp["max_tokens"], 8192)
        self.assertEqual(rec_clamp["thinking_budget"], 8192 - 512)

    def test_loop_detector(self):
        normal = "".join(f"Step {i}: compute value {i * 7 + 3} and verify delta {i % 13}.\n" for i in range(60))
        self.assertFalse(P._detect_reasoning_loop(normal))

        chunk = "Wait, let me double check the exact index boundary condition again carefully.\n"
        self.assertTrue(P._detect_reasoning_loop(chunk * 10))
        self.assertTrue(P._detect_reasoning_loop("ab" * 1000))

    def test_vote_key_and_tool_call_canon(self):
        self.assertEqual(P._extract_vote_key("Reasoning...\nFINAL_ANSWER: \\boxed{42}"), "I:42")
        self.assertEqual(P._extract_vote_key("```json\n{\"b\": 1, \"a\": 2}\n```"), 'J:{"a": 2, "b": 1}')
        ok, key = P._canonicalize_tool_calls(
            [{"type": "function", "function": {"name": "read_file", "arguments": '{"b": 2, "a": 1}'}}]
        )
        self.assertTrue(ok)
        self.assertEqual(key, 'TC:[["read_file",{"a":1,"b":2}]]')
        ok_bad, key_bad = P._canonicalize_tool_calls(
            [{"type": "function", "function": {"name": "read_file", "arguments": "{bad json"}}]
        )
        self.assertFalse(ok_bad)
        self.assertIsNone(key_bad)


class TestMockUpstreamIntegration(unittest.TestCase):
    def setUp(self):
        self.state = {
            "reject_thinking_budget": True,
            "emit_logprobs": False,
            "tool_calls_seen": 0,
            "loop_once": False,
            "last_direct_body": None,
            "slow_straggler_cancelled": False,
        }
        state = self.state

        class MockEngine(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *a):
                pass

            def _send_json(self, code, obj):
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/health":
                    return self._send_json(200, {"status": "ok"})
                if self.path == "/v1/models":
                    return self._send_json(200, {"object": "list", "data": [{"id": "Qwen4-35B-A3B-FP8", "object": "model"}]})
                return self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n))
                if state["reject_thinking_budget"] and ("thinking_budget" in body or "answer_max" in body):
                    return self._send_json(400, {"error": {"message": "unknown field thinking_budget / answer_max"}})
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    def send_ev(ev):
                        self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                        self.wfile.flush()

                    # Loop-guard test trigger
                    if state["loop_once"]:
                        state["loop_once"] = False
                        rep = "Wait let me re-verify the exact boundary condition on line 42 again.\n"
                        try:
                            for _ in range(80):
                                send_ev({"id": "c1", "model": body["model"], "choices": [{"index": 0, "delta": {"reasoning_content": rep}, "finish_reason": None}]})
                                time.sleep(0.002)
                        except Exception:
                            return
                        send_ev({"id": "c1", "model": body["model"], "choices": [{"index": 0, "delta": {"content": "done"}, "finish_reason": "stop"}]})
                        self.wfile.write(b"data: [DONE]\n\n")
                        return

                    # Tool quorum-2 test
                    if body.get("tools"):
                        state["tool_calls_seen"] += 1
                        idx = state["tool_calls_seen"]
                        # First call: deep reasoning (rtok=7000) -> triggers Quorum-2 (+3 parallel)
                        # Calls 2 & 3: agree quickly; Call 4: slow straggler that should be cancelled
                        if idx == 4:
                            try:
                                for _ in range(40):
                                    send_ev({"id": f"c{idx}", "model": body["model"], "choices": [{"index": 0, "delta": {"reasoning_content": "thinking..."}, "finish_reason": None}]})
                                    time.sleep(0.05)
                            except Exception:
                                state["slow_straggler_cancelled"] = True
                                return
                        rtok = 7000 if idx == 1 else 200
                        tc = [{"index": 0, "id": f"call_{idx}", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}]
                        send_ev({"id": f"c{idx}", "model": body["model"], "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "plan"}, "finish_reason": None}]})
                        send_ev({"id": f"c{idx}", "model": body["model"], "choices": [{"index": 0, "delta": {"tool_calls": tc}, "finish_reason": "tool_calls"}]})
                        send_ev({"id": f"c{idx}", "model": body["model"], "choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": rtok + 10, "prompt_tokens_details": {"cached_tokens": 90}, "completion_tokens_details": {"reasoning_tokens": rtok}}})
                        self.wfile.write(b"data: [DONE]\n\n")
                        return

                    # Non-tool consensus test
                    send_ev({"id": "cnt", "model": body["model"], "choices": [{"index": 0, "delta": {"role": "assistant", "content": "FINAL_ANSWER: 42"}, "finish_reason": "stop"}]})
                    send_ev({"id": "cnt", "model": body["model"], "choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 40}}})
                    self.wfile.write(b"data: [DONE]\n\n")
                    return

                # Non-streaming (probe or -direct)
                state["last_direct_body"] = body
                ch = {"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}
                if state["emit_logprobs"] and body.get("logprobs"):
                    ch["logprobs"] = {"content": [{"token": "OK", "logprob": -0.05}]}
                return self._send_json(
                    200,
                    {
                        "id": "c-direct",
                        "object": "chat.completion",
                        "model": body["model"],
                        "choices": [ch],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                    },
                )

        self.engine_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockEngine)
        self.engine_port = self.engine_srv.server_address[1]
        self.engine_thr = threading.Thread(target=self.engine_srv.serve_forever, daemon=True)
        self.engine_thr.start()

        self._orig_up = P.UP
        self._orig_key = P.API_KEY
        self._orig_caps = dict(P.ENGINE_CAPS)
        P.UP = f"http://127.0.0.1:{self.engine_port}"
        P.API_KEY = "test-secret-key"

        self.proxy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), P.H)
        self.proxy_port = self.proxy_srv.server_address[1]
        self.proxy_thr = threading.Thread(target=self.proxy_srv.serve_forever, daemon=True)
        self.proxy_thr.start()

    def tearDown(self):
        self.proxy_srv.shutdown()
        self.proxy_srv.server_close()
        self.engine_srv.shutdown()
        self.engine_srv.server_close()
        P.UP = self._orig_up
        P.API_KEY = self._orig_key
        P.ENGINE_CAPS.clear()
        P.ENGINE_CAPS.update(self._orig_caps)

    def _req(self, path, body=None, auth="Bearer test-secret-key"):
        data = json.dumps(body).encode() if body is not None else None
        hdrs = {}
        if auth is not None:
            hdrs["Authorization"] = auth
        if data is not None:
            hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(f"http://127.0.0.1:{self.proxy_port}{path}", data, hdrs)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_capability_probe_auth_models_and_direct_route(self):
        caps = P.probe_engine_capabilities()
        self.assertTrue(caps["probed"])
        self.assertFalse(caps["logprobs"])
        self.assertFalse(caps["thinking_budget"])
        self.assertFalse(caps["answer_max"])

        # /health is open and includes proxy_capabilities
        st_h, j_h = self._req("/health", auth=None)
        self.assertEqual(st_h, 200)
        self.assertEqual(j_h["proxy"], "qwen4-consensus")
        self.assertFalse(j_h["proxy_capabilities"]["logprobs"])

        # /v1/models requires auth and exposes -consensus & -direct
        st_401, _ = self._req("/v1/models", auth=None)
        self.assertEqual(st_401, 401)
        st_m, j_m = self._req("/v1/models")
        self.assertEqual(st_m, 200)
        ids = {m["id"] for m in j_m["data"]}
        self.assertIn("Qwen4-35B-A3B-FP8", ids)
        self.assertIn("Qwen4-35B-A3B-FP8-consensus", ids)
        self.assertIn("Qwen4-35B-A3B-FP8-direct", ids)

        # -direct translates reasoning_effort='none' for Qwen4
        st_d, j_d = self._req(
            "/v1/chat/completions",
            {
                "model": "Qwen4-35B-A3B-FP8-direct",
                "reasoning_effort": "none",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        self.assertEqual(st_d, 200)
        self.assertEqual(self.state["last_direct_body"]["model"], "Qwen4-35B-A3B-FP8")
        self.assertNotIn("reasoning_effort", self.state["last_direct_body"])
        self.assertFalse(self.state["last_direct_body"]["chat_template_kwargs"]["enable_thinking"])

    def test_structural_tool_quorum2_and_non_tool_w1_agreement(self):
        P.probe_engine_capabilities()

        # Tool turn with deep rtok=7000 escalates structurally without logprobs and hits Quorum-2 early-cancel
        st, j = self._req(
            "/v1/chat/completions",
            {
                "model": "Qwen4-35B-A3B-FP8",
                "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
                "messages": [{"role": "user", "content": "read a.py"}],
                "max_tokens": 32768,
            },
        )
        self.assertEqual(st, 200)
        meta = j["consensus_meta"]
        self.assertEqual(meta["gating"], "structural")
        self.assertTrue(meta["quorum_cancelled"])
        self.assertTrue(meta["mode"].startswith("tool_quorum2:deep_think"))

        # Non-tool wave 1 2/2 agreement early stop (stochastic temp=1.0)
        st2, j2 = self._req(
            "/v1/chat/completions",
            {
                "model": "Qwen4-35B-A3B-FP8",
                "messages": [{"role": "user", "content": "What is 6*7?"}],
                "max_tokens": 4096,
                "temperature": 1.0,
            },
        )
        self.assertEqual(st2, 200)
        self.assertEqual(j2["consensus"]["mode"], "w1_2of2")
        self.assertEqual(j2["consensus"]["gating"], "structural")
        self.assertEqual(j2["choices"][0]["message"]["content"], "FINAL_ANSWER: 42")

        # Greedy temp=0 must skip duplicate N>1 fanout and run single-pass
        st3, j3 = self._req(
            "/v1/chat/completions",
            {
                "model": "Qwen4-35B-A3B-FP8",
                "messages": [{"role": "user", "content": "What is 6*7?"}],
                "max_tokens": 4096,
                "temperature": 0.0,
            },
        )
        self.assertEqual(st3, 200)
        self.assertEqual(j3["consensus"]["mode"], "greedy_single_pass")
        self.assertEqual(j3["consensus"]["n"], 1)

    def test_loop_guard_aborts_and_retries_without_thinking_budget(self):
        P.probe_engine_capabilities()
        self.state["loop_once"] = True
        st, j = P.upstream_stream_collect(
            "/v1/chat/completions",
            {"model": "Qwen4-35B-A3B-FP8", "messages": [{"role": "user", "content": "solve"}], "max_tokens": 32768},
            "Bearer test-secret-key",
        )
        self.assertEqual(st, 200)
        self.assertTrue(j.get("_proxy_loop_retried"))
        self.assertEqual(j["choices"][0]["message"]["content"], "FINAL_ANSWER: 42")


if __name__ == "__main__":
    unittest.main(verbosity=2)
