import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO / "scripts"
CLIENTS_DIR = REPO / "clients"
for p in (str(SCRIPTS_DIR), str(CLIENTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_capture(fn, *args, **kwargs):
    buf = io.StringIO()
    with redirect_stdout(buf):
        res = fn(*args, **kwargs)
    return res, buf.getvalue()


def git_run(repo, *args):
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="Test",
        GIT_AUTHOR_EMAIL="test@example.com",
        GIT_COMMITTER_NAME="Test",
        GIT_COMMITTER_EMAIL="test@example.com",
    )
    r = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return r.stdout.strip()


class PatchMixin:
    def patch(self, obj, attr, value):
        had = hasattr(obj, attr)
        old = getattr(obj, attr, None)
        setattr(obj, attr, value)

        def undo():
            if had:
                setattr(obj, attr, old)
            elif hasattr(obj, attr):
                delattr(obj, attr)

        self.addCleanup(undo)


class LongPathGateHarnessTests(PatchMixin, unittest.TestCase):
    def setUp(self):
        self.lpg = load_module("long_path_gate_under_test", SCRIPTS_DIR / "long-path-gate.py")
        self.patch(self.lpg.time, "sleep", lambda _: None)
        self.patch(self.lpg, "STOP_REQUEST", {"deferred": False, "seen": False})

    def test_pipeline_fallback_triggers_only_on_memory_refusal_with_launch_streams_offered(self):
        plan_reqs = []
        launched = []
        resident_refusal = {
            "body": None,
            "refusal": "Pipeline needs 243.8 GiB on Studio for its first layers. Studio can hold 236.9 GiB. Turn on SSD streaming to run it from disk.",
            "leaderRefusal": "",
            "weightsRefusal": "",
            "benchBlocking": "",
            "launchStreamsOffered": True,
            "streams": False,
            "plan": {
                "issues": [
                    {
                        "level": "error",
                        "text": "Pipeline needs 243.8 GiB on Studio for its first layers. Studio can hold 236.9 GiB. Turn on SSD streaming to run it from disk.",
                        "size": True,
                    }
                ]
            },
        }
        streamed_plan = {
            "leader": "studio-node",
            "refusal": "",
            "launchStreamsOffered": True,
            "streams": True,
            "body": {
                "role": "coordinator",
                "layers": "0:62",
                "ssdStreaming": True,
                "workers": [{"node": "mbp-node", "host": "10.0.0.1", "layers": "63:output"}],
            },
            "plan": {"issues": []},
        }

        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/plan":
                plan_reqs.append(dict(body or {}))
                if (body or {}).get("streamRun") is True:
                    return 200, streamed_plan
                return 200, resident_refusal
            if path == "/peers":
                return 200, {
                    "peers": [
                        {"nodeId": "studio-node", "name": "Studio", "self": False, "port": 8000, "route": {"addr": "10.0.0.2"}},
                        {"nodeId": "mbp-node", "name": "MBP", "self": True, "port": 8000},
                    ]
                }
            if path == "/cluster/launch":
                launched.append(dict(body or {}))
                return 202, {"ok": True}
            if path == "/instance":
                return 200, {"state": "ready", "modelId": "ergo-q2"}
            return 200, {}

        self.patch(self.lpg, "call", fake_call)
        (got, why), out = run_capture(self.lpg.pipeline_launch, "ergo-q2")
        self.assertIsNone(why, out)
        self.assertEqual(len(plan_reqs), 2)
        self.assertNotIn("streamRun", plan_reqs[0])
        self.assertIs(plan_reqs[1].get("streamRun"), True)
        self.assertEqual(got, ("10.0.0.2", "0:62 | 63:output", True))
        self.assertTrue(launched and launched[0].get("ssdStreaming") is True)
        self.assertIn("SSD streaming", out)
        self.assertIn("memory ceiling", out)

    def test_pipeline_fallback_blocks_when_launch_streams_offered_false(self):
        plan_reqs = []

        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/plan":
                plan_reqs.append(dict(body or {}))
                return 200, {
                    "body": None,
                    "refusal": "Pipeline needs more memory than these Macs can hold.",
                    "leaderRefusal": "",
                    "weightsRefusal": "",
                    "benchBlocking": "",
                    "launchStreamsOffered": False,
                    "plan": {
                        "issues": [
                            {"level": "error", "text": "Pipeline needs more memory than these Macs can hold.", "size": True}
                        ]
                    },
                }
            return 200, {}

        self.patch(self.lpg, "call", fake_call)
        got, why = self.lpg.pipeline_launch("qwen38-q4k")
        self.assertIsNone(got)
        self.assertIsNotNone(why)
        self.assertEqual(len(plan_reqs), 1)

    def test_pipeline_fallback_blocks_on_http_500(self):
        plan_reqs = []

        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/plan":
                plan_reqs.append(dict(body or {}))
                return 500, {
                    "body": None,
                    "launchStreamsOffered": True,
                    "refusal": "internal server error",
                    "plan": {"issues": [{"level": "error", "text": "memory ceiling", "size": True}]},
                }
            return 200, {}

        self.patch(self.lpg, "call", fake_call)
        got, why = self.lpg.pipeline_launch("ergo-q2")
        self.assertIsNone(got)
        self.assertIn("HTTP 500", why)
        self.assertEqual(len(plan_reqs), 1)

    def test_pipeline_fallback_blocks_on_non_memory_errors_and_missing_weights(self):
        cases = [
            (
                "missing weights",
                {
                    "body": None,
                    "launchStreamsOffered": True,
                    "refusal": "ergo-q2.gguf is not on this machine.",
                    "weightsRefusal": "ergo-q2.gguf is not on this machine.",
                    "leaderRefusal": "",
                    "benchBlocking": "",
                    "plan": {"issues": [{"level": "error", "text": "ergo-q2.gguf is not on this machine."}]},
                },
            ),
            (
                "leader refusal",
                {
                    "body": None,
                    "launchStreamsOffered": True,
                    "refusal": "No leader selected.",
                    "leaderRefusal": "No leader selected.",
                    "weightsRefusal": "",
                    "benchBlocking": "",
                    "plan": {"issues": [{"level": "error", "text": "No leader selected."}]},
                },
            ),
            (
                "structural split error",
                {
                    "body": None,
                    "launchStreamsOffered": True,
                    "refusal": "Pipeline gives every machine at least one layer.",
                    "leaderRefusal": "",
                    "weightsRefusal": "",
                    "benchBlocking": "",
                    "plan": {"issues": [{"level": "error", "text": "Pipeline gives every machine at least one layer.", "split": True}]},
                },
            ),
            (
                "mixed size and non-size errors",
                {
                    "body": None,
                    "launchStreamsOffered": True,
                    "refusal": "Pipeline needs more memory than these Macs can hold.",
                    "leaderRefusal": "",
                    "weightsRefusal": "",
                    "benchBlocking": "",
                    "plan": {
                        "issues": [
                            {"level": "error", "text": "Pipeline needs more memory than these Macs can hold.", "size": True},
                            {"level": "error", "text": "This file couldn't be read."},
                        ]
                    },
                },
            ),
        ]
        for name, payload in cases:
            with self.subTest(case=name):
                plan_reqs = []

                def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
                    if path == "/plan":
                        plan_reqs.append(dict(body or {}))
                        return 200, payload
                    return 200, {}

                self.patch(self.lpg, "call", fake_call)
                got, why = self.lpg.pipeline_launch("ergo-q2")
                self.assertIsNone(got, name)
                self.assertIsNotNone(why, name)
                self.assertEqual(len(plan_reqs), 1, name)

    def test_memory_refusal_text_matches_plain_english_rewrites(self):
        for msg in (
            "Pipeline needs more memory than these Macs can hold. Turn on SSD streaming to run it from disk.",
            "Pipeline needs more memory than these Macs can hold at 256K context. Lower context to 128K to fit.",
            "Pipeline with SSD streaming needs more memory than these Macs can hold.",
            "Pipeline with SSD streaming needs more memory than these Macs can hold at 256K context. Even with SSD streaming, lower context to 128K to fit.",
            "SSD streaming needs at least 120.5 GiB on Mac Studio. Mac Studio can hold 96.0 GiB.",
            "SSD streaming needs at least 120.5 GiB on this Mac. This Mac can hold 96.0 GiB.",
            "DeepSeek V4.1 needs 180.5 GiB on this Mac. This Mac can hold 171.0 GiB.",
            "DeepSeek V4.1 needs 120.5 GiB on MacBook Pro. MacBook Pro can hold 115.0 GiB.",
        ):
            self.assertTrue(self.lpg.memory_refusal_text(msg), msg)
        for msg in (
            "Pipeline couldn't fit this model across these Macs. Try a different set of Macs.",
            "Mac Studio is already running another model. Stop it first to use this Mac.",
            "This Jucee is answering as many requests as it can hold.",
            "Splits 45 layers into 3 stages (10 / 20 / 15), each stage sized to what its machine can hold.",
        ):
            self.assertFalse(self.lpg.memory_refusal_text(msg), msg)

    def test_drafter_check_streamed_pipeline_vs_strict_resident(self):
        no_draft = {"drafts": {"steps": 0, "accepted": 0}}
        with_draft = {"drafts": {"steps": 20, "accepted": 50}}

        res_fails = []
        run_capture(
            self.lpg.drafter_check,
            res_fails,
            "ergo resident pipeline",
            "ergo",
            "pipeline",
            no_draft,
            ["jucee-engine", "--layers", "0:43"],
        )
        self.assertEqual(len(res_fails), 1)
        self.assertIn("--dspark", res_fails[0])

        streamed_fails = []
        _, out = run_capture(
            self.lpg.drafter_check,
            streamed_fails,
            "ergo streamed pipeline",
            "ergo",
            "pipeline",
            no_draft,
            ["jucee-engine", "--layers", "0:62", "--ssd-streaming"],
            streamed=True,
        )
        self.assertEqual(streamed_fails, [], out)
        self.assertIn("SSD streaming", out)

        enabled_but_zero = []
        run_capture(
            self.lpg.drafter_check,
            enabled_but_zero,
            "ergo streamed with dspark",
            "ergo",
            "pipeline",
            no_draft,
            ["jucee-engine", "--layers", "0:62", "--ssd-streaming", "--dspark"],
            streamed=True,
        )
        self.assertEqual(len(enabled_but_zero), 1)

        unwanted = []
        run_capture(
            self.lpg.drafter_check,
            unwanted,
            "glm-dsa streamed pipeline",
            "glm-dsa",
            "pipeline",
            with_draft,
            ["jucee-engine", "--ssd-streaming"],
            streamed=True,
        )
        self.assertEqual(len(unwanted), 1)

    def test_followup_decode_floor_streamed_vs_strict_resident(self):
        self.assertEqual(self.lpg.followup_decode_floor(4.85), 5.0)
        self.assertEqual(self.lpg.followup_decode_floor(8.0), 5.0)
        self.assertEqual(self.lpg.followup_decode_floor(None), 15.0)

        self.assertAlmostEqual(self.lpg.followup_decode_floor(4.85, streamed=True), 2.425)
        self.assertEqual(self.lpg.followup_decode_floor(1.6, streamed=True), 1.0)
        self.assertEqual(self.lpg.followup_decode_floor(40.0, streamed=True), 15.0)
        self.assertEqual(self.lpg.followup_decode_floor(None, streamed=True), 1.0)

        ok_records = iter([
            (200, "answer A", "", {"prompt": {"raw": 12500, "cached": 0, "evaluated": 12500}, "decode": {"tps": 4.85}}),
            (200, "answer B", "", {"prompt": {"raw": 6200, "cached": 0, "evaluated": 6200}, "decode": {"tps": 4.80}}),
            (200, "answer A2", "", {"prompt": {"raw": 12600, "cached": 12570, "evaluated": 30}, "decode": {"tps": 4.60}}),
        ])
        fails_ok = []
        run_capture(self.lpg.followup, lambda msgs, n: next(ok_records), "code", "ergo streamed pipeline", fails_ok, streamed=True)
        self.assertEqual(fails_ok, [])

        stall_records = iter([
            (200, "answer A", "", {"prompt": {"raw": 12500, "cached": 0, "evaluated": 12500}, "decode": {"tps": 4.85}}),
            (200, "answer B", "", {"prompt": {"raw": 6200, "cached": 0, "evaluated": 6200}, "decode": {"tps": 4.80}}),
            (200, "answer A2", "", {"prompt": {"raw": 12600, "cached": 12570, "evaluated": 30}, "decode": {"tps": 1.20}}),
        ])
        fails_stall = []
        run_capture(self.lpg.followup, lambda msgs, n: next(stall_records), "code", "ergo streamed pipeline", fails_stall, streamed=True)
        self.assertEqual(len(fails_stall), 1)
        self.assertIn("1.2 t/s", fails_stall[0])

    def test_pipeline_check_streamed_enforces_prompt_cache_and_floor(self):
        self.patch(self.lpg, "pipeline_launch", lambda mid: (("lead", "0:62 | 63:output", True), None))
        self.patch(self.lpg, "log_text", lambda host: "")
        self.patch(self.lpg, "arch_of", lambda host, mid: "ergo")
        self.patch(self.lpg, "last_launch", lambda host: ["jucee-engine", "--layers", "0:62", "--ssd-streaming"])
        self.patch(self.lpg, "stop", lambda hosts, mid: None)
        self.patch(
            self.lpg,
            "chat",
            lambda lead, mid: (200, "summary", "", 12500, 12500, 10.0, {}, {"prompt": {"raw": 12500, "evaluated": 12500}, "drafts": {"steps": 0, "accepted": 0}}),
        )
        responses = iter([
            (200, {"choices": [{"message": {"content": "A"}}], "timings": {"prompt": {"raw": 12500, "cached": 0, "evaluated": 12500}, "decode": {"tps": 4.85}}}),
            (200, {"choices": [{"message": {"content": "B"}}], "timings": {"prompt": {"raw": 6200, "cached": 0, "evaluated": 6200}, "decode": {"tps": 4.70}}}),
            (200, {"choices": [{"message": {"content": "A2"}}], "timings": {"prompt": {"raw": 12600, "cached": 12575, "evaluated": 25}, "decode": {"tps": 4.65}}}),
        ])
        self.patch(self.lpg, "call", lambda host, path, *a, **kw: next(responses))
        fails = []
        _, out = run_capture(self.lpg.pipeline_check, ["lead", "work"], "ergo-q2", {"pairOnly": True}, fails)
        self.assertEqual(fails, [], out)
        self.assertIn("streamed pipeline", out)

    def test_memory_guard_restores_on_normal_exit_and_preserves_engine_settings(self):
        engine_state = {"work": {"kvMemCache": "4GB", "ttl": "1800", "memoryGuardAggressive": ""}}
        posts = []
        peer_polls = [0]

        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/engine":
                if body is None:
                    return 200, dict(engine_state[host])
                posts.append((host, dict(body)))
                engine_state[host] = dict(body)
                return 200, dict(engine_state[host])
            if path == "/peers" and host == "lead":
                peer_polls[0] += 1
                guard = "balanced" if peer_polls[0] == 1 else "aggressive"
                return 200, {"peers": [{"nodeId": "mbp-1", "probe": {"supervisor": {"host": {"memoryGuard": guard}}}}]}
            return 200, {}

        self.patch(self.lpg, "call", fake_call)
        fails = []
        with self.lpg.temporary_memory_guard(["work"], leader="lead", worker_nodes={"work": "mbp-1"}, failures=fails, label="ergo") as switched:
            self.assertEqual(switched, ["work"])
            self.assertEqual(engine_state["work"]["memoryGuardAggressive"], "true")
            self.assertEqual(engine_state["work"]["kvMemCache"], "4GB")
            self.assertEqual(engine_state["work"]["ttl"], "1800")
            self.assertEqual(peer_polls[0], 2)
        self.assertEqual(fails, [])
        self.assertEqual(engine_state["work"]["memoryGuardAggressive"], "")
        self.assertEqual(engine_state["work"]["kvMemCache"], "4GB")
        self.assertEqual(engine_state["work"]["ttl"], "1800")
        self.assertEqual(len(posts), 2)

    def test_memory_guard_restores_on_exception_keyboard_interrupt_and_sigterm(self):
        for exc_cls, orig in (
            (RuntimeError, "false"),
            (KeyboardInterrupt, ""),
            (SystemExit, "false"),
        ):
            with self.subTest(exc=exc_cls.__name__):
                engine_state = {"work": {"kvMemCache": "2GB", "memoryGuardAggressive": orig}}
                deferred_during_restore = []

                def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
                    if path == "/engine":
                        if body is None:
                            return 200, dict(engine_state[host])
                        if body.get("memoryGuardAggressive") == orig:
                            deferred_during_restore.append(self.lpg.STOP_REQUEST["deferred"])
                        engine_state[host] = dict(body)
                        return 200, dict(engine_state[host])
                    return 200, {}

                self.patch(self.lpg, "call", fake_call)
                self.lpg.STOP_REQUEST["deferred"] = False
                self.lpg.STOP_REQUEST["seen"] = False
                fails = []
                with self.assertRaises(exc_cls):
                    with self.lpg.temporary_memory_guard(["work"], failures=fails, label="ergo"):
                        self.assertEqual(engine_state["work"]["memoryGuardAggressive"], "true")
                        raise exc_cls("boom")
                self.assertEqual(engine_state["work"]["memoryGuardAggressive"], orig)
                self.assertEqual(engine_state["work"]["kvMemCache"], "2GB")
                self.assertEqual(deferred_during_restore, [True])
                self.assertFalse(self.lpg.STOP_REQUEST["deferred"])
                self.assertEqual(fails, [])

    def test_pair_only_tensor_fallback_steps_ctx_in_launch_body_only_and_restores_guard(self):
        engine_state = {"work": {"kvMemCache": "", "memoryGuardAggressive": ""}}
        model_entry = {
            "id": "ergo-q2",
            "model": "/models/ergo-q2.gguf",
            "ctx": 131072,
            "dspark": True,
            "specPrefill": False,
            "extraEnv": "",
            "gguf": {"arch": "ergo"},
        }
        launch_bodies = []
        model_writes = []
        guard_during_pipeline = []

        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/models":
                if body is None:
                    return 200, {"models": [dict(model_entry)]}
                model_writes.append((host, dict(body)))
                model_entry.update(body)
                return 200, {"ok": True}
            if path == "/peers":
                return 200, {
                    "peers": [
                        {"nodeId": "stu", "name": "Studio", "self": True},
                        {
                            "nodeId": "mbp",
                            "name": "MBP",
                            "self": False,
                            "port": 8000,
                            "route": {"addr": "work"},
                            "probe": {
                                "supervisor": {
                                    "host": {
                                        "memoryGuard": "aggressive" if engine_state["work"]["memoryGuardAggressive"] == "true" else "balanced"
                                    }
                                }
                            },
                        },
                    ]
                }
            if path == "/engine":
                if body is None:
                    return 200, dict(engine_state[host])
                engine_state[host] = dict(body)
                return 200, dict(engine_state[host])
            if path == "/instance" and method != "DELETE" and body is not None:
                launch_bodies.append((dict(body), engine_state["work"]["memoryGuardAggressive"]))
                if engine_state["work"]["memoryGuardAggressive"] != "true":
                    return 409, {"error": {"code": "launch_refused", "message": "Tensor needs 112.4 GiB on MBP. MBP can hold 109.9 GiB."}}
                if str(body.get("ctx") or "") != "32768":
                    return 409, {"error": {"code": "launch_refused", "message": "Tensor needs 239.6 GiB on Mac Studio. Mac Studio can hold 236.9 GiB."}}
                return 202, {"ok": True}
            if path == "/instance":
                return 200, {"state": "ready", "modelId": "ergo-q2", "lastLaunch": ["jucee-engine", "--dspark"]}
            if path == "/logs":
                return 200, {"text": ""}
            return 200, {}

        self.patch(self.lpg, "call", fake_call)
        self.patch(self.lpg, "chat", lambda leader, mid: (200, "answer", "", 12500, 12500, 5.0, {}, {"prompt": {"raw": 12500, "evaluated": 12500}, "drafts": {"steps": 10, "accepted": 35}}))
        self.patch(self.lpg, "gate_waits_check", lambda *a: None)
        self.patch(self.lpg, "followup", lambda *a, **kw: None)
        self.patch(self.lpg, "stop", lambda hosts, mid: None)
        self.patch(self.lpg, "pipeline_check", lambda hosts, mid, ref, fails: guard_during_pipeline.append(engine_state["work"]["memoryGuardAggressive"]))
        self.patch(self.lpg, "coprefill_check", lambda *a: None)

        failures = []
        _, out = run_capture(self.lpg.model, "check", "lead", ["lead", "work"], "ergo-q2", {"ergo-q2": {"pairOnly": True}}, "/tmp/unused", failures)
        self.assertEqual(failures, [], out)
        self.assertEqual(len(launch_bodies), 3)
        self.assertNotIn("ctx", launch_bodies[0][0])
        self.assertEqual(launch_bodies[0][1], "")
        self.assertNotIn("ctx", launch_bodies[1][0])
        self.assertEqual(launch_bodies[1][1], "true")
        self.assertEqual(self.lpg.PAIR_TENSOR_FALLBACK_CTX, 32768)
        self.assertEqual(launch_bodies[2][0].get("ctx"), "32768")
        self.assertIn("launch ctx=32768", out)
        self.assertEqual(launch_bodies[2][1], "true")
        self.assertEqual(model_entry["ctx"], 131072)
        self.assertTrue(all(w[1].get("ctx") == 131072 for w in model_writes))
        self.assertEqual(guard_during_pipeline, [""])
        self.assertEqual(engine_state["work"]["memoryGuardAggressive"], "")

    def test_pair_only_tensor_does_not_mask_non_memory_refusal(self):
        engine_posts = []
        launch_calls = []

        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/models":
                if body is None:
                    return 200, {"models": [{"id": "ergo-q2", "model": "/m/e.gguf", "ctx": 131072, "gguf": {"arch": "ergo"}}]}
                return 200, {"ok": True}
            if path == "/peers":
                return 200, {"peers": [{"nodeId": "mbp", "self": False, "port": 8000, "route": {"addr": "work"}}]}
            if path == "/engine":
                if body is not None:
                    engine_posts.append(body)
                return 200, {"memoryGuardAggressive": ""}
            if path == "/instance" and body is not None:
                launch_calls.append(dict(body))
                return 409, {"error": {"code": "launch_refused", "message": "The machines are held by job-9 until its job ends."}}
            if path == "/logs":
                return 200, {"text": ""}
            return 200, {}

        self.patch(self.lpg, "call", fake_call)
        self.patch(self.lpg, "stop", lambda hosts, mid: None)
        failures = []
        run_capture(self.lpg.model, "check", "lead", ["lead", "work"], "ergo-q2", {"ergo-q2": {"pairOnly": True}}, "/tmp/unused", failures)
        self.assertEqual(len(launch_calls), 1)
        self.assertEqual(engine_posts, [])
        self.assertEqual(len(failures), 1)

    def test_memory_guard_skips_when_already_aggressive_and_handles_write_failure(self):
        posts = []

        def already_aggr(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/engine":
                if body is not None:
                    posts.append(body)
                return 200, {"memoryGuardAggressive": "true"}
            return 200, {}

        self.patch(self.lpg, "call", already_aggr)
        with self.lpg.temporary_memory_guard(["work"]) as switched:
            self.assertEqual(switched, [])
        self.assertEqual(posts, [])

        restore_posts = []

        def timeout_then_restore(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/engine":
                if body is None:
                    return 200, {"kvMemCache": "2GB", "memoryGuardAggressive": ""}
                if body.get("memoryGuardAggressive") == "true":
                    return 0, "timeout"
                restore_posts.append(dict(body))
                return 200, dict(body)
            return 200, {}

        self.patch(self.lpg, "call", timeout_then_restore)
        fails = []
        with self.lpg.temporary_memory_guard(["work"], failures=fails) as switched:
            self.assertEqual(switched, [])
        self.assertEqual(fails, [])
        self.assertEqual(len(restore_posts), 1)
        self.assertEqual(restore_posts[0]["memoryGuardAggressive"], "")
        self.assertEqual(restore_posts[0]["kvMemCache"], "2GB")

    def test_pair_only_tensor_restores_guard_on_refusal_and_chat_exception(self):
        for mode_case in ("refusal", "chat_exception", "keyboard_interrupt"):
            with self.subTest(case=mode_case):
                engine_state = {"work": {"kvMemCache": "3GB", "memoryGuardAggressive": "false"}}
                stopped = []

                def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
                    if path == "/models":
                        if body is None:
                            return 200, {"models": [{"id": "ergo-q2", "model": "/m/e.gguf", "ctx": 131072, "gguf": {"arch": "ergo"}}]}
                        return 200, {"ok": True}
                    if path == "/peers":
                        return 200, {"peers": [{"nodeId": "mbp", "self": False, "port": 8000, "route": {"addr": "work"}}]}
                    if path == "/engine":
                        if body is None:
                            return 200, dict(engine_state[host])
                        engine_state[host] = dict(body)
                        return 200, dict(engine_state[host])
                    if path == "/instance" and method != "DELETE" and body is not None:
                        if mode_case == "refusal" or str(body.get("ctx") or "") != "32768":
                            return 409, {"error": {"code": "launch_refused", "message": "Tensor needs 239.6 GiB on Mac Studio. Mac Studio can hold 236.9 GiB."}}
                        return 202, {"ok": True}
                    if path == "/instance":
                        return 200, {"state": "ready", "modelId": "ergo-q2"}
                    if path == "/logs":
                        return 200, {"text": ""}
                    return 200, {}

                def failing_chat(leader, mid):
                    if mode_case == "keyboard_interrupt":
                        raise KeyboardInterrupt("ctrl-c")
                    raise RuntimeError("chat failed")

                self.patch(self.lpg, "call", fake_call)
                self.patch(self.lpg, "chat", failing_chat)
                self.patch(self.lpg, "stop", lambda hosts, mid: stopped.append(mid))
                self.patch(self.lpg, "pipeline_check", lambda *a: None)
                self.patch(self.lpg, "coprefill_check", lambda *a: None)
                failures = []
                if mode_case == "refusal":
                    run_capture(self.lpg.model, "check", "lead", ["lead", "work"], "ergo-q2", {"ergo-q2": {"pairOnly": True}}, "/tmp/unused", failures)
                    self.assertEqual(len(failures), 1)
                elif mode_case == "chat_exception":
                    with self.assertRaises(RuntimeError):
                        run_capture(self.lpg.model, "check", "lead", ["lead", "work"], "ergo-q2", {"ergo-q2": {"pairOnly": True}}, "/tmp/unused", failures)
                else:
                    with self.assertRaises(KeyboardInterrupt):
                        run_capture(self.lpg.model, "check", "lead", ["lead", "work"], "ergo-q2", {"ergo-q2": {"pairOnly": True}}, "/tmp/unused", failures)
                self.assertEqual(engine_state["work"]["memoryGuardAggressive"], "false")
                self.assertEqual(engine_state["work"]["kvMemCache"], "3GB")
                self.assertTrue(stopped)

    def test_coprefill_best_fit_ctx_fallback_retries_once_and_launches_at_best_fit_ctx(self):
        self.assertEqual(self.lpg.COPREFILL_FALLBACK_CTX_CAP, 65536)
        cases = (
            (212992, 262144, 65536, "64K", "208K", True),
            (65536, 131072, 65536, "64K", "64K", False),
            (49152, 65536, 49152, "48K", "48K", False),
            (32768, 65536, 32768, "32K", "32K", False),
        )
        for best_ctx, saved_ctx, expected_ctx, expected_lbl, best_lbl, capped in cases:
            with self.subTest(best_ctx=best_ctx, expected_ctx=expected_ctx):
                plan_reqs = []
                launched = []
                retry_busy_once = [True]
                refusal_msg = "Co-Prefill needs the whole model on Mac Studio 1: 210 GiB. Mac Studio 1 can hold 208 GiB."
                refused_plan = {
                    "body": None,
                    "refusal": refusal_msg,
                    "leaderRefusal": "",
                    "weightsRefusal": "",
                    "benchBlocking": "",
                    "savedCtx": saved_ctx,
                    "requestedCtx": saved_ctx,
                    "savedCtxFits": False,
                    "bestFitCtx": best_ctx,
                    "plan": {
                        "mode": "helper",
                        "ok": False,
                        "fits": False,
                        "issues": [{"level": "error", "text": refusal_msg}],
                    },
                }
                retry_plan = {
                    "leader": "studio-node",
                    "refusal": "",
                    "leaderRefusal": "",
                    "weightsRefusal": "",
                    "benchBlocking": "",
                    "savedCtx": saved_ctx,
                    "requestedCtx": expected_ctx,
                    "savedCtxFits": False,
                    "bestFitCtx": best_ctx,
                    "body": {
                        "ssdStreaming": False,
                        "workers": [
                            {
                                "node": "mbp-node",
                                "host": "10.0.0.1",
                                "port": 8000,
                                "modelId": "muse-spark-iq2xxs",
                                "role": "helper",
                                "listen": "0.0.0.0 9920",
                                "layers": "0:15",
                            }
                        ],
                        "ctx": str(expected_ctx),
                    },
                    "plan": {"mode": "helper", "ok": True, "fits": True, "issues": []},
                }

                def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
                    if path == "/plan":
                        plan_reqs.append(dict(body or {}))
                        if "ctx" in (body or {}):
                            if retry_busy_once[0]:
                                retry_busy_once[0] = False
                                return 200, {"body": None, "refusal": "Mac Studio 1 is already serving another model."}
                            return 200, retry_plan
                        return 200, refused_plan
                    if path == "/peers":
                        return 200, {
                            "peers": [
                                {"nodeId": "studio-node", "name": "Mac Studio 1", "self": False, "port": 8000, "route": {"addr": "10.0.0.2"}},
                                {"nodeId": "mbp-node", "name": "MBP", "self": True, "port": 8000},
                            ]
                        }
                    if path == "/logs":
                        return 200, {"text": "line0\n"}
                    if path == "/cluster/launch":
                        launched.append(dict(body or {}))
                        return 202, {"ok": True}
                    if path == "/instance":
                        if host == "10.0.0.2":
                            return 200, {"state": "ready", "modelId": "muse-spark-iq2xxs"}
                        return 200, {"state": "ready", "engine": {"state": "seated"}}
                    return 200, {}

                self.patch(self.lpg, "call", fake_call)
                (got, why), out = run_capture(self.lpg.coprefill_launch, "muse-spark-iq2xxs")
                self.assertIsNone(why, out)
                self.assertEqual(got, ("10.0.0.2", "0:15", ["line0"]))
                self.assertEqual(len(plan_reqs), 3)
                self.assertEqual(plan_reqs[0], {"model": "muse-spark-iq2xxs", "placement": "helper", "mode": "helper"})
                self.assertEqual(plan_reqs[1], {"model": "muse-spark-iq2xxs", "placement": "helper", "mode": "helper", "ctx": expected_ctx})
                self.assertIs(type(plan_reqs[1]["ctx"]), int)
                self.assertEqual(plan_reqs[2], {"model": "muse-spark-iq2xxs", "placement": "helper", "mode": "helper", "ctx": expected_ctx})
                self.assertEqual(len(launched), 1)
                self.assertEqual(launched[0].get("ctx"), str(expected_ctx))
                self.assertEqual(launched[0].get("modelId"), "muse-spark-iq2xxs")
                self.assertIn(str(saved_ctx), out)
                self.assertIn(refusal_msg, out)
                self.assertIn(str(expected_ctx), out)
                self.assertIn(expected_lbl, out)
                if capped:
                    self.assertIn("capped", out)
                    self.assertIn(str(best_ctx), out)
                    self.assertIn(best_lbl, out)
                else:
                    self.assertNotIn("capped", out)

    def test_coprefill_low_headroom_caps_ctx_for_kv_checkpoint_cache(self):
        gib = 1024 ** 3
        tight_plan = {
            "leader": "studio-node",
            "refusal": "",
            "savedCtx": 262144,
            "requestedCtx": 262144,
            "body": {
                "ssdStreaming": False,
                "workers": [{"node": "mbp-node", "host": "10.0.0.1", "port": 8000, "layers": "0:15"}],
            },
            "plan": {
                "nodes": [{"id": "studio-node", "ceiling": int(236.75 * gib)}],
                "per": [{"id": "studio-node", "cost": int(235.90 * gib)}],
            },
        }
        got = self.lpg.coprefill_low_headroom_ctx(200, tight_plan)
        self.assertIsNotNone(got)
        self.assertEqual(got[0], 65536)
        self.assertEqual(got[1], 262144)
        self.assertLess(got[2], self.lpg.COPREFILL_MIN_CHECKPOINT_HEADROOM_BYTES)

        roomy_plan = {
            **tight_plan,
            "plan": {
                "nodes": [{"id": "studio-node", "ceiling": int(236.75 * gib)}],
                "per": [{"id": "studio-node", "cost": int(220.0 * gib)}],
            },
        }
        self.assertIsNone(self.lpg.coprefill_low_headroom_ctx(200, roomy_plan))

        plan_reqs = []
        launched = []
        retry_plan = {
            **roomy_plan,
            "requestedCtx": 65536,
            "body": {**tight_plan["body"], "ctx": "65536"},
        }

        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/plan":
                plan_reqs.append(dict(body or {}))
                return 200, (retry_plan if "ctx" in (body or {}) else tight_plan)
            if path == "/peers":
                return 200, {
                    "peers": [
                        {"nodeId": "studio-node", "name": "Mac Studio 1", "self": False, "port": 8000, "route": {"addr": "10.0.0.2"}},
                        {"nodeId": "mbp-node", "name": "MBP", "self": True, "port": 8000},
                    ]
                }
            if path == "/logs":
                return 200, {"text": "line0\n"}
            if path == "/cluster/launch":
                launched.append(dict(body or {}))
                return 202, {"ok": True}
            if path == "/instance":
                if host == "10.0.0.2":
                    return 200, {"state": "ready", "modelId": "muse-spark-iq2xxs"}
                return 200, {"state": "ready", "engine": {"state": "seated"}}
            return 200, {}

        self.patch(self.lpg, "call", fake_call)
        (res, why), out = run_capture(self.lpg.coprefill_launch, "muse-spark-iq2xxs")
        self.assertIsNone(why, out)
        self.assertEqual(res, ("10.0.0.2", "0:15", ["line0"]))
        self.assertEqual(plan_reqs[1], {"model": "muse-spark-iq2xxs", "placement": "helper", "mode": "helper", "ctx": 65536})
        self.assertEqual(launched[0].get("ctx"), "65536")
        self.assertIn("KV checkpoint cache", out)

    def test_coprefill_best_fit_ctx_fallback_fails_strictly_on_excluded_cases(self):
        mem_msg = "Co-Prefill needs the whole model on Mac Studio 1: 210 GiB. Mac Studio 1 can hold 208 GiB."
        base = {
            "body": None,
            "refusal": mem_msg,
            "leaderRefusal": "",
            "weightsRefusal": "",
            "benchBlocking": "",
            "savedCtx": 262144,
            "requestedCtx": 262144,
            "savedCtxFits": False,
            "bestFitCtx": 212992,
            "plan": {"mode": "helper", "ok": False, "fits": False, "issues": [{"level": "error", "text": mem_msg}]},
        }
        cases = [
            ("http_500", 500, dict(base)),
            ("best_fit_missing", 200, {k: v for k, v in base.items() if k != "bestFitCtx"}),
            ("best_fit_none", 200, {**base, "bestFitCtx": None}),
            ("best_fit_zero", 200, {**base, "bestFitCtx": 0}),
            ("best_fit_bool", 200, {**base, "bestFitCtx": True}),
            ("best_fit_below_32k", 200, {**base, "bestFitCtx": 32767}),
            ("best_fit_16k", 200, {**base, "bestFitCtx": 16384}),
            ("best_fit_eq_saved", 200, {**base, "savedCtx": 262144, "requestedCtx": 262144, "bestFitCtx": 262144}),
            ("best_fit_gt_saved", 200, {**base, "savedCtx": 131072, "requestedCtx": 131072, "bestFitCtx": 212992}),
            ("saved_ctx_fits_true", 200, {**base, "savedCtxFits": True}),
            ("saved_ctx_missing", 200, {k: v for k, v in base.items() if k not in ("savedCtx", "requestedCtx")}),
            (
                "non_memory_refusal_text",
                200,
                {
                    **base,
                    "refusal": "Co-Prefill needs exactly two machines. This plan has 1.",
                    "plan": {"mode": "helper", "ok": False, "fits": False, "issues": [{"level": "error", "text": "Co-Prefill needs exactly two machines. This plan has 1."}]},
                },
            ),
            ("weights_refusal", 200, {**base, "weightsRefusal": "muse.gguf is not on this machine."}),
            ("leader_refusal", 200, {**base, "leaderRefusal": "No leader selected."}),
            ("bench_blocking", 200, {**base, "benchBlocking": "Benchmark in progress."}),
            (
                "mixed_memory_and_non_memory_issue",
                200,
                {
                    **base,
                    "plan": {
                        "mode": "helper",
                        "ok": False,
                        "fits": False,
                        "issues": [
                            {"level": "error", "text": mem_msg},
                            {"level": "error", "text": "Not enough disk space for weights."},
                        ],
                    },
                },
            ),
        ]
        for name, status, payload in cases:
            with self.subTest(case=name):
                plan_reqs = []

                def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
                    if path == "/plan":
                        plan_reqs.append(dict(body or {}))
                        return status, payload
                    return 200, {}

                self.patch(self.lpg, "call", fake_call)
                got, why = self.lpg.coprefill_launch("muse-spark-iq2xxs")
                self.assertIsNone(got, name)
                self.assertIsNotNone(why, name)
                self.assertEqual(len(plan_reqs), 1, name)

    def test_coprefill_best_fit_ctx_fallback_fails_strictly_when_retry_still_refuses(self):
        mem_msg = "Co-Prefill needs the whole model on Mac Studio 1: 210 GiB. Mac Studio 1 can hold 208 GiB."
        initial_refusal = {
            "body": None,
            "refusal": mem_msg,
            "leaderRefusal": "",
            "weightsRefusal": "",
            "benchBlocking": "",
            "savedCtx": 262144,
            "requestedCtx": 262144,
            "savedCtxFits": False,
            "bestFitCtx": 212992,
            "plan": {"mode": "helper", "ok": False, "fits": False, "issues": [{"level": "error", "text": mem_msg}]},
        }
        retry_cases = [
            (
                "retry_no_body",
                200,
                {
                    "body": None,
                    "refusal": "Co-Prefill needs the whole model on Mac Studio 1: 210 GiB. Mac Studio 1 can hold 206 GiB.",
                    "savedCtx": 262144,
                    "requestedCtx": 65536,
                    "savedCtxFits": False,
                    "bestFitCtx": 49152,
                },
            ),
            (
                "retry_with_refusal_and_body",
                200,
                {
                    "leader": "studio-node",
                    "body": {"workers": [{"node": "mbp-node", "host": "10.0.0.1", "layers": "0:15"}], "ctx": "65536"},
                    "refusal": "Co-Prefill cannot run right now.",
                },
            ),
            ("retry_http_500", 500, {"body": None, "refusal": "internal server error"}),
        ]
        for name, retry_status, retry_payload in retry_cases:
            with self.subTest(case=name):
                plan_reqs = []

                def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
                    if path == "/plan":
                        plan_reqs.append(dict(body or {}))
                        if "ctx" in (body or {}):
                            return retry_status, retry_payload
                        return 200, initial_refusal
                    return 200, {}

                self.patch(self.lpg, "call", fake_call)
                (got, why), _ = run_capture(self.lpg.coprefill_launch, "muse-spark-iq2xxs")
                self.assertIsNone(got, name)
                self.assertIsNotNone(why, name)
                self.assertEqual(len(plan_reqs), 2, name)
                self.assertEqual(plan_reqs[1].get("ctx"), 65536, name)

    def test_coprefill_launch_scopes_members_on_three_mac_cluster(self):
        plan_reqs = []
        members = ["studio1-node", "mbp-node"]
        initial_refusal = {
            "leader": "studio1-node",
            "savedCtxFits": False,
            "refusal": "Co-Prefill needs the whole model on Mac Studio 1: 210 GiB. Mac Studio 1 can hold 208 GiB.",
            "savedCtx": 262144,
            "bestFitCtx": 65536,
            "body": None,
        }
        retry_ok = {
            "leader": "studio1-node",
            "refusal": "",
            "savedCtx": 262144,
            "requestedCtx": 65536,
            "body": {
                "ctx": "65536",
                "workers": [{"node": "mbp-node", "host": "10.0.0.1", "port": 8000, "layers": "0:9"}],
            },
        }

        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/plan":
                plan_reqs.append(dict(body or {}))
                if "ctx" in (body or {}):
                    return 200, retry_ok
                return 200, initial_refusal
            if path == "/peers":
                return 200, {
                    "peers": [
                        {"nodeId": "studio1-node", "route": {"addr": "10.0.0.2"}, "port": 8000},
                        {"nodeId": "mbp-node", "self": True, "port": 8000},
                        {"nodeId": "studio2-node", "route": {"addr": "10.0.0.3"}, "port": 8000},
                    ]
                }
            if path == "/logs":
                return 200, {"text": "line0\n"}
            if path == "/cluster/launch":
                return 202, {"ok": True}
            if path == "/instance":
                return 200, {"state": "ready", "modelId": "ds41f-q2", "engine": {"state": "seated"}}
            return 200, {}

        self.patch(self.lpg, "call", fake_call)
        (got, why), _ = run_capture(self.lpg.coprefill_launch, "ds41f-q2", members)
        self.assertIsNone(why)
        self.assertEqual(got, ("10.0.0.2", "0:9", ["line0"]))
        self.assertEqual(len(plan_reqs), 2)
        self.assertEqual(plan_reqs[0].get("members"), members)
        self.assertEqual(plan_reqs[1].get("members"), members)
        self.assertEqual(plan_reqs[1].get("ctx"), 65536)


class QualityGateAndJwArmsTests(PatchMixin, unittest.TestCase):
    def setUp(self):
        self.qg = load_module("quality_gate_under_test", SCRIPTS_DIR / "quality-gate.py")
        self.qs = load_module("quality_score_under_test", SCRIPTS_DIR / "quality_score.py")
        self.jw = load_module("jw_under_test", CLIENTS_DIR / "jw.py")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _make_ergo_repo(self):
        repo = Path(self.tmp.name) / "repo"
        (repo / "bench" / "data").mkdir(parents=True)
        (repo / "engine" / "models" / "ergo").mkdir(parents=True)
        git_run(repo, "init", "-q", "-b", "main")
        (repo / "bench" / "sets.tsv").write_text(
            "ergo-official\tErgo official\tscore\t2\tdata/score-ergo-official.jsonl\tergo\t100\n"
        )
        (repo / "bench" / "data" / "score-ergo-official.jsonl").write_text(
            json.dumps({"id": "c1", "prompt": "p1", "continuation": "k1"}) + "\n"
            + json.dumps({"id": "c2", "prompt": "p2", "continuation": "k2"}) + "\n"
        )
        (repo / "engine" / "models" / "ergo" / "ds4_ergo.c").write_text("int ergo_v = 1;\n")
        git_run(repo, "add", ".")
        git_run(repo, "commit", "-qm", "base")
        base = git_run(repo, "rev-parse", "main")
        git_run(repo, "checkout", "-qb", "candidate")
        (repo / "engine" / "models" / "ergo" / "ds4_ergo.c").write_text("int ergo_v = 2;\n")
        git_run(repo, "add", ".")
        git_run(repo, "commit", "-qm", "cand")
        cand = git_run(repo, "rev-parse", "HEAD")
        return repo, base, cand

    def _ergo_detail(self, bid, build, *, dspark_on=True):
        started = 1795255200 if dspark_on else 1795255300
        lead_argv = [
            "jucee-engine", "--model", "/models/Ergo-Q2.gguf", "--ctx", "131072",
            "--port", "62000", "--role", "coordinator", "--tensor-parallel",
            "--tp-workers", "2", "--tp-expert-shares", "174,82",
            "--listen", "0.0.0.0", "9911", "--transport", "auto",
        ]
        work_argv = [
            "ds4", "--model", "/models/Ergo-Q2.gguf", "--ctx", "131072",
            "--role", "worker", "--tensor-parallel", "--tp-workers", "2",
            "--tp-rank", "1", "--tp-expert-shares", "174,82",
            "--coordinator", "10.0.0.2", "9911", "--transport", "auto",
        ]
        lead_ran = {"batchedSessions": 1, "ssdStreaming": False}
        work_ran = {"batchedSessions": 1, "ssdStreaming": False}
        if dspark_on:
            lead_argv.extend(["--dspark", "--mtp-model", "/models/Ergo-DSpark-Q8.gguf", "--mtp-exact-sampling"])
            work_argv.append("--dspark")
            lead_ran.update({"drafter": "DSpark", "exactSampling": True})
            work_ran.update({"drafter": "DSpark"})
        entry = (
            "[ergo-q2]\n"
            "model = /models/Ergo-Q2.gguf\n"
            "ctx = 131072\n"
            "ssd_streaming = false\n"
            f"dspark = {'true' if dspark_on else 'false'}\n"
            "mtp_model = /models/Ergo-DSpark-Q8.gguf\n"
        )
        items = [
            {"id": "c1", "tokens": 2, "meanNll": 1.0, "lp": [-1.0, -1.0]},
            {"id": "c2", "tokens": 2, "meanNll": 1.0, "lp": [-1.0, -1.0]},
        ]
        return {
            "summary": {
                "id": bid,
                "startedAt": started,
                "finishedAt": started + 10,
                "status": "done",
                "error": None,
                "modelId": "ergo-q2",
                "blend": None,
                "strategy": "tensor",
                "decodeLeader": False,
                "ranOnNode": "studio-node",
                "promptScheme": "exact",
                "performance": [],
                "builds": [f"jucee-supervisor-{build[:9]}", f"jucee-supervisor-{build[:9]}"],
                "intelligence": [
                    {"set": "ergo-official", "label": "Ergo official", "kind": "score",
                     "asked": 2, "of": 2, "tokens": 4, "meanNll": 1.0, "standardError": 0.0}
                ],
            },
            "tests": {"performance": None, "intelligence": {"sets": {"ergo-official": 2}, "thinking": False}},
            "launch": {
                "modelId": "ergo-q2",
                "role": "coordinator",
                "coordinator": "",
                "listen": "0.0.0.0 9911",
                "tensorParallel": True,
                "transport": "auto",
                "tpWorkers": 2,
                "workers": [
                    {"host": "10.0.0.1", "port": 8000, "node": "mbp-node",
                     "modelId": "ergo-q2", "role": "worker", "tensorParallel": True, "transport": "auto"}
                ],
                "ctx": "131072",
                "batchedSessions": 1,
                "ssdStreaming": False,
                "tpShares": "174,82",
            },
            "plan": None,
            "entry": entry,
            "machines": [
                {
                    "nodeId": "studio-node",
                    "name": "Studio",
                    "host": "10.0.0.2",
                    "port": 8000,
                    "leads": True,
                    "node": {"nodeId": "studio-node"},
                    "tp": {"enabled": True, "failed": False},
                    "build": {"git": f"jucee-supervisor-{build[:9]}", "app": build[:9]},
                    "instance": {
                        "benchmark": bid,
                        "modelId": "ergo-q2",
                        "state": "ready",
                        "runId": "run-ergo",
                        "role": "coordinator",
                        "layers": None,
                        "tensorParallel": True,
                        "helper": False,
                        "decodeLeader": False,
                        "port": 62000,
                        "ctx": 131072,
                        "ranWith": lead_ran,
                        "launch": lead_argv,
                    },
                },
                {
                    "nodeId": "mbp-node",
                    "name": "MBP",
                    "host": "10.0.0.1",
                    "port": 8000,
                    "leads": False,
                    "node": {"nodeId": "mbp-node"},
                    "tp": {"enabled": True, "failed": False},
                    "build": {"git": f"jucee-supervisor-{build[:9]}", "app": build[:9]},
                    "instance": {
                        "benchmark": bid,
                        "modelId": "ergo-q2",
                        "state": "ready",
                        "runId": "run-ergo",
                        "role": "worker",
                        "layers": None,
                        "tensorParallel": True,
                        "helper": False,
                        "decodeLeader": False,
                        "ctx": 131072,
                        "ranWith": work_ran,
                        "launch": work_argv,
                    },
                },
            ],
            "items": {"ergo-official": items},
        }

    def test_quality_arms_emits_dspark_false_and_matches_anchor_with_empty_config_diff(self):
        repo, base, cand = self._make_ergo_repo()
        anchor_id = "20261208-041658-7fe6"
        anchor_detail = self._ergo_detail(anchor_id, base, dspark_on=True)
        cand_detail = self._ergo_detail("20261211-120000-abcd", cand, dspark_on=False)
        model = {
            "id": "ergo-q2",
            "model": "/models/Ergo-Q2.gguf",
            "ctx": 131072,
            "ssdStreaming": False,
            "dspark": True,
            "onDisk": True,
            "gguf": {"arch": "ergo", "contextLength": 131072},
        }
        store = Path(self.tmp.name) / "quality-gate.json"
        store.write_text(json.dumps({
            "version": 1,
            "models": {"ergo-q2": {"ergo-official": {"anchor": anchor_id, "records": [anchor_id]}}},
            "releases": {anchor_id: base},
            "pending": {},
        }))
        long_refs = Path(self.tmp.name) / "long-path-gate.json"
        long_refs.write_text(json.dumps({"ergo-q2": {"pairOnly": True}}))

        def fake_call(host, path, body=None, method="GET", timeout=30, tries=1):
            if path == "/peers":
                return 200, {
                    "thisNode": "studio-node",
                    "peers": [
                        {"nodeId": "studio-node", "name": "Studio", "self": True, "port": 8000},
                        {"nodeId": "mbp-node", "name": "MBP", "self": False, "port": 8000, "route": {"addr": "10.0.0.1"}},
                    ],
                }
            if path == "/models":
                return 200, {"models": [model]}
            if path == "/supervisor":
                return 200, {"apiHost": "10.0.0.2", "node": {"friendlyName": "Studio"}}
            if path == f"/bench/results/{anchor_id}":
                return 200, anchor_detail
            return 404, {}

        out_dir = Path(self.tmp.name) / "arms"
        _, out = run_capture(
            self.qg.write_arms,
            "candidate",
            out_dir,
            repo=repo,
            store=store,
            refs=(Path(self.tmp.name) / "speed-gate.json", long_refs),
            hosts={"studio": "10.0.0.2"},
            call=fake_call,
        )
        generated = json.loads((out_dir / "arms-quality.json").read_text())
        self.assertEqual(len(generated["arms"]), 1)
        arm = generated["arms"][0]
        self.assertEqual(arm.get("settings"), {"ergo-q2": {"dspark": False}}, out)
        self.assertEqual(arm.get("workerMemoryGuard"), "aggressive", out)
        body = json.loads((out_dir / arm["body"]).read_text())
        self.assertEqual(body["launch"]["ctx"], "65536")
        self.assertEqual(body["launch"]["tpShares"], "174,82")
        self.assertEqual(
            self.qg.check_arm_matches_anchor(anchor_detail, model, body, arm.get("settings")),
            [],
        )

        suite_base = self.qs.official_suite(repo, base, "ergo")
        suite_cand = self.qs.official_suite(repo, cand, "ergo")
        anchor_score = self.qs.read_score(anchor_detail, model, suite_base, "studio-node", allow_pair=True)
        cand_score = self.qs.read_score(cand_detail, model, suite_cand, "studio-node", allow_pair=True)
        self.assertEqual(self.qs.config_diff(anchor_score.config, cand_score.config), "")

    def test_jw_arms_worker_memory_guard_restores_on_normal_refusal_and_exception(self):
        self.patch(self.jw.time, "sleep", lambda _: None)
        body = {
            "modelId": "ergo-q2",
            "strategy": "tensor",
            "blend": None,
            "launch": {
                "modelId": "ergo-q2",
                "role": "coordinator",
                "coordinator": "",
                "listen": "0.0.0.0 9911",
                "tensorParallel": True,
                "transport": "auto",
                "tpWorkers": 2,
                "workers": [{"host": "mbp-host", "port": 8000, "node": "mbp-node", "modelId": "ergo-q2", "role": "worker", "tensorParallel": True, "transport": "auto"}],
                "ctx": "131072",
                "batchedSessions": 1,
                "ssdStreaming": False,
                "tpShares": "174,82",
            },
            "leader": {"nodeId": "studio-node", "name": "Studio", "host": "studio-host", "port": 8000},
            "machines": [
                {"nodeId": "studio-node", "name": "Studio", "host": "studio-host", "port": 8000},
                {"nodeId": "mbp-node", "name": "MBP", "host": "mbp-host", "port": 8000},
            ],
            "plan": None,
            "performance": None,
            "intelligence": {"sets": {"ergo-official": 2}, "thinking": False},
        }
        body_path = Path(self.tmp.name) / "ergo-q2-official.json"
        body_path.write_text(json.dumps(body))
        arms_path = Path(self.tmp.name) / "arms-quality.json"
        arms_path.write_text(json.dumps({
            "arms": [{
                "label": "ergo-q2-ergo-official",
                "body": "ergo-q2-official.json",
                "timeout": 36000,
                "settings": {"ergo-q2": {"dspark": False}},
                "workerMemoryGuard": "aggressive",
            }]
        }))
        loaded = self.jw.load_arms(str(arms_path))
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded[0]["workerMemoryGuard"], "aggressive")
        self.assertTrue(
            self.jw.arm_score_capture(
                loaded[0],
                body,
                set(),
                "a" * 40,
                {"git": "jucee-supervisor-" + "a" * 9, "app": "a" * 9},
                allow_pair=True,
                all_builds=[{"git": "jucee-supervisor-" + "a" * 9, "app": "a" * 9}] * 2,
            )
        )
        non_drafter_arm = dict(loaded[0], settings={"ergo-q2": {"warmWeights": False}})
        self.assertFalse(
            self.jw.arm_score_capture(
                non_drafter_arm,
                body,
                set(),
                "a" * 40,
                {"git": "jucee-supervisor-" + "a" * 9, "app": "a" * 9},
                allow_pair=True,
                all_builds=[{"git": "jucee-supervisor-" + "a" * 9, "app": "a" * 9}] * 2,
            )
        )

        for scenario in ("normal", "fit_refusal", "exception"):
            with self.subTest(scenario=scenario):
                engine_state = {"mbp-host": {"kvMemCache": "1GB", "memoryGuardAggressive": ""}}
                saw_aggressive_at_fit = []
                restored_settings = []

                def fake_call(host, path, payload=None, method=None, timeout=60, tries=1, headers=None):
                    if path == "/supervisor":
                        guard = "aggressive" if host == "studio-host" or engine_state["mbp-host"]["memoryGuardAggressive"] == "true" else "balanced"
                        return 200, {"nodeId": "studio-node" if host == "studio-host" else "mbp-node", "build": {"git": "jucee-supervisor-aaaaaaaaa", "app": "aaaaaaaaa"}, "host": {"memoryGuard": guard}}
                    if path == "/engine":
                        if payload is None:
                            return 200, dict(engine_state[host])
                        engine_state[host] = dict(payload)
                        return 200, dict(engine_state[host])
                    if path == "/peers":
                        guard = "aggressive" if engine_state["mbp-host"]["memoryGuardAggressive"] == "true" else "balanced"
                        return 200, {"peers": [{"nodeId": "mbp-node", "probe": {"supervisor": {"host": {"memoryGuard": guard}}}}]}
                    if path == "/bench" and payload is None:
                        return 200, {"active": False, "state": "done", "id": "b1", "error": None, "performance": []}
                    if path == "/bench" and payload is not None:
                        if scenario == "exception":
                            raise RuntimeError("bench crashed")
                        return 202, {"id": "b1"}
                    return 200, {}

                def fake_fit(lead, launch, **kw):
                    saw_aggressive_at_fit.append(engine_state["mbp-host"]["memoryGuardAggressive"])
                    return scenario != "fit_refusal"

                self.patch(self.jw, "call", fake_call)
                self.patch(self.jw, "machine_hosts", lambda: ["mbp-host", "studio-host"])
                self.patch(self.jw, "within_lane", lambda nodes, what: True)
                self.patch(self.jw, "write_arm_settings", lambda label, s: True)
                self.patch(self.jw, "check_launch_fit", fake_fit)
                self.patch(self.jw, "offsets_line", lambda *a: None)
                self.patch(self.jw, "page_line", lambda *a: None)
                self.patch(self.jw, "log_mark", lambda h: "0:0")
                self.patch(self.jw, "log_since", lambda h, m: ("", None))
                self.patch(self.jw, "cancel_running", lambda r: None)
                self.patch(self.jw, "cmd_settings_restore", lambda job: (restored_settings.append(job), True)[1])
                self.patch(self.jw.signal, "signal", lambda *a: None)

                arm = dict(loaded[0], _body=body)
                ok, out = run_capture(self.jw.run_arms, [arm], "job-1/arms")
                self.assertEqual(ok, scenario == "normal", out)
                self.assertEqual(saw_aggressive_at_fit, ["true"])
                self.assertEqual(engine_state["mbp-host"]["memoryGuardAggressive"], "")
                self.assertEqual(engine_state["mbp-host"]["kvMemCache"], "1GB")
                self.assertEqual(restored_settings, ["job-1/arms"])

    def test_jw_arms_worker_memory_guard_restores_on_keyboard_interrupt_and_sigterm(self):
        self.patch(self.jw.time, "sleep", lambda _: None)
        body = {
            "modelId": "ergo-q2",
            "strategy": "tensor",
            "blend": None,
            "launch": {"modelId": "ergo-q2", "ctx": "131072", "batchedSessions": 1, "tensorParallel": True},
            "leader": {"nodeId": "studio-node", "name": "Studio", "host": "studio-host", "port": 8000},
            "machines": [
                {"nodeId": "studio-node", "name": "Studio", "host": "studio-host", "port": 8000},
                {"nodeId": "mbp-node", "name": "MBP", "host": "mbp-host", "port": 8000},
            ],
            "plan": None,
            "performance": None,
            "intelligence": {"sets": {"ergo-official": 2}, "thinking": False},
        }
        arm = {
            "label": "ergo-q2-ergo-official",
            "settings": {"ergo-q2": {"dspark": False}},
            "workerMemoryGuard": "aggressive",
            "_body": body,
        }
        for exc_cls in (KeyboardInterrupt, SystemExit):
            with self.subTest(exc=exc_cls.__name__):
                engine_state = {"mbp-host": {"ttl": "1800", "memoryGuardAggressive": "false"}}
                restored_settings = []

                def fake_call(host, path, payload=None, method=None, timeout=60, tries=1, headers=None):
                    if path == "/supervisor":
                        return 200, {"nodeId": "studio-node" if host == "studio-host" else "mbp-node", "build": {"git": "jucee-supervisor-aaaaaaaaa", "app": "aaaaaaaaa"}, "host": {"memoryGuard": "aggressive"}}
                    if path == "/engine":
                        if payload is None:
                            return 200, dict(engine_state[host])
                        engine_state[host] = dict(payload)
                        return 200, dict(engine_state[host])
                    if path == "/peers":
                        return 200, {"peers": [{"nodeId": "mbp-node", "probe": {"supervisor": {"host": {"memoryGuard": "aggressive"}}}}]}
                    if path == "/bench" and payload is None:
                        return 200, {"active": False}
                    if path == "/bench" and payload is not None:
                        raise exc_cls("interrupted")
                    return 200, {}

                self.patch(self.jw, "call", fake_call)
                self.patch(self.jw, "machine_hosts", lambda: ["mbp-host", "studio-host"])
                self.patch(self.jw, "within_lane", lambda nodes, what: True)
                self.patch(self.jw, "write_arm_settings", lambda label, s: True)
                self.patch(self.jw, "check_launch_fit", lambda *a, **kw: True)
                self.patch(self.jw, "offsets_line", lambda *a: None)
                self.patch(self.jw, "page_line", lambda *a: None)
                self.patch(self.jw, "log_mark", lambda h: "0:0")
                self.patch(self.jw, "cancel_running", lambda r: None)
                self.patch(self.jw, "cmd_settings_restore", lambda job: (restored_settings.append(job), True)[1])
                self.patch(self.jw.signal, "signal", lambda *a: None)

                with self.assertRaises(exc_cls):
                    run_capture(self.jw.run_arms, [arm], "job-sig/arms")
                self.assertEqual(engine_state["mbp-host"]["memoryGuardAggressive"], "false")
                self.assertEqual(engine_state["mbp-host"]["ttl"], "1800")
                self.assertEqual(restored_settings, ["job-sig/arms"])


class SpeedGateMemoryGuardTests(PatchMixin, unittest.TestCase):
    def setUp(self):
        self.sg = load_module("speed_gate_under_test", SCRIPTS_DIR / "speed-gate.py")
        self.jw = load_module("jw_speed_under_test", CLIENTS_DIR / "jw.py")
        self.gr = self.sg.gate_reach
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.passes_path = Path(self.tmp.name) / "gate-passes.json"
        self.patch(self.gr, "PASSES", str(self.passes_path))
        self.patch(self.sg.time, "sleep", lambda _: None)
        self.patch(self.sg, "STOP_REQUEST", {"deferred": False, "seen": False})
        self.patch(self.sg, "quality_baselines", lambda host, models: True)
        self.patch(self.sg, "decode_texts", lambda a, b: ["p1"])
        self.patch(self.sg, "log_lines", lambda h, pat: [])
        self.patch(self.sg, "wait", lambda h, wanted, limit: "ready" if "ready" in wanted else "off")
        self.patch(self.sg, "stop_own", lambda h, m: None)
        self.patch(self.gr, "gpu_clamped_error", lambda c, h: None)

    def _make_git_repo(self):
        repo = Path(self.tmp.name) / "repo"
        (repo / "supervisor").mkdir(parents=True)
        git_run(repo, "init", "-q", "-b", "main")
        (repo / "supervisor" / "launch.c").write_text("int v = 1;\n")
        git_run(repo, "add", ".")
        git_run(repo, "commit", "-qm", "base")
        base = git_run(repo, "rev-parse", "main")
        git_run(repo, "checkout", "-qb", "candidate")
        (repo / "supervisor" / "launch.c").write_text("int v = 2;\n")
        git_run(repo, "add", ".")
        git_run(repo, "commit", "-qm", "cand")
        cand = git_run(repo, "rev-parse", "HEAD")
        return repo, base, cand

    def _muse_history(self):
        return [
            {"decodeTexts": 42.0, "prefill": 1200.0, "decodeLong": 38.0, "prefillLong": 1100.0, "at": "t1"},
            {"decodeTexts": 42.1, "prefill": 1205.0, "decodeLong": 38.2, "prefillLong": 1105.0, "at": "t2"},
            {"decodeTexts": 41.9, "prefill": 1195.0, "decodeLong": 37.9, "prefillLong": 1095.0, "at": "t3"},
            {"decodeTexts": 42.0, "prefill": 1200.0, "decodeLong": 38.1, "prefillLong": 1100.0, "at": "t4"},
        ]

    def _short_chat(self, host, mid, prompt, out, prompt_cache=False):
        return 200, {
            "prefill": {"tps": 1200.0},
            "prompt": {"raw": 12000, "evaluated": 12000},
            "decode": {"tps": 42.0, "stepMs": 22.0},
            "drafts": {"steps": 20, "accepted": 40},
        }

    def test_launch_sends_registered_settings_verbatim_without_batched_sessions(self):
        mid = "muse-spark-iq2xxs"
        model_entry = {
            "id": mid,
            "model": "/models/muse.gguf",
            "ctx": 262144,
            "batchedSession": 2,
            "dflash": True,
            "specPrefill": False,
            "ssdStreaming": False,
            "extraEnv": "",
            "gguf": {"arch": "muse-spark", "residentBytes": 210 * 1024 ** 3},
        }
        launch_bodies = []
        long_calls = []

        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/models":
                if body is None:
                    return 200, {"models": [dict(model_entry)]}
                model_entry.update(body)
                return 200, {"ok": True}
            if path == "/instance" and body is not None and method != "DELETE":
                launch_bodies.append(dict(body))
                return 202, {"ok": True}
            if path == "/instance":
                return 200, {"state": "ready", "modelId": mid}
            if path == "/supervisor":
                return 200, {"build": {"app": "abcdef123"}}
            return 200, {}

        self.patch(self.sg, "call", fake_call)
        self.patch(self.sg, "chat", self._short_chat)
        self.patch(
            self.sg,
            "measure_long",
            lambda h, m: (
                long_calls.append(m),
                ({"decodeLong": 38.0, "prefillLong": 1100.0, "decodeLongRuns": [38.0], "longPromptTokens": 116000}, None),
            )[1],
        )

        (got, err), out = run_capture(self.sg.measure, "studio", mid)
        self.assertIsNone(err, out)
        self.assertEqual(launch_bodies, [{"modelId": mid}])
        self.assertNotIn("batchedSessions", launch_bodies[0])
        self.assertNotIn("ctx", launch_bodies[0])
        self.assertNotIn("ssdStreaming", launch_bodies[0])
        self.assertEqual(long_calls, [mid])
        self.assertNotIn("ctxFallback", got)

    def test_largest_resident_first_ordering_within_each_tier(self):
        gib = 1024 ** 3
        entries = {
            "hy4": {"id": "hy4", "gguf": {"arch": "hy_v4_flash", "residentBytes": 80 * gib}},
            "qwen38-q4k": {"id": "qwen38-q4k", "gguf": {"arch": "qwen4exp", "residentBytes": 100 * gib}},
            "ds41f-q2": {"id": "ds41f-q2", "gguf": {"arch": "deepseek41", "residentBytes": 170 * gib}},
            "glm-5.3": {"id": "glm-5.3", "gguf": {"arch": "glm5-next", "residentBytes": 190 * gib}},
            "muse-spark-iq2xxs": {"id": "muse-spark-iq2xxs", "gguf": {"arch": "muse-spark", "residentBytes": 210 * gib}},
        }
        cli_order = ["glm-5.3", "qwen38-q4k", "ds41f-q2", "hy4", "muse-spark-iq2xxs"]
        expected_desc = ["muse-spark-iq2xxs", "glm-5.3", "ds41f-q2", "qwen38-q4k", "hy4"]

        ordered_shared, moved_shared = self.sg.order_models(cli_order, entries.get, ["supervisor/launch.c"])
        self.assertEqual(ordered_shared, expected_desc)
        self.assertEqual(moved_shared, [])

        ordered_tiered, moved_tiered = self.sg.order_models(
            cli_order,
            entries.get,
            ["engine/models/qwen4/a.c", "engine/models/dsv41/b.c"],
        )
        self.assertEqual(
            ordered_tiered,
            ["ds41f-q2", "qwen38-q4k", "muse-spark-iq2xxs", "glm-5.3", "hy4"],
        )
        self.assertEqual(moved_tiered, ["ds41f-q2", "qwen38-q4k"])

        store_path = Path(self.tmp.name) / "order-store.json"
        flag_path = Path(self.tmp.name) / "order-flag"
        hist = [{"decodeTexts": 50.0, "prefill": 500.0, "at": "t1"}]
        store_path.write_text(json.dumps({m: {"history": hist, "previous": hist[-1]} for m in entries}))

        run_order = []
        self.patch(self.sg, "state", lambda h: "off")
        self.patch(
            self.sg,
            "call",
            lambda h, p, body=None, method=None, timeout=60, headers=None: (
                (200, {"build": {"app": "abc123456"}, "host": {"memoryTotalBytes": 512 * gib}})
                if p == "/supervisor"
                else (200, {"models": list(entries.values())})
                if p == "/models" and body is None
                else (200, {})
            ),
        )
        self.patch(self.gr, "builds_of", lambda c, hs: {"Studio": "abc123456"})
        self.patch(self.gr, "passed_before", lambda *a: None)
        self.patch(self.gr, "change_of", lambda repo: (["supervisor/launch.c"], "branch"))
        self.patch(self.sg, "entry_state", lambda h, m: (False, ""))
        self.patch(self.sg, "put_back", lambda h, m, w: True)

        def fake_measure(host, mid, stream=False):
            run_order.append(mid)
            return {"decodeTexts": 50.0, "prefill": 500.0, "decodeRuns": [50.0], "prefillRuns": [500.0]}, None

        self.patch(self.sg, "measure", fake_measure)
        code, out = run_capture(
            self.sg.main,
            ["check", *cli_order, "--leader", "studio", "--file", str(store_path), "--flag", str(flag_path), "--settle", "0"],
        )
        self.assertEqual(code, 0, out)
        self.assertEqual(run_order, expected_desc)

        run_order.clear()
        code_default, out_default = run_capture(
            self.sg.main,
            ["check", "--leader", "studio", "--file", str(store_path), "--flag", str(flag_path), "--settle", "0"],
        )
        self.assertEqual(code_default, 0, out_default)
        self.assertEqual(run_order, expected_desc)

    def test_memory_guard_409_single_retry_discloses_and_keeps_speed_store_untouched(self):
        repo, _, cand = self._make_git_repo()
        self.patch(self.gr, "REPO", str(repo))
        mid = "muse-spark-iq2xxs"
        gib = 1024 ** 3
        wired_bytes = round(7.18 * gib)
        ceiling_bytes = round(235.66 * gib)
        need_bytes = round(235.90 * gib)
        expected_note = "256K refused by memory guard (wired 7.18 GiB, ceiling 235.66 GiB), measured at 240K"

        model_entry = {
            "id": mid,
            "model": "/models/muse.gguf",
            "ctx": 262144,
            "dflash": True,
            "specPrefill": False,
            "ssdStreaming": False,
            "extraEnv": "",
            "gguf": {"arch": "muse-spark", "residentBytes": 210 * gib},
        }
        hist = self._muse_history()
        initial_store = {
            mid: {
                "history": hist,
                "previous": hist[-1],
                "anchor": hist[0],
                "kvMemCache": "",
            }
        }
        store_path = Path(self.tmp.name) / "speed-gate.json"
        lp_store_path = Path(self.tmp.name) / "long-path-gate.json"
        flag_path = Path(self.tmp.name) / "LONG-GATE-FAILED"
        store_text_before = json.dumps(initial_store, indent=1)
        store_path.write_text(store_text_before)
        lp_store_path.write_text(json.dumps({mid: {"nll_alone": 0.4}}))

        launch_bodies = []
        long_calls = []

        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/supervisor":
                return 200, {"build": {"app": cand}, "host": {"memoryTotalBytes": 256 * gib}, "kvMemCache": ""}
            if path == "/peers":
                return 200, {"peers": [{"name": "Studio", "self": True}]}
            if path == "/models":
                if body is None:
                    return 200, {"models": [dict(model_entry)]}
                model_entry.update(body)
                return 200, {"ok": True}
            if path == "/instance" and body is not None and method != "DELETE":
                launch_bodies.append(dict(body))
                if len(launch_bodies) == 1:
                    return 409, {
                        "error": {"code": "launch_refused", "message": "Single needs 235.9 GiB at 256K context."},
                        "memoryGuard": True,
                        "requestedCtx": 262144,
                        "bestFitCtx": 245760,
                        "needBytes": need_bytes,
                        "ceilingBytes": ceiling_bytes,
                        "wiredBytes": wired_bytes,
                    }
                return 202, {"ok": True}
            if path == "/instance":
                if not launch_bodies:
                    return 200, {"state": "off"}
                return 200, {"state": "ready", "modelId": mid}
            return 200, {}

        self.patch(self.sg, "call", fake_call)
        self.patch(self.sg, "chat", self._short_chat)
        self.patch(
            self.sg,
            "measure_long",
            lambda h, m: (
                long_calls.append(m),
                ({"decodeLong": 38.0, "prefillLong": 1100.0, "decodeLongRuns": [38.0, 38.1, 37.9], "longPromptTokens": 116000}, None),
            )[1],
        )

        code, out = run_capture(
            self.sg.main,
            ["check", mid, "--leader", "studio", "--file", str(store_path), "--flag", str(flag_path), "--settle", "0"],
        )
        self.assertEqual(code, 0, out)
        self.assertEqual(
            launch_bodies,
            [
                {"modelId": mid},
                {"modelId": mid, "ctx": "245760"},
            ],
        )
        self.assertNotIn("batchedSessions", launch_bodies[0])
        self.assertNotIn("batchedSessions", launch_bodies[1])
        self.assertNotIn("ssdStreaming", launch_bodies[1])
        self.assertEqual(long_calls, [mid])
        self.assertIn(expected_note, out)
        self.assertEqual(store_path.read_text(), store_text_before)

        passes = json.loads(self.passes_path.read_text())
        rec = passes["speed check"][mid]
        self.assertEqual(rec["ctx"], 245760)
        self.assertEqual(rec["registeredCtx"], 262144)
        self.assertAlmostEqual(rec["wiredGib"], 7.18, places=2)
        self.assertAlmostEqual(rec["ceilingGib"], 235.66, places=2)
        self.assertEqual(rec["note"], expected_note)

        standing = self.gr.passed_before("speed check", "speed", mid, "muse-spark", {"Studio": cand})
        self.assertIsNotNone(standing)
        self.assertIn(expected_note, standing)

        launch_bodies.clear()
        code_skip, out_skip = run_capture(
            self.sg.main,
            ["check", mid, "--leader", "studio", "--file", str(store_path), "--flag", str(flag_path), "--settle", "0"],
        )
        self.assertEqual(code_skip, 0, out_skip)
        self.assertEqual(launch_bodies, [])
        self.assertIn(expected_note, out_skip)

        self.gr.record_pass("long-path check", mid, {"Studio": cand})
        self.patch(self.jw, "this_repo_root", lambda: str(repo))
        self.patch(self.jw, "SPEED_STORE", str(store_path))
        self.patch(self.jw, "LONG_PATH_STORE", str(lp_store_path))
        self.patch(self.jw, "gate_model_archs", lambda needed: {mid: "muse-spark"})

        ok, check_out = run_capture(self.jw.cmd_gate_check, "candidate")
        self.assertTrue(ok, check_out)
        self.assertIn(expected_note, check_out)

        self.gr.record_pass("speed check", mid, {"Studio": cand})
        clean_passes = json.loads(self.passes_path.read_text())
        clean_rec = clean_passes["speed check"][mid]
        for k in ("ctx", "registeredCtx", "wiredGib", "ceilingGib", "note"):
            self.assertNotIn(k, clean_rec)
        standing_clean = self.gr.passed_before("speed check", "speed", mid, "muse-spark", {"Studio": cand})
        self.assertIsNotNone(standing_clean)
        self.assertNotIn("refused by memory guard", standing_clean)
        ok_clean, check_out_clean = run_capture(self.jw.cmd_gate_check, "candidate")
        self.assertTrue(ok_clean, check_out_clean)
        self.assertNotIn("refused by memory guard", check_out_clean)

    def test_memory_guard_fallback_checks_effective_ctx_and_retries_at_most_once(self):
        self.assertEqual(self.gr.fmt_ctx(262144), "256K")
        self.assertEqual(self.gr.fmt_ctx(245760), "240K")
        self.assertEqual(self.gr.fmt_ctx(131072), "128K")
        self.assertEqual(self.gr.fmt_ctx(200000), "200,000")

        mid = "short-model"
        gib = 1024 ** 3
        model_entry = {
            "id": mid,
            "model": "/models/short.gguf",
            "ctx": 262144,
            "specPrefill": False,
            "extraEnv": "",
            "gguf": {"arch": "muse-spark", "residentBytes": 210 * gib},
        }
        launch_bodies = []
        long_calls = []

        def fake_call_short(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/models":
                if body is None:
                    return 200, {"models": [dict(model_entry)]}
                model_entry.update(body)
                return 200, {"ok": True}
            if path == "/instance" and body is not None and method != "DELETE":
                launch_bodies.append(dict(body))
                if len(launch_bodies) == 1:
                    return 409, {
                        "memoryGuard": True,
                        "requestedCtx": 262144,
                        "bestFitCtx": 65536,
                        "needBytes": round(235.90 * gib),
                        "ceilingBytes": round(235.66 * gib),
                        "wiredBytes": round(7.18 * gib),
                    }
                return 202, {"ok": True}
            if path == "/instance":
                return 200, {"state": "ready", "modelId": mid}
            if path == "/supervisor":
                return 200, {"build": {"app": "abcdef123"}}
            return 200, {}

        self.patch(self.sg, "call", fake_call_short)
        self.patch(self.sg, "chat", self._short_chat)
        self.patch(
            self.sg,
            "measure_long",
            lambda h, m: (long_calls.append(m), ({}, None))[1],
        )

        (got, err), out = run_capture(self.sg.measure, "studio", mid, require_long=False)
        self.assertIsNone(err, out)
        self.assertEqual(launch_bodies, [{"modelId": mid}, {"modelId": mid, "ctx": "65536"}])
        self.assertEqual(long_calls, [])
        self.assertIn("256K refused by memory guard (wired 7.18 GiB, ceiling 235.66 GiB), measured at 64K", out)

        twice_bodies = []

        def fake_call_always_409(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/models":
                return 200, {"models": [dict(model_entry)]} if body is None else (200, {"ok": True})
            if path == "/instance" and body is not None and method != "DELETE":
                twice_bodies.append(dict(body))
                return 409, {
                    "memoryGuard": True,
                    "requestedCtx": 262144,
                    "bestFitCtx": 245760 if len(twice_bodies) == 1 else 196608,
                    "needBytes": round(235.90 * gib),
                    "ceilingBytes": round(235.66 * gib),
                    "wiredBytes": round(7.18 * gib),
                }
            return 200, {}

        self.patch(self.sg, "call", fake_call_always_409)
        got2, err2 = self.sg.measure("studio", mid, require_long=True)
        self.assertIsNone(got2)
        self.assertIsNotNone(err2)
        self.assertEqual(twice_bodies, [{"modelId": mid}, {"modelId": mid, "ctx": "245760"}])

        record_launches = []

        def fake_call_record(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/supervisor":
                return 200, {"build": {"app": "abc123456"}, "host": {"memoryTotalBytes": 256 * gib}, "kvMemCache": ""}
            if path == "/models":
                return (200, {"models": [dict(model_entry)]}) if body is None else (200, {"ok": True})
            if path == "/instance" and body is not None and method != "DELETE":
                record_launches.append(dict(body))
                return 409, {
                    "memoryGuard": True,
                    "requestedCtx": 262144,
                    "bestFitCtx": 245760,
                    "needBytes": round(235.90 * gib),
                    "ceilingBytes": round(235.66 * gib),
                    "wiredBytes": round(7.18 * gib),
                }
            if path == "/instance":
                return 200, {"state": "off"}
            return 200, {}

        rec_store = Path(self.tmp.name) / "rec-store.json"
        rec_flag = Path(self.tmp.name) / "rec-flag"
        rec_store.write_text("{}")
        self.patch(self.sg, "call", fake_call_record)
        rec_code, rec_out = run_capture(
            self.sg.main,
            ["record", mid, "--leader", "studio", "--file", str(rec_store), "--flag", str(rec_flag), "--settle", "0"],
        )
        self.assertEqual(rec_code, 1, rec_out)
        self.assertEqual(record_launches, [{"modelId": mid}])

    def test_memory_guard_fallback_regression_fails_and_mixed_run_preserves_fallback_store(self):
        repo, _, cand = self._make_git_repo()
        self.patch(self.gr, "REPO", str(repo))
        gib = 1024 ** 3
        muse_id = "muse-spark-iq2xxs"
        glm_id = "glm-5.3"
        muse_entry = {
            "id": muse_id,
            "model": "/models/muse.gguf",
            "ctx": 262144,
            "specPrefill": False,
            "extraEnv": "",
            "gguf": {"arch": "muse-spark", "residentBytes": 210 * gib},
        }
        glm_entry = {
            "id": glm_id,
            "model": "/models/glm.gguf",
            "ctx": 131072,
            "specPrefill": False,
            "extraEnv": "",
            "gguf": {"arch": "glm5-next", "residentBytes": 190 * gib},
        }
        entries = {muse_id: muse_entry, glm_id: glm_entry}
        muse_hist = self._muse_history()
        glm_hist = self._muse_history()
        store_path = Path(self.tmp.name) / "mixed-store.json"
        flag_path = Path(self.tmp.name) / "mixed-flag"
        store_data = {
            muse_id: {"history": muse_hist, "previous": muse_hist[-1], "anchor": muse_hist[0], "kvMemCache": ""},
            glm_id: {"history": glm_hist, "previous": glm_hist[-1], "anchor": glm_hist[0], "kvMemCache": ""},
        }
        store_path.write_text(json.dumps(store_data, indent=1))

        slow_mode = {"slow": True}
        active = {"mid": None}
        muse_attempts = {"n": 0}

        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/supervisor":
                return 200, {"build": {"app": cand}, "host": {"memoryTotalBytes": 256 * gib}, "kvMemCache": ""}
            if path == "/peers":
                return 200, {"peers": [{"name": "Studio", "self": True}]}
            if path == "/models":
                if body is None:
                    return 200, {"models": [dict(e) for e in entries.values()]}
                entries[body["id"]].update(body)
                return 200, {"ok": True}
            if path == "/instance" and body is not None and method != "DELETE":
                mid = body["modelId"]
                if mid == muse_id and "ctx" not in body:
                    muse_attempts["n"] += 1
                    return 409, {
                        "memoryGuard": True,
                        "requestedCtx": 262144,
                        "bestFitCtx": 245760,
                        "needBytes": round(235.90 * gib),
                        "ceilingBytes": round(235.66 * gib),
                        "wiredBytes": round(7.18 * gib),
                    }
                active["mid"] = mid
                return 202, {"ok": True}
            if path == "/instance":
                if active["mid"]:
                    return 200, {"state": "ready", "modelId": active["mid"]}
                return 200, {"state": "off"}
            return 200, {}

        def fake_stop(host, mid):
            if active["mid"] == mid:
                active["mid"] = None

        def fake_chat(host, mid, prompt, out, prompt_cache=False):
            tps = 20.0 if (mid == muse_id and slow_mode["slow"]) else 42.0
            return 200, {
                "prefill": {"tps": 1200.0},
                "prompt": {"raw": 12000, "evaluated": 12000},
                "decode": {"tps": tps, "stepMs": 22.0},
                "drafts": {"steps": 20, "accepted": 40},
            }

        self.patch(self.sg, "call", fake_call)
        self.patch(self.sg, "stop_own", fake_stop)
        self.patch(self.sg, "chat", fake_chat)
        self.patch(
            self.sg,
            "measure_long",
            lambda h, m: ({"decodeLong": 38.0, "prefillLong": 1100.0, "decodeLongRuns": [38.0], "longPromptTokens": 116000}, None),
        )

        code_fail, out_fail = run_capture(
            self.sg.main,
            ["check", muse_id, "--leader", "studio", "--file", str(store_path), "--flag", str(flag_path), "--settle", "0"],
        )
        self.assertEqual(code_fail, 1, out_fail)
        self.assertIn("256K refused by memory guard (wired 7.18 GiB, ceiling 235.66 GiB), measured at 240K", out_fail)
        self.assertFalse(self.passes_path.exists())
        self.assertEqual(json.loads(store_path.read_text())[muse_id], store_data[muse_id])

        slow_mode["slow"] = False
        code_ok, out_ok = run_capture(
            self.sg.main,
            ["check", glm_id, muse_id, "--leader", "studio", "--file", str(store_path), "--flag", str(flag_path), "--settle", "0"],
        )
        self.assertEqual(code_ok, 0, out_ok)
        after_store = json.loads(store_path.read_text())
        self.assertEqual(after_store[muse_id], store_data[muse_id])
        self.assertEqual(len(after_store[glm_id]["history"]), len(glm_hist) + 1)
        passes = json.loads(self.passes_path.read_text())["speed check"]
        self.assertEqual(passes[muse_id]["ctx"], 245760)
        self.assertIn("note", passes[muse_id])
        self.assertNotIn("ctx", passes[glm_id])
        self.assertNotIn("note", passes[glm_id])

    def test_memory_guard_excluded_cases_fail_immediately_with_zero_retries(self):
        mid = "muse-spark-iq2xxs"
        gib = 1024 ** 3
        model_entry = {
            "id": mid,
            "model": "/models/muse.gguf",
            "ctx": 262144,
            "specPrefill": False,
            "extraEnv": "",
            "gguf": {"arch": "muse-spark", "residentBytes": 210 * gib},
        }
        cases = [
            (
                "non_memory_409",
                409,
                {"error": {"code": "launch_refused", "message": "another model is busy"}},
            ),
            (
                "http_500",
                500,
                {
                    "memoryGuard": True,
                    "requestedCtx": 262144,
                    "bestFitCtx": 245760,
                    "needBytes": round(235.90 * gib),
                    "ceilingBytes": round(235.66 * gib),
                    "wiredBytes": round(7.18 * gib),
                },
            ),
            (
                "best_fit_null",
                409,
                {
                    "memoryGuard": True,
                    "requestedCtx": 262144,
                    "bestFitCtx": None,
                    "needBytes": round(250.0 * gib),
                    "ceilingBytes": round(235.66 * gib),
                    "wiredBytes": round(7.18 * gib),
                },
            ),
            (
                "best_fit_below_128k_with_long_baseline",
                409,
                {
                    "memoryGuard": True,
                    "requestedCtx": 262144,
                    "bestFitCtx": 65536,
                    "needBytes": round(240.0 * gib),
                    "ceilingBytes": round(235.66 * gib),
                    "wiredBytes": round(7.18 * gib),
                },
            ),
        ]
        for label, status, payload in cases:
            with self.subTest(case=label):
                launch_bodies = []

                def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
                    if path == "/models":
                        return (200, {"models": [dict(model_entry)]}) if body is None else (200, {"ok": True})
                    if path == "/instance" and body is not None and method != "DELETE":
                        launch_bodies.append(dict(body))
                        return status, payload
                    return 200, {}

                self.patch(self.sg, "call", fake_call)
                got, err = self.sg.measure("studio", mid, require_long=True)
                self.assertIsNone(got, label)
                self.assertIsNotNone(err, label)
                self.assertEqual(launch_bodies, [{"modelId": mid}], label)

        store_path = Path(self.tmp.name) / "excl-store.json"
        flag_path = Path(self.tmp.name) / "excl-flag"
        hist = self._muse_history()
        store_path.write_text(json.dumps({mid: {"history": hist, "previous": hist[-1], "kvMemCache": ""}}))
        main_launches = []

        def fake_call_main(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/supervisor":
                return 200, {"build": {"app": "abc123456"}, "host": {"memoryTotalBytes": 256 * gib}, "kvMemCache": ""}
            if path == "/models":
                return (200, {"models": [dict(model_entry)]}) if body is None else (200, {"ok": True})
            if path == "/instance" and body is not None and method != "DELETE":
                main_launches.append(dict(body))
                return 409, {
                    "memoryGuard": True,
                    "requestedCtx": 262144,
                    "bestFitCtx": 65536,
                    "needBytes": round(240.0 * gib),
                    "ceilingBytes": round(235.66 * gib),
                    "wiredBytes": round(7.18 * gib),
                }
            if path == "/instance":
                return 200, {"state": "off"}
            return 200, {}

        self.patch(self.sg, "call", fake_call_main)
        self.patch(self.gr, "builds_of", lambda c, hs: {"Studio": "abc123456"})
        self.patch(self.gr, "passed_before", lambda *a: None)
        code, out = run_capture(
            self.sg.main,
            ["check", mid, "--leader", "studio", "--file", str(store_path), "--flag", str(flag_path), "--settle", "0"],
        )
        self.assertEqual(code, 1, out)
        self.assertEqual(main_launches, [{"modelId": mid}])


class GateReachNonEngineTests(unittest.TestCase):
    def setUp(self):
        self.gr = load_module("gate_reach_non_engine_test", SCRIPTS_DIR / "gate_reach.py")

    def test_non_engine_ds4_and_catalog_files_reach_no_gpu_gates(self):
        non_engine = [
            "engine/download_model.sh",
            "engine/block_hashes.json",
            "engine/gguf-tools/muse_spark_mxfp4_convert.py",
            "engine/gguf-tools/generate_block_hashes.py",
            "engine/gguf-tools/tests/test_muse_spark_mxfp4_convert.py",
            "engine/gguf-tools/gguf_join_split.c",
            "engine/speed-bench/metal_decode_schedule_bench.m",
            "engine/probes/probe.c",
            "engine/scripts/helper.sh",
            "engine/dir-steering/notes.json",
            "engine/licenses/THIRD_PARTY",
            "engine/misc/tool.py",
            "engine/logo.svg",
            "engine/LICENSE",
            "engine/.gitignore",
            "engine/.gitattributes",
            "engine/models/muse/README.md",
            "supervisor/catalog_meta.c",
        ]
        for path in non_engine:
            for gate in ("long-path", "speed"):
                for family in (None, "muse", "dsv41", "ergo"):
                    self.assertFalse(self.gr.reaches(path, family, gate), (path, family, gate))
        self.assertTrue(self.gr.reaches_console_ui("supervisor/catalog_meta.c"))
        self.assertEqual(self.gr.direct_families(["engine/models/muse/README.md"]), set())
        self.assertEqual(
            self.gr.direct_families(["engine/models/muse/ds4_muse.c", "engine/models/ergo/README.md"]),
            {"muse"},
        )

    def test_shared_engine_and_quants_header_still_reach_gpu_gates(self):
        for gate in ("long-path", "speed"):
            self.assertTrue(self.gr.reaches("engine/gguf-tools/quants.h", "muse", gate))
            self.assertTrue(self.gr.reaches("engine/gguf-tools/quants.h", "ergo", gate))
            self.assertTrue(self.gr.reaches("engine/models/muse/ds4_muse.c", "muse", gate))
            self.assertFalse(self.gr.reaches("engine/models/muse/ds4_muse.c", "ergo", gate))
            self.assertTrue(self.gr.reaches("engine/ds4.c", "ergo", gate))
            self.assertTrue(self.gr.reaches("supervisor/settings.c", "ergo", gate))


class GatePreGpuStartStallDiagnosticTests(PatchMixin, unittest.TestCase):
    def setUp(self):
        self.gr = load_module("gate_reach_stall_under_test", SCRIPTS_DIR / "gate_reach.py")
        self.sg = load_module("speed_gate_stall_under_test", SCRIPTS_DIR / "speed-gate.py")
        self.lpg = load_module("long_path_gate_stall_under_test", SCRIPTS_DIR / "long-path-gate.py")
        self.patch(self.sg, "gate_reach", self.gr)
        self.patch(self.lpg, "gate_reach", self.gr)
        self.patch(self.sg.time, "sleep", lambda _: None)
        self.patch(self.sg, "STOP_REQUEST", {"deferred": False, "seen": False})
        self.patch(self.sg, "TRACE", [])
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_pre_gpu_start_stalls_parser_filters_threshold_and_prior_work(self):
        lines = [
            "14:28:01 jucee-supervisor: ds4: waited 1475.2 ms on 'unlabelled' (command batch): GPU +1400.0 .. +1475.0 ms from the wait's start; before it this process ran nothing",
            "14:28:15 jucee-supervisor: ds4: waited 6380.4 ms on 'unlabelled' (command batch): GPU +6300.0 .. +6380.2 ms from the wait's start; before it this process ran nothing",
            "14:28:20 jucee-supervisor: ds4: waited 340.0 ms on 'unlabelled' (command batch): GPU +250.0 .. +339.8 ms from the wait's start; before it this process ran nothing",
            "14:28:22 jucee-supervisor: ds4: waited 850.0 ms on 'unlabelled' (command batch): GPU +700.0 .. +849.9 ms from the wait's start; before it this process ran prefill +0.0 .. +699.5",
            "14:28:23 jucee-supervisor: ds4: waited 920.0 ms on 'unlabelled' (command batch): GPU +750.0 .. +919.5 ms from the wait's start; before it this process ran queue keep-warm +0.1 .. +0.2; prefill +10.0 .. +700.0",
            "14:28:25 jucee-supervisor: ds4: waited 410.0 ms on 'unlabelled' (command batch): GPU -12.0 .. +409.5 ms from the wait's start; before it this process ran nothing",
        ]
        stats = self.gr.pre_gpu_start_stalls(lines)
        self.assertEqual(stats["count"], 2)
        self.assertEqual(stats["keepwarm_count"], 0)
        self.assertAlmostEqual(stats["total_s"], 7.7, places=3)
        self.assertAlmostEqual(stats["max_ms"], 6300.0, places=1)
        note = self.gr.format_pre_gpu_start_stalls(stats, "studio")
        self.assertIn("OS VM/IOGPU pre-GPU-start stalls on studio: 2 waits >300 ms totaling 7.70s", note)
        self.assertIn("max 6300 ms", note)
        self.assertIn("before it this process ran nothing)", note)
        self.assertEqual(self.gr.format_pre_gpu_start_stalls({"count": 0, "total_s": 0.0, "max_ms": 0.0}, "studio"), "")

        kw_lines = list(lines) + [
            "08:45:22 jucee-supervisor: ds4: waited 2394.5 ms on 'unlabelled' (command batch): GPU +2040.0 .. +2394.4 ms from the wait's start; before it this process ran queue keep-warm +2034.8 .. +2034.8",
        ]
        kw_stats = self.gr.pre_gpu_start_stalls(kw_lines)
        self.assertEqual(kw_stats["count"], 3)
        self.assertEqual(kw_stats["keepwarm_count"], 1)
        self.assertAlmostEqual(kw_stats["total_s"], 9.74, places=3)
        kw_note = self.gr.format_pre_gpu_start_stalls(kw_stats, "studio")
        self.assertIn("3 waits >300 ms totaling 9.74s", kw_note)
        self.assertIn("before it this process ran nothing or queue keep-warm", kw_note)

    def test_speed_gate_failure_surfaces_new_pre_gpu_start_stalls_only(self):
        mid = "glm-5.3-flash-q4_k-attnq8"
        gib = 1 << 30
        store_path = Path(self.tmp.name) / "speed-gate.json"
        flag_path = Path(self.tmp.name) / "SPEED-GATE-FAILED"
        hist = [
            {"decodeTexts": 60.0, "prefill": 2050.0}
            for _ in range(5)
        ]
        store_path.write_text(json.dumps({mid: {"history": hist, "previous": hist[-1], "kvMemCache": ""}}))
        stale_line = (
            "13:00:00 jucee-supervisor: ds4: waited 4000.0 ms on 'unlabelled' (command batch): "
            "GPU +3900.0 .. +3999.0 ms from the wait's start; before it this process ran nothing"
        )
        new_lines = [
            "14:28:01 jucee-supervisor: ds4: waited 1475.2 ms on 'unlabelled' (command batch): GPU +1400.0 .. +1475.0 ms from the wait's start; before it this process ran nothing",
            "14:28:15 jucee-supervisor: ds4: waited 6380.4 ms on 'unlabelled' (command batch): GPU +6300.0 .. +6380.2 ms from the wait's start; before it this process ran nothing",
        ]

        for with_stalls in (True, False):
            with self.subTest(with_stalls=with_stalls):
                if flag_path.exists():
                    flag_path.unlink()
                log_state = {"lines": [stale_line]}
                served = {"on": False}

                def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
                    if path == "/supervisor":
                        return 200, {"build": {"app": "abc123456"}, "host": {"memoryTotalBytes": 256 * gib}, "kvMemCache": ""}
                    if path == "/models":
                        return (200, {"models": [{"id": mid, "ctx": 32768}]}) if body is None else (200, {"ok": True})
                    if path == "/logs":
                        return 200, {"text": "\n".join(log_state["lines"])}
                    if path == "/instance" and method == "DELETE":
                        served["on"] = False
                        return 200, {"ok": True}
                    if path == "/instance" and body is not None:
                        served["on"] = True
                        return 202, {"ok": True}
                    if path == "/instance":
                        return 200, {"state": "ready" if served["on"] else "off", "modelId": mid if served["on"] else None}
                    if path == "/v1/chat/completions":
                        if with_stalls and len(log_state["lines"]) == 1:
                            log_state["lines"].extend(new_lines)
                        return 200, {
                            "timings": {
                                "prompt": {"raw": 1000, "evaluated": 1000},
                                "prefill": {"tps": 1400.0},
                                "decode": {"tps": 60.0},
                            }
                        }
                    return 200, {}

                self.patch(self.sg, "call", fake_call)
                self.patch(self.sg, "quality_baselines", lambda h, ms: True)
                self.patch(self.gr, "builds_of", lambda c, hs: {"Studio": "abc123456"})
                self.patch(self.gr, "passed_before", lambda *a: None)
                code, out = run_capture(
                    self.sg.main,
                    ["check", mid, "--leader", "studio", "--file", str(store_path), "--flag", str(flag_path), "--settle", "0"],
                )
                self.assertEqual(code, 1, out)
                flag_text = flag_path.read_text()
                if with_stalls:
                    self.assertIn("OS VM/IOGPU pre-GPU-start stalls on studio: 2 waits >300 ms totaling 7.70s", out)
                    self.assertIn("OS VM/IOGPU pre-GPU-start stalls on studio: 2 waits >300 ms totaling 7.70s", flag_text)
                    self.assertNotIn("11.60s", out)
                else:
                    self.assertNotIn("OS VM/IOGPU pre-GPU-start stalls", out)
                    self.assertNotIn("OS VM/IOGPU pre-GPU-start stalls", flag_text)

    def test_long_path_gate_surfaces_pre_gpu_start_stalls_on_failure(self):
        stall_logs = {
            "studio": [
                "14:28:01 ds4: waited 5875.0 ms on 'unlabelled' (command batch): GPU +5800.0 .. +5874.8 ms from the wait's start; before it this process ran nothing",
                "14:28:15 ds4: waited 2100.0 ms on 'unlabelled' (command batch): GPU +2020.0 .. +2099.5 ms from the wait's start; before it this process ran nothing",
            ]
        }
        failures = []
        self.lpg.pair_logs_check(failures, "glm53 on the pair", stall_logs)
        self.assertEqual(len(failures), 1)
        self.assertIn("GPU stalled 5875.0 ms", failures[0])
        self.assertIn("OS VM/IOGPU pre-GPU-start stalls: 2 waits >300 ms totaling 7.82s", failures[0])

        failures2 = ["glm53 as pipeline: follow-up decoded at 3.0 t/s"]
        self.lpg.annotate_pre_gpu_stalls(failures2, 0, stall_logs)
        self.assertIn("OS VM/IOGPU pre-GPU-start stalls on studio: 2 waits >300 ms totaling 7.82s", failures2[0])

        passing = []
        self.lpg.annotate_pre_gpu_stalls(passing, 0, stall_logs)
        self.assertEqual(passing, [])

        spec_logs = {"studio": ["stale line"]}
        spec_fail_lines = list(stall_logs["studio"])

        def fake_spec_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/models":
                return 200, {"models": [{"id": "glm-5.3", "ctx": 131072, "gguf": {"arch": "glm5-next"}}]}
            if path == "/logs":
                return 200, {"text": "\n".join(spec_logs.get(host, []))}
            return 200, {}

        def fake_chat(host, mid):
            spec_logs["studio"].extend(spec_fail_lines)
            return 200, "answer", "", 10000, 9500, 12.0, {}, {"prompt": {"raw": 10000, "evaluated": 9500}}

        self.patch(self.lpg, "call", fake_spec_call)
        self.patch(self.lpg, "settings", lambda *a, **kw: None)
        self.patch(self.lpg, "launch", lambda *a, **kw: True)
        self.patch(self.lpg, "stop", lambda *a, **kw: None)
        self.patch(self.lpg, "pipeline_check", lambda *a, **kw: None)
        self.patch(self.lpg, "coprefill_check", lambda *a, **kw: None)
        self.patch(self.lpg, "spec_draft", lambda h: "/m/qwen35-draft.gguf")
        self.patch(self.lpg, "drafter_check", lambda *a, **kw: None)
        self.patch(self.lpg, "gate_waits_check", lambda *a, **kw: None)
        self.patch(self.lpg, "score", lambda *a, **kw: (200, {"mean_nll": 1.0, "tokens": 10}, {}))
        self.patch(self.lpg, "followup", lambda *a, **kw: None)
        self.patch(self.lpg, "pair_logs_check", lambda *a, **kw: None)
        chat_calls = {"n": 0}

        def fake_chat_seq(host, mid):
            chat_calls["n"] += 1
            if chat_calls["n"] == 1:
                return 200, "ok", "", 10000, 10000, 5.0, {}, {"prompt": {"raw": 10000, "evaluated": 10000}}
            return fake_chat(host, mid)

        self.patch(self.lpg, "chat", fake_chat_seq)
        spec_failures = []
        refs = {"glm-5.3": {"continuation": "ok", "nll_alone": 1.0, "nll_anchor": 1.0, "spec_prefill": False}}
        self.lpg.model("check", "studio", ["studio"], "glm-5.3", refs, "/dev/null", spec_failures)
        self.assertEqual(len(spec_failures), 1, spec_failures)
        self.assertIn("did not compress the prompt", spec_failures[0])
        self.assertIn("OS VM/IOGPU pre-GPU-start stalls on studio: 2 waits >300 ms totaling 7.82s", spec_failures[0])


class TestRooflineReporting(unittest.TestCase):
    def setUp(self):
        self.gr = load_module("gate_reach_roofline_under_test", SCRIPTS_DIR / "gate_reach.py")
        self.lpg = load_module("long_path_gate_roofline_under_test", SCRIPTS_DIR / "long-path-gate.py")
        self.sg = load_module("speed_gate_roofline_under_test", SCRIPTS_DIR / "speed-gate.py")
        self._patches = []

    def tearDown(self):
        for obj, name, orig in reversed(self._patches):
            setattr(obj, name, orig)

    def patch(self, obj, name, val):
        self._patches.append((obj, name, getattr(obj, name)))
        setattr(obj, name, val)

    def test_chip_peak_bw_and_ambiguous_omission(self):
        self.assertEqual(self.gr.chip_peak_bw_gbs("Apple M5 Ultra"), 1228.8)
        self.assertEqual(self.gr.chip_peak_bw_gbs("  apple  m5  max "), 614.4)
        self.assertEqual(self.gr.chip_peak_bw_gbs("Apple M3 Ultra"), 819.2)
        self.assertIsNone(self.gr.chip_peak_bw_gbs("Apple M4 Max"))
        self.assertIsNone(self.gr.chip_peak_bw_gbs(None))

    def test_active_weight_bytes_edge_cases_and_tied_head(self):
        moe_gguf = {
            "residentBytes": 100_000_000_000,
            "embedBytes": 1_000_000_000,
            "headBytes": 700_000_000,
            "expertBytes": 90_000_000_000,
            "expertCount": 256,
            "shape": {"expert_used_count": 8},
        }
        self.assertAlmostEqual(self.gr.active_weight_bytes_from_gguf(moe_gguf), 11_812_500_000.0)
        dense_gguf = {
            "residentBytes": 12_000_000_000,
            "embedBytes": 500_000_000,
            "headBytes": 500_000_000,
            "expertCount": 0,
            "expertBytes": 0,
        }
        self.assertAlmostEqual(self.gr.active_weight_bytes_from_gguf(dense_gguf), 11_500_000_000.0)
        tied_gguf = {
            "residentBytes": 12_000_000_000,
            "embedBytes": 500_000_000,
            "headBytes": 0,
            "expertCount": 0,
        }
        self.assertAlmostEqual(self.gr.active_weight_bytes_from_gguf(tied_gguf), 12_000_000_000.0)
        bad_cases = [
            {"residentBytes": 55e9, "expertCount": 512, "expertBytes": 0, "shape": {"expert_used_count": 10}},
            {"residentBytes": 55e9, "expertCount": -4, "expertBytes": 10e9, "shape": {"expert_used_count": 2}},
            {"residentBytes": 55e9, "expertCount": 8, "expertBytes": 10e9, "shape": {"expert_used_count": -2}},
            {"residentBytes": 55e9, "expertCount": 8, "expertBytes": 10e9, "shape": {"expert_used_count": 16}},
            {"residentBytes": 55e9, "expertCount": [8], "expertBytes": 10e9, "shape": {"expert_used_count": 2}},
            {"residentBytes": 55e9, "expertCount": 8, "expertBytes": 10e9, "shape": {"expert_used_count": [2, 4]}},
            {"residentBytes": True, "expertCount": 0},
            {"residentBytes": 55e9, "embedBytes": float("nan"), "expertCount": 0},
            {"residentBytes": float("inf"), "expertCount": 0},
        ]
        for bad in bad_cases:
            self.assertIsNone(self.gr.active_weight_bytes_from_gguf(bad), bad)

    def test_format_roofline_note_and_tp_warning(self):
        note = self.gr.format_roofline_note(61.44, 10_000_000_000.0, 1228.8)
        self.assertIn("614.4 GB/s", note)
        self.assertIn("50.0% of 1228.8 GB/s 1-tok BW", note)
        self.assertIn("1-tok roof 122.9 t/s", note)
        self.assertEqual(self.gr.format_roofline_note(True, 10e9, 1228.8), "")
        self.assertEqual(self.gr.format_roofline_note(float("inf"), 10e9, 1228.8), "")
        self.assertEqual(self.gr.format_roofline_note(61.44, None, 1228.8), "")
        self.assertEqual(self.gr.format_roofline_note(61.44, 10e9, None), "")

        warn = self.lpg.tp_vs_single_warning("qwen38-q4k", 86.9, 116.5)
        self.assertIn("WARNING: TP decode (86.9 t/s) is 0.75x", warn)
        self.assertEqual(self.lpg.tp_vs_single_warning("ds41f-q2", 87.5, 85.1), "")
        self.assertEqual(self.lpg.tp_vs_single_warning("ergo-q2", 22.9, None), "")
        self.assertEqual(self.lpg.tp_vs_single_warning("ergo-q2", True, 50.0), "")

    def test_long_path_helpers_and_model_wiring(self):
        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/supervisor":
                if host in ("studio", "studio-alt"):
                    return 200, {"node": {"nodeId": "n-studio", "chipId": "Apple M5 Ultra"}}
                if host == "mbp":
                    return 200, {"node": {"nodeId": "n-mbp", "chipId": "Apple M5 Max"}}
                return 200, {"node": "bad"}
            if path == "/models":
                return 200, {"models": [{"id": "qwen38-q4k", "ctx": 131072, "gguf": {
                    "arch": "qwen4exp", "residentBytes": 10_000_000_000, "embedBytes": 0,
                    "headBytes": 500_000_000, "expertCount": 0}}]}
            if path == "/logs":
                return 200, {"text": ""}
            return 200, {}

        self.patch(self.lpg, "call", fake_call)
        self.assertAlmostEqual(self.lpg.hosts_peak_bw_gbs(["studio", "studio-alt", "mbp"]), 1843.2)
        self.assertIsNone(self.lpg.hosts_peak_bw_gbs("studio"))
        self.assertIsNone(self.lpg.hosts_peak_bw_gbs(["bad-host"]))
        self.assertAlmostEqual(self.lpg.model_active_bytes("studio", "qwen38-q4k"), 10_000_000_000.0)

        self.patch(self.lpg, "settings", lambda *a, **kw: None)
        self.patch(self.lpg, "launch", lambda *a, **kw: True)
        self.patch(self.lpg, "stop", lambda *a, **kw: None)
        self.patch(self.lpg, "drafter_check", lambda *a, **kw: None)
        self.patch(self.lpg, "gate_waits_check", lambda *a, **kw: None)
        self.patch(self.lpg, "pair_logs_check", lambda *a, **kw: None)
        self.patch(self.lpg, "score", lambda *a, **kw: (200, {"mean_nll": 1.0, "tokens": 10}, {}))
        self.patch(self.lpg, "chat", lambda *a, **kw: (200, "ok", "", 10000, 10000, 3.0, {}, {"prompt": {"raw": 10000, "evaluated": 10000}}))
        self.patch(self.lpg, "followup", lambda *a, **kw: 86.9)
        self.patch(self.lpg, "pipeline_check", lambda *a, **kw: None)
        self.patch(self.lpg, "coprefill_check", lambda *a, **kw: 116.5)
        self.patch(self.lpg, "spec_draft", lambda h: None)
        self.patch(self.lpg, "SPEC_PREFILL_ARCHES", set())

        buf = io.StringIO()
        failures = []
        refs = {"qwen38-q4k": {"continuation": "ok", "nll_alone": 1.0, "nll_anchor": 1.0, "spec_prefill": False}}
        with redirect_stdout(buf):
            self.lpg.model("check", "studio", ["studio", "mbp"], "qwen38-q4k", refs, "/dev/null", failures)
        out = buf.getvalue()
        self.assertEqual(failures, [])
        self.assertIn("roofline 869.0 GB/s (47.1% of 1843.2 GB/s combined 1-tok BW", out)
        self.assertIn("qwen38-q4k: WARNING: TP decode (86.9 t/s) is 0.75x of single-Mac co-prefill decode (116.5 t/s)", out)

    def test_speed_gate_prints_roofline_resident_and_skips_stream(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store_path = Path(tmp.name) / "speed-gate.json"
        store_path.write_text(json.dumps({
            "qwen38-q4k": {"previous": {"decodeTexts": 100.0, "prefill": 4000.0},
                           "history": [{"decodeTexts": 100.0, "prefill": 4000.0}]}
        }))
        flag_path = Path(tmp.name) / "FLAG"

        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if path == "/supervisor":
                return 200, {
                    "build": {"app": "abc123"},
                    "node": {"chipId": "Apple M5 Ultra"},
                    "host": {"memoryTotalBytes": 256 * 1024 ** 3},
                    "kvMemCache": "",
                }
            if path == "/models":
                return 200, {"models": [{"id": "qwen38-q4k", "gguf": {
                    "arch": "qwen4exp", "residentBytes": 10_000_000_000, "embedBytes": 0,
                    "headBytes": 500_000_000, "expertCount": 0}}]}
            if path == "/instance":
                return 200, {"state": "off"}
            return 200, {}

        self.patch(self.sg, "call", fake_call)
        self.patch(self.sg, "quality_baselines", lambda *a, **kw: True)
        self.patch(self.sg.gate_reach, "passed_before", lambda *a, **kw: None)
        self.patch(self.sg.gate_reach, "record_pass", lambda *a, **kw: None)
        self.patch(self.sg.gate_reach, "builds_of", lambda *a, **kw: {"studio": "abc123"})
        self.patch(self.sg, "entry_state", lambda *a, **kw: {})
        self.patch(self.sg, "stop_own", lambda *a, **kw: None)
        self.patch(self.sg, "put_back", lambda *a, **kw: True)
        self.patch(self.sg, "measure", lambda *a, **kw: ({"decodeTexts": 100.0, "decodeRuns": [100.0], "prefill": 4000.0}, None))

        buf_res = io.StringIO()
        with redirect_stdout(buf_res):
            rc_res = self.sg.main(["check", "qwen38-q4k", "--leader", "studio", "--settle", "0",
                                   "--file", str(store_path), "--flag", str(flag_path)])
        self.assertEqual(rc_res, 0, buf_res.getvalue())
        self.assertIn("roofline 1000.0 GB/s (81.4% of 1228.8 GB/s 1-tok BW", buf_res.getvalue())

        buf_stream = io.StringIO()
        with redirect_stdout(buf_stream):
            rc_stream = self.sg.main(["check", "qwen38-q4k:stream", "--leader", "studio", "--settle", "0",
                                      "--file", str(store_path), "--flag", str(flag_path)])
        self.assertEqual(rc_stream, 0, buf_stream.getvalue())
        self.assertNotIn("roofline ", buf_stream.getvalue())


class TestWorkerSliceAutoCleanup(PatchMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lpg = load_module("test_lpg_slice_cleanup", SCRIPTS_DIR / "long-path-gate.py")

    def test_long_path_gate_auto_cleans_worker_slices_and_preserves_whole_and_only_copy(self):
        deleted = []

        def fake_call(host, path, body=None, method=None, timeout=60, headers=None):
            if host == "studio" and path == "/models":
                return 200, {"models": [
                    {"id": "ds41f-q2", "model": "/m/DeepSeek-V4.1-Q2.gguf", "onDisk": True, "sliced": None},
                    {"id": "qwen38-q4k", "model": "/m/Qwen3.8-Q4.gguf", "onDisk": True, "sliced": None},
                    {"id": "split-only", "model": "/m/SplitOnly.gguf", "onDisk": False, "sliced": True},
                ]}
            if host == "mbp" and path == "/models":
                return 200, {"models": [
                    {"id": "ds41f-q2", "model": "/m/DeepSeek-V4.1-Q2.gguf", "onDisk": False, "sliced": True},
                    {"id": "qwen38-q4k", "model": "/m/Qwen3.8-Q4.gguf", "onDisk": True, "sliced": None},
                    {"id": "split-only", "model": "/m/SplitOnly.gguf", "onDisk": False, "sliced": True},
                ]}
            if host == "mbp" and path == "/models/slices" and method in (None, "GET"):
                return 200, {"slices": [
                    {"modelId": "ds41f-q2", "model": "DeepSeek-V4.1-Q2.gguf", "bytes": 300 * 1024 ** 3, "inUse": False},
                    {"modelId": "qwen38-q4k", "model": "Qwen3.8-Q4.gguf", "bytes": 165 * 1024 ** 3, "inUse": False},
                    {"modelId": "split-only", "model": "SplitOnly.gguf", "bytes": 90 * 1024 ** 3, "inUse": False},
                    {"modelId": "ds41f-q2", "model": "DeepSeek-V4.1-Q2.gguf", "bytes": 50 * 1024 ** 3, "inUse": False, "onlyCopy": True},
                ]}
            if host == "mbp" and path.startswith("/models/slices?model=") and method == "DELETE":
                deleted.append(path)
                return 200, {"slices": []}
            return 200, {}

        self.patch(self.lpg, "call", fake_call)
        os.environ["JUCEE_KEEP_WORKER_SLICES"] = "1"
        try:
            self.assertEqual(self.lpg.cleanup_worker_slices("studio", ["mbp"], {"ds41f-q2", "qwen38-q4k", "split-only"}), 0)
            self.assertEqual(deleted, [])
        finally:
            os.environ.pop("JUCEE_KEEP_WORKER_SLICES", None)

        buf = io.StringIO()
        with redirect_stdout(buf):
            n = self.lpg.cleanup_worker_slices("studio", ["mbp"], {"ds41f-q2", "qwen38-q4k", "split-only"})
        self.assertEqual(n, 1)
        self.assertEqual(deleted, ["/models/slices?model=DeepSeek-V4.1-Q2.gguf"])
        self.assertIn("mbp: cleaned worker slice DeepSeek-V4.1-Q2.gguf (300.0 GiB)", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
