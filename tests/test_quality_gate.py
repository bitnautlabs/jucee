import copy
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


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
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return res.stdout.strip()


class QualityGateLaunchCtxTests(unittest.TestCase):
    def setUp(self):
        self.qs = load_module("quality_score_ctx_test", SCRIPTS_DIR / "quality_score.py")
        self.qg = load_module("quality_gate_ctx_test", SCRIPTS_DIR / "quality-gate.py")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _make_repo(self):
        repo = Path(self.tmp.name) / "repo"
        (repo / "bench" / "data").mkdir(parents=True)
        for family in ("ergo", "muse", "dsv41", "qwen4", "glm53", "hy4"):
            (repo / "engine" / "models" / family).mkdir(parents=True)
        git_run(repo, "init", "-q", "-b", "main")
        (repo / "bench" / "sets.tsv").write_text(
            "ergo-official\tErgo official\tscore\t2\tdata/score-ergo-official.jsonl\tergo\t100\n"
            "muse-official\tMuse official\tscore\t2\tdata/score-muse-official.jsonl\tmuse-spark\t100\n"
            "v41-official\tV41 official\tscore\t2\tdata/score-v41-official.jsonl\tdeepseek41\t100\n"
            "qwen38-official\tQwen38 official\tscore\t2\tdata/score-qwen38-official.jsonl\tqwen4\t100\n"
            "glm53-official\tGLM53 official\tscore\t2\tdata/score-glm53-official.jsonl\tglm53\t100\n"
            "hy4-official\tHY4 official\tscore\t2\tdata/score-hy4-official.jsonl\thy_v4_flash\t100\n"
        )
        plain_cases = (
            json.dumps({"id": "c1", "prompt": "p1", "continuation": "k1"}) + "\n"
            + json.dumps({"id": "c2", "prompt": "p2", "continuation": "k2"}) + "\n"
        )
        muse_cases = (
            json.dumps({
                "id": "c1",
                "prompt": "p1",
                "continuation": "k1",
                "request": {"score_prompt_date": self.qs.MUSE_OFFICIAL_PROMPT_DATE},
            }) + "\n"
            + json.dumps({
                "id": "c2",
                "prompt": "p2",
                "continuation": "k2",
                "request": {"score_prompt_date": self.qs.MUSE_OFFICIAL_PROMPT_DATE},
            }) + "\n"
        )
        hy4_witness = {
            "promptIdsSha256": "a" * 64,
            "continuationIdsSha256": "b" * 64,
            "tokens": 2,
        }
        hy4_cases = (
            json.dumps({"id": "c1", "prompt": "p1", "continuation": "k1", "tokenWitness": hy4_witness}) + "\n"
            + json.dumps({"id": "c2", "prompt": "p2", "continuation": "k2", "tokenWitness": hy4_witness}) + "\n"
        )
        for name in ("ergo-official", "v41-official", "qwen38-official", "glm53-official"):
            (repo / "bench" / "data" / f"score-{name}.jsonl").write_text(plain_cases)
        (repo / "bench" / "data" / "score-muse-official.jsonl").write_text(muse_cases)
        (repo / "bench" / "data" / "score-hy4-official.jsonl").write_text(hy4_cases)
        for family in ("ergo", "muse", "dsv41", "qwen4", "glm53", "hy4"):
            (repo / "engine" / "models" / family / f"ds4_{family}.c").write_text(f"int {family}_v = 1;\n")
        git_run(repo, "add", ".")
        git_run(repo, "commit", "-qm", "base")
        base = git_run(repo, "rev-parse", "main")
        git_run(repo, "checkout", "-qb", "candidate")
        for family in ("ergo", "muse", "dsv41", "qwen4", "glm53", "hy4"):
            (repo / "engine" / "models" / family / f"ds4_{family}.c").write_text(f"int {family}_v = 2;\n")
        git_run(repo, "add", ".")
        git_run(repo, "commit", "-qm", "cand")
        cand = git_run(repo, "rev-parse", "HEAD")
        return repo, base, cand

    def _ergo_model(self):
        return {
            "id": "ergo-q2",
            "model": "/models/Ergo-Q2.gguf",
            "ctx": 131072,
            "ssdStreaming": False,
            "dspark": True,
            "onDisk": True,
            "gguf": {"arch": "ergo", "contextLength": 131072},
        }

    def _single_model(self, mid, arch, ctx=262144, *, dflash=False):
        row = {
            "id": mid,
            "model": f"/models/{mid}.gguf",
            "ctx": ctx,
            "ssdStreaming": False,
            "onDisk": True,
            "gguf": {"arch": arch, "contextLength": ctx},
        }
        if dflash:
            row["dflash"] = True
            row["mtpModel"] = "/models/Muse-DFlash2-Q8.gguf"
        return row

    def _ergo_detail(
        self,
        bid,
        build,
        *,
        launch_ctx=131072,
        entry_ctx=131072,
        worker_ctx=None,
        worker_argv_ctx=None,
        leader_argv_ctx=None,
        tp_shares="174,82",
        dspark_on=True,
        started=1795255200,
        lp=(-1.0, -1.0),
    ):
        w_ctx = launch_ctx if worker_ctx is None else worker_ctx
        w_arg_ctx = w_ctx if worker_argv_ctx is None else worker_argv_ctx
        l_arg_ctx = launch_ctx if leader_argv_ctx is None else leader_argv_ctx
        lead_argv = [
            "jucee-engine", "--model", "/models/Ergo-Q2.gguf", "--ctx", str(l_arg_ctx),
            "--port", "62000", "--role", "coordinator", "--tensor-parallel",
            "--tp-workers", "2", "--tp-expert-shares", tp_shares,
            "--listen", "0.0.0.0", "9911", "--transport", "auto",
        ]
        work_argv = [
            "ds4", "--model", "/models/Ergo-Q2.gguf", "--ctx", str(w_arg_ctx),
            "--role", "worker", "--tensor-parallel", "--tp-workers", "2",
            "--tp-rank", "1", "--tp-expert-shares", tp_shares,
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
            f"ctx = {entry_ctx}\n"
            "ssd_streaming = false\n"
            f"dspark = {'true' if dspark_on else 'false'}\n"
            "mtp_model = /models/Ergo-DSpark-Q8.gguf\n"
        )
        mean_nll, std_err = self.qs._moments([-v for v in lp] * 2)
        items = [
            {"id": "c1", "tokens": len(lp), "meanNll": mean_nll, "lp": list(lp)},
            {"id": "c2", "tokens": len(lp), "meanNll": mean_nll, "lp": list(lp)},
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
                    {
                        "set": "ergo-official",
                        "label": "Ergo official",
                        "kind": "score",
                        "asked": 2,
                        "of": 2,
                        "tokens": 2 * len(lp),
                        "meanNll": mean_nll,
                        "standardError": std_err,
                    }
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
                    {
                        "host": "10.0.0.1",
                        "port": 8000,
                        "node": "mbp-node",
                        "modelId": "ergo-q2",
                        "role": "worker",
                        "tensorParallel": True,
                        "transport": "auto",
                    }
                ],
                "ctx": str(launch_ctx),
                "batchedSessions": 1,
                "ssdStreaming": False,
                "tpShares": tp_shares,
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
                        "ctx": launch_ctx,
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
                        "ctx": w_ctx,
                        "ranWith": work_ran,
                        "launch": work_argv,
                    },
                },
            ],
            "items": {"ergo-official": items},
        }

    def _single_detail(
        self,
        bid,
        build,
        mid,
        suite_id,
        *,
        launch_ctx=262144,
        entry_ctx=262144,
        dflash_on=False,
        is_muse=False,
        with_witness=False,
        started=1795255200,
    ):
        argv = [
            "jucee-engine", "--model", f"/models/{mid}.gguf", "--ctx", str(launch_ctx),
            "--port", "62001", "--kv-mem-cache", "20GB", "--kv-cache-reject-different-quant",
        ]
        ran = {"batchedSessions": 1, "ssdStreaming": False}
        entry_lines = [
            f"[{mid}]",
            f"model = /models/{mid}.gguf",
            f"ctx = {entry_ctx}",
            "ssd_streaming = false",
        ]
        if is_muse:
            entry_lines.append(f"dflash = {'true' if dflash_on else 'false'}")
            entry_lines.append("mtp_model = /models/Muse-DFlash2-Q8.gguf")
        if dflash_on:
            argv.extend(["--mtp-model", "/models/Muse-DFlash2-Q8.gguf", "--dflash", "--mtp-exact-sampling"])
            ran.update({"drafter": "DFlash", "exactSampling": True})
        items = []
        for cid in ("c1", "c2"):
            item = {"id": cid, "tokens": 2, "meanNll": 1.0, "lp": [-1.0, -1.0]}
            if is_muse:
                item["promptDate"] = self.qs.MUSE_OFFICIAL_PROMPT_DATE
            if with_witness:
                item["promptIdsSha256"] = "a" * 64
                item["continuationIdsSha256"] = "b" * 64
            items.append(item)
        return {
            "summary": {
                "id": bid,
                "startedAt": started,
                "finishedAt": started + 10,
                "status": "done",
                "error": None,
                "modelId": mid,
                "blend": None,
                "strategy": "single",
                "decodeLeader": False,
                "ranOnNode": "studio-node",
                "promptScheme": "exact",
                "performance": [],
                "builds": [f"jucee-supervisor-{build[:9]}"],
                "intelligence": [
                    {
                        "set": suite_id,
                        "label": suite_id,
                        "kind": "score",
                        "asked": 2,
                        "of": 2,
                        "tokens": 4,
                        "meanNll": 1.0,
                        "standardError": 0.0,
                    }
                ],
            },
            "tests": {"performance": None, "intelligence": {"sets": {suite_id: 2}, "thinking": False}},
            "launch": {
                "modelId": mid,
                "ctx": str(launch_ctx),
                "batchedSessions": 1,
                "ssdStreaming": False,
            },
            "plan": None,
            "entry": "\n".join(entry_lines) + "\n",
            "machines": [
                {
                    "nodeId": "studio-node",
                    "name": "Studio",
                    "host": "10.0.0.2",
                    "port": 8000,
                    "leads": True,
                    "node": {"nodeId": "studio-node"},
                    "tp": None,
                    "build": {"git": f"jucee-supervisor-{build[:9]}", "app": build[:9]},
                    "instance": {
                        "benchmark": bid,
                        "modelId": mid,
                        "state": "ready",
                        "runId": f"run-{mid}",
                        "role": None,
                        "layers": None,
                        "tensorParallel": False,
                        "helper": False,
                        "decodeLeader": False,
                        "port": 62001,
                        "ctx": launch_ctx,
                        "ranWith": ran,
                        "launch": argv,
                    },
                }
            ],
            "items": {suite_id: items},
        }

    def _fake_studio_call(self, models, details):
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
                return 200, {"models": models}
            if path == "/supervisor":
                return 200, {"apiHost": "10.0.0.2", "node": {"friendlyName": "Studio"}}
            if path == "/bench/results":
                return 200, {"results": [d["summary"] for d in details.values()]}
            prefix = "/bench/results/"
            if path.startswith(prefix) and path[len(prefix):] in details:
                return 200, details[path[len(prefix):]]
            return 404, {}

        return fake_call

    def test_ergo_lower_launch_ctx_matches_anchor_in_config_diff_compare_and_candidate_score(self):
        repo, base, cand = self._make_repo()
        model = self._ergo_model()
        anchor_id = "20261208-041658-7fe6"
        cand_id = "20261212-100000-aa01"
        drift_id = "20261212-100100-aa02"
        anchor_detail = self._ergo_detail(anchor_id, base, launch_ctx=131072, dspark_on=True, started=1795255200)
        cand_detail = self._ergo_detail(cand_id, cand, launch_ctx=65536, dspark_on=False, started=1795255300)
        drift_detail = self._ergo_detail(
            drift_id, cand, launch_ctx=65536, dspark_on=False, started=1795255400, lp=(-1.0, -1.0001)
        )

        suite_base = self.qs.official_suite(repo, base, "ergo")
        suite_cand = self.qs.official_suite(repo, cand, "ergo")
        anchor_score = self.qs.read_score(anchor_detail, model, suite_base, "studio-node", allow_pair=True)
        cand_score = self.qs.read_score(cand_detail, model, suite_cand, "studio-node", allow_pair=True)
        drift_score = self.qs.read_score(drift_detail, model, suite_cand, "studio-node", allow_pair=True)

        self.assertEqual(
            self.qs.config_diff(anchor_score.config, cand_score.config, arch="ergo", min_ctx=suite_cand.context),
            "",
        )
        self.assertIn("ctx: 131072 != 65536", self.qs.config_diff(anchor_score.config, cand_score.config))

        _, out = run_capture(self.qs.compare, anchor_score, anchor_score, cand_score, "exact")
        self.assertIn("65536", out)
        self.assertIn("131072", out)
        self.assertIn("exact: every reported token logprob equals the previous build", out)

        with self.assertRaisesRegex(ValueError, "exact score changed"):
            run_capture(self.qs.compare, anchor_score, anchor_score, drift_score, "exact")

        call = self._fake_studio_call([model], {anchor_id: anchor_detail, cand_id: cand_detail})
        studio = self.qg.Studio({"studio": "10.0.0.2"}, call)
        picked = self.qg.candidate_score(
            repo, studio, model, cand, suite_cand, anchor_score.ended_at, (), anchor_score.config, allow_pair=True
        )
        self.assertEqual(picked.id, cand_id)

        state = {
            "version": 1,
            "models": {"ergo-q2": {"ergo-official": {"anchor": anchor_id, "records": [anchor_id, cand_id]}}},
            "releases": {anchor_id: base, cand_id: cand},
            "pending": {},
        }
        accepted = {base: self.qg.tree(repo, base), cand: self.qg.tree(repo, cand)}
        got_anchor, got_prev = self.qg.baseline_pair(
            repo, studio, model, cand, suite_cand, state, accepted, allow_pair=True
        )
        self.assertEqual((got_anchor.id, got_prev.id), (anchor_id, cand_id))

    def test_ergo_rejects_higher_ctx_below_suite_worker_mismatch_registry_ctx_and_tp_shares(self):
        repo, base, cand = self._make_repo()
        model = self._ergo_model()
        anchor_id = "20261208-041658-7fe6"
        anchor_detail = self._ergo_detail(anchor_id, base, launch_ctx=131072, dspark_on=True, started=1795255200)
        suite_base = self.qs.official_suite(repo, base, "ergo")
        suite_cand = self.qs.official_suite(repo, cand, "ergo")
        anchor_score = self.qs.read_score(anchor_detail, model, suite_base, "studio-node", allow_pair=True)

        higher_detail = self._ergo_detail("20261212-101000-bb01", cand, launch_ctx=262144, dspark_on=False, started=1795255300)
        higher_score = self.qs.read_score(higher_detail, model, suite_cand, "studio-node", allow_pair=True)
        self.assertIn(
            "ctx: 131072 != 262144",
            self.qs.config_diff(anchor_score.config, higher_score.config, arch="ergo", min_ctx=suite_cand.context),
        )
        with self.assertRaisesRegex(ValueError, "ctx: 131072 != 262144"):
            run_capture(self.qs.compare, anchor_score, anchor_score, higher_score, "exact")

        call_hi = self._fake_studio_call([model], {anchor_id: anchor_detail, "20261212-101000-bb01": higher_detail})
        studio_hi = self.qg.Studio({"studio": "10.0.0.2"}, call_hi)
        with self.assertRaisesRegex(ValueError, "ctx: 131072 != 262144"):
            self.qg.candidate_score(
                repo, studio_hi, model, cand, suite_cand, anchor_score.ended_at, (), anchor_score.config, allow_pair=True
            )

        too_small_detail = self._ergo_detail("20261212-101000-bb02", cand, launch_ctx=64, dspark_on=False, started=1795255300)
        with self.assertRaisesRegex(ValueError, "enough context"):
            self.qs.read_score(too_small_detail, model, suite_cand, "studio-node", allow_pair=True)
        low_cfg = anchor_score.config[:2] + (64,) + anchor_score.config[3:]
        self.assertIn(
            "ctx: 131072 != 64",
            self.qs.config_diff(anchor_score.config, low_cfg, arch="ergo", min_ctx=suite_cand.context),
        )

        worker_inst_mismatch = self._ergo_detail(
            "20261212-101000-bb03", cand, launch_ctx=65536, worker_ctx=131072, dspark_on=False, started=1795255300
        )
        with self.assertRaisesRegex(ValueError, "actual worker engine settings"):
            self.qs.read_score(worker_inst_mismatch, model, suite_cand, "studio-node", allow_pair=True)

        worker_argv_mismatch = self._ergo_detail(
            "20261212-101000-bb04", cand, launch_ctx=65536, worker_argv_ctx=131072, dspark_on=False, started=1795255300
        )
        with self.assertRaisesRegex(ValueError, "actual worker engine settings"):
            self.qs.read_score(worker_argv_mismatch, model, suite_cand, "studio-node", allow_pair=True)

        leader_argv_mismatch = self._ergo_detail(
            "20261212-101000-bb05", cand, launch_ctx=65536, leader_argv_ctx=131072, dspark_on=False, started=1795255300
        )
        with self.assertRaisesRegex(ValueError, "actual engine settings differ"):
            self.qs.read_score(leader_argv_mismatch, model, suite_cand, "studio-node", allow_pair=True)

        tp_detail = self._ergo_detail(
            "20261212-101000-bb06", cand, launch_ctx=65536, tp_shares="173,83", dspark_on=False, started=1795255300
        )
        tp_score = self.qs.read_score(tp_detail, model, suite_cand, "studio-node", allow_pair=True)
        self.assertIn(
            "argv differs",
            self.qs.config_diff(anchor_score.config, tp_score.config, arch="ergo", min_ctx=suite_cand.context),
        )
        with self.assertRaisesRegex(ValueError, "argv differs"):
            run_capture(self.qs.compare, anchor_score, anchor_score, tp_score, "exact")

        reg_ctx_detail = self._ergo_detail(
            "20261212-101000-bb07", cand, launch_ctx=65536, entry_ctx=65536, dspark_on=False, started=1795255300
        )
        reg_ctx_score = self.qs.read_score(reg_ctx_detail, model, suite_cand, "studio-node", allow_pair=True)
        self.assertIn(
            "entry ctx: '131072' != '65536'",
            self.qs.config_diff(anchor_score.config, reg_ctx_score.config, arch="ergo", min_ctx=suite_cand.context),
        )

    def test_non_ergo_arches_reject_any_ctx_difference(self):
        repo, base, cand = self._make_repo()
        cases = (
            ("muse-spark-iq2xxs", "muse-spark", "muse-official", 262144, 229376, True, False),
            ("ds41f-q2", "deepseek41", "v41-official", 131072, 65536, False, False),
            ("qwen38-q4k", "qwen4", "qwen38-official", 131072, 65536, False, False),
            ("glm-5.3-flash-q4_k-attnq8", "glm53", "glm53-official", 131072, 65536, False, False),
            ("hy4-flash-q4km", "hy_v4_flash", "hy4-official", 131072, 65536, False, True),
        )
        for mid, arch, suite_id, anchor_ctx, lower_ctx, is_muse, with_witness in cases:
            with self.subTest(arch=arch):
                model = self._single_model(mid, arch, ctx=anchor_ctx, dflash=is_muse)
                tag = arch.replace("_", "").replace("-", "")[:4]
                anchor_id = f"20261208-010000-{tag}"
                cand_id = f"20261212-010000-{tag}"
                anchor_detail = self._single_detail(
                    anchor_id, base, mid, suite_id, launch_ctx=anchor_ctx, entry_ctx=anchor_ctx,
                    dflash_on=is_muse, is_muse=is_muse, with_witness=with_witness, started=1795255200,
                )
                cand_detail = self._single_detail(
                    cand_id, cand, mid, suite_id, launch_ctx=lower_ctx, entry_ctx=anchor_ctx,
                    dflash_on=False, is_muse=is_muse, with_witness=with_witness, started=1795255300,
                )
                suite_base = self.qs.official_suite(repo, base, arch)
                suite_cand = self.qs.official_suite(repo, cand, arch)
                anchor_score = self.qs.read_score(anchor_detail, model, suite_base, "studio-node")
                cand_score = self.qs.read_score(cand_detail, model, suite_cand, "studio-node")

                diff = self.qs.config_diff(anchor_score.config, cand_score.config, arch=arch, min_ctx=suite_cand.context)
                self.assertIn(f"ctx: {anchor_ctx} != {lower_ctx}", diff)
                self.assertIn("argv differs", diff)

                with self.assertRaisesRegex(ValueError, f"ctx: {anchor_ctx} != {lower_ctx}"):
                    run_capture(self.qs.compare, anchor_score, anchor_score, cand_score, "exact")

                call = self._fake_studio_call([model], {anchor_id: anchor_detail, cand_id: cand_detail})
                studio = self.qg.Studio({"studio": "10.0.0.2"}, call)
                with self.assertRaisesRegex(ValueError, f"ctx: {anchor_ctx} != {lower_ctx}"):
                    self.qg.candidate_score(
                        repo, studio, model, cand, suite_cand, anchor_score.ended_at, (), anchor_score.config
                    )

                body = {
                    "modelId": mid,
                    "strategy": "single",
                    "launch": {"modelId": mid, "ctx": str(lower_ctx), "batchedSessions": 1, "ssdStreaming": False},
                }
                arm_diffs = self.qg.check_arm_matches_anchor(anchor_detail, model, body, None)
                self.assertTrue(any(d.startswith("ctx:") for d in arm_diffs), arm_diffs)

    def test_write_arms_emits_ergo_64k_dspark_false_and_muse_spark_dflash_false(self):
        repo, base, cand = self._make_repo()
        ergo_model = self._ergo_model()
        muse_model = self._single_model("muse-spark-iq2xxs", "muse-spark", ctx=262144, dflash=True)
        qwen_model = self._single_model("qwen38-q4k", "qwen4", ctx=131072)

        ergo_anchor_id = "20261208-041658-7fe6"
        muse_anchor_id = "20261207-181215-0701"
        qwen_anchor_id = "20261207-190000-1111"

        ergo_anchor = self._ergo_detail(ergo_anchor_id, base, launch_ctx=131072, dspark_on=True)
        muse_anchor = self._single_detail(
            muse_anchor_id, base, "muse-spark-iq2xxs", "muse-official",
            launch_ctx=262144, entry_ctx=262144, dflash_on=True, is_muse=True,
        )
        muse_cand = self._single_detail(
            "20261212-035618-cfec", cand, "muse-spark-iq2xxs", "muse-official",
            launch_ctx=262144, entry_ctx=262144, dflash_on=False, is_muse=True, started=1795255300,
        )
        qwen_anchor = self._single_detail(
            qwen_anchor_id, base, "qwen38-q4k", "qwen38-official",
            launch_ctx=131072, entry_ctx=131072,
        )

        store = Path(self.tmp.name) / "quality-gate.json"
        store.write_text(json.dumps({
            "version": 1,
            "models": {
                "ergo-q2": {"ergo-official": {"anchor": ergo_anchor_id, "records": [ergo_anchor_id]}},
                "muse-spark-iq2xxs": {
                    f"muse-official@{self.qs.MUSE_OFFICIAL_PROMPT_DATE}": {
                        "anchor": muse_anchor_id,
                        "records": [muse_anchor_id],
                    }
                },
                "qwen38-q4k": {"qwen38-official": {"anchor": qwen_anchor_id, "records": [qwen_anchor_id]}},
            },
            "releases": {ergo_anchor_id: base, muse_anchor_id: base, qwen_anchor_id: base},
            "pending": {},
        }))
        speed_refs = Path(self.tmp.name) / "speed-gate.json"
        speed_refs.write_text(json.dumps({"muse-spark-iq2xxs:single": {}, "qwen38-q4k:single": {}}))
        long_refs = Path(self.tmp.name) / "long-path-gate.json"
        long_refs.write_text(json.dumps({"ergo-q2": {"pairOnly": True}}))

        call = self._fake_studio_call(
            [ergo_model, muse_model, qwen_model],
            {ergo_anchor_id: ergo_anchor, muse_anchor_id: muse_anchor, qwen_anchor_id: qwen_anchor},
        )
        out_dir = Path(self.tmp.name) / "arms"
        _, out = run_capture(
            self.qg.write_arms,
            "candidate",
            out_dir,
            models=("ergo-q2", "muse-spark-iq2xxs", "qwen38-q4k"),
            repo=repo,
            store=store,
            refs=(speed_refs, long_refs),
            hosts={"studio": "10.0.0.2"},
            call=call,
        )
        arms = {arm["label"]: arm for arm in json.loads((out_dir / "arms-quality.json").read_text())["arms"]}

        ergo_arm = arms["ergo-q2-ergo-official"]
        ergo_body = json.loads((out_dir / ergo_arm["body"]).read_text())
        self.assertEqual(ergo_body["launch"]["ctx"], "65536", out)
        self.assertEqual(ergo_body["launch"]["tpShares"], "174,82")
        self.assertEqual(ergo_arm.get("settings"), {"ergo-q2": {"dspark": False}})
        self.assertEqual(ergo_arm.get("workerMemoryGuard"), "aggressive")
        self.assertEqual(ergo_model["ctx"], 131072)
        self.assertEqual(
            self.qg.check_arm_matches_anchor(ergo_anchor, ergo_model, ergo_body, ergo_arm.get("settings")),
            [],
        )

        ergo_anchor_ctx_body = copy.deepcopy(ergo_body)
        ergo_anchor_ctx_body["launch"]["ctx"] = "131072"
        self.assertEqual(
            self.qg.check_arm_matches_anchor(ergo_anchor, ergo_model, ergo_anchor_ctx_body, ergo_arm.get("settings")),
            [],
        )
        for bad_ctx in ("32768", "98304", "262144"):
            bad_body = copy.deepcopy(ergo_body)
            bad_body["launch"]["ctx"] = bad_ctx
            diffs = self.qg.check_arm_matches_anchor(ergo_anchor, ergo_model, bad_body, ergo_arm.get("settings"))
            self.assertTrue(any(d.startswith("ctx:") for d in diffs), (bad_ctx, diffs))
        small_anchor = copy.deepcopy(ergo_anchor)
        small_anchor["launch"]["ctx"] = "32768"
        diffs = self.qg.check_arm_matches_anchor(small_anchor, ergo_model, ergo_body, ergo_arm.get("settings"))
        self.assertTrue(any(d.startswith("ctx:") for d in diffs), diffs)
        single_ergo_anchor = copy.deepcopy(ergo_anchor)
        single_ergo_anchor["summary"]["strategy"] = "single"
        single_ergo_body = {
            "modelId": "ergo-q2",
            "strategy": "single",
            "launch": {"modelId": "ergo-q2", "ctx": "65536", "batchedSessions": 1, "ssdStreaming": False},
        }
        diffs = self.qg.check_arm_matches_anchor(single_ergo_anchor, ergo_model, single_ergo_body, ergo_arm.get("settings"))
        self.assertTrue(any(d.startswith("ctx:") for d in diffs), diffs)

        muse_arm = arms["muse-spark-iq2xxs-muse-official"]
        muse_body = json.loads((out_dir / muse_arm["body"]).read_text())
        self.assertEqual(muse_body["launch"]["ctx"], "262144", out)
        self.assertEqual(muse_arm.get("settings"), {"muse-spark-iq2xxs": {"dflash": False}})
        self.assertNotIn("workerMemoryGuard", muse_arm)
        self.assertEqual(
            self.qg.check_arm_matches_anchor(muse_anchor, muse_model, muse_body, muse_arm.get("settings")),
            [],
        )

        muse_suite_base = self.qs.official_suite(repo, base, "muse-spark")
        muse_suite_cand = self.qs.official_suite(repo, cand, "muse-spark")
        muse_anchor_score = self.qs.read_score(muse_anchor, muse_model, muse_suite_base, "studio-node")
        muse_cand_score = self.qs.read_score(muse_cand, muse_model, muse_suite_cand, "studio-node")
        self.assertEqual(
            self.qs.config_diff(muse_anchor_score.config, muse_cand_score.config, arch="muse-spark", min_ctx=muse_suite_cand.context),
            "",
        )

        qwen_arm = arms["qwen38-q4k-qwen38-official"]
        qwen_body = json.loads((out_dir / qwen_arm["body"]).read_text())
        self.assertEqual(qwen_body["launch"]["ctx"], "131072")
        self.assertNotIn("settings", qwen_arm)
        self.assertEqual(
            self.qg.check_arm_matches_anchor(qwen_anchor, qwen_model, qwen_body, qwen_arm.get("settings")),
            [],
        )

    def test_end_to_end_ergo_check_accept_and_next_branch_with_64k_previous(self):
        repo = Path(self.tmp.name) / "e2e_repo"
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

        git_run(repo, "checkout", "-qb", "branch1")
        (repo / "engine" / "models" / "ergo" / "ds4_ergo.c").write_text("int ergo_v = 2;\n")
        git_run(repo, "add", ".")
        git_run(repo, "commit", "-qm", "b1")
        b1 = git_run(repo, "rev-parse", "HEAD")

        model = self._ergo_model()
        anchor_id = "20261208-041658-7fe6"
        b1_id = "20261212-120000-cc01"
        b2_id = "20261213-120000-cc02"
        details = {
            anchor_id: self._ergo_detail(anchor_id, base, launch_ctx=131072, dspark_on=True, started=1795255200),
            b1_id: self._ergo_detail(b1_id, b1, launch_ctx=65536, dspark_on=False, started=1795255300),
        }
        store = Path(self.tmp.name) / "e2e-quality-gate.json"
        store.write_text(json.dumps({
            "version": 1,
            "models": {"ergo-q2": {"ergo-official": {"anchor": anchor_id, "records": [anchor_id]}}},
            "releases": {anchor_id: base},
            "pending": {},
        }))
        long_refs = Path(self.tmp.name) / "e2e-long.json"
        long_refs.write_text(json.dumps({"ergo-q2": {"pairOnly": True}}))
        refs = (Path(self.tmp.name) / "e2e-speed.json", long_refs)
        call = self._fake_studio_call([model], details)

        _, out1 = run_capture(
            self.qg.check, "branch1", "exact",
            repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call, prepare=True,
        )
        self.assertIn("note: ergo candidate ran at launch ctx 65536 (< anchor ctx 131072, < previous ctx 131072;", out1)
        self.assertIn("PASS quality exact", out1)

        git_run(repo, "checkout", "-q", "main")
        git_run(repo, "merge", "--squash", "-q", "branch1")
        git_run(repo, "commit", "-qm", "land b1")
        _, out_acc = run_capture(self.qg.accept, "branch1", repo=repo, store=store)
        self.assertIn("PASS advanced previous quality baselines", out_acc)

        _, out_base = run_capture(
            self.qg.baseline, "ergo-q2",
            repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call,
        )
        self.assertIn(f"verified previous Benchmark {b1_id}", out_base)

        git_run(repo, "checkout", "-qb", "branch2")
        (repo / "engine" / "models" / "ergo" / "ds4_ergo.c").write_text("int ergo_v = 3;\n")
        git_run(repo, "add", ".")
        git_run(repo, "commit", "-qm", "b2")
        b2 = git_run(repo, "rev-parse", "HEAD")
        details[b2_id] = self._ergo_detail(b2_id, b2, launch_ctx=65536, dspark_on=False, started=1795255400)

        _, out2 = run_capture(
            self.qg.check, "branch2", "exact",
            repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call,
        )
        self.assertIn("note: ergo candidate ran at launch ctx 65536 (< anchor ctx 131072;", out2)
        self.assertNotIn("previous ctx", out2)
        self.assertIn("PASS quality exact", out2)

        git_run(repo, "checkout", "-q", "main")
        git_run(repo, "checkout", "-qb", "branch3")
        (repo / "engine" / "models" / "ergo" / "ds4_ergo.c").write_text("int ergo_v = 4;\n")
        git_run(repo, "add", ".")
        git_run(repo, "commit", "-qm", "b3")
        b3 = git_run(repo, "rev-parse", "HEAD")
        b3_id = "20261214-120000-cc03"
        details[b3_id] = self._ergo_detail(b3_id, b3, launch_ctx=131072, dspark_on=False, started=1795255500)

        _, out3 = run_capture(
            self.qg.check, "branch3", "exact",
            repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call,
        )
        self.assertIn("note: ergo candidate ran at launch ctx 131072 (> previous ctx 65536;", out3)
        self.assertNotIn("anchor ctx", out3)
        self.assertIn("PASS quality exact", out3)

    def test_ergo_compare_allows_return_to_anchor_ctx_but_forbids_exceeding_anchor(self):
        repo, base, cand = self._make_repo()
        model = self._ergo_model()
        suite_base = self.qs.official_suite(repo, base, "ergo")
        suite_cand = self.qs.official_suite(repo, cand, "ergo")

        anchor_128k = self.qs.read_score(
            self._ergo_detail("20261208-041658-7fe6", base, launch_ctx=131072, dspark_on=True, started=1795255200),
            model, suite_base, "studio-node", allow_pair=True,
        )
        prev_64k = self.qs.read_score(
            self._ergo_detail("20261212-100000-dd01", base, launch_ctx=65536, dspark_on=False, started=1795255300),
            model, suite_base, "studio-node", allow_pair=True,
        )
        cand_128k = self.qs.read_score(
            self._ergo_detail("20261213-100000-dd02", cand, launch_ctx=131072, dspark_on=False, started=1795255400),
            model, suite_cand, "studio-node", allow_pair=True,
        )
        cand_256k = self.qs.read_score(
            self._ergo_detail("20261213-100100-dd03", cand, launch_ctx=262144, dspark_on=False, started=1795255500),
            model, suite_cand, "studio-node", allow_pair=True,
        )
        prev_256k = self.qs.read_score(
            self._ergo_detail("20261212-100100-dd04", base, launch_ctx=262144, dspark_on=False, started=1795255350),
            model, suite_base, "studio-node", allow_pair=True,
        )

        _, out = run_capture(self.qs.compare, anchor_128k, prev_64k, cand_128k, "exact")
        self.assertIn("note: ergo candidate ran at launch ctx 131072 (> previous ctx 65536;", out)
        self.assertIn("exact: every reported token logprob equals the previous build", out)

        with self.assertRaisesRegex(ValueError, "ctx: 131072 != 262144"):
            run_capture(self.qs.compare, anchor_128k, prev_64k, cand_256k, "exact")

        with self.assertRaisesRegex(ValueError, "ctx: 65536 != 131072"):
            run_capture(self.qs.compare, prev_64k, prev_64k, cand_128k, "exact")

        with self.assertRaisesRegex(ValueError, "ctx: 262144 != 131072"):
            run_capture(self.qs.compare, anchor_128k, prev_256k, cand_128k, "exact")

        self.assertEqual(
            self.qs.config_diff(prev_64k.config, cand_128k.config, arch="ergo", min_ctx=suite_cand.context, max_ctx=131072),
            "",
        )
        self.assertIn(
            "ctx: 65536 != 262144",
            self.qs.config_diff(prev_64k.config, cand_256k.config, arch="ergo", min_ctx=suite_cand.context, max_ctx=131072),
        )
        self.assertIn(
            "ctx: 65536 != 131072",
            self.qs.config_diff(prev_64k.config, cand_128k.config, arch="muse-spark", min_ctx=suite_cand.context, max_ctx=131072),
        )

    def test_clean_argv_ignores_kv_mem_ceiling_flags(self):
        base = self.qs._clean_argv([
            "jucee-engine", "--model", "/models/m.gguf", "--ctx", "65536",
            "--port", "62001", "--memory-ceiling-mb", "239375",
            "--kv-mem-cache", "20GB",
        ])
        with_mb = self.qs._clean_argv([
            "jucee-engine", "--model", "/models/m.gguf", "--ctx", "65536",
            "--port", "62002", "--memory-ceiling-mb", "239200",
            "--kv-mem-ceiling-mb", "247060", "--kv-mem-cache", "20GB",
        ])
        with_bytes = self.qs._clean_argv([
            "jucee-engine", "--model", "/models/m.gguf", "--ctx", "65536",
            "--port", "62003", "--memory-ceiling-mb", "239200",
            "--kv-mem-ceiling-bytes", "259061186560", "--kv-mem-cache", "20GB",
        ])
        with_ram_ceilings = self.qs._clean_argv([
            "jucee-engine", "--model", "/models/m.gguf", "--ctx", "65536",
            "--port", "62004", "--memory-ceiling-mb", "239200",
            "--ram-ceiling-mb", "117613", "--ram-ceiling-bytes", "123326201856",
            "--kv-mem-cache", "20GB",
        ])
        self.assertEqual(base, with_mb)
        self.assertEqual(base, with_bytes)
        self.assertEqual(base, with_ram_ceilings)

    def test_clean_argv_normalizes_ds4_server_and_jucee_engine_basename(self):
        old_abs = self.qs._clean_argv([
            "/Applications/Jucee.app/Contents/Resources/ds4-server",
            "--model", "/models/m.gguf", "--ctx", "65536", "--port", "62001",
        ])
        new_abs = self.qs._clean_argv([
            "/Applications/Jucee.app/Contents/Resources/jucee-engine",
            "--model", "/models/m.gguf", "--ctx", "65536", "--port", "62002",
        ])
        other_dir = self.qs._clean_argv([
            "/tmp/other/jucee-engine",
            "--model", "/models/m.gguf", "--ctx", "65536", "--port", "62002",
        ])
        self.assertEqual(old_abs, new_abs)
        self.assertNotEqual(old_abs, other_dir)

    def test_engine_dir_kernel_paths_and_family_reach(self):
        self.assertTrue(self.qg.kernel_source("engine/models/hy4/ds4_hy4.c"))
        self.assertTrue(self.qg.kernel_source("ds4/models/hy4/ds4_hy4.c"))
        self.assertTrue(self.qg.kernel_source("engine/ds4_metal.m"))
        self.assertFalse(self.qg.kernel_source("engine/core/ds4_core_spec.c"))
        self.assertEqual(self.qg.own_family("engine/models/ergo/ds4_ergo.c"), "ergo")
        self.assertEqual(self.qg.own_family("ds4/models/ergo/ds4_ergo.c"), "ergo")

    def test_reanchor_requires_interactive_operator_and_archives_prior_anchor(self):
        repo, base, _ = self._make_repo()
        store = Path(self.tmp.name) / "quality-gate.json"
        speed_ref = Path(self.tmp.name) / "speed-gate.json"
        long_ref = Path(self.tmp.name) / "long-path-gate.json"
        speed_ref.write_text("{}\n")
        long_ref.write_text(json.dumps({"ergo-q2": {"pairOnly": True}}) + "\n")
        refs = (speed_ref, long_ref)

        old_id = "20261208-041658-7fe6"
        new_id = "20261214-015437-22ed"
        current_model = self._ergo_model()
        old_detail = self._ergo_detail(old_id, base, launch_ctx=65536, dspark_on=False, started=1795255200)
        new_detail = json.loads(
            json.dumps(self._ergo_detail(new_id, base, launch_ctx=65536, dspark_on=False, started=1797234877, lp=(-1.02, -0.99)))
            .replace("Ergo-Q2.gguf", "Ergo-Q2-DenseQ8.gguf")
        )
        details = {old_id: old_detail, new_id: new_detail}

        def call(host, path, **kw):
            if path == "/peers":
                return 200, {"thisNode": "studio-node"}
            if path == "/models":
                return 200, {"models": [current_model]}
            if path == "/bench/results":
                return 200, {"results": [d["summary"] for d in details.values()]}
            if path.startswith("/bench/results/"):
                bid = path.split("/")[-1]
                return (200, details[bid]) if bid in details else (404, {})
            raise AssertionError(f"unexpected call {host} {path}")

        run_capture(
            self.qg.record, "ergo-q2", old_id,
            repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call,
        )

        current_model = dict(current_model, model="/models/Ergo-Q2-DenseQ8.gguf")
        with self.assertRaisesRegex(ValueError, "model file does not match"):
            run_capture(
                self.qg.baseline, "ergo-q2",
                repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call,
            )

        with self.assertRaisesRegex(ValueError, "--reason"):
            self.qg.reanchor(
                "ergo-q2", new_id, "   ",
                repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call,
                confirm=lambda *_: True,
            )

        prev_qd2 = os.environ.get("QD2_JOB")
        try:
            os.environ["QD2_JOB"] = "some-job"
            with self.assertRaisesRegex(ValueError, "queue job"):
                self.qg.reanchor(
                    "ergo-q2", new_id, "Q8_0 dense cutover",
                    repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call,
                    confirm=lambda *_: True,
                )
        finally:
            if prev_qd2 is None:
                os.environ.pop("QD2_JOB", None)
            else:
                os.environ["QD2_JOB"] = prev_qd2

        with self.assertRaisesRegex(ValueError, "operator approval requires a person at a terminal"):
            self.qg.reanchor(
                "ergo-q2", new_id, "Q8_0 dense cutover",
                repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call,
                confirm=lambda *_: False,
            )

        with unittest.mock.patch.object(sys, "stdin", io.StringIO("")):
            self.assertFalse(
                self.qg.person_accepts_reanchor("ergo-q2", old_id, new_id, "ergo-official", base, "test")
            )

        st_before = json.loads(store.read_text())
        st_before["pending"]["a" * 40] = {"base": base, "tree": "b" * 40, "models": {"ergo-q2": {}}}
        st_before["pending"]["c" * 40] = {"base": base, "tree": "d" * 40, "models": {"qwen38-q4k": {}}}
        store.write_text(json.dumps(st_before, indent=2) + "\n")

        seen = []
        _, out_re = run_capture(
            self.qg.reanchor, "ergo-q2", new_id, "Q8_0 dense filename cutover",
            repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call,
            confirm=lambda *a: (seen.append(a), True)[1],
        )
        self.assertIn(f"PASS ergo-q2 ergo-official: re-anchored {old_id} -> {new_id}", out_re)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][:4], ("ergo-q2", old_id, new_id, "ergo-official"))

        st_after = json.loads(store.read_text())
        entry = st_after["models"]["ergo-q2"]["ergo-official"]
        self.assertEqual(entry["anchor"], new_id)
        self.assertEqual(entry["records"], [new_id])
        self.assertEqual(len(entry["priorAnchors"]), 1)
        self.assertEqual(entry["priorAnchors"][0]["anchor"], old_id)
        self.assertEqual(entry["priorAnchors"][0]["records"], [old_id])
        self.assertEqual(entry["priorAnchors"][0]["reason"], "Q8_0 dense filename cutover")
        self.assertNotIn("a" * 40, st_after["pending"])
        self.assertIn("c" * 40, st_after["pending"])

        _, out_base = run_capture(
            self.qg.baseline, "ergo-q2",
            repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call,
        )
        self.assertIn(f"immutable anchor {new_id}", out_base)

        with self.assertRaisesRegex(ValueError, "model file does not match"):
            self.qg.reanchor(
                "ergo-q2", old_id, "mismatched weights file",
                repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call,
                confirm=lambda *_: True,
            )

        current_model = self._ergo_model()
        with self.assertRaisesRegex(ValueError, "already bound"):
            self.qg.reanchor(
                "ergo-q2", old_id, "try reverting to bound id",
                repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call,
                confirm=lambda *_: True,
            )

    def test_nonrelease_family_only_check_and_accept_skip_cleanly(self):
        repo, _, _ = self._make_repo()
        git_run(repo, "checkout", "-q", "main")
        (repo / "engine" / "models" / "qwen35").mkdir(parents=True)
        (repo / "engine" / "models" / "qwen35" / "ds4_qwen35.c").write_text("int q35_v = 1;\n")
        git_run(repo, "add", ".")
        git_run(repo, "commit", "-qm", "add qwen35")
        git_run(repo, "checkout", "-qb", "qwen35-only")
        (repo / "engine" / "models" / "qwen35" / "ds4_qwen35.c").write_text("int q35_v = 2;\n")
        git_run(repo, "add", ".")
        git_run(repo, "commit", "-qm", "qwen35 change")
        store = Path(self.tmp.name) / "quality-gate.json"
        _, out_check = run_capture(
            self.qg.check, "qwen35-only", mode="exact", prepare=True,
            repo=repo, store=store, refs=(),
        )
        self.assertIn("PASS quality gate: no released model families reached", out_check)
        git_run(repo, "checkout", "-q", "main")
        git_run(repo, "merge", "--ff-only", "-q", "qwen35-only")
        _, out_accept = run_capture(self.qg.accept, "qwen35-only", repo=repo, store=store)
        self.assertEqual(out_accept.strip(), "")

    def test_multi_studio_identical_hardware_sharding_and_check(self):
        repo, main_sha, cand_sha = self._make_repo()
        glm_model = {
            "id": "glm-5.3-flash-q4_k-attnq8",
            "model": "/models/GLM-5.3-Flash-Q4_K-AttnQ8.gguf",
            "onDisk": True, "sliced": False, "blend": None, "ctx": 262144,
            "bytes": 180 * (1 << 30),
            "gguf": {"arch": "glm5-next", "contextLength": 262144},
        }
        qwen_model = {
            "id": "qwen38-q4k",
            "model": "/models/Qwen3.8-Flash-Next-Q4.gguf",
            "onDisk": True, "sliced": False, "blend": None, "ctx": 32768,
            "bytes": 165 * (1 << 30),
            "gguf": {"arch": "qwen4exp", "contextLength": 262144},
        }
        git_run(repo, "checkout", "-q", "main")
        (repo / "bench" / "sets.tsv").write_text(
            "# id\tlabel\tkind\tcount\tfile\tarch\tcontext\n"
            "ergo-official\tErgo Official\tscore\t1\tdata/score-ergo-official.jsonl\tergo\t8192\n"
            "glm53-official\tGLM Official\tscore\t1\tdata/score-glm53-official.jsonl\tglm5-next\t8192\n"
            "qwen38-official\tQwen Official\tscore\t1\tdata/score-qwen38-official.jsonl\tqwen4exp\t8192\n"
        )
        for name in ("glm53-official", "qwen38-official"):
            (repo / "bench" / "data" / f"score-{name}.jsonl").write_text(
                json.dumps({"id": "c1", "prompt": "p", "continuation": "c"}) + "\n"
            )
        (repo / "engine" / "models" / "glm53").mkdir(parents=True, exist_ok=True)
        (repo / "engine" / "models" / "qwen4").mkdir(parents=True, exist_ok=True)
        (repo / "engine" / "models" / "glm53" / "ds4_glm53.c").write_text("int g = 1;\n")
        (repo / "engine" / "models" / "qwen4" / "ds4_qwen4.c").write_text("int q = 1;\n")
        git_run(repo, "add", ".")
        git_run(repo, "commit", "-qm", "add suites on main")
        main_sha = git_run(repo, "rev-parse", "main")
        git_run(repo, "checkout", "-qB", "candidate", "main")
        (repo / "engine" / "models" / "glm53" / "ds4_glm53.c").write_text("int g = 2;\n")
        (repo / "engine" / "models" / "qwen4" / "ds4_qwen4.c").write_text("int q = 2;\n")
        git_run(repo, "add", ".")
        git_run(repo, "commit", "-qm", "kernel changes on candidate")
        cand_sha = git_run(repo, "rev-parse", "candidate")

        def make_single_detail(bid, build_sha, model, suite_id, node_id, started_at):
            return {
                "summary": {
                    "id": bid, "startedAt": started_at, "finishedAt": started_at + 10.0,
                    "status": "done", "error": None, "strategy": "single",
                    "ranOnNode": node_id, "modelId": model["id"], "blend": None,
                    "decodeLeader": False, "promptScheme": "exact", "performance": [],
                    "atOnce": False,
                    "builds": [f"jucee-supervisor-{build_sha[:9]}"],
                    "intelligence": [{"set": suite_id, "kind": "score", "asked": 1, "of": 1,
                                      "tokens": 2, "meanNll": 0.5, "standardError": 0.0}],
                },
                "tests": {"performance": None, "intelligence": {"sets": {suite_id: 1}, "thinking": False}},
                "machines": [{
                    "nodeId": node_id, "name": "Studio", "host": "10.0.0.2", "port": 47291, "leads": True,
                    "node": {"nodeId": node_id}, "tp": None,
                    "build": {"git": f"jucee-supervisor-{build_sha[:9]}"},
                    "instance": {
                        "benchmark": bid, "modelId": model["id"], "state": "ready", "runId": "r1",
                        "role": None, "layers": None, "tensorParallel": False, "helper": False,
                        "decodeLeader": False, "ctx": model["ctx"], "port": 55000,
                        "ranWith": {"batchedSessions": 1, "ssdStreaming": False},
                        "launch": ["/Applications/Jucee.app/Contents/Resources/jucee-engine",
                                   "--model", model["model"], "--ctx", str(model["ctx"]),
                                   "--port", "55000", "--batched-session", "1"],
                    },
                }],
                "launch": {"modelId": model["id"], "ctx": str(model["ctx"]), "batchedSessions": 1, "ssdStreaming": False},
                "plan": {"strategy": "single", "context": model["ctx"],
                         "machines": [{"nodeId": node_id, "leads": True}]},
                "entry": f"[{model['id']}]\nmodel = {model['model']}\nssd_streaming = false\n",
                "items": {suite_id: [{"id": "c1", "tokens": 2, "lp": [-0.5, -0.5], "meanNll": 0.5}]},
            }

        s1_node, s2_node, mbp_node = "studio1-node", "studio2-node", "mbp-node"
        a_glm = make_single_detail("20261220-100000-aaa1", main_sha, glm_model, "glm53-official", s1_node, 100.0)
        a_qwen = make_single_detail("20261220-100000-bbb1", main_sha, qwen_model, "qwen38-official", s1_node, 100.0)
        c_glm_s2 = make_single_detail("20261222-100000-aaa2", cand_sha, glm_model, "glm53-official", s2_node, 200.0)
        c_qwen_s1 = make_single_detail("20261222-100000-bbb2", cand_sha, qwen_model, "qwen38-official", s1_node, 200.0)
        c_glm_mbp = make_single_detail("20261222-100000-aaa3", cand_sha, glm_model, "glm53-official", mbp_node, 250.0)

        s1_details = {a_glm["summary"]["id"]: a_glm, a_qwen["summary"]["id"]: a_qwen, c_qwen_s1["summary"]["id"]: c_qwen_s1}
        s2_details = {c_glm_s2["summary"]["id"]: c_glm_s2}
        mbp_details = {c_glm_mbp["summary"]["id"]: c_glm_mbp}
        models_list = [glm_model, qwen_model]

        def call(host, path, method="GET", timeout=30, tries=1):
            if path == "/peers":
                return 200, {
                    "thisNode": s1_node,
                    "peers": [
                        {"nodeId": s2_node, "name": "Mac Studio 2", "ip": "10.0.0.3", "route": {"addr": "169.254.0.3"}},
                        {"nodeId": mbp_node, "name": "MacBook Pro", "ip": "10.0.0.4"},
                    ],
                }
            if path == "/supervisor":
                if host == "10.0.0.2":
                    return 200, {"apiHost": "studio1.local", "node": {"nodeId": s1_node, "friendlyName": "Mac Studio 1", "chipId": "Apple M5 Ultra", "osVersion": "27.3.1"}, "host": {"memoryPhysicalBytes": 274877906944}}
                if host == "10.0.0.3":
                    return 200, {"apiHost": "studio2.local", "node": {"nodeId": s2_node, "friendlyName": "Mac Studio 2", "chipId": "Apple M5 Ultra", "osVersion": "27.3.1"}, "host": {"memoryPhysicalBytes": 274877906944}}
                if host == "10.0.0.4":
                    return 200, {"apiHost": "mbp.local", "node": {"nodeId": mbp_node, "friendlyName": "MacBook Pro", "chipId": "Apple M5 Max", "osVersion": "27.3.1"}, "host": {"memoryPhysicalBytes": 137438953472}}
            if path == "/models":
                return 200, {"models": models_list}
            if path == "/bench/results":
                src = s1_details if host == "10.0.0.2" else s2_details if host == "10.0.0.3" else mbp_details
                return 200, {"results": [d["summary"] for d in src.values()]}
            if path.startswith("/bench/results/"):
                bid = path.rsplit("/", 1)[1]
                src = s1_details if host == "10.0.0.2" else s2_details if host == "10.0.0.3" else mbp_details
                return (200, src[bid]) if bid in src else (404, {})
            return 404, {}

        store = Path(self.tmp.name) / "quality-gate.json"
        speed_ref = Path(self.tmp.name) / "speed-gate.json"
        speed_ref.write_text(json.dumps({"glm-5.3-flash-q4_k-attnq8": {}, "qwen38-q4k": {}}))
        refs = (speed_ref,)
        self.qg.record("glm-5.3-flash-q4_k-attnq8", a_glm["summary"]["id"], repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call)
        self.qg.record("qwen38-q4k", a_qwen["summary"]["id"], repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call)

        studio = self.qg.Studio({"studio": "10.0.0.2"}, call)
        self.assertEqual(studio.equivalent_nodes, frozenset({s1_node, s2_node}))
        self.assertNotIn(mbp_node, studio.equivalent_nodes)

        out_dir = Path(self.tmp.name) / "qarms"
        self.qg.write_arms("candidate", out_dir, models=["glm-5.3-flash-q4_k-attnq8", "qwen38-q4k"],
                           repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call)
        s1_arms = json.loads((out_dir / "arms-quality-studio.json").read_text())["arms"]
        s2_arms = json.loads((out_dir / "arms-quality-studio2.json").read_text())["arms"]
        self.assertEqual(len(s1_arms), 1)
        self.assertEqual(len(s2_arms), 1)
        s2_body = json.loads((out_dir / s2_arms[0]["body"]).read_text())
        self.assertEqual(s2_body["leader"]["nodeId"], s2_node)
        self.assertEqual(s2_body["leader"]["host"], "10.0.0.3")

        _, out_check = run_capture(
            self.qg.check, "candidate", mode="exact", prepare=True,
            repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call,
        )
        self.assertIn("PASS quality exact", out_check)
        self.assertIn("glm-5.3-flash-q4_k-attnq8", out_check)
        self.assertIn("qwen38-q4k", out_check)

        s2_details.clear()
        with self.assertRaisesRegex(ValueError, "no fresh complete official glm53-official"):
            self.qg.check("candidate", mode="exact", repo=repo, store=store, refs=refs, hosts={"studio": "10.0.0.2"}, call=call)


if __name__ == "__main__":
    unittest.main()
