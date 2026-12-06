#!/usr/bin/env python3

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, TOOLS)

import gguf_fixture as fx
import gguf_header as g

JOIN = os.path.join(TOOLS, "gguf_join_split.py")
VALIDATE = os.path.join(TOOLS, "muse_spark_validate_gguf.py")


def run(*args, ok=True, env=None):
    p = subprocess.run([sys.executable, "-I"] + [str(a) for a in args], text=True,
                       capture_output=True, env=env)
    out = p.stdout + p.stderr
    assert (p.returncode == 0) == ok, out
    return out


def tensor_payloads(shard_paths):
    got = {}
    for path in shard_paths:
        info = g.parse(path)
        with open(path, "rb") as f:
            for t in info["tensors"]:
                f.seek(info["data_start"] + t["offset"])
                got[t["name"]] = f.read(t["bytes"])
    return got


class JoinTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.paths, self.tensors, self.kvs, self.shape = fx.muse_split(self.dir)
        self.out = os.path.join(self.dir, "joined.gguf")

    def test_joins_and_the_output_validates(self):
        want = tensor_payloads(self.paths)
        out = run(JOIN, self.paths[0], self.out)
        self.assertIn("joined 4 shards", out)
        info = g.parse(self.out)
        self.assertEqual([t["name"] for t in info["tensors"]], [t[0] for t in self.tensors])
        with open(self.out, "rb") as f:
            for t in info["tensors"]:
                self.assertEqual(t["offset"] % info["alignment"], 0, t["name"])
                f.seek(info["data_start"] + t["offset"])
                self.assertEqual(f.read(t["bytes"]), want[t["name"]], t["name"])
        with open(self.out, "rb") as f:
            head = f.read(info["data_start"])
        self.assertNotIn(b"split.count", head)
        self.assertNotIn(b"split.no", head)
        self.assertIn(b"tokenizer.ggml.tokens", head)
        for p in self.paths:
            self.assertTrue(os.path.exists(p), "the shards stay without --delete-shards")
        self.assertFalse(os.path.exists(self.out + ".partial"))
        self.assertFalse(os.path.exists(self.out + ".partial.json"))
        out = run(VALIDATE, self.out)
        self.assertIn("Muse Spark, 2 layers", out)
        self.assertIn("routed experts", out)

    def test_delete_shards_removes_each_after_its_block(self):
        want = tensor_payloads(self.paths)
        run(JOIN, self.paths[0], self.out, "--delete-shards")
        for p in self.paths:
            self.assertFalse(os.path.exists(p))
        self.assertEqual(tensor_payloads([self.out]), want)
        run(VALIDATE, self.out, "--quiet")

    def test_refuses_what_is_not_a_whole_split(self):
        os.unlink(self.paths[2])
        self.assertIn("missing shard", run(JOIN, self.paths[0], self.out, ok=False))
        self.assertFalse(os.path.exists(self.out))
        self.assertFalse(os.path.exists(self.out + ".partial"))
        self.assertIn("give the first shard", run(JOIN, self.paths[1], self.out, ok=False))
        lone = os.path.join(self.dir, "lone.gguf")
        shutil.copy(self.paths[0], lone)
        self.assertIn("not named", run(JOIN, lone, self.out, ok=False))

    def test_refuses_a_shard_of_another_split(self):
        other_dir = os.path.join(self.dir, "other")
        os.mkdir(other_dir)
        fx.muse_split(other_dir, data_shards=3, layers=2)
        shutil.copy(os.path.join(other_dir, os.path.basename(self.paths[1])), self.paths[2])
        self.assertIn("says it is shard", run(JOIN, self.paths[0], self.out, ok=False))

    def test_refuses_an_existing_output(self):
        open(self.out, "wb").close()
        self.assertIn("exists; move it aside", run(JOIN, self.paths[0], self.out, ok=False))

    def test_a_stray_partial_with_no_record_starts_over(self):
        want = tensor_payloads(self.paths)
        with open(self.out + ".partial", "wb") as f:
            f.write(b"left by a join cancelled before its first record")
        out = run(JOIN, self.paths[0], self.out, "--delete-shards")
        self.assertIn("copying block 1 of 4", out)
        self.assertEqual(tensor_payloads([self.out]), want)
        self.assertEqual(sorted(os.listdir(self.dir)), ["joined.gguf"])

    def _start_join_then_move(self, done):
        import gguf_join_split as j
        before = os.path.join(self.dir, "before")
        after = os.path.join(self.dir, "after")
        os.mkdir(before)
        paths = []
        for p in self.paths:
            dst = os.path.join(before, os.path.basename(p))
            os.rename(p, dst)
            paths.append(dst)
        out = os.path.join(before, "joined.gguf")
        plan = j.make_plan(paths)
        with open(out + ".partial", "wb") as f:
            f.write(plan["header"])
            g.pad_to(f, plan["alignment"])
        with open(out + ".partial", "r+b") as f:
            for i in range(done):
                j.copy_block(plan, i, f)
        rec = j.plan_record(plan, paths, out)
        rec["done"] = done
        with open(out + ".partial.json", "w") as fp:
            json.dump(rec, fp)
        for p in paths[:done]:
            os.unlink(p)
        os.rename(before, after)
        return after, [os.path.join(after, os.path.basename(p)) for p in paths], rec

    def test_resumes_after_the_folder_moved(self):
        want = tensor_payloads(self.paths)
        after, paths, _ = self._start_join_then_move(2)
        out_path = os.path.join(after, "joined.gguf")
        out = run(JOIN, paths[0], out_path, "--delete-shards")
        self.assertIn("copying block 3 of 4", out)
        self.assertNotIn("copying block 2 of 4", out)
        self.assertEqual(tensor_payloads([out_path]), want)
        self.assertEqual(os.listdir(after), ["joined.gguf"])

    def test_refuses_a_record_of_another_join(self):
        after, paths, rec = self._start_join_then_move(1)
        sidecar = os.path.join(after, "joined.gguf.partial.json")
        rec["shards"][1]["path"] = "/elsewhere/another-00002-of-00004.gguf"
        with open(sidecar, "w") as fp:
            json.dump(rec, fp)
        self.assertIn("another join", run(JOIN, paths[0], os.path.join(after, "joined.gguf"), ok=False))

    def test_no_space_keeps_the_shards(self):
        site = os.path.join(self.dir, "site")
        os.mkdir(site)
        with open(os.path.join(site, "sitecustomize.py"), "w") as f:
            f.write("import shutil\nfrom collections import namedtuple\n"
                    "shutil.disk_usage = lambda _: namedtuple('usage', 'total used free')(1, 1, 0)\n")
        env = dict(os.environ, PYTHONPATH=site)
        p = subprocess.run([sys.executable, JOIN, self.paths[0], self.out, "--delete-shards"],
                           text=True, capture_output=True, env=env)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("not enough free space", p.stdout + p.stderr)
        for path in self.paths:
            self.assertTrue(os.path.exists(path))
        self.assertFalse(os.path.exists(self.out + ".partial"))

    def test_resumes_after_an_interruption(self):
        want = tensor_payloads(self.paths)
        import gguf_join_split as j
        plan = j.make_plan(self.paths)
        partial = self.out + ".partial"
        with open(partial, "wb") as f:
            f.write(plan["header"])
            g.pad_to(f, plan["alignment"])
        rec = j.plan_record(plan, self.paths, self.out)
        with open(partial, "r+b") as f:
            for i in range(2):
                j.copy_block(plan, i, f)
                j.check_block(plan, i, f)
        rec["done"] = 2
        with open(self.out + ".partial.json", "w") as fp:
            json.dump(rec, fp)
        os.unlink(self.paths[0])
        os.unlink(self.paths[1])
        out = run(JOIN, self.paths[0], self.out, "--delete-shards")
        self.assertIn("copying block 3 of 4", out)
        self.assertNotIn("copying block 2 of 4", out)
        self.assertEqual(tensor_payloads([self.out]), want)
        run(VALIDATE, self.out, "--quiet")

    def test_resume_refuses_a_partial_of_another_size(self):
        import gguf_join_split as j
        plan = j.make_plan(self.paths)
        partial = self.out + ".partial"
        with open(partial, "wb") as f:
            f.write(plan["header"])
            g.pad_to(f, plan["alignment"])
            f.write(b"\0" * 7)
        rec = j.plan_record(plan, self.paths, self.out)
        rec["done"] = 0
        with open(self.out + ".partial.json", "w") as fp:
            json.dump(rec, fp)
        self.assertIn("complete blocks", run(JOIN, self.paths[0], self.out, ok=False))
        self.assertTrue(os.path.exists(partial))
        with open(partial, "r+b") as f:
            f.truncate(plan["data_start"] - 1)
        rec["done"] = 1
        with open(self.out + ".partial.json", "w") as fp:
            json.dump(rec, fp)
        self.assertIn("complete blocks", run(JOIN, self.paths[0], self.out, ok=False))
        self.assertTrue(os.path.exists(partial))

    def test_resume_truncates_mid_block_partial_and_cleans_leftover_shards(self):
        want = tensor_payloads(self.paths)
        import gguf_join_split as j
        plan = j.make_plan(self.paths)
        partial = self.out + ".partial"
        with open(partial, "wb") as f:
            f.write(plan["header"])
            g.pad_to(f, plan["alignment"])
        with open(partial, "r+b") as f:
            j.copy_block(plan, 0, f)
            f.write(b"\xaa" * 13)
        rec = j.plan_record(plan, self.paths, self.out)
        rec["done"] = 1
        with open(self.out + ".partial.json", "w") as fp:
            json.dump(rec, fp)
        self.assertTrue(os.path.exists(self.paths[0]))
        out = run(JOIN, self.paths[0], self.out, "--delete-shards")
        self.assertIn("truncating partial", out)
        self.assertIn("copying block 2 of 4", out)
        for p in self.paths:
            self.assertFalse(os.path.exists(p))
        self.assertEqual(tensor_payloads([self.out]), want)
        run(VALIDATE, self.out, "--quiet")


if __name__ == "__main__":
    unittest.main()
