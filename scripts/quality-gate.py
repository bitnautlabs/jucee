#!/usr/bin/env python3
import argparse
from contextlib import contextmanager
import fcntl
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import gate_reach
from quality_score import compare, config_diff, official_suite, read_score

REPO = Path(__file__).resolve().parents[1]
STORE = Path.home() / ".jucee" / "quality-gate.json"
REFS = (STORE.with_name("speed-gate.json"), STORE.with_name("long-path-gate.json"))
MAIN = "refs/heads/main"
RELEASE_FAMILIES = {"dsv41", "glm53", "qwen4", "muse", "hy4", "ergo"}
KNOWN_FAMILIES = set(gate_reach.FAMILY_OF_ARCH.values())
NONRELEASE_DIRS = {"dsv4", "qwen35"}
KERNEL_SOURCE_EXTENSIONS = {".c", ".h", ".inc", ".m", ".metal"}
SHARED_KERNEL_SOURCES = {
    "ds4/ds4.c", "ds4/ds4.h", "ds4/ds4_internal.h", "ds4/ds4_unity.c",
    "ds4/ds4_metal.m", "ds4/ds4_gpu.h", "ds4/ds4_gpu_mgpu.h", "ds4/ds4_gpu_tp.h",
    "ds4/ds4_distributed.c", "ds4/ds4_engram.c", "ds4/ds4_engram.h", "ds4/ds4_image.c", "ds4/ds4_image.h",
    "ds4/ds4_tp.c",
    "ds4/ds4_qwen_config.h", "ds4/ds4_qwen_runtime.c", "ds4/ds4_qwen_runtime.h",
}
NONKERNEL_SOURCES = {
    "ds4/core/ds4_core_disk_rows.c",
    "ds4/core/ds4_core_spec.c",
    "ds4/core/core_dflash.metal",
    "ds4/core/ds4_core_dflash.c",
    "ds4/core/ds4_core_dflash.m",
    "ds4/core/core_dspark_draft.metal",
    "ds4/core/ds4_core_dspark.m",
    "ds4/models/muse/ds4_muse_unicode.inc",
}
KERNEL_FLAG_NAMES = r"CC|CFLAGS|OBJCFLAGS|NATIVE_CPU_FLAG|DEBUG_FLAGS"
KERNEL_BUILD_FLAGS = re.compile(rf"^(?:override[ \t]+)?(?:{KERNEL_FLAG_NAMES})[ \t]*[:+?!]*=.*", re.M)
MAKE_VALUE = r"(?:'[^']*'|\"[^\"]*\"|\$[({](?:[^(){}]|[({][^(){}]*[)}])*[)}]|[^\s'\"$]|\$)*"
PASSED_KERNEL_FLAG = re.compile(rf"(?<![\w$(])(?:{KERNEL_FLAG_NAMES})[:+?!]*={MAKE_VALUE}")
SHELL_SEGMENT = re.compile(r"[^;|&\n]+")
MAKE_CALL = re.compile(r"\$[({]MAKE[)}]")
ENGINE_DIRECTORY = re.compile(r"-C[ \t]*[\"']?\$[({]DS4_ENGINE[)}]")
ENGINE_REFERENCE = re.compile(r"\$[({]DS4_ENGINE[)}]")
OTHER_DIRECTORY = re.compile(r"-C[ \t]*[\"']?(?!\$[({]DS4_ENGINE[)}])[^\s\"']")
MAKE_DEFINITION = re.compile(r"^(?:[^\t\n:=#]+:[ \t]*)?(?:(?:override|export)[ \t]+)*([A-Za-z_][A-Za-z0-9_]*)[ \t]*[:+?!]*=(.*)", re.M)
EXPORT_STATEMENT = re.compile(r"^(?:[^\t\n:=#]+:[ \t]*)?(?:override[ \t]+)?export[ \t]+([^\n=#]*)", re.M)
EXPORT_ALL = re.compile(r"^(?:export[ \t]*(?:#.*)?|\.EXPORT_ALL_VARIABLES[ \t]*:.*)$", re.M)
MAKE_CONDITIONAL = re.compile(r"^[ \t]*(ifeq|ifneq|ifdef|ifndef|else|endif)\b.*", re.M)
MAKE_REFERENCE = re.compile(r"\$[({]([A-Za-z_][A-Za-z0-9_]*)[)}]")
KERNEL_OBJECT_RULES = re.compile(r"^([^:\s]+)\.o:[^\n]*((?:\n\t[^\n]*)+)", re.M)
PARKED_ARCHES = {"deepseek4", "glm-dsa"}
SHA = re.compile(r"[0-9a-f]{9,64}")
BUILD = re.compile(r"jucee-supervisor-([0-9a-f]{9,64})")
BENCH_ID = re.compile(r"[A-Za-z0-9-]{1,40}")


def git(where, *args, optional=False):
    result = subprocess.run(["git", "--no-replace-objects", "-C", os.fspath(where), *args], capture_output=True, text=True)
    if result.returncode == 0:
        return result.stdout.rstrip("\n")
    if optional:
        return None
    raise ValueError(f"git {' '.join(args)}: {result.stderr.strip() or 'could not read source provenance'}")


def commit(repo, rev, optional=False):
    return git(repo, "rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}", optional=optional)


@lru_cache(maxsize=128)
def tree(repo, rev):
    return git(repo, "rev-parse", "--verify", f"{rev}^{{tree}}")


def ancestor(repo, old, new):
    return git(repo, "merge-base", "--is-ancestor", old, new, optional=True) == ""


def kernel_source(path):
    if path in SHARED_KERNEL_SOURCES:
        return True
    if path in NONKERNEL_SOURCES or Path(path).suffix not in KERNEL_SOURCE_EXTENSIONS:
        return False
    parts = path.split("/")
    if {"tests", "bench", "docs"}.intersection(parts[2:-1]):
        return False
    return parts[:2] == ["ds4", "core"] or (parts[:2] == ["ds4", "models"] and len(parts) >= 4)


def makefile_text(repo, rev, path):
    if not git(repo, "ls-tree", "--name-only", rev, "--", path):
        return None
    return git(repo, "show", f"{rev}:{path}").replace("\\\n", " ")


def make_references(texts, definitions):
    seen, pending = set(), [name for text in texts for name in MAKE_REFERENCE.findall(text)]
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            pending.extend(n for _, value, _ in definitions.get(name, ()) for n in MAKE_REFERENCE.findall(value))
    return seen


def engine_calls(text):
    calls = []
    for line in text.split("\n"):
        makes = [segment for segment in SHELL_SEGMENT.findall(line) if MAKE_CALL.search(segment)]
        engine = [segment for segment in makes if ENGINE_DIRECTORY.search(segment)]
        unread = [segment for segment in makes if segment not in engine and not OTHER_DIRECTORY.search(segment)]
        if ENGINE_REFERENCE.search(line) and unread:
            return None
        calls.extend(engine)
    return calls or None


def launcher_engine_flags(repo, rev):
    text = makefile_text(repo, rev, "launcher/Makefile")
    if text is None:
        return [[], [], [], []]
    calls = engine_calls(text)
    if calls is None:
        return None
    depth, depth_after, directives = 0, [], []
    for match in MAKE_CONDITIONAL.finditer(text):
        depth += {"endif": -1, "else": 0}.get(match.group(1), 1)
        depth_after.append((match.start(), depth))
        directives.append(match.group(0))
    ordered, definitions = [], {}
    for match in MAKE_DEFINITION.finditer(text):
        guarded = next((d for at, d in reversed(depth_after) if at < match.start()), 0) > 0
        tokens = match.group(0).partition("#")[0].split()
        ordered.append((match.group(1), tokens))
        definitions.setdefault(match.group(1), []).append((tokens, match.group(2), guarded))
    carriers = calls + [value for name in make_references(calls, definitions) for _, value, _ in definitions.get(name, ())]
    passed = sorted(flag for carrier in carriers for flag in PASSED_KERNEL_FLAG.findall(carrier))
    exported = {name for names in EXPORT_STATEMENT.findall(text) for name in names.split()
                if re.fullmatch(KERNEL_FLAG_NAMES, name)}
    if EXPORT_ALL.search(text):
        exported |= {name for name in definitions if re.fullmatch(KERNEL_FLAG_NAMES, name)}
    read = make_references(passed, definitions) | make_references([f"$({name})" for name in exported], definitions)
    conditional = any(guarded for name in read for _, _, guarded in definitions.get(name, ()))
    if conditional:
        read |= make_references(directives, definitions)
    defined = [tokens for name, tokens in ordered if name in read]
    return [passed, sorted(exported), defined, [d.split() for d in directives] if conditional else []]


def kernel_build_inputs(repo, rev):
    text = makefile_text(repo, rev, "ds4/Makefile")
    if text is None:
        return [], {}
    flags = [line.partition("#")[0].split() for line in KERNEL_BUILD_FLAGS.findall(text)]
    recipes = {}
    for stem, recipe in KERNEL_OBJECT_RULES.findall(text):
        path = f"ds4/{stem}"
        if stem == "ds4_cpu" or any(kernel_source(path + suffix) for suffix in (".c", ".m")):
            recipes.setdefault(path, []).append(recipe.strip())
    return flags, recipes


def kernel_paths(repo, old, new):
    paths = git(repo, "diff", "--name-only", "--no-renames", "-z", old, new, "--").split("\0")
    reached = [p for p in paths if p and kernel_source(p)]
    if "ds4/Makefile" in paths:
        old_flags, old_recipes = kernel_build_inputs(repo, old)
        new_flags, new_recipes = kernel_build_inputs(repo, new)
        if old_flags != new_flags:
            reached.append("ds4/Makefile")
        else:
            reached.extend(p for p in sorted(old_recipes.keys() | new_recipes.keys())
                           if old_recipes.get(p) != new_recipes.get(p))
    if "launcher/Makefile" in paths:
        old_launcher, new_launcher = launcher_engine_flags(repo, old), launcher_engine_flags(repo, new)
        if old_launcher is None or new_launcher is None or old_launcher != new_launcher:
            reached.append("launcher/Makefile")
    return reached


def own_family(path):
    return path.split("/", 3)[2] if path.startswith("ds4/models/") else None


def model_reached(paths, arch):
    family = gate_reach.family_of(arch)
    return any(own_family(p) in (None, family) for p in paths)


def family_present(repo, build, arch):
    family = gate_reach.family_of(arch)
    if not family:
        return False
    path = f"ds4/models/{family}"
    return git(repo, "ls-tree", "-d", "--name-only", build, "--", path) == path


def same_kernel_build(repo, build, target, arch):
    if tree(repo, build) == tree(repo, target):
        return True
    if family_present(repo, build, arch) != family_present(repo, target, arch):
        return False
    return not model_reached(kernel_paths(repo, build, target), arch)


def pinned_control(repo, model_id, arch, base):
    ref = f"refs/tags/quality-base/{model_id}"
    pin = commit(repo, ref, optional=True) if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model_id) else None
    error = ValueError(f"{model_id}: no independent new-family control pinned at {ref} on top of accepted main")
    if (not pin or pin == base or not gate_reach.family_of(arch)
            or family_present(repo, base, arch) or not family_present(repo, pin, arch)):
        raise error
    forks = git(repo, "merge-base", "--all", base, pin, optional=True)
    if not forks or len(forks.splitlines()) != 1:
        raise error
    fork = forks
    if fork != base and (fork not in git(repo, "rev-list", "--first-parent", base).splitlines()
                         or family_present(repo, fork, arch)
                         or model_reached(kernel_paths(repo, fork, base), arch)):
        raise error
    return pin


def control_build(repo, model_id, arch, installed_commit, main, merge_base):
    if not family_present(repo, main, arch):
        try:
            pin = pinned_control(repo, model_id, arch, main)
        except ValueError:
            pass
        else:
            same = tree(repo, installed_commit) == tree(repo, pin)
            if not same and not ancestor(repo, pin, installed_commit) and not family_present(repo, installed_commit, arch):
                raise baseline_error(arch, f"{model_id}: installed build does not descend from pinned control {pin[:9]}")
            return same, pin
    unchanged = not model_reached(kernel_paths(repo, merge_base, main), arch)
    return unchanged and tree(repo, installed_commit) == tree(repo, merge_base), merge_base


def bootstrap_source(repo, model, entry, releases, accepted):
    if "bootstrap" not in entry:
        return None
    base = obj(entry["bootstrap"]).get("main")
    if not sha(base) or base not in accepted:
        raise ValueError(f"{model['id']}: stored new-family control has no accepted main base")
    pin = pinned_control(repo, model["id"], arch_of(model), base)
    if pin != releases[entry["anchor"]]:
        raise ValueError(f"{model['id']}: quality-base pin moved since the immutable anchor was registered")
    return pin


def baseline_error(model, reason):
    family = gate_reach.family_of(model) or next((f for f in sorted(KNOWN_FAMILIES) if model.lower().startswith(f)), model)
    return ValueError(f"{family.upper()} quality baseline missing: {reason}")


def main_history(repo, main, *, first_parent=False):
    args = ["log", "--first-parent"] if first_parent else ["log"]
    return [line.split() for line in git(repo, *args, "--format=%H %T", main).splitlines()]


def bench_id(value):
    return isinstance(value, str) and BENCH_ID.fullmatch(value) is not None


def sha(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def obj(value):
    return value if isinstance(value, dict) else {}


def read_state(path, *, create=False):
    try:
        with open(path) as stream:
            state = json.load(stream)
    except FileNotFoundError:
        if create:
            return {"version": 1, "models": {}, "releases": {}, "pending": {}}
        raise ValueError(f"no verified quality baseline store at {path}; use `quality-gate.py record MODEL BENCHMARK_ID`") from None
    if not isinstance(state, dict) or state.get("version") != 1 or any(
            not isinstance(state.get(k), dict) for k in ("models", "releases", "pending")):
        raise ValueError(f"invalid quality baseline store at {path}")
    if any(not bench_id(bid) or not sha(release) for bid, release in state["releases"].items()):
        raise ValueError(f"invalid release pointers in {path}")
    for suites in state["models"].values():
        if not isinstance(suites, dict):
            raise ValueError(f"invalid model pointers in {path}")
        for pointers in suites.values():
            ids = obj(pointers).get("records")
            if (not isinstance(ids, list) or not ids or not all(bench_id(bid) for bid in ids)
                    or len(set(ids)) != len(ids) or not set(ids) <= state["releases"].keys()
                    or pointers.get("anchor") != ids[0]):
                raise ValueError(f"invalid anchor or score pointers in {path}")
    return state


@contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def write_state(path, state):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = stream.name
        try:
            json.dump(state, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


class Studio:
    def __init__(self, hosts, call):
        if hosts is None or call is None:
            sys.path.insert(0, os.fspath(REPO / "clients"))
            import jw
            try:
                if hosts is None:
                    hosts = {"studio": jw.studio()}
            except SystemExit as error:
                raise ValueError(str(error)) from None
            if call is None:
                call = jw.call
        self.host = hosts.get("studio")
        if not isinstance(self.host, str) or not self.host:
            raise ValueError("Studio host is unknown")
        self.call = call
        self.node = self.get("/peers").get("thisNode")
        if not isinstance(self.node, str) or not self.node:
            raise ValueError("Studio did not identify itself in /peers")
        rows = self.get("/models").get("models")
        if not isinstance(rows, list) or any(not isinstance(obj(m).get("id"), str) or not m["id"] for m in rows):
            raise ValueError("Studio did not provide a model registry")
        self.models = {m["id"]: m for m in rows}
        if len(self.models) != len(rows):
            raise ValueError("Studio registry contains duplicate model IDs")
        self.records = {}
        self.rows = None

    def get(self, path):
        status, result = self.call(self.host, path, method="GET", timeout=30, tries=1)
        if status != 200 or not isinstance(result, dict):
            raise ValueError(f"Studio GET {path} returned HTTP {status} without a usable object")
        return result

    def model(self, model_id):
        model = self.models.get(model_id)
        if not model or not arch_of(model):
            raise ValueError(f"{model_id}: Studio registry has no model entry with a GGUF architecture")
        return model

    def detail(self, bid):
        if not bench_id(bid):
            raise ValueError(f"invalid Benchmark ID {bid!r}")
        if bid not in self.records:
            detail = self.get(f"/bench/results/{bid}")
            if obj(detail.get("summary")).get("id") != bid:
                raise ValueError(f"Studio returned a different Benchmark than {bid}")
            self.records[bid] = detail
        return self.records[bid]

    def summaries(self):
        if self.rows is None:
            self.rows = self.get("/bench/results").get("results")
            if not isinstance(self.rows, list) or any(not isinstance(row, dict) for row in self.rows):
                raise ValueError("Studio GET /bench/results did not provide Benchmark history")
        return self.rows


def arch_of(model):
    arch = obj(model.get("gguf")).get("arch")
    return arch if isinstance(arch, str) and arch else None


def raw_build(detail):
    machines = detail.get("machines")
    if isinstance(machines, list) and len(machines) == 1:
        return obj(obj(machines[0]).get("build")).get("git")
    return None


def captured_commit(repo, build):
    match = BUILD.fullmatch(build) if isinstance(build, str) else None
    if not match:
        raise ValueError("Benchmark lacks a clean Studio supervisor build SHA")
    resolved = commit(repo, match[1], optional=True)
    if not resolved:
        raise ValueError(f"Benchmark's clean Studio build {build} is not an unambiguous local commit")
    return resolved


def captured_detail_commit(repo, detail, *, allow_pair=False):
    machines = detail.get("machines")
    strategy = obj(detail.get("summary")).get("strategy")
    if allow_pair and strategy == "tensor":
        if not isinstance(machines, list) or len(machines) < 2:
            raise ValueError("tensor Benchmark lacks clean machine build SHAs")
        builds = [captured_commit(repo, obj(obj(m).get("build")).get("git")) for m in machines]
        if len(set(builds)) != 1:
            raise ValueError("tensor Benchmark machines ran different supervisor build SHAs")
        return builds[0]
    return captured_commit(repo, raw_build(detail))


@lru_cache(maxsize=128)
def suite_at(repo, build, arch):
    return official_suite(repo, build, arch)


def matched_score(repo, studio, model, bid, want, *, allow_pair=False):
    detail = studio.detail(bid)
    build = captured_detail_commit(repo, detail, allow_pair=allow_pair)
    actual = suite_at(repo, build, arch_of(model))
    if actual.key != want.key:
        raise ValueError(f"{bid}: official suite differs from {want.id} on {want.build[:9]}")
    return read_score(detail, model, actual, studio.node, allow_pair=allow_pair)


def accepted_score(repo, studio, model, bid, want, releases, accepted, *, allow_pair=False):
    release = releases[bid]
    if release not in accepted:
        raise ValueError(f"{bid}: {release[:9]} is not on accepted main history")
    score = matched_score(repo, studio, model, bid, want, allow_pair=allow_pair)
    if tree(repo, score.build) != accepted[release] and not same_kernel_build(repo, score.build, release, arch_of(model)):
        raise ValueError(f"{bid}: captured build is not the tree of accepted main {release[:9]}")
    return score


def baseline_pair(repo, studio, model, target, suite, state, accepted, *, allow_pair=False):
    mid, arch = model["id"], arch_of(model)
    entry = state["models"].get(mid, {}).get(suite.baseline_id)
    if entry is None:
        raise ValueError(f"{mid}: no accepted baseline for official suite {suite.id}; record a verified pre-change Studio Benchmark on main")
    releases = state["releases"]
    anchor_id = entry["anchor"]
    pin = bootstrap_source(repo, model, entry, releases, accepted)
    if pin:
        accepted = {**accepted, pin: tree(repo, pin)}
    anchor = accepted_score(repo, studio, model, anchor_id, suite, releases, accepted, allow_pair=allow_pair)
    for bid in reversed(entry["records"]):
        release = releases[bid]
        if release not in accepted:
            raise ValueError(f"{bid}: stored release {release[:9]} is not on accepted main history")
        if not ancestor(repo, release, target) and tree(repo, target) != accepted[release]:
            continue
        if model_reached(kernel_paths(repo, release, target), arch):
            break
        previous = anchor if bid == anchor_id else accepted_score(repo, studio, model, bid, suite, releases, accepted, allow_pair=allow_pair)
        if config_diff(anchor.config, previous.config, arch=arch, min_ctx=suite.context) or (bid != anchor_id and previous.started_at < anchor.ended_at):
            raise ValueError(f"{mid}: previous score {bid} does not match the immutable anchor's configuration or time order")
        return anchor, previous
    raise ValueError(f"{mid}: no accepted unchanged baseline reaches build {target[:9]} for {suite.id}; the stored score predates a relevant change or uses a different tree")


def baseline(model_id, build=None, *, repo=REPO, store=STORE, refs=REFS, hosts=None, call=None):
    if build is not None and not sha(build):
        raise ValueError("--build must name a clean build SHA")
    target = commit(repo, build or MAIN)
    main = commit(repo, MAIN)
    try:
        state = read_state(store)
        if model_id not in state["models"]:
            raise ValueError(f"{model_id}: no accepted quality baseline; use `quality-gate.py record MODEL BENCHMARK_ID` with an unchanged main build or a pinned new-family control")
        studio = Studio(hosts, call)
        model = studio.model(model_id)
        suite = suite_at(repo, target, arch_of(model))
        allow_pair = model_id in pair_only_ids(refs)
        anchor, previous = baseline_pair(repo, studio, model, target, suite, state, dict(main_history(repo, main)), allow_pair=allow_pair)
    except ValueError as error:
        raise baseline_error(model_id, error) from error
    print(f"PASS {model_id} {suite.id} at {target[:9]}: verified previous Benchmark {previous.id} ({previous.build[:9]}), immutable anchor {anchor.id}")


def person_accepts_reanchor(model_id, old_anchor, new_anchor, suite_id, build, reason):
    if os.environ.get("QD2_JOB") or not sys.stdin.isatty():
        return False
    print(
        f"Re-anchor {model_id} ({suite_id}): {old_anchor} -> {new_anchor} "
        f"from clean main {build[:9]}\n  reason: {reason}",
        flush=True,
    )
    try:
        return input(f"Type {model_id} to replace its quality anchor: ").strip() == model_id
    except EOFError:
        return False


def _verify_record_target(model_id, benchmark_id, *, repo, refs, hosts, call, allow_bootstrap=True):
    main = commit(repo, MAIN)
    studio = Studio(hosts, call)
    model = studio.model(model_id)
    allow_pair = model_id in pair_only_ids(refs)
    build = captured_detail_commit(repo, studio.detail(benchmark_id), allow_pair=allow_pair)
    build_tree = tree(repo, build)
    release = next((rev for rev, root in main_history(repo, main) if root == build_tree), None)
    arch = arch_of(model)
    bootstrap = None
    if release is None:
        if not allow_bootstrap:
            raise ValueError(f"{benchmark_id}: build {build[:9]} is not a clean tree on accepted main")
        try:
            release = pinned_control(repo, model_id, arch, main)
        except ValueError as error:
            raise ValueError(f"{benchmark_id}: build {build[:9]} is not a clean tree on accepted main; {error}") from error
        if tree(repo, release) != build_tree:
            raise ValueError(f"{benchmark_id}: build {build[:9]} differs from the independent new-family control {release[:9]}; cannot seed from a candidate")
        bootstrap = {"main": main}
    elif model_reached(kernel_paths(repo, release, main), arch):
        raise ValueError(f"{benchmark_id}: {model_id} changed between accepted {release[:9]} and main {main[:9]}; record the unchanged released build")
    suite = suite_at(repo, release if bootstrap else main, arch)
    score = matched_score(repo, studio, model, benchmark_id, suite, allow_pair=allow_pair)
    return main, build, release, bootstrap, suite, score


def record(model_id, benchmark_id, *, repo=REPO, store=STORE, refs=REFS, hosts=None, call=None):
    main, build, release, bootstrap, suite, score = _verify_record_target(
        model_id, benchmark_id, repo=repo, refs=refs, hosts=hosts, call=call, allow_bootstrap=True,
    )
    with locked(store):
        if commit(repo, MAIN) != main:
            raise ValueError("main moved during quality baseline verification; start again")
        state = read_state(store, create=True)
        suites = state["models"].setdefault(model_id, {})
        key = suite.baseline_id
        legacy_only = key != suite.id and suites.keys() == {suite.id}
        if suites and key not in suites and not legacy_only:
            raise ValueError(f"{model_id}: {key} cannot replace the immutable registered suite {next(iter(suites))}")
        if key in suites:
            if suites[key]["anchor"] != score.id:
                raise ValueError(f"{model_id}: {key} already has immutable anchor {suites[key]['anchor']}; only a verified landing can advance previous")
        else:
            if score.id in state["releases"]:
                raise ValueError(f"Benchmark {score.id} is already bound to a baseline")
            suites[key] = {"anchor": score.id, "records": [score.id]}
            if bootstrap:
                suites[key]["bootstrap"] = bootstrap
            state["releases"][score.id] = release
            write_state(store, state)
    source = f"pinned control {release[:9]} on main {main[:9]}" if bootstrap else f"main {release[:9]}"
    print(f"PASS {model_id} {suite.id}: accepted immutable anchor {score.id} from {build[:9]} ({source})")


def reanchor(model_id, benchmark_id, reason, *, repo=REPO, store=STORE, refs=REFS, hosts=None, call=None, confirm=None):
    reason = (reason or "").strip()
    if not reason:
        raise ValueError("--reason must explain why the model's quality anchor is being replaced")
    if os.environ.get("QD2_JOB"):
        raise ValueError("reanchor is interactive-only and cannot run inside a queue job")
    main, build, release, _, suite, score = _verify_record_target(
        model_id, benchmark_id, repo=repo, refs=refs, hosts=hosts, call=call, allow_bootstrap=False,
    )
    key = suite.baseline_id
    state = read_state(store)
    suites = state["models"].get(model_id)
    if not isinstance(suites, dict) or key not in suites:
        raise ValueError(f"{model_id}: {key} has no stored anchor yet; use `quality-gate.py record {model_id} {benchmark_id}`")
    old_anchor = suites[key]["anchor"]
    if old_anchor == score.id:
        print(f"PASS {model_id} {suite.id}: already anchored at {score.id}")
        return
    if score.id in state["releases"]:
        raise ValueError(f"Benchmark {score.id} is already bound to a baseline")
    accepter = confirm if confirm is not None else person_accepts_reanchor
    if not accepter(model_id, old_anchor, score.id, suite.id, build, reason):
        raise ValueError(f"{model_id}: operator approval requires a person at a terminal typing {model_id}")
    with locked(store):
        if commit(repo, MAIN) != main:
            raise ValueError("main moved during quality baseline verification; start again")
        state = read_state(store)
        suites = state["models"].get(model_id)
        if not isinstance(suites, dict) or key not in suites or suites[key]["anchor"] != old_anchor:
            raise ValueError(f"{model_id}: stored anchor changed during confirmation; start again")
        if score.id in state["releases"]:
            raise ValueError(f"Benchmark {score.id} is already bound to a baseline")
        prior = suites[key].setdefault("priorAnchors", [])
        if not isinstance(prior, list):
            prior = []
            suites[key]["priorAnchors"] = prior
        prior.append({
            "anchor": old_anchor,
            "records": list(suites[key]["records"]),
            "replacedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "reason": reason,
        })
        suites[key]["anchor"] = score.id
        suites[key]["records"] = [score.id]
        suites[key].pop("bootstrap", None)
        state["releases"][score.id] = release
        for tip in list(state["pending"]):
            if model_id in obj(obj(state["pending"][tip]).get("models")):
                del state["pending"][tip]
        write_state(store, state)
    print(f"PASS {model_id} {suite.id}: re-anchored {old_anchor} -> {score.id} from {build[:9]} (main {release[:9]}; reason: {reason})")


def reference_ids(refs):
    refs = list(refs)
    models = set()
    for index, path in enumerate(refs):
        try:
            with open(path) as stream:
                data = json.load(stream)
        except FileNotFoundError:
            continue
        if not isinstance(data, dict):
            raise ValueError(f"cannot determine gate models from {path}")
        if index == 0:
            models.update(key.partition(":")[0] for key in data)
        else:
            models.update(mid for mid, policy in data.items() if not obj(policy).get("pairOnly"))
    return models


def pair_only_ids(refs):
    refs = list(refs)
    models = set()
    for path in refs[1:]:
        try:
            with open(path) as stream:
                data = json.load(stream)
        except FileNotFoundError:
            continue
        if not isinstance(data, dict):
            raise ValueError(f"cannot determine gate models from {path}")
        models.update(mid for mid, policy in data.items() if obj(policy).get("pairOnly"))
    return models


def source_families(repo, old, new, paths):
    families = {own_family(p) for p in paths}
    if None in families:
        for rev in (old, new):
            folders = git(repo, "ls-tree", "-dr", "--name-only", rev, "--", "ds4/models")
            families.update(own_family(p) for p in folders.splitlines() if p.count("/") == 2)
    families.difference_update(NONRELEASE_DIRS)
    unknown = families - KNOWN_FAMILIES - {None}
    if unknown:
        raise ValueError(f"unknown quality reach for model family {', '.join(sorted(unknown))}; add architecture and official suite coverage")
    return families


def affected_models(families, studio, state, refs):
    if None in families:
        families = families - {None}
        families.update(gate_reach.family_of(arch_of(m)) for m in studio.models.values()
                        if arch_of(m) not in PARKED_ARCHES and gate_reach.family_of(arch_of(m)) in RELEASE_FAMILIES)
    if not families:
        raise ValueError("kernel change has no determinable quality family reach")
    reference_rows = {}
    for mid in sorted(reference_ids(refs)):
        try:
            model = studio.model(mid)
        except ValueError as error:
            raise baseline_error(mid, error) from error
        arch = arch_of(model)
        if arch in PARKED_ARCHES:
            continue
        if not gate_reach.family_of(arch):
            raise ValueError(f"{mid}: unknown quality reach for Studio GGUF architecture {arch}")
        reference_rows[mid] = model
    pair_rows = {}
    for mid in sorted(pair_only_ids(refs)):
        if mid not in studio.models:
            continue
        model = studio.model(mid)
        arch = arch_of(model)
        if arch in PARKED_ARCHES or not gate_reach.family_of(arch):
            continue
        pair_rows[mid] = model
    selected = []
    for family in sorted(families):
        registered = [m for m in studio.models.values() if gate_reach.family_of(arch_of(m)) == family
                      and arch_of(m) not in PARKED_ARCHES]
        picks = [m for m in registered if m["id"] in reference_rows]
        picks = picks or [m for m in registered if m["id"] in state["models"]]
        picks = picks or [m for m in registered if m["id"] in pair_rows]
        if not picks:
            available = [m for m in registered if m.get("onDisk") is True and not m.get("sliced") and not m.get("blend")]
            if len(available) != 1:
                raise baseline_error(family, f"{family}: no unambiguous released Studio gate model; register the official baseline for its reference model")
            picks = available
        selected.extend(sorted(picks, key=lambda m: m["id"]))
    return selected


def revision_points(repo, main, tip, mode, paths):
    if mode == "exact":
        return [(tip, paths)]
    points = []
    last = main
    for line in git(repo, "rev-list", "--first-parent", "--reverse", "--parents", f"{main}..{tip}").splitlines():
        if len(line.split()) != 2:
            raise ValueError("budget mode cannot attribute merge commits; split the change or provide a linear history with an official score per kernel revision")
        rev, parent = line.split()
        if parent != last:
            raise ValueError("budget mode needs a linear history based directly on main")
        changed = kernel_paths(repo, parent, rev)
        if changed:
            points.append((rev, changed))
        last = rev
    return points


def summary_matches(row, studio, model, suite, since, *, allow_pair=False):
    started = row.get("startedAt")
    intel = row.get("intelligence")
    strategy = row.get("strategy")
    return (row.get("modelId") == model["id"] and row.get("status") == "done"
            and row.get("ranOnNode") == studio.node
            and (strategy == "single" or (allow_pair and strategy == "tensor"))
            and type(started) in (int, float) and math.isfinite(started) and started >= since
            and bench_id(row.get("id")) and isinstance(intel, list) and any(
                obj(test).get("set") == suite.id and test.get("kind") == "score"
                and test.get("asked") == test.get("of") == len(suite.case_ids) for test in intel))


def candidate_score(repo, studio, model, revision, suite, since, explicit, anchor_config=None, *, allow_pair=False):
    arch = arch_of(model)
    listed = studio.summaries()
    explicit_set = set(explicit)
    rows = {row["id"]: row for row in listed if summary_matches(row, studio, model, suite, since, allow_pair=allow_pair)}
    rows.update({bid: obj(studio.detail(bid).get("summary")) for bid in explicit})
    rejected = []
    ordered = sorted(
        rows.items(),
        key=lambda item: (
            0 if item[0] in explicit_set else 1,
            -(item[1].get("startedAt") if type(item[1].get("startedAt")) in (float, int) else -math.inf),
            item[0],
        ),
    )
    for bid, row in ordered:
        if not summary_matches(row, studio, model, suite, since, allow_pair=allow_pair):
            continue
        builds = row.get("builds")
        try:
            if isinstance(builds, list) and builds:
                if not allow_pair and len(builds) != 1:
                    continue
                if any(not same_kernel_build(repo, captured_commit(repo, b), revision, arch) for b in builds):
                    continue
            detail = studio.detail(bid)
            build = captured_detail_commit(repo, detail, allow_pair=allow_pair)
            if not same_kernel_build(repo, build, revision, arch):
                continue
            score = matched_score(repo, studio, model, bid, suite, allow_pair=allow_pair)
            if score.started_at < since:
                continue
            if anchor_config is not None:
                diff = config_diff(anchor_config, score.config, arch=arch, min_ctx=suite.context)
                if diff:
                    rejected.append(f"{bid}: anchor and candidate model or configuration differ ({diff})")
                    continue
            return score
        except ValueError as error:
            rejected.append(f"{bid}: {error}")
    reason = f"; rejected {rejected[0]}" if rejected else ""
    history = "; use --benchmark ID for a Benchmark outside the capped index" if len(listed) >= 512 else ""
    raise ValueError(f"{model['id']}: no fresh complete official {suite.id} Studio Benchmark at exact candidate tree {revision[:9]}{reason}{history}")


def check(branch, mode="exact", *, repo=REPO, store=STORE, refs=REFS, hosts=None, call=None,
          benchmark_ids=(), prepare=False, baseline_only=False):
    if mode not in ("exact", "budget"):
        raise ValueError("quality mode must be exact or budget")
    benchmark_ids = tuple(benchmark_ids)
    if baseline_only and (prepare or benchmark_ids):
        raise ValueError("--baseline-only cannot be combined with --prepare or --benchmark")
    if any(not bench_id(bid) for bid in benchmark_ids):
        raise ValueError("invalid --benchmark ID")
    main, tip = commit(repo, MAIN), commit(repo, branch)
    if not ancestor(repo, main, tip):
        raise ValueError(f"{branch} must be based on current main {main[:9]} before checking quality")
    paths = kernel_paths(repo, main, tip)
    if not paths:
        print("PASS quality gate: no kernel changes")
        return
    families = source_families(repo, main, tip, paths)
    point_cache = {}
    try:
        state = read_state(store)
    except ValueError as error:
        labels = ", ".join(f"{f.upper()} quality baseline missing" for f in sorted(families - {None}))
        raise ValueError(f"{labels}: {error}" if labels else str(error)) from error
    studio = Studio(hosts, call)
    models = affected_models(families, studio, state, refs)
    pair_only = pair_only_ids(refs)
    accepted = dict(main_history(repo, main))
    verified = {}
    for model in models:
        mid, arch = model["id"], arch_of(model)
        allow_pair = mid in pair_only
        control = main
        try:
            end_suite = suite_at(repo, tip, arch)
            entry = state["models"].get(mid, {}).get(end_suite.baseline_id, {})
            if "bootstrap" in entry and not family_present(repo, main, arch):
                control = bootstrap_source(repo, model, entry, state["releases"], accepted)
                pinned_control(repo, mid, arch, main)
                if (not family_present(repo, tip, arch) or tree(repo, control) == tree(repo, tip)
                        or not model_reached(kernel_paths(repo, control, tip), arch)):
                    raise ValueError(f"{mid}: candidate must introduce {mid} with a separate kernel change against the independent new-family control {control[:9]}")
            base_suite = suite_at(repo, control, arch)
            if base_suite.key != end_suite.key:
                raise ValueError(f"{mid}: the official suite changes between control and candidate; no comparable pre-change baseline")
            anchor, previous = baseline_pair(repo, studio, model, control, base_suite, state, accepted, allow_pair=allow_pair)
        except ValueError as error:
            raise baseline_error(arch, error) from error
        if baseline_only:
            print(f"PASS {mid} {end_suite.id}: verified previous Benchmark {previous.id} ({previous.build[:9]}), immutable anchor {anchor.id}")
            continue
        accepted_previous = previous.id
        if control not in point_cache:
            point_cache[control] = (
                [(tip, kernel_paths(repo, control, tip))] if control != main
                else revision_points(repo, control, tip, mode, paths)
            )
        revisions = [rev for rev, changed in point_cache[control] if model_reached(changed, arch)]
        if not revisions:
            raise ValueError(f"{mid}: cannot attribute kernel changes to the candidate")
        revisions[-1] = tip
        for rev in revisions:
            suite = suite_at(repo, rev, arch)
            if suite.key != base_suite.key:
                raise ValueError(f"{mid}: official suite at {rev[:9]} does not match the accepted baseline")
            try:
                score = candidate_score(repo, studio, model, rev, suite, max(anchor.ended_at, previous.ended_at),
                                        benchmark_ids, anchor.config, allow_pair=allow_pair)
                compare(anchor, previous, score, mode)
            except ValueError as error:
                if mode == "budget" and len(revisions) > 1:
                    raise ValueError(f"budget mode needs separate matched evidence per kernel revision; split the change or provide intermediate Benchmark IDs: {error}") from error
                raise
            previous = score
        verified[mid] = {"suite": end_suite.baseline_id, "anchor": anchor.id, "previous": accepted_previous,
                         "candidate": score.id}
    if commit(repo, MAIN) != main or commit(repo, branch) != tip:
        raise ValueError("main or candidate moved during quality verification; start again")
    if baseline_only:
        return
    if prepare:
        with locked(store):
            if read_state(store) != state:
                raise ValueError("quality baseline store changed during verification; start again")
            state["pending"][tip] = {"base": main, "tree": tree(repo, tip), "models": verified}
            write_state(store, state)
    print(f"PASS quality {mode} at {tip[:9]} for {', '.join(sorted(verified))}")


def accept(branch, *, repo=REPO, store=STORE):
    tip = commit(repo, branch)
    tip_tree = tree(repo, tip)
    history = main_history(repo, commit(repo, MAIN), first_parent=True)
    landed = next(((row[0], history[i + 1][0]) for i, row in enumerate(history[:-1]) if row[1] == tip_tree), None)
    if landed is None:
        raise ValueError(f"{tip[:9]}: exact candidate tree has not landed on main")
    release, base = landed
    if not kernel_paths(repo, base, release):
        return
    with locked(store):
        state = read_state(store)
        pending = state["pending"].get(tip)
        if pending is None:
            if obj(state.get("landed")).get(tip) == release:
                return
            raise ValueError(f"{tip[:9]}: landing has no prepared quality evidence; previous baseline not advanced")
        if not isinstance(pending, dict) or pending.get("base") != base or pending.get("tree") != tip_tree:
            raise ValueError(f"{tip[:9]}: prepared quality evidence does not match the landed tree and its parent")
        models = pending.get("models")
        if not isinstance(models, dict) or not models:
            raise ValueError(f"{tip[:9]}: landing has no prepared model Benchmarks")
        for mid, proof in models.items():
            suite = obj(proof).get("suite")
            entry = state["models"].get(mid, {}).get(suite) if isinstance(suite, str) else None
            bid = obj(proof).get("candidate")
            if not entry or entry["anchor"] != proof.get("anchor") or entry["records"][-1] != proof.get("previous"):
                raise ValueError(f"{mid}: accepted quality baseline changed after verification")
            if not bench_id(bid) or bid in state["releases"]:
                raise ValueError(f"{mid}: prepared candidate Benchmark is invalid or already accepted")
            entry["records"].append(bid)
            state["releases"][bid] = release
        del state["pending"][tip]
        state.setdefault("landed", {})[tip] = release
        write_state(store, state)
    print(f"PASS advanced previous quality baselines to accepted main {release[:9]}")


INI_SKIP_KEYS = frozenset({
    "rev", "name", "title", "model", "vision", "spec_prefill_model",
    "mtp", "mtp_model", "mtp_draft", "dflash", "dspark",
})
SCORE_DISABLE_DRAFTER = {"ergo": "dspark", "deepseek4": "dspark", "muse-spark": "dflash"}
PAIR_SCORE_LAUNCH_CTX = {"ergo": "65536"}
PAIR_SCORE_WORKER_GUARD = {"ergo": "aggressive"}
INI_TRANSIENT_KEYS = frozenset({"extra_env", "extra_args"})
INI_TO_MODEL_KEY = {
    "spec_prefill": "specPrefill",
    "spec_prefill_draft_ctx": "specPrefillDraftCtx",
    "spec_prefill_min_bytes": "specPrefillMinBytes",
    "mtp_draft": "mtpDraft",
    "prefill_chunk": "prefillChunk",
    "batched_session": "batchedSession",
    "warm_weights": "warmWeights",
    "ssd_streaming": "ssdStreaming",
    "ssd_streaming_cache_experts": "ssdStreamingCacheExperts",
    "ssd_streaming_full_layers": "ssdStreamingFullLayers",
    "extra_args": "extraArgs",
    "extra_env": "extraEnv",
    "max_tokens": "maxTokens",
    "ngram_tables": "ngramTables",
    "tensor_parallel": "tensorParallel",
}


def parse_entry_ini(text):
    if not isinstance(text, str):
        return {}
    lines = text.splitlines()
    out = {}
    for line in lines[1:] if lines and lines[0].startswith("[") else lines:
        if " = " in line:
            k, _, v = line.partition(" = ")
            out[k.strip()] = v.strip()
    return out


def norm_setting(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:g}"
    text = str(value).strip()
    if text in ("true", "false"):
        return text
    try:
        num = float(text)
    except ValueError:
        return text
    if math.isfinite(num) and re.fullmatch(r"-?(?:\d+(?:\.\d*)?|\.\d+)", text):
        return str(int(num)) if num.is_integer() else f"{num:g}"
    return text


def typed_setting(text):
    if text == "true":
        return True
    if text == "false":
        return False
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    try:
        num = float(text)
        if math.isfinite(num):
            return num
    except ValueError:
        pass
    return text


TP_PIN_FLAGS = (
    ("--tp-expert-shares", "tpShares"),
    ("--tp-dense-shares", "tpDenseShares"),
    ("--tp-prefill-expert-shares", "tpPrefillShares"),
    ("--tp-prefill-dense-shares", "tpPrefillDenseShares"),
    ("--tp-prefill-rows-shares", "tpPrefillRowsShares"),
    ("--tp-expert-windows", "tpWindows"),
)


def argv_value(argv, flag):
    if not isinstance(argv, list):
        return None
    for index, word in enumerate(argv):
        if word == flag and index + 1 < len(argv):
            return argv[index + 1]
        if isinstance(word, str) and word.startswith(flag + "="):
            return word.split("=", 1)[1]
    return None


def anchor_leader_machine(anchor_detail):
    machines = anchor_detail.get("machines")
    if not isinstance(machines, list) or not machines:
        return {}
    return next((obj(m) for m in machines if obj(m).get("leads") is True), obj(machines[0]))


def anchor_tp_pins(anchor_detail):
    anchor_launch = obj(anchor_detail.get("launch"))
    leader_argv = obj(anchor_leader_machine(anchor_detail).get("instance")).get("launch")
    pins = {}
    for flag, key in TP_PIN_FLAGS:
        value = argv_value(leader_argv, flag) or anchor_launch.get(key)
        if isinstance(value, str) and value:
            pins[key] = value
    transport = argv_value(leader_argv, "--transport") or anchor_launch.get("transport") or "auto"
    listen = anchor_launch.get("listen") or "0.0.0.0 9911"
    return pins, transport, listen


def pos_int_str(value):
    return int(value) if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value) else None


def check_arm_matches_anchor(anchor_detail, model, body, arm_settings=None):
    diffs = []
    mid = model["id"]
    anchor_strategy = obj(anchor_detail.get("summary")).get("strategy") or "single"
    arm_strategy = body.get("strategy") or "single"
    if arm_strategy != anchor_strategy:
        diffs.append(f"strategy: arm={arm_strategy!r} != anchor={anchor_strategy!r}")
    anchor_launch = obj(anchor_detail.get("launch"))
    arm_launch = obj(body.get("launch"))
    anchor_ctx = str(anchor_launch.get("ctx", ""))
    arm_ctx = str(arm_launch.get("ctx", ""))
    allowed_pair_ctx = PAIR_SCORE_LAUNCH_CTX.get(arch_of(model)) if anchor_strategy == "tensor" else None
    anchor_ctx_n = pos_int_str(anchor_ctx)
    arm_ctx_n = pos_int_str(arm_ctx)
    ctx_ok = (
        not anchor_ctx
        or arm_ctx == anchor_ctx
        or (
            allowed_pair_ctx is not None
            and arm_ctx == allowed_pair_ctx
            and anchor_ctx_n is not None
            and arm_ctx_n is not None
            and arm_ctx_n <= anchor_ctx_n
        )
    )
    if not ctx_ok:
        diffs.append(f"ctx: arm={arm_ctx!r} != anchor={anchor_ctx!r}")
    if arm_launch.get("batchedSessions") != 1:
        diffs.append(f"batchedSessions: arm={arm_launch.get('batchedSessions')!r} != anchor=1")
    if anchor_strategy == "tensor":
        anchor_machines = anchor_detail.get("machines") or []
        arm_machines = body.get("machines") or []
        if len(arm_machines) != len(anchor_machines):
            diffs.append(f"machines: arm={len(arm_machines)} != anchor={len(anchor_machines)}")
        pins, _, _ = anchor_tp_pins(anchor_detail)
        for _, key in TP_PIN_FLAGS:
            want_pin = pins.get(key, "")
            got_pin = str(arm_launch.get(key) or "")
            if got_pin != want_pin:
                diffs.append(f"{key}: arm={got_pin!r} != anchor={want_pin!r}")
    anchor_entry = parse_entry_ini(anchor_detail.get("entry"))
    overrides = obj(obj(arm_settings).get(mid))
    if "ssdStreaming" in arm_launch and "ssd_streaming" in anchor_entry:
        want_ssd = anchor_entry["ssd_streaming"] in ("true", "1")
        if bool(arm_launch["ssdStreaming"]) != want_ssd:
            diffs.append(f"launch.ssdStreaming: arm={bool(arm_launch['ssdStreaming'])} != anchor={want_ssd}")
    keys = set(anchor_entry) | set(INI_TRANSIENT_KEYS)
    for ini_k in sorted(keys - INI_SKIP_KEYS):
        model_k = INI_TO_MODEL_KEY.get(ini_k, ini_k)
        want = norm_setting(anchor_entry.get(ini_k, ""))
        if model_k in overrides:
            got = norm_setting(overrides[model_k])
        elif ini_k in overrides:
            got = norm_setting(overrides[ini_k])
        else:
            got = norm_setting(model.get(model_k))
        if got != want:
            diffs.append(f"{model_k}: arm={got!r} != anchor={want!r}")
    return diffs


def studio_machine_row(studio, anchor_detail):
    first = anchor_leader_machine(anchor_detail)
    sup = {}
    try:
        sup = studio.get("/supervisor")
    except ValueError:
        pass
    host = sup.get("apiHost") or first.get("host") or studio.host
    name = obj(sup.get("node")).get("friendlyName") or first.get("name") or "Studio"
    port = first.get("port") if isinstance(first.get("port"), int) and first.get("port") > 0 else 8000
    return {"nodeId": studio.node, "name": name, "host": host, "port": port}


def tensor_machine_rows(studio, anchor_detail):
    leader = studio_machine_row(studio, anchor_detail)
    peers = {}
    try:
        for row in studio.get("/peers").get("peers") or []:
            if isinstance(row, dict) and row.get("nodeId"):
                peers[row["nodeId"]] = row
    except ValueError:
        pass
    workers = []
    for machine in anchor_detail.get("machines") or []:
        m = obj(machine)
        if m.get("leads") is True:
            continue
        nid = m.get("nodeId")
        live = obj(peers.get(nid))
        host = obj(live.get("route")).get("addr") or live.get("ip") or m.get("host")
        port = live.get("port") if isinstance(live.get("port"), int) and live.get("port") > 0 else m.get("port", 8000)
        name = live.get("name") or m.get("name") or host
        rank_raw = argv_value(obj(m.get("instance")).get("launch"), "--tp-rank")
        rank = int(rank_raw) if isinstance(rank_raw, str) and rank_raw.isdigit() else 999
        workers.append((rank, {"nodeId": nid, "name": name, "host": host, "port": port}))
    workers.sort(key=lambda item: (item[0], item[1].get("nodeId") or ""))
    return [leader, *(row for _, row in workers)]


def write_arms(branch, out_dir, *, models=(), changed_since=None, repo=REPO, store=STORE, refs=REFS, hosts=None, call=None):
    main, tip = commit(repo, MAIN), commit(repo, branch)
    if not ancestor(repo, main, tip):
        raise ValueError(f"{branch} must be based on current main {main[:9]} before writing quality arms")
    if models and changed_since:
        raise ValueError("--model cannot be combined with --changed-since")
    state = read_state(store)
    studio = Studio(hosts, call)
    if models:
        selected = [studio.model(mid) for mid in models]
    else:
        base = commit(repo, changed_since) if changed_since else main
        paths = kernel_paths(repo, base, tip)
        if not paths:
            if changed_since:
                raise ValueError(f"{branch} has no kernel changes since {base[:9]}; no quality arms need rerunning")
            raise ValueError(f"{branch} has no kernel changes; pass --model ID to generate quality arms anyway")
        families = source_families(repo, base, tip, paths)
        selected = affected_models(families, studio, state, refs)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    arms = []
    for model in selected:
        mid, arch = model["id"], arch_of(model)
        suite = suite_at(repo, tip, arch)
        entry = state["models"].get(mid, {}).get(suite.baseline_id)
        if not entry or not entry.get("anchor"):
            raise baseline_error(arch, f"{mid}: no registered immutable anchor for {suite.baseline_id}")
        anchor_id = entry["anchor"]
        anchor_detail = studio.detail(anchor_id)
        anchor_strategy = obj(anchor_detail.get("summary")).get("strategy") or "single"
        anchor_launch = obj(anchor_detail.get("launch"))
        anchor_ctx = str(anchor_launch.get("ctx") or suite.context)
        launch_ctx = anchor_ctx
        if anchor_strategy == "tensor":
            pair_ctx = PAIR_SCORE_LAUNCH_CTX.get(arch)
            pair_ctx_n = pos_int_str(pair_ctx)
            anchor_ctx_n = pos_int_str(anchor_ctx)
            if pair_ctx_n is not None and anchor_ctx_n is not None and suite.context <= pair_ctx_n <= anchor_ctx_n:
                launch_ctx = pair_ctx
        anchor_entry = parse_entry_ini(anchor_detail.get("entry"))
        ssd_streaming = anchor_entry.get("ssd_streaming", "false") in ("true", "1")
        if anchor_strategy == "tensor":
            machines = tensor_machine_rows(studio, anchor_detail)
            pins, transport, listen = anchor_tp_pins(anchor_detail)
            launch = {
                "modelId": mid,
                "role": "coordinator",
                "coordinator": "",
                "listen": listen,
                "tensorParallel": True,
                "transport": transport,
                "tpWorkers": len(machines),
                "workers": [
                    {
                        "host": wm["host"],
                        "port": wm["port"],
                        "node": wm["nodeId"],
                        "modelId": mid,
                        "role": "worker",
                        "tensorParallel": True,
                        "transport": transport,
                    }
                    for wm in machines[1:]
                ],
                "ctx": launch_ctx,
                "batchedSessions": 1,
                "ssdStreaming": ssd_streaming,
            }
            launch.update(pins)
            body = {
                "modelId": mid,
                "strategy": "tensor",
                "blend": None,
                "launch": launch,
                "leader": machines[0],
                "machines": machines,
                "plan": None,
                "performance": None,
                "intelligence": {"sets": {suite.id: len(suite.case_ids)}, "thinking": False},
            }
        else:
            machine = studio_machine_row(studio, anchor_detail)
            body = {
                "modelId": mid,
                "strategy": "single",
                "blend": None,
                "launch": {
                    "modelId": mid,
                    "ctx": launch_ctx,
                    "batchedSessions": 1,
                    "ssdStreaming": ssd_streaming,
                },
                "leader": machine,
                "machines": [machine],
                "plan": None,
                "performance": None,
                "intelligence": {"sets": {suite.id: len(suite.case_ids)}, "thinking": False},
            }
        overrides = {}
        for ini_k in sorted(set(anchor_entry) - INI_SKIP_KEYS - INI_TRANSIENT_KEYS):
            model_k = INI_TO_MODEL_KEY.get(ini_k, ini_k)
            want = norm_setting(anchor_entry[ini_k])
            have = norm_setting(model.get(model_k))
            if have != want:
                overrides[model_k] = typed_setting(want)
        drafter_key = SCORE_DISABLE_DRAFTER.get(arch)
        if drafter_key:
            overrides[drafter_key] = False
        body_name = f"{mid}-official.json"
        with open(out_path / body_name, "w") as stream:
            json.dump(body, stream, indent=2)
            stream.write("\n")
        arm = {"label": f"{mid}-{suite.id}", "body": body_name, "timeout": 36000}
        if overrides:
            arm["settings"] = {mid: overrides}
        worker_guard = PAIR_SCORE_WORKER_GUARD.get(arch) if anchor_strategy == "tensor" else None
        if worker_guard:
            arm["workerMemoryGuard"] = worker_guard
        arms.append(arm)
        extra = f" settings={overrides}" if overrides else ""
        guard_note = f" workerMemoryGuard={worker_guard}" if worker_guard else ""
        mode_note = " strategy=tensor" if anchor_strategy == "tensor" else ""
        ctx_note = f"ctx={launch_ctx} (anchor {anchor_ctx})" if launch_ctx != anchor_ctx else f"ctx={launch_ctx}"
        print(f"ARM {mid} ({suite.id}, anchor {anchor_id}):{mode_note} {ctx_note}{extra}{guard_note}", flush=True)
    arms_file = out_path / "arms-quality.json"
    with open(arms_file, "w") as stream:
        json.dump({"arms": arms}, stream, indent=2)
        stream.write("\n")
    print(f"WROTE {arms_file} ({len(arms)} arm(s))", flush=True)
    return arms_file


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify complete official Studio quality Benchmarks against accepted main")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("baseline", help="verify a stored baseline for a model and optional clean source build")
    p.add_argument("model")
    p.add_argument("--build", metavar="SHA")
    p = commands.add_parser("record", help="register the immutable anchor of an unchanged main or pinned new-family control build")
    p.add_argument("model")
    p.add_argument("benchmark_id")
    p = commands.add_parser("reanchor", help="interactive operator-only anchor replacement when a model's weights file changes")
    p.add_argument("model")
    p.add_argument("benchmark_id")
    p.add_argument("--reason", required=True, help="why the model's immutable anchor is being replaced")
    p = commands.add_parser("arms", help="generate jw.py arms JSON files matching each affected model's immutable anchor")
    p.add_argument("branch")
    p.add_argument("out_dir")
    p.add_argument("--model", action="append", default=[], metavar="ID")
    p.add_argument("--changed-since", metavar="REF", help="generate arms only for families with kernel changes since REF")
    p = commands.add_parser("check", help="compare official candidate evidence before landing")
    p.add_argument("branch")
    p.add_argument("--mode", choices=("exact", "budget"), default="exact")
    p.add_argument("--benchmark", action="append", default=[], metavar="ID")
    phase = p.add_mutually_exclusive_group()
    phase.add_argument("--prepare", action="store_true", help="stage verified pointers for the landing transaction")
    phase.add_argument("--baseline-only", action="store_true", help="verify accepted controls before installing the candidate")
    p = commands.add_parser("accept", help="advance previous scores once the prepared tree has landed")
    p.add_argument("branch")
    args = parser.parse_args(argv)
    try:
        if args.command == "baseline":
            baseline(args.model, args.build)
        elif args.command == "record":
            record(args.model, args.benchmark_id)
        elif args.command == "reanchor":
            reanchor(args.model, args.benchmark_id, args.reason)
        elif args.command == "arms":
            write_arms(args.branch, args.out_dir, models=args.model, changed_since=args.changed_since)
        elif args.command == "check":
            check(args.branch, args.mode, benchmark_ids=args.benchmark, prepare=args.prepare, baseline_only=args.baseline_only)
        else:
            accept(args.branch)
    except (ValueError, OSError) as error:
        print(f"FAIL quality gate: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
