import json, os, re, subprocess, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASSES = os.path.expanduser("~/.jucee/gate-passes.json")
FAMILY_OF_ARCH = {"deepseek41": "dsv41", "deepseek4": "dsv4", "glm5-next": "glm53", "glm-dsa": "glm53",
                  "qwen4exp": "qwen4", "muse-spark": "muse", "hy_v4_flash": "hy4", "hy4": "hy4",
                  "ergo": "ergo"}
REACH_NOTHING = ("docs/", "recipes/", "tests/", "clients/", "console/", "scripts/", "ds4/docs/", "ds4/tests/",
                 ".github/")
RUNS_IN_NO_GATE = ()
LONG_PATH_ONLY = ("ds4/ds4_coprefill.c",)
LAUNCHER_SHAPES_THE_ENGINE = ("launcher/Makefile", "launcher/Sources/Jucee/Server/")
GATES_NONE = re.compile(r"^Gates: none - \S", re.M)
BUILT_AT_ROOT = ("Makefile",)
PLANS_NOT_RUNS = ("supervisor/planner.c", "supervisor/planner.h", "supervisor/json.c", "supervisor/json.h",
                  "supervisor/plan.c", "supervisor/plan.h")
CONSOLE_UI_FILES = (
    "tests/console_ui_test.js",
    "tests/c_supervisor.sh",
    "supervisor/console.c",
    "supervisor/console.h",
    "supervisor/tensor.c",
    "supervisor/tensor.h",
    "supervisor/gguf.c",
    "supervisor/gguf.h",
    "supervisor/settings.c",
    "supervisor/settings.h",
) + PLANS_NOT_RUNS
SHAPES_ENGINE = ("supervisor/engine_ds4.c", "supervisor/engine.h", "supervisor/defaults.tsv",
                 "supervisor/argv.c", "supervisor/registry.c", "supervisor/registry.h",
                 "supervisor/supervisor.c", "supervisor/supervisor.h", "supervisor/common.h",
                 "supervisor/shared.h", "supervisor/util.c", "supervisor/util.h",
                 "supervisor/launch.c", "supervisor/launch.h", "supervisor/relay.c", "supervisor/relay.h",
                 "supervisor/cluster.c", "supervisor/cluster.h", "supervisor/tensor.c", "supervisor/tensor.h",
                 "supervisor/settings.c", "supervisor/settings.h", "supervisor/status.c", "supervisor/status.h",
                 "supervisor/gguf.c", "supervisor/gguf.h")
GATE_READS = {
    "long-path": ("scripts/long-path-gate.py", "tests/long_path_gate_prompt.txt"),
    "speed": ("scripts/speed-gate.py", "tests/long_path_gate_prompt.txt", "bench/corpus.txt"),
}


def family_of(arch):
    return FAMILY_OF_ARCH.get(arch or "")


def reaches(path, family, gate):
    if path in GATE_READS[gate]: return True
    if path.startswith("ds4/models/"): return family is None or path.split("/")[2] == family
    if path.endswith(".md") or path.startswith(REACH_NOTHING) or path in RUNS_IN_NO_GATE: return False
    if path in PLANS_NOT_RUNS or path in LONG_PATH_ONLY: return gate == "long-path"
    if path.startswith("supervisor/"): return path in SHAPES_ENGINE
    if path.startswith("launcher/"): return path.startswith(LAUNCHER_SHAPES_THE_ENGINE)
    return "/" in path or path in BUILT_AT_ROOT


def reached(files, arch, gate):
    family = family_of(arch)
    return [f for f in files if reaches(f, family, gate)]


def reaches_console_ui(path):
    return path.startswith("console/") or path in CONSOLE_UI_FILES


def console_ui_reached(files):
    return [f for f in files if reaches_console_ui(f)]


def git(where, *args):
    r = subprocess.run(["git", "-C", where, *args], capture_output=True, text=True)
    return r.stdout.splitlines() if r.returncode == 0 else None


_MAKE_RULES_CACHE = {}
_MAKEFILE_TARGETS_CACHE = {}
_MAKEFILE_BLOB_CACHE = {}
_TREE_BLOBS_CACHE = {}
_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
_ZERO_SHA = "0" * 40


def make_rules(ds4_dir, text=None):
    if text is None:
        with open(os.path.join(ds4_dir, "Makefile")) as f: text = f.read()
    key = (os.path.realpath(ds4_dir), text)
    cached = _MAKE_RULES_CACHE.get(key)
    if cached is not None:
        return {k: set(v) for k, v in cached[0].items()}, dict(cached[1])
    goal = re.search(r"^(test-[a-z0-9-]+):", text, re.M)
    out = subprocess.run(["make", "-C", ds4_dir, "-f", "-", "-pnqr", *([goal.group(1)] if goal else [])], input=text,
                         capture_output=True, text=True, env=dict(os.environ, DS4_TEST_ALLOW_BUSY="1")).stdout
    rules, recipes, in_files, current = {}, {}, False, None
    for line in out.splitlines():
        if line == "# Files":
            in_files = True
        elif line.startswith("# Finished Make data base"):
            break
        elif not line:
            current = None
        elif in_files and line.startswith("\t") and current:
            recipes[current] = recipes.get(current, "") + line
        elif in_files and line[:1] not in ("#", " "):
            target, sep, deps = line.partition(":")
            current = None
            if sep and not deps.startswith((":", "=")) and "=" not in deps:
                current = target.strip()
                rules.setdefault(current, set()).update(deps.split("|")[0].split())
    _MAKE_RULES_CACHE[key] = ({k: frozenset(v) for k, v in rules.items()}, dict(recipes))
    return rules, recipes


def make_variables(text):
    names = re.findall(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:override\s+)?[:+?!]*=", text, re.M)
    return {n: [v.strip() for v in re.findall(rf"^{n}\s*[:+?!]*=(.*)$", text, re.M)] for n in names}


def test_rule(target):
    return target.startswith(("test-", "tests/"))


def makefile_changed_targets(where, old, new):
    ds4_dir = os.path.join(where, "ds4")
    real_where = os.path.realpath(where)
    texts = []
    for ref in (old, new):
        if ref is None:
            with open(os.path.join(ds4_dir, "Makefile")) as f: texts.append(f.read())
        else:
            bkey = (real_where, ref) if _FULL_SHA.match(ref) else None
            if bkey is not None and bkey in _MAKEFILE_BLOB_CACHE:
                text = _MAKEFILE_BLOB_CACHE[bkey]
                if text is None: return None
                texts.append(text)
            else:
                r = subprocess.run(["git", "-C", where, "show", f"{ref}:ds4/Makefile"], capture_output=True, text=True)
                text = r.stdout if r.returncode == 0 else None
                if bkey is not None:
                    _MAKEFILE_BLOB_CACHE[bkey] = text
                if text is None: return None
                texts.append(text)
    tkey = (os.path.realpath(ds4_dir), texts[0], texts[1])
    if tkey in _MAKEFILE_TARGETS_CACHE:
        cached = _MAKEFILE_TARGETS_CACHE[tkey]
        return None if cached is None else set(cached)
    (ra, ca), (rb, cb) = (make_rules(ds4_dir, t) for t in texts)
    if not ra or not rb:
        _MAKEFILE_TARGETS_CACHE[tkey] = None
        return None
    changed = {t for t in set(ra) | set(rb) if not os.path.isabs(t)
               and (ra.get(t) or ca.get(t) or rb.get(t) or cb.get(t))
               and (ra.get(t) != rb.get(t) or ca.get(t) != cb.get(t))}
    va, vb = (make_variables(t) for t in texts)
    users = {}
    for rules, recipes, variables in ((ra, ca, va), (rb, cb, vb)):
        for name in variables:
            ref = re.compile(rf"\$[({{]{name}[)}}]")
            used = {t for t in rules if ref.search(recipes.get(t, ""))}
            used |= {f"${v}" for v, vals in variables.items() if v != name and any(ref.search(x) for x in vals)}
            users.setdefault(name, set()).update(used)
    def test_users(name, seen):
        if name in seen: return set()
        found = users.get(name)
        if not found: return None
        out = set()
        for u in found:
            if u.startswith("$"):
                sub = test_users(u[1:], seen | {name})
                if sub is None: return None
                out |= sub
            elif test_rule(u):
                out.add(u)
            else:
                return None
        return out
    if not all(test_rule(t) for t in changed):
        _MAKEFILE_TARGETS_CACHE[tkey] = None
        return None
    affected = set(changed)
    for n in {n for n in set(va) | set(vb) if va.get(n) != vb.get(n)}:
        u = test_users(n, set())
        if u is None:
            _MAKEFILE_TARGETS_CACHE[tkey] = None
            return None
        affected |= u
    targets = {t for t in affected if t.startswith("test-")}
    binaries = {t for t in affected if t.startswith("tests/")}
    if binaries:
        for t in rb:
            if not t.startswith("test-"): continue
            seen, todo = set(), [t]
            while todo:
                for dep in rb.get(todo.pop(), ()):
                    if dep not in seen:
                        seen.add(dep)
                        todo.append(dep)
            if seen & binaries:
                targets.add(t)
    _MAKEFILE_TARGETS_CACHE[tkey] = frozenset(targets)
    return targets


def makefile_reaches_nothing(where, old, new):
    return makefile_changed_targets(where, old, new) is not None


def without_test_only_makefile(files, where, old, new):
    if files and "ds4/Makefile" in files and makefile_reaches_nothing(where, old, new):
        return [f for f in files if f != "ds4/Makefile"]
    return files


def blob(where, rev, path):
    r = subprocess.run(["git", "-C", where, "rev-parse", "-q", "--verify", f"{rev}:{path}"],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def tree_blobs(where, rev):
    key = (os.path.realpath(where), rev) if _FULL_SHA.match(rev) else None
    if key is not None and key in _TREE_BLOBS_CACHE:
        return _TREE_BLOBS_CACHE[key]
    r = subprocess.run(["git", "-C", where, "ls-tree", "-r", "-z", rev], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    out = {}
    for entry in r.stdout.split("\0"):
        if not entry: continue
        meta, sep, path = entry.partition("\t")
        if sep:
            parts = meta.split(" ", 2)
            if len(parts) == 3:
                out[path] = parts[2]
    if key is not None:
        _TREE_BLOBS_CACHE[key] = out
    return out


def spared(where, old, new):
    tip = new or "HEAD"
    r = subprocess.run(["git", "-C", where, "log", "--no-merges", "--no-renames", "--reverse",
                        "--raw", "--no-abbrev", "-z", "--format=%x1e%H%x1f%B%x1f", f"{old}..{tip}"],
                       capture_output=True, text=True)
    base = git(where, "merge-base", old, tip)
    dirty_list = git(where, "diff", "--name-only", "HEAD") if new is None else []
    if r.returncode != 0 or not base or dirty_list is None: return set()
    dirty = set(dirty_list)
    touched = {}
    for commit in r.stdout.split("\x1e")[1:]:
        sha, _, rest = commit.partition("\x1f")
        message, _, raw = rest.partition("\x1f")
        marked = bool(GATES_NONE.search(message))
        parts = raw.split("\0")
        i = 0
        while i < len(parts):
            tok = parts[i].lstrip("\n")
            if tok.startswith(":") and i + 1 < len(parts):
                cols = tok[1:].split(" ")
                path = parts[i + 1]
                if len(cols) >= 5 and path:
                    new_sha = None if cols[3] == _ZERO_SHA else cols[3]
                    touched.setdefault(path, []).append((new_sha, marked))
                i += 2
            else:
                i += 1
    if not touched: return set()
    old_blobs = tree_blobs(where, old)
    base_blobs = tree_blobs(where, base[0])
    if old_blobs is None or base_blobs is None: return set()
    out = set()
    for path, commits in touched.items():
        if path in dirty: continue
        was = old_blobs.get(path)
        if was != base_blobs.get(path):
            held = [i for i, (bsha, _) in enumerate(commits) if bsha == was]
            if not held: continue
            commits = commits[held[-1] + 1:]
        if all(marked for _, marked in commits): out.add(path)
    return out


def without_spared(files, where, old, new):
    if not files: return files
    gone = spared(where, old, new)
    return [f for f in files if f not in gone]


def files_between(old, new):
    return without_spared(without_test_only_makefile(git(REPO, "diff", "--name-only", old, new), REPO, old, new),
                          REPO, old, new)


def change_of(checkout, installed=None):
    head, main = git(checkout, "rev-parse", "HEAD"), git(checkout, "rev-parse", "main")
    if not head or not main: return None
    if head == main:
        since = installed if installed and git(checkout, "rev-parse", "--verify", "-q", f"{installed}^{{commit}}") else None
        old, new = since or "HEAD~1", "HEAD"
        what = f"main since the installed build {since}" if since else f"main's last commit {head[0][:9]}"
    else:
        base = git(checkout, "merge-base", "main", "HEAD")
        if not base: return None
        branch = git(checkout, "rev-parse", "--abbrev-ref", "HEAD")
        old, new = base[0], None
        what = f"the change of {branch[0] if branch else 'HEAD'} since main"
    files = without_test_only_makefile(git(checkout, "diff", "--name-only", old, *([new] if new else [])), checkout, old,
                                       new)
    if files is None: return None
    kept = without_spared(files, checkout, old, new)
    if len(kept) < len(files): what += f" less the {len(files) - len(kept)} file(s) a Gates: none line spares"
    return kept, what


def builds_of(call, hosts):
    builds = {}
    for host in hosts:
        s, d = call(host, "/supervisor")
        build = ((d.get("build") or {}).get("app") if isinstance(d, dict) else None)
        if not build: return None
        s, p = call(host, "/peers")
        me = next((x for x in p.get("peers", []) if x.get("self")), None) if isinstance(p, dict) else None
        builds[(me or {}).get("name") or host] = build
    return builds


def load_passes():
    try:
        with open(PASSES) as f: return json.load(f)
    except (OSError, ValueError):
        return {}


def passed_before(key, gate, mid, arch, builds):
    rec = load_passes().get(key, {}).get(mid)
    if not builds or not rec or sorted(rec.get("builds", {})) != sorted(builds) or family_of(arch) is None:
        return None
    changed = set()
    for name, build in builds.items():
        files = files_between(rec["builds"][name], build)
        if files is None: return None
        changed.update(files)
    if reached(changed, arch, gate): return None
    said = ", ".join(f"{name} {build}" for name, build in sorted(rec["builds"].items()))
    return (f"passed at {rec['at']} on {said}; the {len(changed)} file(s) changed since reach nothing "
            f"{family_of(arch)} runs")


def record_pass(key, mid, builds):
    if not builds: return
    passes = load_passes()
    passes.setdefault(key, {})[mid] = {"builds": builds, "at": time.strftime("%Y-%m-%d %H:%M")}
    os.makedirs(os.path.dirname(PASSES), exist_ok=True)
    with open(PASSES + ".new", "w") as f: json.dump(passes, f, indent=1)
    os.replace(PASSES + ".new", PASSES)


DRAFTER_LINE = re.compile(
    r"DFly2 drafter|DFlash 2 drafter|DSpark.*loaded|MTP draft head|draft head:|DFly2 replaces the built-in MTP"
)


def gpu_clamped_from(d, host):
    if not isinstance(d, dict): return None
    clamped = (d.get("host") or {}).get("gpuClamped")
    if not isinstance(clamped, dict): return None
    mhz = clamped.get("clockMHz")
    peak = clamped.get("maxMHz")
    temp = clamped.get("tempC")
    rate = f"{mhz:.0f}/{peak:.0f} MHz" if isinstance(mhz, (int, float)) and isinstance(peak, (int, float)) else str(clamped)
    at = f" at {temp:.0f} C" if isinstance(temp, (int, float)) else ""
    return f"{host}: GPU is clamped by GPU_CLTM ({rate}{at}); reboot that Mac before running GPU tests or gates"


def gpu_clamped_error(call, host):
    s, d = call(host, "/supervisor")
    return gpu_clamped_from(d, host) if s == 200 else None


def build_matches_expected(where, installed, expected):
    if not expected: return True
    if not installed: return False
    inst = str(installed).removeprefix("jucee-supervisor-")
    exp = str(expected).removeprefix("jucee-supervisor-")
    if not inst or not exp: return False
    if inst.endswith("+") or exp.endswith("+"):
        return inst == exp
    if inst.startswith(exp) or exp.startswith(inst):
        return True
    ta = git(where, "rev-parse", "-q", "--verify", f"{inst}^{{tree}}")
    tb = git(where, "rev-parse", "-q", "--verify", f"{exp}^{{tree}}")
    return bool(ta and tb and ta[0] == tb[0])


def active_drafter_line(lines):
    for line in reversed(lines or ()):
        if DRAFTER_LINE.search(line):
            return line.strip()
    return None


def direct_families(files):
    out = set()
    for path in files or ():
        if path.startswith("ds4/models/"):
            parts = path.split("/")
            if len(parts) > 2 and parts[2]:
                out.add(parts[2])
    return out


def prioritize_models(models, arch_of, files):
    if len(models) < 2:
        return list(models), []
    touched = direct_families(files)
    if not touched:
        return list(models), []
    first, rest = [], []
    for name in models:
        try:
            arch = arch_of(name)
        except Exception:
            arch = None
        if family_of(arch) in touched:
            first.append(name)
        else:
            rest.append(name)
    ordered = first + rest
    return ordered, (first if ordered != list(models) else [])
