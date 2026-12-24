#!/usr/bin/env python3
"""Check cross-repo architecture parity, console/engine/launcher contracts, and notice hygiene.

Usage:
    python3 scripts/repo-lint.py [--help]
"""
import importlib.util
import json
import os
import plistlib
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUPERVISOR_CONTROL_ONLY = frozenset({
    "supervisor/access.c",
    "supervisor/bench.c",
    "supervisor/catalog_meta.c",
    "supervisor/console.c",
    "supervisor/metrics.c",
    "supervisor/pages.c",
    "supervisor/restore.c",
    "supervisor/setup.c",
    "supervisor/share.c",
    "supervisor/update.c",
})
ALLOWED_CPP = frozenset({
    "engine/gguf-tools/quality-testing/score_llama.cpp",
})
ALLOWED_SOURCES_DUPE_PAIRS = 4
ALLOWED_MOE_WALK = frozenset({
    "engine/ds4_gpu.h",
    "engine/ds4_metal.m",
})
ALLOWED_CONSOLE_UPPERCASE = 8
DS4_ROOT_ALLOWED_SRCS = frozenset({
    "engine/ds4.c",
    "engine/ds4_agent.c",
    "engine/ds4_bench.c",
    "engine/ds4_cli.c",
    "engine/ds4_coprefill.c",
    "engine/ds4_dflash_proof.c",
    "engine/ds4_distributed.c",
    "engine/ds4_engram.c",
    "engine/ds4_eval.c",
    "engine/ds4_eval_cases.c",
    "engine/ds4_help.c",
    "engine/ds4_image.c",
    "engine/ds4_kvstore.c",
    "engine/ds4_layer_pack.c",
    "engine/ds4_metal.m",
    "engine/ds4_prompt_prefix.c",
    "engine/ds4_qwen_lifecycle.c",
    "engine/ds4_qwen_runtime.c",
    "engine/ds4_qwen_scorer.c",
    "engine/ds4_request_stats.c",
    "engine/ds4_server.c",
    "engine/ds4_spec_prefill.c",
    "engine/ds4_ssd.c",
    "engine/ds4_status.c",
    "engine/ds4_tp.c",
    "engine/ds4_unity.c",
    "engine/ds4_web.c",
    "engine/linenoise.c",
    "engine/rax.c",
})
POISON_RE = re.compile(
    r"memset\s*\([^,]+,\s*0x[1-9a-fA-F][0-9a-fA-F]*\b|0xdead|0x7fc|\bNAN\b|\bpoison",
    re.I,
)
FAMILY_GRAPH_FIXTURES = {
    "dsv41": "tests/ds41_graph_bytes.json",
    "glm53": "tests/glm53_flash_graph_bytes.json",
    "qwen4": "tests/qwen38_graph_bytes.json",
    "muse": "tests/muse_graph_bytes.json",
    "hy4": "tests/hy4_graph_bytes.json",
    "ergo": "tests/ergo_graph_bytes.json",
    "mistral5": "tests/mistral5_graph_bytes.json",
}
CATALOG_PREFIX_TO_FAMILY = (
    ("ds41f-", "dsv41"),
    ("glm53-", "glm53"),
    ("qwen38-", "qwen4"),
    ("hy4-", "hy4"),
    ("muse-spark-", "muse"),
    ("ergo-", "ergo"),
    ("mistral5-", "mistral5"),
)


def load_module(name, rel_path):
    full = os.path.join(REPO, rel_path)
    spec = importlib.util.spec_from_file_location(name, full)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(full))
    try:
        spec.loader.exec_module(mod)
    finally:
        if sys.path and sys.path[0] == os.path.dirname(full):
            sys.path.pop(0)
    return mod


def read_text(rel_path):
    with open(os.path.join(REPO, rel_path), encoding="utf-8") as f:
        return f.read()


def git_ls(*patterns):
    res = subprocess.run(
        ["git", "-C", REPO, "ls-files", "--", *patterns],
        capture_output=True, text=True, check=True,
    )
    return [line for line in res.stdout.splitlines() if line]


def check_arch_parity(errors):
    ds4_c = read_text("engine/ds4.c")
    m = re.search(r"ds4_families\[\]\s*=\s*\{(.*?)\};", ds4_c, re.S)
    if not m:
        errors.append("engine/ds4.c: could not locate ds4_families[] table")
        return
    ds4_arches = set(re.findall(r'\{\s*"([^"]+)"\s*,', m.group(1))) | {"deepseek4"}

    gguf_h = read_text("supervisor/gguf.h")
    gguf_arches = set(re.findall(r'strcmp\(arch,\s*"([^"]+)"\)\s*==\s*0', gguf_h))
    if "gguf_arch_is_hy4" in gguf_h:
        gguf_arches.update(re.findall(r'#define\s+GGUF_HY4\w*\s+"([^"]+)"', gguf_h))
    missing_gguf = sorted(ds4_arches - gguf_arches)
    if missing_gguf:
        errors.append(f"supervisor/gguf.h: gguf_arch_supported missing ds4_families arches: {', '.join(missing_gguf)}")

    gr = load_module("gate_reach_lint", "scripts/gate_reach.py")
    gr_arches = set(gr.FAMILY_OF_ARCH)
    non_draft = ds4_arches - {"qwen35"}
    missing_gr = sorted(non_draft - gr_arches)
    if missing_gr:
        errors.append(f"scripts/gate_reach.py: FAMILY_OF_ARCH missing arches: {', '.join(missing_gr)}")

    qg = load_module("quality_gate_lint", "scripts/quality-gate.py")
    model_dirs = {
        entry for entry in os.listdir(os.path.join(REPO, "engine", "models"))
        if os.path.isdir(os.path.join(REPO, "engine", "models", entry))
    }
    qg_dirs = set(qg.RELEASE_FAMILIES) | set(qg.NONRELEASE_DIRS)
    if model_dirs != qg_dirs:
        errors.append(
            f"scripts/quality-gate.py: RELEASE_FAMILIES|NONRELEASE_DIRS ({sorted(qg_dirs)}) "
            f"!= engine/models/* ({sorted(model_dirs)})"
        )
    overlap = set(qg.RELEASE_FAMILIES) & set(qg.NONRELEASE_DIRS)
    if overlap:
        errors.append(f"scripts/quality-gate.py: families in both RELEASE and NONRELEASE: {sorted(overlap)}")

    unity = read_text("engine/ds4_unity.c")
    unity_dirs = set(re.findall(r'#include\s+"models/([^/]+)/', unity))
    main_dirs = model_dirs - {"qwen35"}
    if unity_dirs != main_dirs:
        errors.append(f"engine/ds4_unity.c: includes {sorted(unity_dirs)} != main model dirs {sorted(main_dirs)}")

    ds4_mk = read_text("engine/Makefile")
    m_fo = re.search(r"^FAMILY_OBJS\s*=\s*(.+)$", ds4_mk, re.M)
    if m_fo:
        mk_dirs = set(re.findall(r"models/([^/]+)/", m_fo.group(1)))
        if mk_dirs != main_dirs:
            errors.append(f"engine/Makefile: FAMILY_OBJS {sorted(mk_dirs)} != main model dirs {sorted(main_dirs)}")

    layer_sh = read_text("scripts/layer-guard.sh")
    m_lg = re.search(r"\(kernel\|ds4_gpu\)_\(([^)]+)\)_", layer_sh)
    if not m_lg:
        errors.append("scripts/layer-guard.sh: could not parse family token list")
    else:
        lg_tokens = set(m_lg.group(1).split("|"))
        missing_lg = sorted(model_dirs - lg_tokens)
        if missing_lg:
            errors.append(f"scripts/layer-guard.sh: missing model dirs in cross-family grep: {', '.join(missing_lg)}")

    tsv_drafters = {}
    for line in read_text("supervisor/defaults.tsv").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        if cols[0] == "drafter" and len(cols) >= 5:
            tsv_drafters.setdefault(cols[1], set()).add(cols[4])
    missing_tsv = sorted((non_draft - {"hy4"}) - set(tsv_drafters))
    if missing_tsv:
        errors.append(f"supervisor/defaults.tsv: missing drafter rows for arches: {', '.join(missing_tsv)}")

    dc = read_text("scripts/defaults-check.py")
    m_sw = re.search(r"SWITCH\s*=\s*(\{.*?\})", dc, re.S)
    if not m_sw:
        errors.append("scripts/defaults-check.py: could not parse SWITCH map")
    else:
        sw = eval(m_sw.group(1), {"__builtins__": {}})
        for arch, descs in tsv_drafters.items():
            if arch not in sw:
                errors.append(f"scripts/defaults-check.py: SWITCH missing arch `{arch}` from defaults.tsv")
                continue
            joined = " ".join(descs)
            expected = None
            if "--dflash" in joined:
                expected = "dflash"
            elif "--dspark" in joined or "DSpark" in joined:
                expected = "dspark"
            elif "built-in MTP" in joined:
                expected = "mtp"
            if expected and sw[arch] != expected:
                errors.append(
                    f"scripts/defaults-check.py: SWITCH[{arch!r}] is {sw[arch]!r}, expected {expected!r} per defaults.tsv"
                )


def check_supervisor_gate_reach(errors):
    gr = load_module("gate_reach_sup", "scripts/gate_reach.py")
    known = set(gr.SHAPES_ENGINE) | set(gr.PLANS_NOT_RUNS) | SUPERVISOR_CONTROL_ONLY
    sup_c = set(git_ls("supervisor/*.c"))
    unknown = sorted(sup_c - known)
    if unknown:
        errors.append(f"scripts/gate_reach.py / repo-lint.py: unclassified supervisor files: {', '.join(unknown)}")
    stale = sorted(SUPERVISOR_CONTROL_ONLY - sup_c)
    if stale:
        errors.append(f"scripts/repo-lint.py: stale SUPERVISOR_CONTROL_ONLY entries: {', '.join(stale)}")


def check_console_contracts(errors):
    uppercase_hits = 0
    for rel in ("console/index.html", "console/styles.css", "console/app.js"):
        text = read_text(rel)
        for lineno, line in enumerate(text.splitlines(), 1):
            for m in re.finditer(r"https?://[^\s'\"`<>)]*", line):
                url = m.group(0)
                if url == "http://www.w3.org/2000/svg":
                    continue
                if url in ("http://", "https://"):
                    continue
                errors.append(f"{rel}:{lineno}: external URL violates offline-LAN console rule (`{url}`)")
            if rel in ("console/index.html", "console/app.js") and re.search(r'<input[^>]*type=["\']file["\']', line, re.I):
                if 'id="chat-image-file"' not in line:
                    errors.append(f"{rel}:{lineno}: unexpected <input type=\"file\"> outside chat-image-file")
            if rel == "console/app.js" and re.search(r"(?<![.\w])(?:window\.)?(?:alert|confirm|prompt)\s*\(", line):
                errors.append(f"{rel}:{lineno}: blocking browser dialog call is forbidden in console/app.js")
            if rel == "console/styles.css" and re.search(r"text-transform\s*:\s*uppercase", line, re.I):
                uppercase_hits += 1
    if uppercase_hits > ALLOWED_CONSOLE_UPPERCASE:
        errors.append(
            f"console/styles.css: {uppercase_hits} text-transform: uppercase rules exceed baseline {ALLOWED_CONSOLE_UPPERCASE} (no new uppercase shouting)"
        )


def check_ds4_invariants(errors):
    cpp_files = [
        f for f in git_ls("engine")
        if f.endswith((".cpp", ".cc", ".cxx", ".mm")) and f not in ALLOWED_CPP
    ]
    for f in cpp_files:
        errors.append(f"{f}: C++ source file forbidden under engine/ (C, minimal Objective-C, and Metal only)")

    cuda_re = re.compile(r"\b(?:USE_CUDA|USE_ROCM|__CUDACC__|__HIP__)\b")
    for f in git_ls("engine"):
        if not f.endswith((".c", ".h", ".m", ".metal")):
            continue
        text = read_text(f)
        if cuda_re.search(text):
            errors.append(f"{f}: leftover CUDA/ROCm macro found; Apple Silicon only")

    for f in git_ls("engine/tests/*_graph_bytes.c", "engine/tests/*_dfly2_gguf.c"):
        text = read_text(f)
        if '#include "model_header.h"' not in text:
            errors.append(f"{f}: header-only tool must include model_header.h")
        if re.search(r"\bmodel_open\s*\(", text):
            errors.append(f"{f}: header-only tool must not call model_open() (maps full GGUF)")

    ds4_mk = read_text("engine/Makefile")
    cur_target = ""
    for lineno, line in enumerate(ds4_mk.splitlines(), 1):
        if line and not line.startswith(("\t", " ", "#")) and ":" in line:
            cur_target = line.split(":", 1)[0].strip()
        if "verbs-stub" in line and cur_target not in ("tests/test_tp_rdma_stub.o", "tests/test_tp_rdma_stub", "test-tp-rdma-stub"):
            errors.append(f"engine/Makefile:{lineno}: verbs-stub referenced under target `{cur_target}`")

    for f in git_ls("engine"):
        if f.startswith("engine/tests/") or f in ALLOWED_MOE_WALK or not f.endswith((".c", ".h", ".m")):
            continue
        if re.search(r"\bds4_gpu_test_set_flags\s*\(", read_text(f)):
            errors.append(f"{f}: production code must not call ds4_gpu_test_set_flags()")

    lut_res = subprocess.run(
        [sys.executable, os.path.join(REPO, "engine/core/generate_mxfp4_half_lut.py"), "--check"],
        capture_output=True, text=True,
    )
    if lut_res.returncode != 0:
        errors.append(f"engine/core/generate_mxfp4_half_lut.py --check failed: {lut_res.stderr.strip() or lut_res.stdout.strip()}")

    ds4_root = subprocess.run(
        ["git", "-C", REPO, "ls-files", "-co", "--exclude-standard", "engine/*.c", "engine/*.m"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    for f in sorted(set(ds4_root)):
        if "/" in f[4:]:
            continue
        if f not in DS4_ROOT_ALLOWED_SRCS:
            errors.append(
                f"{f}: new engine/ root source file is forbidden; place shared multi-family modules in engine/core/ or family code in engine/models/<family>/"
            )

    core_tests = subprocess.run(
        ["git", "-C", REPO, "ls-files", "-co", "--exclude-standard", "engine/tests/test_core_*.c"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    for f in sorted(set(core_tests)):
        if not os.path.exists(os.path.join(REPO, f)):
            continue
        if not POISON_RE.search(read_text(f)):
            errors.append(
                f"{f}: core unit test must poison output buffers (e.g. memset(..., 0xA5, ...)) before verifying outputs"
            )

    models_root = os.path.join(REPO, "engine", "models")
    for fam in sorted(os.listdir(models_root)):
        fdir = os.path.join(models_root, fam)
        if not os.path.isdir(fdir) or fam in ("vision", "qwen35"):
            continue
        src_texts = []
        for fn in sorted(os.listdir(fdir)):
            if fn.endswith((".c", ".m", ".metal")):
                src_texts.append(open(os.path.join(fdir, fn), encoding="utf-8", errors="replace").read())
        joined = "\n".join(src_texts)
        if "ds4_tp_batch_block_begin" not in joined:
            errors.append(
                f"engine/models/{fam}/: missing RDMA verify window (ds4_tp_batch_block_begin) required for family optimization parity"
            )

    qg = load_module("quality_gate_parity", "scripts/quality-gate.py")
    gr = load_module("gate_reach_parity", "scripts/gate_reach.py")
    active_fams = (set(qg.RELEASE_FAMILIES) | set(qg.NONRELEASE_DIRS)) - {"dsv4", "qwen35"}
    for fam in sorted(active_fams):
        fixture = FAMILY_GRAPH_FIXTURES.get(fam, f"tests/{fam}_graph_bytes.json")
        if not os.path.exists(os.path.join(REPO, fixture)):
            errors.append(
                f"{fixture}: active family `{fam}` must provide a header-only planner memory fixture (*_graph_bytes.json)"
            )

    sets_tsv = read_text("bench/sets.tsv").splitlines()
    official_by_arch = {}
    for line in sets_tsv:
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) >= 6 and cols[0].endswith("-official") and cols[2] == "score":
            official_by_arch[cols[5]] = cols[4]
    arches_by_fam = {}
    for arch, fam in gr.FAMILY_OF_ARCH.items():
        arches_by_fam.setdefault(fam, []).append(arch)
    for fam in sorted(qg.RELEASE_FAMILIES):
        matched = [(a, official_by_arch[a]) for a in arches_by_fam.get(fam, []) if a in official_by_arch]
        if not matched:
            errors.append(
                f"bench/sets.tsv: release family `{fam}` has no *-official score set registered (keep in NONRELEASE_DIRS until baseline exists)"
            )
            continue
        for arch, rel_data in matched:
            data_path = os.path.join(REPO, "bench", rel_data)
            if not os.path.exists(data_path):
                errors.append(f"bench/{rel_data}: official score dataset for `{arch}` is missing")


def check_launcher_and_notices(errors):
    plist_path = os.path.join(REPO, "launcher/Resources/Info.plist")
    with open(plist_path, "rb") as f:
        info = plistlib.load(f)
    if info.get("CFBundleIdentifier") != "com.jucee.launcher":
        errors.append(f"launcher/Resources/Info.plist: CFBundleIdentifier is {info.get('CFBundleIdentifier')!r}")
    if info.get("LSUIElement") is not True:
        errors.append("launcher/Resources/Info.plist: LSUIElement must be true")
    ats = info.get("NSAppTransportSecurity") or {}
    if ats.get("NSAllowsLocalNetworking") is not True:
        errors.append("launcher/Resources/Info.plist: NSAllowsLocalNetworking must be true")
    bonjour = info.get("NSBonjourServices") or []
    if "_ds4._tcp" not in bonjour:
        errors.append("launcher/Resources/Info.plist: NSBonjourServices must include _ds4._tcp")

    notices = read_text("THIRD_PARTY_NOTICES.md")
    lmk = read_text("launcher/Makefile")
    m_omp = re.search(r"^OMP_VERSION\s*:=\s*(\S+)", lmk, re.M)
    if m_omp and m_omp.group(1) not in notices:
        errors.append(f"THIRD_PARTY_NOTICES.md: missing OMP_VERSION {m_omp.group(1)} from launcher/Makefile")

    resolved = json.loads(read_text("launcher/Package.resolved"))
    for pin in resolved.get("pins", []):
        if pin.get("identity") == "swiftterm":
            ver = (pin.get("state") or {}).get("version")
            if ver and f"v{ver}" not in notices and ver not in notices:
                errors.append(f"THIRD_PARTY_NOTICES.md: missing SwiftTerm version {ver} from launcher/Package.resolved")

    for rel in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "engine/LICENSE",
                "engine/third_party/iris/LICENSE", "console/OFL-Fredoka.txt", "bench/code-LICENSE.txt"):
        if not os.path.exists(os.path.join(REPO, rel)):
            errors.append(f"missing bundled license file: {rel}")


def parse_package_metadata():
    text = read_text("supervisor/catalog_meta.c")
    m = re.search(r"static\s+const\s+package_meta\s+package_metadata\[\]\s*=\s*\{(.*?)\n\};", text, re.S)
    if not m:
        return None
    body = m.group(1)
    entries = {}
    i = 0
    n = len(body)
    while i < n:
        if body[i] != "{":
            i += 1
            continue
        i += 1
        fields = []
        cur = []
        in_str = False
        esc = False
        while i < n:
            ch = body[i]
            if in_str:
                if esc:
                    cur.append(ch)
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                else:
                    cur.append(ch)
            else:
                if ch == '"':
                    in_str = True
                elif ch == ",":
                    fields.append("".join(cur))
                    cur = []
                elif ch == "}":
                    fields.append("".join(cur))
                    i += 1
                    break
            i += 1
        if len(fields) >= 6 and fields[0]:
            entries[fields[0]] = (fields[4], fields[5])
    return entries


def parse_package_replaces():
    text = read_text("supervisor/catalog_meta.c")
    m = re.search(r"static\s+const\s+package_replace\s+package_replaces\[\]\s*=\s*\{(.*?)\n\};", text, re.S)
    if not m:
        return None
    body = re.sub(r"/\*.*?\*/", "", m.group(1), flags=re.S)
    body = re.sub(r"//.*", "", body)
    entries = []
    i = 0
    n = len(body)
    while i < n:
        if body[i] != "{":
            i += 1
            continue
        i += 1
        fields = []
        cur = []
        in_str = False
        esc = False
        while i < n:
            ch = body[i]
            if in_str:
                if esc:
                    cur.append(ch)
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                else:
                    cur.append(ch)
            else:
                if ch == '"':
                    in_str = True
                elif ch == ",":
                    fields.append("".join(cur).strip())
                    cur = []
                elif ch == "}":
                    fields.append("".join(cur).strip())
                    i += 1
                    break
            i += 1
        if len(fields) >= 3 and fields[0] and fields[0] != "NULL":
            entries.append((fields[0], fields[1], fields[2]))
    return entries


def ds4_vision_families():
    models_root = os.path.join(REPO, "engine", "models")
    fams = set()
    for fam in sorted(os.listdir(models_root)):
        fdir = os.path.join(models_root, fam)
        if not os.path.isdir(fdir) or fam in ("vision", "qwen35"):
            continue
        for fn in sorted(os.listdir(fdir)):
            if not fn.endswith(".c"):
                continue
            src = open(os.path.join(fdir, fn), encoding="utf-8", errors="replace").read()
            if re.search(r"\.load\.vision_supported\s*=", src):
                fams.add(fam)
                break
    return fams


def check_downloader_and_catalogs(errors):
    real = subprocess.run(
        ["sh", os.path.join(REPO, "engine/download_model.sh"), "--list-tsv"],
        capture_output=True, text=True, check=True,
    )
    parked = subprocess.run(
        ["sh", os.path.join(REPO, "engine/download_model.sh"), "--list-tsv-parked"],
        capture_output=True, text=True, check=True,
    )
    fake = subprocess.run(
        ["sh", os.path.join(REPO, "tests/fake_downloader.sh"), "--list-tsv"],
        capture_output=True, text=True, check=True,
    )
    real_rows = [line.split("\t") for line in real.stdout.splitlines() if line]
    if not real_rows:
        errors.append("engine/download_model.sh --list-tsv returned no rows")
        return
    expected_cols = len(real_rows[0])
    real_ids = []
    catalog_fams = {}
    runnable_ids = []
    for row in real_rows:
        if len(row) != expected_cols or row[-1] not in ("0", "1"):
            errors.append(f"engine/download_model.sh --list-tsv malformed row: {row[0] if row else row}")
        else:
            real_ids.append(row[0])
            if row[-1] == "1":
                runnable_ids.append(row[0])
                fam = next((f for p, f in CATALOG_PREFIX_TO_FAMILY if row[0].startswith(p)), None)
                if not fam:
                    errors.append(
                        f"engine/download_model.sh: runnable catalog target `{row[0]}` has no family mapping in scripts/repo-lint.py"
                    )
                else:
                    catalog_fams.setdefault(fam, []).append(row[0])

    qg = load_module("quality_gate_catalog", "scripts/quality-gate.py")
    release_fams = set(qg.RELEASE_FAMILIES)
    nonrelease_dirs = set(qg.NONRELEASE_DIRS)
    for fam, tids in sorted(catalog_fams.items()):
        if fam in nonrelease_dirs:
            errors.append(
                f"scripts/quality-gate.py: runnable catalog family `{fam}` ({', '.join(tids)}) is still in NONRELEASE_DIRS"
            )
        if fam not in release_fams:
            errors.append(
                f"scripts/quality-gate.py: runnable catalog family `{fam}` ({', '.join(tids)}) is missing from RELEASE_FAMILIES"
            )

    parked_rows = [line.split("\t") for line in parked.stdout.splitlines() if line]
    parked_ids = {
        row[0] for row in parked_rows
        if row and row[0]
    }
    offered_id_set = set(real_ids)
    all_dl_ids = offered_id_set | parked_ids
    active_files = {
        os.path.basename(row[4]) for row in (real_rows + parked_rows)
        if len(row) > 4 and row[4]
    }

    for line in fake.stdout.splitlines():
        if not line:
            continue
        row = line.split("\t")
        if row[0] in ("tiny-short", "tiny-broken"):
            continue
        if len(row) != expected_cols or row[-1] not in ("0", "1"):
            errors.append(
                f"tests/fake_downloader.sh --list-tsv row `{row[0]}` has {len(row)} cols (real has {expected_cols})"
            )

    packages = parse_package_metadata()
    if packages is None:
        errors.append("supervisor/catalog_meta.c: could not parse package_metadata[] table")
    else:
        vision_fams = ds4_vision_families()
        for pid, (vision_id, _support_id) in sorted(packages.items()):
            if not vision_id:
                continue
            if vision_id not in all_dl_ids:
                errors.append(
                    f"supervisor/catalog_meta.c: package `{pid}` references vision target `{vision_id}` missing from engine/download_model.sh"
                )
            elif pid in offered_id_set and vision_id not in offered_id_set:
                errors.append(
                    f"supervisor/catalog_meta.c: shipped package `{pid}` references vision target `{vision_id}` missing from engine/download_model.sh --list-tsv"
                )
        for tid in runnable_ids:
            if tid not in packages:
                errors.append(f"supervisor/catalog_meta.c: shipped runnable target `{tid}` missing from package_metadata[]")
                continue
            fam = next((f for pfx, f in CATALOG_PREFIX_TO_FAMILY if tid.startswith(pfx)), None)
            if fam is None:
                continue
            vision_id, _ = packages[tid]
            if fam in vision_fams and not vision_id:
                errors.append(
                    f"supervisor/catalog_meta.c: shipped package `{tid}` (family `{fam}` implements vision in engine/models/{fam}/) has empty vision download ID"
                )

    replaces = parse_package_replaces()
    if replaces is None:
        errors.append("supervisor/catalog_meta.c: could not parse package_replaces[] table")
    else:
        for rid, role, fname in replaces:
            if rid not in all_dl_ids:
                errors.append(
                    f"supervisor/catalog_meta.c: package_replaces[] target `{rid}` missing from engine/download_model.sh"
                )
            if role not in ("model", "support", "vision"):
                errors.append(
                    f"supervisor/catalog_meta.c: package_replaces[] target `{rid}` has invalid role `{role}`"
                )
            if not fname or "/" in fname or "\\" in fname:
                errors.append(
                    f"supervisor/catalog_meta.c: package_replaces[] target `{rid}` has invalid basename `{fname}`"
                )
            elif fname in active_files:
                errors.append(
                    f"supervisor/catalog_meta.c: package_replaces[] file `{fname}` collides with an active download_model.sh output"
                )

    for doc in ("SUPPORT_MATRIX.md", "engine/docs/MODELS.md"):
        if not os.path.exists(os.path.join(REPO, doc)):
            continue
        text = read_text(doc)
        missing = [tid for tid in real_ids if tid not in text]
        if missing:
            errors.append(f"{doc}: missing download_model.sh --list-tsv targets: {', '.join(missing)}")

    recipes_path = os.path.join(REPO, "recipes/README.md")
    if os.path.exists(recipes_path):
        recipes_doc = read_text("recipes/README.md")
        for sh_file in git_ls("recipes/*.sh", "recipes/*/*.sh"):
            rel = sh_file[len("recipes/"):]
            if rel not in recipes_doc and os.path.basename(rel) not in recipes_doc:
                errors.append(f"recipes/README.md: missing recipe script `{rel}`")

    bh_mod = load_module("generate_block_hashes_lint", "engine/gguf-tools/generate_block_hashes.py")
    errors.extend(bh_mod.verify_manifest(
        os.path.join(REPO, "engine/block_hashes.json"),
        os.path.join(REPO, "engine/download_model.sh"),
    ))


def check_sources_ledger(errors):
    text = read_text("docs/SOURCES.md")
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("## ") and i > 0 and lines[i - 1].strip() != "":
            errors.append(f"docs/SOURCES.md:{i + 1}: missing blank line before heading `{line}`")

    seen = {}
    dupes = []
    for sec in text.split("\n## ")[1:]:
        hdr, _, rest = sec.partition("\n")
        key = hdr.strip()
        sec_lines = rest.splitlines()
        src_line = sec_lines[0] if sec_lines else ""
        src = src_line.split(" -- ", 1)[1].strip() if " -- " in src_line else src_line.strip()
        for sl in sec_lines[1:]:
            m = re.match(r'^- "(.+)" -- ', sl)
            if not m:
                continue
            pair = (src, m.group(1))
            if pair in seen and seen[pair] != key:
                dupes.append((seen[pair], key, src))
            else:
                seen[pair] = key
    if len(dupes) > ALLOWED_SOURCES_DUPE_PAIRS:
        errors.append(
            f"docs/SOURCES.md: {len(dupes)} duplicate (url, quote) pairs exceed baseline {ALLOWED_SOURCES_DUPE_PAIRS}: "
            + ", ".join(f"{a}/{b}" for a, b, _ in dupes)
        )


def main(argv):
    if any(arg in ("-h", "--help") for arg in argv):
        print(__doc__.strip())
        return 0
    errors = []
    check_arch_parity(errors)
    check_supervisor_gate_reach(errors)
    check_console_contracts(errors)
    check_ds4_invariants(errors)
    check_launcher_and_notices(errors)
    check_downloader_and_catalogs(errors)
    check_sources_ledger(errors)
    if errors:
        for err in errors:
            print(f"FAIL repo-lint: {err}", file=sys.stderr)
        return 1
    print("repo-lint: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
