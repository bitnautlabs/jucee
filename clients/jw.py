#!/usr/bin/env python3
"""jw.py -- a small client of the app's API: what the app does not report itself is read by a client of its
API, never by a launcher (CONTRIBUTING.md, "Every model runs through the app"). Subcommands:
  settings ID key=value ...          write an entry's settings (the entry's own kept) on this Mac and the Studio;
                                     JW_SETTINGS_ONLY=mbp|studio writes one machine's entry alone. What each key held
                                     is remembered first (JW_SETTINGS_KEEP=1 for a change meant to stay)
  settings-restore [JOB|all] [HOST]  put back what settings changed for JOB (default $JW_JOB; all: every queue job's),
                                     on HOST alone when it is named: only keys still holding what jw wrote; a key
                                     someone changed since is left alone and the line says so
  release HOST                       inside a both-Mac queue job, hand HOST (mbp or studio) back to the queue: stop
                                     this job's run there, put back the job's settings there, prune idle worker
                                     slices on mbp whose whole weights stay on the Studio, and wait (30 s) for the
                                     dispatcher to take it; the job's later jw commands hold the other Mac alone
  prune-slices [HOST]                remove idle non-onlyCopy worker .gguf slices on HOST (default mbp) whose whole
                                     weights are on the other Mac (JW_KEEP_WORKER_SLICES=1 skips auto-pruning)
  register HOST ID FROM key=value .. a new entry ID on HOST with FROM's settings and the given ones (model=FILE ...)
  launch-alone HOST ID               POST /instance on HOST, wait until it serves
  launch-body HOST FILE              POST /instance on HOST with FILE's launch body (a Benchmark body's "launch", or a
                                     bare /instance body: a Co-Prefill or any planned launch), wait until it serves
  launch-pair ID [LEADER] [LEADER_RANKS] [WORKER_RANKS]
                                     the console's tensor body: the leader (default the Studio) and the other
                                     machine as worker, each with its ranks ("2f": the leader's further ranks take
                                     the low seats); a world above two ranks launches only at a pinned split
  launch-pipe ID LEADER_LAYERS WORKER_LAYERS [LEADER]
                                     a two-stage pipeline as the console sends it: the leader owns "0:K", the
                                     other machine "K+1:output" and listens on its own port for the leader's dial
  launch-stages ID LEADER LEADER_LAYERS LAYERS@MACHINE[/PERMILLE] ...
                                     a pipeline of any number of stages in layer order ("8:13@mbp",
                                     "14:output@studio/710": that stage's pinned share of its machine's memory
                                     ceiling); a stage on the leading machine is seated beside the instance
  bench-body ID MODE LEADER LENGTHS [GEN] [REPEATS]
                                     the POST /bench body the console sends, printed: MODE alone, pair, or
                                     pair:LEADER_RANKS:WORKER_RANKS; LENGTHS comma-separated; pinned splits from
                                     JW_TP_SHARES, JW_TP_DENSE, JW_TP_PREFILL, JW_TP_PREFILL_DENSE; JW_CTX and
                                     JW_BENCH_SESSIONS override the context and the batched sessions
  arms FILE                          Benchmark arms in order, as a queue job only. FILE is JSON, a list of arms or
                                     {"arms": [...]}, each {"label", "settings": {ID: {key: value}}, one of "body"
                                     (a bench-body file, relative to FILE) or "bench" (bench-body's arguments), and
                                     optionally "timeout" (seconds), "textsEqual" (an earlier arm's label: every
                                     shared prompt's text hash must match) or "textsCompare" (an earlier arm's label:
                                     report shared prompt hash differences without stopping the job)}. Each arm writes its settings and reads
                                     them back, runs, prints its log offsets and its rows, and puts its settings
                                     back whatever ended it. A Co-Prefill arm fails when the leader's log says its
                                     helper never joined or dropped, or no row carries the helper's times; a
                                     textsEqual pair must share a prompt length. The first failure stops the rest.
                                     Before any arm runs, an arm whose model, strategy, machines, launch, lengths and
                                     settings match a finished Benchmark on its leader fails the job, naming that
                                     Benchmark, its builds and its figures (nothing is measured twice), unless the arm
                                     gives "remeasure": the reason it runs again, which is printed. An arm that a later
                                     arm's textsEqual names (a batch's shared off arm, the job's own pair) runs in this
                                     job only with "remeasure" too, and its failure gives the line to add. The leader
                                     lists its newest 512 Benchmarks, so a check over a full list says older ones are not seen
  bench-cancel HOST                  cancel HOST's running Benchmark and wait until it has stopped
  muse-restore ID BUNDLE STUDIO_NODE MBP_NODE
                                     owned Muse DFlash disk-restore proof for PP2 and PP3, in the both-Mac queue lane
  wait-build [HASH] [SECONDS]        wait until every machine reports the build HASH (default this Mac's; 900 s), or
                                     a build of the same tree (an install stamp's empty commit); fails at once when a
                                     machine holds a build the update path will not replace
  kt [--kernel] [TARGET ...]         from a branch's own worktree, committed: queue its kernel tests in the mbp lane
                                     (kt-BRANCH-COMMIT) and its model tests in the studio lane (studio-BRANCH-COMMIT:
                                     stop-host studio, then studio-test), and print the install job's --needs for
                                     both. With no TARGET, the ds4/Makefile test-* targets the branch's change reaches
                                     that have no standing pass: a model test (its recipe reads $(DS4_TEST_MODEL)) is
                                     reached when the change reaches its closure and its family, read from its target,
                                     binaries and recipe (a family folder or a GGUF arch); a ds4/ file no target
                                     builds reaches the engine's tests only when it is engine source (C, Objective-C,
                                     Metal, an included .inc, the Makefile, or under core/ or models/), so a script
                                     such as download_model.sh or a Python test reaches none. --kernel keeps the kernel
                                     tests alone (each change of a batch; the batch's model tests run once, by kt)
                                     and prints no install line. A job of named TARGETs or of --kernel is named for
                                     its targets too (kt-BRANCH-COMMIT-HASH). Refused while a job of the same name is
                                     queued or running; a job of another commit or other targets is queued beside it
  kt-run COMMIT TARGET ...           the job kt queues: COMMIT's ds4/ and scripts/ (git archive) in the branch's build
                                     folder, ~/jucee-work/sessions/BRANCH/kt-build/, then one make -j of every non-phony
                                     file in those targets' closures, then make -C ds4 TARGET there up to three at a
                                     time, a failing wave failing it after that wave's results are kept, a binaries
                                     build that fails recorded as FAIL for each target and the folder kept, each result
                                     kept against COMMIT in ~/.jucee/kt-passes.json (where mbp); the worktree is free
                                     once the job is queued.
                                     The folder is kept for the branch's next job, which writes only the files that
                                     differ (with fresh times, so make rebuilds what they reach); a folder a run left
                                     unfinished is removed first and said so, a run that is stopped removes its own,
                                     and kt-clean removes it. Refused with less than 5 GiB free on this Mac's disk
  kt-clean BRANCH                    remove BRANCH's kernel-test build folder; refused while a kt-run of it runs
  kt-wait NAME [SECONDS]             wait for any queued job NAME (kt, studio-test, arms, install, or gate) to end
                                     (default 3600 s), printing its PASS/FAIL lines and exit; run in the background
                                     instead of polling with timers or sleep loops
  kt-check BRANCH                    whether every kernel and model test BRANCH's change reaches has a standing pass:
                                     a pass, on this Mac for a kernel test and on the Studio for a model test, at a
                                     commit whose difference to BRANCH's tip does not reach that test, given no
                                     VAR=VALUE but DS4_TEST_MODEL (a run with a switch set is not the default test;
                                     the line says so when it is the only pass). Also fails on a ds4/tests/test_*.c
                                     the branch adds or changes that no test-* target builds, and on a model test
                                     whose rule the branch adds or changes that names no family
  gate-check BRANCH [--msg FILE]     whether every long-path and speed gate model BRANCH's change reaches has a
                                     standing pass in ~/.jucee/gate-passes.json covering BRANCH's tip; honors
                                     Gates: none - REASON in FILE only when no kernel files changed and no gate
                                     passes were already recorded on the branch
  studio-test TARGET ... [VAR=VALUE ...]
                                     the tests that load a model, as a queue job holding the studio lane, from a
                                     branch's own worktree, committed: export the commit's ds4/ and scripts/ (git
                                     archive) to ~/jucee-work/studio-test/, build each ds4/Makefile TARGET's binaries
                                     there, so a commit made in the worktree meanwhile changes nothing it copies;
                                     copy that ds4/ without objects to the Studio, run each
                                     TARGET's recipe there, its continued lines joined, with each VAR=VALUE given to
                                     make and exported to the recipe's environment (the first failure failing it),
                                     then remove both copies. Without DS4_TEST_MODEL, a model test runs on its
                                     family's gate model: the Studio registry's entry of that family (its gguf.arch)
                                     that both gates' stores hold, the smallest resident one, at its registry path.
                                     Each result is kept in ~/.jucee/kt-passes.json (where studio, the model's id, and
                                     each VAR=VALUE given but DS4_TEST_MODEL: a run given any is not the target's
                                     standing pass). Refused while the Studio holds a model or has less free memory
                                     than the largest model's resident bytes
  studio-recipe NAME.sh NEED_GIB [VAR=VALUE ...]
                                     a recipe that builds a model file, run on the Studio as a queue job holding the
                                     studio lane, from a branch's own worktree, committed: export the commit's
                                     recipes/ and ds4/gguf-tools/ (git archive), copy them to the Studio, and run
                                     sh NAME.sh in that recipes/ folder with each VAR=VALUE in its environment (a
                                     value starting ~/ is under the Studio's home), its output in the job's log;
                                     then remove both copies. NAME.sh is a file directly in the commit's recipes/.
                                     Refused while the Studio holds a model, and when writing NEED_GIB more would
                                     leave its models disk under the free space the app keeps. Stopped after
                                     JW_STUDIO_RECIPE_TIMEOUT seconds (6 h), and when the job is stopped. A recipe
                                     is no test: nothing is kept in ~/.jucee/kt-passes.json
  reach FILE ...                     per family and gate, which of FILEs reach it (scripts/gate_reach.py), then the
                                     kernel tests and the model tests on the Studio they reach
  profile ID PROMPTFILE OUTDIR TAG [OUT] [SECONDS] [N]
                                     as a queue job, with ID already serving: Metal System Trace with the shader
                                     profiler on, recording every process on each Mac running a rank for SECONDS (40)
                                     during N requests of PROMPTFILE sent at once (1), each its own prompt, OUT tokens
                                     out (16); N up to the entry's batchedSession records its batched step. Run it
                                     several times with different TAGs on one launch. A Mac whose recording holds no
                                     shader samples records again during other requests, up to 3 recordings; then the
                                     job fails. Refused while another xctrace runs on a Mac. The profiler's scratch in
                                     each Mac's temp folder (xrgpu_aps_*, instruments*.ktrace) that no process holds
                                     open is removed before and after each recording; each Mac then needs SECONDS x
                                     0.5 GiB free there plus 5 GiB for the trace, or the job is refused with the
                                     seconds that fit
  profile-export OUTDIR              as a queue job, after the model has stopped: each recording's shader, encoder
                                     and GPU tables exported to OUTDIR and each Mac's kernels by GPU time; a Mac with
                                     no shader rows fails. Traces are deleted after (JW_KEEP_TRACE=1 keeps them)
  machine-state HOST                 one line: off, failed, unreachable, or the state and model it serves
  job-check LINE                     whether a queue job's command line is commands and not a hand-written script; a
                                     gate job naming a model its checkout's change does not reach is refused; a
                                     FAIL line says what is wrong and what to use
  stop                               DELETE /instance on this Mac and the Studio, wait until both are off;
                                     refused while either is answering (JW_FORCE_STOP=1 overrides)
  stop-host HOST                     DELETE /instance on HOST alone, wait until it is off; refused
                                     while it is answering (JW_FORCE_STOP=1 overrides)
  rate HOST ID PROMPTFILE [N]        N chat requests of the prompt (max_tokens 1); the engine's own chunk lines
  score HOST ID FIXTUREDIR           every case of a fixture scored (score_continuation); mean NLL a token
  logs HOST [PATTERN]                the engine log's lines matching PATTERN
  log-mark HOST                      a mark of where HOST's log ends now, GEN:BYTES (BYTES alone from a supervisor
                                     whose /logs names no generation), for log-since to read forward from
  log-since HOST MARK                HOST's log from MARK to its end now, paged forward through a rotation into
                                     the new file; FAIL when the log rotated twice since MARK, when MARK is not a
                                     mark, or when a mark without a generation is past the log's end (the whole
                                     log when MARK is empty)
  prompt HOST ID TOKENS OUT          a prompt of about TOKENS tokens of ID cut from bench/corpus.txt, cut as the
                                     app's benchmark cuts its own (two warm-up requests count the tokens a
                                     character), written to OUT
  conc HOST ID [COUNTS] [ROUNDS] [TEMPERATURE] [IGNORE_EOS] [SPREAD]
                                     COUNTS (default 1,2,4,8) requests at once, ROUNDS rounds (default 3; fewer than 3
                                     is refused: a difference is called only where rounds do not overlap): each
                                     a 1,280-token prompt cut from the corpus, 512 tokens out; TEMPERATURE
                                     (default 0: greedy); IGNORE_EOS (default 1: the whole length; 0: a request
                                     may stop at its end token); SPREAD (default 0: every request starts at once;
                                     else seconds between one request's start and the next, so a round's wall
                                     and its (a) total include the stagger and the line says how far apart they
                                     started). Each round prints (a) total t/s over the round's wall, per request
                                     its own t/s, and from HOST's /requests records (b) the requests' decode
                                     rates summed and (c) the median step elapsed plus any /requests decodeBatches
                                     delta (steps, together, native_rows, and sessionTurns when batchLog or
                                     DS4_SERVER_BATCH_LOG is active; JW_CONC_REQUIRE_NATIVE=1 fails fast if a
                                     batch of 2+ requests runs together with zero native_rows); then a line a
                                     COUNT with each figure's range over the rounds
  host NAME                          the address NAME is reached at
  machines [ALONE]                   this Mac and every machine on its /peers, a line each: ADDRESS, SSH HOST
                                     (- for this Mac), 1 when a run on ALONE alone watches it (every machine
                                     when ALONE is not given, else ALONE alone) or 0, and NAME, tab-separated

A HOST is mbp (also this or local: this Mac), studio, another machine's name on this Mac's /peers (a part of it
is enough when one machine has it), or an address. A machine's address is the one its peer row gives: its
address on the network first, then its host name, then its measured route, so ssh meets an address it knows; a
launch body still names the route, as the console's does. The Studio is the machine whose name
says Studio, or the one other machine when there is just one. The port is JUCEE_PORT, else ~/.jucee/port, else
8000 (the machines of a cluster share it); the cluster's API key is JUCEE_API_KEY, else this Mac's own.
JUCEE_PHASE_GUARD names a check run before every launch, which a failure of refuses; unset, no check runs.
JW_WORKER_ADDR dials the worker at that address instead of its route; JW_TRANSPORT sets a tensor launch's
transport; JW_TP_SHARES, JW_TP_DENSE, JW_TP_PREFILL and JW_TP_PREFILL_DENSE pin its split, and
JW_ALLOW_UNPINNED=1 lets a world above two ranks through without one.
"""
import fcntl, hashlib, importlib.util, inspect, json, os, plistlib, pwd, re, shlex, shutil, signal, socket, statistics, subprocess, sys, tempfile, threading, time, urllib.error, urllib.parse, urllib.request, uuid
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path
import xml.etree.ElementTree as ET

MBP = "127.0.0.1"
THIS_MAC = ("mbp", "this", "local", "localhost", MBP)
REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DS4 = os.path.join(REPO, "ds4")
CORPUS = os.path.join(REPO, "bench", "corpus.txt")
sys.path.insert(0, os.path.join(REPO, "scripts"))
import gate_reach
CONC_PROMPT_TOKENS, CONC_OUT_TOKENS = 1280, 512
SERVING = ("ready", "running", "serving", "up")


def _port():
    try:
        return int(os.environ.get("JUCEE_PORT") or open(os.path.expanduser("~/.jucee/port")).read().strip())
    except (OSError, ValueError):
        return 8000


PORT = _port()
_KEY = []


def api_key():
    if not _KEY:
        key = os.environ.get("JUCEE_API_KEY", "").strip()
        if not key:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/cluster/apikey", timeout=5) as r:
                    key = json.loads(r.read().decode()).get("apiKey") or ""
            except (OSError, ValueError):
                key = ""
        if not key:
            return ""
        _KEY.append(key)
    return _KEY[0]


def refused_before_reaching(e):
    reason = getattr(e, "reason", None)
    return ((isinstance(reason, OSError) and reason.errno in (49, 61)) or
            (isinstance(e, urllib.error.URLError) and "refused" in str(e)))


def call(host, path, body=None, method=None, timeout=60, tries=31, headers=None, *, cluster_auth=True):
    data = json.dumps(body, separators=(",", ":")).encode() if body is not None else None
    req = urllib.request.Request(f"http://{host}:{PORT}{path}", data=data, method=method or ("POST" if data else "GET"))
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items(): req.add_header(k, v)
    if cluster_auth and (key := api_key()):
        req.add_header("Authorization", f"Bearer {key}")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = json.loads(r.read().decode() or "null")
                return r.status, body
        except urllib.error.HTTPError as e:
            if e.code in (401, 503) and attempt < tries - 1:
                time.sleep(2)
                continue
            try: return e.code, json.loads(e.read().decode())
            except Exception: return e.code, None
        except Exception as e:
            if attempt < tries - 1 and refused_before_reaching(e):
                time.sleep(2)
                continue
            return 0, str(e)


_PEERS = []


def peer_rows():
    if not _PEERS:
        s, d = call(MBP, "/peers", timeout=10)
        if s != 200 or not isinstance(d, dict):
            return None
        _PEERS.append([p for p in d.get("peers") or [] if isinstance(p, dict)])
    return _PEERS[0]


def other_rows():
    return [p for p in peer_rows() or [] if not p.get("self")]


_REACHABLE = {}


def answers_as(addr, node):
    req = urllib.request.Request(f"http://{addr}:{PORT}/peers")
    if api_key():
        req.add_header("Authorization", f"Bearer {api_key()}")
    try:
        with urllib.request.urlopen(req, timeout=3) as r:
            d = json.loads(r.read().decode() or "null")
            return isinstance(d, dict) and d.get("thisNode") == node
    except Exception:
        return False


def peer_addr(p):
    recorded = p.get("ip") or p.get("host") or (p.get("route") or {}).get("addr")
    node = p.get("nodeId")
    if p.get("self") or not node:
        return recorded
    if node not in _REACHABLE:
        tries = [recorded, *(p.get("addresses") or [])]
        _REACHABLE[node] = next((a for a in tries if a and answers_as(a, node)), recorded)
    return _REACHABLE[node]


def peer_aliases(p):
    cables = [c.get("addr") for c in p.get("cables") or [] if isinstance(c, dict)]
    found = [peer_addr(p), p.get("ip"), p.get("host"), (p.get("route") or {}).get("addr"),
             *(p.get("addresses") or []), *cables]
    return {a for a in found if a}


def peer_named(name):
    want = name.lower()
    others = other_rows()
    hits = [p for p in others if want in (p.get("name") or "").lower()]
    if not hits and want == "studio" and len(others) == 1:
        hits = others
    if len(hits) > 1:
        raise SystemExit(f"{len(hits)} machines on this Mac's /peers answer to {name!r}: "
                         + ", ".join(p.get("name") or peer_addr(p) for p in hits))
    return hits[0] if hits else None


def studio():
    if peer_rows() is None:
        raise SystemExit("this Mac's supervisor did not answer /peers, so the Studio's address is not known")
    want = os.environ.get("JW_STUDIO")
    if want:
        p = peer_named(want)
        if p and peer_addr(p):
            return peer_addr(p)
        raise SystemExit(f"no machine on this Mac's /peers answers to JW_STUDIO={want!r}")
    p = peer_named("studio 1")
    if not p:
        p = peer_named("studio")
    if not p or not peer_addr(p):
        raise SystemExit("no machine on this Mac's /peers is named Studio, and there is not just one other machine")
    return peer_addr(p)


def studio2():
    if peer_rows() is None:
        raise SystemExit("this Mac's supervisor did not answer /peers, so Studio 2's address is not known")
    want = os.environ.get("JW_STUDIO2")
    if want:
        p = peer_named(want)
        if p and peer_addr(p):
            return peer_addr(p)
        raise SystemExit(f"no machine on this Mac's /peers answers to JW_STUDIO2={want!r}")
    p = peer_named("studio 2")
    if not p or not peer_addr(p):
        raise SystemExit("no machine on this Mac's /peers is named Studio 2")
    return peer_addr(p)


def host_of(name):
    if name.lower() in THIS_MAC:
        return MBP
    if name.lower() == "studio":
        return studio()
    if name.lower() == "studio2":
        return studio2()
    for p in other_rows():
        if name in peer_aliases(p):
            return peer_addr(p)
    p = peer_named(name) if peer_rows() else None
    return peer_addr(p) if p and peer_addr(p) else name


def other_of(lead):
    return MBP if lead != MBP else studio()


_HOSTS = {}


def hosts():
    if not _HOSTS:
        s = studio()
        _HOSTS.update({n: MBP for n in THIS_MAC})
        for p in other_rows():
            for alias in peer_aliases(p):
                _HOSTS.setdefault(alias, peer_addr(p))
        _HOSTS.update({"studio": s, s: s})
    return _HOSTS


def __getattr__(name):
    if name == "STUDIO":
        return studio()
    if name == "HOSTS":
        return hosts()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def state(host):
    s, d = call(host, "/instance")
    return d.get("state") if isinstance(d, dict) else f"?{s}"


def wait_state(host, wanted, limit, launched=False):
    t0 = time.time(); last = None; last_seen_starting = launched
    while time.time() - t0 < limit:
        st = state(host)
        if st != last: print(f"  {host}: {st} ({time.time()-t0:.0f}s)", flush=True); last = st
        if st in wanted: return st
        if st in ("failed",) and "failed" not in wanted: return st
        if st == "off" and last_seen_starting and "off" not in wanted: return "off"
        if st == "starting": last_seen_starting = True
        time.sleep(3)
    return state(host)


def entry(host, mid):
    s, d = call(host, "/models")
    if not isinstance(d, dict):
        return None
    for m in d.get("models") or []:
        if isinstance(m, dict) and m.get("id") == mid: return m
    return None


SETTING_KEYS = ["model","ctx","vision","specPrefill","specPrefillModel","specPrefillDraftCtx","specPrefillMinBytes",
                "mtp","mtpModel","mtpDraft","dspark","dflash","prefillChunk","batchedSession","threads","warmWeights",
                "ssdStreaming","ssdStreamingCacheExperts","ssdStreamingFullLayers","extraArgs","tpKdaSplit","tpDenseSplit",
                "tpVocabSplit","tpAttnSplit","tpSharedSplit","tpDeltaSplit","tpRowSplit","tpReducedMerge","tpFollow",
                "extraEnv",
                "temperature","top_p","top_k","min_p","maxTokens","ngramTables","ttl",
                "role","layers","coordinator","listen","transport","tensorParallel","tpDecodeLeader","tpRowsHome"]
ARM_KEYS = {"label", "settings", "body", "bench", "timeout", "textsEqual", "textsCompare", "remeasure", "expectBuild", "workerMemoryGuard"}
DRAFTER_ARM_SETTINGS = frozenset({"mtp", "mtpModel", "mtpDraft", "dflash", "dspark"})
MEMORY_GUARD_SYNC_WAIT_SECONDS = 15.0
MEMORY_GUARD_RESTORE_TRIES = 3
BENCH_CANCEL_SECONDS = 300
BENCH_TEXTS_A_LENGTH = 2
BENCH_LOAD_AND_WARM_SECONDS = 2400
UPDATE_HOLD_SECONDS = 21600
PROFILE_ATTACH_SECONDS = 8
PROFILE_TABLES = ("metal-shader-profiler-intervals", "metal-application-encoders-list", "metal-gpu-intervals")
PROFILE_TOP_KERNELS = 40
PROFILE_RECORDING = ".profile.json"
JOB_SHARED_SCRIPTS = ("~/jucee-work/scripts/jw.py", "~/jucee-work/scripts/nll.py")
JOB_PUNCTUATION = set("();<>|&")
JOB_SEPARATOR_MARKS = set(";|&()")
JOB_REDIRECTIONS = {">", ">>", "<", ">&", "<&", "&>", "&>>"}
JOB_WRAPPERS = {"env", "nohup", "time", "timeout", "command", "caffeinate", "nice", "taskpolicy", "exec"}
JOB_KEYWORDS = {"if", "then", "elif", "else", "fi", "do", "done", "!", "{", "}"}
JOB_INTERPRETER_FLAGS_WITH_VALUE = {"-W", "-X"}
JOB_SCRIPT_EXTENSIONS = {".sh", ".py", ".pl", ".rb", ".js", ".zsh", ".bash"}
JOB_INTERPRETERS = {"python", "python3", "bash", "sh", "zsh", "node", "perl", "ruby"}
JOB_SHELL_SCRIPTING = {"trap": "jw.py arms and jw.py settings put settings back by themselves",
                       "for": "jw.py arms runs arms in order", "while": "use jw.py wait-build, or qadd.sh --needs NAME",
                       "until": "use jw.py wait-build, or qadd.sh --needs NAME"}
JOB_REPLACED_PROGRAMS = {"curl": "jw.py has the app's API", "jcurl": "jw.py has the app's API",
                         "xcrun": "use jw.py profile", "xctrace": "use jw.py profile",
                         "ssh": "jw.py reaches the other Mac", "scp": "jw.py reaches the other Mac",
                         "eval": "name each command", "xargs": "name each command", "sudo": "a job needs no root"}
SHADER_PROFILER_KEYS = ("shaderprofiler", "shaderprofilerinternal")
XCODE_DEVELOPER = "/Applications/Xcode.app/Contents/Developer"
SYSTEM_TRACE_TEMPLATE = ("/Applications/Xcode.app/Contents/Applications/Instruments.app/Contents/Packages/GPU.instrdst/"
                         "Contents/Templates/Metal System Trace.tracetemplate")
PROFILE_MIN_FREE_BYTES = 5 * 1024 ** 3
PROFILE_SCRATCH_BYTES_PER_SECOND = 512 * 1024 ** 2
PROFILE_SCRATCH_NAMES = ("xrgpu_aps_*", "instruments*.ktrace")
PROFILE_TRIES = 3
PROFILE_SAMPLE_SCHEMA = "gpu-shader-profiler-interval"
PROFILE_EMPTY_STORE_BYTES = 1024
PROFILE_RECORD_SAVE_FACTOR = 10
PROFILE_RECORD_SLACK_SECONDS = 300
PROFILE_STOP_WAIT_SECONDS = 200
PROFILE_STOP_POLL_SECONDS = 5
PROFILE_SCRATCH_CLEAR = """import glob, os, stat, subprocess, sys
if subprocess.run(["pgrep", "-x", "xctrace"], capture_output=True).returncode != 1:
    sys.exit("an xctrace is running here, or pgrep failed, so nothing was removed")
temp = subprocess.run(["getconf", "DARWIN_USER_TEMP_DIR"], capture_output=True, text=True, check=True).stdout.strip()
paths = {}
for pattern in sys.argv[1:]:
    for path in glob.glob(os.path.join(temp, pattern)):
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid(): paths[os.path.realpath(path)] = path
held = set()
if paths:
    r = subprocess.run(["lsof", "-F", "n", "--"] + sorted(paths), capture_output=True, text=True)
    noise = [line for line in r.stderr.splitlines() if line.strip() and not line.endswith("No such file or directory")]
    if r.returncode not in (0, 1) or noise:
        sys.exit("lsof could not say which files are open, so nothing was removed: " + r.stderr.strip()[-300:])
    held = {os.path.realpath(line[1:]) for line in r.stdout.splitlines() if line.startswith("n")} & set(paths)
count = size = 0
for real, path in sorted(paths.items()):
    if real in held: continue
    try:
        st = os.lstat(path)
        os.remove(path)
    except FileNotFoundError:
        continue
    count, size = count + 1, size + st.st_size
print(count, size, len(held))
"""
PROFILE_SHADER_STORE = """import glob, os, sys, zlib
for store in sorted(glob.glob(os.path.join(sys.argv[1], "corespace", "run1", "core", "stores", "indexed-store-*"))):
    try:
        with open(os.path.join(store, "schema.xml"), "rb") as f: schema = zlib.decompress(f.read())
    except (OSError, zlib.error):
        continue
    if b'name="' + sys.argv[2].encode() + b'"' in schema:
        bulk = os.path.join(store, "bulkstore")
        print(os.path.getsize(bulk) if os.path.exists(bulk) else 0)
        break
"""


def setting_value(v):
    if v in ("true", "false"): return v == "true"
    if v.lstrip("-").isdigit(): return int(v)
    return v


JOURNAL = os.path.expanduser("~/.jucee/jw-settings-journal.json")


def settings_text(v):
    if v is None: return ""
    if isinstance(v, bool): return "true" if v else "false"
    try:
        return repr(float(v))
    except (TypeError, ValueError):
        return str(v)


def journal(change):
    with open(JOURNAL + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            rows = json.load(open(JOURNAL))
            if not isinstance(rows, list): raise ValueError("it does not hold a list")
        except FileNotFoundError:
            rows = []
        except (OSError, ValueError) as e:
            raise SystemExit(f"FAIL {JOURNAL} cannot be read ({e}): it holds the settings jobs still have to put back, "
                             f"so nothing was changed; repair it, or move it aside once its rows are dealt with")
        kept, out = change(rows)
        with open(JOURNAL + ".new", "w") as f:
            json.dump(kept, f, indent=1)
        os.replace(JOURNAL + ".new", JOURNAL)
    return out


def remember(job, host, mid, was, written):
    def change(rows):
        for k, v in written.items():
            same = next((r for r in rows if (r["job"], r["host"], r["id"], r["key"]) == (job, host, mid, k)), None)
            if same:
                same["new"] = v
            elif settings_text(was.get(k)) != settings_text(v):
                rows.append({"job": job, "host": host, "id": mid, "key": k, "old": was.get(k), "new": v,
                             "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        return rows, None
    journal(change)


def unknown_keys(kvs):
    bad = [kv.split("=", 1)[0] for kv in kvs if kv.split("=", 1)[0] not in SETTING_KEYS]
    if bad: print(f"FAIL no setting {', '.join(bad)}; the settings are: {' '.join(SETTING_KEYS)}")
    return bool(bad)


def job_covers(job, row_job):
    return row_job == job or (job != "" and row_job.startswith(job + "/"))


def cmd_settings_restore(job=None, machine=None):
    job = os.environ.get("JW_JOB", "") if job is None else job
    only = host_of(machine) if machine else None
    all_job_rows = journal(lambda all_rows: (all_rows, [r for r in all_rows
                                                        if (r["job"] != "" if job == "all" else job_covers(job, r["job"]))]))
    still_held = {(r["id"], r["key"]) for r in all_job_rows if only is not None and r["host"] != only}
    rows = [r for r in all_job_rows if only is None or r["host"] == only]
    ok = True
    for host, mid in sorted({(r["host"], r["id"]) for r in rows}):
        mine = [r for r in rows if (r["host"], r["id"]) == (host, mid)]
        deferred = [r for r in mine if (mid, r["key"]) in still_held]
        active = [r for r in mine if (mid, r["key"]) not in still_held]
        for r in deferred:
            print(f"{host}: {mid} {r['key']} deferred while another machine in this job still holds it")
        if not active:
            continue
        e = entry(host, mid)
        if not e:
            print(f"FAIL {host}: {mid} could not be read, its settings were not put back")
            ok = False
            continue
        body = {"id": mid}
        for k in SETTING_KEYS:
            if k in e and e[k] is not None: body[k] = e[k]
        back = []
        for r in active:
            if settings_text(e.get(r["key"])) == settings_text(r["old"]):
                print(f"{host}: {mid} {r['key']} is already back")
            elif settings_text(e.get(r["key"])) == settings_text(r["new"]):
                body[r["key"]] = "" if r["old"] is None else r["old"]
                back.append(r["key"])
            else:
                print(f"{host}: {mid} {r['key']} was changed by someone else, left as it is")
        if back:
            s, _ = call(host, "/models", body)
            print(f"{host}: {mid} put back {' '.join(back)}: HTTP {s}")
            if s != 200:
                ok = False
                continue
        done = {(r["job"], r["key"]) for r in active}
        journal(lambda all_rows: ([r for r in all_rows if not ((r["host"], r["id"]) == (host, mid) and (r["job"], r["key"]) in done)], None))
    return ok


def cmd_settings(mid, *kvs):
    if unknown_keys(kvs): return False
    keep_settings = os.environ.get("JW_SETTINGS_KEEP") == "1"
    if not keep_settings: journal(lambda rows: (rows, None))
    lane = os.environ.get("JW_LANE")
    if lane in ("mbp", "studio", "studio2"):
        own = host_of(lane)
        for other in machine_hosts():
            if other == own:
                continue
            st_code, inst = call(other, "/instance", timeout=5, tries=1)
            if (st_code == 200 and isinstance(inst, dict) and inst.get("modelId") == mid and
                    inst.get("state") not in (None, "", "off", "failed")):
                print(f"FAIL {other} is currently running {mid}, so changing its synced setting on {lane} would replicate to {other}")
                return False
    ok = True
    hosts = tuple(settings_hosts())
    before = {host: entry(host, mid) for host in dict.fromkeys(hosts + tuple(machine_hosts()))}
    for host in hosts:
        e = entry(host, mid)
        if not e: print(f"{host}: no entry {mid}"); ok = False; continue
        body = {"id": mid}
        for k in SETTING_KEYS:
            if k in e and e[k] is not None: body[k] = e[k]
        written = {}
        for kv in kvs:
            k, v = kv.split("=", 1)
            body[k] = written[k] = setting_value(v)
        s, d = call(host, "/models", body)
        if s == 200 and not keep_settings:
            for seen, was in before.items():
                if was: remember(os.environ.get("JW_JOB", ""), seen, mid, was, written)
        e2 = entry(host, mid) or {}
        print(f"{host}: settings HTTP {s}; now specPrefill={e2.get('specPrefill')} extraEnv={e2.get('extraEnv')!r}")
        if s != 200: ok = False
    return ok


def cmd_register(host, mid, src, *kvs):
    if unknown_keys(kvs): return False
    host = host_of(host)
    e = entry(host, src)
    if not e: print(f"{host}: no entry {src}"); return False
    body = {"id": mid}
    for k in SETTING_KEYS:
        if k in e and e[k] is not None: body[k] = e[k]
    for kv in kvs:
        k, v = kv.split("=", 1)
        body[k] = setting_value(v)
    s, d = call(host, "/models", body)
    e2 = entry(host, mid) or {}
    print(f"{host}: register {mid} HTTP {s}; model={e2.get('model')!r} mtp={e2.get('mtp')}")
    return s == 200 and bool(e2)


def phase_guard():
    guard = os.environ.get("JUCEE_PHASE_GUARD")
    return not guard or _run_phase_guard(guard)


def _run_phase_guard(guard):
    try:
        r = subprocess.run([guard], capture_output=True, text=True)
    except OSError as e:
        print(f"the phase guard {guard} did not run: {e}", flush=True)
        return False
    if r.returncode != 0:
        print(r.stdout.strip(), flush=True)
        return False
    return True


def cmd_launch_alone(host, mid, seen=None):
    if not phase_guard(): return False
    host = host_of(host)
    was = last_launch(host) if seen is not None else None
    s, d = call(host, "/instance", {"modelId": mid})
    print(f"launch alone on {host}: HTTP {s} {json.dumps(d)[:200]}")
    if not 200 <= s < 300: return False
    if seen is not None:
        for _ in range(30):
            now = last_launch(host)
            if now and now != was:
                seen["launch"] = now
                break
            time.sleep(0.5)
    st = wait_state(host, SERVING, 900, launched=True)
    print(f"  -> {st}")
    return st not in ("off", "failed")


LAUNCH_GIB = 1073741824.0
LAUNCH_OVERHEAD_ARCHS = {"deepseek41", "muse-spark", "hy_v4_flash", "hy4", "ergo"}


def parse_layer_slice(text, blocks):
    if not isinstance(text, str) or ":" not in text:
        return None
    left, right = text.split(":", 1)
    if not left.isdigit():
        return None
    start = int(left)
    is_output = right == "output"
    if is_output:
        if blocks < 1:
            return None
        end = blocks - 1
    elif right.isdigit():
        end = int(right)
    else:
        return None
    if start < 0 or end < start or (blocks > 0 and end >= blocks):
        return None
    return start, end, is_output


def slice_weight_bytes(start, end, is_output, is_coord, gguf):
    blocks = int(gguf.get("blockCount") or 0)
    lb = gguf.get("layerBytes")
    if isinstance(lb, list) and blocks > 0 and len(lb) == blocks:
        total = float(sum(lb[start:end + 1]))
        embed = float(gguf.get("embedBytes") or 0)
        head = float(gguf.get("headBytes") or 0)
        arch = gguf.get("arch") or ""
        has_head = is_output or (is_coord and arch not in ("hy_v4_flash", "hy4"))
        if start == 0:
            total += embed
        if has_head:
            total += head
        return total
    resident = float(gguf.get("residentBytes") or gguf.get("fileBytes") or 0)
    if blocks > 0 and resident > 0:
        return resident * (end - start + 1) / blocks
    return 0.0


def estimate_stage_cost(stage_layers, is_coord, p_row, gguf, n_here):
    blocks = int(gguf.get("blockCount") or 0)
    if p_row and n_here == 1 and stage_layers == p_row.get("layers") and float(p_row.get("cost") or 0) > 0:
        return float(p_row["cost"])
    parsed = parse_layer_slice(stage_layers, blocks)
    if not parsed:
        return float(p_row.get("cost") or 0) if p_row else 0.0
    sf, st, s_out = parsed
    stage_w = slice_weight_bytes(sf, st, s_out, is_coord, gguf)
    if p_row and float(p_row.get("cost") or 0) > 0:
        p_cost = float(p_row["cost"])
        p_parsed = parse_layer_slice(p_row.get("layers") or "", blocks)
        if n_here == 1 and p_parsed:
            pf, pt, p_out = p_parsed
            p_w = slice_weight_bytes(pf, pt, p_out, is_coord, gguf)
            return max(0.0, p_cost + (stage_w - p_w))
        p_weights = float(p_row.get("weights") or 0)
        fixed = max(0.0, p_cost - p_weights)
        return stage_w + fixed
    return stage_w


def check_launch_fit(lead, launch, strategy=None, machines=None, label=None, sup_cache=None, force_check=True, say=print):
    if not isinstance(launch, dict) or not launch.get("modelId"):
        return True
    prefix = f"FAIL {label}" if label else "FAIL launch guard"
    mid = launch["modelId"]
    sup_map = dict(sup_cache or {})
    part_hosts = [lead]
    for m in machines or []:
        if isinstance(m, dict) and m.get("host") and m["host"] not in part_hosts:
            part_hosts.append(m["host"])
    for ph in part_hosts:
        if ph not in sup_map:
            s, d = call(ph, "/supervisor", timeout=10)
            if s == 200 and isinstance(d, dict):
                sup_map[ph] = d
    if not force_check and not any(
        isinstance((sup.get("host") or {}).get("memoryCeilingBytes"), (int, float))
        for sup in sup_map.values() if isinstance(sup, dict)
    ):
        return True
    e = entry(lead, mid) or {}
    streamed = bool(launch["ssdStreaming"]) if "ssdStreaming" in launch else bool(e.get("ssdStreaming"))
    if strategy in ("single", "pipeline", "tensor", "helper"):
        mode = strategy
    elif launch.get("tensorParallel"):
        mode = "tensor"
    elif launch.get("helper") or launch.get("role") == "helper":
        mode = "helper"
    elif launch.get("layers") or launch.get("workers"):
        mode = "pipeline"
    else:
        mode = "single"
    raw_ctx = launch.get("ctx") if launch.get("ctx") not in (None, "") else e.get("ctx")
    try:
        ctx_val = int(raw_ctx) if raw_ctx not in (None, "") else 0
    except (TypeError, ValueError):
        ctx_val = 0
    lead_sup = sup_map.get(lead) or {}
    lead_id = lead_sup.get("nodeId")
    if not lead_id:
        for m in machines or []:
            if isinstance(m, dict) and m.get("host") == lead and m.get("nodeId"):
                lead_id = m["nodeId"]
                break
    if not lead_id:
        lead_id = this_node(lead)
    ceil_by_node = {}
    guard_by_node = {}
    name_by_node = {}
    for ph, sup in sup_map.items():
        nid = sup.get("nodeId")
        if not nid:
            continue
        name_by_node[nid] = ph
        hinfo = sup.get("host")
        if isinstance(hinfo, dict):
            if isinstance(hinfo.get("memoryCeilingBytes"), (int, float)) and hinfo["memoryCeilingBytes"] > 0:
                ceil_by_node[nid] = float(hinfo["memoryCeilingBytes"])
            if hinfo.get("memoryGuard") in ("aggressive", "balanced"):
                guard_by_node[nid] = hinfo["memoryGuard"]
    workers = [w for w in (launch.get("workers") or []) if isinstance(w, dict)]
    need_worker_resolve = any(
        not w.get("node") and w.get("host") not in (None, "", "localhost", "127.0.0.1") and w.get("host") not in sup_map
        for w in workers
    )
    peer_list = None
    addr_to_node = {}

    def load_peers():
        nonlocal peer_list
        if peer_list is not None:
            return
        peer_list = peers(lead)
        for p in peer_list:
            if not isinstance(p, dict):
                continue
            nid = p.get("nodeId")
            if not nid:
                continue
            for key in ("host", "ip", "name"):
                val = p.get(key)
                if isinstance(val, str) and val:
                    addr_to_node.setdefault(val, nid)
            route = p.get("route")
            if isinstance(route, dict) and isinstance(route.get("addr"), str) and route["addr"]:
                addr_to_node.setdefault(route["addr"], nid)
            for addr in p.get("addresses") or []:
                if isinstance(addr, str) and addr:
                    addr_to_node.setdefault(addr, nid)
            for cable in p.get("cables") or []:
                if isinstance(cable, dict) and isinstance(cable.get("addr"), str) and cable["addr"]:
                    addr_to_node.setdefault(cable["addr"], nid)
            probe = p.get("probe")
            sup_p = probe.get("supervisor") if isinstance(probe, dict) else None
            hinfo = sup_p.get("host") if isinstance(sup_p, dict) else None
            if not isinstance(hinfo, dict):
                hinfo = p.get("host") if isinstance(p.get("host"), dict) else None
            if isinstance(hinfo, dict):
                if nid not in ceil_by_node and isinstance(hinfo.get("memoryCeilingBytes"), (int, float)) and hinfo["memoryCeilingBytes"] > 0:
                    ceil_by_node[nid] = float(hinfo["memoryCeilingBytes"])
                if nid not in guard_by_node and hinfo.get("memoryGuard") in ("aggressive", "balanced"):
                    guard_by_node[nid] = hinfo["memoryGuard"]
            if nid not in name_by_node:
                pname = p.get("name") or (p.get("host") if isinstance(p.get("host"), str) else None)
                if pname:
                    name_by_node[nid] = pname

    if need_worker_resolve:
        load_peers()

    def worker_node_id(w):
        wnode = w.get("node")
        if wnode:
            return wnode
        whost = w.get("host")
        if whost in ("localhost", "127.0.0.1"):
            return lead_id
        if whost in sup_map:
            return sup_map[whost].get("nodeId")
        if whost in addr_to_node:
            return addr_to_node[whost]
        return None

    members = []
    for nid in ([lead_id]
                + [m.get("nodeId") for m in (machines or []) if isinstance(m, dict)]
                + [worker_node_id(w) for w in workers]
                + [sup.get("nodeId") for sup in sup_map.values() if isinstance(sup, dict)]):
        if nid and nid not in members:
            members.append(nid)
    for m in machines or []:
        if isinstance(m, dict) and m.get("nodeId") and m.get("host") and m["nodeId"] not in name_by_node:
            name_by_node[m["nodeId"]] = m["host"]
    if any(nid not in guard_by_node or nid not in ceil_by_node for nid in members):
        load_peers()
    req = {"model": mid, "placement": mode, "leaderPicked": True, "streamRun": streamed, "displace": True}
    if lead_id:
        req["node"] = lead_id
    if members:
        req["members"] = members
    if ctx_val > 0:
        req["ctx"] = ctx_val
    s, planned = call(lead, "/plan", req, timeout=30)
    if s != 200 or not isinstance(planned, dict):
        say(f"{prefix}: could not verify live /plan on {lead} (HTTP {s}); refusing launch")
        return False
    refusal = planned.get("refusalSized") or planned.get("refusal") or ""
    if refusal:
        say(f"{prefix}: live /plan refuses {mid} ({mode}, ctx {ctx_val or '?'}): {refusal}")
        return False
    plan_obj = planned.get("plan") or {}
    issues = plan_obj.get("issues") or []
    for issue in issues:
        if isinstance(issue, dict) and issue.get("level") == "error" and issue.get("text"):
            say(f"{prefix}: live /plan refuses {mid} ({mode}, ctx {ctx_val or '?'}): {issue['text']}")
            return False
    if streamed:
        return True
    for c in planned.get("ceilings") or []:
        if isinstance(c, dict) and c.get("id") and float(c.get("ceiling") or 0) > 0:
            ceil_by_node.setdefault(c["id"], float(c["ceiling"]))
    per_list = [p for p in (plan_obj.get("per") or []) if isinstance(p, dict)]
    per_by_node = {p["id"]: p for p in per_list if p.get("id")}
    gguf = e.get("gguf") or {}
    arch = gguf.get("arch") or ""
    has_overhead = arch in LAUNCH_OVERHEAD_ARCHS
    if mode == "single":
        p0 = per_by_node.get(lead_id) or (per_list[0] if per_list else None)
        if p0:
            cost = float(p0.get("cost") or 0)
            ceil = ceil_by_node.get(p0.get("id") or lead_id, 0.0)
            if float(p0.get("over") or 0) > 0 or (ceil > 0 and cost > ceil):
                say(f"{prefix}: {mid} (single, ctx {ctx_val or '?'}) needs {cost / LAUNCH_GIB:.2f} GiB on "
                    f"{name_by_node.get(lead_id, lead)}, above its {ceil / LAUNCH_GIB:.2f} GiB live ceiling")
                return False
        for issue in issues:
            if isinstance(issue, dict) and issue.get("size") and issue.get("text"):
                say(f"{prefix}: {mid} (single, ctx {ctx_val or '?'}): {issue['text']}")
                return False
        return True
    if mode == "pipeline":
        stages_by_node = {}
        if launch.get("layers"):
            stages_by_node.setdefault(lead_id, []).append(
                (launch["layers"], int(launch.get("ceilingPermille") or 0), True))
        for w in workers:
            if not w.get("layers"):
                continue
            wnode = worker_node_id(w)
            stages_by_node.setdefault(wnode, []).append(
                (w["layers"], int(w.get("ceilingPermille") or 0), False))
        plan_split = " | ".join(p["layers"] for p in per_list if p.get("layers"))
        for nid, node_stages in stages_by_node.items():
            ceil = ceil_by_node.get(nid, 0.0)
            if ceil <= 0:
                continue
            guard = guard_by_node.get(nid, "aggressive")
            cushion = (2.0 if guard == "balanced" else 1.0) * LAUNCH_GIB if has_overhead else 0.0
            p_row = per_by_node.get(nid)
            n_here = len(node_stages)
            total_need = 0.0
            for stage_layers, permille, is_coord in node_stages:
                est_cost = estimate_stage_cost(stage_layers, is_coord, p_row, gguf, n_here)
                need = max(0.0, est_cost - cushion)
                total_need += need
                limit = ceil * permille / 1000.0 if 1 <= permille <= 1000 else ceil / max(1, n_here)
                if need > limit:
                    hint = f" (live /plan recommends {plan_split})" if plan_split else ""
                    say(f"{prefix}: {mid} ({stage_layers}, ctx {ctx_val or '?'}) needs {need / LAUNCH_GIB:.2f} GiB on "
                        f"{name_by_node.get(nid, nid or lead)} ({guard} guard), above its {limit / LAUNCH_GIB:.2f} GiB "
                        f"live ceiling{hint}")
                    return False
            if n_here > 1 and total_need > ceil:
                hint = f" (live /plan recommends {plan_split})" if plan_split else ""
                say(f"{prefix}: {mid} ({n_here} stages, ctx {ctx_val or '?'}) needs {total_need / LAUNCH_GIB:.2f} GiB on "
                    f"{name_by_node.get(nid, nid or lead)} ({guard} guard), above its {ceil / LAUNCH_GIB:.2f} GiB "
                    f"live ceiling{hint}")
                return False
        return True
    if mode == "tensor":
        if plan_obj.get("ok") is False or plan_obj.get("fits") is False:
            say(f"{prefix}: live /plan says {mid} (tensor, ctx {ctx_val or '?'}) does not fit on these machines")
            return False
        for p in per_list:
            if float(p.get("over") or 0) > 0:
                nid = p.get("id")
                say(f"{prefix}: {mid} (tensor, ctx {ctx_val or '?'}) exceeds live ceiling on "
                    f"{name_by_node.get(nid, nid or lead)} by {float(p['over']) / LAUNCH_GIB:.2f} GiB")
                return False
        if launch.get("tpShares"):
            try:
                asked = [int(x.strip()) for x in str(launch["tpShares"]).split(",") if x.strip()]
            except ValueError:
                asked = []
            exp_bytes = float(gguf.get("expertBytes") or 0)
            if len(asked) == len(per_list) and exp_bytes > 0:
                for count, p in zip(asked, per_list):
                    p_exp = p.get("experts")
                    p_tot = p.get("expertTotal")
                    if p_exp and p_tot and count > p_exp:
                        est = float(p.get("cost") or 0) + (count - p_exp) * (exp_bytes / p_tot)
                        nid = p.get("id")
                        ceil = ceil_by_node.get(nid, 0.0)
                        if ceil > 0 and est > ceil:
                            say(f"{prefix}: {mid} pinned tpShares {launch['tpShares']} needs {est / LAUNCH_GIB:.2f} GiB "
                                f"on {name_by_node.get(nid, nid or lead)}, above its {ceil / LAUNCH_GIB:.2f} GiB live ceiling")
                            return False
        return True
    return True


def cmd_launch_body(host, path):
    if not phase_guard(): return False
    host = host_of(host)
    with open(os.path.expanduser(path)) as f: d = json.load(f)
    body = d.get("launch") if isinstance(d.get("launch"), dict) else d
    if not body.get("modelId"):
        print(f"FAIL {path}: no modelId in the launch body")
        return False
    if not check_launch_fit(host, body, strategy=d.get("strategy"), machines=d.get("machines"), label=path):
        return False
    s, r = call(host, "/instance", body)
    print(f"launch body on {host}: HTTP {s} {json.dumps(r)[:200]}")
    if not 200 <= s < 300: return False
    st = wait_state(host, SERVING, 900, launched=True)
    print(f"  -> {st}")
    return st not in ("off", "failed")

def peers(host):
    s, d = call(host, "/peers")
    return (d or {}).get("peers", [])


def this_node(host):
    s, d = call(host, "/peers")
    return d.get("thisNode") if isinstance(d, dict) else None


def routed_peer(lead, node):
    w = None
    for attempt in range(18):
        w = next((p for p in peers(lead) if not p.get("self") and p.get("nodeId") == node), None)
        if w and (w.get("route") or {}).get("addr"): break
        time.sleep(5)
    return w


def planner_pair_shares(mid, leader="studio"):
    lead = host_of(leader)
    w = routed_peer(lead, this_node(other_of(lead)))
    if not w or not (w.get("route") or {}).get("addr"): return None
    ranks = f"self,{w['route']['addr']}:{w.get('port', PORT)}"
    s, d = call(lead, f"/tensor/shares?model={mid}&ranks={ranks}")
    if not (200 <= s < 300) or not isinstance(d, dict) or not d.get("shares"): return None
    j = lambda k: ",".join(str(x) for x in d[k]) if d.get(k) else ""
    return (j("shares"), j("denseShares"), j("prefillShares"))


def pair_launch_body(mid, leader, leader_ranks, worker_ranks, say=print):
    lead = host_of(leader); worker = other_of(lead)
    if not within_lane([this_node(lead), this_node(worker)], f"a pair of {mid}"): return None
    w = routed_peer(lead, this_node(worker))
    if not w: say("no peer for the worker in the leader's view"); return None
    if not (w.get("route") or {}).get("addr"):
        say("STOP: the leader has no measured route to the worker (it would dial", w.get("ip") or w.get("host"), ")"); return None
    addr = w["route"]["addr"]
    if os.environ.get("JW_WORKER_ADDR"): addr = os.environ["JW_WORKER_ADDR"]
    say("worker route:", w["route"], "dialed at", addr)
    transport = os.environ.get("JW_TRANSPORT", "auto")
    workers = [{"host": addr, "port": w.get("port", PORT), "node": w.get("nodeId"), "modelId": mid,
                "role": "worker", "tensorParallel": True, "transport": transport}] * max(1, int(worker_ranks))
    lead_id = this_node(lead)
    first = str(leader_ranks).endswith("f")
    extras = [{"host": "localhost", "port": PORT, "node": lead_id, "modelId": mid,
               "role": "worker", "tensorParallel": True, "transport": transport}
              for k in range(max(0, int(str(leader_ranks).rstrip("f")) - 1))]
    workers = extras + workers if first else workers + extras
    if len(workers) + 1 > 2 and not os.environ.get("JW_TP_SHARES") and os.environ.get("JW_ALLOW_UNPINNED") != "1":
        say(f"STOP: {len(workers) + 1} ranks of {mid} with no pinned split (JW_TP_SHARES); not launched")
        return None
    body = {"modelId": mid, "role": "coordinator", "coordinator": "", "listen": "0.0.0.0 9911",
            "tensorParallel": True, "transport": transport, "tpWorkers": len(workers) + 1,
            "workers": workers}
    for var, key in (("JW_TP_SHARES", "tpShares"), ("JW_TP_DENSE", "tpDenseShares"),
                     ("JW_TP_PREFILL", "tpPrefillShares"), ("JW_TP_PREFILL_DENSE", "tpPrefillDenseShares")):
        if os.environ.get(var): body[key] = os.environ[var]
    return lead, worker, w, addr, body


def cmd_launch_pair(mid, leader="studio", leader_ranks="1", worker_ranks="1"):
    if not phase_guard(): return False
    built = pair_launch_body(mid, leader, leader_ranks, worker_ranks)
    if not built: return False
    lead, worker, _, addr, body = built
    s, d = call(lead, "/instance", body)
    print(f"launch pair, leader {lead}, worker {addr}: HTTP {s} {json.dumps(d)[:200]}")
    if not 200 <= s < 300: return False
    st = wait_state(lead, SERVING, 1200, launched=True)
    print(f"  -> leader {st}, worker {state(worker)}")
    return st not in ("off", "failed")


def cmd_launch_pipe(mid, leader_layers, worker_layers, leader="studio"):
    if not phase_guard(): return False
    lead = host_of(leader); worker = other_of(lead)
    w = routed_peer(lead, this_node(worker))
    if not w or not (w.get("route") or {}).get("addr"):
        print("STOP: the leader has no measured route to the worker"); return False
    addr = w["route"]["addr"]
    body = {"modelId": mid, "role": "coordinator", "layers": leader_layers, "coordinator": "", "listen": "0.0.0.0 9911",
            "workers": [{"host": addr, "port": w.get("port", PORT), "node": w.get("nodeId"), "modelId": mid,
                         "role": "worker", "listen": "0.0.0.0 9913", "layers": worker_layers}]}
    machines = [{"host": lead, "nodeId": this_node(lead)}, {"host": worker, "nodeId": w.get("nodeId")}]
    if not check_launch_fit(lead, body, strategy="pipeline", machines=machines, label=f"pipeline {mid}"):
        return False
    s, d = call(lead, "/instance", body)
    print(f"launch pipeline {leader_layers} | {worker_layers}, leader {lead}, worker {addr}: HTTP {s} {json.dumps(d)[:200]}")
    if s >= 400 or s == 0: return False
    st = wait_state(lead, SERVING, 1200, launched=True)
    print(f"  -> leader {st}, worker {state(worker)}")
    return st not in ("off", "failed")


def cmd_launch_stages(mid, leader, leader_layers, *stages):
    if not phase_guard(): return False
    lead = host_of(leader)
    other = other_of(lead)
    places = [st.split("@", 1)[1].partition("/") for st in stages]
    addr = None
    if any(host_of(where) == other for where, _, _ in places):
        w = routed_peer(lead, this_node(other))
        if w and (w.get("route") or {}).get("addr"):
            addr, onode, oport = w["route"]["addr"], w.get("nodeId"), w.get("port", PORT)
        if not addr: print("STOP: the leader has no measured route to the other machine"); return False
    workers = []
    for k, (st, (where, _, pin)) in enumerate(zip(stages, places)):
        layers = st.split("@", 1)[0]
        listen = f"0.0.0.0 {9913 + 2 * k}"
        if host_of(where) == lead:
            workers.append({"host": "localhost", "port": PORT, "modelId": mid, "role": "worker", "listen": listen,
                            "layers": layers})
        else:
            workers.append({"host": addr, "port": oport, "node": onode, "modelId": mid, "role": "worker",
                            "listen": listen, "layers": layers})
        if pin:
            workers[-1]["ceilingPermille"] = int(pin)
    body = {"modelId": mid, "role": "coordinator", "layers": leader_layers, "coordinator": "", "listen": "0.0.0.0 9911",
            "workers": workers}
    machines = [{"host": lead, "nodeId": this_node(lead)}]
    if addr:
        machines.append({"host": other, "nodeId": onode})
    if not check_launch_fit(lead, body, strategy="pipeline", machines=machines, label=f"stages {mid}"):
        return False
    s, d = call(lead, "/instance", body)
    print(f"launch pipeline {leader_layers} on {leader} | " + " | ".join(stages) + f": HTTP {s} {json.dumps(d)[:300]}")
    if s >= 400 or s == 0: return False
    st = wait_state(lead, SERVING, 1200, launched=True)
    print(f"  -> leader {st}, other machine {state(other)}")
    return st not in ("off", "failed")


def refuse_answering(host):
    s, d = call(host, "/instance")
    busy = d.get("answersInFlight") if s == 200 and isinstance(d, dict) else 0
    if busy and os.environ.get("JW_FORCE_STOP") != "1":
        print(f"FAIL stop {host}: {d.get('modelId')} (run {d.get('runId')}) is answering {busy} request(s): someone "
              f"is using it, and it is not this job's to stop (JW_FORCE_STOP=1 stops it anyway)", flush=True)
        raise SystemExit(1)


def stderr_say(*words):
    print(*words, file=sys.stderr, flush=True)


def self_row(host):
    return next((p for p in peers(host) if p.get("self")), None)


def bench_machine(row, host):
    return {"nodeId": row.get("nodeId"), "name": row.get("name") or host, "host": host, "port": row.get("port", PORT)}


def benchmark_body(mid, mode, leader, lengths, gen="256", repeats="1", say=print):
    lead = host_of(leader)
    me = self_row(lead)
    if not me:
        say(f"FAIL {lead} did not say which machine it is")
        return None
    e = entry(lead, mid)
    if not e:
        say(f"FAIL {lead}: no entry {mid}")
        return None
    machines = [bench_machine(me, lead)]
    words = mode.split(":")
    if words[0] == "alone" and len(words) == 1:
        strategy, launch = "single", {"modelId": mid}
    elif words[0] == "pair" and len(words) in (1, 3):
        built = pair_launch_body(mid, leader, *(words[1:] or ["1", "1"]), say=say)
        if not built: return None
        _, _, w, addr, launch = built
        strategy = "tensor"
        machines.append(bench_machine(w, addr))
    else:
        say(f"FAIL mode {mode}: alone, pair or pair:LEADER_RANKS:WORKER_RANKS")
        return None
    ctx = os.environ.get("JW_CTX") or e.get("ctx")
    if ctx: launch["ctx"] = str(ctx)
    launch["batchedSessions"] = int(os.environ.get("JW_BENCH_SESSIONS") or 1)
    return {"modelId": mid, "strategy": strategy, "blend": None, "launch": launch, "leader": machines[0],
            "machines": machines, "plan": None,
            "performance": {"promptLengths": [int(x) for x in str(lengths).split(",")],
                            "generationTokens": int(gen), "repeats": int(repeats)},
            "intelligence": None}


def cmd_bench_body(mid, mode, leader, lengths, gen="256", repeats="1"):
    body = benchmark_body(mid, mode, leader, lengths, gen, repeats, say=stderr_say)
    if body is None: return False
    print(json.dumps(body, indent=1))


def bench_status(host):
    s, d = call(host, "/bench", timeout=20)
    return d if isinstance(d, dict) else None


def wait_bench_stopped(host, limit=BENCH_CANCEL_SECONDS):
    deadline = time.time() + limit
    while time.time() < deadline:
        d = bench_status(host)
        if d is not None and not d.get("active"): return True
        time.sleep(3)
    return False


def cancel_bench(host):
    call(host, "/bench", None, "DELETE", timeout=20)
    return wait_bench_stopped(host)


def cmd_bench_cancel(host):
    host = host_of(host)
    d = bench_status(host)
    if d is None:
        print(f"FAIL {host} did not answer /bench")
        return False
    if not d.get("active"):
        print(f"{host}: no Benchmark is running")
        return True
    print(f"{host}: cancelling Benchmark {d.get('id')} of {d.get('modelId')}")
    if not cancel_bench(host):
        print(f"FAIL {host}: Benchmark {d.get('id')} did not stop in {BENCH_CANCEL_SECONDS} s")
        return False
    print(f"{host}: stopped")


def within_lane(nodes, what):
    lane = os.environ.get("JW_LANE")
    if not lane: return True
    mine = this_node(host_of(lane))
    if any(n != mine for n in nodes):
        print(f"FAIL {what} uses a machine this job does not hold: it holds {lane} alone")
        return False
    return True


def update_hold(hosts, on):
    held, released = [], True
    for host in hosts:
        s, d = call(host, "/update/hold", {"seconds": UPDATE_HOLD_SECONDS}, "PUT") if on else call(host, "/update/hold", None, "DELETE")
        if on and s != 200:
            print(f"FAIL {host} would not hold its update path, HTTP {s}: {json.dumps(d)[:300]}")
            update_hold(held, False)
            return False
        if not on and s != 200:
            print(f"FAIL {host} still holds its update path, HTTP {s}: {json.dumps(d)[:300]}")
            released = False
        held.append(host)
    return released


def setting_word(key, value):
    if value is True: return f"{key}=true"
    if value is False: return f"{key}=false"
    return f"{key}={value}"


def load_arms(path):
    try:
        with open(path) as f: spec = json.load(f)
    except (OSError, ValueError) as e:
        print(f"FAIL {path}: {e}")
        return None
    arms = spec.get("arms") if isinstance(spec, dict) else spec
    top_expect = spec.get("expectBuild") if isinstance(spec, dict) else None
    if not isinstance(arms, list) or not arms:
        print(f"FAIL {path} holds no arms")
        return None
    if top_expect is not None and not (isinstance(top_expect, str) and top_expect.strip()):
        print(f"FAIL {path}: expectBuild must be a non-empty string")
        return None
    seen = set()
    for n, arm in enumerate(arms):
        if isinstance(arm, dict) and top_expect and "expectBuild" not in arm:
            arm["expectBuild"] = top_expect
        where = f"arm {n + 1}" + (f" ({arm.get('label')})" if isinstance(arm, dict) and arm.get("label") else "")
        problem = None
        if not isinstance(arm, dict): problem = "is not an object"
        elif set(arm) - ARM_KEYS: problem = f"has unknown keys: {' '.join(sorted(set(arm) - ARM_KEYS))}"
        elif not arm.get("label"): problem = "has no label"
        elif arm["label"] in seen: problem = "repeats a label"
        elif ("body" in arm) == ("bench" in arm): problem = "needs exactly one of body and bench"
        elif arm.get("textsEqual") and arm.get("textsCompare"): problem = "cannot set both textsEqual and textsCompare"
        elif arm.get("textsEqual") and arm["textsEqual"] not in seen: problem = f"compares with {arm['textsEqual']}, not an earlier arm"
        elif arm.get("textsCompare") and arm["textsCompare"] not in seen: problem = f"compares with {arm['textsCompare']}, not an earlier arm"
        elif "remeasure" in arm and not (isinstance(arm["remeasure"], str) and arm["remeasure"].strip()):
            problem = "gives remeasure no reason"
        elif "expectBuild" in arm and not (isinstance(arm["expectBuild"], str) and arm["expectBuild"].strip()):
            problem = "gives expectBuild no build hash"
        elif "workerMemoryGuard" in arm and arm["workerMemoryGuard"] not in ("aggressive", "balanced"):
            problem = "gives workerMemoryGuard something other than aggressive or balanced"
        else:
            for mid, kv in (arm.get("settings") or {}).items():
                bad = [k for k in (kv if isinstance(kv, dict) else {}) if k not in SETTING_KEYS]
                if not isinstance(kv, dict): problem = f"gives {mid} settings that are not an object"
                elif bad: problem = f"sets unknown keys on {mid}: {' '.join(bad)}"
        if problem:
            print(f"FAIL {where} {problem}")
            return None
        if "body" in arm:
            file = os.path.join(os.path.dirname(os.path.abspath(path)), arm["body"])
            try:
                with open(file) as f: body = json.load(f)
            except (OSError, ValueError) as e:
                print(f"FAIL {where}: {file}: {e}")
                return None
            if not (isinstance(body, dict) and isinstance(body.get("leader"), dict) and body.get("launch")):
                print(f"FAIL {where}: {file} is not a Benchmark body")
                return None
            arm["_body"] = body
        seen.add(arm["label"])
    by_label = {arm["label"]: arm for arm in arms}
    for arm in arms:
        other = by_label.get(arm.get("textsEqual") or arm.get("textsCompare"))
        if other and arm_lengths(arm) and arm_lengths(other) and not arm_lengths(arm) & arm_lengths(other):
            print(f"FAIL {arm['label']} compares its texts with {other['label']}, but they share no prompt length")
            return None
    return arms


def arm_lengths(arm):
    if "bench" in arm: return {int(x) for x in str(arm["bench"][3]).split(",") if x.strip().isdigit()}
    perf = (arm.get("_body") or {}).get("performance") or {}
    return {int(x) for x in perf.get("promptLengths") or []}


def engine_of(host):
    s, d = call(host, "/instance", timeout=10, tries=1)
    return (d.get("engine") or {}) if s == 200 and isinstance(d, dict) else {}


def bench_machines(lead, bench_id):
    if not bench_id: return None
    s, d = call(lead, f"/bench/results/{bench_id}", timeout=30, tries=1)
    if s != 200 or not isinstance(d, dict) or not isinstance(d.get("machines"), list):
        return None
    return d["machines"]


def helper_engines(machines=None):
    if machines is not None:
        return {
            m.get("host") or m.get("name") or "?": e
            for m in machines
            if isinstance(m, dict) and (e := ((m.get("instance") or {}).get("engine") or {})).get("kind") == "helper"
        }
    return {h: e for h in machine_hosts() if (e := engine_of(h)).get("kind") == "helper"}


def path_problem(body, status, log, lost=None, machines=None):
    if body.get("strategy") != "helper": return None
    if lost: return lost
    helpers = helper_engines(machines)
    if not helpers:
        return "no machine reports a co-prefill helper, so the helper never joined"
    for host, e in helpers.items():
        if e.get("state") == "failed":
            said = (e.get("failed") or {}).get("said") or (e.get("failed") or {}).get("code") or ""
            return f"the helper on {host} failed: {said}"[:280]
        if e.get("state") not in ("seated", "serving", "serving_alone"):
            return f"the helper on {host} is {e.get('state')}, so it did not seat"
    rows = status.get("performance") or []
    if rows and not any(r.get("helper") for r in rows):
        return "no row carries the helper's times, so the helper never ran"
    return None


def machine_hosts():
    return [MBP] + [a for a in (peer_addr(p) for p in other_rows()) if a]


def settings_hosts():
    only = os.environ.get("JW_SETTINGS_ONLY")
    return [host_of(only)] if only else machine_hosts()


def ssh_name(host):
    row = next((p for p in other_rows() if peer_addr(p) == host), None)
    return (row or {}).get("host") or (row or {}).get("ip") or host


def on_host(host, command, timeout=120):
    argv = ["sh", "-c", command] if host == MBP else ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_name(host), command]
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return subprocess.CompletedProcess(argv, 124, "", str(e))


def page_line(tag, hosts):
    said = []
    for h in hosts:
        r = on_host(h, "vm_stat | grep Pageins | tr -dc 0-9", 20)
        said.append(f"{h}={r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else '?'}")
    print(f"pageins {tag} {' '.join(said)}", flush=True)


def offsets_line(tag, hosts):
    print(f"offsets {tag} " + " ".join(f"{h}={log_mark(h)}" for h in hosts), flush=True)


def bench_limit(body, arm):
    if arm.get("timeout"): return float(arm["timeout"])
    perf = body.get("performance") or {}
    gen = perf.get("generationTokens") or 256
    per_text = sum(length / 300 + gen / 5 + 30 for length in perf.get("promptLengths") or [])
    passes = (perf.get("repeats") or 1) * BENCH_TEXTS_A_LENGTH
    return BENCH_LOAD_AND_WARM_SECONDS + passes * per_text + (7200 if body.get("intelligence") else 0)


def perf_rows(label, status):
    hashes = {}
    print("\t".join(("label", "target", "text", "trial", "promptTokens", "ttft", "prefillTPS", "decodeTPS",
                     "steps", "accepted", "msPerStep", "textHash")), flush=True)
    for r in status.get("performance") or []:
        drafts = r.get("drafts") or {}
        steps, tps, out = drafts.get("steps"), r.get("tokensPerSecond"), r.get("completionTokens")
        step_ms = f"{out / tps / steps * 1000:.2f}" if steps and tps and out else ""
        print("\t".join(str(x if x is not None else "") for x in (
            label, r.get("target"), r.get("text"), r.get("trial"), r.get("promptTokens"), r.get("ttftSeconds"),
            r.get("prefillTokensPerSecond"), tps, steps, drafts.get("accepted"), step_ms, r.get("textHash"))), flush=True)
        if r.get("textHash"): hashes[(r.get("target"), r.get("text"), r.get("trial"))] = r["textHash"]
    return hashes


def texts_match(label, hashes, other, earlier, fatal=True):
    shared = [k for k in hashes if k in earlier]
    if not shared:
        print(f"FAIL {label}: no prompt in common with {other} to compare")
        return False
    differ = [k for k in shared if hashes[k] != earlier[k]]
    if differ:
        first = differ[0]
        tag = "FAIL" if fatal else "NOTE"
        print(f"{tag} {label}: {len(differ)} of {len(shared)} texts differ from {other}, "
              f"first {first} ({hashes[first]} vs {earlier[first]})", flush=True)
        return not fatal
    print(f"{label}: {len(shared)} texts equal to {other}", flush=True)
    return True


def write_arm_settings(label, settings):
    for mid, kv in settings.items():
        if not cmd_settings(mid, *[setting_word(k, v) for k, v in kv.items()]):
            print(f"FAIL {label}: writing {mid}'s settings")
            return False
        for host in settings_hosts():
            e = entry(host, mid) or {}
            for k, v in kv.items():
                if settings_text(e.get(k)) != settings_text(setting_value(setting_word(k, v).split("=", 1)[1])):
                    print(f"FAIL {label}: {host}: {mid} {k} is {e.get(k)!r} after writing {v!r}")
                    return False
    return True


def engine_memory_guard(host):
    s, d = call(host, "/engine", timeout=10, tries=1)
    if s != 200 or not isinstance(d, dict):
        return False, None, None
    raw = d.get("memoryGuardAggressive")
    return True, dict(d), "" if raw is None else str(raw)


def write_engine_memory_guard(host, value, fallback_engine=None):
    s, cur = call(host, "/engine", timeout=10, tries=1)
    base = dict(cur) if s == 200 and isinstance(cur, dict) else (dict(fallback_engine) if isinstance(fallback_engine, dict) else None)
    if base is None:
        return False, s
    body = dict(base)
    body["memoryGuardAggressive"] = value
    ps, pd = call(host, "/engine", body, timeout=10, tries=1)
    if ps != 200:
        return False, ps
    if isinstance(pd, dict) and "memoryGuardAggressive" in pd:
        return str(pd.get("memoryGuardAggressive") or "") == str(value), ps
    ok, _, now_val = engine_memory_guard(host)
    return (ok and now_val == str(value)), ps


def restore_engine_memory_guard(host, orig_val, orig_engine):
    for attempt in range(MEMORY_GUARD_RESTORE_TRIES):
        if attempt:
            time.sleep(5)
        wrote, _ = write_engine_memory_guard(host, orig_val, fallback_engine=orig_engine)
        if wrote:
            return True
    return False


def wait_peer_memory_guard(lead, worker_node, want_guard):
    if not lead or not worker_node:
        return
    deadline = time.time() + MEMORY_GUARD_SYNC_WAIT_SECONDS
    while True:
        s, d = call(lead, "/peers", timeout=10, tries=1)
        peer_rows = (d or {}).get("peers") if s == 200 and isinstance(d, dict) else None
        if not isinstance(peer_rows, list):
            return
        row = next((p for p in peer_rows if isinstance(p, dict) and p.get("nodeId") == worker_node), None)
        if not isinstance(row, dict):
            return
        probe = row.get("probe")
        sup = probe.get("supervisor") if isinstance(probe, dict) else None
        hinfo = sup.get("host") if isinstance(sup, dict) else None
        if not isinstance(hinfo, dict):
            hinfo = row.get("host") if isinstance(row.get("host"), dict) else None
        guard = hinfo.get("memoryGuard") if isinstance(hinfo, dict) else None
        if guard not in ("aggressive", "balanced") or guard == want_guard:
            return
        if time.time() >= deadline:
            return
        time.sleep(0.5)


def apply_worker_memory_guard(label, lead, body, want_guard, sup_cache, saved_guards):
    want_aggressive = want_guard == "aggressive"
    target_val = "true" if want_aggressive else "false"
    seen = set()
    for m in body.get("machines") or []:
        if not isinstance(m, dict):
            continue
        wh = m.get("host")
        if not wh or wh == lead or wh in seen:
            continue
        seen.add(wh)
        ok, orig_engine, orig_val = engine_memory_guard(wh)
        if not ok:
            print(f"FAIL {label}: {wh} did not answer /engine")
            return False
        cur_aggressive = orig_val.strip().lower() in ("true", "1")
        if cur_aggressive == want_aggressive:
            continue
        saved_guards.append((wh, orig_val, orig_engine))
        wrote, ps = write_engine_memory_guard(wh, target_val, fallback_engine=orig_engine)
        if not wrote:
            if ps not in (0, 200):
                ok_now, _, now_val = engine_memory_guard(wh)
                if ok_now and now_val == orig_val:
                    saved_guards.pop()
            print(f"FAIL {label}: {wh} refused memoryGuard={want_guard} (HTTP {ps})")
            return False
        print(f"{label}: temporarily set {wh} memoryGuard={want_guard} (was {orig_val or 'balanced'}; will restore)", flush=True)
        s_sup, d_sup = call(wh, "/supervisor", timeout=10, tries=1)
        if s_sup == 200 and isinstance(d_sup, dict):
            sup_cache[wh] = d_sup
        wait_peer_memory_guard(lead, m.get("nodeId"), want_guard)
    return True


def restore_worker_memory_guards(label, saved_guards):
    ok = True
    for wh, orig_val, orig_engine in reversed(saved_guards):
        if restore_engine_memory_guard(wh, orig_val, orig_engine):
            print(f"{label}: restored {wh} memoryGuard to {orig_val or 'balanced'}", flush=True)
        else:
            print(f"FAIL {label}: {wh} memoryGuard could not be restored to {orig_val or 'balanced'}")
            ok = False
    saved_guards.clear()
    return ok


def run_arm(arm, running, finished, saved_guards=None):
    if saved_guards is None:
        local_guards = []
        ok = False
        try:
            ok = _run_arm_inner(arm, running, finished, local_guards)
        finally:
            guards_back = restore_worker_memory_guards(arm["label"], local_guards)
        return ok and guards_back
    return _run_arm_inner(arm, running, finished, saved_guards)


def _run_arm_inner(arm, running, finished, saved_guards):
    label = arm["label"]
    hosts = machine_hosts()
    body = arm.get("_body") or benchmark_body(*arm["bench"], say=stderr_say)
    if not body: return False
    if not within_lane([m.get("nodeId") for m in body.get("machines") or []], f"{label}: the Benchmark"): return False
    if os.environ.get("JW_HOLD"): body = dict(body, holder=os.environ["JW_HOLD"])
    lead = body["leader"]["host"]
    participants = list(dict.fromkeys([lead] + [m["host"] for m in body.get("machines") or [] if m.get("host")]))
    expect_build = arm.get("expectBuild") or os.environ.get("JW_EXPECT_BUILD") or ""
    part_builds = []
    sup_cache = {}
    for ph in participants:
        s_sup, d_sup = call(ph, "/supervisor", timeout=10)
        if s_sup == 200 and isinstance(d_sup, dict):
            sup_cache[ph] = d_sup
        clamped = gate_reach.gpu_clamped_error(call, ph)
        if clamped:
            print(f"FAIL {label}: {clamped}")
            return False
        b = (sup_cache.get(ph) or {}).get("build")
        if not (isinstance(b, dict) and b.get("git")):
            b = build_of(ph)
        b_app = (b or {}).get("app") or (short_build(b) if b else None)
        if expect_build and not gate_reach.build_matches_expected(REPO, b_app, expect_build):
            print(f"FAIL {label}: {ph} runs build {b_app or '?'}, expected {expect_build}")
            return False
        part_builds.append(f"{ph}={b_app or '?'}")
    before = bench_status(lead)
    if before is None or before.get("active"):
        print(f"FAIL {label}: " + (f"{lead} did not answer /bench" if before is None else
              f"Benchmark {before.get('id')} of {before.get('modelId')} already runs on {lead}, and this job did not "
              f"start it"))
        return False
    if not write_arm_settings(label, arm.get("settings") or {}): return False
    if arm.get("workerMemoryGuard"):
        if not apply_worker_memory_guard(label, lead, body, arm["workerMemoryGuard"], sup_cache, saved_guards):
            return False
    launch = body.get("launch") or {}
    if not check_launch_fit(lead, launch, strategy=body.get("strategy"), machines=body.get("machines"),
                            label=label, sup_cache=sup_cache,
                            force_check=bool(arm.get("body") or arm.get("settings")
                                             or launch.get("layers") or launch.get("workers"))):
        return False
    offsets_line(f"{label}-start", hosts)
    start_mark = log_mark(lead)
    page_line(f"{label}-start", hosts)
    limit = bench_limit(body, arm)
    s, d = call(lead, "/bench", body, timeout=60)
    if s != 202:
        print(f"FAIL {label}: the Benchmark was refused, HTTP {s}: {json.dumps(d)[:300]}")
        return False
    bench_id = d.get("id") if isinstance(d, dict) else None
    running["host"], running["id"] = lead, bench_id
    print(f"{label}: Benchmark {bench_id} on {lead} [{', '.join(part_builds)}], limit {limit:.0f} s", flush=True)
    deadline = time.time() + limit
    status = None
    while time.time() < deadline:
        status = bench_status(lead)
        if status is not None and not status.get("active"): break
        time.sleep(5)
    else:
        print(f"FAIL {label}: still running after {limit:.0f} s; cancelled")
        return False
    running["host"] = None
    offsets_line(f"{label}-end", hosts)
    page_line(f"{label}-end", hosts)
    if bench_id and status.get("id") != bench_id:
        print(f"FAIL {label}: {lead} now reports Benchmark {status.get('id')}, not {bench_id}")
        return False
    if status.get("state") != "done" or status.get("error"):
        print(f"FAIL {label}: the Benchmark ended {status.get('state')}: {status.get('error')}")
        return False
    hashes = perf_rows(label, status)
    log, lost = log_since(lead, start_mark) if start_mark is not None else (None, None)
    machines = None
    if body.get("strategy") == "helper" and bench_id:
        machines = bench_machines(lead, bench_id)
        if machines is None:
            print(f"FAIL {label}: could not read saved Benchmark {bench_id} on {lead} to verify its helper")
            return False
    problem = path_problem(body, status, log, lost, machines)
    if problem:
        print(f"FAIL {label}: {problem}")
        return False
    if arm.get("textsEqual") and not texts_match(label, hashes, arm["textsEqual"], finished[arm["textsEqual"]]):
        return False
    if arm.get("textsCompare") and not texts_match(label, hashes, arm["textsCompare"], finished[arm["textsCompare"]],
                                                   fatal=False):
        return False
    finished[label] = hashes
    return True


def cancel_running(running):
    if not running.get("host"): return
    d = bench_status(running["host"])
    if d and d.get("active") and d.get("id") == running.get("id"):
        print(f"cancelling Benchmark {running['id']} on {running['host']}", flush=True)
        if not cancel_bench(running["host"]):
            print(f"FAIL Benchmark {running['id']} on {running['host']} did not stop", flush=True)


def stop_on_term(*_):
    sys.exit("FAIL stopped by SIGTERM")


FILE_SETTINGS = {"model", "vision", "specPrefillModel", "mtpModel"}
WORKER_FIELDS = ("node", "role", "modelId", "tensorParallel", "transport")
BENCH_LIST_CAP = 512
KERNEL_ARM_SETTINGS = {"tpKdaSplit", "tpDenseSplit", "tpVocabSplit", "tpAttnSplit",
                       "tpSharedSplit", "tpDeltaSplit", "tpRowSplit", "tpReducedMerge"}


def setting_norm(key, v):
    text = settings_text(v)
    return os.path.basename(text) if key in FILE_SETTINGS else text


def arm_settings_now(lead, mid, arm):
    e = dict(entry(lead, mid) or {})
    for k, v in ((arm.get("settings") or {}).get(mid) or {}).items():
        e[k] = setting_value(setting_word(k, v).split("=", 1)[1])
    return {k: setting_norm(k, e.get(k)) for k in SETTING_KEYS}


SINGLE_SCORE_LAUNCH_KEYS = {"modelId", "ctx", "batchedSessions", "sessionsFit", "ssdStreaming"}
TENSOR_SCORE_LAUNCH_KEYS = SINGLE_SCORE_LAUNCH_KEYS | {
    "role", "coordinator", "listen", "tensorParallel", "transport", "tpWorkers", "workers",
    "tpShares", "tpDenseShares", "tpPrefillShares", "tpPrefillDenseShares",
    "tpPrefillRowsShares", "tpWindows", "tpRowsHome",
}


def build_matches_installed(build, installed):
    if not isinstance(build, dict) or not isinstance(build.get("app"), str) or "-" in build["app"]:
        return False
    sup = build.get("git")
    sup = sup.removeprefix("jucee-supervisor-") if isinstance(sup, str) else ""
    return bool(re.fullmatch(r"[0-9a-f]{9,64}", sup)) and installed.startswith(sup)


def arm_non_drafter_settings(arm):
    return {
        mid: {k: v for k, v in kv.items() if k not in DRAFTER_ARM_SETTINGS}
        for mid, kv in (arm.get("settings") or {}).items()
        if isinstance(kv, dict) and any(k not in DRAFTER_ARM_SETTINGS for k in kv)
    }


def arm_score_capture(arm, body, configured, installed, build, *, allow_pair=False, all_builds=None):
    strategy = body.get("strategy")
    is_tensor = allow_pair and strategy == "tensor"
    if (body.get("performance") is not None or (strategy != "single" and not is_tensor) or
            body.get("blend") is not None or arm.get("textsEqual") or arm.get("textsCompare") or
            arm_non_drafter_settings(arm) or body["modelId"] in configured):
        return False
    launch = body["launch"]
    sessions = launch.get("batchedSessions")
    context = str(launch.get("ctx", ""))
    allowed = TENSOR_SCORE_LAUNCH_KEYS if is_tensor else SINGLE_SCORE_LAUNCH_KEYS
    if (set(launch) - allowed or
            launch.get("modelId") != body["modelId"] or type(sessions) is not int or sessions != 1 or
            not re.fullmatch(r"[1-9][0-9]{0,8}", context) or
            ("sessionsFit" in launch and not re.fullmatch(r"[1-9][0-9]{0,8}", str(launch["sessionsFit"])))):
        return False
    lead = body["leader"]
    machines = body["machines"]
    if not lead.get("nodeId"):
        return False
    if is_tensor:
        workers = launch.get("workers")
        node_ids = [m.get("nodeId") for m in machines]
        if (len(machines) < 2 or any(not nid for nid in node_ids) or len(set(node_ids)) != len(node_ids) or
                not any(m.get("host") == lead["host"] and m.get("nodeId") == lead["nodeId"] for m in machines) or
                launch.get("tensorParallel") is not True or launch.get("role") != "coordinator" or
                launch.get("tpWorkers") != len(machines) or not isinstance(workers, list) or
                len(workers) != len(machines) - 1 or
                any(not isinstance(w, dict) or w.get("modelId") != body["modelId"] or
                    w.get("role") != "worker" or w.get("tensorParallel") is not True for w in workers)):
            return False
        check_builds = all_builds if all_builds is not None else [build]
        if not check_builds or any(not build_matches_installed(b, installed) for b in check_builds):
            return False
    else:
        only = machines[0]
        if (len(machines) != 1 or only.get("host") != lead["host"] or
                only.get("nodeId") != lead["nodeId"] or not build_matches_installed(build, installed)):
            return False
    intel = body.get("intelligence")
    if not isinstance(intel, dict) or set(intel) != {"sets", "thinking"} or intel["thinking"] is not False:
        return False
    sets = intel["sets"]
    if not isinstance(sets, dict) or len(sets) != 1:
        return False
    ident, count = next(iter(sets.items()))
    return isinstance(ident, str) and ident.endswith("-official") and type(count) is int


def arm_quality_capture(body, gate, studio, model, installed, *, allow_pair=False):
    strategy = body.get("strategy")
    if strategy != "single" and not (allow_pair and strategy == "tensor"):
        return False
    lead, launch = body["leader"], body["launch"]
    equiv = getattr(studio, "equivalent_nodes", {studio.node})
    node_hosts = getattr(studio, "node_hosts", {studio.node: studio.host})
    if lead["nodeId"] not in equiv:
        return False
    expected_host = node_hosts.get(lead["nodeId"])
    if not expected_host or lead["host"] != expected_host:
        return False
    e = model
    if (any(e.get(k) not in (None, "", False) for k in
            ("extraArgs", "extraEnv", "role", "layers", "coordinator", "listen", "transport", "tensorParallel")) or
            any(v not in (None, "") for k, v in e.items() if k.startswith("tp") and k[2:3].isupper()) or
            ("ssdStreaming" in launch and launch["ssdStreaming"] is not bool(e.get("ssdStreaming")))):
        return False
    context = int(launch["ctx"])
    sets = body["intelligence"]["sets"]
    suite = gate.suite_at(REPO, installed, gate.arch_of(model))
    trained = (e.get("gguf") or {}).get("contextLength")
    return (suite.context <= context and (type(trained) is not int or trained <= 0 or context <= trained)
            and sets == {suite.id: len(suite.case_ids)})


def pair_only_models(gate):
    out = set()
    for path in list(gate.REFS)[1:]:
        try:
            with open(path) as stream:
                data = json.load(stream)
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            out.update(mid for mid, policy in data.items() if isinstance(policy, dict) and policy.get("pairOnly"))
    return out


def arm_perf_only(body):
    perf = body.get("performance")
    return body.get("intelligence") is None and isinstance(perf, dict) and bool(perf)


def arms_quality_baselines(arms):
    configured = {mid for arm in arms for mid in arm_non_drafter_settings(arm)}
    builds, experiments, controls, required = {}, {}, {}, set()
    source = None
    pair_only = None
    state_cache = None
    try:
        gate = quality_access(REPO)
        main = gate.commit(REPO, gate.MAIN)
    except (OSError, ValueError, SystemExit) as e:
        print(f"FAIL quality gate: {e}")
        return False
    for arm in arms:
        body = arm["_body"]
        lead = body["leader"]["host"]
        launch = body["launch"]
        models = [body.get("modelId"), launch.get("modelId")]
        machines = body["machines"]
        workers = launch.get("workers") or []
        if not isinstance(workers, list) or any(not isinstance(w, dict) for w in workers):
            print(f"FAIL {arm['label']}: invalid Benchmark workers")
            return False
        models += [w.get("modelId") for w in workers if w.get("modelId") is not None]
        if any(not isinstance(mid, str) or not mid for mid in models):
            print(f"FAIL {arm['label']}: the Benchmark and its launch must name their target models")
            return False
        participants = dict.fromkeys([lead, *(m["host"] for m in machines)])
        settings = arm.get("settings") or {}
        overrides = {mid for mid in models if arm_kernel_override(settings.get(mid) or {})}
        try:
            for host in participants:
                if host not in builds:
                    s, d = call(host, "/supervisor", timeout=10, tries=1)
                    b = d.get("build") if s == 200 and isinstance(d, dict) else None
                    builds[host] = b if isinstance(b, dict) else {}
                    try:
                        installed, base = quality_experiment(REPO, builds[host].get("app"), main)
                        experiments[host] = installed, base, gate.kernel_paths(REPO, base, installed)
                    except ValueError as e:
                        raise ValueError(f"{host}: {e}") from e
            installed = experiments[lead][0]
            if pair_only is None:
                pair_only = pair_only_models(gate)
            capture = arm_score_capture(
                arm, body, configured, installed, builds[lead],
                allow_pair=body.get("modelId") in pair_only,
                all_builds=[builds[h] for h in participants],
            )
            if capture:
                arm["_quality_build"] = installed
            if not overrides and not any(experiments[host][2] for host in participants):
                continue
            if source is None:
                source = gate.Studio({"studio": studio()}, call)
            perf_only = arm_perf_only(body)
            nonrelease = getattr(gate, "NONRELEASE_DIRS", ())
            for mid in dict.fromkeys(models):
                model = source.model(mid)
                arch = gate.arch_of(model)
                family = gate_reach.family_of(arch)
                if not family:
                    raise ValueError(f"{mid}: unknown quality reach for GGUF architecture {arch}")
                if perf_only and family in nonrelease:
                    continue
                check_models = [(mid, model, arch)]
                if mid in pair_only:
                    if state_cache is None:
                        state_cache = gate.read_state(gate.STORE)
                    family_models = gate.affected_models({family}, source, state_cache, gate.REFS)
                    if family_models:
                        check_models = [(m["id"], m, gate.arch_of(m)) for m in family_models]
                for check_mid, check_model, check_arch in check_models:
                    for host in participants:
                        installed, base, paths = experiments[host]
                        if mid not in overrides and not gate.model_reached(paths, check_arch):
                            continue
                        key = (check_mid, installed, base)
                        if key not in controls:
                            controls[key] = gate.control_build(REPO, check_mid, check_arch, installed, main, base)
                        control, target = controls[key]
                        if (capture and control and mid not in overrides and check_mid == body["modelId"]
                                and (host == lead or (body.get("strategy") == "tensor" and check_mid in pair_only))
                                and arm_quality_capture(body, gate, source, check_model, installed,
                                                        allow_pair=check_mid in pair_only)):
                            continue
                        required.add((check_mid, target))
        except (OSError, ValueError, SystemExit) as e:
            print(f"FAIL {arm['label']}: {e}")
            return False
    if required and not verify_quality_baselines(gate, source.host, REPO, required):
        return False
    if os.path.exists(gate.STORE):
        try:
            state = gate.read_state(gate.STORE)
        except (OSError, ValueError) as e:
            print(f"FAIL quality gate: {e}")
            return False
        for arm in arms:
            body = arm["_body"]
            intel = body.get("intelligence")
            sets = intel.get("sets") if isinstance(intel, dict) else None
            if (body.get("strategy") not in ("single", "tensor") or body.get("performance") is not None or
                    body.get("blend") is not None or not isinstance(sets, dict) or len(sets) != 1):
                continue
            suite_name = next(iter(sets))
            if not isinstance(suite_name, str) or not suite_name.endswith("-official"):
                continue
            mid = body.get("modelId")
            if mid not in state.get("models", {}):
                continue
            lead = body["leader"]["host"]
            installed = experiments[lead][0]
            try:
                if source is None:
                    source = gate.Studio({"studio": studio()}, call)
                model = source.model(mid)
                suite = gate.suite_at(REPO, installed, gate.arch_of(model))
                anchor_id = (state.get("models", {}).get(mid, {}).get(suite.baseline_id) or {}).get("anchor")
                if not anchor_id:
                    continue
                anchor_detail = source.detail(anchor_id)
                diffs = gate.check_arm_matches_anchor(anchor_detail, model, body, arm.get("settings") or {})
            except (OSError, ValueError, SystemExit) as e:
                print(f"FAIL {arm['label']}: {e}")
                return False
            if diffs:
                print(f"FAIL {arm['label']}: official quality arm differs from immutable anchor {anchor_id} "
                      f"({'; '.join(diffs)}); generate matching arms with "
                      f"python3 scripts/quality-gate.py arms BRANCH OUT_DIR")
                return False
    return True


def record_settings(ini):
    vals = {}
    for line in (ini or "").splitlines():
        if "=" in line and not line.lstrip().startswith("["):
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip()
    return {k: setting_norm(k, vals.get(re.sub(r"([A-Z])", r"_\1", k).lower())) for k in SETTING_KEYS}


def launch_key(launch):
    out = {}
    for k, v in (launch or {}).items():
        if k == "holder": continue
        if k == "workers" and isinstance(v, list):
            v = [{f: w.get(f) for f in WORKER_FIELDS} if isinstance(w, dict) else w for w in v]
        out[k] = json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else str(v)
    return json.dumps(out, sort_keys=True)


def bench_record(lead, bid, records):
    if (lead, bid) not in records:
        s, rec = call(lead, f"/bench/results/{bid}", timeout=30)
        records[(lead, bid)] = rec if s == 200 and isinstance(rec, dict) else None
    return records[(lead, bid)]


def measured_before(lead, arm, body, records):
    s, d = call(lead, "/bench/results", timeout=30)
    rows = d.get("results") if isinstance(d, dict) else None
    if s != 200 or not isinstance(rows, list): return None, f"{lead} did not list its Benchmarks (HTTP {s})"
    if len(rows) >= BENCH_LIST_CAP:
        print(f"{arm['label']}: {lead} lists its newest {len(rows)} Benchmarks, the supervisor's cap; a repeat "
              f"older than them is not seen", flush=True)
    mid, perf = body.get("modelId"), body.get("performance") or {}
    nodes = sorted(str(m.get("nodeId")) for m in body.get("machines") or [])
    want = [perf.get("promptLengths"), perf.get("generationTokens"), perf.get("repeats"), launch_key(body.get("launch")),
            arm_settings_now(lead, mid, arm)]
    intelligence = body.get("intelligence")
    unread = []
    found = None
    for row in rows:
        if not isinstance(row, dict) or row.get("status") != "done" or row.get("modelId") != mid or \
                row.get("strategy") != body.get("strategy"):
            continue
        if arm.get("_quality_build"):
            version = arm["_quality_build"]
            builds = [b.removeprefix("jucee-supervisor-") for b in row.get("builds") or [] if isinstance(b, str)]
            matched = [re.fullmatch(r"[0-9a-f]{9,64}", b) and (b.startswith(version) or version.startswith(b))
                       for b in builds]
            if body.get("strategy") == "tensor":
                if not matched or not all(matched):
                    continue
            elif not any(matched):
                continue
        rec = bench_record(lead, row.get("id"), records)
        if rec is None:
            unread.append(str(row.get("id")))
            continue
        if sorted(str(m.get("nodeId")) for m in rec.get("machines") or []) != nodes: continue
        tests = rec.get("tests") or {}
        if tests.get("intelligence") != intelligence: continue
        tp = tests.get("performance") or {}
        if [tp.get("promptLengths"), tp.get("generationTokens"), tp.get("repeats"), launch_key(rec.get("launch")),
                record_settings(rec.get("entry"))] == want:
            found = row
            break
    if unread:
        print(f"{arm['label']}: {len(unread)} of {lead}'s Benchmarks could not be read, first {unread[0]}; a repeat "
              f"among them is not seen", flush=True)
    return found, None


def arms_unmeasured(arms):
    ok = True
    records = {}
    for arm in arms:
        body = arm.get("_body") or benchmark_body(*arm["bench"], say=stderr_say)
        if not body: return False
        lead = body["leader"]["host"]
        row, problem = measured_before(lead, arm, body, records)
        if problem:
            print(f"FAIL {arm['label']}: {problem}; the arms run only once that list says what was measured")
            return False
        if row is None: continue
        builds = [str(b) for b in row.get("builds") or []]
        now = build_of(lead)
        here = bool(now) and any(same_build(short_build(now), b.rsplit("-", 1)[-1]) for b in builds)
        where = "on this build" if here else f"on build {', '.join(builds) or '(not recorded)'}"
        figures = ", ".join(f"{p.get('target')} {p.get('text')} {p.get('tokensPerSecond')} t/s"
                            for p in row.get("performance") or [] if isinstance(p, dict))
        said = f"{arm['label']}: measured {where} as Benchmark {row.get('id')} ({figures})"
        if arm.get("remeasure"):
            print(f"{said}; measured again: {arm['remeasure']}", flush=True)
            continue
        later = [a["label"] for a in arms if arm["label"] in (a.get("textsEqual"), a.get("textsCompare"))]
        if later:
            reason = f"the batch's off arm: {', '.join(later)} read their texts and figures against it in this job"
            print(f"FAIL {said}; {', '.join(later)} compare their texts with it in this job, so it is this job's own "
                  f"pair (a batch's shared off arm), not a second measurement, and it runs with the reason written: "
                  f"add to the arm {json.dumps(arm['label'])} the line \"remeasure\": {json.dumps(reason)},")
        else:
            print(f"FAIL {said}; nothing is measured twice: drop the arm and use that figure, or give it "
                  f"\"remeasure\": the reason this build changes it")
        ok = False
    return ok


def cmd_arms(path):
    job = os.environ.get("JW_JOB")
    if not job:
        print("FAIL arms runs only as a queue job (qadd.sh), which holds the machines it measures on")
        return False
    arms = load_arms(path)
    if arms is None: return False
    for arm in arms:
        body = arm.get("_body") or benchmark_body(*arm["bench"], say=stderr_say)
        if not body: return False
        lead, machines, launch = body.get("leader"), body.get("machines"), body.get("launch")
        if (not isinstance(launch, dict) or not isinstance(lead, dict) or not isinstance(lead.get("host"), str) or
                not lead["host"] or not isinstance(machines, list) or not machines or any(
                    not isinstance(m, dict) or not isinstance(m.get("host"), str) or not m["host"] for m in machines)):
            print(f"FAIL {arm['label']}: the Benchmark must name its launch, leader and participating machines")
            return False
        arm["_body"] = body
    if not arms_quality_baselines(arms) or not arms_unmeasured(arms): return False
    arm_job = f"{job}/arms"
    os.environ["JW_JOB"] = arm_job
    held = [] if os.environ.get("JW_LANE") else machine_hosts()
    if not update_hold(held, True): return False
    signal.signal(signal.SIGTERM, stop_on_term)
    try:
        ok = run_arms(arms, arm_job)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        prune_arms_worker_slices(arms)
        released = update_hold(held, False)
    return ok and released


def run_arms(arms, arm_job):
    finished = {}
    for arm in arms:
        running = {"host": None, "id": None}
        saved_guards = []
        ok = False
        try:
            ok = run_arm(arm, running, finished, saved_guards=saved_guards)
        except Exception as e:
            print(f"FAIL {arm['label']}: {e!r}")
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            cancel_running(running)
            back = cmd_settings_restore(arm_job)
            guards_back = restore_worker_memory_guards(arm["label"], saved_guards)
            signal.signal(signal.SIGTERM, stop_on_term)
        if not back or not guards_back:
            if not back:
                print(f"FAIL {arm['label']}: its settings did not all come back")
            return False
        if not ok: return False
    print(f"arms: {len(arms)} ran, 0 failed", flush=True)
    return True


def prune_worker_slices(worker_host, whole_host=None, model_ids=None):
    if os.environ.get("JW_KEEP_WORKER_SLICES") == "1":
        return 0
    worker = host_of(worker_host)
    if whole_host:
        whole = host_of(whole_host)
    else:
        try:
            whole = other_of(worker)
        except SystemExit:
            return 0
    if not worker or not whole or worker == whole:
        return 0
    s_whole, d_whole = call(whole, "/models", timeout=10, tries=1)
    whole_models = (d_whole or {}).get("models") if s_whole == 200 and isinstance(d_whole, dict) else None
    if not isinstance(whole_models, list):
        return 0
    whole_by_id = {}
    for m in whole_models:
        if not isinstance(m, dict):
            continue
        mid = m.get("id")
        mfile = os.path.basename(str(m.get("model") or ""))
        if mid and mfile and m.get("onDisk") is True and not m.get("sliced"):
            whole_by_id[mid] = mfile
    if not whole_by_id:
        return 0
    wanted_ids = set(model_ids) if model_ids is not None else set(whole_by_id)
    wanted_whole = {mid: whole_by_id[mid] for mid in wanted_ids if mid in whole_by_id}
    if not wanted_whole:
        return 0
    wanted_files = set(wanted_whole.values())
    s_wm, d_wm = call(worker, "/models", timeout=10, tries=1)
    w_models = (d_wm or {}).get("models") if s_wm == 200 and isinstance(d_wm, dict) else []
    worker_whole_files = {
        os.path.basename(str(m.get("model") or ""))
        for m in (w_models if isinstance(w_models, list) else ())
        if isinstance(m, dict) and m.get("onDisk") is True and not m.get("sliced")
    }
    s_sl, d_sl = call(worker, "/models/slices", timeout=10, tries=1)
    slices = (d_sl or {}).get("slices") if s_sl == 200 and isinstance(d_sl, dict) else None
    if not isinstance(slices, list):
        return 0
    cleaned = 0
    for sl in slices:
        if not isinstance(sl, dict) or sl.get("onlyCopy"):
            continue
        sl_file = sl.get("model")
        sl_id = sl.get("modelId")
        if not isinstance(sl_file, str) or not sl_file or sl_file in worker_whole_files:
            continue
        if sl_id:
            if sl_id not in wanted_whole or wanted_whole[sl_id] != sl_file:
                continue
        elif sl_file not in wanted_files:
            continue
        if sl.get("inUse"):
            wait_state(worker, ("off", "failed"), 30)
        ds, _ = call(worker, f"/models/slices?model={urllib.parse.quote(sl_file, safe='')}",
                     None, "DELETE", timeout=60, tries=1)
        if ds == 200:
            gib = float(sl.get("bytes") or 0) / (1024 ** 3)
            print(f"{worker}: cleaned worker slice {sl_file} ({gib:.1f} GiB)", flush=True)
            cleaned += 1
    return cleaned


def prune_arms_worker_slices(arms):
    by_pair = {}
    for arm in arms or ():
        body = arm.get("_body") if isinstance(arm, dict) else None
        if not isinstance(body, dict):
            continue
        lead = (body.get("leader") or {}).get("host")
        mid = body.get("modelId") or (body.get("launch") or {}).get("modelId")
        if not lead or not mid:
            continue
        for m in body.get("machines") or ():
            wh = m.get("host") if isinstance(m, dict) else None
            if wh and wh != lead:
                by_pair.setdefault((lead, wh), set()).add(mid)
        for w in (body.get("launch") or {}).get("workers") or ():
            wh = w.get("host") if isinstance(w, dict) else None
            wmid = (w.get("modelId") if isinstance(w, dict) else None) or mid
            if wh and (wh not in (lead, "localhost", "127.0.0.1") or (wh == "127.0.0.1" and lead != "127.0.0.1")):
                by_pair.setdefault((lead, wh), set()).add(wmid)
    total = 0
    for (lead, wh), mids in by_pair.items():
        total += prune_worker_slices(wh, whole_host=lead, model_ids=mids)
    return total


def cmd_prune_slices(host="mbp"):
    prune_worker_slices(host)
    return True


def build_of(host):
    s, d = call(host, "/supervisor", timeout=10)
    b = d.get("build") if isinstance(d, dict) else None
    if isinstance(b, dict) and b.get("git"):
        return b
    if host == MBP:
        return None
    r = on_host(host, "curl -s --max-time 5 http://127.0.0.1:8000/supervisor", 20)
    try:
        d = json.loads(r.stdout or "null")
    except ValueError:
        return None
    b = d.get("build") if isinstance(d, dict) else None
    return b if isinstance(b, dict) and b.get("git") else None


def short_build(build):
    return build["git"].rsplit("-", 1)[-1]


def git_text(root, *args):
    r = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def quality_experiment(root, version, main):
    if not isinstance(version, str) or not re.fullmatch(r"[0-9a-f]{9,64}(?:-[0-9a-f]{9,64})?", version):
        raise ValueError(f"a clean installed app build is required to identify the prechange main build, got {version!r}")
    commits, bases = [], set()
    for piece in version.split("-"):
        commit = git_text(root, "--no-replace-objects", "rev-parse", "--verify", f"{piece}^{{commit}}")
        base = git_text(root, "--no-replace-objects", "merge-base", "--all", main, commit) \
            if commit and commit.startswith(piece) else None
        if not base or not re.fullmatch(r"[0-9a-f]{40,64}", base):
            raise ValueError(f"cannot identify the installed build {version} and its merge base with main")
        commits.append(commit)
        bases.add(base)
    if len(bases) != 1:
        raise ValueError(f"the engine and app in installed build {version} do not share a merge base with main")
    return commits[0], bases.pop()


def kernel_env_override(assignments):
    return any(re.fullmatch(r"DS4_[A-Z0-9_]+=.*", word) for word in assignments.split())


def arm_kernel_override(settings):
    return (bool(KERNEL_ARM_SETTINGS & settings.keys()) or bool(str(settings.get("extraArgs") or "").strip())
            or kernel_env_override(str(settings.get("extraEnv") or "")))


def quality_access(root):
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("quality_gate", os.path.join(root, "scripts", "quality-gate.py"))
    gate = module_from_spec(spec)
    spec.loader.exec_module(gate)
    return gate


def verify_quality_baselines(gate, host, repo, required):
    ok = True
    for mid, base in sorted(required):
        try:
            gate.baseline(mid, base, repo=repo, hosts={"studio": host}, call=call)
        except (OSError, ValueError) as e:
            print(f"FAIL quality gate: {e}")
            ok = False
    return ok


def same_build(a, b):
    if a.endswith("+") or b.endswith("+"):
        return a == b
    if a.startswith(b) or b.startswith(a):
        return True
    trees = [git_text(this_repo_root(), "rev-parse", "--verify", "-q", f"{c}^{{tree}}") for c in (a, b)]
    return bool(trees[0]) and trees[0] == trees[1]


def cmd_wait_build(want="", seconds="900"):
    local_only = want == "--local" or os.environ.get("JW_LANE") == "mbp"
    if want == "--local":
        want = ""
    s_mbp, sup_mbp = call(MBP, "/supervisor", timeout=10)
    mine = sup_mbp.get("build") if s_mbp == 200 and isinstance(sup_mbp, dict) and isinstance(sup_mbp.get("build"), dict) and sup_mbp["build"].get("git") else None
    if not want and not mine:
        print("FAIL this Mac's supervisor did not answer /supervisor")
        return False
    want = want or short_build(mine)
    if want.endswith("+"):
        print(f"FAIL {want} was built with uncommitted changes, so no machine can be matched against it")
        return False
    target = mine.get("epoch") if mine and same_build(short_build(mine), want) else None
    hosts = [MBP] if local_only else machine_hosts()
    deadline = time.time() + float(seconds)
    while True:
        waiting = []
        for host in hosts:
            b = build_of(host)
            if not b:
                waiting.append(f"{host} not answering")
            elif not same_build(short_build(b), want):
                if host != MBP and isinstance(sup_mbp, dict) and sup_mbp.get("appBundle") is False:
                    print(f"FAIL this Mac runs a --local build (appBundle=false), so {host} will never pull {want}; "
                          f"install without --local for a both-Mac job")
                    return False
                if target and b.get("epoch") and b["epoch"] >= target:
                    print(f"FAIL {host} runs {short_build(b)}, built {b.get('time')}, no older than {want}: "
                          f"the update path takes only a newer build, so {want} will never arrive there")
                    return False
                waiting.append(f"{host} on {short_build(b)}")
        if not waiting:
            print(f"{'this Mac' if local_only else 'every machine'} runs {want}", flush=True)
            return True
        if time.time() >= deadline:
            print(f"FAIL after {seconds} s, not on {want}: {'; '.join(waiting)}")
            return False
        time.sleep(5)


KT_PASSES = os.path.expanduser("~/.jucee/kt-passes.json")
LONG_PATH_STORE = os.path.expanduser("~/.jucee/long-path-gate.json")
SPEED_STORE = os.path.expanduser("~/.jucee/speed-gate.json")
GATE_RELEASE_FAMILIES_FALLBACK = {"dsv41", "glm53", "qwen4", "muse", "hy4", "ergo"}
QUEUE = os.path.expanduser("~/jucee-work/queue")
KT_ENGINE = re.compile(r"(core|models)/|ds4[^/]*\.[chm]$")
KT_LOOSE_ENGINE = re.compile(r"\.(c|h|m|metal|inc)$|^Makefile$|(^|/)(core|models)/")
KT_OUTSIDE = re.compile(r"gguf/|_gate\.sh|\bpython3\b|DS4_TEST_MODEL|DS4_TEST_MTP|DS4_DSPARK_MODEL|DS4_QWEN4_SNAPSHOT|DS4_HY4_MODEL")
KT_MODEL = "$(DS4_TEST_MODEL)"
KT_TEST_SOURCE = re.compile(r"(?:engine|ds4)/tests/test_[A-Za-z0-9_]+\.c")
STUDIO_TEST_BUILDS = os.path.expanduser("~/jucee-work/studio-test")
KT_SESSIONS = os.path.expanduser("~/jucee-work/sessions")
KT_EXPORTED = ".kt-commit"
KT_EXPORT_FILES_MAX = 2000
KT_MIN_FREE_BYTES = 5 * 1024 ** 3
KT_PARALLEL = 3
KT_GPU_PARALLEL = 1
KT_TEST_TIMEOUT = 600
KT_TERM_GRACE = 20
KT_STUCK_EXIT_RE = re.compile(r"^(?:test_|ds4(?:$|[-_]))")
KT_STUCK_RECHECK_DELAY = 0.3
STUDIO_TEST_TIMEOUT = 1800
STUDIO_RECIPE_BUILDS = os.path.expanduser("~/jucee-work/studio-recipe")
STUDIO_RECIPE_PATHS = ("recipes", "ds4/gguf-tools")
STUDIO_RECIPE_TIMEOUT = 21600
FAMILIES = sorted(set(gate_reach.FAMILY_OF_ARCH.values()))


def job_word(branch):
    return re.sub(r"[^A-Za-z0-9._-]", "-", branch)


def model_family(target, rules, recipes):
    text = " ".join([target, *sorted(rules.get(target, ())), recipes.get(target, "")]).lower()
    words = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text))
    words |= {part for w in words for part in w.split("-")}
    found = {gate_reach.FAMILY_OF_ARCH.get(w, w) for w in words} & set(FAMILIES)
    return found.pop() if len(found) == 1 else None


def engine_dir_name(root, rev=None):
    if rev is None:
        return "engine" if os.path.exists(os.path.join(root, "engine", "Makefile")) else "ds4"
    return "engine" if git_text(root, "ls-tree", "--name-only", rev, "--", "engine/Makefile") else "ds4"


def engine_rel(path):
    for prefix in ("engine/", "ds4/"):
        if path.startswith(prefix):
            return path[len(prefix):]
    return None


def kt_graph(root, text=None):
    eng = engine_dir_name(root)
    rules, recipes = gate_reach.make_rules(os.path.join(root, eng), text)
    graph = {"closure": {}, "kernel": set(), "model": {}, "rules": rules, "recipes": recipes,
             "listed": set().union(*rules.values())}
    for target in (t for t in rules if re.fullmatch(r"test-[a-z0-9-]+", t)):
        seen, todo = set(), [target]
        while todo:
            for dep in rules.get(todo.pop(), ()):
                if dep not in seen:
                    seen.add(dep)
                    todo.append(dep)
        graph["closure"][target] = seen
        recipe = recipes.get(target, "")
        if KT_MODEL in recipe:
            graph["model"][target] = model_family(target, rules, recipes)
        elif not KT_OUTSIDE.search(recipe):
            graph["kernel"].add(target)
    return graph


def kt_reach(files, graph, root=None, old=None, new=None):
    changed = {rel for f in files if (rel := engine_rel(f)) is not None and not f.endswith(".md")}
    mk_targets = (gate_reach.makefile_changed_targets(root, old, new)
                  if root and old and ("engine/Makefile" in files or "ds4/Makefile" in files) else None)
    if mk_targets is not None:
        changed.discard("Makefile")
    loose = {f for f in changed - graph["listed"] if KT_LOOSE_ENGINE.search(f)}

    def meets(deps, mine):
        return bool(mine & deps) or bool(mine & loose and any(KT_ENGINE.match(d) for d in deps))

    out = {t for t in graph["kernel"] if meets(graph["closure"][t], changed)}
    for t, family in graph["model"].items():
        mine = {f for f in changed if f.startswith("tests/") or gate_reach.reaches("engine/" + f, family, "long-path")}
        if family and meets(graph["closure"][t], mine):
            out.add(t)
    if mk_targets is not None:
        out |= mk_targets & (graph["kernel"] | {t for t, fam in graph["model"].items() if fam})
    return out


def kt_passes():
    try:
        with open(KT_PASSES) as f: return json.load(f)
    except (OSError, ValueError):
        return []


KT_PASSES_KEEP_COMMITS = 80


def kt_prune_passes(passes, keep_commits=KT_PASSES_KEEP_COMMITS):
    dedup = []
    seen = set()
    for p in reversed(passes):
        key = (p.get("target"), p.get("commit"), p.get("where", "mbp"), tuple(p.get("assigns") or ()))
        if key in seen:
            continue
        seen.add(key)
        dedup.append(p)
    dedup.reverse()
    recent_commits = set(list(dict.fromkeys(p.get("commit") for p in reversed(dedup)))[:keep_commits])
    latest_for = set()
    kept = []
    for p in reversed(dedup):
        tk = (p.get("target"), p.get("where", "mbp"), bool(p.get("assigns")))
        if p.get("commit") in recent_commits or tk not in latest_for:
            latest_for.add(tk)
            kept.append(p)
    kept.reverse()
    return kept


def kt_record(row):
    passes = kt_passes()
    passes.append(row)
    passes = kt_prune_passes(passes)
    os.makedirs(os.path.dirname(KT_PASSES), exist_ok=True)
    with open(KT_PASSES + ".new", "w") as f: json.dump(passes, f, indent=1)
    os.replace(KT_PASSES + ".new", KT_PASSES)


def kt_verdict(root, target, tip, graph, passes, carried=False, branch_files=None, spared_cache=None, base=None,
               memo=None):
    where = "studio" if target in graph["model"] else "mbp"
    branch_set = set(branch_files) if branch_files is not None else set(kt_branch_files(root, tip) or ())
    cache = {} if spared_cache is None else spared_cache
    merge_base = git_text(root, "merge-base", "main", tip) if base is None else base
    if memo is not None:
        rows = memo["by_key"].get((target, where, carried), ())
    else:
        rows = (p for p in reversed(passes)
                if p["target"] == target and p.get("where", "mbp") == where and bool(p.get("assigns")) == carried)
    for p in rows:
        key = p["commit"]
        if memo is not None and key in memo["diff"]:
            diff = memo["diff"][key]
        else:
            diff = git_text(root, "diff", "--name-only", key, tip)
            if memo is not None:
                memo["diff"][key] = diff
        if diff is None:
            continue
        changed = diff.splitlines()
        if memo is not None and key in memo["reach_raw"]:
            raw_reached = memo["reach_raw"][key]
        else:
            raw_reached = kt_reach(changed, graph, root=root, old=key, new=tip)
            if memo is not None:
                memo["reach_raw"][key] = raw_reached
        if target not in raw_reached:
            return p
        if not merge_base or not any(f not in branch_set for f in changed):
            continue
        kept_branch = [f for f in changed if f in branch_set]
        if kept_branch:
            if memo is not None and key in memo["reach_branch"]:
                branch_reached = memo["reach_branch"][key]
            else:
                branch_reached = kt_reach(kept_branch, graph, root=root, old=key, new=tip)
                if memo is not None:
                    memo["reach_branch"][key] = branch_reached
            if target in branch_reached:
                continue
        if key not in cache:
            cache[key] = gate_reach.spared(root, key, merge_base)
        spared = cache[key]
        if not spared:
            continue
        filtered = [f for f in changed if f not in spared or f in branch_set]
        if len(filtered) == len(changed):
            continue
        if memo is not None and key in memo["reach_spared"]:
            spared_reached = memo["reach_spared"][key]
        else:
            spared_reached = kt_reach(filtered, graph, root=root, old=key, new=tip)
            if memo is not None:
                memo["reach_spared"][key] = spared_reached
        if target not in spared_reached:
            return p
    return None


def kt_branch_files(root, branch):
    base = git_text(root, "merge-base", "main", branch)
    diff = git_text(root, "diff", "--name-only", base, branch) if base else None
    return None if diff is None else diff.splitlines()


def kt_unpassed(root, tip, targets, graph):
    passes = kt_passes()
    base = git_text(root, "merge-base", "main", tip) or ""
    branch_files = set(kt_branch_files(root, tip) or ())
    spared_cache = {}
    by_key = {}
    for p in reversed(passes):
        by_key.setdefault((p["target"], p.get("where", "mbp"), bool(p.get("assigns"))), []).append(p)
    memo = {"by_key": by_key, "diff": {}, "reach_raw": {}, "reach_branch": {}, "reach_spared": {}}
    tip_full = git_text(root, "rev-parse", "--verify", f"{tip}^{{commit}}") or tip
    out = []
    for t in sorted(targets):
        p = kt_verdict(root, t, tip_full, graph, passes, branch_files=branch_files, spared_cache=spared_cache,
                       base=base, memo=memo)
        if not p or not p["ok"]:
            q = None if p else kt_verdict(root, t, tip_full, graph, passes, carried=True,
                                          branch_files=branch_files, spared_cache=spared_cache, base=base, memo=memo)
            out.append((t, f"failed at {p['commit'][:9]}" if p else
                        f"passed only with {' '.join(q['assigns'])} at {q['commit'][:9]}, which is not the default "
                        f"test: run it with no VAR=VALUE" if q and q["ok"] else "never"))
    return out


def kt_orphans(root, files, graph, base=None):
    built = set().union(*graph["closure"].values())
    existed = set()
    if base:
        for d in ("engine", "ds4"):
            listing = git_text(root, "ls-tree", "-r", "--name-only", base, "--", f"{d}/tests") or ""
            existed.update(engine_rel(p) for p in listing.splitlines() if engine_rel(p))
    return [f for f in files if KT_TEST_SOURCE.fullmatch(f) and os.path.exists(os.path.join(root, f))
            and engine_rel(f) not in built and engine_rel(f) not in existed]


def recipe_words(recipe):
    return [" ".join(re.sub(r"\\(?=\t|$)", " ", line).split())
            for line in re.split(r"(?<!\\)\t", recipe or "") if line.strip()]


def kt_unnamed(root, branch, files, graph):
    unnamed = {t for t, family in graph["model"].items() if not family}
    if not unnamed or ("engine/Makefile" not in files and "ds4/Makefile" not in files):
        return []
    base = git_text(root, "merge-base", "main", branch)
    text = git_text(root, "show", f"{base}:{engine_dir_name(root, base)}/Makefile") if base else None
    old = kt_graph(root, text + "\n")["recipes"] if text is not None else {}
    return sorted(t for t in unnamed if recipe_words(graph["recipes"].get(t)) != recipe_words(old.get(t)))


def single_family_of_paths(files):
    if not files:
        return None
    fams = set()
    for f in files:
        if f.startswith(("engine/models/", "ds4/models/")):
            parts = f.split("/")
            if len(parts) >= 3 and parts[2]:
                fams.add(parts[2])
                continue
        if f.startswith(("engine/tests/test_", "ds4/tests/test_")) and f.endswith(".c"):
            continue
        return None
    return next(iter(fams)) if len(fams) == 1 else None


def sibling_disjoint_family_problem(root):
    if not root or os.environ.get("JW_ALLOW_SINGLE_FAMILY") == "1":
        return None
    main_sha = git_text(root, "rev-parse", "main")
    if not main_sha:
        return None
    head_base = git_text(root, "merge-base", "main", "HEAD")
    if head_base != main_sha:
        return None
    own_files = set(kt_branch_files(root, "HEAD") or [])
    dirty_raw = git_text(root, "diff", "--name-only", "HEAD")
    if dirty_raw:
        own_files |= {line.strip() for line in dirty_raw.splitlines() if line.strip()}
    own_fam = single_family_of_paths(own_files)
    if not own_fam:
        return None
    wt_raw = git_text(root, "worktree", "list", "--porcelain")
    if not wt_raw:
        return None
    real_root = os.path.realpath(root)
    cur_wt, cur_branch, siblings = None, None, []
    for line in wt_raw.splitlines() + [""]:
        if not line:
            if cur_wt and os.path.realpath(cur_wt) != real_root and cur_branch and cur_branch != "refs/heads/main":
                siblings.append((cur_wt, cur_branch.removeprefix("refs/heads/")))
            cur_wt, cur_branch = None, None
        elif line.startswith("worktree "):
            cur_wt = line[9:].strip()
        elif line.startswith("branch "):
            cur_branch = line[7:].strip()
    for wt_path, wt_branch in siblings:
        if not os.path.isdir(wt_path):
            continue
        if git_text(wt_path, "merge-base", "main", "HEAD") != main_sha:
            continue
        sib_files = set(kt_branch_files(wt_path, "HEAD") or [])
        sib_dirty = git_text(wt_path, "diff", "--name-only", "HEAD")
        if sib_dirty:
            sib_files |= {line.strip() for line in sib_dirty.splitlines() if line.strip()}
        sib_fam = single_family_of_paths(sib_files)
        if sib_fam and sib_fam != own_fam:
            return (f"single-family branch ({own_fam}) while disjoint sibling family worktree "
                    f"{wt_branch} ({sib_fam}) is active off current main; combine Phase-A-proven "
                    f"family commits onto one switched batch branch before running full kt or install "
                    f"(or set JW_ALLOW_SINGLE_FAMILY=1)")
    return None


def cmd_kt(*targets):
    kernel_only = "--kernel" in targets
    named = [t for t in targets if t != "--kernel"]
    targets = named
    root = git_text(os.getcwd(), "rev-parse", "--show-toplevel")
    if not root:
        print("FAIL kt runs from a branch's worktree of this repository")
        return False
    if os.path.realpath(root) == os.path.realpath(os.path.dirname(repo_common_dir(root))):
        print("FAIL kt runs from a branch's own worktree, never the main checkout")
        return False
    if git_text(root, "status", "--porcelain"):
        print("FAIL commit first: a kernel test of uncommitted files proves nothing a landing can cite")
        return False
    commit = git_text(root, "rev-parse", "--short", "HEAD")
    branch = git_text(root, "rev-parse", "--abbrev-ref", "HEAD")
    graph = kt_graph(root)
    unknown = [t for t in targets if t not in graph["kernel"] and t not in graph["model"]]
    if unknown:
        print(f"FAIL not a kernel or model test target of ds4/Makefile: {', '.join(unknown)}")
        return False
    unnamed = [t for t in targets if t in graph["model"] and not graph["model"][t]]
    if unnamed:
        print(f"FAIL {', '.join(unnamed)} names no family, so no gate model can be read for it; run it with "
              f"studio-test and DS4_TEST_MODEL=PATH")
        return False
    loads = [t for t in targets if t in graph["model"]] if kernel_only else []
    if loads:
        print(f"FAIL --kernel queues kernel tests alone and {', '.join(loads)} loads a model; the batch's model tests "
              f"are queued once by python3 clients/jw.py kt")
        return False
    if not targets:
        if not kernel_only:
            sib_err = sibling_disjoint_family_problem(root)
            if sib_err:
                print(f"FAIL {sib_err}")
                return False
        files = kt_branch_files(root, "HEAD")
        if files is None:
            print("FAIL the branch's difference to main could not be read")
            return False
        base = git_text(root, "merge-base", "main", "HEAD")
        reached = kt_reach(files, graph, root=root, old=base, new="HEAD")
        targets = [t for t, _ in kt_unpassed(root, commit, reached & graph["kernel"] if kernel_only else reached, graph)]
        if not targets:
            print(f"every kernel test {branch} reaches has a standing pass at {commit}; its model tests are queued "
                  f"once for the batch by python3 clients/jw.py kt" if kernel_only else
                  f"every kernel and model test {branch} reaches has a standing pass at {commit}")
            return True
    kernel = [t for t in targets if t not in graph["model"]]
    model = [t for t in targets if t in graph["model"]]
    word = job_word(branch)
    jobs = [(f"kt-{word}-{commit}", "mbp", kernel, f"python3 clients/jw.py kt-run {commit} {' '.join(kernel)}"),
            (f"studio-{word}-{commit}", "studio", model,
             f"python3 clients/jw.py stop-host studio && python3 clients/jw.py studio-test {' '.join(model)}")]
    jobs = [job for job in jobs if job[2]]
    jobs = [(name + ("" if not kernel_only and not named else
                     "-" + hashlib.sha1(" ".join(sorted(chosen)).encode()).hexdigest()[:7]), lane, chosen, command)
            for name, lane, chosen, command in jobs]
    for name, _, _, _ in jobs:
        if kt_held(name):
            print(f"FAIL {name} is queued or running already: the same tests of the same commit; "
                  f"python3 clients/jw.py kt-wait {name}")
            return False
    names = []
    for name, lane, chosen, command in jobs:
        r = subprocess.run([os.path.join(QUEUE, "qadd.sh"), "--lane", lane, "end", name,
                            f"cd {shlex.quote(root)} && {command}"])
        if r.returncode != 0:
            return False
        print(f"queued {name} in the {lane} lane: {', '.join(chosen)}; python3 clients/jw.py kt-wait {name}")
        names.append(name)
    if not kernel_only:
        print("install line: " + " ".join(f"--needs {n}" for n in names))
    return True


def kt_held(name):
    for path in ("mbp.q", "studio.q", "studio2.q", "both.q", "all.q", "running/mbp", "running/studio", "running/studio2"):
        try:
            with open(os.path.join(QUEUE, path)) as f:
                if any(line.split("\t", 1)[0].strip() == name for line in f): return True
        except OSError:
            pass
    return False


def kt_build_folder(branch):
    return os.path.join(KT_SESSIONS, job_word(branch), "kt-build")


def kt_lock(folder):
    os.makedirs(os.path.dirname(folder), exist_ok=True)
    f = open(folder + ".lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def kt_unpack(root, head, folder, paths):
    archive = subprocess.Popen(["git", "-C", root, "archive", head, "--", *paths], stdout=subprocess.PIPE)
    unpacked = subprocess.run(["tar", "-x", "-m", "-C", folder], stdin=archive.stdout)
    archive.stdout.close()
    return archive.wait() == 0 and unpacked.returncode == 0


def kt_export(root, folder, head, commit):
    mark = os.path.join(folder, KT_EXPORTED)
    try:
        with open(mark) as f: had = f.read().strip()
        os.remove(mark)
    except OSError:
        had = None
    eng = engine_dir_name(root, head)
    diff = git_text(root, "diff", "--name-status", "--no-renames", had, head, "--", eng, "scripts") if had else None
    rows = [line.split("\t", 1) for line in diff.splitlines()] if diff is not None else None
    if rows is not None and len(rows) <= KT_EXPORT_FILES_MAX:
        gone = [path for status, path in rows if status.startswith("D")]
        written = [path for status, path in rows if not status.startswith("D")]
        for path in gone:
            if os.path.lexists(os.path.join(folder, path)): os.remove(os.path.join(folder, path))
        newest = max((os.lstat(os.path.join(d, n)).st_mtime for d, _, names in os.walk(folder) for n in names), default=0)
        time.sleep(max(0, int(newest) + 1 - time.time()))
        if written and not kt_unpack(root, head, folder, written): return False
        print(f"kt-run: {folder} moved from {had[:9]} to {commit}: {len(written)} file(s) written, {len(gone)} removed; "
              f"make rebuilds what they reach", flush=True)
        return True
    if os.path.exists(folder):
        why = (f"it was at {had[:9]}, {len(rows)} files from {commit}" if rows is not None else
               f"its commit {had[:9]} could not be compared with {commit}" if had else
               "it holds no finished export (a run ended before it finished)")
        shutil.rmtree(folder)
        print(f"kt-run: {folder} removed, {why}; it is exported whole and built again", flush=True)
    os.makedirs(folder)
    return kt_unpack(root, head, folder, [eng, "scripts"])


def kt_binaries(targets, graph):
    phony = set(graph["rules"].get(".PHONY", ()))
    skip_ext = (".c", ".h", ".m", ".metal", ".inc", ".py", ".txt", ".md", ".json")
    out, seen = [], set()
    for t in targets:
        for dep in graph["closure"].get(t, ()):
            if dep in seen or dep in phony or dep in targets:
                continue
            if dep.startswith(("-", "$")) or dep.endswith(skip_ext):
                continue
            if re.fullmatch(r"test-[a-z0-9-]+", dep):
                continue
            seen.add(dep)
            out.append(dep)
    return out


def kt_timeout(env_key, default):
    raw = os.environ.get(env_key)
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return float(default)


def kt_is_gpu_target(target, graph):
    low = target.lower()
    if "metal" in low or "gpu" in low:
        return True
    deps = {target} | set(graph["closure"].get(target, ()))
    if "ds4_metal.o" in deps:
        return True
    recipes = graph.get("recipes") or {}
    return any("METAL_LDLIBS" in recipes.get(d, "") or "-framework Metal" in recipes.get(d, "") for d in deps)


def parse_stuck_exiting_gpu_procs(ps_text):
    found = []
    for line in (ps_text or "").splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, stat, comm = parts
        if "E" not in stat:
            continue
        name = os.path.basename(comm.strip().strip("()"))
        if KT_STUCK_EXIT_RE.match(name):
            found.append((pid, stat, comm.strip()))
    return found


def read_ps_exiting():
    res = subprocess.run(["ps", "-axo", "pid=,stat=,comm="], capture_output=True, text=True)
    return res.stdout if res.returncode == 0 else ""


def stuck_exiting_gpu_procs(ps_text=None):
    if ps_text is not None:
        return parse_stuck_exiting_gpu_procs(ps_text)
    first = parse_stuck_exiting_gpu_procs(read_ps_exiting())
    if not first:
        return []
    if KT_STUCK_RECHECK_DELAY > 0:
        time.sleep(KT_STUCK_RECHECK_DELAY)
    second = {pid: row for pid, stat, comm in parse_stuck_exiting_gpu_procs(read_ps_exiting())
              for row in ((pid, stat, comm),)}
    return [second[pid] for pid, _, _ in first if pid in second]


def format_stuck_procs(rows):
    return ", ".join(f"PID {pid} ({comm}, {stat})" for pid, stat, comm in rows)


def kt_make_target(ds4, target, timeout=None, cpu_only=False):
    limit = kt_timeout("JW_KT_TEST_TIMEOUT", KT_TEST_TIMEOUT) if timeout is None else float(timeout)
    grace = kt_timeout("JW_KT_TERM_GRACE", KT_TERM_GRACE)
    env = dict(os.environ)
    if cpu_only:
        env["JW_KT_CPU_ONLY"] = "1"
    else:
        env.pop("JW_KT_CPU_ONLY", None)
    proc = subprocess.Popen(["make", "-C", ds4, target], start_new_session=True, env=env)
    try:
        return target, proc.wait(timeout=limit) == 0
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        if proc.poll() is None:
            proc.wait()
        stuck = stuck_exiting_gpu_procs()
        if stuck:
            print(f"FAIL {target}: timed out after {limit:.0f} s; REBOOT REQUIRED: "
                  f"{format_stuck_procs(stuck)} wedged in macOS kernel exit (?E)", flush=True)
        else:
            print(f"FAIL {target}: timed out after {limit:.0f} s", flush=True)
        return target, False


def kt_temp_roots():
    roots = []
    for raw in ("/tmp", "/private/tmp", tempfile.gettempdir()):
        if not raw or not os.path.isdir(raw):
            continue
        real = os.path.realpath(raw)
        if real not in roots:
            roots.append(real)
    return roots


def kt_temp_snapshot():
    snap = {}
    for root in kt_temp_roots():
        try:
            snap[root] = set(os.listdir(root))
        except OSError:
            snap[root] = set()
    return snap


def kt_cleanup_temp_ggufs(before):
    uid = os.getuid()
    removed = 0
    for root in kt_temp_roots():
        had = (before or {}).get(root, set())
        try:
            names = os.listdir(root)
        except OSError:
            continue
        for name in names:
            if name in had or not name.startswith("ds4"):
                continue
            full = os.path.join(root, name)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            if st.st_uid != uid:
                continue
            if os.path.isfile(full) and name.endswith(".gguf"):
                try:
                    os.unlink(full)
                    removed += 1
                except OSError:
                    pass
            elif os.path.isdir(full) and not os.path.islink(full):
                has_gguf = False
                for dpath, _, fnames in os.walk(full):
                    for fn in fnames:
                        if fn.endswith(".gguf"):
                            has_gguf = True
                            try:
                                os.unlink(os.path.join(dpath, fn))
                                removed += 1
                            except OSError:
                                pass
                if has_gguf:
                    shutil.rmtree(full, ignore_errors=True)
    return removed


def cmd_kt_run(commit, *targets):
    root = git_text(os.getcwd(), "rev-parse", "--show-toplevel")
    head = git_text(root, "rev-parse", "--verify", "-q", f"{commit}^{{commit}}") if root else None
    branch = git_text(root, "rev-parse", "--abbrev-ref", "HEAD") if root else None
    if not head or not branch:
        print(f"FAIL kt-run runs from a branch's worktree of this repository, and {commit} must be one of its commits")
        return False
    stuck = stuck_exiting_gpu_procs()
    if stuck:
        print(f"FAIL REBOOT REQUIRED: {format_stuck_procs(stuck)} wedged in macOS kernel exit (?E) "
              f"and cannot be killed: nothing exported or built", flush=True)
        return False
    folder = kt_build_folder(branch)
    os.makedirs(os.path.dirname(folder), exist_ok=True)
    free = shutil.disk_usage(os.path.dirname(folder)).free
    if free < KT_MIN_FREE_BYTES:
        print(f"FAIL {free / 1024 ** 3:.1f} GiB free on this Mac's disk; a kernel-test build needs "
              f"{KT_MIN_FREE_BYTES / 1024 ** 3:.0f} GiB: nothing exported or built")
        return False
    lock = kt_lock(folder)
    if not lock:
        print(f"FAIL another kt-run of {branch} is using {folder}")
        return False
    tree = git_text(root, "rev-parse", f"{head}^{{tree}}")
    temp_before = kt_temp_snapshot()
    finished = False
    signal.signal(signal.SIGTERM, stop_on_term)
    try:
        if not kt_export(root, folder, head, commit):
            print(f"FAIL {commit}'s ds4/ and scripts/ could not be exported to {folder}")
            return False
        ds4 = os.path.join(folder, engine_dir_name(root, head))
        graph = kt_graph(folder)
        bins = kt_binaries(targets, graph)
        if bins and subprocess.run(["make", "-C", ds4, f"-j{KT_PARALLEL}", *bins]).returncode != 0:
            print(f"FAIL {commit}: the kernel-test binaries did not build", flush=True)
            for t in targets:
                kt_record({"target": t, "commit": head, "tree": tree, "ok": False, "at": int(time.time()),
                           "where": "mbp", "model": None})
                print(f"FAIL {t} at {commit}", flush=True)
            with open(os.path.join(folder, KT_EXPORTED), "w") as f: f.write(head + "\n")
            finished = True
            return False
        cpu_targets = [t for t in targets if not kt_is_gpu_target(t, graph)]
        gpu_targets = [t for t in targets if kt_is_gpu_target(t, graph)]
        gpu_width = max(1, int(KT_GPU_PARALLEL))
        waves = [(cpu_targets[i:i + KT_PARALLEL], True) for i in range(0, len(cpu_targets), KT_PARALLEL)]
        waves += [(gpu_targets[i:i + gpu_width], False) for i in range(0, len(gpu_targets), gpu_width)]
        ok = True
        for wave, cpu_only in waves:
            if not cpu_only:
                stuck = stuck_exiting_gpu_procs()
                if stuck:
                    print(f"FAIL REBOOT REQUIRED: {format_stuck_procs(stuck)} wedged in macOS kernel exit (?E); "
                          f"stopping remaining GPU targets", flush=True)
                    ok = False
                    break
            if len(wave) == 1:
                rows = [kt_make_target(ds4, wave[0], cpu_only=cpu_only)]
            else:
                with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                    rows = list(pool.map(lambda t: kt_make_target(ds4, t, cpu_only=cpu_only), wave))
            for t, passed in rows:
                kt_record({"target": t, "commit": head, "tree": tree, "ok": passed, "at": int(time.time()),
                           "where": "mbp", "model": None})
                print(f"{'PASS' if passed else 'FAIL'} {t} at {commit}", flush=True)
                if not passed:
                    ok = False
            if not ok:
                break
            if not cpu_only:
                stuck = stuck_exiting_gpu_procs()
                if stuck:
                    print(f"FAIL REBOOT REQUIRED: {format_stuck_procs(stuck)} wedged in macOS kernel exit (?E); "
                          f"stopping remaining GPU targets", flush=True)
                    ok = False
                    break
        with open(os.path.join(folder, KT_EXPORTED), "w") as f: f.write(head + "\n")
        finished = True
        return ok
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        kt_cleanup_temp_ggufs(temp_before)
        if not finished:
            shutil.rmtree(folder, ignore_errors=True)
            print(f"kt-run: {folder} removed, the run did not end", flush=True)
        lock.close()


def cmd_kt_clean(branch):
    folder = kt_build_folder(branch)
    if not os.path.exists(folder):
        print(f"no kernel-test build folder for {branch} ({folder})")
        return True
    lock = kt_lock(folder)
    if not lock:
        print(f"FAIL a kt-run of {branch} is using {folder}; nothing removed")
        return False
    try:
        shutil.rmtree(folder)
        print(f"removed {folder}")
    finally:
        lock.close()
    return True


def kt_queued_only(name):
    queued = False
    for path in ("mbp.q", "studio.q", "studio2.q", "both.q", "all.q"):
        try:
            with open(os.path.join(QUEUE, path)) as f:
                if any(line.split("\t", 1)[0].strip() == name for line in f):
                    queued = True
                    break
        except OSError:
            pass
    if not queued:
        return False
    for path in ("running/mbp", "running/studio", "running/studio2"):
        try:
            with open(os.path.join(QUEUE, path)) as f:
                if any(line.strip() == name for line in f):
                    return False
        except OSError:
            pass
    return True


def active_job_log(name):
    logs_dir = os.path.join(QUEUE, "logs")
    prefix = f"{name}-"
    best, best_mtime = None, -1.0
    try:
        names = os.listdir(logs_dir)
    except OSError:
        return None
    for fn in names:
        if not (fn.startswith(prefix) and fn.endswith(".log")):
            continue
        full = os.path.join(logs_dir, fn)
        try:
            st = os.stat(full)
        except OSError:
            continue
        if st.st_mtime >= best_mtime:
            best_mtime = st.st_mtime
            best = full
    return best


def is_pure_install_job_name(name):
    low = name.lower()
    return "install" in low and not any(k in low for k in ("gate", "arms", "kt", "speed", "quality", "long"))


def cmd_kt_wait(name, seconds="3600"):
    limit = float(seconds)
    uncapped = os.environ.get("JW_KT_WAIT_UNCAPPED") == "1"
    pure_install = is_pure_install_job_name(name)
    effective_limit = min(limit, 600.0) if (pure_install and not uncapped) else limit
    stall_cap = 360.0 if (pure_install and not uncapped) else None
    deadline = None
    last_size = None
    last_growth = None
    while True:
        try:
            with open(os.path.join(QUEUE, "done.log")) as f:
                line = next((l for l in reversed(f.read().splitlines()) if f" done {name} on " in l), None)
        except OSError:
            line = None
        if line:
            break
        if kt_queued_only(name):
            deadline = None
            last_size = None
            last_growth = None
        else:
            now_t = time.time()
            if deadline is None:
                deadline = now_t + effective_limit
            if stall_cap is not None:
                active_log = active_job_log(name)
                if active_log:
                    try:
                        sz = os.path.getsize(active_log)
                    except OSError:
                        sz = None
                    if sz is not None:
                        if last_size is None or sz != last_size:
                            last_size = sz
                            last_growth = now_t
                        elif last_growth is not None and (now_t - last_growth) >= stall_cap:
                            print(f"FAIL {name} log stalled for {int(now_t - last_growth)} s: {active_log}")
                            try:
                                with open(active_log, errors="replace") as lf:
                                    for tail_line in lf.read().splitlines()[-10:]:
                                        print(f"  {tail_line}")
                            except OSError:
                                pass
                            return False
            if now_t >= deadline:
                shown = int(effective_limit) if effective_limit != limit else seconds
                print(f"FAIL {name} had not ended after {shown} s")
                return False
        time.sleep(10)
    log = re.search(r" log=(\S+)", line)
    if log and os.path.exists(log.group(1)):
        with open(log.group(1), errors="replace") as f:
            for row in f:
                if row.startswith(("PASS ", "FAIL ")): print(row.rstrip())
    print(line)
    return re.search(r" exit=0( |$)", line) is not None


def cmd_kt_check(branch):
    root = this_repo_root()
    listing = git_text(root, "worktree", "list", "--porcelain") or ""
    for block in listing.split("\n\n"):
        if f"branch refs/heads/{branch}" in block.splitlines():
            root = block.splitlines()[0][len("worktree "):]
    tip = git_text(root, "rev-parse", "--short", branch)
    files = kt_branch_files(root, branch) if tip else None
    if files is None:
        print(f"FAIL {branch}'s difference to main could not be read")
        return False
    graph = kt_graph(root)
    base = git_text(root, "merge-base", "main", branch)
    reached = kt_reach(files, graph, root=root, old=base, new=branch)
    missing = kt_unpassed(root, tip, reached, graph)
    fails = []
    if missing:
        said = [f"{t} ({why}, on the Studio)" if t in graph["model"] else f"{t} ({why})" for t, why in missing]
        fails.append(f"FAIL tests not passed at {tip}: {', '.join(said)}; queue them: cd {root} && python3 clients/jw.py kt")
    for f in kt_orphans(root, files, graph, base=base):
        fails.append(f"FAIL {f} builds but no test- target runs it; add one to {engine_dir_name(root)}/Makefile")
    for t in kt_unnamed(root, branch, files, graph):
        fails.append(f"FAIL {t} loads $(DS4_TEST_MODEL) and neither its target, its binaries nor its recipe names a "
                     f"family ({', '.join(FAMILIES)}); name one, so the test is owed and runs on that family's gate model")
    if fails:
        print("\n".join(fails))
        return False
    model = len(reached & set(graph["model"]))
    print(f"kernel and model tests: {len(reached) - model} kernel and {model} model test(s) reached at {tip}, each "
          f"with a standing pass" if reached else f"kernel and model tests: none reached at {tip}")
    return True


def load_gate_store(path):
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        return None, str(e)
    if not isinstance(data, dict) or not data:
        return None, "empty or invalid JSON object"
    return data, None


def load_quality_gate_module(root):
    qg_path = os.path.join(root, "scripts", "quality-gate.py")
    if not os.path.exists(qg_path):
        qg_path = os.path.join(this_repo_root(), "scripts", "quality-gate.py")
    if not os.path.exists(qg_path):
        return None
    scripts_dir = os.path.dirname(qg_path)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location("_jucee_quality_gate_check", qg_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gate_kernel_paths(root, base, tip):
    mod = load_quality_gate_module(root)
    if mod is not None:
        return list(mod.kernel_paths(Path(root), base, tip))
    diff = (git_text(root, "diff", "--name-only", base, tip) or "").splitlines()
    return [f for f in diff if f.startswith(("engine/", "ds4/")) and not f.startswith(("engine/tests/", "engine/gguf-tools/", "engine/docs/", "ds4/tests/", "ds4/gguf-tools/", "ds4/docs/"))
            and f.endswith((".c", ".h", ".m", ".metal", ".inc"))]


def gate_release_families(root):
    mod = load_quality_gate_module(root)
    if mod is not None and hasattr(mod, "RELEASE_FAMILIES"):
        return set(mod.RELEASE_FAMILIES)
    return set(GATE_RELEASE_FAMILIES_FALLBACK)


def gate_model_archs(needed):
    archs = {}
    if not needed:
        return archs
    hosts_to_check = []
    if _PEERS:
        rows = _PEERS[0]
    else:
        s, d = call(MBP, "/peers", timeout=5, tries=1)
        rows = [p for p in d.get("peers") or [] if isinstance(p, dict)] if s == 200 and isinstance(d, dict) else None
    if rows is not None:
        others = [p for p in rows if not p.get("self")]
        hits = [p for p in others if "studio" in (p.get("name") or "").lower()]
        if not hits and len(others) == 1:
            hits = others
        if len(hits) == 1:
            addr = peer_addr(hits[0])
            if addr:
                hosts_to_check.append(addr)
        for p in others:
            addr = peer_addr(p)
            if addr and addr not in hosts_to_check:
                hosts_to_check.append(addr)
    for host in hosts_to_check:
        s, d = call(host, "/models", timeout=5, tries=1)
        if s == 200 and isinstance(d, dict):
            for m in d.get("models") or ():
                if isinstance(m, dict) and m.get("id"):
                    arch = (m.get("gguf") or {}).get("arch")
                    if arch and m["id"] not in archs:
                        archs[m["id"]] = arch
        if needed <= archs.keys():
            return archs
    if not (needed <= archs.keys()):
        s, d = call(MBP, "/models", timeout=5, tries=1)
        if s == 200 and isinstance(d, dict):
            for m in d.get("models") or ():
                if isinstance(m, dict) and m.get("id"):
                    arch = (m.get("gguf") or {}).get("arch")
                    if arch and m["id"] not in archs:
                        archs[m["id"]] = arch
    return archs


def cmd_gate_check(branch, *args):
    msg_path = None
    i = 0
    while i < len(args):
        if args[i] == "--msg" and i + 1 < len(args):
            msg_path = args[i + 1]
            i += 2
        else:
            print(f"FAIL unknown gate-check option: {args[i]}")
            return False
    root = this_repo_root()
    listing = git_text(root, "worktree", "list", "--porcelain") or ""
    for block in listing.split("\n\n"):
        if f"branch refs/heads/{branch}" in block.splitlines():
            root = block.splitlines()[0][len("worktree "):]
    tip_full = git_text(root, "rev-parse", "--verify", f"{branch}^{{commit}}")
    tip = git_text(root, "rev-parse", "--short", tip_full) if tip_full else None
    base = git_text(root, "merge-base", "main", tip_full) if tip_full else None
    raw = git_text(root, "diff", "--name-only", base, tip_full) if base else None
    if raw is None or not tip:
        print(f"FAIL {branch}'s difference to main could not be read")
        return False
    files = gate_reach.without_test_only_makefile(raw.splitlines(), root, base, tip_full)
    reaches_lp = any(gate_reach.reaches(f, None, "long-path") for f in files)
    reaches_sp = any(gate_reach.reaches(f, None, "speed") for f in files)
    if not reaches_lp and not reaches_sp:
        print(f"long-path and speed gates: none reached at {tip}")
        return True
    if msg_path is not None:
        try:
            with open(msg_path) as f:
                msg_text = f.read()
        except OSError as e:
            print(f"FAIL {msg_path} could not be read: {e}")
            return False
        if gate_reach.GATES_NONE.search(msg_text):
            kpaths = gate_kernel_paths(root, base, tip_full)
            if kpaths:
                sample = ", ".join(kpaths[:5]) + (f" (+{len(kpaths) - 5} more)" if len(kpaths) > 5 else "")
                print(f"FAIL Gates: none cannot waive long-path or speed gates when kernel files changed: {sample}")
                return False
            ran = gate_reach.branch_gate_passes(base, tip_full, where=root)
            if ran:
                sample = ", ".join(ran[:5]) + (f" (+{len(ran) - 5} more)" if len(ran) > 5 else "")
                print(f"FAIL Gates: none refused: gate runs already exist on this branch ({sample}); pass every owed model instead of waiving gates")
                return False
            print(f"long-path and speed gates: waived by Gates: none at {tip}")
            return True
    fails = []
    lp_store, sp_store = {}, {}
    if reaches_lp:
        lp_store, err = load_gate_store(LONG_PATH_STORE)
        if err:
            fails.append(f"FAIL long-path gate store {LONG_PATH_STORE} could not be read ({err}); cannot verify owed long-path gates")
            lp_store = {}
    if reaches_sp:
        sp_store, err = load_gate_store(SPEED_STORE)
        if err:
            fails.append(f"FAIL speed gate store {SPEED_STORE} could not be read ({err}); cannot verify owed speed gates")
            sp_store = {}
    lp_all = reaches_lp and all(any(gate_reach.reaches(f, fam, "long-path") for f in files) for fam in FAMILIES)
    sp_all = reaches_sp and all(any(gate_reach.reaches(f, fam, "speed") for f in files) for fam in FAMILIES)
    needed = {m.partition(":")[0] for m in (*lp_store, *sp_store)}
    archs = gate_model_archs(needed)
    owed_lp, unknown_lp = [], []
    if reaches_lp and lp_store:
        for mid in sorted(lp_store):
            arch = archs.get(mid)
            if lp_all:
                owed_lp.append((mid, arch))
            elif not arch or not gate_reach.family_of(arch):
                unknown_lp.append(mid)
            elif gate_reach.reached(files, arch, "long-path"):
                owed_lp.append((mid, arch))
        if unknown_lp:
            fails.append(f"FAIL long-path gate: could not read architecture from supervisor for {', '.join(unknown_lp)} to check family reach")
        elif not lp_all:
            covered_lp = {gate_reach.family_of(arch) for _, arch in owed_lp if arch}
            missing_rel = sorted((gate_reach.direct_families(files) & gate_release_families(root)) - covered_lp)
            if missing_rel:
                fails.append(f"FAIL long-path gate: no model in {LONG_PATH_STORE} covers touched release family(ies): {', '.join(missing_rel)}")
    owed_sp, unknown_sp = [], []
    if reaches_sp and sp_store:
        for name in sorted(sp_store):
            arch = archs.get(name.partition(":")[0])
            if sp_all:
                owed_sp.append((name, arch))
            elif not arch or not gate_reach.family_of(arch):
                unknown_sp.append(name)
            elif gate_reach.reached(files, arch, "speed"):
                owed_sp.append((name, arch))
        if unknown_sp:
            fails.append(f"FAIL speed gate: could not read architecture from supervisor for {', '.join(unknown_sp)} to check family reach")
    passes = gate_reach.load_passes()
    missing_lp = []
    notes = []
    for mid, arch in owed_lp:
        ok, why = gate_reach.pass_covers("long-path check", "long-path", mid, arch, tip_full, where=root, passes=passes)
        if not ok:
            missing_lp.append((mid, why))
        else:
            note = gate_reach.pass_disclosure("long-path check", mid, passes=passes)
            if note:
                notes.append(f"long-path {mid}: {note}")
    missing_sp = []
    for name, arch in owed_sp:
        ok, why = gate_reach.pass_covers("speed check", "speed", name, arch, tip_full, where=root, passes=passes)
        if not ok:
            missing_sp.append((name, why))
        else:
            note = gate_reach.pass_disclosure("speed check", name, passes=passes)
            if note:
                notes.append(f"speed {name}: {note}")
    if missing_lp:
        said = [f"{mid} ({why})" for mid, why in missing_lp]
        models_arg = " ".join(mid for mid, _ in missing_lp)
        fails.append(f"FAIL long-path gate not passed at {tip}: {', '.join(said)}")
        fails.append(f"  run: python3 scripts/long-path-gate.py check {models_arg} --leader $(python3 clients/jw.py host studio)")
    if missing_sp:
        said = [f"{name} ({why})" for name, why in missing_sp]
        models_arg = " ".join(name for name, _ in missing_sp)
        fails.append(f"FAIL speed gate not passed at {tip}: {', '.join(said)}")
        fails.append(f"  run: python3 scripts/speed-gate.py check {models_arg} --leader $(python3 clients/jw.py host studio)")
    if fails:
        for line in notes:
            print(f"  note: {line}")
        print("\n".join(fails))
        return False
    print(f"long-path and speed gates: {len(owed_lp)} long-path and {len(owed_sp)} speed model(s) reached at {tip}, each with a standing pass")
    for line in notes:
        print(f"  note: {line}")
    return True


def lane_held(lane, run):
    try:
        with open(os.path.join(QUEUE, "running", f".{lane}.run")) as f: return f.read().strip() == run
    except OSError:
        return False


def studio_recipe(ds4, target, assigns):
    dry = subprocess.run(["make", "--no-print-directory", "-s", "-n", "-C", ds4, target, *assigns],
                         capture_output=True, text=True, env={**os.environ, "DS4_TEST_ALLOW_BUSY": "1"})
    text = re.sub(r"\\\n[ \t]*", " ", dry.stdout)
    lines = [l.replace(os.path.realpath(ds4) + "/", "").replace(ds4 + "/", "") for l in text.splitlines() if l.strip()]
    if dry.returncode != 0 or not lines:
        return None, dry.stderr.strip()[-300:]
    exports = f"export {' '.join(shlex.quote(a) for a in assigns)} && " if assigns else ""
    return exports + " && ".join(lines), ""


def cmd_studio_test(*args):
    targets = [a for a in args if "=" not in a]
    assigns = [a for a in args if "=" in a]
    root = git_text(os.getcwd(), "rev-parse", "--show-toplevel")
    if not root or os.path.realpath(root) == os.path.realpath(os.path.dirname(repo_common_dir(root))):
        print("FAIL studio-test runs from a branch's own worktree, never the main checkout")
        return False
    if git_text(root, "status", "--porcelain"):
        print("FAIL commit first: a test of uncommitted files proves nothing a landing can cite")
        return False
    run = os.environ.get("JW_JOB", "").split("/")[0]
    if not run or not lane_held("studio", run):
        print("FAIL studio-test runs inside a queue job that holds the studio lane")
        return False
    graph = kt_graph(root)
    unknown = [t for t in targets if t not in graph["closure"]]
    if not targets or unknown:
        print(f"FAIL not a test target of ds4/Makefile: {', '.join(unknown) or '(none named)'}")
        return False
    given = next((a.split("=", 1)[1] for a in assigns if a.startswith("DS4_TEST_MODEL=")), None)
    unnamed = [t for t in targets if t in graph["model"] and not graph["model"][t] and not given]
    if unnamed:
        print(f"FAIL {', '.join(unnamed)} names no family, so no gate model can be read for it; give DS4_TEST_MODEL=PATH")
        return False
    host = studio()
    s, d = call(host, "/instance", timeout=5, tries=1)
    state = d.get("state") if s == 200 and isinstance(d, dict) else None
    if state not in ("off", "failed"):
        print(f"FAIL the Studio is {state or 'unreachable'}: a test loads its model only on a Studio that holds none")
        return False
    clamped = gate_reach.gpu_clamped_error(call, host)
    if clamped:
        print(f"FAIL {clamped}")
        return False
    _, reg = call(host, "/models", timeout=10, tries=1)
    registry = [m for m in reg.get("models", []) if isinstance(m, dict)] if isinstance(reg, dict) else []
    rows = {m.get("model"): m for m in registry}
    gated = gate_model_ids()
    gated_norm = {norm_model_id(mid) for mid in gated if norm_model_id(mid)}
    chosen = {}
    for t in targets:
        family = None if given else graph["model"].get(t)
        if not family:
            chosen[t] = None
            continue
        family_models = [m for m in registry if (m.get("gguf") or {}).get("residentBytes")
                         and gate_reach.family_of((m.get("gguf") or {}).get("arch")) == family]
        picks = [m for m in family_models if isinstance(m.get("id"), str) and m.get("id") in gated]
        if not picks:
            picks = [m for m in family_models if norm_model_id(m.get("id")) in gated_norm]
        if not picks:
            print(f"FAIL the Studio's registry holds none of the gates' models ({', '.join(sorted(gated)) or 'none'}) "
                  f"of {family}, which {t} loads")
            return False
        chosen[t] = min(picks, key=lambda m: (m["gguf"]["residentBytes"], m["id"]))
    models = {a.split("=", 1)[1] for a in assigns if a.endswith(".gguf")} | {m["model"] for m in chosen.values() if m}
    if models:
        _, sup = call(host, "/supervisor", timeout=10, tries=1)
        resident = [((rows.get(m) or {}).get("gguf") or {}).get("residentBytes") for m in models]
        room = ((sup or {}).get("host") or {}).get("memoryAvailableBytes") if isinstance(sup, dict) else None
        if None in resident or not room:
            print("FAIL every .gguf named must be a model in the Studio's registry, with its resident bytes, and the "
                  "Studio's free memory must read")
            return False
        if max(resident) > room:
            print(f"FAIL the largest model named holds {max(resident) / 1024 ** 3:.1f} GiB resident and the Studio has "
                  f"{room / 1024 ** 3:.1f} GiB free")
            return False
    commit = git_text(root, "rev-parse", "--short", "HEAD")
    head, tree = git_text(root, "rev-parse", "HEAD"), git_text(root, "rev-parse", "HEAD^{tree}")
    build = os.path.join(STUDIO_TEST_BUILDS, f"{commit}-{os.getpid()}")
    remote = f"jucee-work/studio-test/{commit}"
    os.makedirs(build, exist_ok=True)
    signal.signal(signal.SIGTERM, stop_on_term)
    try:
        return studio_test_run(root, build, remote, commit, head, tree, host, targets, assigns, graph, chosen, rows,
                               given)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        shutil.rmtree(build, ignore_errors=True)
        gone = shlex.quote(remote)
        if on_host(host, f"rm -rf {gone} || rm -rf {gone}", 120).returncode != 0:
            print(f"{host}: {remote} could not be removed; the next studio-test of {commit} replaces it", flush=True)


def studio_remote_cmd(remote, recipe, limit, folder="ds4"):
    runner = (
        "import os,signal,subprocess,sys\n"
        "p=subprocess.Popen(['/bin/bash','-c',sys.argv[1]],start_new_session=True)\n"
        "with open('../.pgid','w') as f: f.write(f'{p.pid}\\n')\n"
        "try:\n"
        "    rc=p.wait(timeout=float(sys.argv[2]))\n"
        "except subprocess.TimeoutExpired:\n"
        "    try: os.killpg(p.pid,signal.SIGTERM)\n"
        "    except OSError: pass\n"
        "    try: p.wait(timeout=5)\n"
        "    except subprocess.TimeoutExpired: pass\n"
        "    try: os.killpg(p.pid,signal.SIGKILL)\n"
        "    except OSError: pass\n"
        "    if p.poll() is None: p.wait()\n"
        "    sys.exit(124)\n"
        "sys.exit(rc)\n"
    )
    return (f"cd {shlex.quote(remote)}/{folder} && python3 -c {shlex.quote(runner)} "
            f"{shlex.quote(recipe)} {shlex.quote(f'{limit:.3f}')}")


def studio_stop_remote(host, remote):
    qf = shlex.quote(f"{remote}/.pgid")
    on_host(host, f"p=$(cat {qf} 2>/dev/null); [ -n \"$p\" ] && kill -TERM -- -\"$p\" 2>/dev/null; "
                  f"sleep 2; [ -n \"$p\" ] && kill -KILL -- -\"$p\" 2>/dev/null; rm -f {qf}", 30)


def recipe_assign(text):
    name, eq, value = text.partition("=")
    if not eq or not re.fullmatch(r"[A-Z][A-Z0-9_]*", name) or not value or "\n" in value:
        return None
    if value.startswith("~/"):
        return f'{name}="$HOME"/{shlex.quote(value[2:])}'
    return f"{name}={shlex.quote(value)}"


def cmd_studio_recipe(*args):
    if len(args) < 2:
        print(__doc__)
        return False
    name, need, assigns = args[0], args[1], args[2:]
    root = git_text(os.getcwd(), "rev-parse", "--show-toplevel")
    if not root or os.path.realpath(root) == os.path.realpath(os.path.dirname(repo_common_dir(root))):
        print("FAIL studio-recipe runs from a branch's own worktree, never the main checkout")
        return False
    if git_text(root, "status", "--porcelain"):
        print("FAIL commit first: the Studio runs the commit's recipe, not this folder's files")
        return False
    run = os.environ.get("JW_JOB", "").split("/")[0]
    if not run or not lane_held("studio", run):
        print("FAIL studio-recipe runs inside a queue job that holds the studio lane")
        return False
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.sh", name) or \
            git_text(root, "ls-tree", "--name-only", "HEAD", f"recipes/{name}") != f"recipes/{name}":
        print(f"FAIL not a recipe of this commit: recipes/{name} (a .sh file directly in recipes/)")
        return False
    try:
        need_bytes = float(need) * 1024 ** 3
    except ValueError:
        need_bytes = -1.0
    if not 0 <= need_bytes < float("inf"):
        print(f"FAIL NEED_GIB is the GiB the recipe writes on the Studio, a number: {need}")
        return False
    sets = [recipe_assign(a) for a in assigns]
    if None in sets:
        print(f"FAIL not VAR=VALUE (an upper-case name, a value on one line): {assigns[sets.index(None)]}")
        return False
    host = studio()
    s, d = call(host, "/instance", timeout=5, tries=1)
    state = d.get("state") if s == 200 and isinstance(d, dict) else None
    if state not in ("off", "failed"):
        print(f"FAIL the Studio is {state or 'unreachable'}: a recipe reads and writes whole model files only on a "
              f"Studio that holds no model")
        return False
    _, sup = call(host, "/supervisor", timeout=10, tries=1)
    disk = (sup.get("host") or {}) if isinstance(sup, dict) else {}
    free, floor = disk.get("modelsDiskFreeBytes"), disk.get("modelsDiskFloorBytes") or 0
    if not isinstance(free, (int, float)) or not isinstance(floor, (int, float)):
        print("FAIL the Studio's free models disk space could not be read")
        return False
    if free - need_bytes < floor:
        print(f"FAIL the recipe writes {need_bytes / 1024 ** 3:.1f} GiB and the Studio's models disk has "
              f"{free / 1024 ** 3:.1f} GiB free, {floor / 1024 ** 3:.1f} GiB of which the app keeps free")
        return False
    commit = git_text(root, "rev-parse", "--short", "HEAD")
    build = os.path.join(STUDIO_RECIPE_BUILDS, f"{commit}-{os.getpid()}")
    remote = f"jucee-work/studio-recipe/{commit}"
    os.makedirs(build, exist_ok=True)
    signal.signal(signal.SIGTERM, stop_on_term)
    ended = False
    try:
        ok = studio_recipe_run(root, build, remote, commit, host, name, sets)
        ended = True
        return ok
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        shutil.rmtree(build, ignore_errors=True)
        if not ended: studio_stop_remote(host, remote)
        gone = shlex.quote(remote)
        if on_host(host, f"rm -rf {gone} || rm -rf {gone}", 120).returncode != 0:
            print(f"{host}: {remote} could not be removed; the next studio-recipe of {commit} replaces it", flush=True)


def studio_recipe_run(root, build, remote, commit, host, name, sets):
    recipe_paths = ("recipes", f"{engine_dir_name(root, 'HEAD')}/gguf-tools")
    archive = subprocess.Popen(["git", "-C", root, "archive", "HEAD", *recipe_paths], stdout=subprocess.PIPE)
    unpacked = subprocess.run(["tar", "-x", "-C", build], stdin=archive.stdout)
    archive.stdout.close()
    if archive.wait() != 0 or unpacked.returncode != 0:
        print(f"FAIL {commit}'s {' and '.join(recipe_paths)} could not be exported to {build}")
        return False
    ssh = ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_name(host)]
    made = shlex.quote(remote)
    if on_host(host, f"mkdir -p {made} && rm -f {made}/.pgid", 20).returncode != 0 or subprocess.run(
            ["rsync", "-a", "--delete", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10", build + "/",
             f"{ssh_name(host)}:{remote}/"]).returncode != 0:
        print(f"FAIL the recipes at {commit} were not copied to the Studio")
        return False
    limit = kt_timeout("JW_STUDIO_RECIPE_TIMEOUT", STUDIO_RECIPE_TIMEOUT)
    recipe = " ".join(["PYTHONUNBUFFERED=1", *sets, "sh", shlex.quote(name)])
    print(f"studio recipes/{name}: {recipe}", flush=True)
    try:
        rc = subprocess.run([*ssh, studio_remote_cmd(remote, recipe, limit, "recipes")], timeout=limit + 30).returncode
    except subprocess.TimeoutExpired:
        studio_stop_remote(host, remote)
        rc = 124
    why = "" if rc == 0 else f": timed out after {limit:.0f} s" if rc == 124 else f": exit {rc}"
    print(f"{'PASS' if rc == 0 else 'FAIL'} recipes/{name} on the Studio at {commit}{why}", flush=True)
    return rc == 0


def studio_test_run(root, build, remote, commit, head, tree, host, targets, assigns, graph, chosen, rows, given):
    eng = engine_dir_name(root, head)
    archive = subprocess.Popen(["git", "-C", root, "archive", head, eng, "scripts"], stdout=subprocess.PIPE)
    unpacked = subprocess.run(["tar", "-x", "-C", build], stdin=archive.stdout)
    archive.stdout.close()
    if archive.wait() != 0 or unpacked.returncode != 0:
        print(f"FAIL {commit}'s {eng}/ and scripts/ could not be exported to {build}")
        return False
    ds4 = os.path.join(build, eng)
    recipes = []
    for t in targets:
        deps = sorted(graph["rules"][t])
        if deps and subprocess.run(["make", "-C", ds4, *deps]).returncode != 0:
            print(f"FAIL {t}'s binaries did not build here")
            return False
        model = [f"DS4_TEST_MODEL={chosen[t]['model']}"] if chosen[t] else []
        recipe, why = studio_recipe(ds4, t, [*assigns, *model])
        if recipe is None:
            print(f"FAIL {t}'s recipe could not be read: {why}")
            return False
        recipes.append(recipe)
    ssh = ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_name(host)]
    if on_host(host, f"mkdir -p {shlex.quote(remote)}", 20).returncode != 0 or subprocess.run(
            ["rsync", "-a", "--delete", "--exclude", "*.o", "--exclude", "*.dSYM", "-e",
             "ssh -o BatchMode=yes -o ConnectTimeout=10", ds4, f"{ssh_name(host)}:{remote}/"]).returncode != 0:
        print(f"FAIL ds4/ at {commit} was not copied to the Studio")
        return False
    ok = True
    limit = kt_timeout("JW_STUDIO_TEST_TIMEOUT", STUDIO_TEST_TIMEOUT)
    for t, recipe in zip(targets, recipes):
        clamped = gate_reach.gpu_clamped_error(call, host)
        if clamped:
            print(f"FAIL {t} on the Studio: {clamped}", flush=True)
            ok = False
            break
        model = chosen[t]["id"] if chosen[t] else ((rows.get(given) or {}).get("id") or given if given else None)
        print(f"studio {t}{f' on {model}' if model else ''}: {recipe}", flush=True)
        remote_cmd = studio_remote_cmd(remote, recipe, limit, folder=eng)
        try:
            rc = subprocess.run([*ssh, remote_cmd], timeout=limit + 30).returncode
            if rc == 124:
                print(f"FAIL {t} on the Studio: timed out after {limit:.0f} s", flush=True)
            ok = rc == 0
        except subprocess.TimeoutExpired:
            print(f"FAIL {t} on the Studio: timed out after {limit:.0f} s", flush=True)
            studio_stop_remote(host, remote)
            ok = False
        kt_record({"target": t, "commit": head, "tree": tree, "ok": ok, "at": int(time.time()), "where": "studio",
                   "model": model, "assigns": [a for a in assigns if not a.startswith("DS4_TEST_MODEL=")]})
        print(f"{'PASS' if ok else 'FAIL'} {t} on the Studio at {commit}", flush=True)
        if not ok:
            break
    return ok


def norm_model_id(mid):
    return re.sub(r"[^a-z0-9]+", "", mid.lower()) if isinstance(mid, str) else ""


def gate_model_ids():
    stores = []
    for _, _, _, path in GATE_JOBS.values():
        try:
            with open(os.path.expanduser(path)) as f: stored = json.load(f)
        except (OSError, ValueError):
            stored = {}
        stores.append(set(stored) if isinstance(stored, dict) else set())
    return set.intersection(*stores)


def cmd_reach(*files):
    if not files:
        print(__doc__)
        return False
    root = git_text(os.getcwd(), "rev-parse", "--show-toplevel") or this_repo_root()
    files = [os.path.relpath(os.path.abspath(f), root) if os.path.isabs(f) or os.path.exists(f) else f for f in files]
    any_gpu_gate = False
    for family in FAMILIES:
        for gate in gate_reach.GATE_READS:
            hit = [f for f in files if gate_reach.reaches(f, family, gate)]
            if hit:
                any_gpu_gate = True
            print(f"{family} {gate} gate: {'reached by ' + ', '.join(hit) if hit else 'not reached'}")
    graph = kt_graph(root)
    base = git_text(root, "merge-base", "main", "HEAD")
    mk_diff = base and any(m in (git_text(root, "diff", "--name-only", base) or "").splitlines() for m in ("engine/Makefile", "ds4/Makefile"))
    reached = kt_reach(files, graph, root=root, old=base, new=None) if mk_diff else kt_reach(files, graph)
    kernel = sorted(reached - set(graph["model"]))
    model = [f"{t} ({graph['model'][t]})" for t in sorted(reached) if t in graph["model"]]
    print(f"kernel tests ({len(kernel)}): {', '.join(kernel) or 'none'}")
    print(f"model tests on the Studio ({len(model)}): {', '.join(model) or 'none'}")
    console_hits = gate_reach.console_ui_reached(files)
    print(f"console UI fixtures: {'reached by ' + ', '.join(console_hits) if console_hits else 'not reached'}")
    if any_gpu_gate and not kernel and not model and not any(f.startswith(("engine/", "ds4/")) for f in files):
        print("note: 0 kernel files reached; if this change is copy/UI/plumbing-only (no engine, launch, or split math changes), confirm with your reviewer and use 'Gates: none - <reason>' instead of running GPU gates")
    return True


def write_shader_template(path):
    with open(SYSTEM_TRACE_TEMPLATE, "rb") as f: archive = plistlib.load(f)
    objects = archive["$objects"]
    true_at = next(i for i, o in enumerate(objects) if o is True)
    keys = {objects.index(name) for name in SHADER_PROFILER_KEYS}
    switched = 0
    for o in objects:
        if isinstance(o, dict) and "NS.keys" in o:
            for j, k in enumerate(o["NS.keys"]):
                if isinstance(k, plistlib.UID) and k.data in keys:
                    o["NS.objects"][j] = plistlib.UID(true_at)
                    switched += 1
    if switched < len(keys): raise ValueError("the template names no shader profiler settings")
    with open(path, "wb") as f: plistlib.dump(archive, f, fmt=plistlib.FMT_BINARY)


def trace_table(path):
    values, columns, rows = {}, [], []
    def value(e):
        ref = e.get("ref")
        if ref is not None: return values.get(ref, ("", ""))
        v = ((e.text or "").strip(), e.get("fmt") or (e.text or "").strip())
        if not v[0] and len(e): v = ("", " / ".join(value(c)[1] for c in e))
        if e.get("id") is not None: values[e.get("id")] = v
        return v
    for _, e in ET.iterparse(path, events=("end",)):
        if e.tag == "mnemonic":
            columns.append(e.text)
        elif e.tag == "row":
            rows.append([value(c) for c in e])
            e.clear()
    return columns, rows


def table_line(tag, schema, path):
    try:
        columns, rows = trace_table(path)
    except (OSError, ET.ParseError) as e:
        print(f"{tag} {schema}: could not be read: {e}", flush=True)
        return 0
    print(f"{tag} {schema}: {len(rows)} rows, columns {' '.join(c or '?' for c in columns)}", flush=True)
    return len(rows)


def serving_ranks(mid):
    ranks = []
    for host in machine_hosts():
        s, d = call(host, "/instance")
        if isinstance(d, dict) and d.get("modelId") == mid and d.get("state") in SERVING and d.get("processId"):
            ranks.append((host, d["processId"], d.get("role")))
            ranks += [(host, r["processId"], "worker") for r in d.get("ranks") or [] if r.get("processId")]
    return ranks


def host_tag(host):
    return "local" if host == MBP else host


def remote_profile_dir():
    return ".jucee/profile-" + "".join(c if c.isalnum() else "-" for c in os.environ.get("JW_JOB", "job"))


def profile_record_command(where, trace, seconds):
    q = shlex.quote(where)
    return (f"DEVELOPER_DIR={shlex.quote(XCODE_DEVELOPER)} xcrun xctrace record --template {q}/shader.tracetemplate "
            f"--all-processes --time-limit {seconds}s --output {q}/{trace}")


def profile_room(host, place):
    r = on_host(host, f"df -Pk {shlex.quote(place)} \"$(getconf DARWIN_USER_TEMP_DIR)\" | awk 'NR>1{{print $4}}'", 30)
    sizes = [int(x) for x in r.stdout.split() if x.isdigit()]
    return min(sizes) * 1024 if r.returncode == 0 and len(sizes) == 2 else None


def profile_clear_scratch(hosts):
    clean = True
    for host in hosts:
        names = " ".join(shlex.quote(n) for n in PROFILE_SCRATCH_NAMES)
        r = on_host(host, f"python3 -c {shlex.quote(PROFILE_SCRATCH_CLEAR)} {names}", 120)
        said = r.stdout.split()
        if r.returncode != 0 or len(said) != 3 or not all(w.isdigit() for w in said):
            print(f"FAIL {host}: the profiler's scratch in its temp folder was not removed: {(r.stderr or r.stdout).strip()[-300:]}")
            clean = False
            continue
        held = f"; {said[2]} more are held open by a running process and stay" if int(said[2]) else ""
        print(f"{host}: removed {said[0]} profiler scratch files, {int(said[1]) / 1024 ** 3:.1f} GiB, from its temp folder{held}", flush=True)
    return clean


def xctrace_running(host):
    r = on_host(host, "pgrep -x xctrace", 30)
    return None if r.returncode not in (0, 1) else r.returncode == 0


def xctrace_still_running(hosts, until):
    while True:
        running = [h for h in hosts if xctrace_running(h) is not False]
        if not running or time.time() >= until: return set(running)
        time.sleep(PROFILE_STOP_POLL_SECONDS)


def shader_sample_bytes(host, trace):
    r = on_host(host, f"python3 -c {shlex.quote(PROFILE_SHADER_STORE)} {shlex.quote(trace)} {PROFILE_SAMPLE_SCHEMA}", 60)
    size = r.stdout.strip()
    return int(size) if r.returncode == 0 and size.isdigit() else None


PROFILE_READY_EXTRA_SECONDS = 6


def profile_wait_attach(todo, place, name, seconds):
    time.sleep(PROFILE_ATTACH_SECONDS)
    waited = float(PROFILE_ATTACH_SECONDS)
    budget = max(0.0, min(float(PROFILE_READY_EXTRA_SECONDS), float(seconds) - waited - 4.0))
    if budget <= 0.0:
        return waited
    deadline = time.time() + budget
    late = False
    pending = list(todo)
    while pending:
        pending = [h for h in pending
                   if on_host(h, f"test -e {shlex.quote(place[h] + '/' + name(h) + '.trace')}", 15).returncode != 0]
        if not pending or time.time() >= deadline:
            break
        late = True
        time.sleep(1)
        waited += 1.0
    if late and not pending and waited + 1.0 < float(seconds) - 2.0:
        time.sleep(1)
        waited += 1.0
    return waited


def cmd_profile(mid, promptfile, outdir, tag, out="16", seconds="40", requests="1"):
    if not os.environ.get("JW_JOB"):
        print("FAIL profile runs only as a queue job (qadd.sh), which holds the machines it records")
        return False
    if not (str(out).isdigit() and int(out) > 0 and str(seconds).isdigit() and int(seconds) > PROFILE_ATTACH_SECONDS):
        print(f"FAIL OUT ({out}) and SECONDS ({seconds}) are whole numbers, SECONDS more than the {PROFILE_ATTACH_SECONDS} s a recording takes to start")
        return False
    if not (str(requests).isdigit() and int(requests) > 0):
        print(f"FAIL N ({requests}) is a whole number of requests sent at once, 1 or more")
        return False
    out, seconds, requests = int(out), int(seconds), int(requests)
    try:
        with open(promptfile) as f: text = f.read()
    except OSError as e:
        print(f"FAIL {promptfile}: {e}")
        return False
    if os.path.exists(os.path.join(outdir, f"{tag}{PROFILE_RECORDING}")):
        print(f"FAIL {tag} is already recorded in {outdir}: use another TAG, or export it first")
        return False
    ranks = serving_ranks(mid)
    if not ranks:
        print(f"FAIL {mid} is not serving on any machine; launch it first in this job")
        return False
    lead = next((h for h, _, role in ranks if role != "worker"), None)
    if not lead:
        print(f"FAIL no machine leads {mid}")
        return False
    if os.environ.get("JW_LANE") and any(h != host_of(os.environ["JW_LANE"]) for h, _, _ in ranks):
        print(f"FAIL {mid} has ranks on a machine this job does not hold: it holds {os.environ['JW_LANE']} alone")
        return False
    os.makedirs(outdir, exist_ok=True)
    template = os.path.join(os.path.abspath(outdir), "shader.tracetemplate")
    try:
        write_shader_template(template)
    except (OSError, ValueError, StopIteration, KeyError) as e:
        print(f"FAIL Xcode's Metal System Trace template could not be switched to the shader profiler: {e!r}")
        return False
    hosts = list(dict.fromkeys(h for h, _, _ in ranks))
    expect_build = os.environ.get("JW_EXPECT_BUILD") or ""
    host_builds = {}
    for host in hosts:
        clamped = gate_reach.gpu_clamped_error(call, host)
        if clamped:
            print(f"FAIL {tag}: {clamped}")
            return False
        b = build_of(host)
        b_app = (b or {}).get("app") or (short_build(b) if b else None)
        if expect_build and not gate_reach.build_matches_expected(REPO, b_app, expect_build):
            print(f"FAIL {tag}: {host} runs build {b_app or '?'}, expected {expect_build}")
            return False
        host_builds[host] = b_app or "?"
    place = {h: os.path.abspath(outdir) if h == MBP else remote_profile_dir() for h in hosts}
    need = seconds * PROFILE_SCRATCH_BYTES_PER_SECOND + PROFILE_MIN_FREE_BYTES
    for host in hosts:
        busy = xctrace_running(host)
        if busy is not False:
            print(f"FAIL {host}: " + ("another xctrace is running there, and two recordings at once share one GPU profiler"
                                      if busy else "whether xctrace is running there could not be read"))
            return False
    if not profile_clear_scratch(hosts): return False
    for host in hosts:
        room = profile_room(host, place[host] if host == MBP else ".")
        if room is None:
            print(f"FAIL {host}: the free space of its temp folder and of {place[host]} could not be read")
            return False
        if room < need:
            fit = max(0, (room - PROFILE_MIN_FREE_BYTES) // PROFILE_SCRATCH_BYTES_PER_SECOND)
            print(f"FAIL {host} has {room / 1024 ** 3:.1f} GiB free: {seconds} s of shader profiling writes up to "
                  f"{seconds * PROFILE_SCRATCH_BYTES_PER_SECOND / 1024 ** 3:.0f} GiB of scratch in its temp folder, and "
                  f"{PROFILE_MIN_FREE_BYTES // 1024 ** 3} GiB stays free for the trace; "
                  + (f"at most {fit} s fit" if fit > PROFILE_ATTACH_SECONDS else "no recording fits"))
            return False
        if host == MBP: continue
        r = on_host(host, f"mkdir -p {shlex.quote(place[host])}", 30)
        copied = subprocess.run(["scp", "-q", template, f"{ssh_name(host)}:{place[host]}/shader.tracetemplate"],
                                capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or copied.returncode != 0:
            print(f"FAIL {host}: the template did not reach it: {r.stderr or copied.stderr}")
            return False
    name = lambda h: f"{tag}-{host_tag(h)}"
    wait = seconds * PROFILE_RECORD_SAVE_FACTOR + PROFILE_RECORD_SLACK_SECONDS
    kept, empties, failed, dirty, threads, recorded = {}, {h: 0 for h in hosts}, set(), set(), {}, {}
    finished = False
    def record(host):
        recorded[host] = on_host(host, profile_record_command(place[host], f"{name(host)}.trace", seconds), wait)
    signal.signal(signal.SIGTERM, stop_on_term)
    try:
        for attempt in range(1, PROFILE_TRIES + 1):
            todo = [h for h in hosts if h not in kept]
            recorded.clear()
            threads = {h: threading.Thread(target=record, args=(h,)) for h in todo}
            dirty.update(todo)
            for t in threads.values(): t.start()
            attach_s = profile_wait_attach(todo, place, name, seconds)
            stamp = int(time.time() * 1000) % 1000000
            answers = [None] * requests
            def ask(i):
                answers[i] = call(lead, "/v1/chat/completions",
                                  {"model": mid, "messages": [{"role": "user", "content": f"Request {stamp}-{i}.\n" + text}],
                                   "max_tokens": out, "temperature": 0, "stream": False}, timeout=seconds + 600)
            askers = [threading.Thread(target=ask, args=(i,)) for i in range(requests)]
            started = time.time()
            for a in askers: a.start()
            for a in askers: a.join()
            took = time.time() - started
            s, d = next((a for a in answers if a[0] != 200), answers[0])
            print(f"{tag}: {requests} request{'s' if requests > 1 else ''} at once, HTTP {s} in {took:.1f} s on {lead}, "
                  f"recording {attempt} on {' '.join(todo)}", flush=True)
            for t in threads.values(): t.join()
            cut = {h for h in todo if recorded.get(h) and recorded[h].returncode == 124 and "timed out after" in (recorded[h].stderr or "")}
            saving = xctrace_still_running(sorted(cut), time.time()) if cut else set()
            ended = [h for h in todo if h not in saving]
            cleared = profile_clear_scratch(ended)
            if cleared: dirty.difference_update(ended)
            bad = []
            for host in todo:
                r = recorded.get(host)
                log = os.path.join(outdir, f"{name(host)}.xctrace.log")
                with open(log, "w") as f:
                    f.write(f"exit {r.returncode if r else 'none'}\n--- stdout\n{r.stdout if r else ''}\n--- stderr\n{r.stderr if r else ''}\n")
                if host in cut:
                    failed.add(host)
                    bad.append(f"{host}: the recording passed its {wait} s limit, and xctrace is "
                               + ("still running there; the job waits for it before it ends" if host in saving else
                                  f"no longer running there; the trace is kept as {name(host)}.failed.trace"))
                elif r is None or r.returncode != 0:
                    failed.add(host)
                    bad.append(f"{host}: the recording exited {r.returncode if r else 'without a result'}; xctrace's whole "
                               f"output is in {log}, and the trace is kept as {name(host)}.failed.trace")
            for line in bad: print(f"FAIL {line}")
            if s != 200:
                print(f"FAIL {tag}: the request answered HTTP {s}: {json.dumps(d)[:300]}")
                return False
            if took + attach_s >= seconds:
                print(f"FAIL {tag}: the request took {took:.1f} s, past the {seconds} s trace; run again with more SECONDS")
                return False
            if bad or not cleared: return False
            for host in todo:
                trace = f"{place[host]}/{name(host)}.trace"
                size = shader_sample_bytes(host, trace)
                if size is None or size > PROFILE_EMPTY_STORE_BYTES:
                    kept[host] = attempt
                    if size is None:
                        print(f"{tag} {host}: its shader samples could not be counted on disk; profile-export says whether it has them", flush=True)
                    continue
                empties[host] += 1
                print(f"{tag} {host}: recording {attempt} holds no shader samples; it is removed"
                      + (" and recorded again during another request" if attempt < PROFILE_TRIES else ""), flush=True)
                gone = on_host(host, f"rm -rf {shlex.quote(trace)} && [ ! -e {shlex.quote(trace)} ]", 60)
                if gone.returncode != 0:
                    print(f"FAIL {host}: its empty trace {trace} could not be removed, and xctrace will not record over it: {gone.stderr.strip()[-200:]}")
                    return False
            if len(kept) == len(hosts): break
        missing = [h for h in hosts if h not in kept]
        if missing:
            print(f"FAIL {tag}: the shader profiler recorded no samples on {' '.join(missing)} in {PROFILE_TRIES} recordings")
            return False
        with open(os.path.join(outdir, f"{tag}{PROFILE_RECORDING}"), "w") as f:
            json.dump({"tag": tag, "model": mid, "requests": requests,
                       "machines": {h: {"where": place[h], "pids": [p for x, p, _ in ranks if x == h],
                                        "build": host_builds.get(h, "?"),
                                        "recording": kept[h], "emptyBefore": empties[h]} for h in hosts}}, f)
        finished = True
        builds_said = ", ".join(f"{h}={host_builds.get(h, '?')}" for h in hosts)
        print(f"{tag}: recorded on {' '.join(hosts)} [{builds_said}]; export with jw.py profile-export once the model is stopped", flush=True)
        return True
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        until = time.time() + PROFILE_STOP_WAIT_SECONDS
        for t in threads.values(): t.join(max(0.0, until - time.time()))
        still = xctrace_still_running(sorted(dirty), until) if dirty else set()
        for host in sorted(still):
            print(f"{host}: xctrace is still running there {PROFILE_STOP_WAIT_SECONDS} s on; its trace and its scratch are "
                  f"left, and the next profile removes the scratch once it has ended", flush=True)
        if dirty - still: profile_clear_scratch(sorted(dirty - still))
        if not finished:
            for host in hosts:
                if host in still: continue
                trace = f"{shlex.quote(place[host])}/{shlex.quote(name(host))}"
                on_host(host, f"mv {trace}.trace {trace}.failed.trace" if host in failed else f"rm -rf {trace}.trace", 60)


def shader_totals(path, pids):
    columns, rows = trace_table(path)
    if "name" not in columns or "duration" not in columns: return None
    name, duration = columns.index("name"), columns.index("duration")
    process = columns.index("process") if "process" in columns else None
    wanted = {str(p) for p in pids}
    totals, counts = {}, {}
    for r in rows:
        if len(r) <= max(name, duration): continue
        if process is not None and r[process][1].split(" ")[0] not in wanted: continue
        try:
            ns = int(r[duration][0])
        except ValueError:
            continue
        kernel = r[name][1].rsplit(" (", 1)[0]
        totals[kernel] = totals.get(kernel, 0) + ns
        counts[kernel] = counts.get(kernel, 0) + 1
    return totals, counts


def cmd_profile_export(outdir):
    if not os.environ.get("JW_JOB"):
        print("FAIL profile-export runs only as a queue job (qadd.sh)")
        return False
    recordings = []
    for name in sorted(os.listdir(outdir)):
        if name.endswith(PROFILE_RECORDING):
            with open(os.path.join(outdir, name)) as f: recordings.append((name, json.load(f)))
    if not recordings:
        print(f"FAIL {outdir} holds no recordings")
        return False
    machines = {h for _, rec in recordings for h in rec["machines"]}
    still = [h for h in machines if state(h) not in ("off", "failed")]
    if still:
        print(f"FAIL {' '.join(still)} still serving: exporting beside a loaded model pushes a Mac into swap; stop it first")
        return False
    env = f"DEVELOPER_DIR={shlex.quote(XCODE_DEVELOPER)}"
    keep = os.environ.get("JW_KEEP_TRACE") == "1"
    complete, exported_all = True, True
    for name, rec in recordings:
        tag, exported = rec["tag"], True
        for host, info in rec["machines"].items():
            where, label = info["where"], host_tag(host)
            trace = f"{shlex.quote(where)}/{tag}-{label}.trace"
            for schema in PROFILE_TABLES:
                xml = f"{tag}-{label}.{schema}.xml"
                local = os.path.join(outdir, xml)
                if os.path.exists(local): os.remove(local)
                xpath = shlex.quote(f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]')
                r = on_host(host, f"{env} xcrun xctrace export --input {trace} --xpath {xpath} > {shlex.quote(where)}/{xml}", 900)
                copied = r.returncode == 0 and (host == MBP or subprocess.run(
                    ["scp", "-q", f"{ssh_name(host)}:{where}/{xml}", local], capture_output=True, timeout=600).returncode == 0)
                if not copied or not os.path.exists(local):
                    print(f"FAIL {tag} {label}: {schema} did not export; its trace is kept for another try")
                    exported = False
                elif schema != PROFILE_TABLES[0]:
                    table_line(f"{tag} {label}", schema, local)
            shader = os.path.join(outdir, f"{tag}-{label}.{PROFILE_TABLES[0]}.xml")
            found = shader_totals(shader, info["pids"]) if os.path.exists(shader) else None
            if not found or not found[0]:
                print(f"FAIL {tag} {label}: no shader rows for this run's engine (pids {' '.join(map(str, info['pids']))}); "
                      f"the whole table is in {shader}, and the trace and its recording are kept", flush=True)
                complete = exported = False
                continue
            totals, counts = found
            whole = sum(totals.values())
            print(f"{tag} {label}: {whole / 1e6:.1f} ms of shader time over {sum(counts.values())} intervals", flush=True)
            for kernel, ns in sorted(totals.items(), key=lambda kv: -kv[1])[:PROFILE_TOP_KERNELS]:
                print(f"{tag} {label}\t{ns / 1e6:.2f} ms\t{100 * ns / whole:.1f}%\t{counts[kernel]}\t{kernel}", flush=True)
        if exported:
            os.remove(os.path.join(outdir, name))
            if not keep:
                for host, info in rec["machines"].items():
                    on_host(host, f"rm -rf {shlex.quote(info['where'])}/{tag}-{host_tag(host)}.trace", 60)
        else:
            exported_all = False
    if exported_all and not keep:
        for where, host in {(info["where"], host) for _, rec in recordings for host, info in rec["machines"].items() if host != MBP}:
            on_host(host, f"rm -rf {shlex.quote(where)}", 60)
    return exported_all and complete


def job_tokens(command):
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    return list(lexer)


def this_repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def repo_common_dir(folder):
    r = subprocess.run(["git", "-C", folder, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def nearest_folder(path):
    folder = os.path.dirname(path)
    while folder and not os.path.isdir(folder):
        parent = os.path.dirname(folder)
        if parent == folder: return None
        folder = parent
    return folder or None


def in_this_repo(path):
    folder = nearest_folder(path)
    return bool(folder) and repo_common_dir(folder) == repo_common_dir(this_repo_root())


def tracked_at(folder, name):
    return subprocess.run(["git", "-C", folder, "ls-files", "--error-unmatch", name], capture_output=True).returncode == 0


def tracked_in_this_repo(path):
    folder, name = os.path.split(path)
    return in_this_repo(path) and os.path.isdir(folder) and tracked_at(folder, name)


def shared_script(path):
    return path in {os.path.expanduser(p) for p in JOB_SHARED_SCRIPTS}


def plain_word(word, known):
    word = word.replace("${HOME}", "~").replace("$HOME", "~")
    return re.sub(r"\$\{?([A-Za-z_]\w*)\}?", lambda m: known.get(m.group(1), m.group(0)), word)


def full_path(path, cwd):
    path = os.path.expanduser(path)
    if os.path.isabs(path): return path
    return os.path.join(cwd, path) if cwd else None


def repo_file(word, cwd):
    path = full_path(word, cwd)
    if path and os.path.isdir(os.path.dirname(path)): return tracked_in_this_repo(path) or shared_script(path)
    return not os.path.isabs(word) and tracked_at(this_repo_root(), word)


def script_problem(word, cwd, known):
    word = plain_word(word, known)
    if "$" in word:
        return f"{word} is a variable; name the file, so the line can be checked"
    if not repo_file(word, cwd):
        return f"{word} is not a file of this repository: a job runs the tools, not a script of its own"
    return None


def program_problem(word, cwd, known):
    word = plain_word(word, known)
    if "$" in word:
        return f"{word} is a variable; name the program, so the line can be checked"
    if repo_file(word, cwd): return None
    path = full_path(word, cwd)
    if path and in_this_repo(path) and os.path.splitext(path)[1] not in JOB_SCRIPT_EXTENSIONS: return None
    return f"{word} is not in this repository: a job runs the tools, not a program of its own"


def without_wrappers(words):
    words = list(words)
    while words:
        first = os.path.basename(words[0])
        if first in JOB_KEYWORDS or re.match(r"^[A-Za-z_]\w*=", words[0]):
            words.pop(0)
        elif first in JOB_WRAPPERS:
            words.pop(0)
            while words and (words[0].startswith("-") or re.match(r"^[0-9.]+[smhd]?$", words[0])
                             or re.match(r"^[A-Za-z_]\w*=", words[0])):
                words.pop(0)
        else:
            break
    return words


GATE_JOBS = {"long-path-gate.py": ("long-path", ("check", "refs"), "--refs", "~/.jucee/long-path-gate.json"),
             "speed-gate.py": ("speed", ("check",), "--file", "~/.jucee/speed-gate.json")}


def gate_reach_problem(script, args, cwd, known):
    script = plain_word(script, known)
    gate = GATE_JOBS.get(os.path.basename(script))
    if not gate: return None
    name, modes, store_option, store_default = gate
    words, opts, i = [], {}, 0
    while i < len(args):
        word = plain_word(args[i], known)
        if word.startswith("--"):
            opts[word] = plain_word(args[i + 1], known) if i + 1 < len(args) else ""
            i += 2
        else:
            words.append(word)
            i += 1
    leader = opts.get("--leader")
    if leader:
        try:
            socket.getaddrinfo(leader, None)
        except (socket.gaierror, UnicodeError):
            return (f"--leader {leader} does not resolve to a machine; give its address "
                    f"(python3 clients/jw.py host {leader} prints it)")
    if os.path.basename(script) == "speed-gate.py" and words and words[0] == "approve":
        return "speed-gate.py approve runs only interactively by a person at a terminal, never in a queue job"
    if not words or words[0] not in modes: return None
    path = full_path(script, cwd)
    checkout = os.path.dirname(os.path.dirname(path)) if path else cwd
    s, sup = call(MBP, "/supervisor", timeout=5, tries=1)
    installed = ((sup.get("build") or {}).get("app") if isinstance(sup, dict) else None) or ""
    change = gate_reach.change_of(checkout, installed if installed and not installed.endswith("+") else None) if checkout else None
    if not change: return None
    files, what = change
    try:
        with open(os.path.expanduser(opts.get(store_option) or store_default)) as f: stored = json.load(f)
    except (OSError, ValueError):
        stored = {}
    models = [m.partition(":")[0] for m in words[1:]] or sorted(stored)
    if words[0] == "refs": models = [m for m in models if m in stored]
    s, d = call(MBP, "/models", timeout=5, tries=1)
    archs = {m.get("id"): (m.get("gguf") or {}).get("arch") for m in d.get("models", [])} if isinstance(d, dict) else {}
    unreached = [m for m in models if gate_reach.family_of(archs.get(m)) and not gate_reach.reached(files, archs[m], name)]
    if not unreached: return None
    wanted = [m for m in models if m not in unreached]
    return (f"{', '.join(unreached)}: {what} ({len(files)} file(s)) reaches nothing "
            f"{', '.join(sorted({gate_reach.family_of(archs[m]) for m in unreached}))} runs; a gate runs the models "
            f"a change reaches, so name " + (', '.join(wanted) if wanted else "none of them: this change needs no gate"))



def command_problem(words, cwd, known):
    named = plain_word(words[0], known)
    if "$" in named or any(c.isspace() for c in named):
        return f"{words[0]} is a variable; name the program, so the line can be checked"
    words = [named] + words[1:]
    program = os.path.basename(named)
    if words[0] == "function" or program in JOB_SHELL_SCRIPTING:
        return f"{words[0]} is shell scripting in a job line; {JOB_SHELL_SCRIPTING.get(program, 'write a command')}"
    if program in JOB_REPLACED_PROGRAMS:
        return f"{program} in a job line; {JOB_REPLACED_PROGRAMS[program]}"
    if program == "grep" and any("done.log" in w for w in words):
        return "a check of done.log in a job line; use qadd.sh --needs NAME"
    if program in JOB_INTERPRETERS or program in (".", "source"):
        rest, script = words[1:], None
        while rest:
            word = rest.pop(0)
            if word in ("-c", "-e", "-", "-m"):
                return f"inline {program} in a job line; add what it does to the tools"
            if word in JOB_INTERPRETER_FLAGS_WITH_VALUE:
                if rest: rest.pop(0)
            elif not word.startswith("-"):
                script = word
                break
        if not script: return f"{program} with no script reads a script from nowhere"
        return script_problem(script, cwd, known) or gate_reach_problem(script, rest, cwd, known)
    if "/" in words[0]:
        prob = program_problem(words[0], cwd, known) or gate_reach_problem(words[0], words[1:], cwd, known)
        if prob:
            return prob
        if os.path.basename(words[0]) == "install-dmg.sh":
            inst_path = full_path(words[0], cwd)
            checkout = os.path.dirname(os.path.dirname(os.path.dirname(inst_path))) if inst_path else cwd
            sib_err = sibling_disjoint_family_problem(checkout)
            if sib_err:
                return sib_err
        return None
    return None


def is_job_separator(token):
    return set(token) <= JOB_PUNCTUATION and token not in JOB_REDIRECTIONS and bool(set(token) & JOB_SEPARATOR_MARKS)


def has_live_backtick(command):
    quoted = False
    for c in command:
        if c == "'":
            quoted = not quoted
        elif c == "`" and not quoted:
            return True
    return False


def host_subshell(tokens, idx, cwd, known):
    if idx + 1 >= len(tokens) or tokens[idx] != "$" or tokens[idx + 1] != "(":
        return None
    j = idx + 2
    while j < len(tokens) and tokens[j] != ")":
        if tokens[j] == "(":
            return None
        j += 1
    if j >= len(tokens):
        return None
    inner = tokens[idx + 2:j]
    if len(inner) != 4:
        return None
    prog = os.path.basename(plain_word(inner[0], known))
    script = os.path.basename(plain_word(inner[1], known))
    if prog not in ("python3", "python") or script != "jw.py" or inner[2] != "host":
        return None
    if command_problem(inner, cwd, known) is not None:
        return None
    return j + 1, host_of(plain_word(inner[3], known))


def job_problem(command):
    if has_live_backtick(command):
        return "backticks in a job line; a job runs named commands"
    try:
        tokens = job_tokens(command)
    except ValueError as e:
        return f"it does not parse: {e}"
    if any(t.startswith("<<") for t in tokens):
        return "a heredoc in a job line; put data in a file, and what it does in the tools"
    for i, token in enumerate(tokens[:-1]):
        if tokens[i + 1].startswith("()") or tokens[i + 1:i + 3] == ["(", ")"]:
            return f"{token}() defines a shell function in a job line; the tools do this (jw.py arms, wait-build, profile)"
    state = {"cwd": None, "saw_long_path": False, "released_after_long_path": False}
    known = {}
    def finish(words):
        while words and re.match(r"^[A-Za-z_]\w*=", words[0]):
            name, value = words.pop(0).split("=", 1)
            if "$(" not in value: known[name] = plain_word(value, known)
        words = without_wrappers(words)
        if not words: return None
        if words[0] == "cd" and len(words) > 1:
            target = plain_word(words[1], known)
            state["cwd"] = None if "$" in target else full_path(target, state["cwd"])
            return None
        prob = command_problem(words, state["cwd"], known)
        if prob:
            return prob
        flat = [os.path.basename(plain_word(w, known)) for w in words]
        raw_words = [plain_word(w, known) for w in words]
        if "long-path-gate.py" in flat:
            state["saw_long_path"] = True
            state["released_after_long_path"] = False
        elif state["saw_long_path"] and "jw.py" in flat and "release" in raw_words:
            state["released_after_long_path"] = True
        elif state["saw_long_path"] and "speed-gate.py" in flat and not state["released_after_long_path"]:
            return ("long-path-gate.py followed by speed-gate.py without 'python3 clients/jw.py release mbp' "
                    "holds the second Mac idle during single-Mac speed-gate; insert 'python3 clients/jw.py release mbp' between them")
        return None
    words = []
    all_tokens = tokens + [";"]
    idx = 0
    while idx < len(all_tokens):
        resolved = host_subshell(all_tokens, idx, state["cwd"], known)
        if resolved is not None:
            idx, host_val = resolved
            words.append(host_val)
            continue
        token = all_tokens[idx]
        idx += 1
        opens = "$(" in token
        if is_job_separator(token) or opens:
            before, _, inner = token.partition("$(") if opens else ("", "", "")
            problem = finish(words + ([before] if before else []))
            if problem: return problem
            words = [inner] if inner else []
        else:
            words.append(token)
    return None


def cmd_machine_state(host):
    s, d = call(host_of(host), "/instance", timeout=5, tries=1)
    if s != 200 or not isinstance(d, dict) or not d.get("state"):
        print("unreachable")
    elif d.get("state") in ("off", "failed"):
        print(d["state"])
    else:
        print(f"{d.get('state')} {d.get('modelId') or ''} ({d.get('answersInFlight') or 0} answering)")


def cmd_job_check(command):
    problem = job_problem(command)
    if problem:
        print(f"FAIL job line: {problem}")
        return False
    return True


def cmd_stop():
    lane = os.environ.get("JW_LANE")
    if lane:
        return cmd_stop_host(lane)
    pair = (studio(), MBP)
    for host in pair:
        refuse_answering(host)
    for host in pair:
        s, d = call(host, "/instance", {"by": "jw"}, "DELETE")
        print(f"stop {host}: HTTP {s}")
    for host in pair:
        st = wait_state(host, ("off", "failed"), 300)
        print(f"  {host}: {st}")


def cmd_stop_host(host):
    host = host_of(host)
    refuse_answering(host)
    s, d = call(host, "/instance", {"by": "jw"}, "DELETE")
    print(f"stop {host}: HTTP {s}")
    st = wait_state(host, ("off", "failed"), 300)
    print(f"  {host}: {st}")
    return st


def cmd_release(lane):
    run = os.environ.get("JW_JOB", "").split("/")[0]
    lanes = ("studio", "studio2", "mbp")
    others = [m for m in lanes if m != lane and lane_held(m, run)] if run and lane in lanes else []
    if not run or lane not in lanes or os.environ.get("JW_LANE") or not (lane_held(lane, run) and others):
        print("FAIL release runs inside a multi-Mac queue job and names mbp, studio or studio2")
        return False
    with open(os.path.join(QUEUE, "running", lane)) as f: name = f.read().strip()
    if cmd_stop_host(lane) not in ("off", "failed"):
        print(f"FAIL {lane} did not stop, so it is not handed back")
        return False
    if not cmd_settings_restore(run, lane):
        print(f"FAIL the job's settings on {lane} were not all put back, so it is not handed back")
        return False
    if lane == "mbp":
        prune_worker_slices(MBP)
    elif lane == "studio2":
        prune_worker_slices(studio2(), studio())
    with open(os.path.join(QUEUE, "running", f".release-{lane}"), "w") as f: f.write(run + "\n")
    deadline = time.time() + 30
    while lane_held(lane, run) and time.time() < deadline:
        time.sleep(1)
    if lane_held(lane, run):
        print(f"FAIL the dispatcher did not take {lane} back within 30 s")
        return False
    kept = " and ".join(others)
    print(f"released {lane}: {name} goes on with {kept} alone", flush=True)
    return True


def logs_lines(host, pattern, tail=400):
    s, d = call(host, "/logs")
    text = (d or {}).get("text", "") if isinstance(d, dict) else ""
    alts = [a for a in pattern.replace("\\|", "|").split("|")] if pattern else [""]
    lines = [l for l in text.split("\n") if any(a in l for a in alts)]
    return lines[-tail:]


def last_launch(host):
    s, d = call(host, "/instance", timeout=10, tries=3)
    launch = d.get("lastLaunch") if s == 200 and isinstance(d, dict) else None
    return launch if isinstance(launch, list) and launch else None

def log_end(host):
    s, d = call(host, "/logs", timeout=60)
    if not isinstance(d, dict) or not isinstance(d.get("bytes"), int): return None
    gen = d.get("gen")
    return (gen if isinstance(gen, str) and gen else None), d["bytes"]


def log_mark(host):
    end = log_end(host)
    if end is None: return None
    gen, size = end
    return f"{gen}:{size}" if gen else str(size)


def log_since(host, mark):
    gen, sep, offset = str(mark).rpartition(":")
    if not offset.isdigit() or (sep and not gen.isdigit()):
        return None, f"{mark!r} is not a mark log-mark printed (GEN:BYTES, or BYTES from a supervisor without generations)"
    offset = int(offset)
    end = log_end(host)
    if end is None:
        return None, f"{host} did not answer /logs"
    end_gen, end_size = end
    if not sep:
        if offset > end_size:
            return None, (f"{host}'s log is {end_size} bytes, shorter than the mark {offset}: it was rotated since the "
                          f"mark, and its lines from the mark are not in it")
        gen = end_gen
    elif end_gen is None:
        return None, f"{host}'s /logs names no log generation, so the mark {mark} cannot be followed"
    parts = []
    while gen != end_gen or offset < end_size:
        where = f"/logs?from={offset}" + (f"&gen={gen}" if gen else "")
        s, p = call(host, where, timeout=120)
        if not isinstance(p, dict) or not isinstance(p.get("next"), int):
            return None, f"{host} did not answer {where}"
        if p.get("lost"):
            return None, f"{host}'s log was rotated twice since the mark {mark}: its lines from the mark are gone"
        next_gen = p.get("nextGen") or gen
        if next_gen == gen and p["next"] <= offset:
            break
        parts.append(p.get("text", ""))
        gen, offset = next_gen, p["next"]
    return "".join(parts), None


def cmd_log_mark(host):
    n = log_mark(host_of(host))
    if n is None: return False
    print(n)


def cmd_log_since(host, mark=""):
    host = host_of(host)
    if mark:
        text, problem = log_since(host, mark)
        if problem:
            print(f"FAIL {problem}")
            return False
    else:
        s, d = call(host, "/logs?all=1", timeout=120)
        text = d.get("text") if isinstance(d, dict) else None
    if text is None: return False
    sys.stdout.write(text)


def cmd_rate(host, mid, promptfile, n="2"):
    host = host_of(host)
    prompt0 = open(promptfile).read()
    for i in range(int(n)):
        prompt = f"Request {int(time.time()*1000) % 1000000}, pass {i+1}.\n" + prompt0
        t0 = time.time()
        s, d = call(host, "/v1/chat/completions", {"model": mid, "messages": [{"role": "user", "content": prompt}],
                                                    "max_tokens": 1, "thinking": False, "stream": False}, timeout=1800)
        dt = time.time() - t0
        usage = (d or {}).get("usage", {}) if isinstance(d, dict) else {}
        print(f"request {i+1}: HTTP {s} in {dt:.1f}s, prompt_tokens={usage.get('prompt_tokens')}", flush=True)
        if s != 200: print("  ", json.dumps(d)[:300])
        time.sleep(2)
        chunk = [l for l in logs_lines(host, "chunk=") if "prefill" in l][-1:]
        for l in chunk: print("  leader:", l.strip()[-160:])
    for h in (studio(), MBP):
        for l in logs_lines(h, "TP prefill chunk")[-3:]: print(f"  {h}:", l.strip()[-150:])


def fixture_path(path):
    return path if path.startswith("/") else os.path.join(DS4, path)


def cmd_score(host, mid, fixture):
    host = host_of(host)
    root = fixture if os.path.isdir(fixture) else os.path.join(DS4, "gguf-tools/quality-testing/data", fixture)
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(root, "manifest.tsv")) if l.strip() and not l.startswith("#")]
    tot_nll = 0.0; tot_tok = 0; means = []
    for r in rows:
        cid, pf, cf = r[0], fixture_path(r[1]), fixture_path(r[2])
        prompt, cont = open(pf).read(), open(cf).read()
        t0 = time.time()
        s, d = call(host, "/v1/chat/completions", {"model": mid, "messages": [{"role": "user", "content": prompt}],
                                                    "thinking": False, "score_continuation": cont}, timeout=1800)
        sc = (d or {}).get("score") if isinstance(d, dict) else None
        if not sc: print(f"{cid}: HTTP {s} {json.dumps(d)[:200]}", flush=True); continue
        tot_nll += sc["nll"]; tot_tok += sc["tokens"]; means.append(sc["mean_nll"])
        print(f"{cid}: mean_nll={sc['mean_nll']:.5f} tokens={sc['tokens']} ({time.time()-t0:.1f}s)", flush=True)
    if tot_tok:
        print(f"SCORE {fixture}: {tot_nll/tot_tok:.5f} nats/token over {tot_tok} tokens, {len(means)} cases (mean of means {sum(means)/len(means):.5f})")


def cmd_logs(host, pattern=""):
    host = host_of(host)
    for l in logs_lines(host, pattern, 60): print(l.strip()[-200:])


def bench_body(mid, prompt, out):
    return {"model": mid, "messages": [{"role": "user", "content": prompt}], "max_tokens": out, "temperature": 0,
            "stream": False, "thinking": False, "prompt_cache": False}


_CORPUS = []
_PER_CHAR = {}


def corpus():
    if not _CORPUS:
        _CORPUS.append(open(CORPUS, encoding="utf-8", errors="replace").read())
    return _CORPUS[0]


def tokens_per_char(host, mid):
    if (host, mid) not in _PER_CHAR:
        text, counts = corpus(), []
        for chars in (1000, 5000):
            start = len(text) // 3
            prompt = (f"Benchmark warm-up {chars}. Read this passage.\n\n{text[start:start + chars]}"
                      "\n\nContinue the passage from where it stops.")
            s, d = call(host, "/v1/chat/completions", bench_body(mid, prompt, 8), timeout=600)
            n = (d.get("usage") or {}).get("prompt_tokens") if isinstance(d, dict) else None
            if s != 200 or not n:
                raise SystemExit(f"{host}: the warm-up request to {mid} answered HTTP {s} with no prompt count")
            counts.append(n)
        per_char = (counts[1] - counts[0]) / 4000 if counts[1] > counts[0] else 0.25
        _PER_CHAR[(host, mid)] = (per_char, max(0.0, counts[0] - per_char * 1000))
    return _PER_CHAR[(host, mid)]


def corpus_prompt(host, mid, tokens, opening):
    per_char, overhead = tokens_per_char(host, mid)
    text = corpus()
    chars = max(64, int((tokens - overhead) / per_char))
    at = (tokens * 7919 + 104729) % len(text)
    passage = (text[at:] + text * (1 + chars // len(text)))[:chars]
    return f"{opening} Read this passage.\n\n{passage}\n\nContinue the passage from where it stops."


def cmd_prompt(host, mid, tokens, out):
    host = host_of(host)
    text = corpus_prompt(host, mid, int(tokens), f"Prompt of {tokens} tokens.")
    with open(out, "w") as f:
        f.write(text)
    per_char, overhead = tokens_per_char(host, mid)
    print(f"{out}: about {tokens} tokens of {mid}, {len(text)} characters at {per_char:.4f} tokens a character")


MUSE_BOUNDARY, MUSE_OUTPUT = 2048, 32
MUSE_DRAFT_DEPTH = 4
MUSE_CUTS = (("0:59", "60:output"), ("0:59", "60:60", "61:output"))
MUSE_CAPTURE_LAYERS = (3, 19, 31, 47, 59)
MUSE_LAYERS = {str(layer) for layer in MUSE_CAPTURE_LAYERS}
MUSE_ZERO_ID = "0" * 16
MUSE_FINISH = ("stop", "length")
MUSE_RECEIPT_MAX = 2 << 20
MUSE_BAD_PROOF = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError)
MUSE_CLAIM_SECONDS = 30


class MuseRestoreError(ValueError):
    pass


def muse_need(condition, problem):
    if not condition:
        raise MuseRestoreError(problem)


def muse_hex(value, digits=16):
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{digits}}}", value) is not None


def muse_int(value, least=0):
    return type(value) is int and value >= least


def muse_build(bundle):
    resources = os.path.join(os.path.expanduser(bundle), "Contents", "Resources")
    result = {}
    server_bin = "jucee-engine" if os.path.exists(os.path.join(resources, "jucee-engine")) else "ds4-server"
    for role, name in (("supervisor", "supervisor/jucee-supervisor"), ("server", server_bin), ("worker", "ds4")):
        digest = hashlib.sha256()
        with open(os.path.join(resources, name), "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        result[role + "Sha256"] = digest.hexdigest()
    return result


def muse_fixture(tokenize):
    def exact(question, word):
        def candidate(n):
            return [{"role": "user", "content": question}, {"role": "assistant", "content": (word * n).strip()}]
        lo, hi = 1, MUSE_BOUNDARY * 2
        while lo <= hi:
            n = (lo + hi) // 2
            messages = candidate(n)
            size = tokenize(messages)
            if size == MUSE_BOUNDARY:
                return messages
            if size < MUSE_BOUNDARY:
                lo = n + 1
            else:
                hi = n - 1
        raise MuseRestoreError("the Muse tokenizer could not make an exact 2048-token checkpoint")

    b = exact("Make a list of river words.", " river")
    a = exact("Name a common metal repeatedly.", " copper")
    suffix = b + [{"role": "user", "content":
                   "Write the integers 1 through 100, in order, on a single comma-separated line. Output only the list."}]
    length = tokenize(suffix)
    muse_need(MUSE_BOUNDARY < length < 4096 - MUSE_OUTPUT, "B+suffix did not extend the eligible checkpoint")
    return b, a, suffix, length


def muse_queue_owned():
    job = os.environ.get("JW_JOB", "").split("/")[0]
    muse_need(job and not os.environ.get("JW_LANE") and all(lane_held(lane, job) for lane in ("studio", "mbp")),
              "muse-restore runs only inside the both-Mac queue job holding both lanes")


def muse_desk_guard():
    home = pwd.getpwuid(os.getuid()).pw_dir
    guard = os.path.join(home, "jucee-work", "scripts", "phase-guard.sh")
    muse_need(os.environ.get("JUCEE_PHASE_GUARD") == guard, "muse-restore needs the desk forwarder's fixed phase guard")
    return guard


class MuseRestore:
    def __init__(self, mid, nodes, build, app_token):
        self.mid, self.nodes, self.build = mid, nodes, build
        self.lead = next(iter(nodes))
        self.app_token = app_token
        self.check = uuid.uuid4().hex
        self.path = "/restore-check/" + self.check
        self.owned = {}
        self.touched = set()
        self.attempted_phases = set()
        self.thermal_samples = []

    def call(self, host, path, body=None, method=None, timeout=30, request=None):
        headers = {}
        if host == MBP:
            headers["X-Jucee-App"] = self.app_token
        if request:
            headers["X-Request-Id"] = request
        return call(host, path, body, method, timeout=timeout, tries=1, headers=headers, cluster_auth=host != MBP)

    def read(self, host, path, body=None, timeout=30, request=None):
        status, data = self.call(host, path, body, timeout=timeout, request=request)
        return self.reply(host, path, status, data)

    @staticmethod
    def reply(host, path, status, data):
        if status != 200 or not isinstance(data, dict):
            raise MuseRestoreError(f"{host} {path}: HTTP {status}, {str(data)[:300]}")
        return data

    def status(self, host, timeout=30):
        status, data = self.call(host, self.path, timeout=timeout)
        return self.checked_status(host, status, data)

    def checked_status(self, host, status, data):
        data = self.reply(host, self.path, status, data)
        muse_need(data.get("nodeId") == self.nodes[host] and data.get("build") == self.build,
                  f"{host}: wrong node or installed supervisor/server/worker build")
        return data

    def owns_plan(self, host, state, body):
        role = "coordinator" if host == self.lead else "worker"
        return (state.get("restoreCheck") == self.check and state.get("runId") == body["launchId"] and
                state.get("role") == role and muse_int(state.get("stages")) and
                all(state.get(k) == body[k] for k in ("phase", "modelId", "coordinatorId", "workerId", "stages")))

    @staticmethod
    def failure_details(state):
        ranks = state.get("localRanks")
        if not isinstance(ranks, list):
            return ""
        details = []
        for rank in ranks[:3]:
            failure = rank.get("failure") if isinstance(rank, dict) else None
            if not isinstance(failure, dict):
                continue
            fields = {k: failure[k][:160] for k in ("code", "message") if isinstance(failure.get(k), str)}
            fields.update((k, failure[k]) for k in ("exitCode", "signal")
                          if k in failure and (failure[k] is None or muse_int(failure[k])))
            if fields:
                layers = rank.get("layers")
                details.append({"stage": layers[:24] if isinstance(layers, str) else "unknown", **fields})
        return ": " + json.dumps(details, ensure_ascii=True) if details else ""

    def owned_ranks(self, host, state, launch, spans, reaped, error):
        local = state.get("localRanks")
        draining = state.get("drainingStatus", False)
        if draining is not False:
            error = f"{host}: invalid owned rank status while draining"
        muse_need(state["state"] in ("starting", "ready") and isinstance(local, list) and
                  0 < len(local) <= len(spans) and
                  all(isinstance(r, dict) and r.get("runId") == launch and r.get("role") == state["role"] and
                      r.get("layers") == spans[i] and r.get("state") in ("starting", "ready") and
                      muse_int(r.get("processId")) for i, r in enumerate(local)), error)
        muse_need(muse_int(state.get("processId")) and state["processId"] == local[0]["processId"],
                  f"{error}: primary PID does not match rank {spans[0]}")
        live_pids, dead = set(), set()
        for r in local:
            pid, span = r["processId"], r["layers"]
            if pid == 0:
                muse_need(draining is True and state["state"] == r["state"] == "starting",
                          f"{error}: rank {span} has PID 0 outside a valid drain")
                dead.add(span)
            else:
                muse_need(pid not in live_pids, f"{error}: duplicate PID {pid} for rank {span}")
                live_pids.add(pid)
        for span in spans:
            muse_need(span not in reaped or span in dead, f"{host}: reaped rank {span} stopped draining in {launch}")
        muse_need(draining is bool(dead), f"{error}: no matching reaped rank in {launch}")
        reaped.update(dead)
        return [] if dead else local

    def wait_coordinator_claim(self, body, reaped, expected_pid=None):
        host = self.lead
        deadline = time.monotonic() + MUSE_CLAIM_SECONDS
        while True:
            remaining = deadline - time.monotonic()
            muse_need(remaining > 0, f"{host}: no authenticated coordinator claim for {body['launchId']}")
            status, data = self.call(host, self.path, timeout=min(remaining, 5))
            if status not in (0, 502, 503, 504):
                state = self.checked_status(host, status, data)
                if not (state.get("state") == "off" and state.get("runId") == "" and
                        state.get("restoreCheck") == "" and state.get("localRanks") == []):
                    muse_need(self.owns_plan(host, state, body),
                              f"{host}: coordinator claim belongs to a different launch, role, or planned pair")
                    if state["state"] == "failed":
                        raise MuseRestoreError(f"{host}: coordinator launch failed{self.failure_details(state)}")
                    local = self.owned_ranks(host, state, body["launchId"], ("0:59",), reaped,
                                             f"{host}: coordinator claim has no exact owned primary PID")
                    if local:
                        pid = local[0]["processId"]
                        muse_need(expected_pid is None or pid == expected_pid, f"{host}: owned coordinator PID changed")
                        self.thermal(host, state)
                        return pid
            time.sleep(min(max(0, deadline - time.monotonic()), 1))

    def thermal(self, host, state):
        thermal = state.get("thermalState")
        if isinstance(thermal, str) and thermal in ("nominal", "fair", "serious", "critical"):
            self.thermal_samples.append((self.nodes[host], thermal))
        muse_need(thermal == "nominal", f"{host}: thermal state is not known to be nominal")

    def check_thermal(self, hosts=None):
        for host in self.nodes if hosts is None else hosts:
            self.thermal(host, self.status(host))

    def body(self, cut, phase, launch):
        return {"modelId": self.mid, "build": self.build, "coordinatorId": self.nodes[self.lead],
                "workerId": self.nodes[MBP], "stages": len(cut), "phase": phase, "launchId": launch}

    def prepare(self, body):
        muse_queue_owned()
        for host in self.nodes:
            state = self.status(host)
            self.thermal(host, state)
            muse_need(state.get("idle") is True and state.get("state") == "off" and state.get("localRanks") == [],
                      f"{host}: active work; no restore check launched")
            muse_need(muse_int(state.get("diskFreeBytes"), 1), f"{host}: cannot identify scratch volume capacity")
        for host, node in self.nodes.items():
            response = self.read(host, self.path + "/prepare", dict(body, nodeId=node), timeout=120)
            muse_need(response.get("nodeId") == node and response.get("admitted") is True and
                      response.get("runId") == body["launchId"],
                      f"{host}: the exact local stages were not admitted for launch {body['launchId']}")

    def start(self, body, cut):
        launch = body["launchId"]
        self.prepare(body)
        replies = {}
        expected = {self.lead: cut[:1], MBP: cut[1:]}
        reaped = {host: set() for host in self.nodes}
        coordinator_pid = None
        for host, node in self.nodes.items():
            if host == self.lead:
                self.check_thermal()
            else:
                self.check_thermal((host,))
                self.wait_coordinator_claim(body, reaped[self.lead], expected_pid=coordinator_pid)
            muse_queue_owned()
            muse_need(_run_phase_guard(muse_desk_guard()),
                      f"phase guard refused the {body['phase']} launch on {host}; use the desk forwarder")
            self.owned.setdefault(launch, set()).add(host)
            self.touched.add(host)
            self.attempted_phases.add(body["phase"])
            status, data = self.call(host, self.path, dict(body, nodeId=node), timeout=120)
            if status not in (0, 202):
                try:
                    state = self.status(host, timeout=5)
                except MUSE_BAD_PROOF:
                    state = {}
                detail = self.failure_details(state) if self.owns_plan(host, state, body) else ""
                raise MuseRestoreError(f"{host}: launch refused: HTTP {status}, {str(data)[:300]}{detail}")
            replies[host] = status
            if host == self.lead:
                coordinator_pid = self.wait_coordinator_claim(body, reaped[self.lead])
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline:
            ranks = {}
            for host in self.nodes:
                state = self.status(host)
                if state["state"] == "off":
                    continue
                muse_need(self.owns_plan(host, state, body), f"{host}: another launch occupies the machine")
                muse_need(state["state"] in ("starting", "ready"),
                          f"{host}: launch {state['state']}{self.failure_details(state)}")
                local = self.owned_ranks(host, state, launch, expected[host], reaped[host],
                                         f"{host}: exact owned rank PIDs/layers were not observed")
                if not local:
                    continue
                muse_need(host != self.lead or local[0]["processId"] == coordinator_pid,
                          f"{host}: owned coordinator PID changed")
                self.thermal(host, state)
                if state["state"] == "ready":
                    ranks.update((r["layers"], (host, r["processId"])) for r in local if r["state"] == "ready")
            if len(ranks) == len(cut):
                identified = ", ".join(f"{span}={self.nodes[host]}:{pid}" for span, (host, pid) in ranks.items())
                print(f"  {body['phase']} {launch}: {identified}", flush=True)
                return ranks
            time.sleep(2)
        raise MuseRestoreError(f"launch {launch} did not become ready (POST statuses {replies})")

    def fence(self, launch, seconds=120):
        pending = self.owned[launch]
        deadline = time.monotonic() + seconds
        while pending:
            for host in tuple(pending):
                owner = {"nodeId": self.nodes[host], "launchId": launch}
                status, data = self.call(host, self.path, owner, "DELETE", timeout=10)
                if (status == 200 and isinstance(data, dict) and data.get("nodeId") == self.nodes[host] and
                    data.get("fenced") is True and isinstance(data.get("runId"), str) and data["runId"] != launch and
                    isinstance(data.get("localRanks"), list) and
                    all(isinstance(r, dict) and isinstance(r.get("runId"), str) and
                        r["runId"] != launch for r in data["localRanks"])):
                    pending.remove(host)
            if pending and time.monotonic() >= deadline:
                raise MuseRestoreError(f"could not confirm {launch} stopped on {', '.join(sorted(pending))}")
            if pending:
                time.sleep(2)
        del self.owned[launch]

    def cleanup(self, purge=True):
        problems = []
        for launch in tuple(self.owned):
            try:
                self.fence(launch)
            except MuseRestoreError as e:
                problems.append(str(e))
        if self.owned:
            raise MuseRestoreError("; ".join(problems) + f"; retained scratch for {self.check}")
        if purge:
            for host in self.touched:
                owner = {"nodeId": self.nodes[host]}
                status, data = self.call(host, self.path + "/files", owner, "DELETE")
                if status == 0:
                    status, data = self.call(host, self.path + "/files", owner, "DELETE")
                if status != 200 or not isinstance(data, dict) or data.get("purged") is not True:
                    problems.append(f"{host}: could not remove scratch for {self.check} (HTTP {status})")
        if problems:
            raise MuseRestoreError("; ".join(problems))

    def chat(self, launch, name, mode, messages, size, output, cache=True):
        self.check_thermal()
        body = {"model": self.mid, "messages": messages, "max_tokens": output, "thinking": False,
                "temperature": mode[0], "seed": mode[1], "top_p": 1, "min_p": 0, "top_k": 0,
                "stream": False, "prompt_cache": cache}
        request = launch + "-" + name
        path = f"{self.path}/chat?launchId={launch}"
        muse_queue_owned()
        reply = self.read(self.lead, path, body, timeout=900, request=request)
        self.check_thermal()
        usage, choices = reply["usage"], reply["choices"]
        muse_need(isinstance(choices, list) and len(choices) == 1 and
                  muse_int(usage["prompt_tokens"]) and usage["prompt_tokens"] == size and
                  muse_int(usage["completion_tokens"]) and usage["completion_tokens"] <= output and
                  muse_int(usage["total_tokens"]) and usage["total_tokens"] == size + usage["completion_tokens"],
                  f"{name}: completion usage did not match the tokenized fixture")
        choice = choices[0]
        msg, finish = choice["message"], choice["finish_reason"]
        reasoning = msg.get("reasoning_content")
        muse_need(muse_int(choice["index"]) and choice["index"] == 0 and msg["role"] == "assistant" and
                  isinstance(msg["content"], str) and
                  finish in MUSE_FINISH and (reasoning is None or isinstance(reasoning, str)) and
                  not msg.get("tool_calls"), f"{name}: malformed completion fields")
        return request, (msg["content"], reasoning or "", finish, usage["completion_tokens"])

    def tokenize(self, launch, messages):
        path = f"{self.path}/tokenize?launchId={launch}"
        body = {"model": self.mid, "messages": messages, "max_tokens": 0, "thinking": False}
        muse_queue_owned()
        count = self.read(self.lead, path, body, request=launch + "-tokenize").get("n_prompt_tokens")
        muse_need(muse_int(count, 1), "invalid /v1/tokenize count")
        return count

    def trace_url(self, launch, pid):
        return f"{self.path}/trace/{pid}?launchId={launch}"

    def wait_seal(self, launch, ranks):
        host, pid = ranks["0:59"]
        deadline = time.monotonic() + 15
        while True:
            state = self.status(host)
            muse_need(state.get("restoreCheck") == self.check and state.get("runId") == launch and
                      muse_int(state.get("processId"), 1) and state["processId"] == pid,
                      f"PID {pid}: owned coordinator disappeared before sealing")
            if state.get("sealed") is True:
                return
            muse_need(time.monotonic() < deadline, f"PID {pid}: no terminal trace seal after final response")
            time.sleep(0.25)

    def traces(self, launch, ranks):
        return {layers: muse_trace(self.read(host, self.trace_url(launch, pid))["trace"],
                                   launch, pid, layers == "0:59")
                for layers, (host, pid) in ranks.items()}


def muse_trace(raw, launch, pid, coordinator):
    def unique(pairs):
        row = dict(pairs)
        muse_need(len(row) == len(pairs), "duplicate field in restore trace")
        return row

    muse_need(isinstance(raw, str) and raw.endswith("\n") and len(raw) <= 64 << 20,
              f"PID {pid}: empty, truncated, or oversized trace")
    known = ({"begin", "captureLayout", "store", "cache", "rank", "localShard", "workerAck", "capture",
              "proposal", "verify", "verifyWire", "discard", "rewind", "end"} if coordinator else
             {"workerRegister", "workerShard", "workerVerified"})
    lines = raw[:-1].split("\n")
    muse_need(len(lines) <= 16384, f"PID {pid}: trace overflow")
    rows = []
    for seq, line in enumerate(lines, 1):
        muse_need(len(line.encode()) <= 4096, f"PID {pid}: oversized line {seq}")
        row = json.loads(line, object_pairs_hook=unique)
        muse_need(isinstance(row, dict) and row.get("run_id") == launch and
                  muse_int(row.get("pid"), 1) and row["pid"] == pid and
                  muse_int(row.get("seq"), 1) and row["seq"] == seq and
                  (row.get("kind") in known or (seq == len(lines) and row.get("kind") == "proof_sealed")),
                  f"PID {pid}: incomplete trace or wrong identity at line {seq}")
        rows.append(row)
    muse_need(rows[-1]["kind"] == "proof_sealed" and
              rows[-1].keys() == {"kind", "run_id", "seq", "pid"} and len(rows) >= 2,
              f"PID {pid}: no terminal trace seal")
    return rows[:-1]


def muse_one(rows, kind):
    found = [row for row in rows if row["kind"] == kind]
    muse_need(len(found) == 1, f"expected exactly one {kind} event, got {len(found)}")
    return found[0]


def muse_request(events, reply, mode, size, output):
    request, fields = reply
    begin, cache, end, layout = (muse_one(events, k) for k in ("begin", "cache", "end", "captureLayout"))
    muse_need(events[0] == begin and events[-1] == end and muse_int(begin["slots"], 1) and begin["slots"] == 1 and
              all(muse_int(row["slot"]) and row["slot"] == 0 for row in events),
              f"{request}: wrong slot or request event order")
    muse_need(type(begin["temperature"]) in (float, int) and begin["temperature"] == mode[0] and
              muse_int(begin["seed"]) and begin["seed"] == mode[1] and muse_int(begin["oldPos"]) and
              muse_hex(begin["oldHash"]) and muse_int(begin["common"]) and begin["common"] <= min(begin["oldPos"], size) and
              begin["specPrefill"] is False,
              f"{request}: wrong sampling or live-slot fields")
    muse_need(layout["layers"] == list(MUSE_CAPTURE_LAYERS) and layout["remoteLayers"] == [],
              f"{request}: wrong Muse DFlash 2 target/remote capture layer layout")
    muse_need(muse_int(cache["prompt"], 1) and cache["prompt"] == size and muse_hex(cache["promptHash"]) and
              type(cache["disk"]) is bool and muse_int(cache["cached"]) and muse_int(cache["beforePrefill"]),
              f"{request}: malformed cache selection")
    text, reasoning, finish, count = fields
    tokens = end["tokens"]
    muse_need(isinstance(tokens, list) and all(muse_int(t) and t <= 0x7fffffff for t in tokens) and len(tokens) == count and
              end["finish"] == finish and muse_hex(end["hash"]) and muse_int(end["pos"]) and
              end["pos"] == size + count and count <= output and
              (finish != "length" or count == output) and (output > 0 or (text, reasoning, finish) == ("", "", "length")),
              f"{request}: engine tokens, positions or finish disagree with response")
    muse_need(muse_token_hashes(cache["promptHash"], tokens)[-1] == end["hash"],
              f"{request}: committed token hash does not extend the prompt hash")
    rewinds = [row for row in events if row["kind"] == "rewind"]
    if rewinds:
        rewind = rewinds[0]
        muse_need(len(rewinds) == 1 and rewind is events[-2] and mode[0] > 0 and
                  finish == "stop" and 0 < count < output and rewind.get("rebuild") is False and
                  all(muse_int(rewind.get(k)) and rewind[k] == end["pos"] for k in ("from", "pos")),
                  f"{request}: rewind is not an unchanged terminal sampled stop frontier")
    return begin, cache, end, events


def muse_token_hashes(prompt_hash, tokens):
    rolling = int(prompt_hash, 16)
    hashes = [prompt_hash]
    for token in tokens:
        for byte in token.to_bytes(4, "little"):
            rolling = ((rolling ^ byte) * 1099511628211) & ((1 << 64) - 1)
        hashes.append(f"{rolling:016x}")
    return hashes


def muse_miss(cache):
    muse_need(cache["source"] == "none" and cache["disk"] is False and
              cache["cached"] == cache["beforePrefill"] == 0 and cache["key"] == "" and cache["restore"] == MUSE_ZERO_ID,
              "fresh input unexpectedly reused cached state")


def muse_store(b, a):
    before_b, bcache, bend, brows = b
    before_a, acache, aend, arows = a
    muse_miss(bcache)
    muse_miss(acache)
    muse_need(before_b["oldPos"] == 0 and before_b["oldHash"] == MUSE_ZERO_ID and
              before_a["oldPos"] == bend["pos"] == aend["pos"] == MUSE_BOUNDARY and before_a["oldHash"] == bend["hash"] and
              bend["hash"] == bcache["promptHash"] and aend["hash"] == acache["promptHash"] != bend["hash"],
              "B and distinct same-length A did not occupy the same slot")
    stores = [row for row in brows + arows if row["kind"] == "store"]
    writes = [row for row in brows if row["kind"] == "store" and row["outcome"] == "written"]
    muse_need(len(writes) == 1 and writes[0]["hash"] == bend["hash"], "no new, exact B payload was published")
    key = writes[0]["key"]
    muse_need(isinstance(key, str) and re.fullmatch(r"(?:[0-9a-f]{40}-)?[0-9a-f]{40}\.kv", key) and
              all(muse_int(r["rows"]) and r["rows"] == MUSE_BOUNDARY and r["key"] == key and
                  type(r["deferred"]) is bool and
                  r["reason"] in ("cold", "continued", "evict") and
                  (r is writes[0] or (r["outcome"] == "reused" and r["hash"] is None)) for r in stores),
              "a payload other than B was published (including possible B+1)")
    return key


def muse_receipts(request, traces, cut, key, b_hash, prior=None):
    begin, cache, _, rows = request
    restore = cache["restore"]
    muse_need(cache["source"] == "disk-text" and cache["disk"] is True and cache["key"] == key and
              cache["cached"] == cache["beforePrefill"] == MUSE_BOUNDARY and muse_hex(restore) and int(restore, 16),
              "restore did not select the newly written B disk key at the exact cached boundary")
    muse_need(not any(row["kind"] == "store" for row in rows), "restore request should not publish another key")
    old_pos, old_hash = (0, MUSE_ZERO_ID) if prior is None else (prior["pos"], prior["hash"])
    muse_need(begin["oldPos"] == old_pos and begin["common"] < MUSE_BOUNDARY and begin["oldHash"] == old_hash,
              "wrong live occupant before disk restore")
    local = muse_one(rows, "localShard")
    ranks = muse_routes(request, traces, cut)
    session = ranks[cut[0]]["session"]

    def shard(row, layers):
        muse_need(row["session"] == session and (row["firstLayer"], row["lastLayer"]) == layers and
                  muse_int(row["rows"]) and row["rows"] == MUSE_BOUNDARY and row["hash"] == b_hash and
                  muse_int(row["bytes"], 1),
                  f"invalid restore receipt for layers {layers}")
        digest = row.get("payloadSha256")
        muse_need(muse_hex(digest, 64) and digest != "0" * 64,
                  f"missing or invalid payload SHA-256 for layers {layers}")
        return row["rows"], row["hash"], row["bytes"], digest

    muse_need(local["restore"] == restore and local["changed"] is True, "coordinator did not apply B's shard")
    receipts = [shard(local, (0, 59))]
    payload_digests = {receipts[0][-1]}
    acks = [row for row in rows if row["kind"] == "workerAck"]
    muse_need(len(acks) == len(cut) - 1, "missing or extra remote restore ACK")
    transfers = set()
    for part in cut[1:]:
        first, last = part.split(":")
        layers = int(first), 61 if last == "output" else int(last)
        route = ranks[part]
        worker = muse_one(traces[part], "workerShard")
        muse_need(len(traces[part]) == 2, f"unexpected additional evidence in restore worker {part}")
        register = muse_one(traces[part], "workerRegister")
        muse_need(register["seq"] < worker["seq"], f"worker restore receipt preceded its registration for {part}")
        selected = [row for row in acks if (row["firstLayer"], row["lastLayer"]) == layers]
        muse_need(len(selected) == 1, f"missing or duplicate worker ACK for {part}")
        ack = selected[0]
        tag, transfer = ack["registrationTag"], ack["transfer"]
        muse_need(muse_hex(transfer) and int(transfer, 16) and transfer not in transfers and ack["restore"] == restore and
                  route["registration"] == ack["registration"] and route["registrationTag"] == tag and
                  worker["registrationTag"] == tag and worker["transfer"] == transfer,
                  f"worker registration or transfer identity disagrees for {part}")
        transfers.add(transfer)
        reported = shard(ack, layers)
        muse_need(reported[-1] not in payload_digests, f"cross-rank payload SHA-256 for {part}")
        payload_digests.add(reported[-1])
        consumed = shard(worker, layers)
        muse_need(consumed[-1] == reported[-1], f"worker payload SHA-256 disagrees with the ACK for {part}")
        muse_need(consumed == reported and worker["changed"] is True and worker["oldPos"] == old_pos and
                  worker["oldHash"] == old_hash,
                  f"worker PID's applied shard or old state disagrees with the ACK for {part}")
        receipts.append(reported)
    muse_need(restore in transfers, "restore identity does not name a completed transfer")
    return receipts


def muse_decoded(request, generate=True):
    _, cache, end, events = request
    captures, proposals, offer_events, verified, wire = {}, {}, {}, set(), {}
    steps = []
    prompt = cache["prompt"]
    capture_frontier = cache["cached"]
    hashes = muse_token_hashes(cache["promptHash"], end["tokens"])
    session = muse_one([row for row in events if row["kind"] == "rank" and row["role"] == "coordinator"], "rank")["session"]
    muse_need(muse_hex(session) and int(session, 16), "missing distributed coordinator session")
    transfers = set()
    for i, row in enumerate(events):
        kind = row["kind"]
        if kind == "capture":
            pos, layers = row["pos"], row["layers"]
            muse_need(muse_int(pos, cache["cached"]) and pos < end["pos"] and pos not in captures and isinstance(layers, dict) and
                      layers.keys() == MUSE_LAYERS and all(muse_hex(h) for h in layers.values()),
                      f"invalid or incomplete layer capture at row {pos}")
            captures[pos] = layers
            while capture_frontier in captures:
                capture_frontier += 1
        elif kind == "proposal":
            pid, pos, parent, source = (row[k] for k in ("proposal", "pos", "parent", "source"))
            start, origin, offered = row["from"], row["origin"], row["picks"]
            reused = source == "dflash-reuse"
            muse_need(muse_hex(pid) and int(pid, 16) and pid not in proposals and
                      source in ("dflash", "dflash-reuse", "copy", "shadow") and
                      muse_int(pos, prompt + 1) and pos <= end["pos"] and muse_int(parent) and muse_int(row["proposed"], 1) and
                      isinstance(offered, list) and 1 <= len(offered) == row["proposed"] <= 15 and
                      all(muse_int(t) and t <= 0x7fffffff for t in offered) and
                      (start is None if source == "copy" else muse_int(start) and start <= pos) and
                      (muse_hex(origin) and origin in proposals and proposals[origin]["source"] == "dflash"
                       if reused else origin == MUSE_ZERO_ID),
                      "malformed or duplicate draft proposal")
            muse_need(capture_frontier >= pos,
                      f"draft proposal at {pos} preceded committed captures, starting at row {capture_frontier}")
            step = {"offerId": pid, "at": pos, "from": start, "parent": parent, "source": source,
                    "origin": proposals[origin]["offer"] if reused else None,
                    "picks": offered, "offer": len(steps), "disposition": "unused"}
            offer_events[pid] = i
            proposals[pid] = step
            steps.append(step)
            muse_need(len(steps) <= 4 * MUSE_OUTPUT, "too many draft proposals for the bounded fixture")
        elif kind == "verifyWire":
            pos = row["pos"]
            muse_need(muse_int(pos, prompt + 1) and pos < end["pos"] and pos not in wire and
                      row["session"] == session and muse_hex(row["transfer"]) and
                      int(row["transfer"], 16) and row["transfer"] not in transfers and muse_hex(row["hash"]) and
                      muse_int(row["rows"], 2) and muse_int(row["kept"], 1) and
                      row["kept"] <= row["rows"] <= min(1 + MUSE_DRAFT_DEPTH, MUSE_OUTPUT - (pos - prompt)),
                      "malformed distributed verifier position or submitted row budget")
            wire[pos] = i, row
            transfers.add(row["transfer"])
        elif kind in ("verify", "discard"):
            pid, pos, source = (row[k] for k in ("proposal", "pos", "source"))
            proposal = proposals.get(pid)
            muse_need(proposal is not None and proposal["disposition"] == "unused" and
                      proposal["at"] == pos and proposal["source"] == source,
                      "verifier did not consume the named proposal")
            if kind == "discard":
                muse_need(isinstance(row["reason"], str) and 0 < len(row["reason"]) <= 64, "discard without reason")
                proposal.update(disposition="discard", reason=row["reason"])
                continue
            kept, rejected, tokens = (row[k] for k in ("kept", "rejected", "tokens"))
            muse_need(source != "shadow" and muse_int(kept, 1) and muse_int(rejected) and
                      muse_int(row["remoteCaptureBytes"]) and row["remoteCaptureBytes"] == 0 and
                      isinstance(tokens, list) and len(tokens) == kept + rejected <= len(proposal["picks"]) + 1 and
                      all(muse_int(t) for t in tokens) and tokens == [proposal["parent"], *proposal["picks"][:len(tokens) - 1]] and
                      pos + kept <= end["pos"],
                      "malformed verifier token/row accounting")
            emitted = end["tokens"][pos - cache["prompt"]:pos - cache["prompt"] + kept]
            kept_rows = set(range(pos, pos + kept))
            wire_event, verdict = wire.pop(pos, (-1, None))
            muse_need(offer_events[pid] < wire_event, "distributed verifier wire did not follow its bound proposal")
            muse_need(tokens[:kept] == emitted and not (verified & kept_rows) and
                      verdict["rows"] == len(tokens) and verdict["kept"] == kept,
                      "verifier kept rows do not match the output at their committed positions")
            muse_need(verdict["hash"] == hashes[pos + kept - prompt],
                      "distributed verifier hash does not match its committed token frontier")
            verified.update(kept_rows)
            proposal.update(disposition="verify", kept=kept, rejected=rejected,
                            submitted=tokens, rejectedTail=tokens[kept:], verifiedHash=verdict["hash"],
                            verifyTransfer=verdict["transfer"])
        elif kind == "rewind":
            tail = i - 1
            while tail >= 0 and events[tail]["kind"] == "capture":
                tail -= 1
            verdict = events[tail]
            muse_need(tail > 0 and verdict["kind"] == "verify" and
                      verdict["source"] in ("dflash", "dflash-reuse") and
                      verdict["kept"] >= 2 and verdict["rejected"] > 0 and
                      verdict["pos"] + verdict["kept"] == end["pos"] and
                      [r["pos"] for r in events[tail + 1:i]] == list(range(verdict["pos"], end["pos"])),
                      "rewind does not follow a sampled DFlash rejection with a committed child and captures")
    muse_need(all(s["disposition"] != "unused" for s in steps), "sealed request has an undisposed proposal")
    muse_need(not wire, "distributed verdict was never committed to the proposal")
    muse_need(len(captures) == end["pos"] - cache["cached"] and verified <= captures.keys(),
              "missing or extra committed layer captures")
    if not generate:
        muse_need(not steps, "zero-output fixture entered the draft verifier")
    return captures, steps


def muse_routes(request, traces, cut):
    _, cache, _, events = request
    rows = [row for row in events if row["kind"] == "rank"]
    muse_need(len(rows) == len(cut), "missing or extra route rank on the coordinator")
    found, tags = {}, set()
    session = None
    for index, part in enumerate(cut):
        first, last = part.split(":")
        span = int(first), 61 if last == "output" else int(last)
        selected = [row for row in rows if (row["firstLayer"], row["lastLayer"]) == span]
        muse_need(len(selected) == 1, f"no unique route for rank {part}")
        row = selected[0]
        if index == 0:
            session = row["session"]
        muse_need(muse_hex(session) and int(session, 16) and row["session"] == session and
                  row["restore"] == cache["restore"] and row["role"] == ("worker" if index else "coordinator"),
                  f"wrong route session for rank {part}")
        if index:
            register = muse_one(traces[part], "workerRegister")
            tag = row["registrationTag"]
            muse_need(muse_hex(tag) and tag != MUSE_ZERO_ID and tag not in tags and muse_hex(row["registration"]) and
                      (register["firstLayer"], register["lastLayer"]) == span and register["registrationTag"] == tag,
                      f"coordinator route is not bound to the observed worker PID at {part}")
            tags.add(tag)
        found[part] = row
    return found


def muse_capture_report(rows, first, last):
    positions = sorted(p for p in rows if first <= p < last)
    hashes = {}
    for layer in MUSE_LAYERS:
        digest = hashlib.sha256()
        for pos in positions:
            digest.update(pos.to_bytes(4, "little"))
            digest.update(bytes.fromhex(rows[pos][layer]))
        hashes[layer] = digest.hexdigest()
    return {"range": [positions[0], positions[-1] + 1] if positions else None,
            "rows": len(positions), "sha256ByLayer": hashes}


def muse_capture_difference(left, right, first=0):
    positions = sorted(p for p in left.keys() | right.keys() if p >= first)
    mismatches = {"count": 0, "first": None}
    for pos in positions:
        lrow, rrow = left.get(pos, {}), right.get(pos, {})
        for target in MUSE_CAPTURE_LAYERS:
            layer = str(target)
            if lrow.get(layer) != rrow.get(layer):
                if mismatches["first"] is None:
                    mismatches["first"] = {"row": pos, "layer": target,
                                           "left": lrow.get(layer), "right": rrow.get(layer)}
                mismatches["count"] += 1
    return mismatches


MUSE_OUTPUT_FIELDS = ("text", "reasoning_content", "finish_reason", "completion_tokens", "token IDs", "end position", "token hash", "prompt hash")


def muse_compare(left, right):
    def step_fields(step):
        if step is None:
            return {}
        return {k: v for k, v in step.items() if k not in ("offerId", "from", "verifyTransfer")}

    steps = []
    for i in range(max(len(left["steps"]), len(right["steps"]))):
        a, b = (x["steps"][i] if i < len(x["steps"]) else None for x in (left, right))
        same_step = step_fields(a) == step_fields(b)
        same_window = a is not None and b is not None and a["at"] == b["at"] and a["from"] == b["from"]
        if not same_step or not same_window:
            steps.append({"offer": i, "sameStep": same_step, "sameWindow": same_window,
                          "leftAt": a["at"] if a else None, "rightAt": b["at"] if b else None,
                          "leftFrom": a["from"] if a else None, "rightFrom": b["from"] if b else None})
    return {"fields": [field for field in MUSE_OUTPUT_FIELDS if left[field] != right[field]],
            "captures": muse_capture_difference(left["captures"], right["captures"], MUSE_BOUNDARY),
            "steps": steps}


def muse_verdict(arms, shards_match):
    pairs = {f"{a}:{b}": muse_compare(arms[a], arms[b]) for a, b in
             (("dirty", "clean"), ("fresh", "dirty"), ("fresh", "clean"))}
    gap = {"consumed": [], "offerOnly": []}
    for step in arms["fresh"]["steps"]:
        start = step["from"]
        if start is not None and start < MUSE_BOUNDARY:
            used = step["disposition"] == "verify" and len(step["submitted"]) > 1
            gap["consumed" if used else "offerOnly"].append(
                {"offer": step["offer"], "at": step["at"], "window": [start, step["at"]],
                 "unavailable": [start, MUSE_BOUNDARY]})
    restored_pre_b = {phase: [s["offer"] for s in arms[phase]["steps"]
                              if s["from"] is not None and s["from"] < MUSE_BOUNDARY] for phase in ("dirty", "clean")}

    def equal(diff):
        return not (diff["fields"] or diff["captures"]["count"] or diff["steps"])

    if not shards_match:
        verdict = "disk-shard-mismatch"
    elif any(arm["firstKeptChild"] is None for arm in arms.values()):
        verdict = "missing-kept-DFlash-child"
    elif any(arm["firstKeptWithHistory"] is None for arm in arms.values()):
        verdict = "draft-history-not-exercised"
    elif not equal(pairs["dirty:clean"]):
        verdict = "dirty-clean-divergence (stale-A-sensitive, not proof of cause)"
    elif any(restored_pre_b.values()):
        verdict = "unexpected-restored-pre-B-draft-context"
    elif gap["consumed"] or gap["offerOnly"]:
        verdict = "KV-only-history-gap"
    elif all(equal(diff) for diff in pairs.values()):
        verdict = "full-parity"
    else:
        verdict = "shared-restore-divergence"
    return {"verdict": verdict, "comparisons": pairs, "freshPreBHistory": gap,
            "restoredPreBOffers": restored_pre_b, "sameRestoredShards": shards_match}


def muse_first(steps, offered=False, kept_child=False):
    return next((s for s in steps if s["source"] == "dflash" and
                 (offered or (s.get("kept", 0) >= (2 if kept_child else 1) and len(s["submitted"]) > 1))), None)


def muse_fresh_workers(request, traces, cut, summary):
    _, _, _, events = request
    routes = muse_routes(request, traces, cut)
    first_commit = next((s for s in summary["steps"] if s.get("kept", 0) >= 2), None)
    muse_need(first_commit is not None, "fresh workers did not commit a verified child")
    wire = next(e for e in events if e["kind"] == "verifyWire" and e["pos"] == first_commit["at"])
    commits = {}
    for part in cut[1:]:
        rows, route = traces[part], routes[part]
        worker = muse_one(rows, "workerVerified")
        muse_need(len(rows) == 2 and rows[1] == worker and worker["registrationTag"] == route["registrationTag"] and
                  all(worker[field] == route[field] for field in ("firstLayer", "lastLayer", "session")) and
                  all(worker[field] == wire[field] for field in ("session", "transfer", "pos", "rows", "kept", "hash")),
                  f"fresh worker seal is not bound to the first committed child at {part}")
        commits[part] = {k: worker[k] for k in ("session", "transfer", "registrationTag", "pos", "rows", "kept", "hash")}
    return commits


def muse_arm_result(traces, reports, mode, size):
    cohorts = [(request, list(events)) for request, events in groupby(traces["0:59"], key=lambda row: row["request"])]
    muse_need([request for request, _ in cohorts] == [reply[0] for reply in reports],
              "trace contains the wrong request IDs or interleaved request cohorts")
    requests = [muse_request(events, reply, mode, MUSE_BOUNDARY if i < len(reports) - 1 else size,
                             0 if i < len(reports) - 1 else MUSE_OUTPUT)
                for i, ((_, events), reply) in enumerate(zip(cohorts, reports))]
    request = requests[-1]
    captures, steps = muse_decoded(request)
    text, reasoning, finish, count = reports[-1][1]
    _, cache, end, _ = request
    summary = {"text": text, "reasoning_content": reasoning, "finish_reason": finish, "completion_tokens": count, "token IDs": end["tokens"],
               "end position": end["pos"], "token hash": end["hash"], "prompt hash": cache["promptHash"],
               "captures": captures, "steps": steps, "firstOffered": muse_first(steps, offered=True),
               "firstConsumed": muse_first(steps), "firstKeptChild": muse_first(steps, kept_child=True),
               "firstKeptWithHistory": muse_first([s for s in steps if s["from"] is not None and s["from"] < s["at"] and
                                                    all(p in captures for p in range(s["from"], s["at"]))], kept_child=True)}
    return requests, summary


def muse_evidence(request, captures):
    begin, cache, end, events = request
    rewind = events[-2] if events[-2]["kind"] == "rewind" else None
    return {**({"terminalRewind": {k: rewind[k] for k in ("from", "pos", "rebuild")}} if rewind is not None else {}),
            "request": begin["request"], "slot": begin["slot"], "oldPosition": begin["oldPos"],
            "oldHash": begin["oldHash"], "common": begin["common"],
            "cache": {k: cache[k] for k in ("source", "disk", "key", "restore", "cached", "beforePrefill",
                                            "prompt", "promptHash")},
            "finish": end["finish"], "emitted": end["tokens"], "endHash": end["hash"], "endPosition": end["pos"],
            "captures": {"preB": muse_capture_report(captures, 0, MUSE_BOUNDARY),
                         "postB": muse_capture_report(captures, MUSE_BOUNDARY, end["pos"])}}


def muse_write_receipt(directory, name, receipt):
    raw = json.dumps(receipt, separators=(",", ":"), sort_keys=True, allow_nan=False).encode() + b"\n"
    muse_need(len(raw) <= MUSE_RECEIPT_MAX, "restore receipt exceeds its byte limit")
    path = os.path.join(directory, name + ".json")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        parent = os.open(os.path.dirname(path), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    except BaseException:
        os.unlink(path)
        raise
    print(f"Muse restore receipt: {path}", flush=True)


def muse_round(check, cut, mode, fresh):
    label = f"PP{len(cut)} {'greedy' if mode[0] == 0 else 'fixed-seed'}"
    print(f"Muse restore {label}: check {check.check}", flush=True)
    evidence, arms, invalid, shards = {}, {}, {}, {}
    completed = set()
    metadata = {"schema": "muse-restore-1", "check": check.check, "job": os.environ.get("JW_JOB", ""),
                "modelId": check.mid, "build": check.build, "cut": cut, "mode": mode}
    receipt = {**metadata, "thermal": check.thermal_samples, "controls": evidence, "verdict": "incomplete"}
    rounds = os.path.join(KT_SESSIONS, "muse-owned-restore", "rounds")
    muse_need(os.path.isdir(rounds), "the desk's Muse restore session rounds directory is unavailable")
    directory = os.path.join(rounds, "muse-restore-" + check.check)
    os.mkdir(directory, 0o700)
    parent = os.open(rounds, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)
    checkpoint, histories = {}, {}
    phase = "fresh"

    def record_shards(phase, generated, traces, details):
        b = checkpoint["B"]
        a = checkpoint["A"]
        shards[phase] = muse_receipts(generated, traces, cut, checkpoint["key"], b["endHash"],
                                      prior={"pos": a["endPosition"], "hash": a["endHash"]} if phase == "dirty" else None)
        details["appliedShards"] = [
            {"range": [r["firstLayer"], r["lastLayer"]], "session": r["session"], "restore": r["restore"],
             "rows": r["rows"], "hash": r["hash"], "bytes": r["bytes"], "payloadSha256": r["payloadSha256"],
             **{k: r[k] for k in ("changed", "transfer", "registrationTag", "registration") if k in r}}
            for r in generated[3] if r["kind"] in ("localShard", "workerAck")]
        worker_rows = {part: muse_one(traces[part], "workerShard") for part in cut[1:]}
        details["workerReceipts"] = {
            part: {k: row[k] for k in ("session", "transfer", "registrationTag", "rows", "hash", "bytes", "payloadSha256",
                                       "changed", "oldPos", "oldHash")}
            for part, row in worker_rows.items()}

    def record_checkpoint(fixtures, generated, traces):
        b_req, a_req = fixtures
        key = muse_store(b_req, a_req)
        checkpoint.update(key=key, rows=MUSE_BOUNDARY, hash=b_req[2]["hash"],
                          publications=[{k: r[k] for k in ("key", "rows", "hash", "reason", "outcome", "deferred")}
                                        for req in fixtures for r in req[3] if r["kind"] == "store"])
        dirty_routes = muse_routes(generated, traces, cut)
        for name, fixture in zip(("B", "A"), fixtures):
            captures, _ = muse_decoded(fixture, generate=False)
            histories[name] = captures
            checkpoint[name] = muse_evidence(fixture, captures)
            routes = muse_routes(fixture, traces, cut)
            muse_need(all(routes[part]["session"] == dirty_routes[part]["session"] and
                          routes[part].get("registrationTag") == dirty_routes[part].get("registrationTag") for part in cut),
                      "B, A and dirty restore did not use the same routed slot")
        receipt["checkpoint"] = checkpoint

    def collect(phase, launch, ranks, reports):
        details = evidence.setdefault(phase, {"launchId": launch})
        details["ranks"] = {part: {"nodeId": check.nodes[host], "pid": pid} for part, (host, pid) in ranks.items()}
        check.wait_seal(launch, ranks)
        check.fence(launch)
        try:
            traces = check.traces(launch, ranks)
            details["sealedTraceLines"] = {part: len(rows) + 1 for part, rows in traces.items()}
            requests, arm = muse_arm_result(traces, reports, mode, size)
            details.update(muse_evidence(requests[-1], arm["captures"]))
            details.update((k, arm[k]) for k in ("steps", "firstOffered", "firstConsumed",
                                                "firstKeptChild", "firstKeptWithHistory"))
            details["textSha256"] = hashlib.sha256(arm["text"].encode()).hexdigest()
            arms[phase] = arm
            generated = requests[-1]
            if phase == "fresh":
                muse_miss(generated[1])
                muse_need(generated[0]["oldPos"] == 0 and generated[0]["oldHash"] == MUSE_ZERO_ID and
                          not any(row["kind"] in ("store", "localShard", "workerAck") for row in generated[3]),
                          "fresh control was not run from an empty session with no disk restore")
                details["workerCommits"] = muse_fresh_workers(generated, traces, cut, arm)
            elif phase == "dirty":
                record_checkpoint(requests[:-1], generated, traces)
                record_shards(phase, generated, traces, details)
            elif checkpoint.get("A"):
                record_shards(phase, generated, traces, details)
            else:
                raise MuseRestoreError("cannot bind the clean restore to the unverified B publication")
        except MUSE_BAD_PROOF as e:
            details["invalidEvidence"] = type(e).__name__
            invalid[phase] = e
            return
        snapshot = {**metadata, "phase": phase, "control": details, "thermal": check.thermal_samples}
        if phase == "dirty":
            snapshot["checkpoint"] = checkpoint
        muse_write_receipt(directory, phase, snapshot)
        completed.add(phase)

    try:
        launch = fresh["launchId"]
        evidence["fresh"] = {"launchId": launch}
        ranks = check.start(fresh, cut)
        b, a, suffix, size = muse_fixture(lambda messages: check.tokenize(launch, messages))
        fresh_reply = check.chat(launch, "final", mode, suffix, size, MUSE_OUTPUT, cache=False)
        collect("fresh", launch, ranks, [fresh_reply])

        phase = "dirty"
        launch = uuid.uuid4().hex
        evidence["dirty"] = {"launchId": launch}
        ranks = check.start(check.body(cut, "dirty", launch), cut)
        muse_need(check.tokenize(launch, b) == check.tokenize(launch, a) == MUSE_BOUNDARY and
                  check.tokenize(launch, suffix) == size, "the dirty launch tokenizes a different checkpoint")
        reports = [check.chat(launch, "store-b", mode, b, MUSE_BOUNDARY, 0),
                   check.chat(launch, "occupy-a", mode, a, MUSE_BOUNDARY, 0, cache=False),
                   check.chat(launch, "final", mode, suffix, size, MUSE_OUTPUT)]
        collect("dirty", launch, ranks, reports)

        phase = "clean"
        launch = uuid.uuid4().hex
        evidence["clean"] = {"launchId": launch}
        ranks = check.start(check.body(cut, "clean", launch), cut)
        muse_need(check.tokenize(launch, suffix) == size, "the clean launch tokenizes a different prompt")
        clean_reply = check.chat(launch, "final", mode, suffix, size, MUSE_OUTPUT)
        collect("clean", launch, ranks, [clean_reply])

        if invalid:
            phase = next(iter(invalid))
            raise invalid[phase]
        shards_match = shards["dirty"] == shards["clean"]
        receipt["sameRestoredShards"] = shards_match
        phase = "comparison"
        fresh_pre_b = {p: row for p, row in arms["fresh"]["captures"].items() if p < MUSE_BOUNDARY}
        fresh_b = muse_capture_difference(fresh_pre_b, histories["B"])
        fresh_a = muse_capture_difference(fresh_pre_b, histories["A"])
        checkpoint["freshVsB"] = fresh_b
        checkpoint["freshVsA"] = fresh_a
        relevant = min((s["from"] for s in arms["fresh"]["steps"]
                        if s["from"] is not None and s["from"] < MUSE_BOUNDARY), default=0)
        separating = muse_capture_difference(histories["B"], histories["A"], relevant)
        separating["checkedRange"] = [relevant, MUSE_BOUNDARY]
        checkpoint["historyDifference"] = separating
        muse_need(separating["count"] > 0, "B and A did not have distinguishable historical layer captures")
        receipt.update(muse_verdict(arms, shards_match))
        if shards_match and (fresh_b["count"] or not fresh_a["count"]):
            receipt["verdict"] = "fresh-B-history-mismatch"
    except MUSE_BAD_PROOF + (KeyboardInterrupt, SystemExit) as e:
        receipt["failureType"] = type(e).__name__
        receipt["failurePhase"] = phase
        raise
    finally:
        cancelled = False

        def defer_cancel(*_):
            nonlocal cancelled
            cancelled = True

        handlers = [(sig, signal.signal(sig, defer_cancel)) for sig in (signal.SIGTERM, signal.SIGINT)]
        try:
            saved = False
            try:
                muse_write_receipt(directory, "verdict", receipt)
                saved = True
            except MUSE_BAD_PROOF:
                stderr_say(f"FAIL could not save the verdict receipt; retained scratch for {check.check}")
                raise
            finally:
                shards_safe_to_purge = "clean" not in completed or receipt.get("sameRestoredShards") is True
                purge = saved and not invalid and shards_safe_to_purge and check.attempted_phases <= completed
                check.cleanup(purge=purge)
                if not purge and check.touched:
                    stderr_say(f"Muse restore retained unrepresented scratch for {check.check}")
        finally:
            for sig, handler in handlers:
                signal.signal(sig, handler)
        if cancelled:
            raise KeyboardInterrupt
    passed = receipt["verdict"] == "full-parity"
    if not passed:
        pair = receipt["comparisons"]
        matched = all(not d["fields"] and not d["captures"]["count"] for d in pair.values())
        gap = receipt["freshPreBHistory"]["consumed"] or receipt["freshPreBHistory"]["offerOnly"]
        history = f"; observed unavailable pre-B rows [{min(g['unavailable'][0] for g in gap)}, {MUSE_BOUNDARY})" if gap else ""
        print(f"FAIL Muse restore {label}: {receipt['verdict']}{history}; "
              f"emitted fields and post-B captures {'match' if matched else 'differ'}", flush=True)
    else:
        print(f"PASS Muse restore {label}: {checkpoint['key']}, {len(arms['dirty']['captures'])} rows x {len(MUSE_LAYERS)} capture layers",
              flush=True)
    return passed


def cmd_muse_restore(mid, bundle, studio_node, mbp_node):
    try:
        muse_queue_owned()
        muse_desk_guard()
        muse_need(studio_node and mbp_node and studio_node != mbp_node, "name two distinct expected node IDs")
        build = muse_build(bundle)
        print("Muse restore reference SHA-256: " + json.dumps(build, sort_keys=True), flush=True)
        with open(os.path.expanduser("~/.jucee/app.token"), encoding="ascii") as f:
            token = f.read(66).strip()
        muse_need(muse_hex(token, 64), "missing local app token")
        lead = studio()
        muse_need(lead and lead != MBP, "the Studio and MBP do not report the expected node IDs")
        if not api_key():
            s_code, s_sup = call(lead, "/supervisor", timeout=10, tries=1, cluster_auth=False)
            muse_need(s_code == 200 and isinstance(s_sup, dict) and s_sup.get("clusterKeyed") is False,
                      "muse-restore requires the cluster API key for authenticated Studio control")
        muse_need(this_node(MBP) == mbp_node and this_node(lead) == studio_node,
                  "the Studio and MBP do not report the expected node IDs")
        nodes = {lead: studio_node, MBP: mbp_node}
        rounds = []
        for cut in MUSE_CUTS:
            for mode in ((0, 24681357), (0.5, 24681357)):
                check = MuseRestore(mid, nodes, build, token)
                rounds.append((check, cut, mode, check.body(cut, "fresh", uuid.uuid4().hex)))
        for check, _, _, body in rounds:
            check.prepare(body)
        previous = signal.signal(signal.SIGTERM, stop_on_term)
        try:
            passed = True
            for args in rounds:
                passed = muse_round(*args) and passed
        finally:
            signal.signal(signal.SIGTERM, previous)
        return passed
    except MUSE_BAD_PROOF + (KeyboardInterrupt,) as e:
        stderr_say(f"FAIL muse-restore: {str(e) or type(e).__name__}")
        return False


def conc_batches(host):
    s, d = call(host, "/requests?limit=1", timeout=10, tries=3)
    if s != 200 or not isinstance(d, dict):
        return None
    b = d.get("decodeBatches")
    if not isinstance(b, dict):
        return {"lines": 0, "together": 0, "rows": 0, "turns": None}
    return {
        "lines": int(b.get("lines") or 0),
        "together": int(b.get("together") or 0),
        "rows": int(b.get("rows") or 0),
        "turns": b.get("turns") or None,
    }


def conc_batch_delta(before, after):
    if not after:
        return None
    base = before or {"lines": 0, "together": 0, "rows": 0, "turns": None}
    if after["lines"] < base["lines"]:
        base = {"lines": 0, "together": 0, "rows": 0, "turns": None}
    lines = after["lines"] - base["lines"]
    together = after["together"] - base["together"]
    rows = after["rows"] - base["rows"]
    if lines <= 0 and together <= 0 and rows <= 0 and not after.get("turns"):
        return None
    return {"lines": lines, "together": together, "rows": rows, "turns": after.get("turns")}


def conc_engine(host, ids, count):
    steps, rates, paths = [], [], set()
    for rid in ids:
        s, d = call(host, f"/requests/{rid}", timeout=10, tries=3)
        if s != 200 or not isinstance(d, dict): continue
        step = d.get("decodeStepMs")
        if isinstance(step, (int, float)) and step > 0: steps.append(float(step))
        rate = d.get("tokensPerSecond")
        if isinstance(rate, (int, float)) and rate > 0: rates.append(float(rate))
        path = (d.get("batch") or {}).get("path")
        if path: paths.add(path)
    return (statistics.median(steps) if steps else None, len(steps),
            round(sum(rates), 2) if rates else None, len(rates),
            ",".join(sorted(paths)) if paths else None)


def figure_range(values, unit):
    known = [v for v in values if v is not None]
    if not known: return "none logged"
    return f"{min(known):.2f}-{max(known):.2f} {unit}" + ("" if len(known) == len(values) else f" ({len(known)} of {len(values)} rounds)")


def cmd_conc(host, mid, counts="1,2,4,8", rounds="3", temperature="0", ignore_eos="1", spread="0"):
    if not (str(rounds).isdigit() and int(rounds) >= 3):
        print(f"FAIL conc: ROUNDS ({rounds}) is 3 or more: a difference is called only where rounds do not overlap, "
              "and fewer rounds cannot show it")
        return False
    sampled = float(temperature) != 0
    if sampled and ignore_eos != "0":
        print("FAIL conc: the engine takes ignore_eos only at temperature 0; give IGNORE_EOS 0 with a temperature")
        return False
    try:
        spread_s = float(spread)
    except ValueError:
        print(f"FAIL conc: SPREAD ({spread}) is seconds between request starts, 0 for all at once")
        return False
    host = host_of(host)
    tokens_per_char(host, mid)
    require_native = os.environ.get("JW_CONC_REQUIRE_NATIVE") == "1"
    for c in [int(x) for x in counts.split(",")]:
        totals, sums, medians = [], [], []
        for rnd in range(int(rounds)):
            res = [None] * c
            before_batches = conc_batches(host)

            def one(i):
                if spread_s > 0 and i:
                    time.sleep(i * spread_s)
                prompt = corpus_prompt(host, mid, CONC_PROMPT_TOKENS, f"Concurrency test {c}.{rnd + 1}.{i + 1}.")
                body = bench_body(mid, prompt, CONC_OUT_TOKENS)
                if sampled: body["temperature"] = float(temperature)
                if ignore_eos != "0": body["ignore_eos"] = True
                rid = f"jw-conc-{os.getpid()}-{c}-{rnd + 1}-{i + 1}"
                res[i] = {"id": rid}
                t0 = time.time()
                s, d = call(host, "/v1/chat/completions", body, timeout=3600,
                            headers={"X-Request-Id": rid})
                u = d.get("usage", {}) if isinstance(d, dict) else {}
                ch = (d.get("choices") or [{}])[0] if isinstance(d, dict) else {}
                res[i].update({"http": s, "wall": max(time.time() - t0, 1e-9), "completion": u.get("completion_tokens"),
                               "prompt_tokens": u.get("prompt_tokens"), "finish": ch.get("finish_reason")})

            t0 = time.time()
            threads = [threading.Thread(target=one, args=(i,)) for i in range(c)]
            for t in threads: t.start()
            for t in threads: t.join()
            wall = max(time.time() - t0, 1e-9)
            bad = [(i, x["http"]) for i, x in enumerate(res) if x["http"] != 200 or not x["completion"]]
            if bad:
                print(f"FAIL conc: {c} at once, round {rnd + 1}: request {bad[0][0] + 1} answered HTTP {bad[0][1]}"
                      " with no completion", flush=True)
                return False
            toks = sum(x["completion"] for x in res)
            per = statistics.mean(x["completion"] / x["wall"] for x in res)
            step, nsteps, summed, nreq, paths = conc_engine(host, [x["id"] for x in res], c)
            delta = conc_batch_delta(before_batches, conc_batches(host))
            problem = None if nreq else f"none of the {c} requests has a record on {host}"
            totals.append(toks / wall)
            sums.append(summed)
            medians.append(step)
            batch_note = ""
            if delta:
                turns = f", turns: {delta['turns']}" if delta.get("turns") else ""
                batch_note = f", batches +{delta['lines']} (together +{delta['together']}, native_rows +{delta['rows']}{turns})"
            engine = (f"engine: {problem}" if problem else
                      f"(b) summed decode {summed if summed is not None else 'no record'} t/s over {nreq} requests, "
                      f"(c) step {f'{step:.2f} ms median of {nsteps}' if step is not None else 'no record'}, "
                      f"path {paths or 'none'}{batch_note}")
            spread_note = f", starts {spread_s}s apart" if spread_s > 0 else ""
            print(f"C{c} round {rnd + 1}: (a) total {round(toks / wall, 2)} t/s, per request {round(per, 2)} t/s, "
                  f"wall {round(wall, 2)}s{spread_note}, {toks} tokens, finish {[x['finish'] for x in res]}, "
                  f"prompt tokens {[x['prompt_tokens'] for x in res]}; {engine}", flush=True)
            if require_native and c >= 2 and not paths:
                if not delta or (delta["together"] == 0 and delta["rows"] == 0):
                    print(f"FAIL conc: C{c} round {rnd + 1} has no native batch evidence logged "
                          "(set batchLog or DS4_SERVER_BATCH_LOG=1)", flush=True)
                    return False
                if delta["rows"] == 0:
                    why = f", turns: {delta['turns']}" if delta.get("turns") else ""
                    print(f"FAIL conc: C{c} round {rnd + 1} took turns (together +{delta['together']}, native_rows 0{why})",
                          flush=True)
                    return False
            time.sleep(3)
        print(f"C{c} over {rounds} rounds: (a) {figure_range(totals, 't/s')}, (b) {figure_range(sums, 't/s')}, "
              f"(c) {figure_range(medians, 'ms')}", flush=True)


def cmd_gpu_check(who=""):
    hosts = [host_of(who)] if who else machine_hosts()
    ok = True
    for h in hosts:
        s, d = call(h, "/supervisor", timeout=10, tries=1)
        if s != 200 or not isinstance(d, dict):
            print(f"FAIL {h}: /supervisor answered HTTP {s}")
            ok = False
            continue
        err = gate_reach.gpu_clamped_from(d, h)
        if err:
            print(f"FAIL {err}")
            ok = False
            continue
        host_d = d.get("host") or {}
        mhz = host_d.get("gpuClockMHz")
        temp = host_d.get("gpuTempC")
        b = (d.get("build") or {}).get("app")
        detail = f"clock={mhz:.0f}MHz" if isinstance(mhz, (int, float)) else "clock=?"
        if isinstance(temp, (int, float)): detail += f" temp={temp:.0f}C"
        if b: detail += f" build={b}"
        print(f"PASS {h}: GPU unclamped ({detail})")
    return ok


def cmd_download(host, mid, body_path=""):
    addr = host_of(host)
    if body_path:
        with open(body_path) as f:
            payload = json.load(f)
        if not payload.get("id"):
            payload["id"] = mid
    else:
        payload = {"id": mid}
    s, d = call(addr, "/models/download", payload, timeout=60, tries=5)
    if s not in (200, 202):
        print(f"FAIL POST /models/download on {host}: HTTP {s} {d}", file=sys.stderr)
        return False
    print(f"started download {mid} on {host}: HTTP {s} {d}", flush=True)
    last_log = 0.0
    deadline = time.time() + 14400
    while time.time() < deadline:
        time.sleep(5)
        st, cur = call(addr, "/models/download", timeout=30, tries=5)
        if st != 200 or not isinstance(cur, dict):
            continue
        state = cur.get("state") or ""
        active = bool(cur.get("active"))
        pct = cur.get("percent")
        stage = cur.get("stage") or ""
        err = cur.get("error") or ""
        now = time.time()
        if now - last_log >= 30 or not active:
            print(f"download {mid} on {host}: state={state} active={active} pct={pct} stage={stage!r} err={err!r}", flush=True)
            last_log = now
        if state in ("done", "complete") and not active:
            if err:
                print(f"FAIL download {mid} on {host}: {err}", file=sys.stderr)
                return False
            print(f"PASS download {mid} on {host} complete", flush=True)
            return True
        if state in ("failed", "error", "cancelled", "idle") and not active:
            print(f"FAIL download {mid} on {host}: state={state} err={err}", file=sys.stderr)
            return False
    print(f"FAIL download {mid} on {host}: timed out", file=sys.stderr)
    return False


def cmd_delete_model(host, mid, filename=""):
    addr = host_of(host)
    q = f"?file={urllib.parse.quote(filename)}" if filename else "?file=1"
    s, d = call(addr, f"/models/{urllib.parse.quote(mid)}{q}", method="DELETE", timeout=60, tries=5)
    if s != 200:
        print(f"FAIL DELETE /models/{mid}{q} on {host}: HTTP {s} {d}", file=sys.stderr)
        return False
    print(f"PASS deleted {mid} on {host}: {d}", flush=True)
    return True


def cmd_host(name):
    print(host_of(name))


def cmd_machines(alone=""):
    rows = peer_rows()
    if rows is None:
        print("this Mac's supervisor did not answer /peers", file=sys.stderr)
        return False
    me = next((p for p in rows if p.get("self")), {})
    found = [(MBP, "-", me.get("name") or "this Mac")]
    found += [(peer_addr(p), p.get("host") or p.get("ip") or peer_addr(p), p.get("name") or peer_addr(p))
              for p in other_rows() if peer_addr(p)]
    watched = host_of(alone) if alone else None
    if watched and watched not in [addr for addr, _, _ in found]:
        print(f"no machine on this Mac's /peers answers to {alone!r}", file=sys.stderr)
        return False
    for addr, ssh, name in found:
        print(f"{addr}\t{ssh}\t{0 if watched and addr != watched else 1}\t{name}")


def main(argv):
    run = os.environ.get("JW_JOB", "").split("/")[0]
    if run and not os.environ.get("JW_LANE"):
        try:
            with open(os.path.join(QUEUE, "running", f".lane-{run}")) as f: lane = f.read().strip()
        except OSError:
            lane = ""
        if lane:
            os.environ["JW_LANE"] = os.environ["JW_SETTINGS_ONLY"] = lane
    fn = globals().get("cmd_" + argv[0].replace("-", "_")) if argv else None
    try:
        inspect.signature(fn).bind(*argv[1:])
    except TypeError:
        print(__doc__)
        return 2
    return 0 if fn(*argv[1:]) in (None, True, "off", "failed") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
