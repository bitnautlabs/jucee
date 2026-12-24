import json
import math
import posixpath
import re
import subprocess
from dataclasses import dataclass

MUSE_OFFICIAL_PROMPT_DATE = '2026-10-19'
_TOKEN_HASH_FIELDS = ('promptIdsSha256', 'continuationIdsSha256')


@dataclass(frozen=True)
class Suite:
    build: str
    arch: str
    id: str
    label: str
    blob: str
    case_ids: tuple
    token_witnesses: tuple
    context: int
    build_abbrev: str

    @property
    def key(self):
        return self.arch, self.id, self.blob, self.case_ids, self.context

    @property
    def baseline_id(self):
        return f'{self.id}@{MUSE_OFFICIAL_PROMPT_DATE}' if self.arch == 'muse-spark' else self.id


@dataclass(frozen=True)
class Score:
    id: str
    build: str
    suite: Suite
    started_at: float
    ended_at: float
    mean: float
    standard_error: float
    config: tuple
    cases: tuple
    tokens: int


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _hash(build):
    _require(isinstance(build, str), 'missing build identity')
    build = build.removeprefix('jucee-supervisor-')
    _require(re.fullmatch(r'[0-9a-f]{9,64}', build), f'not a clean Git build: {build!r}')
    return build


def _same_build(build, suite):
    claimed = _hash(build)
    return len(claimed) >= len(suite.build_abbrev) and suite.build.startswith(claimed)


def _git(repo, *args):
    try:
        return subprocess.check_output(['git', '--no-replace-objects', '-C', str(repo), *args],
                                       stderr=subprocess.PIPE).decode('utf-8')
    except (OSError, subprocess.CalledProcessError, UnicodeError) as error:
        raise ValueError(f'cannot read Git manifest: git {" ".join(args)}') from error


def _blob(repo, commit, path):
    row = _git(repo, 'ls-tree', commit, '--', path).split()
    _require(len(row) == 4 and row[0] in {'100644', '100755'} and row[1] == 'blob' and row[3] == path,
             f'{path} is not a tracked regular file in {commit[:12]}')
    return row[2]


def official_suite(repo, build, arch):
    claimed = _hash(build)
    commit = _git(repo, 'rev-parse', '--verify', claimed + '^{commit}').strip()
    _require(commit.startswith(claimed), 'manifest does not resolve to the stated Git commit')
    abbrev = _git(repo, 'rev-parse', '--short=9', commit).strip()
    manifest = _git(repo, 'cat-file', 'blob', _blob(repo, commit, 'bench/sets.tsv'))
    rows = [line.split('\t') for line in manifest.splitlines() if line and not line.startswith('#')]
    matches = [row for row in rows if len(row) >= 6 and row[2] == 'score' and row[5] == arch]
    _require(len(matches) == 1, f'{arch}: expected one official score suite in {commit[:12]}')
    row = matches[0]
    _require(len(row) == 7, f'{arch}: malformed official score manifest entry')
    ident, label, _, count, file, _, context = row
    _require(re.fullmatch(r'[a-z0-9-]+-official', ident) and len(ident) <= 31 and label
             and sum(r[0] == ident for r in rows) == 1
             and file == f'data/score-{ident}.jsonl', f'{arch}: invalid official score set or file')
    count = _positive_int(count, 'suite case count')
    context = _positive_int(context, 'suite context')
    blob = _blob(repo, commit, 'bench/' + file)
    case_ids, witnesses = [], []
    seen = set()
    for n, line in enumerate(_git(repo, 'cat-file', 'blob', blob).split('\n'), 1):
        if not line and n == count + 1:
            continue
        case = _object(json.loads(line), f'{file}:{n}')
        case_id = case.get('id')
        _require(isinstance(case_id, str) and 0 < len(case_id.encode('utf-8')) <= 63
                 and '\0' not in case_id and case_id not in seen
                 and isinstance(case.get('prompt'), str)
                 and isinstance(case.get('continuation'), str) and case['continuation'],
                 f'{file}:{n}: malformed or duplicate official case')
        if arch == 'muse-spark':
            request = _object(case.get('request'), f'{case_id} official Muse request')
            _require(request.get('score_prompt_date') == MUSE_OFFICIAL_PROMPT_DATE,
                     f'{case_id}: official Muse fixture must pin prompt date {MUSE_OFFICIAL_PROMPT_DATE}')
        seen.add(case_id)
        case_ids.append(case_id)
        if 'tokenWitness' in case:
            witnesses.append(_token_witness(case['tokenWitness'], f'{file}:{n} token witness'))
    _require(len(case_ids) == count, f'{file}: manifest requires {count} cases, found {len(case_ids)}')
    _require(len(witnesses) == count or (not witnesses and arch != 'hy_v4_flash'),
             f'{file}: expected a token witness for every case')
    return Suite(commit, arch, ident, label, blob, tuple(case_ids), tuple(witnesses), context, abbrev)


def _object(value, what):
    _require(isinstance(value, dict), f'missing or invalid {what}')
    return value


def _token_witness(value, what):
    value = _object(value, what)
    _require(value.keys() == {*_TOKEN_HASH_FIELDS, 'tokens'}, f'{what}: invalid fields')
    hashes = tuple(value[field] for field in _TOKEN_HASH_FIELDS)
    count = value['tokens']
    _require(all(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest) for digest in hashes)
             and type(count) is int and count > 0, f'{what}: invalid hash or token count')
    return hashes, count


def _only(values, names, what):
    _require(values.keys() <= names, f'{what} has unexpected fields: {", ".join(sorted(values.keys() - names))}')


def _positive_int(value, what):
    if isinstance(value, str) and re.fullmatch(r'[1-9][0-9]*', value):
        value = int(value)
    _require(type(value) is int and value > 0, f'invalid {what}')
    return value


def _number(value, what, *, nonpositive=False):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    _require(valid and (value <= 0 if nonpositive else value >= 0), f'invalid {what}')
    return float(value)


_FILE_SETTINGS = {'model': 'model', 'vision': 'vision', 'spec_prefill_model': 'specPrefillModel'}
_DRAFTER_ENTRY_KEYS = frozenset({'mtp', 'mtp_model', 'mtp_draft', 'dflash', 'dspark'})
_DRAFTER_RAN_KEYS = frozenset({'drafter', 'exactSampling'})
_DRAFTER_ARGV_FLAGS = frozenset({'--mtp', '--dflash', '--dspark', '--mtp-exact-sampling'})
_DRAFTER_ARGV_VALUE_FLAGS = frozenset({'--mtp-model', '--mtp-draft'})
_CACHE_ARGV_FLAGS = frozenset({'--kv-cache-reject-different-quant'})
_CACHE_ARGV_VALUE_FLAGS = frozenset({
    '--kv-mem-cache', '--kv-mem-ceiling-mb', '--kv-mem-ceiling-bytes',
    '--ram-ceiling-mb', '--ram-ceiling-bytes',
})
_CTX_INVARIANT_SCORE_ARCHES = frozenset({'ergo'})
_OVERRIDES = {'env', 'environment', 'extra_env', 'extra_args', 'extraEnv', 'extraArgs'}
_PLACEMENT = {'role', 'layers', 'coordinator', 'listen', 'transport', 'tensor_parallel', 'tensorParallel'}
_SINGLE_LAUNCH_KEYS = {'modelId', 'ctx', 'batchedSessions', 'ssdStreaming', 'sessionsFit'}
_TENSOR_LAUNCH_KEYS = _SINGLE_LAUNCH_KEYS | {
    'role', 'coordinator', 'listen', 'tensorParallel', 'transport', 'tpWorkers', 'workers',
    'tpShares', 'tpDenseShares', 'tpPrefillShares', 'tpPrefillDenseShares',
    'tpPrefillRowsShares', 'tpWindows', 'tpRowsHome',
}


def _has_overrides(settings):
    return any(value not in (None, '') for key, value in settings.items()
               if key in _OVERRIDES or key.startswith('tp_')
               or (key.startswith('tp') and key[2:3].isupper()))


def _entry_config(text, model):
    model_id = model['id']
    label = f'{model_id}: captured registry entry'
    _require(isinstance(text, str), f'missing {label}')
    header, *lines = text.split('\n')
    _require(header == f'[{model_id}]', f'{label} has the wrong model ID')
    entry = {}
    for line in lines:
        if not line:
            continue
        key, sep, value = line.partition(' = ')
        _require(sep and key not in entry and re.fullmatch(r'[a-z_][a-z0-9_]*', key),
                 f'malformed or duplicate setting in {label}')
        entry[key] = value
    _require(entry.get('model'), f'{label} lacks a model file')
    _require(not _has_overrides(entry)
             and not any(entry.get(key) not in (None, '', False, 'false', '0') for key in _PLACEMENT),
             f'{model_id}: captured registry has injected settings or distributed placement')
    return {key: value for key, value in entry.items()
            if key not in {'rev', 'name', 'title'} | _DRAFTER_ENTRY_KEYS}


def _arg(argv, flag, required=False):
    matches = [i for i, word in enumerate(argv) if word == flag or word.startswith(flag + '=')]
    if not matches and not required:
        return None
    _require(len(matches) == 1, f'missing or repeated engine argument: {flag}')
    i = matches[0]
    _require(argv[i] == flag and i + 1 < len(argv) and not argv[i + 1].startswith('--'),
             f'missing value for {flag}')
    return argv[i + 1]


def _file_matches(configured, actual):
    return isinstance(actual, str) and actual.startswith('/') and (
        actual == configured if configured.startswith('/') else actual.endswith('/' + configured))


def official_context(model, suite):
    ctx = max(_positive_int(model.get('ctx', 131072), 'Studio model context'), suite.context + 512)
    trained = _object(model.get('gguf'), 'Studio model GGUF').get('contextLength')
    if trained:
        ctx = min(ctx, _positive_int(trained, 'trained context'))
    _require(ctx >= suite.context, f'{suite.id} does not fit the Studio model context')
    return ctx


def _clean_argv(argv, *, is_tensor=False, strip_ctx=False):
    cleaned = []
    skip = 0
    for word in argv:
        if skip > 0:
            skip -= 1
            continue
        if word in ('--port', '--memory-ceiling-mb'):
            if word == '--memory-ceiling-mb':
                ceiling = _arg(argv, word)
                if ceiling is not None:
                    _positive_int(ceiling, 'engine memory ceiling')
            skip = 1
            continue
        if strip_ctx and word == '--ctx':
            skip = 1
            continue
        if strip_ctx and word.startswith('--ctx='):
            continue
        if is_tensor and word in ('--listen', '--coordinator'):
            skip = 2
            continue
        if word in _DRAFTER_ARGV_VALUE_FLAGS or word in _CACHE_ARGV_VALUE_FLAGS:
            skip = 1
            continue
        if any(word.startswith(flag + '=') for flag in _DRAFTER_ARGV_VALUE_FLAGS | _CACHE_ARGV_VALUE_FLAGS):
            continue
        if word in _DRAFTER_ARGV_FLAGS or word in _CACHE_ARGV_FLAGS:
            continue
        if not cleaned and posixpath.basename(word) == 'ds4-server':
            cleaned.append(posixpath.join(posixpath.dirname(word), 'jucee-engine'))
            continue
        cleaned.append(word)
    return tuple(cleaned)


def _configuration(record, model, instance, suite, *, pair_machines=None):
    config = _entry_config(record.get('entry'), model)
    launch = _object(record.get('launch'), 'benchmark launch')
    is_tensor = pair_machines is not None
    _only(launch, _TENSOR_LAUNCH_KEYS if is_tensor else _SINGLE_LAUNCH_KEYS, 'benchmark launch')
    context = _positive_int(launch.get('ctx'), 'benchmark context')
    _require(launch.get('modelId') == model['id'] and type(launch.get('batchedSessions')) is int
             and launch['batchedSessions'] == 1 and context >= suite.context
             and type(instance.get('ctx')) is int and instance['ctx'] == context,
             'benchmark must run the declared model with enough context in one session')
    if 'sessionsFit' in launch:
        _positive_int(launch['sessionsFit'], 'launch sessions fit')
    if 'ssdStreaming' in launch:
        _require(launch['ssdStreaming'] is (config.get('ssd_streaming', 'false') in ('true', '1')),
                 'benchmark launch overrides registry SSD streaming')
    if is_tensor:
        workers = launch.get('workers')
        _require(launch.get('tensorParallel') is True and launch.get('role') == 'coordinator'
                 and type(launch.get('tpWorkers')) is int and launch['tpWorkers'] == len(pair_machines)
                 and isinstance(workers, list) and len(workers) == len(pair_machines) - 1
                 and all(isinstance(w, dict) and w.get('modelId') == model['id']
                         and w.get('role') == 'worker' and w.get('tensorParallel') is True for w in workers),
                 'tensor benchmark launch does not match participating machines')
    plan = record['plan']
    if plan is not None:
        plan = _object(plan, 'benchmark plan')
        machines = plan.get('machines')
        if is_tensor:
            _require(plan.get('strategy') == 'tensor' and plan.get('context') == context
                     and isinstance(machines, list) and len(machines) == len(pair_machines)
                     and any(_object(m, 'planned machine').get('nodeId') == record['summary']['ranOnNode']
                             and m.get('leads') is True for m in machines),
                     'benchmark plan is not a matching tensor pair led by Studio')
        else:
            _require(plan.get('strategy') == 'single' and plan.get('context') == context
                     and isinstance(machines, list) and len(machines) == 1
                     and _object(machines[0], 'planned machine').get('nodeId') == record['summary']['ranOnNode']
                     and machines[0].get('leads') is True, 'benchmark plan is not standalone on Studio')
    ran = _object(instance.get('ranWith'), 'actual engine settings')
    argv = instance.get('launch')
    _require(isinstance(argv, list) and argv and all(isinstance(word, str) and word for word in argv)
             and posixpath.basename(argv[0]) in ('jucee-engine', 'ds4-server'), 'missing jucee-engine argv')
    _require(type(ran.get('batchedSessions')) is int and ran['batchedSessions'] == 1
             and not _has_overrides(ran) and _arg(argv, '--batched-session') in (None, '1')
             and _arg(argv, '--ctx', required=True) == str(context),
             'actual engine settings differ in context or sessions')
    if 'ssdStreaming' in launch:
        _require(launch['ssdStreaming'] is ran.get('ssdStreaming'), 'actual SSD streaming differs from launch')
    for key, field in _FILE_SETTINGS.items():
        saved, current = config.get(key), model.get(field)
        actual = _arg(argv, '--' + key.replace('_', '-'), required=key == 'model')
        if saved or current or actual:
            _require(isinstance(current, str) and current and
                     (saved == current or saved == posixpath.basename(current)) and
                     (not actual or _file_matches(current, actual)),
                     f'captured or actual {key} file does not match the Studio registry')
            config[key] = current
    port = instance.get('port')
    _require(type(port) is int and 0 < port < 65536 and _arg(argv, '--port', required=True) == str(port),
             'actual engine arguments do not identify the benchmark instance port')
    strip_ctx = suite.arch in _CTX_INVARIANT_SCORE_ARCHES
    cleaned = _clean_argv(argv, is_tensor=is_tensor, strip_ctx=strip_ctx)
    ran_cmp = {k: v for k, v in ran.items() if k not in _DRAFTER_RAN_KEYS}
    if not is_tensor:
        return (model['id'], record['summary']['ranOnNode'], context, tuple(sorted(config.items())),
                json.dumps(ran_cmp, sort_keys=True, allow_nan=False), cleaned)
    _require(_arg(argv, '--role', required=True) == 'coordinator' and '--tensor-parallel' in argv
             and _arg(argv, '--tp-workers', required=True) == str(len(pair_machines)),
             'actual leader engine arguments do not identify tensor coordinator')
    leader_node = record['summary']['ranOnNode']
    worker_rows = []
    for machine in pair_machines:
        if machine.get('leads') is True:
            continue
        w_inst = _object(machine.get('instance'), 'worker engine snapshot')
        w_ran = _object(w_inst.get('ranWith'), 'actual worker engine settings')
        w_argv = w_inst.get('launch')
        _require(isinstance(w_argv, list) and w_argv and all(isinstance(word, str) and word for word in w_argv)
                 and posixpath.basename(w_argv[0]) == 'ds4', 'missing tensor worker ds4 argv')
        _require(type(w_inst.get('ctx')) is int and w_inst['ctx'] == context
                 and type(w_ran.get('batchedSessions')) is int and w_ran['batchedSessions'] == 1
                 and not _has_overrides(w_ran) and _arg(w_argv, '--batched-session') in (None, '1')
                 and _arg(w_argv, '--ctx', required=True) == str(context)
                 and _arg(w_argv, '--role', required=True) == 'worker' and '--tensor-parallel' in w_argv
                 and _arg(w_argv, '--tp-workers', required=True) == str(len(pair_machines)),
                 'actual worker engine settings differ from tensor benchmark')
        if 'ssdStreaming' in launch:
            _require(launch['ssdStreaming'] is w_ran.get('ssdStreaming'),
                     'actual worker SSD streaming differs from launch')
        w_model = _arg(w_argv, '--model', required=True)
        _require(_file_matches(posixpath.basename(model['model']), w_model),
                 'actual worker model file does not match the Studio registry')
        rank = _positive_int(_arg(w_argv, '--tp-rank', required=True), 'worker TP rank')
        w_ran_cmp = {k: v for k, v in w_ran.items() if k not in _DRAFTER_RAN_KEYS}
        worker_rows.append((rank, machine['nodeId'], w_ran_cmp, _clean_argv(w_argv, is_tensor=True, strip_ctx=strip_ctx)))
    worker_rows.sort(key=lambda item: (item[0], item[1]))
    nodes_key = ','.join([leader_node, *(item[1] for item in worker_rows)])
    all_ran = [ran_cmp, *(item[2] for item in worker_rows)]
    all_argv = (cleaned, *(item[3] for item in worker_rows))
    return (model['id'], nodes_key, context, tuple(sorted(config.items())),
            json.dumps(all_ran, sort_keys=True, allow_nan=False), all_argv)


def _moments(values):
    n = len(values)
    scale = max(map(abs, values))
    if not scale:
        return 0.0, 0.0
    mean = math.fsum(v / scale for v in values) / n
    spread = math.fsum((v / scale - mean) ** 2 for v in values) / n
    return mean * scale, math.sqrt(spread / n) * scale


def _reported(value, expected, what, rounding):
    value = _number(value, what)
    _require(abs(value - expected) <= rounding + 1e-12 * abs(expected),
             f'{what}: reported {value:g}, recomputed {expected:g}')


def _allowed_nodes(studio_node):
    if isinstance(studio_node, str):
        return {studio_node} if studio_node else set()
    if isinstance(studio_node, (set, frozenset, list, tuple)):
        return {n for n in studio_node if isinstance(n, str) and n}
    return set()


def read_score(record, model, suite, studio_node, *, allow_pair=False):
    record = _object(record, 'full benchmark detail')
    model = _object(model, 'Studio model row')
    _require({'summary', 'tests', 'machines', 'launch', 'plan', 'entry', 'items'} <= record.keys(),
             'incomplete benchmark detail')
    model_id, file = model.get('id'), model.get('model')
    _require(isinstance(model_id, str) and model_id and isinstance(file, str) and file
             and model.get('onDisk') is True and not model.get('sliced') and not model.get('blend')
             and _object(model.get('gguf'), 'Studio model GGUF').get('arch') == suite.arch,
             'Studio registry does not identify the standalone model file and suite architecture')
    summary = _object(record.get('summary'), 'benchmark summary')
    ident = summary.get('id')
    _require(isinstance(ident, str) and re.fullmatch(r'[A-Za-z0-9-]{1,40}', ident), 'invalid benchmark ID')
    start = _number(summary.get('startedAt'), 'benchmark start time')
    end = _number(summary.get('finishedAt'), 'benchmark finish time')
    _require(0 < start < end and summary.get('status') == 'done' and 'error' in summary
             and summary['error'] is None, f'benchmark {ident} did not successfully finish')
    strategy = summary.get('strategy')
    is_tensor = allow_pair and strategy == 'tensor'
    allowed_nodes = _allowed_nodes(studio_node)
    ran_node = summary.get('ranOnNode')
    _require(bool(allowed_nodes) and isinstance(ran_node, str) and ran_node in allowed_nodes
             and summary.get('modelId') == model_id and (strategy == 'single' or is_tensor)
             and 'blend' in summary and summary['blend'] is None and summary.get('decodeLeader') is False
             and summary.get('promptScheme') == 'exact',
             f'benchmark {ident} is not a {"Studio-led tensor or standalone" if allow_pair else "standalone Studio"} run')
    machines = record.get('machines')
    if is_tensor:
        _require(isinstance(machines, list) and len(machines) >= 2, 'tensor benchmark did not run across multiple machines')
        leaders = [m for m in machines if isinstance(m, dict) and m.get('leads') is True]
        _require(len(leaders) == 1, 'tensor benchmark must have one leading machine')
        machine = _object(leaders[0], 'Studio machine snapshot')
        _require(machine.get('nodeId') == ran_node
                 and _object(machine.get('node'), 'machine node snapshot').get('nodeId') == ran_node,
                 'tensor benchmark leader is not Studio')
        leader_run = _object(machine.get('instance'), 'actual engine snapshot').get('runId')
        _require(isinstance(leader_run, str) and leader_run, f'benchmark {ident} has no leader runId')
        seen_nodes = set()
        for peer in machines:
            peer = _object(peer, 'tensor machine snapshot')
            nid = peer.get('nodeId')
            _require(isinstance(nid, str) and nid and nid not in seen_nodes
                     and _object(peer.get('node'), 'machine node snapshot').get('nodeId') == nid,
                     'tensor benchmark has missing or duplicate machine node snapshot')
            seen_nodes.add(nid)
            tp = _object(peer.get('tp'), 'tensor machine TP snapshot')
            _require(tp.get('enabled') is True and tp.get('failed') is False,
                     f'benchmark {ident} did not complete healthy tensor parallelism on {nid}')
            build = _object(peer.get('build'), 'machine build snapshot')
            git = build.get('git')
            _require(isinstance(git, str) and git.startswith('jucee-supervisor-')
                     and _same_build(git, suite) and ('app' not in build or _same_build(build['app'], suite)),
                     f'benchmark {ident} was not run on clean build {suite.build[:12]}')
            inst = _object(peer.get('instance'), 'actual engine snapshot')
            want_role = 'coordinator' if peer is machine else 'worker'
            _require(inst.get('benchmark') == ident and inst.get('modelId') == model_id
                     and inst.get('state') == 'ready' and inst.get('runId') == leader_run
                     and inst.get('role') == want_role and 'layers' in inst and inst['layers'] is None
                     and inst.get('tensorParallel') is True
                     and all(inst.get(k) is False for k in ('helper', 'decodeLeader'))
                     and not inst.get('ranks')
                     and not any(inst.get(k) for k in ('env', 'environment', 'extraEnv', 'extraArgs', 'settings')),
                     f'benchmark {ident} has no matching tensor engine run')
        instance = machine['instance']
        config = _configuration(record, model, instance, suite, pair_machines=machines)
    else:
        _require(isinstance(machines, list) and len(machines) == 1, 'benchmark did not run on one machine')
        machine = _object(machines[0], 'Studio machine snapshot')
        _require(machine.get('nodeId') == ran_node and machine.get('leads') is True
                 and _object(machine.get('node'), 'machine node snapshot').get('nodeId') == ran_node
                 and not machine.get('tp'), 'benchmark leader is not standalone Studio')
        build = _object(machine.get('build'), 'machine build snapshot')
        git = build.get('git')
        _require(isinstance(git, str) and git.startswith('jucee-supervisor-')
                 and _same_build(git, suite) and ('app' not in build or _same_build(build['app'], suite)),
                 f'benchmark {ident} was not run on clean build {suite.build[:12]}')
        instance = _object(machine.get('instance'), 'actual engine snapshot')
        _require(instance.get('benchmark') == ident and instance.get('modelId') == model_id
                 and instance.get('state') == 'ready' and isinstance(instance.get('runId'), str) and instance['runId']
                 and all(k in instance and instance[k] is None for k in ('role', 'layers'))
                 and all(instance.get(k) is False for k in ('tensorParallel', 'helper', 'decodeLeader'))
                 and not instance.get('ranks')
                 and not any(instance.get(k) for k in ('env', 'environment', 'extraEnv', 'extraArgs', 'settings')),
                 f'benchmark {ident} has no matching standalone engine run')
        config = _configuration(record, model, instance, suite)
    count = len(suite.case_ids)
    tests = _object(record.get('tests'), 'benchmark test selection')
    intel = _object(tests.get('intelligence'), 'benchmark intelligence selection')
    sets = _object(intel.get('sets'), 'benchmark set selection')
    _require('performance' in tests and tests['performance'] is None
             and summary.get('performance') == [] and not summary.get('atOnce')
             and intel.get('thinking') is False
             and sets.keys() == {suite.id} and type(sets[suite.id]) is int and sets[suite.id] == count,
             f'benchmark must select the complete {suite.id} official score set alone ({count} cases)')
    intel = summary.get('intelligence')
    items = _object(record.get('items'), 'benchmark result items')
    _require(isinstance(intel, list) and len(intel) == 1 and items.keys() == {suite.id},
             f'benchmark has no complete {suite.id} per-token result')
    row = _object(intel[0], 'official score summary')
    _require(row.get('set') == suite.id and row.get('kind') == 'score'
             and all(type(row.get(k)) is int and row[k] == count for k in ('asked', 'of')),
             f'benchmark does not report all {count} {suite.id} cases')
    items = items[suite.id]
    _require(isinstance(items, list) and len(items) == count,
             f'benchmark contains the wrong number of {suite.id} score cases')
    cases = []
    all_nll = []
    for index, (case_id, item) in enumerate(zip(suite.case_ids, items)):
        item = _object(item, f'score case {case_id}')
        _require(item.get('id') == case_id, f'expected official case {case_id}, found {item.get("id")!r}')
        if suite.arch == 'muse-spark':
            _require(item.get('promptDate') == MUSE_OFFICIAL_PROMPT_DATE,
                     f'{case_id}: engine did not attest official Muse prompt date {MUSE_OFFICIAL_PROMPT_DATE}')
        if suite.token_witnesses:
            hashes, expected_tokens = suite.token_witnesses[index]
            for field, digest in zip(_TOKEN_HASH_FIELDS, hashes):
                _require(item.get(field) == digest, f'{case_id}: {field} differs from official token witness')
            _require(type(item.get('tokens')) is int and item['tokens'] == expected_tokens,
                     f'{case_id}: token count differs from official token witness')
        lp = item.get('lp')
        _require(isinstance(lp, list) and lp and type(item.get('tokens')) is int and item['tokens'] == len(lp),
                 f'{case_id}: incomplete per-token logprobs')
        values = tuple(-_number(v, f'{case_id} logprob', nonpositive=True) for v in lp)
        _reported(item.get('meanNll'), _moments(values)[0], f'{case_id} mean NLL', 1e-6)
        cases.append(values)
        all_nll.extend(values)
    n = len(all_nll)
    _require(n and type(row.get('tokens')) is int and row['tokens'] == n, 'incorrect score token total')
    mean, se = _moments(all_nll)
    _reported(row.get('meanNll'), mean, 'official score mean NLL', 5e-7)
    _reported(row.get('standardError'), se, 'official score standard error', 5e-7)
    return Score(ident, suite.build, suite, start, end, mean, se, config, tuple(cases), n)


def _config_ctx(config):
    return config[2] if isinstance(config, tuple) and len(config) == 6 and type(config[2]) is int else None


def _ctx_match_allowed(expected_ctx, actual_ctx, arch, min_ctx, max_ctx=None):
    if arch not in _CTX_INVARIANT_SCORE_ARCHES:
        return False
    if type(expected_ctx) is not int or type(actual_ctx) is not int or type(min_ctx) is not int or min_ctx <= 0:
        return False
    upper = expected_ctx if max_ctx is None else max_ctx
    if type(upper) is not int:
        return False
    return min_ctx <= expected_ctx <= upper and min_ctx <= actual_ctx <= upper


def _node_match_allowed(expected_node, actual_node, equivalent_nodes):
    if expected_node == actual_node:
        return True
    if not equivalent_nodes or not isinstance(expected_node, str) or not isinstance(actual_node, str):
        return False
    if ',' in expected_node or ',' in actual_node:
        return False
    return expected_node in equivalent_nodes and actual_node in equivalent_nodes


def config_diff(expected, actual, *, arch=None, min_ctx=None, max_ctx=None, equivalent_nodes=None):
    if not isinstance(expected, tuple) or not isinstance(actual, tuple) or len(expected) != 6 or len(actual) != 6:
        return '' if expected == actual else 'configuration tuple differs'
    if expected == actual:
        if min_ctx is not None and (type(actual[2]) is not int or actual[2] < min_ctx):
            return f'ctx: {actual[2]} < suite {min_ctx}'
        if max_ctx is not None and (type(max_ctx) is not int or type(actual[2]) is not int or actual[2] > max_ctx):
            return f'ctx: {actual[2]} > {max_ctx}'
        return ''
    diffs = []
    if expected[0] != actual[0]:
        diffs.append(f'model: {expected[0]} != {actual[0]}')
    if expected[1] != actual[1] and not _node_match_allowed(expected[1], actual[1], equivalent_nodes):
        diffs.append(f'node: {expected[1]} != {actual[1]}')
    if expected[2] != actual[2]:
        if not _ctx_match_allowed(expected[2], actual[2], arch, min_ctx, max_ctx):
            diffs.append(f'ctx: {expected[2]} != {actual[2]}')
    elif min_ctx is not None and (type(actual[2]) is not int or actual[2] < min_ctx):
        diffs.append(f'ctx: {actual[2]} < suite {min_ctx}')
    elif max_ctx is not None and (type(max_ctx) is not int or type(actual[2]) is not int or actual[2] > max_ctx):
        diffs.append(f'ctx: {actual[2]} > {max_ctx}')
    if expected[3] != actual[3]:
        ea, eb = dict(expected[3]), dict(actual[3])
        for key in sorted(ea.keys() | eb.keys()):
            if ea.get(key) != eb.get(key):
                diffs.append(f'entry {key}: {ea.get(key)!r} != {eb.get(key)!r}')
    if expected[4] != actual[4]:
        diffs.append(f'ran: {expected[4]} != {actual[4]}')
    if expected[5] != actual[5]:
        diffs.append('argv differs')
    return '; '.join(diffs)


def compare(anchor, previous, candidate, mode, *, equivalent_nodes=None):
    _require(mode in ('exact', 'budget'), f'unknown quality comparison mode: {mode!r}')
    anchor_ctx = _config_ctx(anchor.config)
    for label, baseline in (('anchor', anchor), ('previous', previous)):
        arch = candidate.suite.arch if baseline.suite.key == candidate.suite.key else None
        max_ctx = anchor_ctx if label == 'previous' else None
        diff = config_diff(
            baseline.config,
            candidate.config,
            arch=arch,
            min_ctx=candidate.suite.context,
            max_ctx=max_ctx,
            equivalent_nodes=equivalent_nodes,
        )
        _require(not diff, f'{label} and candidate model or configuration differ ({diff})')
        _require(baseline.suite.key == candidate.suite.key, f'{label} and candidate official suite pins differ')
        _require(len(baseline.cases) == len(candidate.cases) and
                 all(len(a) == len(b) for a, b in zip(baseline.cases, candidate.cases)),
                 f'{label} and candidate per-case token counts differ')
    for label, score in (('anchor', anchor), ('previous', previous), ('candidate', candidate)):
        print(f'{label} {score.id} ({score.build[:12]}): {score.suite.id}, {score.tokens} tokens, '
              f'mean NLL {score.mean:.9g}, SE {score.standard_error:.9g}', flush=True)
    cand_ctx = _config_ctx(candidate.config)
    ctx_diffs = []
    if cand_ctx is not None:
        for label, baseline in (('anchor', anchor), ('previous', previous)):
            base_ctx = _config_ctx(baseline.config)
            if base_ctx is not None and cand_ctx != base_ctx:
                op = '<' if cand_ctx < base_ctx else '>'
                ctx_diffs.append(f'{op} {label} ctx {base_ctx}')
    if ctx_diffs:
        print(
            f'note: {candidate.suite.arch} candidate ran at launch ctx {cand_ctx} '
            f'({", ".join(ctx_diffs)}; suite requires >= {candidate.suite.context})',
            flush=True,
        )
    if mode == 'exact':
        for ident, before, after in zip(candidate.suite.case_ids, previous.cases, candidate.cases):
            for index, (a, b) in enumerate(zip(before, after), 1):
                _require(a == b, f'exact score changed at {ident} token {index}: logprob {-a:.9g} -> {-b:.9g}')
        print('exact: every reported token logprob equals the previous build', flush=True)
        return
    _require(candidate.tokens > 1, 'quality budget needs at least two paired tokens')
    failures = []
    for label, baseline, fraction in (('previous', previous, .01), ('anchor', anchor, .03)):
        _require(baseline.mean > 0, f'{label} mean NLL is zero: relative quality budget is undefined')
        deltas = [new - old for a, b in zip(baseline.cases, candidate.cases) for old, new in zip(a, b)]
        shift, se = _moments(deltas)
        se *= math.sqrt(candidate.tokens / (candidate.tokens - 1))
        lo, hi = shift - 2 * se, shift + 2 * se
        limit = baseline.mean * fraction
        print(f'{label}: paired ΔNLL {shift:+.9g}, SE {se:.9g}, '
              f'2 SE interval [{lo:+.9g}, {hi:+.9g}], limit {limit:+.9g} ({fraction:.0%})', flush=True)
        if lo > limit:
            failures.append(f'{label} quality regression exceeds {fraction:.0%} budget')
        elif hi >= limit:
            failures.append(f'{label} quality comparison inconclusive at {fraction:.0%} budget')
    _require(not failures, '; '.join(failures))
