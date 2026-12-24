const fs = require('fs');
const path = require('path');
const http = require('http');
const { spawnSync } = require('child_process');

function jsdomNodeModules() {
  const local = path.join(__dirname, 'node_modules');
  if (fs.existsSync(path.join(local, 'jsdom'))) return local;
  const git = spawnSync('git', ['-C', __dirname, 'rev-parse', '--path-format=absolute', '--git-common-dir'],
    { encoding: 'utf8' });
  if (git.status !== 0) return local;
  const shared = path.join(path.dirname(git.stdout.trim()), 'tests', 'node_modules');
  if (fs.existsSync(path.join(shared, 'jsdom'))) return shared;
  return local;
}

const jsdomDir = jsdomNodeModules();
if (module.paths[0] !== jsdomDir) module.paths.unshift(jsdomDir);
const { JSDOM, VirtualConsole } = require('jsdom');
let win = null;

const DIR = path.join(__dirname, '..', 'console');
const MODE = process.argv[2] || '--fixtures';
const LIVE = (MODE === '--fixtures' || MODE === '--nomodel') ? null : process.argv[3];
if (MODE !== '--fixtures' && MODE !== '--nomodel' && !LIVE) {
  console.error('usage: console_ui_test.js --fixtures | --nomodel | --live <url> | --plain <url> | --readonly <url>');
  process.exit(2);
}
const PLAIN = MODE === '--plain';
const NOMODEL = MODE === '--nomodel';
const LEGACY = MODE === '--legacy';
const READONLY = MODE === '--readonly';
const SPEED = (() => {
  const v = Number(process.env.DS4_TEST_SPEED || '1');
  return Number.isFinite(v) && v > 0 && v <= 1 ? v : 1;
})();
const QUERY = (MODE === '--fixtures' || NOMODEL ? 'mock=1&' : '')
  + (NOMODEL ? 'tab=topology&' : 'tab=models&')
  + 'poll=' + Math.max(50, Math.round(500 * SPEED));

let pass = 0, fail = 0;
let suite = '*';
const failedSuites = new Set();
const ok = (name, cond, extra) => {
  if (cond) { pass++; console.log('  ok    ' + name); }
  else { fail++; failedSuites.add(suite); console.log('  FAIL  ' + name + (extra ? '  ' + extra : '')); }
};

function recordFailed(suites) {
  const file = process.env.CONSOLE_UI_RECORD;
  if (!file || !suites.length) return;
  fs.appendFileSync(file, suites.map((s) => MODE.slice(2) + ' ' + s + '\n').join(''));
}

function finish() {
  console.log('\n' + pass + ' passed, ' + fail + ' failed');
  recordFailed(fail ? [...failedSuites] : []);
  process.exit(fail ? 1 : 0);
}

let doc;
const bodyText = () => {
  if (!doc) return '';
  const clone = doc.body.cloneNode(true);
  clone.querySelectorAll('script, style').forEach((n) => n.remove());
  return clone.textContent.replace(/\s+/g, ' ');
};
const has = (name, needle) => ok(name + ' contains ' + JSON.stringify(needle),
  bodyText().includes(needle), bodyText().slice(0, 400));
const $ = (sel) => win.document.querySelector(sel);
const $$ = (sel) => Array.from(win.document.querySelectorAll(sel));
const liveDoc = () => { doc = win.document; return doc; };
const rows = () => $$('#models-table tbody tr')
  .filter((r) => !r.querySelector('td.empty'));
const rowWith = (text) => rows().find((r) => r.dataset.modelId === text)
  || rows().find((r) => r.textContent.includes(text));

const setPlacement = (mode) => {
  const btn = win.document.querySelector('#placement [data-placement="' + mode + '"]');
  if (btn) btn.click();
  return !!btn;
};
const leadHere = async () => {
  const doc = win.document;
  const back = doc.querySelector('.rail-btn[aria-selected="true"]');
  doc.getElementById('tab-topology').click();
  await new Promise((r) => setTimeout(r, 500));
  const selfNode = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'supervisor.json'), 'utf8')).nodeId;
  const here = Array.from(doc.querySelectorAll('#topo-graph .topo-node'))
    .find((g) => g.dataset.node === selfNode);
  if (here) pressToLead(win, here);
  await new Promise((r) => setTimeout(r, 400));
  if (back && back.id !== 'tab-topology') back.click();
  await new Promise((r) => setTimeout(r, 400));
};
const runsRows = () => {
  const more = win.document.getElementById('model-runs');
  if (!more || more.hidden) return [];
  if (win.document.getElementById('model-runs-pop').hidden) more.click();
  return Array.from(win.document.querySelectorAll('#model-runs-pop .runs-row'));
};
const runStopFor = (re) => {
  const row = runsRows().find((r) => re.test(r.textContent));
  return row ? row.querySelector('button.runs-stop') : null;
};
const closeRuns = () => {
  const pop = win.document.getElementById('model-runs-pop');
  if (pop && !pop.hidden) win.document.getElementById('model-runs').click();
};
const rings = () => $$('#topo-graph .topo-node');
const ringFor = (name) => rings().find((r) => {
  const label = r.querySelector('.topo-name');
  return label && label.textContent.replace(/\u2026$/, '') === name;
});
const ringNames = () => rings()
  .map((r) => ((r.querySelector('.topo-name') || {}).textContent || '').trim());

const errors = [];

const dialogOpens = [];
const proxyState = { stateFetches: 0, supervisorDown: false };
function proxyFetch(url, opts) {
  return new Promise((resolve, reject) => {
    const target = new URL(String(url).replace(/^http:\/\/localhost\//, LIVE), LIVE);
    if (target.pathname === '/state') proxyState.stateFetches++;
    if (target.pathname === '/supervisor' && proxyState.supervisorDown) {
      reject(new TypeError('Failed to fetch'));
      return;
    }
    const req = http.request({
      hostname: target.hostname, port: target.port, path: target.pathname + target.search,
      method: (opts && opts.method) || 'GET',
      agent: false,
      headers: Object.assign({}, (opts && opts.headers) || {},
        opts && opts.body ? { 'Content-Length': Buffer.byteLength(opts.body) } : {}),
    }, (res) => {
      let body = '';
      res.setEncoding('utf8');
      res.on('data', (c) => { body += c; });
      res.on('end', () => resolve({
        ok: res.statusCode >= 200 && res.statusCode < 300,
        status: res.statusCode,
        text: async () => body,
      }));
    });
    req.on('error', (e) => resolve({ ok: false, status: 0, text: async () => String(e) }));
    if (opts && opts.body) req.write(opts.body);
    req.end();
  });
}

function fixtureStreamTarget(gguf, arch) {
  const file = arch === 'deepseek41' ? 'ds41_graph_bytes.json' : 'dsv4_graph_bytes.json';
  const { shape } = JSON.parse(fs.readFileSync(path.join(__dirname, file), 'utf8'));
  const blockCount = shape.num_hidden_layers || shape.block_count;
  const bytes = (n) => Array(blockCount).fill(n * 1024 ** 2);
  return {
    ...gguf, arch, shape, blockCount, expertCount: shape.expert_count, pageBytes: 16384,
    layerStreamBytes: bytes(80), layerNarrowBytes: bytes(32), layerExpertSlotBytes: bytes(8),
    streamEmbedBytes: 640 * 1024 ** 2, streamHeadBytes: 640 * 1024 ** 2,
  };
}

const fixture = {
  instance: JSON.parse(fs.readFileSync(path.join(DIR, 'mock/supervisor.json'), 'utf8')).instance,
  models: JSON.parse(fs.readFileSync(path.join(DIR, 'mock/models.json'), 'utf8')),
  catalog: JSON.parse(fs.readFileSync(path.join(DIR, 'mock/catalog.json'), 'utf8')),
  dl: { state: 'idle', active: false, id: null, percent: null, stage: null,
        error: null, exitCode: null, registered: false, seconds: 0,
        paused: false, bytesPerSecond: null, have: 0, total: 0,
        directory: '/Volumes/Models/gguf' },
  dlStep: 0,
  dlFails: false,
  catalogReads: 0,
  chatMode: 'ok',
  chatHoldAfter: null,
  chatRelease: null,
  lastChatPath: null,
  chatWait: 0,
  runError: null,
  consoleVersion: 'fixture-build',
  seedBlend: null,
  seedChat: null,
  logs: {
    node: 'c3db55a17267f12d', name: 'macbook', path: '~/.jucee/supervisor.log',
    bytes: 4096, runOffset: 1024, truncated: false, all: false,
    text: 'old run: metal backend unavailable\n'
        + 'ds4: Metal device Apple M5 Max, 128.00 GiB RAM\n'
        + 'ds4: metal backend initialized for graph diagnostics\n'
        + 'jucee-engine: listening on http://127.0.0.1:8000\n',
  },
  peers: JSON.parse(fs.readFileSync(path.join(DIR, 'mock/peers.json'), 'utf8')),
  localBuild: null,
  workers: null,
  lastInstanceBody: null,
  holdPeerStop: false,
  state: null,
  logFetches: 0,
  lastModelsBody: null,
  lastTokenBody: null,
  lastPauseBody: null,
  lastPullStop: null,
  lastPullDelete: false,
  removeCalls: [],
  pull: null,
  engine: null,
  lastEngineBody: null,
  down: false,
  scan: JSON.parse(fs.readFileSync(path.join(DIR, 'mock/scan.json'), 'utf8')),
};
const fixtureFlash = fixture.models.models.find((row) => row.id === 'deepseek-v4-flash');
fixtureFlash.gguf = fixtureStreamTarget(fixtureFlash.gguf, 'deepseek4');
const fixtureWorkingSets = { '9f1c02e7aa34b8d1': 27, 'a41e07c9d5b2803f': 96 };
for (const peer of fixture.peers.peers) {
  const host = peer.probe?.supervisor?.host;
  const gib = fixtureWorkingSets[peer.nodeId];
  if (host && gib) host.workingSetBytes = gib * 1024 ** 3;
}
const planner = { port: 0, proc: null, dir: null };
function pressToLead(win, ring) {
  const lit = win.document.querySelector('#placement [aria-checked="true"]');
  const single = !lit || lit.dataset.placement === 'single' || lit.hidden;
  ring.dispatchEvent(single
    ? new win.MouseEvent('click', { bubbles: true })
    : new win.MouseEvent('contextmenu', { bubbles: true, cancelable: true }));
}

function freePort() {
  return new Promise((resolve, reject) => {
    const srv = require('net').createServer();
    srv.listen(0, '127.0.0.1', () => { const port = srv.address().port; srv.close(() => resolve(port)); });
    srv.on('error', reject);
  });
}
function plannerPost(route, body) {
  return new Promise((resolve) => {
    const data = JSON.stringify(body);
    const req = http.request({ hostname: '127.0.0.1', port: planner.port, path: route, method: 'POST', agent: false,
      headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(data),
                 Connection: 'close' } }, (res) => {
      let text = '';
      res.setEncoding('utf8');
      res.on('data', (c) => { text += c; });
      res.on('end', () => resolve({ status: res.statusCode, text }));
    });
    req.setTimeout(5000, () => {
      console.log('  (a plan did not answer in 5 s: ' + data.length + ' bytes asked)');
      req.destroy();
      resolve({ status: 504, text: '{"error":{"message":"the plan did not answer"}}' });
    });
    req.on('error', (e) => resolve({ status: 0, text: String(e) }));
    req.end(data);
  });
}
async function startPlanner() {
  const bin = process.env.DS4_PLANNER_BIN || path.join(__dirname, 'c_supervisor.sh');
  planner.dir = fs.mkdtempSync(path.join(require('os').tmpdir(), 'ds4-planner.'));
  fs.mkdirSync(path.join(planner.dir, 'models'));
  fs.writeFileSync(path.join(planner.dir, 'models.ini'), '');
  const child = path.join(planner.dir, 'fake_child.sh');
  fs.writeFileSync(child, '#!/bin/sh\nexec python3 "' + path.join(__dirname, 'fake_model_server.py') + '" "$@"\n');
  fs.chmodSync(child, 0o755);
  planner.port = await freePort();
  planner.proc = require('child_process').spawn(bin, ['--supervise', '--no-peers', '--self', child,
    '--models-dir', path.join(planner.dir, 'models'), '--registry', path.join(planner.dir, 'models.ini'),
    '--log', path.join(planner.dir, 'supervisor.log'), '--dashboard-dir', DIR,
    '--host', '127.0.0.1', '--port', String(planner.port)],
  { env: Object.assign({}, process.env, { HOME: planner.dir }), stdio: 'ignore' });
  process.on('exit', () => {
    try { planner.proc.kill(); } catch (e) { }
    try { fs.rmSync(planner.dir, { recursive: true, force: true }); } catch (e) { }
  });
  for (let i = 0; i < 300; i++) {
    const up = await new Promise((resolve) => {
      const req = http.get({ hostname: '127.0.0.1', port: planner.port, path: '/health', agent: false },
        (res) => { res.resume(); resolve(res.statusCode > 0); });
      req.on('error', () => resolve(false));
    });
    if (up) return;
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error('the planner supervisor did not start (' + bin + ')');
}
function planFetch(text, send) {
  const asked = planAnswered(text, send);
  plansInFlight.add(asked);
  asked.finally(() => plansInFlight.delete(asked));
  return asked;
}
async function planAnswered(text, send) {
  const body = JSON.parse(text || '{}');
  if (body.world) body.world.tensorShares = fixture.tensorShares || null;
  if (fixture.planLog && body.failover) fixture.planLog.push('launch asked: ' + body.model);
  if (fixture.planOverride) {
    const custom = fixture.planOverride(body);
    if (custom) {
      const replyText = JSON.stringify(custom);
      if (!body.preview && !body.bench) {
        fixture.lastPlan = replyText;
        fixture.lastPlanBody = text;
      }
      if (fixture.observePlanReply) fixture.observePlanReply(body, custom);
      return send(200, replyText);
    }
  }
  const began = Date.now();
  const answer = await plannerPost('/plan', body);
  const gate = fixture.planGate?.(body);
  if (gate) await gate;
  if (fixture.planLog && body.auto) fixture.planLog.push('auto answered: ' + body.model);
  if (Date.now() - began > 1000) {
    const asked = Object.assign({}, body);
    delete asked.world;
    console.log('  (a plan took ' + (Date.now() - began) + ' ms: ' + JSON.stringify(asked).slice(0, 300) + ')');
  }
  if (answer.status !== 200) return send(answer.status || 503, answer.text);
  if (!body.preview && !body.bench) {
    fixture.lastPlan = answer.text;
    fixture.lastPlanBody = text;
  }
  try {
    const reply = JSON.parse(answer.text);
    if (fixture.observePlanReply) fixture.observePlanReply(body, reply);
    const asked = reply.tensorAsks;
    if (Array.isArray(asked) && asked.length) fixture.tensorAsks = (fixture.tensorAsks || []).concat(asked);
  } catch (e) { }
  return send(200, answer.text);
}

function fixtureFetch(url, opts) {
  const direct = /^https?:\/\/([^/]+)\//.exec(String(url));
  if (direct && !/^(localhost|127\.0\.0\.1)(:|$)/.test(direct[1])) (fixture.directReads = fixture.directReads || []).push(String(url));
  const p = String(url).replace(/^https?:\/\/[^/]+\//, '').replace(/^mock\//, '');
  const method = ((opts && opts.method) || 'GET').toUpperCase();
  if (fixture.down) return Promise.reject(new TypeError('Failed to fetch'));
  const send = (status, body) => Promise.resolve({
    ok: status < 300, status, text: async () => (typeof body === 'string' ? body : JSON.stringify(body)),
  });
  if (p === 'login' && method === 'POST') {
    const sent = JSON.parse((opts && opts.body) || '{}');
    fixture.lastLogin = sent;
    if (sent.key !== 'a'.repeat(64)) {
      return send(401, { error: { type: 'wrong_key', code: 'wrong_key', message: 'that is not this cluster\u2019s API key' } });
    }
    fixture.loginRequired = false;
    return send(200, { ok: true });
  }
  if (fixture.loginRequired) {
    fixture.loginAsked = (fixture.loginAsked || 0) + 1;
    (fixture.loginPaths = fixture.loginPaths || []).push(method + ' ' + p);
    return send(401, { error: { type: 'login_required', code: 'login_required',
      message: 'this Jucee is in a cluster: log in with its API key, or send it as Authorization: Bearer' } });
  }
  if (p === 'cluster/apikey' && method === 'DELETE') {
    fixture.apiKeyRemoved = (fixture.apiKeyRemoved || 0) + 1;
    fixture.apiKey = '';
    return send(200, { ok: true, told: 1, others: 1 });
  }
  if (p === 'cluster/apikey/set' && method === 'POST') {
    const sent = JSON.parse((opts && opts.body) || '{}');
    fixture.apiKeySet = sent.key;
    fixture.apiKey = sent.key;
    return send(200, { apiKey: sent.key, own: true, madeCluster: false, told: 1, others: 1 });
  }
  if (p === 'cluster/apikey') {
    return fixture.apiKey === '' ? send(404, { error: { type: 'not_in_cluster', code: 'not_in_cluster', message: 'this Jucee is in no cluster' } })
      : send(200, { apiKey: fixture.apiKey || 'k7m2-x9pd-hw3r-4qvt', own: !!fixture.apiKeySet });
  }
  if (p === 'cluster/apikey/new' && method === 'POST') {
    fixture.apiKeyNew = (fixture.apiKeyNew || 0) + 1;
    fixture.apiKey = 'n3w0-k3y0-0000-000' + fixture.apiKeyNew;
    return send(200, { apiKey: fixture.apiKey, told: 1, others: 1 });
  }
  if (p === 'cluster/login-link') return send(200, { link: '1999999999.' + 'c'.repeat(64) });
  if (p === 'plan' && method === 'POST') {
    const answer = () => planFetch(opts && opts.body, send);
    return fixture.planHold ? fixture.planHold.then(answer) : answer();
  }
  const abortError = () => {
    const e = new Error('The operation was aborted.');
    e.name = 'AbortError';
    return e;
  };
  const stream = (status, chunks, waitMs) => {
    const signal = opts && opts.signal;
    if (signal && signal.aborted) return Promise.reject(abortError());
    return Promise.resolve({
      ok: status < 300,
      status,
      body: {
        getReader() {
          let i = 0;
          return {
            read: async () => {
              if (signal && signal.aborted) throw abortError();
              const raceAbort = (p) => (!signal ? p : new Promise((resolve, reject) => {
                const onAbort = () => { fixture.chatRelease = null; reject(abortError()); };
                if (signal.aborted) { onAbort(); return; }
                signal.addEventListener('abort', onAbort, { once: true });
                p.then((v) => { signal.removeEventListener('abort', onAbort); resolve(v); },
                  (err) => { signal.removeEventListener('abort', onAbort); reject(err); });
              }));
              if (i === 0 && waitMs) {
                await raceAbort(new Promise((r) => setTimeout(r, Math.max(1, Math.round(waitMs * SPEED)))));
              }
              if (fixture.chatHoldAfter !== null && i >= fixture.chatHoldAfter) {
                await raceAbort(new Promise((r) => {
                  fixture.chatRelease = () => { fixture.chatRelease = null; r(); };
                }));
              }
              if (signal && signal.aborted) throw abortError();
              return i < chunks.length
                ? { done: false, value: new TextEncoder().encode(chunks[i++]) }
                : { done: true };
            },
          };
        },
      },
      text: async () => chunks.join(''),
    });
  };
  const read = (name) => fs.readFileSync(path.join(DIR, 'mock', name), 'utf8');
  {
    const live = /^bench\/results\/([^/?]+)\/(export|share)(?:\?.*)?$/.exec(p);
    const mocked = /^bench-(export|share)\.json\?(.*)$/.exec(p);
    if (live || mocked) {
      const action = live ? live[2] : mocked[1];
      const id = live ? decodeURIComponent(live[1])
        : decodeURIComponent((/(?:^|&)id=([^&]*)/.exec(mocked[2]) || [])[1] || '');
      const sent = opts && opts.body ? JSON.parse(opts.body) : null;
      const type = opts && opts.headers ? opts.headers['Content-Type'] || '' : '';
      if (action === 'share') {
        (fixture.shareSends = fixture.shareSends || []).push({ id, url: p, method, type, body: sent });
        const a = fixture.shareAnswer
          || { status: 200, body: { code: 201, id: 'abcdefgh23', link: 'https://jucee.ai/benchmarks/#run=abcdefgh23' } };
        if (a.throws) return Promise.reject(new TypeError('Failed to fetch'));
        if (a.hold) return a.hold.then(() => send(a.status, a.body));
        return send(a.status, a.body);
      }
      (fixture.exportAsks = fixture.exportAsks || []).push({ id, url: p, method, body: sent });
      if (fixture.exportRefusal) return send(fixture.exportRefusal.status, fixture.exportRefusal.body);
      const doc = JSON.parse(read('bench-export.json'));
      if (method !== 'POST' && doc.client) delete doc.client.macId;
      if (sent && sent.handle === 'Studio-Machine') {
        return send(400, { error: { type: 'bad_handle', code: 'bad_handle',
          message: 'That public name looks like a machine name or an address. Pick another.' } });
      }
      if (sent && sent.handle) doc.handle = sent.handle;
      if (sent && sent.note) doc.note = sent.note.replace(/\b\d{1,3}(?:\.\d{1,3}){3}\b/g, '[removed]');
      fixture.exportText = JSON.stringify(doc);
      return send(200, fixture.exportText);
    }
  }
  if (method === 'GET') {
    if (NOMODEL && (p === 'state' || p === 'state.json')) {
      return send(503, { error: { message: 'no model is running', code: 'no_model' } });
    }
    if (p === 'models' || p === 'models.json') {
      const rows = (fixture.models && fixture.models.models) || [];
      return send(200, Object.assign({}, fixture.models, {
        models: rows.map((e) => {
          if (e.blend) return e;
          const arch = (e.gguf || {}).arch || '';
          const patch = {};
          if (!('streamsOffered' in e)) patch.streamsOffered = true;
          if (!('pipelineStreamsOffered' in e)) patch.pipelineStreamsOffered = arch !== 'qwen4exp' && arch !== 'deepseek41';
          return Object.keys(patch).length ? Object.assign({}, e, patch) : e;
        }),
      }));
    }
    if (p.startsWith('tensor/shares')) {
      fixture.tensorAsks = (fixture.tensorAsks || []).concat([p]);
      if (fixture.tensorShares) return send(200, fixture.tensorShares);
    }
    if (p === 'peers' || p === 'peers.json') {
      if (!fixture.benchOwner || !fixture.benchBrief) return send(200, fixture.peers);
      return send(200, Object.assign({}, fixture.peers, {
        peers: fixture.peers.peers.map((peer) => {
          if (peer.nodeId !== fixture.benchOwner || !peer.probe?.supervisor) return peer;
          const supervisor = Object.assign({}, peer.probe.supervisor, { benchmark: fixture.benchBrief });
          return Object.assign({}, peer, { probe: Object.assign({}, peer.probe, { supervisor }) });
        }),
      }));
    }
    if (p === 'peerinfo.json') return fixture.peerInfo ? send(200, fixture.peerInfo) : send(404, {});
    if (p === 'console-version') return send(200, { version: fixture.consoleVersion });
    if (p === 'logs' || p.startsWith('logs?')) {
      fixture.logFetches = (fixture.logFetches || 0) + 1;
      const all = /all=1/.test(p);
      return send(200, Object.assign({}, fixture.logs, {
        all,
        text: all ? fixture.logs.text
                  : fixture.logs.text.split('\n').slice(1).join('\n'),
      }));
    }
    if (p === 'supervisor' || p === 'supervisor.json') {
      const base = JSON.parse(read('supervisor.json'));
      if (fixture.loadHeld) Object.assign(base, fixture.loadHeld);
      const instance = NOMODEL
        ? Object.assign({}, base.instance, { state: 'off', modelId: null,
            port: 0, processId: null, uptimeSeconds: 0, log: '' })
        : fixture.instance;
      const blank = {};
      for (const key of Object.keys(base.metrics || {})) {
        const was = base.metrics[key];
        blank[key] = Array.isArray(was) ? [] : (typeof was === 'number' ? 0 : was);
      }
      const metrics = NOMODEL ? blank : base.metrics;
      const build = fixture.localBuild || base.build;
      const host = Object.assign({ workingSetBytes: 96 * 1024 ** 3 }, base.host, fixture.host);
      return send(200, Object.assign({}, base, { instance, build, host, metrics },
        fixture.benchBrief && !fixture.benchOwner ? { benchmark: fixture.benchBrief } : {},
        fixture.kvMemCache ? { kvMemCache: fixture.kvMemCache } : {},
        fixture.batchedSession ? { batchedSession: fixture.batchedSession } : {},
        fixture.clusterKeyed ? { clusterKeyed: true } : {},
        fixture.clusterHost !== undefined ? { clusterHost: fixture.clusterHost, clusterHostActive: !!fixture.clusterHostActive } : {},
        fixture.rdma ? { rdma: fixture.rdma } : {},
        fixture.account !== undefined ? { account: fixture.account } : {},
        fixture.localNetworkBlocked ? { localNetworkBlocked: true } : {},
        fixture.firewallBlocked ? { firewallBlocked: true, ...(fixture.firewallEnginePath ? { firewallEnginePath: fixture.firewallEnginePath } : {}) } : {},
        fixture.release ? { release: fixture.release } : {},
        fixture.notice ? { notice: fixture.notice } : {}));
    }
    if (p === 'models/scan' || p === 'scan.json') return send(200, fixture.scan);
    if ((p === 'models/slices' || p === 'slices.json') && method !== 'DELETE') {
      return send(200, { slices: fixture.slices || [] });
    }
    if (p === 'cluster/port' || p === 'cluster-port.json') return send(200, { port: fixture.port || 8000 });
    if (p === 'cluster/host' || p === 'cluster-host.json') {
      const h = fixture.clusterHost !== undefined ? fixture.clusterHost : 'jucee';
      return send(200, { host: h, fqdn: h ? h + '.local' : '', epoch: 1, active: !!fixture.clusterHostActive, conflict: false });
    }
    if (p === 'cluster/thunderbolt') return send(200, fixture.tbStatus || { active: false, done: false, macs: [] });
    if (p === 'setup/pick' || p === 'setup-pick.json') {
      return fixture.setupPick ? send(200, fixture.setupPick) : send(404, { error: { message: 'no pick' } });
    }
    if (p === 'cluster/candidates' || p === 'cluster-candidates.json') {
      const answer = () => send(200, fixture.candidates || { clusterKeyed: false, remoteLogin: [] });
      return fixture.candidatesHold ? fixture.candidatesHold.then(answer) : answer();
    }
    if (p.startsWith('cluster/hostkey?host=') || p.startsWith('cluster-hostkey.json?host=')) {
      const host = decodeURIComponent(p.slice(p.indexOf('?host=') + 6));
      return send(200, Object.assign({ host, fingerprint: 'SHA256:fixtureKeyFor' + host.replace(/[^A-Za-z0-9]/g, ''),
        keyLogin: false, passwordNeeded: true }, fixture.hostkeyMore || {}));
    }
    if (p === 'cluster/join' || p === 'cluster-join.json') {
      return send(200, fixture.join || { clusterKeyed: false, state: 'idle', said: '' });
    }
    if (p === 'cluster/add' || p === 'cluster-add.json') {
      return send(200, fixture.addState || { active: false, done: false, ok: false, host: '', step: '', said: '' });
    }
    if ((p === 'models/partials' || p === 'partials.json') && method !== 'DELETE') {
      return send(200, { partials: fixture.partials || [] });
    }
    if (p === 'bench' || p === 'bench.json') return send(200, fixture.bench || { active: false });
    if (p.startsWith('bench?node=')) {
      const owner = decodeURIComponent(p.slice('bench?node='.length));
      return send(200, owner === fixture.benchOwner ? fixture.bench : { active: false });
    }
    if (p === 'bench/sets' || p === 'bench-sets.json') return send(200, read('bench-sets.json'));
    if (p.startsWith('bench/results?') || p === 'bench/results' || p === 'bench-results.json') {
      return send(200, { results: fixture.benchResults
        || JSON.parse(read('bench-results.json')).results });
    }
    if (p.startsWith('bench/results/') || p === 'bench-result.json' || p.startsWith('bench-result.json?')) {
      const id = p.startsWith('bench-result.json?')
        ? decodeURIComponent((/[?&]id=([^&]*)/.exec(p) || [])[1] || '')
        : decodeURIComponent(p.slice('bench/results/'.length).split('?')[0]);
      if (fixture.benchDetails && fixture.benchDetails[id]) return send(200, fixture.benchDetails[id]);
      return send(200, read('bench-result.json'));
    }
    if (p === 'models/catalog' || p === 'catalog.json') {
      fixture.catalogReads++;
      return send(200, fixture.catalog);
    }
    if (p === 'engine' || p === 'engine.json') {
      if (fixture.engineReadError) return send(503, { error: 'engine settings unavailable' });
      const empty = {};
      for (const key of ['kvMemCache', 'kvDiskDir', 'kvDiskSpaceMb', 'kvCacheMinTokens',
        'kvCacheColdMaxTokens', 'kvCacheContinuedIntervalTokens',
        'kvCacheBoundaryTrimTokens', 'kvCacheBoundaryAlignTokens',
        'kvCacheRejectDifferentQuant', 'ttl', 'memoryGuardAggressive', 'communityUpload',
        'temperature', 'top_p', 'top_k', 'min_p']) empty[key] = '';
      return send(200, Object.assign(empty, fixture.engine || {}));
    }
    if (p === 'engine/directories' || p.startsWith('engine/directories?') ||
        p === 'engine-directories.json' || p.startsWith('engine-directories.json?')) {
      const roots = ['/Users/studio', '/Volumes'];
      const asked = decodeURIComponent((p.split('?')[1] || '').replace(/^path=/, ''));
      if (fixture.engineDirsRefuse || (asked && !roots.some((r) => asked === r || asked.startsWith(r + '/')))) {
        return send(200, { path: null, roots, why: fixture.engineDirsRefuse
          || 'This machine offers the folders you can write a checkpoint to: your home, and anything mounted in /Volumes.',
          directories: [] });
      }
      return send(200, { path: asked || '/Users/studio', roots, why: null, directories: [
        { name: 'Models', path: (asked || '/Users/studio') + '/Models' },
        { name: 'Projects', path: (asked || '/Users/studio') + '/Projects' }
      ] });
    }
    if (p === 'engine/space' || p.startsWith('engine/space?') ||
        p === 'engine-space.json' || p.startsWith('engine-space.json?')) {
      const raw = decodeURIComponent((p.split('?')[1] || '').replace(/^path=/, ''));
      const asked = (raw === '~' || raw.startsWith('~/')) ? '/Users/studio' + raw.slice(1) : raw;
      const offered = ['/Users/studio', '/Volumes'].some((r) => asked === r || asked.startsWith(r + '/'));
      if (!offered) {
        return send(200, { path: asked || null, volume: null, why: asked
          ? 'This machine answers for the folders you can write a checkpoint to: your home, and anything mounted in /Volumes.'
          : 'This machine was not asked about a folder.' });
      }
      return send(200, Object.assign({
        path: asked, why: null,
        volume: { name: 'Macintosh HD', freeBytes: 1850 * 1024 * 1024 * 1024,
          totalBytes: 1995 * 1024 * 1024 * 1024 },
      }, fixture.engineSpace || {}));
    }
    if (p === 'models/pull' || p === 'pull.json') {
      return send(200, Object.assign({
        active: false, file: null, host: null, port: 0, totalBytes: 0,
        haveBytes: 0, percent: 0, stage: null, error: null, registered: false,
        app: false, staged: false, generation: 0,
      }, fixture.pull || {}));
    }
    if (p === 'models/download' || p === 'download.json') {
      fixture.dlPolls = (fixture.dlPolls || 0) + 1;
      if (fixture.dlHold) return send(200, fixture.dl);
      if (fixture.dl.active) {
        if (fixture.dl.paused === true) return send(200, fixture.dl);
        if (fixture.dlStep < 0) {
          fixture.dlStep = 0;
          return send(200, fixture.dl);
        }
        fixture.dlStep += 1;
        if (fixture.dl.id === 'tiny-join') {
          if (fixture.dlStep === 1) {
            fixture.dl = { ...fixture.dl, stage: 'Downloading tiny-join.gguf.part1',
                           have: 500, bytesPerSecond: 2500, seconds: 1 };
          } else if (fixture.dlStep === 2) {
            fixture.dl = { ...fixture.dl, stage: 'Downloading tiny-join.gguf.part2',
                           have: 1500, bytesPerSecond: 2500, seconds: 3 };
          } else if (fixture.dlStep === 3) {
            fixture.dl = { ...fixture.dl, stage: 'Joining Q4 download parts',
                           have: 2000, bytesPerSecond: null, seconds: 4 };
          } else {
            const joinItem = fixture.catalog.items.find((x) => x.id === 'tiny-join');
            if (joinItem) { joinItem.present = true; joinItem.weightsPresent = true;
              joinItem.bytes = 2000; }
            if (joinItem && !fixture.models.models.some((m) => m.id === 'tiny-join')) {
              fixture.models.models.push({ id: 'tiny-join', model: joinItem.path, ctx: 0,
                running: false,
                gguf: { readable: true, arch: 'deepseek4', fileBytes: 2000,
                        contextLength: 163840, ds4Family: true } });
            }
            fixture.dl = { state: 'complete', active: false, id: 'tiny-join', queue: [],
                           percent: 100, stage: 'complete', error: null, exitCode: 0,
                           registered: true, seconds: 5, paused: false,
                           bytesPerSecond: null, have: 2000, total: 2000 };
            return send(200, fixture.dl);
          }
        } else if (fixture.dlFails) {
          fixture.dl = fixture.dlStep === 1
            ? { ...fixture.dl, percent: 60, stage: '60 % of 8 GiB', seconds: 3 }
            : { ...fixture.dl, state: 'failed', active: false, exitCode: 1, percent: 60,
                stage: 'curl: (22) 401 Unauthorized', seconds: 4,
                error: 'curl: (22) 401 Unauthorized: the request was refused' };
        } else if (fixture.dl.id === 'ds4f-back') {
          if (fixture.dlStep === 1) {
            fixture.dl = { ...fixture.dl, percent: 60, stage: '60 % of 23 GiB', seconds: 3,
                           have: 2875000000, bytesPerSecond: 47000000 };
          } else if (fixture.dlStep === 2) {
            fixture.dl = { ...fixture.dl, percent: 12.5, stage: '12.5 % of 23 GiB', seconds: 4,
                           have: 5750000000, bytesPerSecond: 47000000 };
          } else if (fixture.dlStep === 3) {
            fixture.dl = { ...fixture.dl, percent: 100, stage: '100 % of 23 GiB', seconds: 9,
                           have: 23000000000 };
          } else {
            const item = fixture.catalog.items.find((x) => x.id === 'ds4f-back');
            if (item) { item.present = true; item.weightsPresent = true;
              item.bytes = 23000000000; }
            fixture.dl = { state: 'complete', active: false, id: 'ds4f-back', queue: [],
                           percent: 100, stage: 'complete', error: null, exitCode: 0,
                           registered: true, seconds: 6, paused: false,
                           bytesPerSecond: null, have: 23000000000, total: 23000000000 };
            return send(200, fixture.dl);
          }
        } else if (fixture.dlStep === 1) {
          fixture.dl = { ...fixture.dl, percent: 12.5, stage: '12.5 % of 23 GiB', seconds: 4,
                         have: 2875000000, bytesPerSecond: 47000000 };
        } else if (fixture.dlStep === 2) {
          fixture.dl = { ...fixture.dl, percent: 100, stage: '100 % of 23 GiB', seconds: 9,
                         have: 23000000000 };
        } else {
          const item = fixture.catalog.items.find((x) => x.id === fixture.dl.id);
          if (item) { item.present = true; item.weightsPresent = true;
            item.bytes = item.runnable ? 23000000000 : 6000000000; }
          if (item && item.runnable
              && !fixture.models.models.some((m) => m.id === item.id)) {
            fixture.models.models.push({ id: item.id, model: item.path, ctx: 0,
              running: false,
              gguf: { readable: true, arch: 'deepseek4', fileBytes: item.bytes,
                      contextLength: 163840, ds4Family: true } });
          }
          const done = { ...fixture.dl, state: 'complete', active: false, exitCode: 0,
                         registered: !!item && !!item.runnable, seconds: 11,
                         have: 23000000000, bytesPerSecond: null };
          const q = done.queue || [];
          if (q.length) {
            const next = q[0];
            const nextItem = fixture.catalog.items.find((x) => x.id === next) || {};
            fixture.dlFails = next === 'ds4f-fail';
            fixture.dl = { state: 'running', active: true, id: next, queue: q.slice(1),
                           percent: null, stage: 'starting', error: null, exitCode: null,
                           registered: false, seconds: 0, paused: false,
                           bytesPerSecond: null, have: 0,
                           total: nextItem.id ? (nextItem.runnable ? 23000000000 : 6000000000) : 23000000000 };
            fixture.dlStep = -1;
          } else {
            fixture.dl = done;
          }
          return send(200, done);
        }
      }
      return send(200, fixture.dl);
    }
    if (p === 'state.json' && fixture.state) return send(200, fixture.state);
    if (!/\.json$/.test(p)) return send(404, { error: { message: 'no such fixture: ' + p } });
    if (!fs.existsSync(path.join(DIR, 'mock', p))) return send(404, { error: { message: 'no such fixture: ' + p } });
    return send(200, read(p));
  }
  if (p === 'app/release/install' && method === 'POST') {
    fixture.releaseInstalls = (fixture.releaseInstalls || 0) + 1;
    fixture.release = Object.assign({}, fixture.release, { state: 'staged' });
    return send(202, { ok: true, release: fixture.release });
  }
  if (p === 'cluster/host' && method === 'POST') {
    const raw = String((JSON.parse((opts && opts.body) || '{}')).host || '').trim().toLowerCase()
      .replace(/\.$/, '').replace(/\.local$/, '');
    fixture.lastClusterHost = raw;
    fixture.clusterHost = raw;
    fixture.clusterHostActive = !!raw;
    return send(200, { ok: true, host: raw, fqdn: raw ? raw + '.local' : '', epoch: 2, active: !!raw, conflict: false, told: 1, others: 1 });
  }
  if (p === 'cluster/port' && method === 'POST') {
    fixture.lastPortMove = JSON.parse((opts && opts.body) || '{}');
    if (fixture.portRefusal) {
      return send(409, { error: { type: 'port_not_moved', code: 'port_not_moved', message: fixture.portRefusal } });
    }
    return send(200, { ok: true, port: fixture.lastPortMove.port, machines: 2 });
  }
  if ((p === 'bench' || p.startsWith('bench?node=')) && method === 'POST') {
    const body = JSON.parse(opts.body);
    fixture.lastBenchBody = body;
    fixture.benchOwner = p === 'bench' ? null : decodeURIComponent(p.slice('bench?node='.length));
    const id = '20261013-101500-aa01';
    const names = (body.machines || []).map((m) => m.name);
    const machineIds = (body.machines || []).map((m) => m.nodeId);
    fixture.benchBrief = { id, state: 'running', modelId: body.modelId, machines: names, machineIds };
    fixture.bench = { active: true, id, state: 'running', step: 'MMLU: question 3 of 100',
      done: 7, total: 154, startedAt: Date.now() / 1000, modelId: body.modelId,
      strategy: body.strategy, leader: body.leader && body.leader.name, machines: names, error: null,
      performance: [{ target: 1024, trial: 1, promptTokens: 1031, completionTokens: 128,
        ttftSeconds: 0.412, prefillTokensPerSecond: 402.6, tokensPerSecond: 31.8, seconds: 4.43 }],
      intelligence: [],
      tests: { performance: body.performance, intelligence: body.intelligence },
      answers: { mmlu: '110' } };
    return send(202, { id });
  }
  if (p.startsWith('models/slices?model=') && method === 'DELETE') {
    const model = decodeURIComponent(p.slice('models/slices?model='.length));
    fixture.sliceDeletes = (fixture.sliceDeletes || []).concat([model]);
    fixture.slices = (fixture.slices || []).filter((x) => x.model !== model);
    return send(200, { slices: fixture.slices });
  }
  if (p.startsWith('models/partials?file=') && method === 'DELETE') {
    const file = decodeURIComponent(p.slice('models/partials?file='.length));
    fixture.partialDeletes = (fixture.partialDeletes || []).concat([file]);
    if (fixture.partialDeleteNote) {
      const note = fixture.partialDeleteNote;
      fixture.partialDeleteNote = null;
      return send(200, { partials: fixture.partials, note });
    }
    fixture.partials = (fixture.partials || []).filter((x) => x.file !== file);
    return send(200, { partials: fixture.partials });
  }
  if ((p === 'bench' || p.startsWith('bench/results/')) && method === 'DELETE') {
    fixture.benchDeletes = (fixture.benchDeletes || []).concat([p]);
    if (p.startsWith('bench/results/') && fixture.benchResults) {
      const id = decodeURIComponent(p.slice('bench/results/'.length));
      fixture.benchResults = fixture.benchResults.filter((r) => r.id !== id);
    }
    return send(200, fixture.bench || { active: false });
  }
  if (p === 'cluster/bench' && method === 'POST') {
    fixture.lastClusterBench = JSON.parse(opts.body);
    return send(200, {});
  }
  if (p === 'instance' && method === 'POST') {
    if (fixture.runError) {
      return send(503, { error: { message: fixture.runError } });
    }
    const body = JSON.parse(opts.body);
    fixture.lastInstanceBody = body;
    const entry = fixture.models.models.find((m) => m.id === body.modelId);
    if (!entry) return send(404, { error: { message: 'no model named ' + body.modelId + ' in the registry' } });
    if (fixture.instance.state !== 'off') return send(409, { error: { message: 'a model is already running: ' + fixture.instance.modelId } });
    if (fixture.launchPulls) {
      fixture.pull = { active: true, file: entry.model, host: '127.0.0.1', port: 8000,
        totalBytes: 1000, haveBytes: 10, percent: 1, stage: 'weights', registered: true };
      return send(202, { state: 'starting', downloading: true });
    }
    fixture.instance = { ...fixture.instance, state: 'starting', modelId: entry.id, port: 8000,
      uptimeSeconds: 3.2, processId: 41207, log: 'jucee-engine: loading ' + entry.model + '\n' };
    entry.running = true;
    return send(202, Object.assign({ state: 'starting' },
      fixture.workers ? { workers: fixture.workers } : {}));
  }
  if ((p === 'cluster/invite' || p === 'cluster/invite/confirm' || p === 'cluster/join/refuse') && method === 'POST') {
    fixture.joinPosts = (fixture.joinPosts || []).concat([{ p, body: JSON.parse(opts.body || '{}') }]);
    if (p === 'cluster/join/refuse') fixture.join = null;
    return send(200, p === 'cluster/invite' ? { code: '123 456' } : { ok: true });
  }
  if (p === 'cluster/add' && method === 'POST') {
    fixture.lastClusterAdd = JSON.parse(opts.body);
    if (fixture.addRefusal) return send(409, { error: { message: fixture.addRefusal } });
    return send(202, { ok: true });
  }
  if (p === 'cluster/launch' && method === 'POST') {
    const body = JSON.parse(opts.body);
    fixture.lastClusterLaunch = body;
    if (!body.host || !body.port) {
      return send(400, { error: { message: 'no address for the machine that should lead' } });
    }
    if (fixture.leaderNoModel) {
      return send(404, { error: { message: 'no model named ' + body.modelId + ' in the registry' } });
    }
    if (fixture.leaderFetching) {
      return send(202, { leader: { host: body.host, port: body.port, status: 404, ok: false,
        downloading: true,
        detail: 'Sending the model. It will start when ready.' } });
    }
    const entry = fixture.models.models.find((m) => m.id === body.modelId);
    if (!entry) return send(404, { error: { message: 'no model named ' + body.modelId + ' in the registry' } });
    fixture.instance = { ...fixture.instance, state: 'starting', modelId: entry.id, port: 8000,
      uptimeSeconds: 1.1, processId: 5150, log: 'jucee-engine: loading ' + entry.model + '\n' };
    fixture.models.models.forEach((m) => { m.running = m.id === entry.id; });
    return send(202, Object.assign({ state: 'starting' },
      fixture.workers ? { workers: fixture.workers } : {}));
  }
  if (p === 'cluster/pull-stop' && method === 'POST') {
    const body = JSON.parse(opts.body);
    fixture.lastPullStop = body;
    if (!body.host || !body.port) {
      return send(400, { error: { message: 'no address for the machine whose transfer should stop' } });
    }
    for (const peer of fixture.peers.peers) {
      if (peer.self || !peer.probe || !peer.probe.supervisor) continue;
      if (peer.host === body.host || peer.ip === body.host) peer.probe.supervisor.pull = null;
    }
    return send(200, { active: false });
  }
  if (p === 'models/pull' && method === 'DELETE') {
    fixture.lastPullDelete = true;
    fixture.pull = null;
    return send(200, { active: false });
  }
  if (p === 'cluster/stop' && method === 'POST') {
    const body = JSON.parse(opts.body);
    fixture.lastClusterStop = body;
    if (fixture.stopOrder) fixture.stopOrder.push('peer:' + String(body.host || ''));
    if (!body.host || !body.port) {
      return send(400, { error: { message: 'no address for the machine that should stop' } });
    }
    const named = (p) => p.host === body.host || p.ip === body.host
      || ((p.probe || {}).supervisor || {}).ip === body.host;
    if (fixture.holdPeerStop) return send(200, { state: 'ready' });
    let stoppedPeer = false;
    for (const peer of fixture.peers.peers) {
      if (peer.self || !peer.probe || !peer.probe.supervisor) continue;
      if (body.host && body.port && !named(peer) && stoppedPeer) continue;
      peer.probe.supervisor.instance = { ...(peer.probe.supervisor.instance || {}),
        state: 'off', modelId: null, role: null, layers: null, port: 0, uptimeSeconds: 0 };
      stoppedPeer = true;
    }
    if (!stoppedPeer) {
      fixture.instance = { ...fixture.instance, state: 'off', modelId: null,
        processId: null, role: null, layers: null, uptimeSeconds: 0, log: '' };
    }
    fixture.models.models.forEach((m) => { m.running = false; });
    return send(200, { state: 'off' });
  }
  if (p === 'instance' && method === 'DELETE') {
    fixture.lastInstanceDelete = opts.body === undefined ? true : opts.body;
    if (fixture.stopOrder) fixture.stopOrder.push('self');
    if (fixture.holdInstanceDelete) return send(200, { state: 'ready' });
    fixture.instance = { ...fixture.instance, state: 'off', modelId: null, processId: null, uptimeSeconds: 0, log: '' };
    fixture.models.models.forEach((m) => { m.running = false; });
    return send(200, { state: 'off' });
  }
  if (p.split('?')[0] === 'v1/chat/completions' && method === 'POST') {
    fixture.lastChatPath = p;
    fixture.lastChatBody = JSON.parse((opts && opts.body) || '{}');
    if (fixture.chatMode === 'drop') {
      return Promise.reject(new TypeError('Failed to fetch'));
    }
    if (fixture.chatMode === 'die') {
      fixture.instance = { ...fixture.instance, state: 'failed' };
      return Promise.reject(new TypeError('Failed to fetch'));
    }
    if (fixture.chatMode === 'refuse') {
      return send(503, { error: { message: 'no model is running', code: 'no_model' } });
    }
    if (fixture.chatMode === 'empty') return stream(200, []);
    if (fixture.chatMode === 'markdown') {
      return stream(200, [
        'data: {"choices":[{"delta":{"content":"## Plan\\n\\nRun **this**:\\n\\n```bash\\nls -la\\n"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"```\\n\\n\\\\[\\nP = NP \\\\iff SAT \\\\in P\\n\\\\]\\n\\nComplexity \\\\(O(n^2)\\\\) and $\\\\frac{a}{b}$ costs $5 to $10.\\n\\n$$E = mc^2$$ holds.\\n\\n- one\\n- two <img src=x onerror=alert(1)>\\n"}}]}\n\n',
        'data: [DONE]\n\n',
      ], fixture.chatWait || 0);
    }
    if (fixture.chatMode === 'thinking') {
      return stream(200, [
        'data: {"choices":[{"delta":{"reasoning_content":"Check the bounds first."}}]}\n\n',
        'data: {"choices":[{"delta":{"reasoning_content":" Then count."}}]}\n\n',
        'data: {"choices":[{"delta":{"reasoning_content":" Then answer."}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"42"}}]}\n\n',
        'data: [DONE]\n\n',
      ], fixture.chatWait || 0);
    }
    if (fixture.chatMode === 'repeat') {
      return stream(200, [
        'data: {"choices":[{"delta":{"content":"The user is deeply entrenched.\\n"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"The user is deeply entrenched.\\n"}}]}\n\n',
        'event: error\ndata: {"error":{"message":"repetitive generation detected after 832 tokens","type":"server_error"}}\n\n',
        'data: {"choices":[{"delta":{},"finish_reason":"error"}}]}\n\n',
        'data: [DONE]\n\n',
      ], fixture.chatWait || 0);
    }
    if (fixture.chatMode === 'partial') {
      return stream(200, [
        'data: {"choices":[{"delta":{"reasoning_content":"drafting"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"Part one. "}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"Part two."}}]}\n\n',
        'data: [DONE]\n\n',
      ], fixture.chatWait || 0);
    }
    if (fixture.chatMode === 'whitespace') {
      return stream(200, [
        'data: {"choices":[{"delta":{"content":"\\n\\n  "}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"Real answer"}}]}\n\n',
        'data: [DONE]\n\n',
      ], fixture.chatWait || 0);
    }
    return stream(200, [
      'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n',
      'data: [DONE]\n\n',
    ], fixture.chatWait || 0);
  }
  if (p === 'engine' && method === 'POST') {
    if (fixture.engineSaveError) return send(500, { error: 'engine settings could not be saved' });
    const body = JSON.parse(opts.body || '{}');
    fixture.engineWrites = (fixture.engineWrites || 0) + 1;
    fixture.lastEngineBody = body;
    fixture.engine = body;
    if (fixture.engineResult) return send(200, Object.assign({}, body, fixture.engineResult));
    return send(200, body);
  }
  if (p === 'models/token' && method === 'POST') {
    const body = JSON.parse(opts.body || '{}');
    fixture.lastTokenBody = body;
    fixture.catalog.hfToken = !!(body.token || '').length;
    return send(200, { ok: true, hfToken: fixture.catalog.hfToken });
  }
  if (p === 'models' && method === 'POST') {
    const body = JSON.parse(opts.body);
    fixture.lastModelsBody = body;
    if (!body.model) return send(400, { error: { message: 'body must carry "model"' } });
    const id = body.id || 'glm-5.3-flash-q4';
    const f = fixture.scan.files.find((x) => x.file === body.model);
    if (f && f.gguf && f.gguf.ds4Family === false) {
      return send(400, { error: { code: 'unsupported_model', message: 'This engine does not support the "' + (f.gguf.arch || 'unknown') + '" model architecture.' } });
    }
    const old = fixture.models.models.find((m) => m.id === id);
    fixture.models.models = fixture.models.models.filter((m) => m.id !== id);
    fixture.models.models.push(Object.assign({}, old, {
      id, model: '/Volumes/Models/gguf/' + body.model, ctx: body.ctx || 0,
      running: old ? old.running : false,
      gguf: (old && old.gguf) || (f && f.gguf) || { readable: true, arch: 'glm5-next', fileBytes: 65176698880, contextLength: 131072, ds4Family: true },
    }, Object.fromEntries(['mtp', 'dspark', 'dflash']
      .filter((k) => typeof body[k] === 'boolean').map((k) => [k, body[k]]))));
    if (typeof body.title === 'string') {
      const saved = fixture.models.models.find((m) => m.id === id);
      if (body.title) saved.title = body.title;
      else delete saved.title;
    }
    if (f) f.registeredId = id;
    return send(201, { id });
  }
  if (p === 'registry/keep' && method === 'POST') {
    const body = JSON.parse(opts.body || '{}');
    fixture.lastKeepBody = body;
    const entry = fixture.models.models.find((m) => m.id === body.id);
    if (!entry || !Array.isArray(entry.conflicts) || !entry.conflicts.length)
      return send(404, { error: { message: 'no machine\u2019s copy of that entry is in question' } });
    delete entry.conflicts;
    return send(200, fixture.models);
  }
  if (p === 'blends' && method === 'POST') {
    const body = JSON.parse(opts.body || '{}');
    fixture.lastBlendsBody = body;
    if (body.from) {
      const nextId = String(body.id || '').trim();
      if (!nextId) return send(400, { error: { message: 'Give the blend a valid name.' } });
      const old = fixture.models.models.find((m) => m.id === body.from && m.blend);
      if (!old) return send(404, { error: { message: 'No blend by that name.' } });
      if (nextId !== body.from && fixture.models.models.some((m) => m.id === nextId))
        return send(409, { error: { message: 'An entry with that name already exists.' } });
      old.id = nextId;
      return send(200, fixture.models);
    }
    if (!body.id) return send(400, { error: { message: 'no blend id given' } });
    if (!body.blend) return send(400, { error: { message: 'body must carry "blend"' } });
    fixture.models.models = fixture.models.models.filter((m) => m.id !== body.id);
    const machines = (body.machines || 'this machine').split(',').map((n) => n.trim())
      .filter(Boolean).map((name) => ({ name }));
    fixture.models.models.push({
      id: body.id,
      blend: body.blend,
      mode: body.mode || 'single',
      machines,
      status: 'ready',
      running: true,
    });
    return send(200, fixture.models);
  }
  const sizeBytes = (text) => {
    if (!text) return null;
    const m = String(text).match(/^([\d.]+)\s*([kKmMgGtT]?[i]?[bB]?)$/);
    if (!m) return null;
    const units = { b: 1, kb: 1e3, mb: 1e6, gb: 1e9, tb: 1e12,
                    kib: 1024, mib: 1024 ** 2, gib: 1024 ** 3, tib: 1024 ** 4 };
    const unit = units[(m[2] || 'b').toLowerCase()];
    return unit ? parseFloat(m[1]) * unit : null;
  };
  if (p === 'cluster/thunderbolt' && method === 'POST') {
    const asked = JSON.parse((opts && opts.body) || '{}');
    fixture.tbPost = asked;
    fixture.tbPosts = (fixture.tbPosts || 0) + 1;
    fixture.tbStatus = { active: false, done: true, macs: (asked.macs || []).map((m, i) => ({ host: m.host, name: m.name,
      state: i === 0 ? 'done' : 'login', said: i === 0 ? '' : 'This login was refused there.' })) };
    return send(202, fixture.tbStatus);
  }
  if (p === 'models/switch' && method === 'POST') {
    const body = JSON.parse(opts.body || '{}');
    fixture.lastSwitchBody = body;
    const item = fixture.catalog.items.find((x) => x.id === (body.targetId || body.id));
    if (item && item.updateAvailable) {
      const nextFile = item.updateAvailable.newFile || 'new.gguf';
      item.present = true;
      item.weightsPresent = true;
      delete item.updateAvailable;
      const row = fixture.models.models.find((m) => m.id === (body.id || body.targetId));
      if (row) {
        row.model = '/Volumes/Models/gguf/' + nextFile;
        delete row.updateAvailable;
      }
    }
    return send(200, { switched: true, id: body.id, deletedOld: body.removeOld === true, freedBytes: 365713686528 });
  }
  if (p === 'models/download' && method === 'POST') {
    fixture.lastDownloadBody = JSON.parse(opts.body || '{}');
    const body = JSON.parse(opts.body || '{}');
    const item = fixture.catalog.items.find((x) => x.id === body.id);
    if (!item) return send(404, { error: { message: 'no target named "' + body.id + '" in the catalog' } });
    if (item.runnable === false && !item.path) return send(400, { error: { message: 'that target is not a model' } });
    if (fixture.dl.active) {
      if (body.id === fixture.dl.id)
        return send(409, { error: { message: 'that fetch is already running' } });
      if ((fixture.dl.queue || []).includes(body.id))
        return send(409, { error: { message: 'that fetch is already queued' } });
      fixture.dl = { ...fixture.dl, queue: [...(fixture.dl.queue || []), body.id] };
      return send(202, fixture.dl);
    }
    fixture.dlFails = item.id === 'ds4f-fail';
    const total = sizeBytes(item.size) || 0;
    fixture.dl = { ...fixture.dl, state: 'running', active: true, id: item.id,
                   queue: [], percent: null, stage: 'starting', error: null, exitCode: null,
                   registered: false, seconds: 0, paused: false,
                   bytesPerSecond: null, have: 0, total };
    fixture.dlStep = -1;
    return send(202, fixture.dl);
  }
  if (p === 'models/download/pause' && method === 'POST') {
    const body = JSON.parse(opts.body || '{}');
    if (!fixture.dl.active) return send(409, { error: { message: 'no fetch is running' } });
    fixture.lastPauseBody = body;
    fixture.dl = { ...fixture.dl, paused: body.paused === true,
                   bytesPerSecond: body.paused === true ? null : 47000000 };
    fixture.dlStep = 0;
    return send(200, fixture.dl);
  }
  if (p.split('?')[0] === 'models/download' && method === 'DELETE') {
    const qid = (p.split('?')[1] || '').match(/(?:^|&)id=([^&]+)/);
    if (qid) {
      const id = decodeURIComponent(qid[1]);
      const q = fixture.dl.queue || [];
      if (!q.includes(id))
        return send(404, { error: { message: 'that fetch is not queued' } });
      fixture.dl = { ...fixture.dl, queue: q.filter((x) => x !== id) };
      return send(200, fixture.dl);
    }
    if (!fixture.dl.active) return send(409, { error: { message: 'nothing is downloading' } });
    fixture.dl = { ...fixture.dl, state: 'failed', active: false, exitCode: -1,
                   stage: 'cancelling', error: 'stopped before it finished', seconds: 12,
                   queue: [] };
    fixture.dlStep = 0;
    return send(200, fixture.dl);
  }
  if (p.startsWith('models/') && method === 'DELETE') {
    const bare = p.split('?')[0];
    const query = p.split('?')[1] || '';
    const id = decodeURIComponent(bare.slice('models/'.length));
    const i = fixture.models.models.findIndex((m) => m.id === id);
    if (i < 0) return send(404, { error: { message: 'no such model: ' + id } });
    const entry = fixture.models.models[i];
    const mfile = /(?:^|&)file=([^&]*)/.exec(query);
    const fv = mfile ? decodeURIComponent(mfile[1]) : '';
    const wantAll = fv === '1' || fv === 'true';
    const named = wantAll ? null : (fv ? fv.split(',').map((s) => decodeURIComponent(s)) : null);
    const deleted = [];
    const kept = [];
    for (const f of entry.files || []) {
      const taken = f.removable && (named ? named.includes(f.name) : wantAll);
      if (taken) deleted.push({ name: f.name, bytes: f.bytes });
      else kept.push({ name: f.name, why: f.why
        || (f.removable && named && !named.includes(f.name)
          ? 'the request did not name this file'
          : 'the row was removed on its own') });
    }
    for (const m of fixture.models.models) {
      if (m === entry) continue;
      for (const f of m.files || []) {
        if (f.removable) continue;
        if (deleted.some((d) => d.name === f.name)) { f.removable = true; delete f.why; }
      }
    }
    fixture.removeCalls = (fixture.removeCalls || []).concat([{ id, query }]);
    fixture.models.models.splice(i, 1);
    fixture.lastRemove = { id, file: fv === '' ? false : (named || true), deleted, kept };
    return send(200, { removed: id, deleted, kept });
  }
  return send(405, { error: { message: 'fixture does not implement ' + method + ' ' + p } });
}

async function boot() {
  let html = fs.readFileSync(path.join(DIR, 'index.html'), 'utf8');
  const js = fs.readFileSync(path.join(DIR, 'app.js'), 'utf8');
  html = html.replace('<script defer src="app.js"></script>', '');
  let served = fixture.consoleVersion;
  if (LIVE) {
    try {
      const answer = await (await fetch(LIVE + 'console-version')).json();
      if (answer && answer.version) served = answer.version;
    } catch (e) { }
  }
  html = html.replace('</head>', '<meta name="console-version" content="' + served + '">\n</head>');
  html = html.replace('</body>', () => '<script>' + js.replace(/<\/script>/g, '<\\/script>') + '</script></body>');

  const vc = new VirtualConsole();
  vc.on('jsdomError', (e) => errors.push('jsdomError: ' + e.message));
  vc.on('error', (...a) => errors.push('console.error: ' + a.join(' ')));

  const dom = new JSDOM(html, {
    runScripts: 'dangerously',
    pretendToBeVisual: true,
    url: 'http://localhost/index.html?' + QUERY,
    virtualConsole: vc,
    beforeParse(window) {
      try { window.localStorage.setItem('ds4-console-selected-model', 'glm-4.7-air'); }
      catch (e) { }
      window.fetch = LIVE ? proxyFetch : fixtureFetch;
      if (fixture.seedBlend) {
        try { window.localStorage.setItem('ds4-console-selected-blend', fixture.seedBlend); }
        catch (e) { }
      }
      if (fixture.seedChat) {
        try { window.localStorage.setItem('ds4-chat-' + window.location.origin, fixture.seedChat); }
        catch (e) { }
      }
      window.matchMedia = window.matchMedia || (() => ({ matches: false, addListener() {}, removeListener() {} }));
      window.SVGElement.prototype.getBBox = window.SVGElement.prototype.getBBox
        || function () { return { x: 0, y: 0, width: 0, height: 0 }; };
      window.TextEncoder = window.TextEncoder || TextEncoder;
      window.TextDecoder = window.TextDecoder || TextDecoder;
      window.scrollTo = () => {};
    },
  });
  win = dom.window;
  doc = win.document;
  const seen = new Set();
  new win.MutationObserver((records) => {
    for (const r of records) {
      const dlg = r.target;
      if (!dlg.open) continue;
      let behind = null;
      for (let n = dlg.parentElement; n; n = n.parentElement) {
        if (n.hidden) { behind = n.id || n.tagName.toLowerCase(); break; }
      }
      const key = (dlg.id || '(unnamed)') + '@' + behind;
      if (seen.has(key)) continue;
      seen.add(key);
      dialogOpens.push({ id: dlg.id || '(unnamed)', behind });
    }
  }).observe(doc.body, { subtree: true, attributes: true, attributeFilter: ['open'] });
  return dom;
}

const plansInFlight = new Set();
const sleep = async (ms) => {
  await new Promise((r) => setTimeout(r, Math.max(1, Math.round(ms * SPEED))));
  for (let round = 0; round < 6 && plansInFlight.size; round++) {
    await Promise.all(Array.from(plansInFlight));
    await new Promise((r) => setTimeout(r, 5));
  }
};
const untilReal = (cond, timeoutMs) => until(cond, timeoutMs / SPEED);
const until = (cond, timeoutMs = 3000) => {
  const deadline = Date.now() + Math.round(timeoutMs * SPEED);
  return new Promise((resolve) => {
    const tick = () => {
      let there = false;
      try { there = !!cond(); } catch (e) { there = false; }
      if (there) return resolve(true);
      if (Date.now() >= deadline) return resolve(false);
      setTimeout(tick, Math.max(5, Math.round(25 * SPEED)));
    };
    tick();
  });
};

async function plainSuite() {
  console.log('\n== a plain server has no model picker ==');
  await sleep(1200);
  ok("the Models tab stays hidden; the Models view stays hidden",
    ($('#tab-models').hidden === true)
    && ($('#view-models').hidden === true));
  const visible = $$('.view').filter((v) => v.hidden === false);
  ok('the app is on a view that exists; no page errors',
    (visible.length === 1) && (errors.length === 0),
    String(visible.length) + ' | ' + errors.join(' | '));
}

async function legacySuite() {
  console.log('\n== a server without the contract is named, not called dead ==');
  await sleep(1500);
  const banner = $('#banner');
  ok("the banner is up; it names the model the server does report; it is amber, not red: the server is fine; no page errors",
    (banner.hidden === false)
    && (banner.textContent.indexOf('Qwen3.8 Flash Next') >= 0)
    && (banner.dataset.severity === 'warn')
    && (errors.length === 0),
    (banner.textContent) + " | " + (banner.dataset.severity) + " | " + (errors.join(' | ')));
}

async function railSuite() {
  console.log('\n== the rail offers what it can do ==');
  await sleep(600);
  {
    const chips = $$('.header-status .chip');
    ok("no chip in the chrome is a bare dash; and a chip with nothing to say takes no row",
      (chips.every((c) => c.hidden
        || !/^[\u2013\u2014-]$/.test((c.textContent || '').trim())))
      && (chips.every((c) => c.hidden || (c.textContent || '').trim().length > 0)),
      (chips.map((c) => c.id + '=' + JSON.stringify(c.textContent)).join(' ')) + " | " + (chips.map((c) => c.id + ':' + (c.hidden ? 'hidden' : 'shown')).join(' ')));
    const elapsed = ($('#run-elapsed').textContent || '').trim();
    const mach = $('#mach-btn');
    const machWrap = $('#mach-wrap');
    const machName = ($('#mach-name').textContent || '').trim();
    if (PLAIN || LEGACY) {
      ok('the chrome names the machine this console is',
        !!mach && !!machWrap && machWrap.hidden,
        'a server with no peers answer keeps the chip out');
    } else {
      await until(() => machWrap && !machWrap.hidden);
      ok('the chrome names the machine this console is',
        !!mach && !machWrap.hidden && machName.length > 0,
        mach ? machName : 'no machine chip');
    }
    const pop = $('#mach-pop');
    if (!PLAIN && !LEGACY) {
      mach.click();
      ok('a press on the chip opens its list',
        !pop.hidden && mach.getAttribute('aria-expanded') === 'true',
        pop.hidden ? 'list stays closed' : 'list opens');
      win.document.dispatchEvent(new win.Event('click', { bubbles: true }));
      if (!LIVE) {
        const links = $$('#mach-others a.mach-row');
        const offline = $$('#mach-others button.mach-row');
        const tm = /[?&]tab=([^&]+)/.exec(win.location.search);
        const tab = tm ? tm[1] : 'topology';
        ok("and a machine that answers is a link to its console, on the same page; while one that does not is disabled and says offline",
          (links.length > 0 && links.every((a) => /^http:\/\/.+\/\?tab=/.test(a.href || '')
            && a.href.indexOf('?tab=' + tab) !== -1))
          && (offline.length > 0 && offline.every((b) => b.disabled && /offline/.test((b.textContent || '')))),
          (links.map((a) => a.href).join(' | ')) + " | " + (offline.map((b) => b.textContent).join(' | ')));
      }
    }
  }
  {
    const btn = $('#theme-toggle');
    const pop = $('#theme-pop');
    const root = win.document.documentElement;
    const before = root.dataset.palette || root.dataset.theme;
    btn.click();
    const firstRow = $$('#theme-pop .theme-row')[0];
    const coconut = $$('#theme-pop .theme-row').find((r) => r.dataset.themeId === 'light');
    if (coconut) coconut.click();
    ok('Citrus is the default at the top of the list and a chosen theme is kept',
      before === 'citrus' && firstRow && firstRow.dataset.themeId === 'citrus'
        && root.dataset.theme === 'light' && !root.dataset.palette
        && win.localStorage.getItem('ds4-console-theme') === 'light'
        && pop.hidden,
      JSON.stringify({ before, first: firstRow && firstRow.dataset.themeId, saved: win.localStorage.getItem('ds4-console-theme') }));
    btn.click();
    const restore = $$('#theme-pop .theme-row').find((r) => r.dataset.themeId === before);
    if (restore) restore.click();
    else win.document.dispatchEvent(new win.Event('click', { bubbles: true }));
  }
  {
    const collapse = $('#rail-collapse');
    const body = win.document.body;
    if (collapse) {
      collapse.click();
      ok('a press folds the sidebar and keeps that for the next visit',
        body.classList.contains('rail-closed')
          && win.localStorage.getItem('ds4-console-rail') === 'closed',
        body.className + ' | ' + win.localStorage.getItem('ds4-console-rail'));
      collapse.click();
    }
    if (!LIVE && !PLAIN && !LEGACY && !READONLY) {
      const update = $('#rail-update');
      const savedWebkit = win.webkit;
      const savedFlag = win.juceeSetupWindow;
      const msgs = [];
      try {
        win.juceeSetupWindow = true;
        win.webkit = { messageHandlers: { juceeSetup: { postMessage: (m) => msgs.push(m) } } };
        fixture.release = { tag: 'v1.4.0', state: 'ready',
          notes: 'https://github.com/example/jucee/releases/tag/v1.4.0' };
        await until(() => !update.hidden);
        ok('a newer release, checked, is a button at the sidebar\u2019s foot that names it',
          !update.hidden && !update.disabled && update.closest('.rail-foot')
            && $('#rail-update-label').textContent === 'Update to v1.4.0'
            && !$('#rail-update-notes').hidden
            && $('#rail-update-notes').getAttribute('href') === fixture.release.notes,
          update.outerHTML.slice(0, 200));
        update.click();
        await until(() => $('#rail-update-label').textContent === 'Installs when idle');
        ok('and a press installs it, the button off while it waits',
          fixture.releaseInstalls === 1 && update.disabled
            && $('#rail-update-notes').hidden,
          'installs=' + fixture.releaseInstalls + ' label=' + $('#rail-update-label').textContent);
        ok('a press in the app window tells the launcher which release to reopen for',
          msgs.length === 1 && msgs[0] === 'update:v1.4.0',
          JSON.stringify(msgs));
        msgs.length = 0;
        win.juceeSetupWindow = false;
        fixture.release = { tag: 'v1.4.1', state: 'ready',
          notes: 'https://github.com/example/jucee/releases/tag/v1.4.1' };
        await until(() => !update.disabled && $('#rail-update-label').textContent === 'Update to v1.4.1');
        update.click();
        await until(() => $('#rail-update-label').textContent === 'Installs when idle');
        ok('a press outside the app window posts nothing to the setup bridge',
          fixture.releaseInstalls === 2 && msgs.length === 0,
          'installs=' + fixture.releaseInstalls + ' msgs=' + JSON.stringify(msgs));
      } finally {
        win.webkit = savedWebkit;
        win.juceeSetupWindow = savedFlag;
        delete fixture.release;
      }
      await until(() => update.hidden);
    }
    if (!LIVE && !PLAIN && !LEGACY) {
      const wrap = $('#rail-notice-wrap');
      const card = $('#rail-notice');
      const titleEl = $('#rail-notice-title');
      const textEl = $('#rail-notice-text');
      const ctaEl = $('#rail-notice-cta');
      const closeBtn = $('#rail-notice-close');
      const popToggle = $('#rail-notice-toggle');
      try {
        try { win.localStorage.removeItem('ds4-rail-notice-dismissed-v1'); } catch (e) {}
        fixture.notice = {
          id: 'bench-2026-12',
          title: 'Community Benchmarks',
          text: 'See how your Mac compares with others.',
          href: 'https://jucee.ai/benchmarks/',
          cta: 'View benchmarks',
        };
        await until(() => wrap && !wrap.hidden && titleEl.textContent === 'Community Benchmarks');
        ok('sidebar notice renders warm card with title, text, and external CTA button',
          !wrap.hidden && !card.classList.contains('no-title')
            && titleEl.textContent === 'Community Benchmarks'
            && textEl.textContent === 'See how your Mac compares with others.'
            && !ctaEl.hidden && ctaEl.textContent === 'View benchmarks'
            && ctaEl.getAttribute('href') === 'https://jucee.ai/benchmarks/'
            && ctaEl.getAttribute('target') === '_blank',
          JSON.stringify({ hidden: wrap.hidden, title: titleEl.textContent, text: textEl.textContent, ctaHidden: ctaEl.hidden, cta: ctaEl.textContent, href: ctaEl.getAttribute('href') }));

        if (collapse) {
          collapse.click();
          popToggle.click();
          const popOpened = body.classList.contains('rail-closed') && card.classList.contains('is-pop')
            && popToggle.getAttribute('aria-expanded') === 'true';
          win.document.dispatchEvent(new win.KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
          const popClosedEsc = !card.classList.contains('is-pop')
            && popToggle.getAttribute('aria-expanded') === 'false';
          collapse.click();
          ok('collapsed sidebar notice trigger opens popover and Escape closes it',
            popOpened && popClosedEsc,
            JSON.stringify({ popOpened, popClosedEsc }));
        }

        closeBtn.click();
        ok('dismissing sidebar notice hides card and persists its ID in localStorage',
          wrap.hidden && (win.localStorage.getItem('ds4-rail-notice-dismissed-v1') || '').includes('bench-2026-12'),
          JSON.stringify({ hidden: wrap.hidden, stored: win.localStorage.getItem('ds4-rail-notice-dismissed-v1') }));

        fixture.notice = {
          id: 'tip-2026-12-b',
          text: 'DeepSeek V4.1 Flash 1214 is now live in Downloads.',
        };
        await until(() => !wrap.hidden && textEl.textContent.includes('1214'));
        ok('new notice ID re-appears and omits title and CTA button when absent',
          !wrap.hidden && card.classList.contains('no-title') && titleEl.hidden && ctaEl.hidden,
          JSON.stringify({ hidden: wrap.hidden, noTitle: card.classList.contains('no-title'), titleHidden: titleEl.hidden, ctaHidden: ctaEl.hidden }));

        fixture.notice = {
          id: 'tab-2026-12-c',
          title: 'Try Benchmarks',
          text: 'Run a quick check.',
          href: '#bench',
          cta: 'Open Benchmark',
        };
        await until(() => !wrap.hidden && ctaEl.getAttribute('href') === '#bench');
        ctaEl.click();
        ok('internal #tab notice CTA switches tabs inside the Console',
          ctaEl.getAttribute('target') === null && $('#tab-bench').getAttribute('aria-selected') === 'true',
          JSON.stringify({ target: ctaEl.getAttribute('target'), selected: $('#tab-bench').getAttribute('aria-selected') }));
        if ($('#tab-topology')) $('#tab-topology').click();
      } finally {
        delete fixture.notice;
        try { win.localStorage.removeItem('ds4-rail-notice-dismissed-v1'); } catch (e) {}
      }
      await until(() => wrap.hidden);
    }
  }
}

async function supervisorSuite() {
  console.log('\n== the tab appears only for a supervisor ==');
  await sleep(1200);
  ok("Models tab is visible; Models view is the visible one; Topology view is hidden",
    ($('#tab-models').hidden === false)
    && ($('#view-models').hidden === false)
    && ($('#view-topology').hidden === true));

  fixture.instance = Object.assign({}, fixture.instance, {
    state: 'ready', modelId: 'deepseek-v4-flash', port: 8000, processId: 41207,
    uptimeSeconds: 1000.1, log: 'jucee-engine: ready\n',
  });
  fixture.models.models.forEach((m) => { m.running = m.id === 'deepseek-v4-flash'; });
  await sleep(1400);

  console.log('\n== the running instance ==');
  const runbar = $('#models-run').textContent.replace(/\s+/g, ' ');
  ok("the run bar rendered; model id",
    (runbar.length > 20)
    && (bodyText().includes('deepseek-v4-flash')),
    (runbar.slice(0, 160)) + " | " + (bodyText().slice(0, 400)));
  const dot = $('#models-run .runstate');
  if (!LIVE && !PLAIN && !LEGACY && !READONLY) {
    const beforeInst = fixture.instance;
    fixture.instance = Object.assign({}, fixture.instance,
      { state: 'starting', role: 'worker', layers: '42:output', uptimeSeconds: 150,
        modelId: 'deepseek-32k' });
    await sleep(1200);
    const workerText = $('#models-progress').textContent.replace(/\s+/g, ' ');
    ok('a worker is not told it is loading weights',
      /waiting for/.test(workerText) && !/loading weights/.test(workerText),
      workerText.slice(0, 180));
    fixture.instance = Object.assign({}, fixture.instance,
      { state: 'starting', role: 'coordinator', layers: '0:41', uptimeSeconds: 150 });
    await sleep(1200);
    const coordText = $('#models-progress').textContent.replace(/\s+/g, ' ');
    ok('and a coordinator is, because it is',
      /loading weights/.test(coordText), coordText.slice(0, 180));
    fixture.instance = beforeInst;
    await sleep(900);
  }

  console.log('\n== the registry table ==');
  ok("rows were drawn; a running chip",
    (rows().length >= 3)
    && rows().some((r) => /running/i.test(r.textContent)),
    (String(rows().length)) + " | " + (bodyText().slice(0, 400)));
  if (!LIVE) ok('an idle entry is drawn idle',
    rows().some((r) => r.querySelector('.state-dot[data-state="idle"]')),
    rows().map((r) => (r.querySelector('.state-dot') || {}).dataset?.state).join(','));
  {
    const away = rowWith('qwen38-27b');
    const text = away ? away.textContent : '';
    ok("and is not called unreadable; and draws no size it did not measure",
      (!!away && /not on any machine/.test(text) && !/unreadable|No such file/.test(text))
      && (!!away && !/\b0 B\b/.test(text)),
      (text.replace(/\s+/g, ' ').slice(0, 160)) + " | " + (text.replace(/\s+/g, ' ').slice(0, 160)));
    const run = away && away.querySelector('button[data-action="run"]');
    ok('installed model rows carry no play button; launching lives in the top bar', !run);
  }
  if (!LIVE) {
    const beforeTiers = fixture.models;
    fixture.models = Object.assign({}, beforeTiers, { models: beforeTiers.models.concat([
      { id: 'ds41f-mxfp4', model: '/Volumes/Models/gguf/DeepSeek-V4.1-Flash-MXFP4.gguf', ctx: 65536, onDisk: true,
        gguf: { readable: true, arch: 'deepseek41', name: 'DeepSeek V4.1 Flash', blockCount: 60, fileBytes: 501437415424, ds4Family: true } },
      { id: 'ds4f-renamed-q4', model: '/Volumes/Models/gguf/deepseek-v4-flash-q4_k_m.gguf', ctx: 65536, onDisk: true,
        gguf: { readable: true, arch: 'deepseek4', name: 'DeepSeek V4 Flash', blockCount: 61, fileBytes: 23622320128, ds4Family: true } },
      { id: 'GLM-5.3-Q2K-Q4K', model: '/Volumes/Models/gguf/GLM-5.3-Q2K-Q4K.gguf', ctx: 65536, onDisk: true,
        gguf: { readable: true, arch: 'glm-dsa', name: 'GLM-5.3', blockCount: 78, fileBytes: 276000000000, ds4Family: true } },
      { id: 'ds41f-q2', model: '/Volumes/Models/gguf/DeepSeek-V4.1-Flash-Q2_K.gguf', ctx: 65536, onDisk: true,
        gguf: { readable: true, arch: 'deepseek41', name: 'DeepSeek V4.1 Flash', blockCount: 60, fileBytes: 366145961984, ds4Family: true } },
      { id: 'ergo-mxfp4', model: '/Volumes/Models/gguf/Ergo-MXFP4.gguf', ctx: 65536, onDisk: true,
        gguf: { readable: true, arch: 'ergo', name: 'Amazon Ergo', blockCount: 64, fileBytes: 626012045312, ds4Family: true } },
      { id: 'ergo-iq2-mxfp4', model: '/Volumes/Models/gguf/Ergo-IQ2_XXS-MXFP4-DenseQ8.gguf', ctx: 65536, onDisk: true,
        gguf: { readable: true, arch: 'ergo', name: 'Amazon Ergo', blockCount: 64, fileBytes: 460546539520, ds4Family: true } },
      { id: 'ergo-q2', model: '/Volumes/Models/gguf/Ergo-IQ2_XXS-Q2_K-DenseQ8.gguf', ctx: 65536, onDisk: true,
        gguf: { readable: true, arch: 'ergo', name: 'Amazon Ergo', blockCount: 64, fileBytes: 350622220288, ds4Family: true } },
      { id: 'local-custom', model: '/Volumes/Models/gguf/custom-weights.gguf', ctx: 32768, onDisk: true,
        gguf: { readable: true, arch: 'deepseek4', name: 'Custom Local', blockCount: 30, fileBytes: 10737418240, ds4Family: true } },
    ]) });
    await sleep(1600);
    const pureRow = rowWith('ds41f-mxfp4');
    const ergoPureRow = rowWith('ergo-mxfp4');
    const ergoFreshRow = rowWith('ergo-iq2-mxfp4');
    const ergoSqueezedRow = rowWith('ergo-q2');
    const catalogByFileRow = rowWith('ds4f-renamed-q4');
    const parkedGlmRow = rowWith('GLM-5.3-Q2K-Q4K');
    const squeezedRow = rowWith('ds41f-q2');
    const localRow = rowWith('local-custom');
    const freshRow = rowWith('deepseek-v4-flash');
    const rowTiersOk = pureRow?.querySelector('.model-tier-col')?.dataset.tier === 'pure'
      && ergoPureRow?.querySelector('.model-tier-col')?.dataset.tier === 'pure'
      && ergoFreshRow?.querySelector('.model-tier-col')?.dataset.tier === 'fresh'
      && ergoSqueezedRow?.querySelector('.model-tier-col')?.dataset.tier === 'squeezed'
      && catalogByFileRow?.querySelector('.model-tier-col')?.dataset.tier === 'fresh'
      && parkedGlmRow?.querySelector('.model-tier-col')?.dataset.tier === 'local'
      && squeezedRow?.querySelector('.model-tier-col')?.dataset.tier === 'squeezed'
      && freshRow?.querySelector('.model-tier-col')?.dataset.tier === 'fresh'
      && localRow?.querySelector('.model-tier-col')?.dataset.tier === 'local';
    rowWith('ds41f-q2').click();
    await sleep(300);
    const configSqueezed = $('#config-head')?.classList.contains('has-tier')
      && $('#config-tier')?.dataset.tier === 'squeezed'
      && /Squeezed/.test($('#config-tier')?.textContent || '');
    rowWith('local-custom').click();
    await sleep(300);
    const configLocal = $('#config-tier')?.dataset.tier === 'local'
      && /Local/.test($('#config-tier')?.textContent || '');
    $('#model-picker-toggle').click();
    await sleep(200);
    const pickPure = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'ds41f-mxfp4');
    const pickFreshCollide = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'ds4f-renamed-q4');
    const pickParkedGlm = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'GLM-5.3-Q2K-Q4K');
    const pickLocal = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'local-custom');
    const pickerListOk = pickPure?.querySelector('.picker-row-tier')?.dataset.tier === 'pure'
      && (pickPure?.querySelector('.picker-row-tier')?.textContent || '').trim() === ''
      && !(pickPure?.querySelector('.picker-meta')?.textContent || '').includes('ds41f-mxfp4')
      && pickFreshCollide?.querySelector('.picker-row-tier')?.dataset.tier === 'fresh'
      && (pickFreshCollide?.querySelector('.picker-meta')?.textContent || '').includes('ds4f-renamed-q4')
      && pickParkedGlm?.querySelector('.picker-row-tier')?.dataset.tier === 'local'
      && (pickParkedGlm?.querySelector('.picker-meta')?.textContent || '').includes('GLM-5.3-Q2K-Q4K')
      && pickLocal?.querySelector('.picker-row-tier')?.dataset.tier === 'local'
      && (pickLocal?.querySelector('.picker-meta')?.textContent || '').includes('local-custom');
    const pickSqueezed = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'ds41f-q2');
    const squeezedNoRawId = !!pickSqueezed && !(pickSqueezed.querySelector('.picker-meta')?.textContent || '').includes('ds41f-q2');
    if (pickPure) pickPure.click();
    await sleep(300);
    const btnPure = $('#model-picker-toggle')?.classList.contains('has-tier')
      && $('#model-picker-tier')?.dataset.tier === 'pure'
      && ($('#model-picker-tier')?.textContent || '').trim() === ''
      && !$('#model-picker-tier')?.hidden;
    $('#model-picker-toggle').click();
    await sleep(200);
    const pickLocalAgain = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'local-custom');
    if (pickLocalAgain) pickLocalAgain.click();
    await sleep(300);
    const btnLocalHidden = !$('#model-picker-toggle')?.classList.contains('has-tier')
      && $('#model-picker-tier')?.hidden === true;
    ok('installed rows, model settings header, and top-bar model picker show flush-left quality tier strips (icon-only in picker) and a neutral local fallback',
      rowTiersOk && configSqueezed && configLocal && pickerListOk && squeezedNoRawId && btnPure && btnLocalHidden,
      JSON.stringify({ rowTiersOk, configSqueezed, configLocal, pickerListOk, squeezedNoRawId, btnPure, btnLocalHidden }));
    fixture.models = Object.assign({}, beforeTiers, { models: beforeTiers.models.concat([
      { id: 'ergo-q2', model: '/Volumes/Models/gguf/Ergo-IQ2_XXS-Q2_K.gguf', ctx: 65536, onDisk: true,
        gguf: { readable: true, arch: 'ergo', name: 'Amazon Ergo', blockCount: 64, fileBytes: 368112467968, ds4Family: true } },
    ]) });
    await sleep(1600);
    const legacyErgoSqueezedOk = rowWith('ergo-q2')?.querySelector('.model-tier-col')?.dataset.tier === 'squeezed';
    ok('legacy Ergo-IQ2_XXS-Q2_K.gguf under id ergo-q2 retains the Squeezed tier badge', legacyErgoSqueezedOk);
    fixture.models = beforeTiers;
    await sleep(1600);
    rowWith('deepseek-v4-flash')?.click();
    await sleep(300);
  }
  if (!LIVE) {
    console.log('\n== an entry two machines wrote differently is a question ==');
    const llama = rowWith('llama-70b');
    ok("the row names the machine whose copy differs; and only that row does",
      (!!llama && /differ on Mac mini/.test(llama.textContent))
      && (rows().filter((r) => /differ on/.test(r.textContent)).length === 1),
      (llama ? llama.textContent.replace(/\s+/g, ' ').slice(0, 160) : 'no row'));
    llama.click();
    await sleep(400);
    const box = $('#config-conflicts');
    const boxText = box ? box.textContent.replace(/\s+/g, ' ') : '';
    ok('the panel says what differs, each machine\u2019s value beside it',
      !!box && !box.hidden
        && /Context\s*8192 here · 32768 on Mac mini/.test(boxText)
        && /Temperature\s*Default here · 0\.6 on Mac mini/.test(boxText)
        && /Speculative prefill\s*On here · Default on Mac mini/.test(boxText), boxText.slice(0, 240));
    const keeps = box ? [...box.querySelectorAll('button[data-keep]')] : [];
    ok('one press per machine',
      keeps.length === 2 && keeps.some((b) => /Mac mini/.test(b.textContent)),
      keeps.map((b) => b.textContent).join('|'));
    const mini = keeps.find((b) => b.dataset.keep === '9f1c02e7aa34b8d1');
    if (mini) {
      mini.click();
      await sleep(900);
      ok("a press keeps that machine\\u2019s copy; and the question is gone once answered",
        (!!fixture.lastKeepBody && fixture.lastKeepBody.id === 'llama-70b'
          && fixture.lastKeepBody.nodeId === '9f1c02e7aa34b8d1')
        && ($('#config-conflicts').hidden === true
          && !rows().some((r) => /differ on/.test(r.textContent))),
        (JSON.stringify(fixture.lastKeepBody || null)) + " | " + ($('#config-conflicts').textContent.slice(0, 120)));
    }
    rowWith('deepseek-v4-flash').click();
    await sleep(300);
    ok('an entry with no question has no question drawn', $('#config-conflicts').hidden === true);
  }
  has('a foreign architecture is warned about', 'unsupported model type');

  console.log('\n== a model folder is not an empty registry ==');
  if (LIVE) {
    ok('an on-disk model is offered, not hidden',
      rows().some((r) => !!r.querySelector('.state-dot[data-state="idle"], .state-dot[data-state="ok"]')
        || /running/i.test(r.textContent)), bodyText().slice(0, 200));
  } else {
    $('#models-kind').value = 'folder';
    $('#models-kind').dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }));
    await sleep(400);
    const glmRow = $$('#models-table tbody tr').find((r) => /GLM-5\.3-Flash-Q4\.gguf/.test(r.textContent));
    const foreignRow = $$('#models-table tbody tr').find((r) => /gpt-oss-120b-MXFP4\.gguf/.test(r.textContent));
    ok("a supported file in the folder is shown as not added; an unsupported file is marked unsupported, with no row play button",
      (!!glmRow && /not added/.test(glmRow.textContent) && !glmRow.querySelector('button[data-action="run"]'))
      && (!!foreignRow && /unsupported/.test(foreignRow.textContent) && !foreignRow.querySelector('button[data-action="run"]')),
      (bodyText().slice(0, 300)));
    $('#models-kind').value = 'configured';
    $('#models-kind').dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }));
    await sleep(400);

    console.log('\n== the two filters are two filters ==');
    const modelsFilter = $('#models-search');
    modelsFilter.value = 'flash';
    modelsFilter.dispatchEvent(new doc.defaultView.Event('input', { bubbles: true }));
    await sleep(400);
    const narrowed = rows().length;
    const reqFilter = $('#search');
    reqFilter.value = 'nothing-matches-any-model';
    reqFilter.dispatchEvent(new doc.defaultView.Event('input', { bubbles: true }));
    await sleep(300);
    $('#tab-requests').click();
    await sleep(300);
    $('#tab-models').click();
    await sleep(400);
    ok('and the Requests filter does not empty the models table',
      rows().length === narrowed,
      rows().length + ' rows, was ' + narrowed);
    reqFilter.value = '';
    reqFilter.dispatchEvent(new doc.defaultView.Event('input', { bubbles: true }));
    modelsFilter.value = '';
    modelsFilter.dispatchEvent(new doc.defaultView.Event('input', { bubbles: true }));
    $('#tab-models').click();
    await sleep(400);

    console.log('\n== the state column says where the weights are ==');
    const here = rows().find((r) => r.dataset.modelId === 'glm-4.7-air');
    ok('a model on this machine says so',
      !!here && here.querySelector('.state-dot').textContent === 'on this machine',
      here ? here.querySelector('.state-dot').textContent : 'no row');
    const held = rows().find((r) => r.dataset.modelId === 'ds4f-studio');
    ok('and a model only on another machine names that machine',
      !!held && held.querySelector('.state-dot').textContent === 'on Mac Studio',
      held ? held.querySelector('.state-dot').textContent : 'no row');
    const savedHolders = fixture.models.models.find((m) => m.id === 'glm-4.7-air').holders;
    fixture.models.models.find((m) => m.id === 'glm-4.7-air').holders
      = [{ nodeId: 'a41e07c9d5b2803f', name: 'Mac Studio' }];
    await sleep(900);
    const both = rows().find((r) => r.dataset.modelId === 'glm-4.7-air');
    ok('a model here and on another machine names both',
      !!both && both.querySelector('.state-dot').textContent === 'on this machine, Mac Studio',
      both ? both.querySelector('.state-dot').textContent : 'no row');
    const heldModel = fixture.models.models.find((m) => m.id === 'ds4f-studio');
    const savedHeldHolders = heldModel.holders;
    heldModel.holders = [
      { nodeId: 'a41e07c9d5b2803f', name: 'Mac Studio 1 in the upstairs rendering rack' },
      { nodeId: 'b58f18d0e6c3914a', name: 'Mac Studio 2 beside the living-room television' },
      { nodeId: 'c69e29e1f7d4a25b', name: 'MacBook Pro that travels with the production team' },
    ];
    await sleep(900);
    const many = rows().find((r) => r.dataset.modelId === 'ds4f-studio');
    const css = fs.readFileSync(path.join(DIR, '../console/styles.css'), 'utf8');
    const wraps = many && many.querySelector('.state-dot');
    const wrapsCss = /\.models-workspace #models-table \.model-meta \.state-dot\s*\{[^}]*white-space:\s*normal[^}]*overflow-wrap:\s*anywhere/.test(css)
      && /\.picker-meta\s*\{[^}]*overflow-wrap:\s*anywhere;[^}]*white-space:\s*normal/.test(css);
    ok('long computer names wrap in the model list and picker on narrow screens',
      !!wraps && /upstairs rendering rack/.test(wraps.textContent)
        && /living-room television/.test(wraps.textContent)
        && /production team/.test(wraps.textContent) && wrapsCss,
      (wraps ? wraps.textContent : 'no state dot') + ' | wrapsCss=' + wrapsCss);
    many.click();
    await sleep(700);
    const settingsWraps = $$('#config-facts .state-dot')
      .find((d) => /upstairs rendering rack/.test(d.textContent));
    const settingsCss = /\.installed-facts \.state-dot\s*\{[^}]*white-space:\s*normal[^}]*overflow-wrap:\s*anywhere/.test(css)
      && /\.config-head:not\(\.has-tier\)\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\)/.test(css);
    ok('the model settings facts also let a long computer name wrap',
      !!settingsWraps && /living-room television/.test(settingsWraps.textContent)
        && /production team/.test(settingsWraps.textContent) && settingsCss,
      (settingsWraps ? settingsWraps.textContent : 'no settings state dot') + ' | css=' + settingsCss);
    heldModel.holders = savedHeldHolders;
    fixture.models.models.find((m) => m.id === 'glm-4.7-air').holders = savedHolders;
    await sleep(900);
    const toOpen = rows().find((r) => r.dataset.modelId === 'glm-4.7-air');
    if (toOpen) toOpen.click();
    await sleep(700);
    const stateFact = $$('#config-facts div').find((d) => d.querySelector('dt')
      && d.querySelector('dt').textContent === 'State');
    rowWith('deepseek-v4-flash').click();
  }

  console.log('\n== the catalogue is not in the model list ==');
  if (!LIVE) {
    const t = bodyText();
    ok("a download that is not configured is not in the table; and nothing in the table is offered as a download",
      (!/ds4f-q2(?![\w-])/.test(t))
      && (!$$('#models-table tbody tr').some((r) => r.querySelector('button[data-action="fetch"]'))),
      (t.slice(0, 300)) + " | " + ('a fetch button in the model table'));
    $('#models-fetch-toggle').click();
    await sleep(900);
    $('#models-installed-toggle').click();
    await sleep(400);
  }

  console.log('\n== companions are not chat models ==');
  {
    const t = () => bodyText();
    const select = $('#models-kind');
    const configuredRows = rows().length;
    select.value = 'all';
    select.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }));
    await sleep(400);
    const allRows = rows().length;
    select.value = 'companion';
    select.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }));
    await sleep(400);
    if (rows().length) {
      ok("the companions view is smaller than everything; a companion offers no Run button and is not warned as an unsupported model",
        (rows().length < allRows)
        && (!rows().some((r) => r.querySelector('button[data-action="run"]')))
        && (!rows().some((r) => /unsupported model type/.test(r.textContent))),
        (String(rows().length)) + " | " + (rows().map((r) => r.textContent.replace(/\s+/g, ' ').slice(0, 60)).join(' | ')));
    }
    select.value = 'configured';
    select.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }));
    await sleep(400);
  }

  console.log('\n== launch settings live on the model ==');
  {
    const row = rowWith(LIVE ? 'deepseek-v4-flash' : 'deepseek-v4-flash');
    const btn = row;
    if (btn) {
      btn.click();
      await sleep(600);
      const savedContext = $('#config-ctx').value;
      $('#config-ctx').value = '8192';
      $('#config-ctx').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
      $('#config-ctx').value = savedContext;
      $('#config-ctx').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
      $('#config-ctx').value = '8192';
      $('#config-ctx').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
      $('#config-cancel').click();
      ok('discard restores saved values and hides actions', $('#config-ctx').value === savedContext && $('#config-actions').hidden);
      $('#config-ctx').value = '8192';
      rowWith('deepseek-v4-flash').click();
      await sleep(600);
      ok('clicking the selected row and polling preserve edits', $('#config-ctx').value === '8192');
      const other = rowWith('glm-4.7-air');
      other.dispatchEvent(new doc.defaultView.KeyboardEvent('keydown', {key:'Enter', bubbles:true}));
      {
        const sent = [];
        const hadClipboard = Object.getOwnPropertyDescriptor(win.navigator, 'clipboard');
        Object.defineProperty(win.navigator, 'clipboard', {
          configurable: true,
          value: { writeText: async (t) => { sent.push(t); } },
        });
        $('#config-copy-path').click();
        await sleep(60);
        ok('the press hands over the whole path, not the tail on screen',
          sent.length === 1 && sent[0] === $('#config-full-path').textContent
          && $('#config-copy-path').getAttribute('aria-label') === 'Copied'
          && $('#config-copy-path').title === 'Copied' && !$('#config-copy-path').textContent.trim()
          && !!$('#config-copy-path svg') && $('#config-copy-path').classList.contains('is-done'),
          String(sent[0]).slice(0, 80) + ' | ' + $('#config-copy-path').getAttribute('aria-label'));
        Object.defineProperty(win.navigator, 'clipboard', {
          configurable: true,
          value: { writeText: async () => { throw new Error('denied'); } },
        });
        $('#config-copy-path').click();
        await sleep(60);
        ok('a refused clipboard is said in the press, and the path stays reachable',
          $('#config-copy-path').getAttribute('aria-label') === 'Copy failed'
          && $('#config-copy-path').title === 'Copy failed' && !$('#config-copy-path').textContent.trim()
          && $('#config-copy-path').classList.contains('is-error')
          && !$('#config-fullpath').hidden,
          $('#config-copy-path').getAttribute('aria-label'));
        await until(() => $('#config-copy-path').getAttribute('aria-label') === 'Copy path', 4000 / SPEED);
        if (hadClipboard) Object.defineProperty(win.navigator, 'clipboard', hadClipboard);
      }
      const offered = (sel) => !!$(sel) && !$(sel).closest('label').hidden;
      const drafterSwitches = () => ['#config-mtp', '#config-dspark', '#config-dflash']
        .filter(offered).join(',') || 'none';
      if (!LIVE) {
        rowWith('deepseek-v4-flash').click();
        await sleep(300);
        const paramFact = $$('#config-facts div').find((d) => d.querySelector('dt')?.textContent === 'Parameters');
        ok('model settings shows total and active parameters when reported by the GGUF header',
          !!paramFact && /200B · 16B active/.test(paramFact.textContent),
          paramFact ? paramFact.textContent : 'missing');
        ok('a package with its DSpark support offers that one drafter switch, on by default',
          drafterSwitches() === '#config-dspark' && $('#config-dspark').checked
          && !$('#config-spec').closest('.sec-card').hidden, drafterSwitches());
        rowWith('qwen38-27b').click();
        await sleep(300);
        ok('a model whose own file carries the draft block offers the MTP switch alone, on',
          drafterSwitches() === '#config-mtp' && $('#config-mtp').checked, drafterSwitches());
        rowWith('glm-4.7-air').click();
        await sleep(300);
        ok('an architecture the engine names no draft for is offered no drafter switch',
          drafterSwitches() === 'none' && $('#config-spec').closest('.sec-card').hidden, drafterSwitches());
        rowWith('llama-70b').click();
        await sleep(300);
        ok('nor is a family without one', drafterSwitches() === 'none', drafterSwitches());
      }
      rowWith('deepseek-v4-flash').click();
      ok('switching models restores that model\u2019s saved context', $('#config-ctx').value === savedContext);
      if (!LIVE) {
        rowWith('glm-4.7-air').click();
        await sleep(300);
        ok('an entry with its own idle TTL shows it',
          $('#config-ttl').value === '3600', 'ttl=' + $('#config-ttl').value);
        rowWith('llama-70b').click();
        await sleep(300);
        ok('an entry with none leaves the field empty',
          $('#config-ttl').value === '', 'ttl=' + $('#config-ttl').value);
        {
          const before = fixture.models.models.find((m) => m.id === 'llama-70b');
          const field = $('#config-name-input');
          $('#config-rename').click();
          field.value = '  Office Llama ';
          field.dispatchEvent(new win.Event('input', { bubbles: true }));
          const offered = !$('#config-save').hidden;
          fixture.lastModelsBody = null;
          $('#config-save').click();
          await until(() => $('#config-title').textContent === 'Office Llama' && !$('#config-name').hidden, 3000 / SPEED);
          const listed = rowWith('llama-70b');
          ok('a name typed over the Settings heading is saved by the panel\u2019s own Save and drawn in the list and the panel',
            offered && (fixture.lastModelsBody || {}).title === 'Office Llama'
            && $('#config-title').textContent === 'Office Llama'
            && !!listed && listed.querySelector('.model-title').textContent === 'Office Llama',
            offered + ' | ' + JSON.stringify((fixture.lastModelsBody || {}).title) + ' | ' + $('#config-title').textContent
              + ' | ' + (listed ? listed.querySelector('.model-title').textContent : 'no row'));
          $('#config-rename').click();
          field.value = 'Something else';
          field.dispatchEvent(new win.Event('input', { bubbles: true }));
          $('#config-cancel').click();
          ok('and Discard changes puts the saved name back',
            $('#config-title').textContent === 'Office Llama' && !$('#config-name').hidden
            && field.hidden && field.value === 'Office Llama',
            $('#config-title').textContent + ' | ' + field.value + ' | hidden=' + field.hidden);
          fixture.models.models.find((m) => m.id === 'llama-70b').title = 'Named Elsewhere';
          await until(() => $('#config-title').textContent === 'Named Elsewhere', 3000 / SPEED);
          $('#config-ttl').value = '1800';
          $('#config-ttl').dispatchEvent(new win.Event('input', { bubbles: true }));
          fixture.lastModelsBody = null;
          $('#config-save').click();
          await until(() => !!fixture.lastModelsBody, 3000 / SPEED);
          ok('a save of another setting under a name changed elsewhere leaves that name alone',
            !!fixture.lastModelsBody && !('title' in fixture.lastModelsBody),
            $('#config-title').textContent + ' | ' + JSON.stringify(fixture.lastModelsBody && fixture.lastModelsBody.title));
          fixture.models.models = fixture.models.models.map((m) => (m.id === 'llama-70b' ? before : m));
          await until(() => $('#config-title').textContent !== 'Named Elsewhere', 3000 / SPEED);
        }
        rowWith('deepseek-v4-flash').click();
        await sleep(300);
        ok('a pinned model shows its zero, not an empty field',
          $('#config-ttl').value === '0', 'ttl=' + $('#config-ttl').value);
        rowWith('glm-4.7-air').click();
        await sleep(300);
        ok('an entry with its own sampling shows it back',
          $('#config-temperature').value === '0.7' && $('#config-top_p').value === '0.9'
          && $('#config-min_p').value === '' && $('#config-top_k').value === '',
          'temp=' + $('#config-temperature').value + ' top_p=' + $('#config-top_p').value
          + ' min_p=' + $('#config-min_p').value);
        rowWith('llama-70b').click();
        await sleep(300);
        rowWith('deepseek-v4-flash').click();
        await sleep(300);
        ok('a temperature of zero shows back, not an empty field',
          $('#config-temperature').value === '0' && $('#config-min_p').value === '0.1',
          'temp=' + $('#config-temperature').value + ' min_p=' + $('#config-min_p').value);
      }
      if (!LIVE) {
        $('#config-dspark').checked = false;
        $('#config-dspark').dispatchEvent(new win.Event('change', { bubbles: true }));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        const dsparkOff = fixture.lastModelsBody || {};
        ok('DSpark switched off saves off, the drafter\u2019s file kept, and no key for a switch not drawn',
          dsparkOff.dspark === false && dsparkOff.mtpModel === 'DeepSeek-V4-Flash-DSpark-support-0731.gguf'
          && dsparkOff.mtp === undefined && dsparkOff.dflash === undefined,
          JSON.stringify({ dspark: dsparkOff.dspark, mtpModel: dsparkOff.mtpModel, mtp: dsparkOff.mtp, dflash: dsparkOff.dflash }));
        rowWith('llama-70b').click();
        await sleep(300);
        rowWith('deepseek-v4-flash').click();
        await sleep(300);
        ok('and the off holds: the entry read back draws the switch off',
          offered('#config-dspark') && !$('#config-dspark').checked, 'checked=' + $('#config-dspark').checked);
        $('#config-dspark').checked = true;
        $('#config-dspark').dispatchEvent(new win.Event('change', { bubbles: true }));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        ok('and switched on again it saves on', (fixture.lastModelsBody || {}).dspark === true,
          'dspark=' + (fixture.lastModelsBody || {}).dspark);
        const beforeDflash = fixture.models;
        fixture.models = Object.assign({}, beforeDflash, { models: beforeDflash.models.concat([{
          id: 'glm-5.3-flash', model: '/Volumes/Models/gguf/GLM-5.3-Flash-Q4_K-AttnQ8.gguf',
          ctx: 65536, vision: null, mtpModel: 'GLM-5.3-Flash-DFly2-Q4_K.gguf', mtpDraft: 0,
          prefillChunk: 0, batchedSession: 0, threads: 0, mtp: true, warmWeights: false,
          ssdStreaming: true, ssdStreamingCacheExperts: '8GB', ssdStreamingFullLayers: '0',
          ttl: 0, running: false, onDisk: true,
          gguf: { readable: true, arch: 'glm5-next', name: 'GLM 5.3 Flash', blockCount: 45,
                  contextLength: 1048576, tensorCount: 1412, fileBytes: 186002597184,
                  residentBytes: 186002597184, diskOnlyBytes: 0, expertBytes: 175305129984,
                  ds4Family: true } }]) });
        await sleep(1700);
        rowWith('glm-5.3-flash').click();
        await sleep(300);
        ok('a streamed GLM-5.3 Flash still offers its DFlash selection, alongside the resident MTP setting',
          drafterSwitches() === '#config-mtp,#config-dflash'
          && $('#config-stream').checked && $('#config-mtp').checked && $('#config-dflash').checked, drafterSwitches());
        ok('a streamed GLM model shows Full layers with its value and toggles it with SSD streaming',
          !$('#config-stream-layers').closest('label').hidden
          && !$('#config-stream-layers').disabled
          && $('#config-stream-layers').value === '0',
          'hidden=' + $('#config-stream-layers').closest('label').hidden
          + ' val=' + JSON.stringify($('#config-stream-layers').value));
        $('#config-stream').click();
        await sleep(120);
        const glmOffHidden = $('#config-stream-layers').disabled && $('#config-stream-layers').closest('label').hidden;
        $('#config-stream').click();
        await sleep(120);
        ok('toggling SSD streaming off and on hides and restores Full layers on GLM',
          glmOffHidden && !$('#config-stream-layers').disabled && !$('#config-stream-layers').closest('label').hidden,
          'offHidden=' + glmOffHidden + ' onHidden=' + $('#config-stream-layers').closest('label').hidden);
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        const dflashed = fixture.lastModelsBody || {};
        ok('the same save preserves target streaming, Full layers zero, and DFlash alongside the family’s MTP preference',
          dflashed.ssdStreaming === true && dflashed.ssdStreamingFullLayers === '0'
          && dflashed.dflash === true && dflashed.mtp === true && dflashed.dspark === undefined,
          JSON.stringify({ stream: dflashed.ssdStreaming, layers: dflashed.ssdStreamingFullLayers, dflash: dflashed.dflash, mtp: dflashed.mtp }));
        $('#config-dflash').checked = false;
        $('#config-dflash').dispatchEvent(new win.Event('change', { bubbles: true }));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        const dflashOff = fixture.lastModelsBody || {};
        ok('and DFlash switched off saves off beside MTP still on, the drafter\u2019s file kept',
          dflashOff.dflash === false && dflashOff.mtp === true
          && dflashOff.mtpModel === 'GLM-5.3-Flash-DFly2-Q4_K.gguf' && dflashOff.dspark === undefined,
          JSON.stringify({ dflash: dflashOff.dflash, mtp: dflashOff.mtp, mtpModel: dflashOff.mtpModel }));
        fixture.models = Object.assign({}, beforeDflash, { models: beforeDflash.models.concat([
          {
            id: 'glm-split-only', model: '/Volumes/Models/gguf/GLM-5.3-Flash-Q2.gguf',
            ctx: 65536, running: false, onDisk: false, sliced: true, holders: [],
            ssdStreaming: false, streamsOffered: true, pipelineStreamsOffered: true,
            gguf: { readable: true, arch: 'glm5-next', name: 'GLM 5.3 Flash Q2', blockCount: 45,
                    contextLength: 1048576, fileBytes: 96500000000, residentBytes: 96500000000, ds4Family: true },
          },
          {
            id: 'v41-split-only', model: '/Volumes/Models/gguf/DeepSeek-V4.1-Flash-Q2.gguf',
            ctx: 65536, running: false, onDisk: false, sliced: true, holders: [],
            ssdStreaming: false, streamsOffered: true, pipelineStreamsOffered: false,
            gguf: { readable: true, arch: 'deepseek41', name: 'DeepSeek V4.1 Q2', blockCount: 40,
                    contextLength: 163840, fileBytes: 180000000000, residentBytes: 180000000000, ds4Family: true },
          },
          {
            id: 'v41-whole', model: '/Volumes/Models/gguf/DeepSeek-V4.1-Flash-Q2-Whole.gguf',
            ctx: 65536, running: false, onDisk: true, sliced: false, holders: [],
            ssdStreaming: false, streamsOffered: true, pipelineStreamsOffered: false,
            gguf: { readable: true, arch: 'deepseek41', name: 'DeepSeek V4.1 Whole', blockCount: 40,
                    contextLength: 163840, fileBytes: 180000000000, residentBytes: 180000000000, ds4Family: true },
          },
        ]) });
        await sleep(1700);
        rowWith('glm-split-only').click();
        await sleep(300);
        ok('a split-only Pipeline-streamable model keeps SSD streaming visible in Settings with a Pipeline-mode hint',
          !$('#config-stream').closest('label').hidden
          && /Pipeline mode while split across Macs/.test($('#config-help-stream').textContent)
          && !/\b(slice|shard|rank|coordinator|gguf)\b/i.test($('#config-help-stream').textContent),
          'hidden=' + $('#config-stream').closest('label').hidden + ' hint=' + JSON.stringify($('#config-help-stream').textContent));
        rowWith('v41-split-only').click();
        await sleep(300);
        ok('a split-only DeepSeek V4.1 model hides SSD streaming in Settings because it cannot stream in any split mode',
          $('#config-stream').closest('label').hidden === true,
          'hidden=' + $('#config-stream').closest('label').hidden);
        rowWith('v41-whole').click();
        await sleep(300);
        ok('a whole DeepSeek V4.1 model still shows SSD streaming in Settings with the standard hint',
          !$('#config-stream').closest('label').hidden
          && $('#config-help-stream').textContent === 'Stream weights from disk instead of RAM',
          'hidden=' + $('#config-stream').closest('label').hidden + ' hint=' + JSON.stringify($('#config-help-stream').textContent));
        fixture.models = Object.assign({}, beforeDflash, { models: beforeDflash.models.concat([{
          id: 'glm-5.3-full', model: '/Volumes/Models/gguf/GLM-5.3-UD-IQ2_XXS.gguf',
          ctx: 65536, vision: null, mtpModel: 'GLM-5.3-DFlash2-Q8_0.gguf', mtpDraft: 0,
          prefillChunk: 0, batchedSession: 0, threads: 0, mtp: true, warmWeights: false,
          ssdStreaming: false, ttl: 0, running: false, onDisk: true,
          gguf: { readable: true, arch: 'glm-dsa', name: 'GLM 5.3', blockCount: 78,
                  contextLength: 1048576, tensorCount: 2400, fileBytes: 211527139328,
                  residentBytes: 211527139328, diskOnlyBytes: 0, expertBytes: 200000000000,
                  ds4Family: true } }]) });
        await sleep(1700);
        rowWith('glm-5.3-full').click();
        await sleep(300);
        const glmFullOffHidden = $('#config-stream-layers').closest('label').hidden;
        $('#config-stream').click();
        await sleep(120);
        const glmFullOnShown = !$('#config-stream-layers').closest('label').hidden && !$('#config-stream-layers').disabled;
        $('#config-stream').click();
        await sleep(120);
        ok('glm-dsa also offers Full layers when SSD streaming is enabled',
          glmFullOffHidden && glmFullOnShown && $('#config-stream-layers').closest('label').hidden,
          'off=' + glmFullOffHidden + ' on=' + glmFullOnShown);
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        const fulled = fixture.lastModelsBody || {};
        ok('a full GLM-5.3 entry naming a draft file saves DFlash on, and no DSpark key',
          offered('#config-dflash') && fulled.dflash === true && fulled.dspark === undefined,
          'dflash=' + fulled.dflash + ' dspark=' + fulled.dspark);
        const tpShown = (id) => !$('#' + id).closest('label').hidden;
        ok('a GLM model offers its own splits and not another family\u2019s',
          ['config-tp-kda', 'config-tp-dense', 'config-tp-vocab'].every(tpShown)
          && !['config-tp-attn', 'config-tp-shared', 'config-tp-delta', 'config-tp-merge', 'config-tp-home'].some(tpShown),
          ['kda', 'dense', 'vocab', 'attn', 'shared', 'delta', 'merge', 'home']
            .map((k) => k + ':' + tpShown('config-tp-' + k)).join(' '));
        $('#config-tp-vocab').value = 'on';
        $('#config-tp-vocab').dispatchEvent(new win.Event('change', { bubbles: true }));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        const tpBody = fixture.lastModelsBody || {};
        ok("and the engine\\u2019s variables are a field of their own, saved as typed (+1 more)",
          ($('#config-env') && $('#config-env').type === 'text' && tpBody.extraEnv === '')
          && (tpBody.tpVocabSplit === 'on' && tpBody.tpKdaSplit === '' && tpBody.tpAttnSplit === ''),
          (String(tpBody.extraEnv)) + " | " + (JSON.stringify({ vocab: tpBody.tpVocabSplit, kda: tpBody.tpKdaSplit, attn: tpBody.tpAttnSplit })));
        fixture.models = Object.assign({}, beforeDflash, { models: beforeDflash.models.concat([{
          id: 'muse-spark-test', model: '/Volumes/Models/gguf/Muse-Spark-Open-816B-A42B-UD-IQ2_XXS.gguf',
          ctx: 32768, vision: null, mtpModel: null, mtpDraft: 0,
          prefillChunk: 0, batchedSession: 0, threads: 0, mtp: false, warmWeights: false,
          ssdStreaming: false, ttl: 0, running: false, onDisk: true,
          gguf: { readable: true, arch: 'muse-spark', name: 'Muse Spark Open', blockCount: 62,
                  contextLength: 1048576, tensorCount: 1500, fileBytes: 225551613952,
                  residentBytes: 225551613952, diskOnlyBytes: 0, expertBytes: 200000000000,
                  ds4Family: true } }]) });
        await sleep(1700);
        rowWith('muse-spark-test').click();
        await sleep(300);
        ok("a Muse Spark model offers its attention cut and vocabulary split and no other family\\u2019s (+1 more)",
          (['config-tp-vocab', 'config-tp-attn'].every(tpShown)
          && !['config-tp-kda', 'config-tp-dense', 'config-tp-shared', 'config-tp-delta', 'config-tp-rows', 'config-tp-merge'].some(tpShown))
          && !$('#config-tp-mesh')
          && (drafterSwitches() === 'none'),
          (['kda', 'dense', 'vocab', 'attn', 'shared', 'delta', 'rows', 'merge']
            .map((k) => k + ':' + tpShown('config-tp-' + k)).join(' ')) + " | " + (drafterSwitches()));
        $('#config-stream').click();
        await sleep(100);
        ok('Muse Spark keeps Full layers hidden even when SSD streaming is toggled on',
          !$('#config-stream-cache').closest('label').hidden
          && $('#config-stream-layers').closest('label').hidden
          && $('#config-stream-layers').disabled,
          'layersHidden=' + $('#config-stream-layers').closest('label').hidden);
        $('#config-stream').click();
        await sleep(100);
        fixture.models = Object.assign({}, beforeDflash, { models: beforeDflash.models.concat([{
          id: 'hy4-alias-test', model: '/Volumes/Models/gguf/Hy4-flash-Q4_K_M.gguf',
          ctx: 65536, mtpModel: 'Hy4-flash-DFly2-Q8_0.gguf', dflash: true, onDisk: true,
          ssdStreaming: true,
          gguf: { readable: true, arch: 'hy4', name: 'HY4-Flash', blockCount: 42,
                  contextLength: 1048576, fileBytes: 168347133440, residentBytes: 104986517504,
                  diskOnlyBytes: 63360615936, ds4Family: true } }, {
          id: 'ds41-test', model: '/Volumes/Models/gguf/DeepSeek-V4.1-Flash-Q4.gguf',
          ctx: 65536, onDisk: true, ssdStreaming: true,
          gguf: { readable: true, arch: 'deepseek41', name: 'DeepSeek V4.1 Flash', blockCount: 40,
                  contextLength: 1048576, fileBytes: 518596067328, residentBytes: 315838021632,
                  diskOnlyBytes: 202758045696, ds4Family: true } }, {
          id: 'qwen38-tables-test', model: '/Volumes/Models/gguf/Qwen3.8-Flash-Next-Q4.gguf',
          ctx: 65536, onDisk: true, streamsOffered: true, ssdStreaming: true,
          gguf: { readable: true, arch: 'qwen4exp', name: 'Qwen3.8 Flash Next', blockCount: 30,
                  contextLength: 262144, fileBytes: 202400000000, residentBytes: 100000000000,
                  diskOnlyBytes: 102400000000, ds4Family: true } }, {
          id: 'ergo-test', model: '/Volumes/Models/gguf/Ergo-IQ4_XS.gguf',
          ctx: 65536, onDisk: true, ssdStreaming: true,
          gguf: { readable: true, arch: 'ergo', name: 'Amazon Ergo', blockCount: 48,
                  contextLength: 131072, fileBytes: 90000000000, residentBytes: 75000000000,
                  diskOnlyBytes: 15000000000, ds4Family: true } }]) });
        await sleep(1700);
        rowWith('hy4-alias-test').click();
        await sleep(300);
        const hy4Arch = $$('#config-facts div').find((d) => d.querySelector('dt')?.textContent === 'Architecture');
        ok('the HY4 alias shows the file architecture and offers its DFly2, attention split and full-precision KV',
          hy4Arch?.querySelector('dd')?.textContent === 'hy4'
          && drafterSwitches() === '#config-dflash' && $('#config-dflash').checked
          && ['config-tp-attn', 'config-kv-f32'].every(tpShown),
          $('#config-facts').textContent + ' | ' + drafterSwitches());
        const hy4Ok = $('#config-stream-layers').closest('label').hidden
          && $('#config-stream-layers').disabled
          && !$('#config-ngrams').closest('label').hidden;
        rowWith('ds41-test').click();
        await sleep(300);
        const ds41Ok = $('#config-stream-layers').closest('label').hidden
          && $('#config-stream-layers').disabled
          && !$('#config-ngrams').closest('label').hidden;
        rowWith('qwen38-tables-test').click();
        await sleep(300);
        const qwenOk = $('#config-stream-layers').closest('label').hidden
          && $('#config-stream-layers').disabled
          && !$('#config-ngrams').closest('label').hidden;
        rowWith('ergo-test').click();
        await sleep(300);
        const ergoOk = $('#config-stream-layers').closest('label').hidden
          && $('#config-stream-layers').disabled
          && $('#config-ngrams').closest('label').hidden;
        $('#config-stream').click();
        await sleep(100);
        $('#config-stream').click();
        await sleep(100);
        const ergoToggleOk = $('#config-stream-layers').closest('label').hidden
          && $('#config-stream-layers').disabled;
        ok('Full layers is hidden for non-GLM families and N-grams is shown for Qwen3.8, V4.1, HY4-Flash but hidden for Ergo',
          hy4Ok && ds41Ok && qwenOk && ergoOk && ergoToggleOk,
          JSON.stringify({ hy4Ok, ds41Ok, qwenOk, ergoOk, ergoToggleOk }));
        fixture.models = beforeDflash;
        await sleep(1700);
        rowWith('deepseek-v4-flash').click();
        await sleep(300);
      }
      ok("there is a field for the engine\\'s own arguments; the streaming values follow their switch",
        ($('#config-args') && $('#config-args').type === 'text')
        && ($('#config-stream').type === 'checkbox'
        && $('#config-stream-cache').disabled === !$('#config-stream').checked
        && $('#config-stream-cache').closest('label').hidden === !$('#config-stream').checked),
        (String($('#config-args'))) + " | " + ('checked=' + $('#config-stream').checked));

      if (!LIVE) {
        ok('a non-GLM model that streams draws its expert cache while keeping Full layers hidden',
          $('#config-stream').checked && $('#config-stream-cache').value === '8GB'
          && $('#config-stream-layers').closest('label').hidden
          && $('#config-stream-layers').disabled
          && $('#config-stream-layers').value === '',
          $('#config-stream-cache').value + ' / layersHidden=' + $('#config-stream-layers').closest('label').hidden);
        $('#config-args').value = '--nothink --mtp-exact-sampling';
        $('#config-args').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        const sent = fixture.lastModelsBody || {};
        ok('speculative prefill stays hidden and what the panel does not show still travels',
          $('#config-spec').closest('label').hidden === true
          && sent.specPrefill === false && sent.specPrefillModel === ''
          && sent.specPrefillDraftCtx === 0 && sent.specPrefillMinBytes === 0
          && typeof sent.dspark === 'boolean' && typeof sent.threads === 'number',
          JSON.stringify(sent).slice(0, 240));
        const args = sent.extraArgs;
        ok('and the engine\'s own arguments travel as typed',
          args === '--nothink --mtp-exact-sampling', JSON.stringify(args));
        {
          rowWith('glm-4.7-air').click();
          await sleep(300);
          const summary = $('#config-advanced-summary').textContent;
          const prevArgs = $('#config-args').value;
          $('#config-args').value = '--keep-spec';
          $('#config-args').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
          fixture.lastModelsBody = null;
          $('#config-save').click();
          await sleep(700);
          const kept = fixture.lastModelsBody || {};
          ok('a hidden spec-prefill setting is excluded from the changed count and preserved on save',
            summary === 'Advanced settings (2 changed)'
            && kept.specPrefill === true
            && kept.specPrefillModel === 'DeepSeek-V4-Flash-Q4_K_M.gguf'
            && kept.specPrefillDraftCtx === 262144 && kept.specPrefillMinBytes === 8192,
            summary + ' | ' + JSON.stringify(kept).slice(0, 240));
          $('#config-args').value = prevArgs;
          $('#config-args').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
          $('#config-save').click();
          await sleep(700);
          rowWith('deepseek-v4-flash').click();
          await sleep(300);
        }
        {
          const specLabel = $('#config-spec').closest('label');
          specLabel.hidden = false;
          $('#config-spec').checked = true;
          $('#config-spec').dispatchEvent(new doc.defaultView.Event('change', {bubbles:true}));
          fixture.lastModelsBody = null;
          $('#config-save').click();
          await sleep(700);
          const noDraft = fixture.lastModelsBody || {};
          ok('saving never writes an absent prefill draft name when no readable qwen35 draft is on disk',
            noDraft.specPrefill === false && noDraft.specPrefillModel === ''
            && noDraft.specPrefillDraftCtx === 0 && noDraft.specPrefillMinBytes === 0,
            JSON.stringify(noDraft).slice(0, 240));
          const beforeScan = fixture.scan;
          try {
            const baseScan = beforeScan || JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'scan.json'), 'utf8'));
            fixture.scan = Object.assign({}, baseScan, {
              files: (baseScan.files || []).concat([{
                file: 'Qwen3.5-0.8B-Q4_K_M.gguf',
                path: '/Volumes/Models/gguf/Qwen3.5-0.8B-Q4_K_M.gguf',
                bytes: 415 * 1024 * 1024,
                configured: false,
                gguf: { readable: true, arch: 'qwen35', name: 'Qwen3.5-0.8B', blockCount: 24,
                        contextLength: 262144, tensorCount: 200, fileBytes: 415 * 1024 * 1024,
                        residentBytes: 415 * 1024 * 1024, ds4Family: true },
              }]),
            });
            await sleep(1700);
            rowWith('deepseek-v4-flash').click();
            await sleep(300);
            ok('speculative prefill stays hidden even when a readable qwen35 draft is on disk, and the draft stays out of unconfigured models',
              $('#config-spec').closest('label').hidden === true
              && !rowWith('Qwen3.5-0.8B-Q4_K_M.gguf'),
              'hidden=' + $('#config-spec').closest('label').hidden);
          } finally {
            fixture.scan = beforeScan;
            await sleep(1700);
            rowWith('deepseek-v4-flash').click();
            await sleep(300);
          }
        }
        $('#config-ttl').value = '1800';
        $('#config-ttl').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        ok('the model\u2019s own ttl saves as the number it was given',
          (fixture.lastModelsBody || {}).ttl === '1800',
          JSON.stringify((fixture.lastModelsBody || {}).ttl));
        $('#config-ttl').value = '';
        $('#config-ttl').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        ok('an emptied ttl travels as empty, handing the model to the machine\u2019s',
          (fixture.lastModelsBody || {}).ttl === '',
          JSON.stringify((fixture.lastModelsBody || {}).ttl));
        $('#config-ttl').value = '0';
        $('#config-ttl').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        ok('and a zero ttl saves as the pin it is',
          (fixture.lastModelsBody || {}).ttl === '0',
          JSON.stringify((fixture.lastModelsBody || {}).ttl));
        $('#config-temperature').value = '0.5';
        $('#config-temperature').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        ok('the model\u2019s own temperature saves as the number it was given',
          (fixture.lastModelsBody || {}).temperature === '0.5'
          && (fixture.lastModelsBody || {}).top_p === '',
          'temp=' + JSON.stringify((fixture.lastModelsBody || {}).temperature)
          + ' top_p=' + JSON.stringify((fixture.lastModelsBody || {}).top_p));
        $('#config-temperature').value = '';
        $('#config-temperature').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        ok('an emptied temperature travels as empty, handing the model to the machine\u2019s',
          (fixture.lastModelsBody || {}).temperature === '',
          JSON.stringify((fixture.lastModelsBody || {}).temperature));
        $('#config-top_p').value = '.95';
        $('#config-top_p').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        ok('a decimal typed without its leading zero saves as the number it means',
          (fixture.lastModelsBody || {}).top_p === '0.95',
          'top_p=' + JSON.stringify((fixture.lastModelsBody || {}).top_p));
        $('#config-top_p').value = '095';
        $('#config-top_p').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
        ok("a number with a leading zero turns the save press off; and the note under the fields says which field",
          ($('#config-save').disabled === true)
          && (/Top-p/.test($('#config-note').textContent || '')
          && $('#config-note').dataset.tone === 'err'),
          ('disabled=' + $('#config-save').disabled) + " | " + (JSON.stringify($('#config-note').textContent)));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(500);
        ok("the refused press sends nothing; and the edit the operator made is still in the field",
          (fixture.lastModelsBody === null)
          && ($('#config-top_p').value === '095'),
          (JSON.stringify(fixture.lastModelsBody).slice(0, 160)) + " | " + (JSON.stringify($('#config-top_p').value)));
        $('#config-top_p').value = '0.95';
        $('#config-top_p').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
        ok('fixing the field makes the press live again',
          $('#config-save').disabled === false
          && !/Top-p/.test($('#config-note').textContent || ''),
          'disabled=' + $('#config-save').disabled
          + ' note=' + JSON.stringify($('#config-note').textContent));
        $('#config-top_p').value = '';
        $('#config-top_p').dispatchEvent(new doc.defaultView.Event('input', {bubbles:true}));
        $('#config-ttl').value = '0';
        $('#config-stream').click();
        await sleep(120);
        ok('turning streaming off puts its values away',
          $('#config-stream-cache').disabled && $('#config-stream-cache').closest('label').hidden);
        $('#config-stream').click();
        await sleep(120);
        ok('and turning it back on offers expert cache again while keeping Full layers hidden for non-GLM',
          !$('#config-stream-cache').disabled
          && !$('#config-stream-cache').closest('label').hidden
          && $('#config-stream-layers').disabled
          && $('#config-stream-layers').closest('label').hidden);
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        const stream = fixture.lastModelsBody || {};
        ok('the save carries expert cache and leaves Full layers empty on non-GLM',
          stream.ssdStreaming === true && stream.ssdStreamingCacheExperts === '8GB'
          && stream.ssdStreamingFullLayers === '',
          JSON.stringify(stream).slice(0, 300));
        rowWith('qwen38-flash-next').click();
        await sleep(400);
        ok('a model the engine will not stream is not offered streaming',
          $('#config-stream').closest('label').hidden
          && $('#config-stream-cache').closest('label').hidden
          && $('#config-stream').checked === false
          && $('#config-stream-cache').value === '',
          $('#models-config-form').textContent.replace(/\s+/g, ' ').slice(0, 160));
        $('#config-ctx').value = '16384';
        $('#config-ctx').dispatchEvent(new doc.defaultView.Event('input', {bubbles: true}));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        const refused = fixture.lastModelsBody || {};
        ok("and the save carries no streaming for it (+2 more)",
          (refused.ssdStreaming === false && refused.ssdStreamingCacheExperts === ''
          && refused.ssdStreamingFullLayers === '')
          && (refused.vision === 'mmproj-Qwen3.8-Flash-Next-Q8_0.gguf')
          && (refused.mtp === true && refused.dspark === undefined),
          (JSON.stringify(refused).slice(0, 300)) + " | " + (JSON.stringify(refused.vision)) + " | " + ('mtp=' + refused.mtp + ' dspark=' + refused.dspark));
        rowWith('deepseek-v4-flash').click();
        await sleep(300);
        $('#config-ctx').value = '16384';
        $('#config-ctx').dispatchEvent(new doc.defaultView.Event('input', {bubbles: true}));
        fixture.lastModelsBody = null;
        $('#config-save').click();
        await sleep(700);
        const drafted = fixture.lastModelsBody || {};
        ok('and the save of an entry with its DSpark support sends DSpark on, and not the legacy flag',
          drafted.dspark === true && drafted.mtp === undefined,
          'mtp=' + drafted.mtp + ' dspark=' + drafted.dspark);
        for (const [id, want, what] of [['glm-4.7-air', undefined, 'an architecture with no MTP family'],
                                        ['qwen38-27b', true, 'a header that could not be read, holding the flag']]) {
          rowWith(id).click();
          await sleep(300);
          $('#config-ctx').value = '16384';
          $('#config-ctx').dispatchEvent(new doc.defaultView.Event('input', {bubbles: true}));
          fixture.lastModelsBody = null;
          $('#config-save').click();
          await sleep(700);
          const body = fixture.lastModelsBody || {};
          ok(`the save of ${what} sends the flag as the architecture says`,
            body.mtp === want, id + ' mtp=' + body.mtp);
        }
        const configuredIds = rows()
          .filter((r) => r.dataset.modelId)
          .map((r) => r.dataset.modelId);
        const alpha = configuredIds.slice()
          .sort((a, b) => String(a).localeCompare(String(b)));
        ok("a model whose settings were saved keeps its place in the list; a save answers under the fields",
          (JSON.stringify(configuredIds) === JSON.stringify(alpha))
          && ($('#config-note').dataset.tone === 'ok'
          && $('#config-save').hidden),
          (JSON.stringify(configuredIds)) + " | " + (JSON.stringify($('#config-note').textContent)));
        $('#config-ctx').value = '8192';
        $('#config-ctx').dispatchEvent(new doc.defaultView.Event('input', {bubbles: true}));
        await sleep(120);
      }
      $('#config-cancel').click();
      await sleep(300);
      ok('cancel keeps the selected model visible', $('#models-config').hidden === false);
    }
  }

  console.log('\n== picking another model while one serves keeps the header on Stop ==');
  if (LIVE) {
    if ($('#model-picker').hidden) {
      $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
      await sleep(300);
    }
    const opt = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'glm-4.7-air');
    if (opt) opt.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
    await sleep(400);
    const launchBtn = $('#model-launch');
    ok('picking an idle model while one is serving keeps the header action on Stop without moving the run bar',
      !!launchBtn && launchBtn.classList.contains('btn-stop')
      && /Stop deepseek-v4-flash/.test(launchBtn.title)
      && /deepseek-v4-flash/.test($('#models-run').textContent),
      JSON.stringify({ cls: launchBtn && launchBtn.className, title: launchBtn && launchBtn.title,
        run: $('#models-run').textContent.replace(/\s+/g, ' ').slice(0, 120) }));
  }

  console.log('\n== stopping the loaded model ==');
  const stop = $('#models-run button[data-action="stop"]');
  ok('Stop is present', !!stop);
  if (stop && !stop.disabled) {
    stop.click();
    await sleep(1600);
    const note = $('#models-run-note').textContent;
    ok("the empty state does not repeat filler instructions; unknown run fields are omitted; the stop button is gone with nothing to stop",
      (note === '')
      && (!$$('#models-run .runbar-value').some(n => n.textContent === '\u2014'))
      && (!$('#models-run button[data-action="stop"]')),
      (note));
  }

  let idlePollCheck = null;
  if (LIVE && stop && !stop.disabled) {
    proxyState.stateFetches = 0;
    await sleep(2200);
    const idleFetches = proxyState.stateFetches;
    proxyState.supervisorDown = true;
    await sleep(1500);
    const downShown = !$('#banner').hidden;
    proxyState.supervisorDown = false;
    await sleep(1500);
    const backUp = $('#banner').hidden;
    idlePollCheck = { idleFetches, downShown, backUp };
  }

  console.log('\n== starting a model from the chrome bar ==');
  const pickChrome = async (id, reveal) => {
    if ($('#model-picker').hidden) {
      $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
      await sleep(300);
    }
    let opt = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === id);
    if (!opt && reveal) {
      const more = $('#model-picker-list button[data-picker-more]');
      if (more) {
        more.click();
        await sleep(200);
        opt = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === id);
      }
    }
    if (opt) opt.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
    await sleep(400);
  };
  if (rowWith('glm-4.7-air')) {
    await pickChrome('glm-4.7-air');
    const launchBtn = $('#model-launch');
    ok('Launch is clickable for an idle model', !!launchBtn && launchBtn.disabled === false);
    launchBtn.click();
    await sleep(1600);
    if (idlePollCheck) {
      const resumedFetches = proxyState.stateFetches;
      ok('idle polling skips /state, notices a down supervisor, and resumes /state when a model starts',
        idlePollCheck.idleFetches === 0 && idlePollCheck.downShown && idlePollCheck.backUp && resumedFetches > 0,
        JSON.stringify(Object.assign({ resumedFetches }, idlePollCheck)));
    }
    const after = $('#models-run').textContent.replace(/\s+/g, ' ');
    const stop2 = $('#models-run button[data-action="stop"]');
    if (stop2) { stop2.click(); await sleep(1600); }
    await pickChrome('qwen38-27b', true);
    ok("the run bar followed the write; a broken entry cannot be started",
      (/glm-4\.7-air/.test(after)) && $('#model-launch').disabled === true,
      (after.slice(0, 200)));
  }

  {
    $('#tab-topology').click();
    await sleep(500);
    const openPicker = async () => {
      if ($('#model-picker').hidden) {
        $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(500);
      }
    };
    await openPicker();
    const bad = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'qwen38-27b');
    ok('a currently selected missing entry stays in the picker',
      !!bad, $$('#model-picker-list .picker-row').map((r) => r.dataset.id).join(','));
    if (bad) {
      ok('the picker draws no size for weights it does not hold',
      !/\b0 B\b/.test(bad.textContent), bad.textContent.replace(/\s+/g, ' ').slice(0, 120));
    if (!LIVE) {
    }
    const dot = bad.querySelector('.state-dot');
      ok('the picker says the weights are elsewhere, not ready',
        !!dot && dot.textContent === 'not on any machine' && !/unreadable/.test(bad.textContent),
        bad.textContent.replace(/\s+/g, ' ').slice(0, 120));
      bad.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
      await sleep(700);
      ok('weights on another machine are said in the plan, not in a tooltip',
        /Qwen3\.8-27B-Q6_K\.gguf/.test($('#topo-plan').textContent)
        && $('#model-launch').title === ''
        && $('#model-launch').disabled === true,
        JSON.stringify($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 120))
          + ' | title: ' + JSON.stringify($('#model-launch').title));
      if (!LIVE) {
        await openPicker();
        const held = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'ds4f-studio');
        const heldDot = held && held.querySelector('.state-dot');
        ok('the picker says which machine holds the weights',
          !!heldDot && heldDot.textContent === 'on Mac Studio' && /20(\.0)? GiB/.test(held.textContent),
          held ? held.textContent.replace(/\s+/g, ' ').slice(0, 140) : 'no row');
        if (held) {
          held.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
          await sleep(700);
          const plan = $('#topo-plan').textContent.replace(/\s+/g, ' ');
          const autoLead = $$('#topo-graph .topo-node').find((g) => g.classList.contains('is-selected'));
          ok('picking it leads from the machine that holds it and highlights that machine on the map',
            $('#model-launch').disabled === false && $('#model-launch').textContent === 'Launch'
              && /on Mac Studio/.test($('#model-launch-note').textContent + ' ' + plan)
              && !$('#topo-plan').querySelector('.plan-band.is-bad')
              && !!autoLead && autoLead.dataset.node === 'a41e07c9d5b2803f'
              && ($('#topo-side .side-name') || {}).textContent === 'Mac Studio',
            JSON.stringify({ label: $('#model-launch').textContent, disabled: $('#model-launch').disabled,
                             lead: autoLead && autoLead.dataset.node,
                             side: ($('#topo-side .side-name') || {}).textContent,
                             note: $('#model-launch-note').textContent, plan: plan.slice(0, 200) }));
          const self = $$('#topo-graph .topo-node').find((g) => g.dataset.node === 'c3db55a17267f12d');
          const leadRing = () => $$('#topo-graph .topo-node').find((g) => g.classList.contains('is-selected'));
          const leadName = () => ((leadRing() || { getAttribute: () => '' }).getAttribute('aria-label') || '').split(',')[0];
          if (self) {
            pressToLead(win, self);
            await sleep(600);
            for (const mode of ['single', 'pipeline', 'tensor']) {
              const seg = $('#placement [data-placement="' + mode + '"]');
              if (!seg || seg.hidden) continue;
              seg.click();
              await sleep(400);
              const plan2 = $('#topo-plan').textContent.replace(/\s+/g, ' ');
              ok('leading from a machine without them keeps the lead there, in ' + mode,
                /^Studio-Machine/.test(leadName())
                  && $('#model-launch').disabled === false,
                leadName() + ' | ' + plan2.slice(0, 200));
            }
            $('#placement [data-placement="single"]').click();
            await sleep(300);
            fixture.lastInstanceBody = null;
            fixture.lastClusterLaunch = null;
            $('#model-launch').click();
            await sleep(500);
            const pullNote = $('#pull-weights-note').textContent.replace(/\s+/g, ' ');
            ok('and its press asks to copy them here first',
              $('#pull-weights-dialog').open === true
                && /Mac Studio/.test(pullNote),
              JSON.stringify({ open: $('#pull-weights-dialog').open, note: pullNote.slice(0, 180) }));
            $('#pull-weights-cancel').click();
            await sleep(300);
            ok('and Cancel launches nothing',
              !$('#pull-weights-dialog').open && fixture.lastInstanceBody === null && fixture.lastClusterLaunch === null,
              JSON.stringify({ open: $('#pull-weights-dialog').open, body: fixture.lastInstanceBody,
                               via: fixture.lastClusterLaunch }));
          } else {
            ok('leading from a machine without them keeps the lead there', false,
              $$('#topo-graph .topo-node').map((g) => g.dataset.node).join(','));
          }
        }
      }
      await openPicker();
      const good = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'glm-4.7-air');
      if (good) good.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
      await sleep(600);
      if (!LIVE) {
        const savedPickerModels = JSON.parse(JSON.stringify(fixture.models));
        const savedPickerInstance = JSON.parse(JSON.stringify(fixture.instance));
        const pickerGhost = (id, extra) => Object.assign({
          id, model: '/Volumes/Models/gguf/' + id + '.gguf', ctx: 32768,
          running: false, onDisk: false, holders: [], files: [],
          streamsOffered: true, pipelineStreamsOffered: true,
          gguf: { readable: true, arch: 'deepseek4', name: id, blockCount: 61,
                  fileBytes: 20 * 1024 ** 3, ds4Family: true },
        }, extra || {});
        fixture.models = Object.assign({}, savedPickerModels, {
          models: savedPickerModels.models.concat([
            pickerGhost('ghost-split-mac', { sliced: true }),
            pickerGhost('ghost-running'),
            pickerGhost('ghost-missing'),
          ]),
        });
        fixture.instance = Object.assign({}, savedPickerInstance, {
          state: 'ready', modelId: 'ghost-running', port: 8000, processId: 1234,
          uptimeSeconds: 60, role: 'coordinator',
        });
        await sleep(1200);
        await openPicker();
        const pickerIds = () => $$('#model-picker-list .picker-row').map((r) => r.dataset.id);
        ok('the picker hides missing-everywhere rows by default',
          !pickerIds().includes('qwen38-27b') && !pickerIds().includes('ghost-missing'),
          pickerIds().join(','));
        ok('runnable, away-on-peer, split and running models stay in the picker',
          ['glm-4.7-air', 'ds4f-studio', 'ghost-split-mac', 'ghost-running']
            .every((id) => pickerIds().includes(id)),
          pickerIds().join(','));
        const more = $('#model-picker-list button[data-picker-more]');
        ok('the picker offers a quiet Show N unavailable toggle',
          !!more && more.textContent === 'Show 2 unavailable'
            && more.getAttribute('aria-expanded') === 'false',
          more ? more.textContent : 'no toggle');
        if (more) more.click();
        await sleep(200);
        ok('Show unavailable reveals the missing rows behind the toggle',
          pickerIds().includes('qwen38-27b') && pickerIds().includes('ghost-missing')
            && /Hide 2 unavailable/.test(($('#model-picker-list button[data-picker-more]') || {}).textContent || ''),
          pickerIds().join(','));
        const more2 = $('#model-picker-list button[data-picker-more]');
        if (more2) more2.click();
        await sleep(200);
        const search = $('#model-picker-search');
        search.value = 'ghost-missing';
        search.dispatchEvent(new win.Event('input', { bubbles: true }));
        await sleep(200);
        ok('a filter query still finds a missing entry explicitly',
          pickerIds().includes('ghost-missing'),
          pickerIds().join(','));
        search.value = '';
        search.dispatchEvent(new win.Event('input', { bubbles: true }));
        await sleep(200);
        fixture.models = savedPickerModels;
        fixture.instance = savedPickerInstance;
        await sleep(1200);
      }
    } else {
      ok('weights on another machine are said in the plan, not in a tooltip', false,
        $$('#model-picker-list .picker-row').map((r) => r.dataset.id).join(','));
    }
    $('#tab-models').click();
    await sleep(400);
  }

  console.log('\n== removing a model asks what happens to its files ==');
  const payload = LIVE ? await (await fetch(LIVE + 'models')).json() : fixture.models;
  if (!LIVE) {
    const savedMissingModels = JSON.parse(JSON.stringify(fixture.models));
    const savedMissingPeers = JSON.parse(JSON.stringify(fixture.peers));
    ok('with a paired Mac offline, the Installed list offers no batch cleanup',
      $('#models-missing-strip').hidden === true,
      'hidden=' + $('#models-missing-strip').hidden + ', text=' + $('#models-missing-text').textContent);
    const ghostExtra = (id, extra) => Object.assign({
      id, model: '/Volumes/Models/gguf/' + id + '.gguf', ctx: 32768,
      running: false, onDisk: false, holders: [], files: [],
      streamsOffered: true, pipelineStreamsOffered: true,
      gguf: { readable: true, arch: 'deepseek4', name: id, blockCount: 61,
              fileBytes: 20 * 1024 ** 3, ds4Family: true },
    }, extra || {});
    fixture.models = Object.assign({}, savedMissingModels, {
      models: savedMissingModels.models.concat([
        ghostExtra('cleanup-split', { sliced: true }),
        ghostExtra('cleanup-running', { running: true }),
        ghostExtra('cleanup-with-files', {
          files: [{ name: 'surviving-companion.gguf', bytes: 1024 * 1024, removable: true }],
        }),
      ]),
    });
    fixture.peers = Object.assign({}, savedMissingPeers, {
      peers: savedMissingPeers.peers.filter((p) => !p.offline),
    });
    await sleep(1200);
    ok('with all paired Macs reachable, 2+ missing entries offer one-click cleanup',
      $('#models-missing-strip').hidden === false
        && $('#models-missing-text').textContent === '2 missing from disk'
        && !!$('#models-missing-clean') && $('#models-missing-clean').disabled === false,
      'hidden=' + $('#models-missing-strip').hidden + ', text=' + $('#models-missing-text').textContent);
    const directRemoveTitle = (id) => {
      const button = rowWith(id) && rowWith(id).querySelector('button[data-action="remove-model"]');
      return button ? button.title : '';
    };
    ok('split and running entries are never counted as missing-everywhere',
      !!rowWith('cleanup-split') && !!rowWith('cleanup-running')
        && !/No weights are on disk/.test(directRemoveTitle('cleanup-split'))
        && !/No weights are on disk/.test(directRemoveTitle('cleanup-running'))
        && !/No weights are on disk/.test(directRemoveTitle('cleanup-with-files'))
        && /No weights are on disk/.test(directRemoveTitle('qwen38-27b')),
      rowWith('cleanup-split') ? rowWith('cleanup-split').textContent.replace(/\s+/g, ' ').slice(0, 120) : 'no split row');
    fixture.removeCalls = [];
    $('#models-missing-clean').click();
    await sleep(1600);
    const cleaned = fixture.removeCalls.map((c) => c.id).sort();
    ok('Clean up removes every directly removable missing entry in one press, and nothing else',
      JSON.stringify(cleaned) === JSON.stringify(['deepseek-v4-flash-draft', 'qwen38-27b'])
        && !rows().some((r) => /qwen38-27b|deepseek-v4-flash-draft/.test(r.textContent))
        && !!rowWith('cleanup-split') && !!rowWith('cleanup-running')
        && !!rowWith('cleanup-with-files')
        && !$('#remove-model-dialog').open
        && fixture.removeCalls.every((c) => (c.query || '') === ''),
      JSON.stringify({ calls: fixture.removeCalls,
        left: rows().map((r) => r.dataset.modelId).filter(Boolean).slice(0, 20) }));
    const filesRow = rowWith('cleanup-with-files');
    if (filesRow) {
      filesRow.querySelector('button[data-action="remove-model"]').click();
      await sleep(300);
      ok('a missing entry that still lists files asks about those files before removing',
        $('#remove-model-dialog').open === true
          && $('#remove-model-title').textContent.includes('cleanup-with-files')
          && $$('#remove-model-own .remove-model-file').some((r) => r.textContent.includes('surviving-companion.gguf')),
        $('#remove-model-title').textContent + ' | ' + $('#remove-model-files').textContent.replace(/\s+/g, ' '));
      $('#remove-model-cancel').click();
      await sleep(200);
    }
    fixture.models = savedMissingModels;
    fixture.peers = savedMissingPeers;
    await sleep(1200);
    ok('the strip goes away when a paired Mac is offline again',
      $('#models-missing-strip').hidden === true,
      'hidden=' + $('#models-missing-strip').hidden);
  }
  if (!LIVE) {
    rowWith('qwen38-27b').click();
    await sleep(300);
    const detail = $('#config-missing-remove');
    ok('the detail view offers Remove for a missing-everywhere entry',
      !!$('#config-missing') && $('#config-missing').hidden === false
        && !!detail && detail.dataset.id === 'qwen38-27b'
        && /Remove "qwen38-27b" from the registry/.test(detail.title),
      JSON.stringify({ hidden: $('#config-missing') && $('#config-missing').hidden,
        id: detail && detail.dataset.id, title: detail && detail.title }));
    fixture.removeCalls = [];
    if (detail) detail.click();
    await sleep(1600);
    ok('the detail Remove calls DELETE directly, with no file-delete dialog',
      !$('#remove-model-dialog').open
        && fixture.removeCalls.length === 1 && fixture.removeCalls[0].id === 'qwen38-27b'
        && !rows().some((r) => r.textContent.includes('qwen38-27b')),
      JSON.stringify(fixture.removeCalls));
    fixture.models = JSON.parse(JSON.stringify(payload));
    fixture.removeCalls = [];
    await sleep(1200);
  }
  {
    const row = rowWith('qwen38-27b');
    const rm = row && row.querySelector('button[data-action="remove-model"]');
    ok('a model can be removed', !!rm && rm.disabled === false);
    const missingTrash = !!rm && !rm.hidden && rm.classList.contains('btn-icon')
      && !!rm.querySelector('svg') && /No weights are on disk/.test(rm.title);
    const missingCss = fs.readFileSync(path.join(DIR, 'styles.css'), 'utf8');
    if (!LIVE) ok('a missing-everywhere row keeps its trash-can Remove visible without hover',
      missingTrash && rm.classList.contains('is-missing-remove')
        && /#models-table tr \.btn-danger\.is-missing-remove\s*\{[^}]*visibility:\s*visible/.test(missingCss),
      rm ? rm.className + ' | ' + rm.title : 'no button');
    const desktopShow = (missingCss.match(/^#models-table tr:hover \.btn-danger[^\n]*$/m) || [''])[0];
    if (!LIVE) ok('a selected row does not keep its trash can visible without a hover',
      /#models-table tr:hover \.btn-danger/.test(desktopShow) && !/aria-selected/.test(desktopShow),
      desktopShow);
    if (!LIVE) ok('the Models workspace stacks on small tablets and widens the list on tablet landscape',
      missingCss.includes('@media (max-width: 56.25rem) {\n #view-models { height:auto; }')
        && missingCss.includes('@media (min-width: 56.25rem) and (max-width: 77.5rem) {\n'
          + ' .models-workspace { grid-template-columns:minmax(20rem,42%) minmax(0,1fr); }'),
      (missingCss.match(/@media \(min-width: 56\.25rem\)[^\n]*/) || [''])[0]);
    if (missingTrash) {
      fixture.removeCalls = [];
      rm.click();
      await sleep(1600);
      ok('a missing-everywhere row Remove calls DELETE directly, with no file-delete dialog',
        !$('#remove-model-dialog').open
          && !rows().some((r) => r.textContent.includes('qwen38-27b'))
          && (LIVE || (fixture.removeCalls.length === 1
            && fixture.removeCalls[0].id === 'qwen38-27b'
            && fixture.lastRemove && fixture.lastRemove.file === false)),
        (LIVE ? 'the live server was asked' : JSON.stringify(fixture.lastRemove)));
    } else if (rm) {
      rm.click();
      await sleep(400);
      ok("the press opens the question and removes nothing (+2 more)",
        ($('#remove-model-dialog').open === true && !!rowWith('qwen38-27b'))
        && ($('#remove-model-title').textContent.includes('qwen38-27b'))
        && ($('#remove-model-files').hidden === true && $('#remove-model-files-go').hidden === true),
        ('open: ' + $('#remove-model-dialog').open
        + ', row still there: ' + !!rowWith('qwen38-27b')) + " | " + ($('#remove-model-title').textContent) + " | " + ($('#remove-model-files').textContent.replace(/\s+/g, ' ')));
      $('#remove-model-cancel').click();
      await sleep(300);
      rowWith('qwen38-27b').querySelector('button[data-action="remove-model"]').click();
      await sleep(300);
      $('#remove-model-row').click();
      await sleep(1600);
      ok('the row press takes the row, and asks for no file',
        !rows().some((r) => r.textContent.includes('qwen38-27b'))
        && (LIVE || fixture.lastRemove.file === false),
        LIVE ? 'the live server was asked' : JSON.stringify(fixture.lastRemove));
    }
  }
  {
    const entry = (payload.models || []).find((m) => m.id === 'glm-4.7-air');
    const row = entry && rowWith('glm-4.7-air');
    if (row && entry && (entry.files || []).length) {
      row.querySelector('button[data-action="remove-model"]').click();
      await sleep(400);
      const own = entry.files.filter((f) => f.removable);
      const kept = entry.files.filter((f) => !f.removable);
      const ownRows = $$('#remove-model-own .remove-model-file');
      const keptRows = $$('#remove-model-kept .remove-model-file');
      ok("the question is grouped: the files this machine owns under their heading, the shared ones dimmed under theirs (+2 more)",
        (ownRows.length === own.length && keptRows.length === kept.length
        && $('#remove-model-own-head').hidden === (own.length === 0)
        && $('#remove-model-kept-head').hidden === (kept.length === 0))
        && ([...ownRows, ...keptRows].every((r) => entry.files.some((f) => r.textContent.includes(f.name)
          && r.textContent.includes(win.__ds4bytes(f.bytes)))))
        && (win.document.activeElement === $('#remove-model-cancel')),
        (ownRows.length + ' own rows, ' + keptRows.length + ' kept rows') + " | " + ([...ownRows, ...keptRows].map((d) => d.textContent.replace(/\s+/g, ' ')).join(' | ')) + " | " + (win.document.activeElement && win.document.activeElement.id));
      const freed = own.reduce((s, f) => s + f.bytes, 0);
      const go = $('#remove-model-files-go');
      const all = $('#remove-model-all');
      const ownBoxes = () => $$('#remove-model-own input[type="checkbox"]');
      const boxes = ownBoxes();
      const keptBoxes = $$('#remove-model-kept input[type="checkbox"]');
      ok("only the main file starts picked, and the press names its size; a shared file is no choice: its box is drawn but it does not go",
        (boxes.length === own.length
        && boxes[0].checked === true && boxes.slice(1).every((b) => b.checked === false)
        && go.hidden === false && go.disabled === false
        && go.textContent.includes(win.__ds4bytes(own[0].bytes)))
        && (keptBoxes.length === kept.length && keptBoxes.every((b) => b.disabled === true)),
        (boxes.length + ' boxes, go: ' + go.textContent) + " | " + (keptBoxes.length + ' kept boxes'));
      if (own.length > 1) {
        ok('Select all reads the middle state while only some are picked',
          $('#remove-model-all-wrap').hidden === false
          && all.indeterminate === true && all.checked === false,
          'checked: ' + all.checked + ', indeterminate: ' + all.indeterminate);
        ownBoxes()[1].click();
        await sleep(200);
        ok("checking a file moves its weight onto the press; Select all reads full when every file this machine owns is picked",
          (go.textContent.includes(win.__ds4bytes(freed)))
          && (all.checked === true && all.indeterminate === false),
          (go.textContent) + " | " + ('checked: ' + all.checked + ', indeterminate: ' + all.indeterminate));
        all.click();
        await sleep(200);
        ok('Select all unticks every file, and the press names no size and does not go',
          ownBoxes().every((b) => b.checked === false) && go.disabled === true
          && go.textContent === 'Delete',
          go.textContent + ', disabled: ' + go.disabled);
        all.click();
        await sleep(200);
        ok('Select all ticks every file back, and the press carries the full answer',
          ownBoxes().every((b) => b.checked === true) && go.textContent.includes(win.__ds4bytes(freed)),
          go.textContent);
        ownBoxes()[1].click();
        await sleep(200);
      }
      if (LIVE) {
        $('#remove-model-cancel').click();
        await sleep(200);
      } else {
        const saved = JSON.parse(JSON.stringify(fixture.models));
        go.click();
        await sleep(1600);
        ok('the press that asks takes the row and the file the default picked',
          !rows().some((r) => r.textContent.includes('glm-4.7-air'))
          && Array.isArray(fixture.lastRemove.file)
          && fixture.lastRemove.file.length === 1
          && fixture.lastRemove.file[0] === own[0].name
          && fixture.lastRemove.deleted.length === 1
          && fixture.lastRemove.kept.length === entry.files.length - 1,
          JSON.stringify(fixture.lastRemove));
        fixture.models = saved;
        await sleep(1600);
        const again = JSON.parse(JSON.stringify(fixture.models));
        rowWith('glm-4.7-air').querySelector('button[data-action="remove-model"]').click();
        await sleep(400);
        const boxes2 = $$('#remove-model-own input[type="checkbox"]');
        boxes2[0].click();
        await sleep(200);
        $$('#remove-model-own input[type="checkbox"]')[1].click();
        await sleep(200);
        $('#remove-model-files-go').click();
        await sleep(1600);
        const taken = [own[1].name];
        const spareKept = fixture.lastRemove.kept.find((k) => k.name === own[0].name);
        ok('the boxes the operator set are the request the machine gets',
          !rows().some((r) => r.textContent.includes('glm-4.7-air'))
          && Array.isArray(fixture.lastRemove.file)
          && fixture.lastRemove.file.length === taken.length
          && taken.every((n) => fixture.lastRemove.file.includes(n))
          && fixture.lastRemove.deleted.length === taken.length
          && !!spareKept && spareKept.why === 'the request did not name this file',
          JSON.stringify(fixture.lastRemove));
        fixture.models = again;
      }
    }
  }

  if (!LIVE) {
    const savedModels = JSON.parse(JSON.stringify(fixture.models));
    fixture.models.models.splice(0, 0, {
      id: 'qwen38-mixed',
      files: [
        { name: 'Qwen3.8-Flash-Next-Layers18-47-Q8GateUp-MXFP4Down-Q8Other-imatrix.gguf', bytes: 189 * 1024 * 1024 * 1024, removable: true },
        { name: 'mmproj-Qwen3.8-Flash-Next-Q8_0.gguf', bytes: 588 * 1024 * 1024, removable: false, why: 'also the weight file of qwen38-q4k' },
        { name: 'Qwen3.5-0.8B-Q4_K_M.gguf', bytes: 415 * 1024 * 1024, removable: false, why: 'also the weight file of Qwen3.5-0.8B-Q4_K_M' },
      ],
    });
    await sleep(1800);
    const mixedRow = rowWith('qwen38-mixed');
    if (mixedRow) {
      mixedRow.querySelector('button[data-action="remove-model"]').click();
      await sleep(400);
      const mixedBoxes = $$('#remove-model-own input[type="checkbox"]');
      const mixedGo = $('#remove-model-files-go');
      ok('a model with one deletable file asks with one box and no Select all',
        mixedBoxes.length === 1 && mixedBoxes[0].checked === true
        && $('#remove-model-all-wrap').hidden === true
        && $('#remove-model-kept-head').hidden === false
        && mixedGo.textContent.includes(win.__ds4bytes(189 * 1024 * 1024 * 1024)),
        mixedGo.textContent + ', all hidden: ' + $('#remove-model-all-wrap').hidden);
      mixedGo.click();
      await sleep(1600);
      ok('the one deletable file is the one the press takes',
        !rows().some((r) => r.textContent.includes('qwen38-mixed'))
        && (fixture.lastRemove.file === true || Array.isArray(fixture.lastRemove.file))
        && fixture.lastRemove.deleted.length === 1
        && fixture.lastRemove.deleted[0].name.startsWith('Qwen3.8-Flash-Next-Layers')
        && fixture.lastRemove.kept.length === 2,
        JSON.stringify(fixture.lastRemove));
    }
    fixture.models = savedModels;
    await sleep(1800);
  }

  console.log('\n== adding a model ==');
  const toggle = $('#models-add-toggle');
  toggle.click();
  await sleep(1400);
  ok("the panel opened; the scan ran; an already registered file is not offered; a component is not offered",
    ($('#models-add').hidden === false)
    && (bodyText().includes('GLM-5.3-Flash-Q4.gguf'))
    && (bodyText().includes('gpt-oss-120b-MXFP4.gguf'))
    && (!$$('#models-scan-list .scan-file').some((n) => n.textContent === 'DeepSeek-V4-Flash-Q4_K_M.gguf'))
    && (!$$('#models-scan-list .scan-file').some((n) => /mmproj/.test(n.textContent))
      && !Array.from($('#add-model').options).some((o) => /mmproj/.test(o.value))),
    (bodyText().slice(0, 400)) + " | " + ($$('#models-scan-list .scan-file').map((n) => n.textContent).join(',')) + " | " + ($$('#models-scan-list .scan-file').map((n) => n.textContent).join(',')
      + ' | ' + Array.from($('#add-model').options).map((o) => o.value).join(',')));
  fixture.scan.files.push({ file: 'GLM-5.3-DFlash2-Q8_0.gguf',
    gguf: { arch: 'dflash2', readable: true, contextLength: 32768 } });
  fixture.scan.files.push({ file: 'DeepSeek-V4-Flash-DSpark-support-0731.gguf',
    gguf: { arch: 'deepseek4-dspark', readable: true, contextLength: 0 } });
  fixture.scan.files.push({ file: 'Hy4-flash-DFly2-Q8_0.gguf',
    gguf: { arch: 'dfly2', readable: true, contextLength: 0 } });
  await sleep(600);
  ok('a draft file is not offered either',
    !$$('#models-scan-list .scan-file').some((n) => /DFlash2|DFly2|DSpark-support/.test(n.textContent))
      && !Array.from($('#add-model').options).some((o) => /DFlash2|DFly2|DSpark-support/.test(o.value)),
    $$('#models-scan-list .scan-file').map((n) => n.textContent).join(',')
      + ' | ' + Array.from($('#add-model').options).map((o) => o.value).join(','));
  fixture.scan.files = fixture.scan.files.filter((f) => !/DFlash2|DFly2|DSpark-support/.test(f.file));
  await sleep(600);
  if (!LIVE) {
    const savedModels = fixture.models;
    if ($('#model-picker').hidden) { $('#model-picker-toggle').click(); await sleep(300); }
    const row = $$('#model-picker-list .picker-row')
      .find((r) => r.dataset.id === 'deepseek-v4-flash' && r.dataset.blend !== '1');
    if (row) { row.click(); await sleep(500); }
    const without = JSON.parse(JSON.stringify(savedModels));
    without.models = without.models.filter((m) => m.id !== 'deepseek-v4-flash');
    fixture.models = without;
    await sleep(1400);
    ok('a model the registry dropped leaves the selector, not "(gone)"',
      $('#model-picker-label').textContent === 'Select a model',
      $('#model-picker-label').textContent);
    fixture.models = savedModels;
    await sleep(1400);
    $('#tab-models').click();
    await sleep(600);
  }
  has('an unreadable file says why', LIVE ? 'no general.architecture' : 'truncated');
  const select = $('#add-model');
  {
    const offered = Array.from(select.options).map((o) => o.value);
    const scanned = $$('#models-scan-list .scan-file').map((n) => n.textContent);
    const foreignInput = $('#models-scan-list input[value="gpt-oss-120b-MXFP4.gguf"]');
    const foreignRow = foreignInput && foreignInput.closest('.scan-row');
    ok("only supported readable files are selectable; unreadable and unsupported files are disabled with reasons",
      (offered.length > 0 && offered.every((v) => scanned.includes(v)))
      && (!offered.includes('partial-download.gguf'))
      && (!offered.includes('gpt-oss-120b-MXFP4.gguf'))
      && (!!foreignInput && foreignInput.disabled === true
        && !!foreignRow && /unsupported model type/.test(foreignRow.textContent)),
      ('offered ' + offered.join(',') + ' | scanned ' + scanned.join(',')) + " | " + (foreignRow ? foreignRow.textContent : 'no foreign row'));
  }
  ok("the actual id is derived; the actual context is the trained length",
    ($('#add-id').value === 'glm-5.3-flash-q4')
    && ($('#add-ctx').value === '131072'),
    ($('#add-id').value) + " | " + ($('#add-ctx').value));
  const RULE_IDS = ['config-ttl', 'config-temperature', 'config-top_p', 'config-top_k', 'config-min_p',
    'config-max_tokens'];
  ok("an empty model setting carries the mock\\u2019s own tip, under its name (+3 more)",
    (RULE_IDS.every((id) => ($('#' + id).closest('label').querySelector('.field-hint') || {}).textContent))
    && (RULE_IDS.every((id) => $('#' + id).placeholder === 'Default'))
    && (!$('#config-stream-cache').hasAttribute('placeholder')
    && !$('#config-stream-layers').hasAttribute('placeholder')
    && !$('#config-args').hasAttribute('placeholder'))
    && ($$('[placeholder]').every((n) => n.type === 'search' || n.id === 'chat-input' || n.id === 'config-name-input'
      || n.id.startsWith('engine-') || RULE_IDS.includes(n.id))),
    ($('#config-ttl').closest('label').querySelector('.field-hint').textContent) + " | " + (RULE_IDS.map((id) => $('#' + id).placeholder).join(',')) + " | " + ('cache=' + $('#config-stream-cache').placeholder
    + ' layers=' + $('#config-stream-layers').placeholder
    + ' args=' + $('#config-args').placeholder) + " | " + ($$('[placeholder]').map((n) => n.id || n.type).join(',') || 'nothing has a prompt'));
    const iconCss = fs.readFileSync(path.join(DIR, 'styles.css'), 'utf8');
    const heldRow = $('#models-table tbody tr');
    await sleep(900);
  const selectedScan = $('#models-scan-list input:checked');
  $('#add-id').value = 'temporary-edit';
  await sleep(700);
  ok('polling preserves a registration edit', $('#add-id').value === 'temporary-edit');
  $('#add-id').value = 'glm-5.3-flash-q4';
  $('#models-add-form').dispatchEvent(new doc.defaultView.Event('submit', { bubbles: true, cancelable: true }));
  await sleep(1600);
  ok("the new model is in the table; the panel closed the loop: the file is no longer offered",
    (rows().some((r) => r.dataset.modelId === 'glm-5.3-flash-q4' || /GLM 5\.3 Flash/i.test(r.textContent)))
    && (!$('#add-model').options.length || !/GLM-5\.3-Flash-Q4/.test($('#add-model').options[0].value)),
    (Array.from($('#add-model').options).map((o) => o.value).join(',')));

  await fetchSuite();

  console.log('\n== nothing threw ==');
}

async function chromeNavSuite() {
  console.log('\n== a press about the plan walks to the plan\'s screen ==');
  if (PLAIN || LEGACY || READONLY) {
    console.log('  (picker and strategy modes: a server without the contract has no plan to name)');
    return;
  }
  const chosenSeg = () => $('#placement [data-placement][aria-checked="true"]');
  const startPlacement = chosenSeg() ? chosenSeg().dataset.placement : 'single';
  const startModel = win.localStorage.getItem('ds4-console-selected-model');
  $('#tab-models').click();
  await sleep(400);

  chosenSeg().click();
  await sleep(300);
  ok('pressing the strategy already chosen does not move the reader',
    doc.body.dataset.tab === 'models',
    'tab=' + doc.body.dataset.tab);

  const other = Array.from(doc.querySelectorAll('#placement [data-placement]'))
    .find((b) => b.dataset.placement !== startPlacement && !b.disabled);
  if (!other) {
    console.log('  (one machine: no second strategy is offered, so no walk to ask for)');
    return;
  }
  await sleep(700);
  const preLabel = ($('#model-picker-label').textContent || '').trim();
  other.click();
  await sleep(400);
  const pressedLabel = $('#strategy-label').textContent;
  ok("changing the strategy walks to Topology; and the walk leaves the chrome as the press left it",
    (doc.body.dataset.tab === 'topology')
    && (($('#model-picker-label').textContent || '').trim() === preLabel
      && other.getAttribute('aria-checked') === 'true'),
    ('tab=' + doc.body.dataset.tab) + " | " + (JSON.stringify({ labelNow: ($('#model-picker-label').textContent || '').trim(),
      labelPre: preLabel,
      seg: other.getAttribute('aria-checked') })));

  $('#tab-models').click();
  await sleep(400);
  $('#model-picker-toggle').click();
  await sleep(300);
  const rows = $$('#model-picker-list .picker-row');
  const target = rows.find((r) => r.dataset.id && !r.dataset.blend
    && r.dataset.id !== startModel) || rows[0];
  const pickedId = target ? target.dataset.id : null;
  if (target) target.click();
  await sleep(400);
  ok('picking a model from another screen walks to Topology',
    pickedId !== null && doc.body.dataset.tab === 'topology',
    'picked=' + pickedId + ' tab=' + doc.body.dataset.tab);
  ok('the strategy says Auto for the plan\u2019s own pick, and a strategy\u2019s name once it is pressed',
    pressedLabel === other.querySelector('b').textContent && $('#strategy-label').textContent === 'Auto',
    'pressed=' + pressedLabel + ' after pick=' + $('#strategy-label').textContent);

  $('#placement [data-placement="' + startPlacement + '"]').click();
  await sleep(300);
  $('#model-picker-toggle').click();
  await sleep(300);
  const back = $$('#model-picker-list .picker-row')
    .find((r) => r.dataset.id === startModel);
  if (back) back.click();
  await sleep(400);
}


async function fetchSuite() {
  console.log('\n== fetching a model ==');
  const toggle = $('#models-fetch-toggle');
  ok("Fetch model is offered; the panel is closed until it is asked for",
    (!!toggle && toggle.hidden === false)
    && ($('#models-fetch').hidden === true));
  toggle.click();
  await sleep(1400);
  {
    $('#models-token').click();
    await sleep(200);
    $('#hf-token-value').value = 'hf_fixture_token';
    $('#hf-token-value').dispatchEvent(new win.Event('input', { bubbles: true }));
    fixture.lastTokenBody = null;
    $('#hf-token-save').click();
    await sleep(700);
    ok('saving hands the value over and closes',
      (LIVE || (fixture.lastTokenBody || {}).token === 'hf_fixture_token')
      && !$('#hf-token-dialog').open,
      JSON.stringify(fixture.lastTokenBody || null).slice(0, 120)
        + ' open=' + $('#hf-token-dialog').open);
    $('#models-token').click();
    await sleep(200);
    const remove = $('#hf-token-dialog').querySelector('.hf-token-remove');
    fixture.lastTokenBody = null;
    if (remove) remove.click();
    await sleep(700);
    const afterToken = win.document.activeElement;
    if (LIVE) {
      $('#models-token').click();
      await sleep(400);
      $('#hf-token-cancel').click();
      await sleep(300);
    } else {
      ok('removing takes it away again',
        (fixture.lastTokenBody || {}).token === '',
        JSON.stringify(fixture.lastTokenBody || null).slice(0, 80));
    }
    $('#models-token').click();
    await sleep(200);
    fixture.lastTokenBody = null;
    $('#hf-token-cancel').click();
    await sleep(300);
  }

  if (!LIVE) {
    const reads = fixture.catalogReads;
    const installed = $('#models-installed-toggle');
    installed.click();
    await sleep(300);
    toggle.click();
    await sleep(300);
    installed.click();
    await sleep(2600);
    toggle.click();
    await sleep(2600);
  }

  if (!LIVE) {
    const reads = fixture.catalogReads;
    const was = fixture.localBuild;
    fixture.localBuild = Object.assign({}, was, { git: 'a-different-build' });
    await sleep(2600);
    ok('a server that comes back as a different build drops what the old one answered',
      fixture.catalogReads > reads, reads + ' reads then ' + fixture.catalogReads);
    fixture.localBuild = was;
    await sleep(2600);
  }

  const rowFor = (id) => {
    const row = $$('#models-fetch-list .dl-variant').find((r) => r.dataset.variant === id) || null;
    const fold = row && row.closest('details.dl-others');
    if (fold) fold.open = true;
    return row;
  };
  const text = (r) => (r ? r.textContent : '(no such row)').replace(/\\s+/g, ' ');
  if (!LIVE) {
    const lead = (name) => {
      const card = $$('#models-fetch-list .dl-card').find((c) => c.dataset.package === name);
      return card ? card.querySelector('.dl-variant.is-main') : null;
    };
    const v4 = lead('DeepSeek V4 Flash'), glm = lead('GLM 5.3 Flash');
    ok('each model leads with the largest size these machines can run, or the one already here',
      !!v4 && v4.dataset.variant === 'ds4f-q4'
      && /Runs on this Mac/.test(text(v4.querySelector('.dl-fit')))
      && !!glm && glm.dataset.variant === 'glm53-q2',
      (v4 ? v4.dataset.variant + ' ' + text(v4.querySelector('.dl-fit')) : 'no V4 card')
        + ' | ' + (glm ? glm.dataset.variant : 'no GLM card'));
    const glmFit = glm ? text(glm.querySelector('.dl-fit')) : '(no GLM row)';
    ok('a package whose numbers ask for two Macs is placed by them, not by its label',
      /Needs 2 Macs with 128 GB each|Runs on your 2 Macs|Runs on 2 of your Macs/.test(glmFit)
      && !/Runs on this Mac/.test(glmFit), glmFit);
    const ramBar = $('#models-fetch-rambar');
    const allCards = $$('#models-fetch-list .dl-card').length;
    const shownVariants = $$('#models-fetch-list .dl-variant').length;
    const noFilterPills = !ramBar || ramBar.querySelectorAll('.dl-ram-pill').length === 0;
    ok('the downloads memory bar shows the cluster Macs without redundant filter pills, and shows every size row',
      !!ramBar && !ramBar.hidden
      && ramBar.querySelectorAll('.dl-mac-chip').length >= 1
      && /GB/.test(text(ramBar))
      && noFilterPills
      && shownVariants > allCards,
      text(ramBar) + ' | variants=' + shownVariants + ' | cards=' + allCards);

    const prevPick = fixture.setupPick;
    const prevBuild = fixture.localBuild;
    fixture.setupPick = {
      macs: [],
      memoryBytes: 384 * 1073741824,
      candidates: [],
      pick: null,
      catalog: [
        { id: 'glm53-q4', fits: true, fitsSingle: false, mode: 'cluster', machines: 2,
          minTotalGb: 256, residentBytes: Math.round(173.2 * 1073741824), text: 'Runs across your 2 Macs' },
      ],
    };
    fixture.localBuild = Object.assign({}, prevBuild, { git: 'planner-catalog-fit-check' });
    await sleep(2600);
    const plannedRow = rowFor('glm53-q4');
    const plannedText = text(plannedRow);
    const plannedFit = plannedRow ? text(plannedRow.querySelector('.dl-fit')) : '(no row)';
    ok('downloads uses the planner catalog fit verdict and shows resident RAM beside download size',
      /Runs across your 2 Macs/.test(plannedFit)
      && /173 GiB in RAM/.test(plannedText)
      && /173\.2 GiB/.test(plannedText),
      plannedFit + ' | ' + plannedText.slice(0, 140));
    fixture.setupPick = prevPick;
    fixture.localBuild = prevBuild;
    await sleep(2600);
  }
  const unrunnable = LIVE ? 'tiny-side' : 'qwen38-vision';
  const split = LIVE ? 'tiny-two' : 'ds4f-q4-split';
  const sized = LIVE ? 'tiny-run' : 'ds4f-q2';
  ok("support files are not offered as standalone models; a split package contains every file; the size is the script\\u2019s own words",
    (!rowFor(unrunnable))
    && (new RegExp(LIVE ? '2 files' : '11 files').test(text(rowFor(split))))
    && (new RegExp(LIVE ? '0\\.5 KB' : '81 GiB').test(text(rowFor(sized)))
    && !/81 GB/.test(text(rowFor(sized)))),
    (text(rowFor(split))) + " | " + (text(rowFor(sized))));
  if (!LIVE) {
    ok('each package says which machine it runs on',
      /96 \/ 128 GB/.test(text(rowFor('ds4f-q2'))), text(rowFor('ds4f-q2')));
    const withEncoder = rowFor('glm53-q4');
    ok("a package with a vision encoder lists its files; and the launch it needs is stated with it",
      (/GLM-5.3-Flash-Vision-Encoder\.gguf/.test(text(withEncoder)))
      && (/Context/.test(text(withEncoder)) && /--prefill-chunk 2048/.test(text(withEncoder))),
      (text(withEncoder)) + " | " + (text(withEncoder)));
    const withSupport = rowFor('ds4f-q2');
    const withSupportCard = withSupport ? withSupport.closest('.dl-card') : null;
    ok('a package fetched with its DSpark support names it and prices it',
      /DeepSeek-V4-Flash-DSpark-support-0731\.gguf/.test(text(withSupport))
      && /\+ 5\.6 GiB/.test(text(withSupportCard)),
      text(withSupport) + ' | foot=' + text(withSupportCard));
  }
  if (LIVE) {
    ok("a malformed catalogue entry is omitted; a target without a runnable contract is omitted",
      (!rowFor('tiny-broken'))
      && (!rowFor('tiny-short')));
  } else {
    const onDiskRow = rowFor('glm53-q2');
    ok('a package already here says so on its own row',
      /On disk/.test(text(onDiskRow))
      && onDiskRow.querySelector('.package-size').classList.contains('on-disk'),
      text(onDiskRow));
    const half = rowFor('ds4f-q4');
    ok('a half-fetched package is not called on disk', !/On disk/.test(text(half)), text(half).slice(0, 140));
    const comp = $('#models-fetch-list button[data-action="fetch"][data-id="ds4f-dspark"]');
    ok('its missing DSpark head is offered where it is named',
      !!comp && !comp.disabled, comp ? comp.title : 'no such press');
    rowFor('glm53-q4');
    rowFor('ds4f-nosize');
  }

  console.log('\n== a fetch in progress ==');
  if (!LIVE) {
    fixture.dl = { state: 'queued', active: false, id: 'ds4f-q2', queue: ['ds4f-q2'],
      percent: null, have: 0, total: 0, bytesPerSecond: null, error: null };
    await sleep(700);
    const waiting = $('#models-fetch-bar');
    ok("a held download has no transfer figures; the queued head is named only once",
      (!waiting.querySelector('.fetchbar-stats')
      && !waiting.querySelector('.runprogress-track'))
      && (waiting.querySelectorAll('.fetchbar-name').length === 1));
    const force = waiting.querySelector('[data-action="force-fetch"]');
    ok('a held download offers an explicit override and drop', !!force
      && !!waiting.querySelector('[data-action="drop-fetch"]'));
    const canControl = fixture.models.canControl;
    fixture.models.canControl = false;
    await sleep(700);
    ok('a read-only console cannot override or drop a held download',
      Array.from($('#models-fetch-bar').querySelectorAll('button')).every(b => b.disabled));
    fixture.models.canControl = canControl;
    await sleep(700);
    $('#models-fetch-bar').querySelector('[data-action="force-fetch"]')?.click();
    await sleep(100);
    ok('Download anyway sends explicit boolean consent',
      fixture.lastDownloadBody && fixture.lastDownloadBody.allowDuringInference === true
      && fixture.lastDownloadBody.id === 'ds4f-q2');
    fixture.dl = { state: 'idle', active: false, id: null, queue: [], error: null };
    await sleep(3000);
  }
  const target = LIVE ? 'tiny-slow' : 'ds4f-q2';
  const other = LIVE ? 'tiny-run' : 'ds4f-q4-split';
  const row = rowFor(target);
  const btn = row && row.querySelector('button[data-action="fetch"]');
  btn.click();
  const seen = { first: null, percent: false, fetching: false, bar: false };
  for (let i = 0; i < 120; i++) {
    const b = $('#models-fetch-bar');
    const track = b.querySelector('.runprogress-track');
    if (b.hidden === false && seen.first === null) {
      seen.bar = true;
      seen.first = !track ? 'no bar'
        : track.className.includes('indeterminate') ? 'indeterminate'
        : 'percent ' + (track.querySelector('.runprogress-fill') || {}).style.width;
    }
    const text = b.textContent.replace(/\s+/g, ' ');
    if (/fetching/i.test(text)) seen.fetching = true;
    if (/\d+(\.\d+)?\s*%/.test(text)) seen.percent = true;
    if (seen.bar && seen.percent) break;
    if (/Fetched|Fetch failed/.test(text) && i > 4) break;
    await sleep(20);
  }
  if (!LIVE) {
  }
  ok('while it runs the row says so', seen.fetching, $('#models-fetch-bar').textContent.replace(/\s+/g, ' ').slice(0, 120));

  const item = (fixture.catalog.items || []).find((i) => i.id === target) || null;
  const barEl = $('#models-fetch-bar');
  const nameEl = barEl.querySelector('.fetchbar-name');
  const quantEl = barEl.querySelector('.fetchbar-quant');
  const wantName = item ? (item.packageName || (item.label || item.id).split(':')[0]) : null;
  ok("the bar names the model being downloaded, not the script\\'s target id; and wears that package\\'s quantization",
    (!!nameEl && nameEl.textContent !== target
      && (wantName === null || nameEl.textContent === wantName))
    && ((!item || !item.quant) ? !quantEl : (!!quantEl && quantEl.textContent === item.quant)),
    ((nameEl ? nameEl.textContent : 'no name') + ' (want ' + (wantName || 'anything but ' + target) + ')') + " | " + (quantEl ? quantEl.textContent : 'no quant'));
  const statsText = Array.from(barEl.querySelectorAll('.fetchbar-stat'))
    .map((s) => s.textContent.replace(/\s+/g, ' ').trim());
  if (!LIVE) {
    ok("the figures under it are the bytes written against the package size; and the speed the transfer is going at",
      (statsText.some((t) => /^Downloaded\s+\d/.test(t)))
      && (statsText.some((t) => /^Speed\s/.test(t))),
      (statsText.join(' | ')) + " | " + (statsText.join(' | ')));
    const cardBefore = $('#models-fetch-list .dl-card');
    const ramBefore = $('#models-fetch-rambar .dl-cluster-ram');
    const pauseBefore = $('#models-fetch-bar button[data-action="pause-fetch"]');
    const prevDisk = fixture.supervisor && fixture.supervisor.host ? fixture.supervisor.host.diskFreeBytes : null;
    const nextHave = Math.round((fixture.dl.total || 23000000000) * 0.25);
    fixture.dlStep = -1;
    fixture.dl = { ...fixture.dl, have: nextHave, bytesPerSecond: 62000000, percent: 25 };
    if (prevDisk !== null) fixture.supervisor.host.diskFreeBytes = prevDisk - 3 * 1073741824;
    for (let i = 0; i < 40; i++) {
      if (/25%/.test(text($('#models-fetch-bar')))) break;
      await sleep(50);
    }
    const keptCards = $('#models-fetch-list .dl-card') === cardBefore;
    const keptRam = $('#models-fetch-rambar .dl-cluster-ram') === ramBefore;
    const keptPause = $('#models-fetch-bar button[data-action="pause-fetch"]') === pauseBefore;
    const updatedPct = /25%/.test(text($('#models-fetch-bar')));
    if (prevDisk !== null) fixture.supervisor.host.diskFreeBytes = prevDisk;
    fixture.dlStep = -1;
    ok('download progress ticks update the bar in place without rebuilding the downloads cards or action buttons',
      keptCards && keptRam && keptPause && updatedPct,
      JSON.stringify({ keptCards, keptRam, keptPause, updatedPct }));
  }
  const pauseBtn = Array.from(barEl.querySelectorAll('button')).find((b) => b.textContent === 'Pause');
  fixture.lastPauseBody = null;
  if (pauseBtn) pauseBtn.click();
  for (let i = 0; i < 60; i++) {
    if (/Resume/.test($('#models-fetch-bar').textContent)) break;
    await sleep(50);
  }
  ok('pausing asks the server to stop the transfer, and the bar says so',
    (LIVE || (fixture.lastPauseBody || {}).paused === true)
    && /Paused/.test($('#models-fetch-bar').textContent)
    && /Resume/.test($('#models-fetch-bar').textContent),
    JSON.stringify(fixture.lastPauseBody) + ' | '
      + $('#models-fetch-bar').textContent.replace(/\s+/g, ' ').slice(0, 100));
  const resumeBtn = Array.from($('#models-fetch-bar').querySelectorAll('button'))
    .find((b) => b.textContent === 'Resume');
  if (resumeBtn) resumeBtn.click();
  for (let i = 0; i < 60; i++) {
    if (/Fetching/.test($('#models-fetch-bar').textContent)) break;
    await sleep(50);
  }
  ok('and resuming carries on from where it stopped',
    (LIVE || (fixture.lastPauseBody || {}).paused === false)
    && /Fetching/.test($('#models-fetch-bar').textContent),
    JSON.stringify(fixture.lastPauseBody) + ' | '
      + $('#models-fetch-bar').textContent.replace(/\s+/g, ' ').slice(0, 100));

  console.log('\n== a fetch queued behind one already running ==');
  const pauseAgain = Array.from($('#models-fetch-bar').querySelectorAll('button'))
    .find((b) => b.textContent === 'Pause');
  if (pauseAgain) pauseAgain.click();
  for (let i = 0; i < 60; i++) {
    if (/Paused/.test($('#models-fetch-bar').textContent)) break;
    await sleep(50);
  }
  const queueBtn = rowFor(other).querySelector('button[data-action="fetch"][data-id="' + other + '"]');
  ok('another package can still be asked for while one runs',
    !!queueBtn && !queueBtn.disabled,
    queueBtn ? queueBtn.title : 'no press');
  queueBtn.click();
  for (let i = 0; i < 40; i++) {
    if ($('#models-fetch-bar .fetchbar-next')) break;
    await sleep(50);
  }
  const qline = $('#models-fetch-bar .fetchbar-next');
  ok('the bar carries the fetch standing behind it',
    !!qline && /^Next/.test(qline.textContent) && !qline.textContent.includes(other),
    qline ? qline.textContent.replace(/\s+/g, ' ').slice(0, 120)
      : $('#models-fetch-bar').textContent.replace(/\s+/g, ' ').slice(0, 140));
  const otherItem = (fixture.catalog.items || []).find((i) => i.id === other) || null;
  const wantOtherName = otherItem ? (otherItem.packageName || (otherItem.label || otherItem.id).split(':')[0]) : null;
  const dropBtn = qline && qline.querySelector('button[data-action="drop-fetch"]');
  ok('with a take-back press of its own', !!dropBtn && !dropBtn.disabled,
    dropBtn ? dropBtn.title : 'no such press');
  const queuedBtn = rowFor(other).querySelector('button[data-action="fetch"][data-id="' + other + '"]');
  ok('a queued fetch is not taken twice',
    !!queuedBtn && queuedBtn.disabled,
    queuedBtn && queuedBtn.title);
  $('#models-fetch-bar .fetchbar-next button[data-action="drop-fetch"]').click();
  for (let i = 0; i < 40; i++) {
    if (!$('#models-fetch-bar .fetchbar-next')) break;
    await sleep(50);
  }
  ok('a take-back removes it from the queue',
    !$('#models-fetch-bar .fetchbar-next') && /Paused/.test($('#models-fetch-bar').textContent),
    $('#models-fetch-bar').textContent.replace(/\s+/g, ' ').slice(0, 140));
  rowFor(other).querySelector('button[data-action="fetch"][data-id="' + other + '"]').click();
  for (let i = 0; i < 40; i++) {
    if ($('#models-fetch-bar .fetchbar-next')) break;
    await sleep(50);
  }
  const resumeAgain = Array.from($('#models-fetch-bar').querySelectorAll('button'))
    .find((b) => b.textContent === 'Resume');
  if (resumeAgain) resumeAgain.click();
  for (let i = 0; i < 60; i++) {
    if (/Fetching/.test($('#models-fetch-bar').textContent)) break;
    await sleep(50);
  }
  const bar = $('#models-fetch-bar');
  for (let i = 0; i < 240; i++) {
    if (/Fetched/.test(bar.textContent)) break;
    await sleep(250);
  }
  for (let i = 0; i < 240; i++) {
    if (/Fetching/.test(bar.textContent) && !/Next/.test(bar.textContent)) break;
    await sleep(250);
  }
  for (let i = 0; i < 240; i++) {
    if (/Fetched/.test(bar.textContent) && !/Next/.test(bar.textContent)) break;
    await sleep(250);
  }
  await sleep(2400);
  ok("the registry table gained the model; and the one queued behind it; the catalog now says it is on disk; and the one queued behind it",
    (rows().some((r) => new RegExp(target).test(r.textContent)))
    && (rows().some((r) => new RegExp(other).test(r.textContent)))
    && (/On disk/.test((rowFor(target) || { textContent: '' }).textContent))
    && (/On disk/.test((rowFor(other) || { textContent: '' }).textContent)),
    (rows().map((r) => r.textContent.split(' ')[0]).join(',').slice(0, 160)) + " | " + (rows().map((r) => r.textContent.split(' ')[0]).join(',').slice(0, 160)) + " | " + ((rowFor(target) || { textContent: '(row gone)' }).textContent.replace(/\s+/g, ' ').slice(0, 140)) + " | " + ((rowFor(other) || { textContent: '(row gone)' }).textContent.replace(/\s+/g, ' ').slice(0, 140)));

  console.log('\n== a fetch whose script prints no percentage ==');
  const silent = 'tiny-join';
  const srow = rowFor(silent);
  const sbtn = srow && srow.querySelector('button[data-action="fetch"]');
  sbtn.click();
  for (let i = 0; i < 60; i++) {
    if (/Fetching/.test($('#models-fetch-bar').textContent)) break;
    await sleep(50);
  }
  const silentSeen = { stages: [], downloaded: false, part2Fill: 0, fills: [] };
  for (let i = 0; i < 120; i++) {
    const b = $('#models-fetch-bar');
    const t = b.textContent.replace(/\s+/g, ' ');
    if (/Fetched/.test(t)) break;
    const stageEl = b.querySelector('.fetchbar-stage');
    const stageTxt = (stageEl && stageEl.textContent.trim()) || '';
    if (stageTxt) silentSeen.stages.push(stageTxt);
    const stats = Array.from(b.querySelectorAll('.fetchbar-stat'))
      .map((s) => s.textContent.replace(/\s+/g, ' ').trim());
    if (stats.some((x) => /^Downloaded\s+\d/.test(x))) silentSeen.downloaded = true;
    const track = b.querySelector('.runprogress-track');
    const fillEl = track && !track.className.includes('indeterminate')
      && track.querySelector('.runprogress-fill');
    if (fillEl) {
      const m = /scaleX\(([\d.]+)\)/.exec(fillEl.style.transform || '');
      if (m) {
        const v = parseFloat(m[1]);
        silentSeen.fills.push(v);
        if (/part2/.test(stageTxt)) silentSeen.part2Fill = Math.max(silentSeen.part2Fill, v);
      }
    }
    await sleep(100);
  }
  const monotonic = silentSeen.fills.every((v, i) => i === 0 || v >= silentSeen.fills[i - 1]);
  for (let i = 0; i < 120; i++) {
    if (/Fetched/.test($('#models-fetch-bar').textContent)) break;
    await sleep(100);
  }
  await sleep(2400);
  ok('and the joined model is in the registry',
    rows().some((r) => /tiny-join/.test(r.textContent)),
    rows().map((r) => r.textContent.split(' ')[0]).join(',').slice(0, 160));

  console.log('\n== a fetch that fails ==');
  if (!LIVE) {
    const failing = rowFor('ds4f-fail');
    const fbtn = failing && failing.querySelector('button[data-action="fetch"]');
    fbtn.click();
    for (let i = 0; i < 40; i++) {
      if (/Fetch failed/.test($('#models-fetch-bar').textContent)) break;
      await sleep(250);
    }
    const t = $('#models-fetch-bar').textContent.replace(/\s+/g, ' ');
    ok("the failure is said out loud; in the script\\u2019s own words",
      (/Fetch failed/.test(t))
      && (/401/.test(t)),
      (t.slice(0, 160)) + " | " + (t.slice(0, 200)));
  }

  console.log('\n== a downloader whose percentage walks back ==');
  if (!LIVE) {
    for (let i = 0; i < 120 && !/[1-9]\d* supported model/.test(($('#models-catalog-note') || {}).textContent || ''); i++) {
      await sleep(100);
    }
    const back = rowFor('ds4f-back');
    const bbtn = back && back.querySelector('button[data-action="fetch"]');
    bbtn.click();
    const fillPct = () => {
      const fill = $('#models-fetch-bar .runprogress-fill');
      return fill ? parseFloat((fill.style.transform.match(/scaleX\(([\d.]+)\)/) || [])[1]) : null;
    };
    let w1 = null, w2 = null;
    for (let i = 0; i < 200 && w1 === null; i++) {
      if (/60 % of 23 GiB/.test($('#models-fetch-bar').textContent)) w1 = fillPct();
      await sleep(20);
    }
    for (let i = 0; i < 200 && w2 === null; i++) {
      if (/12\.5 % of 23 GiB/.test($('#models-fetch-bar').textContent)) w2 = fillPct();
      await sleep(20);
    }
    ok('the bar draws the byte figures, not the downloader\u2019s walking percentage',
      w1 !== null && w2 !== null && w2 >= w1 && w1 > 0 && w1 < 0.6,
      'fill at 60% stage=' + w1 + ', at 12.5% stage=' + w2);

    console.log('\n== split download preview and waiting-for-Mac state ==');
    const savedHost = fixture.host ? JSON.parse(JSON.stringify(fixture.host)) : null;
    const savedPeers = fixture.peers ? JSON.parse(JSON.stringify(fixture.peers)) : null;
    const savedDl = JSON.parse(JSON.stringify(fixture.dl));
    const savedSetupPick = fixture.setupPick ? JSON.parse(JSON.stringify(fixture.setupPick)) : null;
    const GIB = 1073741824;
    fixture.dlStep = -1;
    fixture.dl = { state: 'idle', active: false, id: '', queue: [] };
    fixture.setupPick = null;
    fixture.host = Object.assign({}, fixture.host || {}, { diskFreeBytes: 4 * GIB, modelsDiskFreeBytes: 4 * GIB });
    fixture.peers = {
      peers: [
        {
          id: 'studio-b', nodeId: 'studio-b', name: 'Studio B', host: '10.0.0.2', port: 18080,
          self: false, offline: false,
          probe: {
            answered: true,
            supervisor: {
              host: {
                memoryPhysicalBytes: 512 * GIB, memoryAvailableBytes: 440 * GIB,
                gpuBudgetBytes: 420 * GIB, diskFreeBytes: 600 * GIB, modelsDiskFreeBytes: 600 * GIB,
              },
            },
          },
        },
      ],
    };
    await sleep(2400);
    const delRow = rowFor('ds4f-fail');
    const delText = delRow ? delRow.textContent.replace(/\s+/g, ' ') : '';
    ok('low-disk clicked Mac previews whole-file delegation to a peer with room',
      !!delRow && /Downloads on Studio B/.test(delText) && !/slice|coordinator|rank/i.test(delText),
      delText.slice(0, 200));

    fixture.host = Object.assign({}, fixture.host || {}, { diskFreeBytes: 7 * GIB, modelsDiskFreeBytes: 7 * GIB });
    fixture.peers.peers[0].probe.supervisor.host.diskFreeBytes = 7 * GIB;
    fixture.peers.peers[0].probe.supervisor.host.modelsDiskFreeBytes = 7 * GIB;
    await sleep(2400);
    const noSplitRow = rowFor('ds4f-fail');
    const noSplitText = noSplitRow ? noSplitRow.textContent.replace(/\s+/g, ' ') : '';
    ok('when no Mac fits whole and server did not mark canSplit, preview says plainly it does not fit any one Mac',
      !!noSplitRow && !/Splits across /.test(noSplitText) && /doesn\u2019t fit on any one Mac|not have enough free disk/i.test(noSplitText)
      && !/slice|coordinator|rank|block|shard|span|GGUF|SHA-256|relay/i.test(noSplitText),
      noSplitText.slice(0, 220));

    fixture.host = Object.assign({}, fixture.host || {}, { diskFreeBytes: 120 * GIB, modelsDiskFreeBytes: 120 * GIB, modelsDiskFloorBytes: 0 });
    fixture.peers.peers[0].probe.supervisor.host.diskFreeBytes = 120 * GIB;
    fixture.peers.peers[0].probe.supervisor.host.modelsDiskFreeBytes = 120 * GIB;
    fixture.peers.peers[0].probe.supervisor.host.modelsDiskFloorBytes = 0;
    await sleep(2400);
    const splitRow = rowFor('glm53-q4');
    const splitNote = splitRow && splitRow.querySelector('.dl-placement');
    const splitText = splitNote ? splitNote.textContent.replace(/\s+/g, ' ') : '';
    ok('when no Mac fits whole and server marks canSplit, download card previews splitting across Macs in plain language',
      !!splitRow && /Splits across /.test(splitText) && /Studio B/.test(splitText)
      && !/slice|coordinator|rank|block|shard|span|GGUF|SHA-256|relay/i.test(splitText),
      splitText.slice(0, 220));

    fixture.lastDownloadBody = null;
    const splitFetchBtn = splitRow && splitRow.querySelector('button[data-action="fetch"]');
    if (splitFetchBtn) splitFetchBtn.click();
    await sleep(600);
    const autoNoTbBody = fixture.lastDownloadBody;
    ok('clicking Download on a split model sends Auto members (largest RAM first) and pipeline mode when not on Thunderbolt',
      !!autoNoTbBody && autoNoTbBody.id === 'glm53-q4'
      && autoNoTbBody.mode === 'pipeline'
      && Array.isArray(autoNoTbBody.members) && autoNoTbBody.members.length === 2
      && autoNoTbBody.members[0] === 'studio-b',
      JSON.stringify(autoNoTbBody));
    fixture.dl = { state: 'idle', active: false, id: '', queue: [] };
    fixture.host = Object.assign({}, fixture.host, {
      interfaces: [{ name: 'en2', up: true, kind: 'thunderbolt', ipv4: '169.254.1.1' }],
    });
    fixture.peers.peers[0].cables = [{ via: 'en2', addr: '169.254.1.2' }];
    fixture.peers.peers[0].route = { via: 'en2', addr: '169.254.1.2', rttMs: 0.3 };
    fixture.lastDownloadBody = null;
    await sleep(2400);
    const splitRowTb = rowFor('glm53-q4');
    const splitBtnTb = splitRowTb && splitRowTb.querySelector('button[data-action="fetch"]');
    if (splitBtnTb) splitBtnTb.click();
    await sleep(600);
    const autoTbBody = fixture.lastDownloadBody;
    ok('clicking Download on a split model sends tensor mode when participating Macs have Thunderbolt',
      !!autoTbBody && autoTbBody.id === 'glm53-q4'
      && autoTbBody.mode === 'tensor'
      && Array.isArray(autoTbBody.members) && autoTbBody.members.length === 2
      && autoTbBody.members[0] === 'studio-b',
      JSON.stringify(autoTbBody));

    fixture.dl = {
      state: 'running', active: true, id: 'ds4f-fail', split: true, paused: false,
      waitingFor: 'Studio B', percent: 40, have: 9 * GIB, total: 23 * GIB,
      stage: 'Waiting for Studio B to come back online',
      summary: 'Splits across this Mac, Studio B', queue: [],
    };
    await sleep(800);
    const waitBar = $('#models-fetch-bar');
    const waitText = waitBar ? waitBar.textContent.replace(/\s+/g, ' ') : '';
    const waitBtns = waitBar ? Array.from(waitBar.querySelectorAll('button')).map((b) => b.textContent.trim()) : [];
    const waitNotes = waitBar ? waitBar.querySelectorAll('.fetchbar-note').length : 0;
    const waitingMatches = (waitText.match(/Waiting for Studio B/g) || []).length;
    ok('waiting-for-Mac split download separates waiting from user Pause and says everything once',
      !!waitBar && waitBar.dataset.paused === 'true'
      && /Waiting for Studio B/.test(waitText) && waitingMatches === 1
      && !waitBtns.includes('Resume') && waitNotes === 1,
      'paused=' + (waitBar && waitBar.dataset.paused) + ' btns=' + JSON.stringify(waitBtns)
        + ' notes=' + waitNotes + ' matches=' + waitingMatches + ' ' + waitText.slice(0, 220));

    fixture.dl = { state: 'idle', active: false, id: '', queue: [] };
    fixture.host = Object.assign({}, fixture.host || {}, {
      diskFreeBytes: 120 * GIB, modelsDiskFreeBytes: 120 * GIB,
      diskTotalBytes: 1024 * GIB, modelsDiskFloorBytes: 64 * GIB,
    });
    fixture.peers.peers[0].probe.supervisor.host.diskFreeBytes = 120 * GIB;
    fixture.peers.peers[0].probe.supervisor.host.modelsDiskFreeBytes = 120 * GIB;
    fixture.peers.peers[0].probe.supervisor.host.diskTotalBytes = 1024 * GIB;
    fixture.peers.peers[0].probe.supervisor.host.modelsDiskFloorBytes = 64 * GIB;
    await sleep(2400);
    const floorRow = rowFor('glm53-q4');
    const floorNote = floorRow && floorRow.querySelector('.dl-warn, .dl-placement');
    const floorText = floorNote ? floorNote.textContent.replace(/\s+/g, ' ') : '';
    ok('split preview honors the 10% / 64 GiB disk floor and refuses when free minus floor cannot hold shares',
      !!floorRow && !/Splits across /.test(floorText) && /do not have enough combined free disk/i.test(floorText),
      floorText.slice(0, 220));

    {
      const savedCatalogItems = fixture.catalog.items.slice();
      const savedLocalBuild = fixture.localBuild;
      fixture.catalog = Object.assign({}, fixture.catalog, {
        items: savedCatalogItems.concat([
          {
            id: 'ds41f-q2', packageName: 'DeepSeek V4.1 Flash', quant: 'Q2',
            label: 'DeepSeek V4.1 Flash Q2', size: '341 GiB',
            memory: '256 GB, or 128 GB + SSD streaming',
            runnable: true, present: false, weightsPresent: false, canSplit: true,
            residentBytes: Math.round(151.76 * GIB), fileBytes: Math.round(340.6 * GIB), joinBytes: 0,
            besideMissingBytes: 0, files: ['DeepSeek-V4.1-Flash-Q2_K.gguf'],
          },
          {
            id: 'ds41f-mxfp4', packageName: 'DeepSeek V4.1 Flash', quant: 'MXFP4',
            label: 'DeepSeek V4.1 Flash MXFP4', size: '467 GiB',
            memory: '384 GB+ total, or 512 GB Mac',
            runnable: true, present: false, weightsPresent: false, canSplit: true,
            residentBytes: Math.round(278.32 * GIB), fileBytes: Math.round(467.15 * GIB), joinBytes: 95 * GIB,
            besideMissingBytes: 0, files: ['DeepSeek-V4.1-Flash-MXFP4.gguf'],
          },
        ]),
      });
      fixture.localBuild = Object.assign({}, savedLocalBuild || {}, { git: 'v41-split-catalog-check' });
      fixture.host = Object.assign({}, fixture.host || {}, {
        memoryPhysicalBytes: 128 * GIB, memoryAvailableBytes: 100 * GIB, gpuBudgetBytes: 100 * GIB,
        memoryCeilingBytes: 96 * GIB, diskFreeBytes: 300 * GIB, modelsDiskFreeBytes: 300 * GIB,
        modelsDiskFloorBytes: 0,
        interfaces: [{ name: 'en2', up: true, kind: 'thunderbolt', ipv4: '169.254.1.1' }],
      });
      fixture.peers = {
        peers: [
          {
            id: 'studio-b', nodeId: 'studio-b', name: 'Studio B', host: '10.0.0.2', port: 18080,
            self: false, offline: false,
            cables: [{ via: 'en2', addr: '169.254.1.2' }],
            route: { via: 'en2', addr: '169.254.1.2', rttMs: 0.3 },
            probe: {
              answered: true,
              supervisor: {
                host: {
                  memoryPhysicalBytes: 32 * GIB, memoryAvailableBytes: 24 * GIB,
                  gpuBudgetBytes: 24 * GIB, memoryCeilingBytes: 24 * GIB,
                  diskFreeBytes: 200 * GIB, modelsDiskFreeBytes: 200 * GIB, modelsDiskFloorBytes: 0,
                  interfaces: [{ name: 'en2', up: true, kind: 'thunderbolt', ipv4: '169.254.1.2' }],
                },
              },
            },
          },
        ],
      };
      await sleep(2600);
      const v41StreamRow = rowFor('ds41f-q2');
      const v41StreamNote = v41StreamRow && v41StreamRow.querySelector('.dl-warn, .dl-placement');
      const v41StreamText = v41StreamNote ? v41StreamNote.textContent.replace(/\s+/g, ' ') : '';
      const v41StreamBtn = v41StreamRow && v41StreamRow.querySelector('button[data-action="fetch"]');
      ok('stream-only DeepSeek V4.1 refuses split download preview and disables Download so users cannot strand an unlaunchable split',
        !!v41StreamRow && !!v41StreamNote && v41StreamNote.classList.contains('dl-warn')
        && !/Splits across /.test(v41StreamText)
        && /whole model on one Mac to stream from SSD/i.test(v41StreamText)
        && !!v41StreamBtn && v41StreamBtn.disabled === true,
        'text=' + JSON.stringify(v41StreamText) + ' disabled=' + (v41StreamBtn && v41StreamBtn.disabled));

      fixture.peers.peers[0].probe.supervisor.host.memoryPhysicalBytes = 256 * GIB;
      fixture.peers.peers[0].probe.supervisor.host.memoryAvailableBytes = 220 * GIB;
      fixture.peers.peers[0].probe.supervisor.host.gpuBudgetBytes = 220 * GIB;
      fixture.peers.peers[0].probe.supervisor.host.memoryCeilingBytes = 210 * GIB;
      fixture.peers.peers[0].probe.supervisor.host.diskFreeBytes = 400 * GIB;
      fixture.peers.peers[0].probe.supervisor.host.modelsDiskFreeBytes = 400 * GIB;
      fixture.host = Object.assign({}, fixture.host, {
        diskFreeBytes: 200 * GIB, modelsDiskFreeBytes: 200 * GIB, modelsDiskFloorBytes: 0,
      });
      await sleep(2400);
      const v41ShortRow = rowFor('ds41f-mxfp4');
      const v41ShortNote = v41ShortRow && v41ShortRow.querySelector('.dl-warn, .dl-placement');
      const v41ShortText = v41ShortNote ? v41ShortNote.textContent.replace(/\s+/g, ' ') : '';
      ok('Tensor split download preview accounts for per-Mac on-disk tables (189 GiB V4.1 Engram) and refuses when 200 GiB free is short of 282 GiB',
        !!v41ShortRow && !!v41ShortNote && v41ShortNote.classList.contains('dl-warn')
        && !/Splits across /.test(v41ShortText)
        && /do not have enough combined free disk/i.test(v41ShortText),
        v41ShortText.slice(0, 220));

      fixture.host = Object.assign({}, fixture.host, {
        diskFreeBytes: 300 * GIB, modelsDiskFreeBytes: 300 * GIB, modelsDiskFloorBytes: 0,
      });
      await sleep(2400);
      const v41FitRow = rowFor('ds41f-mxfp4');
      const v41FitNote = v41FitRow && v41FitRow.querySelector('.dl-warn, .dl-placement');
      const v41FitText = v41FitNote ? v41FitNote.textContent.replace(/\s+/g, ' ') : '';
      ok('Tensor split download preview turns green once each Mac holds its resident share plus on-disk tables',
        !!v41FitRow && !!v41FitNote && v41FitNote.classList.contains('dl-placement')
        && /Splits across /.test(v41FitText),
        v41FitText.slice(0, 220));

      const savedModelsForPeer = fixture.models;
      fixture.models = Object.assign({}, savedModelsForPeer, {
        models: (savedModelsForPeer.models || []).concat([
          {
            id: 'ds41f-q2',
            model: '/models/DeepSeek-V4.1-Flash-Q2_K.gguf',
            file: 'DeepSeek-V4.1-Flash-Q2_K.gguf',
            onDisk: false,
            holders: [{ nodeId: 'studio-b', name: 'Studio B' }],
            gguf: { architecture: 'deepseek2', name: 'DeepSeek V4.1 Flash', fileBytes: Math.round(340.6 * GIB) },
          },
          {
            id: 'ds41f-mxfp4',
            model: '/models/DeepSeek-V4.1-Flash-MXFP4.gguf',
            file: 'DeepSeek-V4.1-Flash-MXFP4.gguf',
            onDisk: false,
            holders: [],
            slicedHolders: [{ nodeId: 'studio-b', name: 'Studio B' }],
            gguf: { architecture: 'deepseek2', name: 'DeepSeek V4.1 Flash', fileBytes: Math.round(467.15 * GIB) },
          },
        ]),
      });
      await sleep(2400);
      const peerWholeRow = rowFor('ds41f-q2');
      const peerWholeBadge = peerWholeRow && peerWholeRow.querySelector('.dl-tier-act .package-size.on-disk');
      const peerWholePrimary = peerWholeRow && peerWholeRow.querySelector('.dl-tier-act button.btn-primary');
      const peerWholeNote = peerWholeRow && peerWholeRow.querySelector('.dl-warn, .dl-placement');
      const peerWholeAgain = peerWholeRow && peerWholeRow.querySelector('.dl-again button[data-action="fetch"]');
      ok('Downloads marks a model already held on a peer Mac as On <Mac>, hides the primary Download button and placement banner, and keeps Download again in details',
        !!peerWholeBadge && /On Studio B/.test(peerWholeBadge.textContent)
        && !peerWholePrimary && !peerWholeNote
        && !!peerWholeAgain && /Download again/.test(peerWholeAgain.textContent),
        'badge=' + (peerWholeBadge && peerWholeBadge.textContent)
        + ' primary=' + !!peerWholePrimary + ' note=' + (peerWholeNote && peerWholeNote.textContent)
        + ' again=' + (peerWholeAgain && peerWholeAgain.textContent));

      const peerSplitRow = rowFor('ds41f-mxfp4');
      const peerSplitBadge = peerSplitRow && peerSplitRow.querySelector('.dl-tier-act .package-size.on-disk');
      const peerSplitPrimary = peerSplitRow && peerSplitRow.querySelector('.dl-tier-act button.btn-primary');
      const peerSplitNote = peerSplitRow && peerSplitRow.querySelector('.dl-warn, .dl-placement');
      ok('Downloads marks a split-only model across Macs as Split across Macs without showing a primary Download button or split banner',
        !!peerSplitBadge && /Split across Macs/.test(peerSplitBadge.textContent)
        && !peerSplitPrimary && !peerSplitNote,
        'badge=' + (peerSplitBadge && peerSplitBadge.textContent)
        + ' primary=' + !!peerSplitPrimary + ' note=' + (peerSplitNote && peerSplitNote.textContent));

      fixture.models = savedModelsForPeer;
      fixture.catalog = Object.assign({}, fixture.catalog, { items: savedCatalogItems });
      fixture.localBuild = savedLocalBuild;
      await sleep(2400);
    }

    fixture.host = Object.assign({}, fixture.host || {}, {
      diskFreeBytes: 20 * GIB, modelsDiskFreeBytes: 20 * GIB,
      diskTotalBytes: 100 * GIB, modelsDiskFloorBytes: 10 * GIB,
    });
    fixture.peers = {
      peers: [
        {
          id: 'studio-b', nodeId: 'studio-b', name: 'Studio B', host: '10.0.0.2', port: 18080,
          self: false, offline: false,
          probe: {
            answered: true,
            supervisor: {
              host: {
                memoryPhysicalBytes: 256 * GIB, memoryAvailableBytes: 220 * GIB,
                gpuBudgetBytes: 200 * GIB, diskFreeBytes: 140 * GIB, modelsDiskFreeBytes: 140 * GIB,
                modelsDiskFloorBytes: 10 * GIB,
              },
            },
          },
        },
        {
          id: 'studio-c', nodeId: 'studio-c', name: 'Studio C', host: '10.0.0.3', port: 18080,
          self: false, offline: false,
          probe: {
            answered: true,
            supervisor: {
              host: {
                memoryPhysicalBytes: 256 * GIB, memoryAvailableBytes: 220 * GIB,
                gpuBudgetBytes: 200 * GIB, diskFreeBytes: 160 * GIB, modelsDiskFreeBytes: 160 * GIB,
                modelsDiskFloorBytes: 10 * GIB,
              },
            },
          },
        },
      ],
    };
    $('#tab-topology').click();
    await sleep(1600);
    const selfRingOut = win.document.querySelector('#topo-graph .topo-node[data-node="c3db55a17267f12d"]');
    if (selfRingOut) selfRingOut.dispatchEvent(new win.MouseEvent('click', { metaKey: true, bubbles: true }));
    await sleep(400);
    $('#tab-models').click();
    await sleep(1600);
    const outRow = rowFor('glm53-q4');
    const outText = outRow && outRow.querySelector('.dl-placement')
      ? outRow.querySelector('.dl-placement').textContent.replace(/\s+/g, ' ') : '';
    ok('when this Mac is left out of split members but has block+floor room, preview names this Mac as the downloader',
      !!outRow && /Splits across Studio B, Studio C/.test(outText)
      && /\([^)]*Studio-Machine[^)]*downloads and shares each part\)/.test(outText)
      && !/\(Studio C downloads/.test(outText),
      outText.slice(0, 220));
    fixture.host = Object.assign({}, fixture.host || {}, {
      diskFreeBytes: 5 * GIB, modelsDiskFreeBytes: 5 * GIB,
      diskTotalBytes: 100 * GIB, modelsDiskFloorBytes: 10 * GIB,
    });
    fixture.peers.peers[0].probe.supervisor.host.diskFreeBytes = 160 * GIB;
    fixture.peers.peers[0].probe.supervisor.host.modelsDiskFreeBytes = 160 * GIB;
    fixture.peers.peers[0].probe.supervisor.host.modelsDiskFloorBytes = 64 * GIB;
    fixture.peers.peers[1].probe.supervisor.host.diskFreeBytes = 150 * GIB;
    fixture.peers.peers[1].probe.supervisor.host.modelsDiskFreeBytes = 150 * GIB;
    fixture.peers.peers[1].probe.supervisor.host.modelsDiskFloorBytes = 10 * GIB;
    await sleep(1600);
    const fbRow = rowFor('glm53-q4');
    const fbText = fbRow && fbRow.querySelector('.dl-placement')
      ? fbRow.querySelector('.dl-placement').textContent.replace(/\s+/g, ' ') : '';
    ok('when this Mac cannot relay, fallback relay picks highest raw free space matching the server even when floors differ',
      !!fbRow && /Splits across Studio B, Studio C/.test(fbText)
      && /\(Studio B downloads and shares each part\)/.test(fbText),
      fbText.slice(0, 220));
    $('#tab-topology').click();
    await sleep(400);
    const selfRingBack = win.document.querySelector('#topo-graph .topo-node[data-node="c3db55a17267f12d"]');
    if (selfRingBack && selfRingBack.classList.contains('is-out'))
      selfRingBack.dispatchEvent(new win.MouseEvent('click', { metaKey: true, bubbles: true }));
    await sleep(400);
    $('#tab-models').click();
    await sleep(800);

    fixture.host = Object.assign({}, fixture.host || {}, {
      diskFreeBytes: 600 * GIB, modelsDiskFreeBytes: 600 * GIB, modelsDiskFloorBytes: 0,
    });
    const savedPartials = JSON.parse(JSON.stringify(fixture.partials || []));
    fixture.partials = [{
      file: 'GLM-5.3-Flash-Q4_K-AttnQ8.gguf.split',
      base: 'GLM-5.3-Flash-Q4_K-AttnQ8.gguf',
      catalogId: 'glm53-q4',
      kind: 'split',
      grouped: true,
      mode: 'pipeline',
      memberIds: ['studio-b', 'c3db55a17267f12d'],
      nodes: ['Studio B', 'This Mac'],
      bytes: 20 * GIB,
      totalBytes: 173 * GIB,
      modifiedAt: Math.floor(Date.now() / 1000) - 60,
    }];
    fixture.lastDownloadBody = null;
    await sleep(1600);
    const resumeBtn = Array.from($$('#models-partials button')).find((b) => b.textContent.trim() === 'Resume');
    if (resumeBtn) resumeBtn.click();
    await sleep(600);
    const resBody = fixture.lastDownloadBody;
    ok('resuming a split partial sends forceSplit with the saved members and mode even if a Mac now fits whole',
      !!resBody && resBody.id === 'glm53-q4' && resBody.forceSplit === true
      && resBody.mode === 'pipeline'
      && Array.isArray(resBody.members) && resBody.members.join(',') === 'studio-b,c3db55a17267f12d',
      JSON.stringify(resBody));

    fixture.dl = { state: 'idle', active: false, id: '', queue: [] };
    fixture.partialDeleteNote = 'Could not reach Studio B; delete again when it is back online.';
    await sleep(800);
    const rmBtn = $('#models-partials button.btn-danger');
    if (rmBtn) rmBtn.click();
    await sleep(300);
    const delAllBtn = Array.from($$('#models-partials button')).find((b) => /Delete on all Macs/.test(b.textContent));
    if (delAllBtn) delAllBtn.click();
    await sleep(600);
    const actionErrText = ($('#banner') && $('#banner').textContent) || '';
    ok('when grouped partial delete leaves a row due to an offline Mac, Console explains why',
      /Could not reach Studio B/.test(actionErrText),
      actionErrText.slice(0, 200));
    fixture.partials = savedPartials;

    const savedPull = fixture.pull ? JSON.parse(JSON.stringify(fixture.pull)) : null;
    fixture.pull = {
      active: true, file: 'GLM-5.3-Flash-Q2.gguf', slice: true,
      percent: 45, bytesPerSecond: 500e6,
      haveBytes: 10 * GIB, totalBytes: 22 * GIB, stage: 'copying',
    };
    await sleep(1400);
    const xferBar = $('#models-transfers');
    const xferText = xferBar ? xferBar.textContent.replace(/\s+/g, ' ') : '';
    ok('a peer share transfer says it is a copy from another Mac, not an Internet download',
      !!xferBar && /This Mac is receiving/.test(xferText)
      && !/This machine is receiving/.test(xferText)
      && !/\bslice\b/i.test(xferText)
      && /Copied 10 \/ 22 GiB/.test(xferText)
      && !/Downloaded/.test(xferText)
      && /not an Internet download/.test(xferText),
      xferText.slice(0, 320));
    fixture.pull = savedPull;

    fixture.host = savedHost;
    fixture.peers = savedPeers;
    fixture.dl = savedDl;
    fixture.setupPick = savedSetupPick;
    await sleep(800);
  }

  console.log("\n== the engine\u2019s own settings are the machine\u2019s ==");
  {
    const gear = $('#tab-engine');
    gear.click();
    await sleep(700);
    const ids = $$('#engine-form .sec-card:not(#engine-port) input:not([type=range])').map((i) => i.id);
    ok('with the engine\u2019s KV cache group, each asked for on its own',
      ids.length === 18 && ids[0] === 'engine-temperature'
      && ids[1] === 'engine-top_p' && ids[2] === 'engine-top_k'
      && ids[3] === 'engine-min_p' && ids[4] === 'engine-maxTokens'
      && ids.indexOf('engine-ttl') === 5
      && ids.indexOf('engine-kvMemCache') === 6
      && ids.indexOf('engine-batchedSession') === 7
      && ids.indexOf('engine-memoryGuardAggressive') === 8
      && ids.indexOf('engine-communityUpload') === 11
      && ids.indexOf('engine-kvCacheMinTokens') === 12
      && ids.indexOf('engine-kvCacheRejectDifferentQuant') === 17,
      ids.join(','));
    const heads = $$('#engine-form .sec-card:not(#engine-port) .field-head');
    const words = heads.map((n) => n.textContent.trim().split(' ')[0]);
    const navLinks = $$('#engine-nav a');
    const advanced = $('#engine-sec-advanced');
    const advancedHeads = advanced ? $$('#engine-sec-advanced .field-group').map((h) => h.textContent) : [];
    const advancedRows = advanced ? $$('#engine-sec-advanced .field-row input').map((i) => i.id) : [];
    const advancedLink = navLinks.find((a) => a.textContent === 'Advanced settings');
    if (advanced && advancedLink) {
      advancedLink.dispatchEvent(new win.MouseEvent('click', { bubbles: true, cancelable: true }));
      advanced.open = false;
    }
    const navSec = $('#engine-form').querySelector('#' + navLinks[1].dataset.id);
    const navScroller = win.document.querySelector('#view-engine .engine-scroll');
    if (navSec && navScroller && MODE === '--fixtures') {
      let outerAsked = 0;
      const realIntoView = navSec.scrollIntoView;
      navSec.scrollIntoView = () => { outerAsked++; };
      let innerAsked = null;
      const realScrollTo = navScroller.scrollTo;
      navScroller.scrollTo = (opts) => { innerAsked = opts && opts.top; };
      navLinks[1].dispatchEvent(new win.MouseEvent('click', { bubbles: true, cancelable: true }));
      navSec.scrollIntoView = realIntoView;
      if (typeof realScrollTo === 'function') navScroller.scrollTo = realScrollTo;
      else delete navScroller.scrollTo;
    }
    {
      const css = fs.readFileSync(path.join(DIR, '../console', 'styles.css'), 'utf8');
      const probeConsole = new VirtualConsole();
      let sheetBroken = '';
      probeConsole.on('jsdomError', (e) => { sheetBroken = e.message; });
      const probe = new JSDOM('<style>' + css + '</style>'
        + win.document.body.innerHTML.replace(/<script[\s\S]*?<\/script>/g, ''),
      { virtualConsole: probeConsole }).window;
      const tracks = [...probe.document.querySelectorAll('.switch-track')];
      const positioned = (e) => !['', 'static'].includes(probe.getComputedStyle(e).position);
      const loose = tracks.filter((t) => !positioned(t.parentElement))
        .map((t) => t.parentElement.className);
      const sizes = new Set(tracks.map((t) => {
        const s = probe.getComputedStyle(t); return s.width + '\u00d7' + s.height;
      }));
      const travel = css.match(/:checked\s*[~+]\s*\.switch-track::after/g) || [];
      const forms = ['#engine-form', '#models-config-form', '#models-add-form'];
      const strays = forms.flatMap((f) => $$(f + ' input, ' + f + ' select')
        .filter((i) => !i.closest('[hidden]') || i.closest('label.field-row'))
        .filter((i) => !i.closest('label.field-row')?.closest('.sec-card'))
        .map((i) => f + ' ' + (i.id || i.type)));
      ok("every setting on every settings screen is a row in a section card; and Warm weights is the same switch on Settings and on Add model",
        ($$('#engine-form .sec-card').length > 0 && strays.length === 0)
        && (['#config-warm', '#add-warm'].every((s) => $(s)?.closest('label.field-row.toggle')
          ?.querySelector('.switch-track'))),
        (strays.join(', ')) + " | " + (['#config-warm', '#add-warm'].map((s) => s + ':'
          + ($(s)?.closest('label')?.className || 'none')).join(' ')));
      const blendHeads = $$('#models-blend h2, #models-blend h4')
        .filter((h) => !h.classList.contains('models-detail-heading'));
      ok('a blend\u2019s blocks are section cards with their own headings',
        blendHeads.length >= 3 && blendHeads.every((h) => h.matches('.sec-card > h2')),
        blendHeads.map((h) => h.tagName + '.' + h.className + ':' + h.textContent).join(' | '));
      const packageBlocks = $$('#models-fetch-list .package-variants, #models-fetch-list .package-included, #models-fetch-list .package-files');
      const paneHead = probe.document.querySelector('.models-detail-heading');
      const scrollRule = (css.match(/\.engine-scroll\s*\{[^}]*\}/) || [''])[0];
      const panesRule = (css.match(/[^{}]*#models-config[^{}]*\{[^}]*overflow-y:\s*auto[^}]*\}/) || [''])[0];
    }
    const about = $('#engine-about-panel');
    const aboutText = $('#engine-about').textContent.replace(/\s+/g, ' ').trim();
    let gitOK, timeOK;
    if (MODE === '--fixtures') {
      gitOK = /jucee-supervisor-9f2c41a07/.test(aboutText);
      timeOK = /Feb\s+6 2026/.test(aboutText);
    } else {
      let build = null;
      try {
        const res = await fetch(LIVE + 'supervisor');
        const payload = await res.json();
        build = payload && payload.build;
      } catch (e) {}
      gitOK = !!build && !!build.git && aboutText.includes(build.git);
      timeOK = !build || !build.time || aboutText.includes(build.time);
    }
    {
      const labels = $$('#engine-about .engine-about-label')
        .map((n) => n.textContent.trim());
      let want = null;
      if (MODE === '--fixtures') want = '9f2c41a07';
      else {
        try { const p = await (await fetch(LIVE + 'supervisor')).json(); want = (p.build && p.build.app) || null; }
        catch (e) {}
      }
      const row = $$('#engine-about .engine-about-row')
        .find((r) => /App version/.test(r.textContent));
    }
    if (MODE === '--fixtures') {
      fixture.engine = { communityUpload: 'false', kvMemCache: '5GB' };
      gear.click(); await sleep(200); gear.click(); await sleep(700);
      const upload = () => $('#engine-communityUpload');
      const shownOff = !!upload() && upload().checked === false;
      const resetOpen = $('#engine-reset').disabled === false;
      $('#engine-reset').click();
      const resetKeeps = !!upload() && upload().checked === false && $('#engine-kvMemCache').value === '';
      $('#engine-cancel').click();
      fixture.engine = { communityUpload: 'false' };
      gear.click(); await sleep(200); gear.click(); await sleep(700);
      const resetIdle = $('#engine-reset').disabled === true;
      fixture.engine = {};
      gear.click(); await sleep(200); gear.click(); await sleep(700);
      const defaultOn = !!upload() && upload().checked === true;
      const nav = $$('#engine-nav a').map((a) => a.textContent);
      upload().checked = false;
      $('#engine-form').dispatchEvent(new win.Event('input', { bubbles: true }));
      fixture.engineResult = { communityUploadTold: 1, communityUploadOthers: 2 };
      $('#engine-save').click();
      await sleep(700);
      const sentOff = !!fixture.lastEngineBody && fixture.lastEngineBody.communityUpload === 'false';
      const savedNote = $('#engine-note') ? $('#engine-note').textContent : '';
      const uploadLabel = upload() && upload().closest('label')?.querySelector('.field-head')?.textContent || '';
      fixture.engineResult = null;
      ok('Upload finished benchmarks is one all-Mac switch, on unless turned off; turning it off saves false, reports a missing Mac, and Reset leaves it as it is',
        shownOff && resetOpen && resetKeeps && resetIdle && defaultOn && sentOff && nav.includes('Community Benchmarks')
          && /all Macs/.test(uploadLabel) && /1 Mac did not answer/.test(savedNote),
        JSON.stringify({ shownOff, resetOpen, resetKeeps, resetIdle, defaultOn, sentOff, nav, uploadLabel, savedNote }));
    }
    if (MODE === '--fixtures') {
      fixture.engine = { kvMemCache: '5GB', kvDiskSpaceMb: '8192' };
      gear.click();
      await sleep(200);
      gear.click();
      await sleep(700);
      $('#engine-reset').click();
      $('#engine-cancel').click();
      const ramRange = $('#engine-kvMemCache-range');
      if (MODE === '--fixtures') {
        ok("the RAM cache is measured against the wired limit, not the whole memory (+1 more)",
          (ramRange.hidden === false && ramRange.max === '96' && ramRange.value === '5')
          && (/KV cache 5 GiB \(5%\)/.test($('#engine-kvMemCache-extra').textContent)
          && /91 GiB left/.test($('#engine-kvMemCache-extra').textContent)
          && /of 96 GiB RAM/.test($('#engine-kvMemCache-extra').textContent)),
          ('hidden=' + ramRange.hidden + ' max=' + ramRange.max + ' value=' + ramRange.value) + " | " + ($('#engine-kvMemCache-extra').textContent.replace(/\s+/g, ' ').trim()));
      }
      if (MODE === '--fixtures') {
        $('#engine-kvMemCache').value = '200GB';
        $('#engine-kvMemCache').dispatchEvent(new win.Event('input', { bubbles: true }));
        ok('a KV cache larger than the GPU limit is refused, with the numbers, and Save is off',
          /200 GiB/.test($('#engine-note').textContent) && /96 GiB/.test($('#engine-note').textContent)
          && $('#engine-note').hidden === false && $('#engine-save').disabled === true,
          $('#engine-note').textContent + ' | save disabled=' + $('#engine-save').disabled);
        $('#engine-kvMemCache').value = '90GB';
        $('#engine-kvMemCache').dispatchEvent(new win.Event('input', { bubbles: true }));
        ok('and one inside it is not',
          $('#engine-save').disabled === false,
          $('#engine-note').textContent + ' | save disabled=' + $('#engine-save').disabled);
      }
      $('#engine-kvMemCache').value = '512MB';
      $('#engine-kvMemCache').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#engine-kvMemCache-range').value = '9';
      $('#engine-kvMemCache-range').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#engine-kvMemCache-range').value = '0';
      $('#engine-kvMemCache-range').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#engine-kvMemCache').value = '5GB';
      $('#engine-kvMemCache').dispatchEvent(new win.Event('input', { bubbles: true }));
      if (MODE === '--fixtures') {
        const savedInstance = fixture.instance;
        $('#engine-kvMemCache').value = '6GB';
        $('#engine-kvMemCache').dispatchEvent(new win.Event('input', { bubbles: true }));
        fixture.instance = Object.assign({}, fixture.instance,
          { state: 'ready', modelId: 'deepseek-v4-flash', port: 8000, uptimeSeconds: 90 });
        $('#tab-models').click();
        await sleep(700);
        gear.click();
        await until(() => /Model 22 GiB/.test($('#engine-kvMemCache-extra').textContent), 4000 / SPEED);
        $('#engine-kvMemCache').value = '90GB';
        $('#engine-kvMemCache').dispatchEvent(new win.Event('input', { bubbles: true }));
        fixture.instance = savedInstance;
        $('#tab-models').click();
        await sleep(700);
        gear.click();
        await until(() => !/Model 22 GiB/.test($('#engine-kvMemCache-extra').textContent), 4000 / SPEED);
        $('#engine-kvMemCache').value = '5GB';
        $('#engine-kvMemCache').dispatchEvent(new win.Event('input', { bubbles: true }));
      }
      $('#engine-kvDiskDir').value = '/Volumes/NAS/cache';
      $('#engine-kvDiskDir').dispatchEvent(new win.Event('input', { bubbles: true }));
      await until(() => $('#engine-folder-volume').hidden === false, 4000 / SPEED);
      $('#engine-kvDiskSpaceMb').value = '2000000';
      $('#engine-kvDiskSpaceMb').dispatchEvent(new win.Event('input', { bubbles: true }));
      ok('a budget bigger than the volume has free is a warning, and the press stays live',
        /1\.8 TiB/.test($('#engine-kvDiskSpaceMb-extra .field-warn').textContent)
        && /Macintosh HD/.test($('#engine-kvDiskSpaceMb-extra .field-warn').textContent)
        && $('#engine-save').disabled === false,
        $('#engine-kvDiskSpaceMb-extra').textContent.replace(/\s+/g, ' ').trim());
      {
        const tryDisk = (v) => {
          $('#engine-kvDiskSpaceMb').value = v;
          $('#engine-kvDiskSpaceMb').dispatchEvent(new win.Event('input', { bubbles: true }));
          return { note: $('#engine-note').textContent, off: $('#engine-save').disabled };
        };
        const zero = tryDisk('0');
        const huge = tryDisk('3000000');
        tryDisk('2000000');
        ok('a disk size the engine would exit on, 0 or past its integer of megabytes, is refused with Save off',
          /above 0/.test(zero.note) && zero.off && /at most 2,097,151 GB/.test(huge.note) && huge.off,
          JSON.stringify({ zero, huge }));
      }
      {
        $('#engine-kvCacheMinTokens').value = '0';
        $('#engine-kvCacheMinTokens').dispatchEvent(new win.Event('input', { bubbles: true }));
        const minZero = { note: $('#engine-note').textContent, off: $('#engine-save').disabled };
        $('#engine-kvCacheMinTokens').value = '';
        $('#engine-kvCacheMinTokens').dispatchEvent(new win.Event('input', { bubbles: true }));
        ok('minimum tokens of 0 is refused with Save off',
          /above 0/.test(minZero.note) && minZero.off,
          JSON.stringify(minZero));
      }
      fixture.engineSpace = { volume: null, why: 'This machine could not read the space on that volume.' };
      $('#engine-kvDiskDir').value = '/Volumes/NAS/other';
      $('#engine-kvDiskDir').dispatchEvent(new win.Event('input', { bubbles: true }));
      await until(() => $('#engine-folder-volume').hidden === true, 4000 / SPEED);
      fixture.engineSpace = null;
      $('#engine-kvDiskDir').value = '';
      $('#engine-kvMemCache').value = '5GB';
      $('#engine-kvDiskSpaceMb').value = '8';
      $('#engine-kvDiskDir').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#engine-kvMemCache').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#engine-kvDiskSpaceMb').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#engine-cancel').click();
      $('#engine-kvDiskDir').parentNode.querySelector('[data-engine-browse]').click();
      await sleep(500);
      const browse = $('#engine-kvDiskDir').parentNode.querySelector('[data-engine-browse]');
      browse.click();
      await sleep(200);
      const offered = $('#engine-folder-list').querySelector('button');
      offered.click();
      await sleep(200);
      fixture.engineDirsRefuse = 'This machine offers the folders you can write a checkpoint to: your home, and anything mounted in /Volumes.';
      $('#engine-folder-crumbs').querySelector('button').click();
      await sleep(200);
      ok('a folder it will not offer is refused in the server\u2019s own words',
        /your home, and anything mounted in \/Volumes/.test($('#engine-folder-list').textContent)
        && $('#engine-folder-select').disabled === true,
        $('#engine-folder-list').textContent.slice(0, 120));
      fixture.engineDirsRefuse = '';
      $('#engine-folder-crumbs').querySelector('button').click();
      await sleep(200);
      {
        const places = $$('#engine-folder-places button');
        const drives = places.find((b) => b.textContent === 'Drives');
        if (drives) drives.click();
        await sleep(200);
        const pressed = $('#engine-folder-places button[aria-pressed="true"]');
        ok('the picker offers every place the machine does, so a drive is one press away',
          places.map((b) => b.textContent).join(',') === 'Home,Drives'
            && $('#engine-folder-path').textContent === '/Volumes'
            && !!pressed && pressed.textContent === 'Drives',
          places.map((b) => b.textContent + '=' + b.getAttribute('aria-pressed')).join(',')
            + ' | ' + $('#engine-folder-path').textContent);
        if (places[0]) places[0].click();
        await sleep(200);
      }
      $('#engine-folder-list').querySelector('button').click();
      await sleep(200);
      $('#engine-folder-select').click();
      const active = win.document.activeElement;
      const diskShown = $('#engine-kvDiskSpaceMb').value;
      $('#engine-kvMemCache').value = '8';
      $('#engine-kvCacheRejectDifferentQuant').checked = true;
      $('#engine-temperature').value = '0.7';
      fixture.engineWrites = 0;
      $('#engine-form').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#engine-save').click();
      await sleep(700);
      ok("and saving sends every field for this machine, not for a model (+2 more)",
        (!!fixture.lastEngineBody && fixture.lastEngineBody.kvMemCache === '8GB'
        && fixture.lastEngineBody.kvDiskSpaceMb === '8192'
        && fixture.lastEngineBody.kvCacheRejectDifferentQuant === 'true'
        && fixture.lastEngineBody.temperature === '0.7'
        && fixture.lastEngineBody.top_k === ''
        && fixture.lastEngineBody.memoryGuardAggressive === ''
        && fixture.lastEngineBody.communityUpload === ''
        && fixture.lastEngineBody.maxTokens === ''
        && Object.keys(fixture.lastEngineBody).length === 18)
        && ($('#view-engine').hidden === false && $('#engine-actions').hidden)
        && (fixture.engineWrites === 1) && diskShown === '8',
        (JSON.stringify(fixture.lastEngineBody).slice(0, 600)) + " | " + ('writes=' + fixture.engineWrites));
      $('#engine-kvMemCache').value = '12GB';
      $('#engine-form').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#tab-models').click(); gear.click(); await sleep(700);
      $('#engine-cancel').click();
      ok("discard restores the saved value; only the engine\\u2019s real defaults appear inside fields",
        ($('#engine-kvMemCache').value === '8' && $('#engine-actions').hidden)
        && ($('#engine-kvMemCache').placeholder === '0' && $('#engine-batchedSession').placeholder === '2'
        && $('#engine-kvDiskDir').placeholder === '~/Library/Caches/jucee'
        && $('#engine-kvDiskSpaceMb').placeholder === '4' && $('#engine-kvCacheMinTokens').placeholder === '512'
        && $('#engine-ttl').placeholder === '1800'));
      const ttlPanel = $('#engine-ttl').closest('.panel');
      ok('the idle TTL is a setting of the model lifetime',
        ttlPanel.id === 'engine-sec-life',
        ttlPanel.textContent.replace(/\s+/g, ' ').slice(0, 90));
      $('#engine-ttl').value = '900';
      $('#engine-form').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#engine-save').click();
      await sleep(700);
      $('#engine-ttl').value = '';
      $('#engine-form').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#engine-save').click();
      await sleep(700);
      ok('an empty ttl is an empty override, not the placeholder\u2019s number',
        fixture.lastEngineBody.ttl === '',
        'ttl=' + JSON.stringify(fixture.lastEngineBody.ttl));
      $('#engine-kvMemCache').value = '1.5';
      $('#engine-form').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#engine-save').click();
      await sleep(700);
      ok('a memory size with a fraction reaches the engine as whole megabytes, a spelling it reads',
        fixture.lastEngineBody.kvMemCache === '1536MB',
        'kvMemCache=' + JSON.stringify(fixture.lastEngineBody.kvMemCache));
      $('#engine-kvMemCache').value = '';
      $('#engine-form').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#engine-save').click();
      await sleep(700);
      ok('clearing a field sends an empty override, never its placeholder', fixture.lastEngineBody.kvMemCache === '');
      fixture.engineSaveError = true;
      $('#engine-kvMemCache').value = '6GB';
      $('#engine-form').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#engine-save').click();
      await sleep(700);
      ok('a failed save keeps the edit and offers another save',
        $('#engine-kvMemCache').value === '6GB' && !$('#engine-save').disabled && !$('#engine-note').hidden);
      fixture.engineSaveError = false;
      $('#engine-cancel').click();
      fixture.engineReadError = true;
      $('#tab-models').click(); gear.click(); await sleep(700);
      ok('a failed load blocks edits and offers retry',
        $('#engine-kvMemCache').disabled && !$('#engine-retry').hidden && $('#engine-save').disabled);
      fixture.engineReadError = false;
      $('#engine-retry').click(); await sleep(700);
      ok('retry reads the stored settings again', !$('#engine-kvMemCache').disabled && $('#engine-retry').hidden);
      fixture.engine = null;
    }
    if (MODE === '--fixtures' || MODE === '--live') {
      $('#engine-temperature').value = '.95';
      $('#engine-top_p').value = '.95';
      $('#engine-min_p').value = '.05';
      $('#engine-top_k').value = '50';
      $('#engine-form').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#engine-save').click();
      await sleep(700);
      if (MODE === '--fixtures') {
      }
      $('#engine-top_p').value = '095';
      $('#engine-form').dispatchEvent(new win.Event('input', { bubbles: true }));
      await sleep(150);
      ok("a leading zero in the machine\\u2019s own top-p turns the save press off; and the sheet says which field it is and what the field takes",
        ($('#engine-save').disabled === true)
        && (/Top-p/.test($('#engine-note').textContent || '')
        && /0\.95/.test($('#engine-note').textContent || '')),
        ('disabled=' + $('#engine-save').disabled) + " | " + (JSON.stringify($('#engine-note').textContent)));
      if (MODE === '--fixtures') {
        fixture.lastEngineBody = null;
        $('#engine-save').click();
        await sleep(500);
        ok('the refused press sends nothing', fixture.lastEngineBody === null,
          JSON.stringify(fixture.lastEngineBody).slice(0, 160));
      }
      try { win.stopPolling(); } catch (e) { }
      await boot();
      await sleep(1400);
      $('#tab-engine').click();
      await sleep(700);
      fixture.engine = null;
    }
  }

  $('#tab-models').click();
  console.log('\n== closing it again ==');
  $('#models-installed-toggle').click();
  await sleep(400);
}

async function idleMachineSuite() {
  {
    const terminalMessages = [];
    win.webkit = { messageHandlers: { juceeTerminal: { postMessage: (message) => terminalMessages.push(message) } } };
    $('#tab-chat').click();
    await sleep(700);
    const empty = $('#chat-log .chat-empty');
    const pick = empty && Array.from(empty.querySelectorAll('button')).find((b) => /Pick a model/.test(b.textContent));
    empty?.querySelector('button')?.click();
    ok("with nothing running, Chat can open OMP on desktop, offers Pick a model, and keeps the composer disabled without repeating the prompt",
      $('#chat-side').hidden === true && $('#chat-omp').hidden === true && !!empty && /No model running/.test(empty.textContent)
        && !!pick && $('#chat-input').disabled === true && $('#chat-input').placeholder === ''
        && terminalMessages.includes('open'),
      JSON.stringify({ side: $('#chat-side').hidden, headerOmp: $('#chat-omp').hidden,
        empty: empty ? empty.textContent.replace(/\s+/g, ' ') : null,
        pick: !!pick, input: $('#chat-input').disabled, placeholder: $('#chat-input').placeholder, terminalMessages }));
    delete win.webkit;
    $('#tab-topology').click();
    await sleep(400);
  }

  console.log('\n== the machine you are on, with nothing loaded ==');
  await sleep(1600);
  const drawn = rings();
  const text = drawn.map((r) => r.textContent.replace(/\s+/g, ' ')).join(' | ');
  {
    const side = $('#topo-side');
    const kv = {};
    const kids = Array.from(side.querySelectorAll('.kv > *'));
    for (let i = 0; i + 1 < kids.length; i += 2) kv[kids[i].textContent] = kids[i + 1].textContent;
    const sideText = side.textContent.replace(/\s+/g, ' ');
  }
  const rdmaRow = () => {
    const kids = Array.from($('#topo-side').querySelectorAll('.kv > *'));
    for (let i = 0; i + 1 < kids.length; i += 2) if (kids[i].textContent === 'RDMA') return kids[i + 1].textContent;
    return null;
  };
  await leadHere();
  fixture.rdma = { status: 'disabled', devices: 0 };
  await sleep(2500);
  ok('a machine whose RDMA is off says so, and where it is switched on',
    /^Off/.test(rdmaRow() || '') && /Privacy & Security|Recovery/.test(rdmaRow() || ''), String(rdmaRow()));
  fixture.rdma = { status: 'enabled', devices: 3 };
  await sleep(2500);
  ok('and one whose RDMA is on says on', rdmaRow() === 'On', String(rdmaRow()));
  fixture.rdma = null;
}

async function blendsSuite() {
  console.log('\n== a blend is one unit, chosen and refused as one ==');
  if (LIVE || PLAIN || LEGACY || READONLY || NOMODEL) return;
  const savedModels = fixture.models;
  const savedPeers = fixture.peers;
  const savedInstance = fixture.instance;
  const mach = (name, nodeId, extra) => Object.assign({
    name, nodeId, self: false, online: true, busy: false,
    modelId: null, runId: null, state: 'off',
  }, extra || {});
  const blendOf = (id, target, mode, machines, status) =>
    ({ id, blend: target, mode, machines, status, running: false });
  const blendModels = Object.assign({}, savedModels, { models: [
    blendOf('duo', 'deepseek-v4-flash', 'tensor',
      [mach('this machine', 'c3db55a17267f12d', { self: true }),
       mach('Mac Studio', 'a41e07c9d5b2803f')], 'ready'),
    blendOf('taken', 'glm-4.7-air', 'pipeline',
      [mach('this machine', 'c3db55a17267f12d', { self: true }),
       mach('Mac mini', '9f1c02e7aa34b8d1',
            { busy: true, modelId: 'ds4f-studio', runId: 'run-88', state: 'ready' })], 'busy'),
    blendOf('two', 'glm-4.7-air', 'tensor',
      [mach('this machine', 'c3db55a17267f12d',
            { self: true, busy: true, modelId: 'ds4f-studio', runId: 'run-89', state: 'ready' }),
       mach('Mac mini', '9f1c02e7aa34b8d1',
            { busy: true, modelId: 'ds4f-studio', runId: 'run-88', state: 'ready' })], 'busy'),
    blendOf('short', 'deepseek-v4-flash', 'pipeline',
      [mach('Mac Studio', 'a41e07c9d5b2803f'),
       mach('studio-display', '77ab3c0d19ea5f62', { online: false })], 'degraded'),
    blendOf('gone', 'no-such-model', 'single',
      [mach('this machine', 'c3db55a17267f12d', { self: true })], 'absent'),
    blendOf('solo', 'glm-4.7-air', 'single',
      [mach('Studio-Machine', 'c3db55a17267f12d', { self: true })], 'ready'),
  ].concat(savedModels.models) });
  const busyPeers = JSON.parse(JSON.stringify(savedPeers));
  const mini = busyPeers.peers.find((p) => p.nodeId === '9f1c02e7aa34b8d1');
  if (mini && mini.probe && mini.probe.supervisor) {
    mini.probe.supervisor.instance = { state: 'ready', modelId: 'ds4f-studio',
      runId: 'run-88', port: 8000, processId: 515, uptimeSeconds: 91.0,
      allowControl: true, role: null, layers: null, tensorParallel: false,
      exitCode: null, exitSignal: null, lastError: null, log: '' };
    mini.probe.supervisor.metrics = { residentModelBytes: 97640426496 };
  }
  fixture.models = blendModels;
  fixture.peers = busyPeers;
  await sleep(1400);

  const pickerRows = () => $$('#model-picker-list .picker-row');
  const blendRowInPicker = (id) => pickerRows().find((r) => r.dataset.id === id);
  const openPicker = async () => {
    if ($('#model-picker').hidden) $('#model-picker-toggle').click();
    await sleep(300);
  };
  const closePicker = async () => {
    if (!$('#model-picker').hidden) $('#model-picker-toggle').click();
    await sleep(200);
  };
  const selectFromPicker = async (id) => {
    await openPicker();
    const row = blendRowInPicker(id) || pickerRows().find((r) => r.dataset.id === id);
    if (!row) return false;
    row.click();
    await sleep(400);
    return true;
  };

  await openPicker();
  ok("the picker carries the blends beside the models; a blend row shows the inline blend glyph and tier strip and a model row never does",
    (pickerRows().some((r) => r.dataset.id === 'duo' && r.dataset.blend === '1'))
    && (pickerRows().every((r) => r.dataset.blend === '1'
      ? (r.querySelector('.picker-row-tier')?.dataset.blend === '1'
         && (r.querySelector('.picker-row-tier')?.textContent || '').trim() === ''
         && r.querySelector('.picker-blend-mark') !== null)
      : (r.querySelector('.picker-row-tier')?.dataset.blend !== '1'
         && r.querySelector('.picker-blend-mark') === null))),
    (pickerRows().map((r) => r.dataset.id).join(',')) + " | " + (pickerRows().map((r) => r.dataset.id + '=' + (r.dataset.blend === '1'
      ? 'blend-mark:' + !!r.querySelector('.picker-blend-mark')
      : 'model-mark:' + !!r.querySelector('.picker-blend-mark'))).join(',')));
  const duoRow = blendRowInPicker('duo');
  ok('a blend row says what it launches and how it spreads',
    !!duoRow && /tensor across 2 machines/.test(duoRow.textContent)
      && /ready/.test(duoRow.textContent),
    duoRow ? duoRow.textContent.replace(/\s+/g, ' ') : 'no row');
  const takenRow = blendRowInPicker('taken');
  ok("and a blend whose machines are loaded says Blocked; the count names the blends as their own kind",
    (!!takenRow && /Blocked/.test(takenRow.textContent)
      && !/busy/.test(takenRow.textContent))
    && (/blend/.test($('#model-picker-count').textContent)),
    (takenRow ? takenRow.textContent.replace(/\s+/g, ' ') : 'no row') + " | " + ($('#model-picker-count').textContent));
  await closePicker();

  $('#tab-models').click();
  await sleep(400);
  const picked = await selectFromPicker('duo');
  ok('and picking it from another screen walks to Topology, where the plan is drawn',
    picked === false || doc.body.dataset.tab === 'topology',
    'tab=' + doc.body.dataset.tab);
  if (picked) {
    ok("the chrome names the blend that was picked (+2 more)",
      ($('#model-picker-label').textContent === 'duo')
      && (win.document.querySelector('#placement [data-placement="tensor"]')
        .getAttribute('aria-checked') === 'true')
      && (win.localStorage.getItem('ds4-console-selected-blend') === 'duo'
        && win.localStorage.getItem('ds4-console-selected-model') === 'deepseek-v4-flash'),
      ($('#model-picker-label').textContent) + " | " + ($('#model-picker-label').textContent) + " | " + ([win.localStorage.getItem('ds4-console-selected-blend'),
       win.localStorage.getItem('ds4-console-selected-model')].join(' | ')));
    $('#tab-topology').click();
    await sleep(400);
    const planText = $('#topo-plan').textContent.replace(/\s+/g, ' ');
    ok("the plan is the machines the blend names; and the launch button is live over it",
      (/2 of 3 machines take part/.test(planText)
        && /duo blend names the machines/.test(planText))
      && (!$('#model-launch').disabled),
      (planText.slice(0, 200)) + " | " + ($('#model-launch').title.slice(0, 80)));
    const saveBtn = $('#topo-save-blend');
    ok("a launchable plan offers Save as blend; and it stands in the Cluster panel\\u2019s header, not in the plan banner",
      (!!saveBtn && !saveBtn.hidden)
      && (!!saveBtn && !!saveBtn.closest('#topo-main > .panel-head') && !saveBtn.closest('#topo-plan')
        && !saveBtn.classList.contains('btn')),
      ('save-btn=' + (saveBtn ? saveBtn.hidden + ' ' + saveBtn.textContent.trim() : 'none')) + " | " + (saveBtn ? 'parent=' + saveBtn.parentElement.className : 'no button'));
    saveBtn.click();
    await sleep(60);
    const dlg = $('#blend-dialog');
    ok("the save dialog opens; the save is disabled until the plan is named",
      (!!dlg && dlg.open === true)
      && ($('#blend-dialog-save').disabled === true),
      ('open=' + (dlg && dlg.open)));
    $('#blend-dialog-name').value = 'saved-duo';
    $('#blend-dialog-name').dispatchEvent(new win.Event('input', { bubbles: true }));
    $('#blend-dialog-save').click();
    await sleep(100);
    ok("the save posts the plan as a blend; the dialog closes after the save",
      (!!fixture.lastBlendsBody
        && fixture.lastBlendsBody.id === 'saved-duo'
        && fixture.lastBlendsBody.blend === 'deepseek-v4-flash'
        && fixture.lastBlendsBody.mode === 'tensor'
        && fixture.lastBlendsBody.machines.indexOf('Studio-Machine') >= 0
        && fixture.lastBlendsBody.machines.indexOf('Mac Studio') >= 0
        && fixture.lastBlendsBody.machines.indexOf('this machine') < 0)
      && (!($('#blend-dialog').open)),
      ('sent=' + JSON.stringify(fixture.lastBlendsBody || null)) + " | " + ('still open'));
    const afterKey = win.document.activeElement;
    $('#canvas').focus();
    saveBtn.dispatchEvent(new win.MouseEvent('click', { bubbles: true, detail: 1 }));
    await sleep(60);
    const openedByClick = $('#blend-dialog').open;
    $('#blend-dialog-cancel').click();
    await sleep(60);
    const afterClick = win.document.activeElement;
    ok("a dialog a key opened gives focus back to its control; one a click opened leaves nothing focused",
      afterKey === saveBtn && openedByClick && afterClick === win.document.body,
      'after key: ' + (afterKey && (afterKey.id || afterKey.tagName)) + ' | opened by click: ' + openedByClick
        + ' | after click: ' + (afterClick && (afterClick.id || afterClick.tagName)));
    setPlacement('single');
    await sleep(300);
    ok("a strategy press leaves the blend; and the blend is no longer remembered",
      ($('#model-picker-label').textContent !== 'duo')
      && (win.localStorage.getItem('ds4-console-selected-blend') === null),
      ($('#model-picker-label').textContent) + " | " + (String(win.localStorage.getItem('ds4-console-selected-blend'))));
  }

  if (await selectFromPicker('short')) {
    $('#tab-topology').click();
    await sleep(400);
    const planText = $('#topo-plan').textContent.replace(/\s+/g, ' ');
    ok("a machine the blend names that is not there refuses the launch; and the button is off over it",
      (/studio-display is missing, so this blend cannot run/.test(planText))
      && ($('#model-launch').disabled === true),
      (planText.slice(0, 200)) + " | " + ($('#model-launch').title.slice(0, 80)));
  }

  if (await selectFromPicker('gone')) {
    ok("the chrome names the blend still; a blend without its model cannot be launched; and the line under it names the unit without a stray comma",
      ($('#model-picker-label').textContent === 'gone')
      && ($('#model-launch').disabled === true)
      && (!$('#model-picker-sub').textContent.includes(',')),
      ($('#model-picker-label').textContent) + " | " + ($('#model-launch').title.slice(0, 90)) + " | " + ($('#model-picker-sub').textContent.trim()));
  }

  if (await selectFromPicker('taken')) {
    $('#tab-topology').click();
    await sleep(400);
    const planText = $('#topo-plan').textContent.replace(/\s+/g, ' ');
    ok("a loaded machine is named with what it runs; and the plan tells you to stop it first",
      (/Mac mini is already running ds4f-studio\. Stop it first to run this blend\./.test(planText)),
      (planText.slice(0, 200)) + " | " + (planText.slice(0, 200)));
    const takenStop = runStopFor(/Mac mini/);
    ok('the list beside Launch is where that run is stopped, and its strip carries no Stop',
      !!takenStop && !$$('#topo-run .run-stop').length,
      runsRows().map((r) => r.textContent).join(' | '));
    closeRuns();
    ok('and the button is off over a blocked blend', $('#model-launch').disabled === true);
  }

  $('#tab-models').click();
  await sleep(400);
  $('#models-blends-toggle').click();
  await sleep(300);
  const blendTableRows = () => rows().filter((r) => r.dataset.blend === '1');
  ok("the Blends view lists the blends; and the menu of file kinds is not on screen with them",
    (blendTableRows().length === 7)
    && ($('#models-kind').hidden === true && $('#models-kind-label').hidden === true
      && $('#models-blends-toggle').getAttribute('aria-checked') === 'true'
      && $('#models-installed-toggle').getAttribute('aria-checked') === 'false'),
    (blendTableRows().length + ' rows') + " | " + ('kind hidden: ' + $('#models-kind').hidden
      + ', blends checked: ' + $('#models-blends-toggle').getAttribute('aria-checked')));
  const takenViewRow = blendTableRows().find((r) => r.dataset.modelId === 'taken');
  ok('a blocked blend\'s run press is refused on the row',
    !!takenViewRow && takenViewRow.querySelector('[data-action="run"]').disabled === true,
    takenViewRow ? takenViewRow.textContent.replace(/\s+/g, ' ').slice(0, 80) : 'no row');

  const panelRow = (id) => blendTableRows().find((r) => r.dataset.modelId === id);
  const panelText = () => $('#models-blend').textContent.replace(/\s+/g, ' ');
  const rowRun = (id) => panelRow(id).querySelector('[data-action="run"]');
  panelRow('duo').click();
  await sleep(300);
  ok("a chosen blend is drawn in the detail column, and the model\\'s settings stand down (+7 more)",
    ($('#models-blend').hidden === false && $('#models-config').hidden === true)
    && (/deepseek/i.test(panelText()) && /tensor/.test(panelText()))
    && (/this machine/.test(panelText()) && /Mac Studio/.test(panelText())
      && /free/.test(panelText()))
    && ($$('#blend-plan-rows .blend-plan-row').every((r) => {
      const st = r.querySelector('.blend-plan-st');
      const dot = st && st.querySelector('.state-dot');
      return !st || (dot && st.textContent.trim() === dot.textContent.trim());
    }))
    && (/blend-plan-row\.bad { background: color-mix\(in srgb, var\(--err\) 7%, transparent\); }/
      .test(fs.readFileSync(path.join(DIR, '../console/styles.css'), 'utf8')))
    && ($('#blend-plan-heading').hidden === false
      && $('#blend-plan-rows').querySelectorAll('.blend-plan-row').length === 3)
    && (/1\/2/.test($('#blend-plan-rows').textContent)
      && $('#blend-split').hidden === true)
    && (/Mac mini is left out/.test($('#blend-notes-list').textContent)
      && $('#blend-notes').hidden === false),
    ('blend: ' + $('#models-blend').hidden + ', config: ' + $('#models-config').hidden) + " | " + (panelText().slice(0, 160)) + " | " + (panelText().slice(0, 200)) + " | " + ($$('#blend-plan-rows .blend-plan-row').map((r) => {
      const st = r.querySelector('.blend-plan-st');
      return st ? JSON.stringify(st.textContent.trim()) : '(head)';
    }).join(' | ')) + " | " + ('the sheet\u2019s .blend-plan-row.bad rule') + " | " + ('heading hidden: ' + $('#blend-plan-heading').hidden + ', rows: '
      + $('#blend-plan-rows').querySelectorAll('.blend-plan-row').length) + " | " + ($('#blend-plan-rows').textContent.replace(/\s+/g, ' ').slice(0, 160)) + " | " + ($('#blend-notes-list').textContent.replace(/\s+/g, ' ').slice(0, 160)));
  const savedText = $('#blend-saved-lines').textContent;
  ok("the saved block quotes the registry\\u2019s own three lines; a plan that can run says nothing about why it cannot",
    ($('#blend-saved').hidden === false
      && /^blend {4}duo\n/m.test(savedText)
      && /^mode {5}tensor\n/m.test(savedText)
      && /^machines /m.test(savedText))
    && ($('#blend-why').hidden === true && rowRun('duo').disabled === false),
    (JSON.stringify(savedText.slice(0, 120))) + " | " + (panelText().slice(-120)));
  {
    const cssText = fs.readFileSync(path.join(DIR, '../console/styles.css'), 'utf8');
    $('#blend-rename').click();
    await sleep(60);
    const opened = !$('#blend-name-input').hidden && $('#blend-name').hidden
      && $('#blend-name-input').value === 'duo' && $('#blend-actions').hidden;
    $('#blend-name-input').value = 'short';
    $('#blend-name-input').dispatchEvent(new doc.defaultView.Event('input', { bubbles: true }));
    const barShown = !$('#blend-actions').hidden && !$('#blend-save').hidden && !$('#blend-cancel').hidden;
    $('#blend-save').click();
    await sleep(150);
    const collisionShown = !$('#blend-name-input').hidden && !$('#blend-actions').hidden
      && /already exists/.test($('#blend-note').textContent);
    $('#blend-name-input').value = 'duo';
    $('#blend-name-input').dispatchEvent(new doc.defaultView.Event('input', { bubbles: true }));
    const clearedOnInput = $('#blend-note').textContent === '' && $('#blend-actions').hidden;
    $('#blend-name-input').value = 'duo edit';
    $('#blend-name-input').dispatchEvent(new doc.defaultView.Event('input', { bubbles: true }));
    $('#blend-cancel').click();
    await sleep(60);
    const discarded = $('#blend-name-input').hidden && !$('#blend-name').hidden && $('#blend-actions').hidden;
    $('#blend-rename').click();
    await sleep(60);
    $('#blend-name-input').value = 'duo renamed';
    $('#blend-name-input').dispatchEvent(new doc.defaultView.Event('input', { bubbles: true }));
    $('#blend-save').click();
    await sleep(200);
    const renamedOk = $('#blend-name-input').hidden && $('#blend-actions').hidden
      && $('#blend-title').textContent === 'duo renamed'
      && !!panelRow('duo renamed') && !panelRow('duo')
      && fixture.lastBlendsBody && fixture.lastBlendsBody.from === 'duo'
      && fixture.lastBlendsBody.id === 'duo renamed';
    $('#blend-rename').click();
    await sleep(60);
    $('#blend-name-input').value = 'duo';
    $('#blend-name-input').dispatchEvent(new doc.defaultView.Event('input', { bubbles: true }));
    $('#blend-save').click();
    await sleep(200);
    const restoredOk = $('#blend-title').textContent === 'duo' && !!panelRow('duo');
    const wrapsCss = /@container blend-plan \(max-width: 40rem\)/.test(cssText)
      && /#models-blend \.blend-saved pre[\s\S]*?white-space:\s*pre-wrap/.test(cssText);
    ok('a blend can be renamed in place with collision handling, and narrow blend detail wraps without horizontal clipping',
      opened && barShown && collisionShown && clearedOnInput && discarded && renamedOk && restoredOk && wrapsCss,
      JSON.stringify({ opened, barShown, collisionShown, clearedOnInput, discarded, renamedOk, restoredOk, wrapsCss,
        title: $('#blend-title').textContent, note: $('#blend-note').textContent }));
  }
  panelRow('short').click();
  await sleep(300);
  ok('a machine that is not answering is drawn offline and the row\'s press is refused',
    $('#blend-why').hidden === false && /offline/.test(panelText())
      && /studio-display/.test(panelText()) && rowRun('short').disabled === true,
    panelText().slice(0, 200));
  const shortRows = () => $$('#blend-plan-rows .blend-plan-row');
  const offlineRow = () => $('#blend-plan-rows .blend-plan-row.is-offline');
  ok("a blend naming a machine that is not there draws its row dimmed, with no numbers (+1 more)",
    ($('#blend-plan-heading').hidden === false
      && shortRows().length === 3
      && offlineRow() !== null
      && /offline/.test(offlineRow().textContent)
      && offlineRow().querySelector('.meter') === null
      && !/\d+\u2013\d+/.test(offlineRow().textContent))
    && ($('#blend-split').hidden === true && $('#blend-notes').hidden === true),
    ('rows: ' + shortRows().length + ', offline row: '
      + (offlineRow() ? offlineRow().textContent.replace(/\s+/g, ' ') : 'none')) + " | " + ('split: ' + $('#blend-split').hidden + ', notes: ' + $('#blend-notes').hidden));
  panelRow('taken').click();
  await sleep(300);
  ok("a pipeline plan is drawn as stages with the layers each holds (+4 more)",
    ($('#blend-split').hidden === false && $('#blend-split-scale').hidden === false
      && /\d+\u2013\d+/.test($('#blend-plan-rows').textContent))
    && (/Mac mini/.test($('#blend-banner').textContent)
      && /DeepSeek V4 Flash/.test($('#blend-banner').textContent)
      && /90\.9 GiB/.test($('#blend-banner').textContent)
      && $('#blend-banner').hidden === false
      && $('#blend-banner').classList.contains('w')
      && rowRun('taken').disabled === true)
    && ($$('#blend-facts dd')[2].textContent === 'Blocked'
      && $$('#blend-facts dd')[2].classList.contains('w'))
    && (/DeepSeek V4 Flash loaded/.test($('#blend-plan-rows').textContent)
      && !/ds4f-studio loaded/.test($('#blend-plan-rows').textContent)
      && $$('#blend-plan-rows .blend-plan-row').filter((r) => / loaded$/.test(
        ((r.querySelector('.blend-plan-st') || {}).textContent || '').trim())).length === 1)
    && ($('#blend-why').hidden === true),
    ($('#blend-plan-rows').textContent.replace(/\s+/g, ' ').slice(0, 200)) + " | " + (panelText().slice(0, 300)) + " | " + (panelText().slice(0, 240)) + " | " + ($('#blend-plan-rows').textContent.replace(/\s+/g, ' ').slice(0, 240)) + " | " + ('why hidden: ' + $('#blend-why').hidden));

  panelRow('two').click();
  await sleep(300);
  ok("a blend with two machines loaded names both; and the banner names exactly the two machines whose rows say loaded",
    ((() => {
      const banner = $('#blend-banner').textContent.replace(/\s+/g, ' ');
      return /Studio-Machine/.test(banner) && /Mac mini/.test(banner)
        && /89\.9 GiB/.test(banner) && /90\.9 GiB/.test(banner);
    })())
    && ((() => {
      const rowsNow = $$('#blend-plan-rows .blend-plan-row').map((r) => ({
        text: r.textContent.replace(/\s+/g, ' '),
        now: ((r.querySelector('.blend-plan-st') || {}).textContent || '').trim(),
      }));
      const loadedRows = rowsNow.filter((x) => / loaded$/.test(x.now));
      const banner = $('#blend-banner').textContent.replace(/\s+/g, ' ');
      const named = banner.match(/Can\u2019t launch yet\. (.*)\. Stop it on Topology first\./);
      return loadedRows.length === 2
        && !!named && (named[1].match(/ has DeepSeek V4 Flash loaded/g) || []).length === 2
        && loadedRows.every((x) => named[1].indexOf(/Studio-Machine/.test(x.text)
          ? 'Studio-Machine' : 'Mac mini') >= 0);
    })()),
    ($('#blend-banner').textContent.replace(/\s+/g, ' ')) + " | " + ($('#blend-banner').textContent.replace(/\s+/g, ' ') + ' || '
      + $$('#blend-plan-rows .blend-plan-row').map((r) => r.textContent.replace(/\s+/g, ' ')).join(' | ')));

  panelRow('taken').click();
  await sleep(300);
  await openPicker();
  const blendsUiText = [
    $('#models-blend').textContent,
    blendTableRows().map((r) => r.textContent).join(' '),
    pickerRows().map((r) => r.textContent).join(' '),
    pickerRows().map((r) => r.title).join(' '),
    $('#model-picker-sub').textContent,
  ].join(' ');
  await closePicker();

  const runSelfInstance = fixture.instance;
  const runMiniInstance = (busyPeers.peers.find((p) => p.nodeId === '9f1c02e7aa34b8d1')
    .probe.supervisor.instance);
  fixture.instance = { state: 'ready', modelId: 'deepseek-v4-flash',
    runId: 'run-live', port: 8000, processId: 511, uptimeSeconds: 12.5,
    allowControl: true, role: 'coordinator', layers: '0:28', tensorParallel: false,
    exitCode: null, exitSignal: null, lastError: null, log: '' };
  const liveMini = busyPeers.peers.find((p) => p.nodeId === '9f1c02e7aa34b8d1');
  liveMini.probe.supervisor.instance = { state: 'ready', modelId: 'deepseek-v4-flash',
    runId: 'run-live', port: 8000, processId: 515, uptimeSeconds: 12.0,
    allowControl: true, role: null, layers: '28:output', tensorParallel: false,
    exitCode: null, exitSignal: null, lastError: null, log: '' };
  liveMini.probe.supervisor.metrics = { residentModelBytes: 55834574848 };
  const liveBlend = blendOf('live', 'deepseek-v4-flash', 'pipeline',
    [mach('this machine', 'c3db55a17267f12d', { self: true }),
     mach('Mac mini', '9f1c02e7aa34b8d1')], 'busy');
  liveBlend.running = true;
  fixture.models.models.unshift(liveBlend);
  await openPicker();
  await sleep(3000);
  blendRowInPicker('live').click();
  await sleep(300);
  ok("a blend that is the live run answers with the run, not a plan; the live blend reports the memory the engine measures",
    ($('#blend-banner').hidden === false
      && $('#blend-banner').classList.contains('ok')
      && $('#blend-why').hidden === true
      && /0\u201328/.test($('#blend-plan-rows').textContent)
      && /28\u201342/.test($('#blend-plan-rows').textContent)
      && rowRun('live').disabled === true)
    && (/52 GiB/.test($('#blend-plan-rows').textContent)),
    (panelText().slice(0, 300)) + " | " + ($('#blend-plan-rows').textContent.replace(/\s+/g, ' ').slice(0, 240)));

  $('#tab-models').click();
  await sleep(400);
  blendRowInPicker('solo').click();
  await sleep(800);
  ok('a blend with nothing loaded is not blocked because another machine is',
    $('#blend-banner').hidden === true
      && $('#blend-why').hidden === true
      && rowRun('solo').disabled === false
      && /Studio-Machine/.test($('#blend-plan-rows').textContent),
    panelText().slice(0, 240));

  fixture.instance = runSelfInstance;
  liveMini.probe.supervisor.instance = runMiniInstance;
  delete liveMini.probe.supervisor.metrics;
  $('#tab-models').click();
  await sleep(400);
  panelRow('gone').click();
  await sleep(300);
  ok("a blend whose model has left the registry is refused (+2 more)",
    (rowRun('gone').disabled === true)
    && ($('#blend-plan-heading').hidden === true && $('#blend-plan').hidden === true)
    && (!$('#models-blend').querySelector('button[data-action]')),
    (panelText().slice(0, 200)) + " | " + ('heading: ' + $('#blend-plan-heading').hidden + ', plan: ' + $('#blend-plan').hidden) + " | " + ($('#models-blend').querySelectorAll('button[data-action]').length + ' action presses'));
  const goneEntry = fixture.models.models.find((m) => m.id === 'gone');
  const goneRemove = () => panelRow('gone').querySelector('[data-action="remove-blend"]');
  ok('a blocked blend keeps its current refusal: the run press is what is off, and its remove still asks',
    panelRow('taken').querySelector('[data-action="run"]').disabled === true
      && panelRow('taken').querySelector('[data-action="remove-blend"]').disabled === false
      && panelRow('taken').querySelector('[data-action="remove-blend"]').classList.contains('btn-danger'),
    'taken run disabled: ' + panelRow('taken').querySelector('[data-action="run"]').disabled
      + ', remove disabled: ' + panelRow('taken').querySelector('[data-action="remove-blend"]').disabled);
  goneRemove().click();
  await sleep(400);
  ok('the trash opens the blend question in the model dialog shell',
    $('#remove-model-dialog').open === true
      && /\bgone\b/.test($('#remove-model-title').textContent)
      && $('#remove-model-own').children.length === 0
      && $('#remove-model-files-go').hidden === true
      && $('#remove-model-row').classList.contains('btn-danger')
      && win.document.activeElement === $('#remove-model-cancel'),
    $('#remove-model-title').textContent + ' | ' + $('#remove-model-row').textContent);
  $('#remove-model-dialog').dispatchEvent(new win.MouseEvent('click'));
  await sleep(200);
  goneRemove().click();
  await sleep(400);
  $('#remove-model-row').click();
  await sleep(900);
  ok("remove blend takes the line and none of the weights; and the panel stands down when the plan it was drawing is gone",
    (!!fixture.lastRemove && fixture.lastRemove.id === 'gone'
      && fixture.lastRemove.file === false && fixture.lastRemove.deleted.length === 0)
    && ($('#models-blend').hidden === true),
    (JSON.stringify(fixture.lastRemove || null).slice(0, 160)) + " | " + (panelText().slice(0, 80)));
  fixture.models.models.push(goneEntry);
  await sleep(1400);
  $('#models-installed-toggle').click();
  await sleep(300);
  $('#models-blends-toggle').click();
  await sleep(300);
  const duoViewRow = blendTableRows().find((r) => r.dataset.modelId === 'duo');
  if (duoViewRow) {
    fixture.lastInstanceBody = null;
    duoViewRow.querySelector('[data-action="run"]').click();
    await sleep(900);
    const sent = fixture.lastInstanceBody || {};
    ok("a blend\\'s run launches the model it names; and the spread it was written with is the spread that is sent",
      (sent.modelId === 'deepseek-v4-flash')
      && (sent.tpWorkers === 2 && Array.isArray(sent.workers) && sent.workers.length === 1),
      (JSON.stringify(sent).slice(0, 120)) + " | " + (JSON.stringify({ tpWorkers: sent.tpWorkers, workers: sent.workers }).slice(0, 160)));
    fixture.instance = Object.assign({}, savedInstance,
      { state: 'off', modelId: null, port: 0, processId: null });
    await sleep(1400);
  }

  {
    const seg = $('#placement [data-placement="single"]');
    if (seg && seg.getAttribute('aria-checked') !== 'true') seg.click();
    await sleep(400);
    $('#model-picker-toggle').click();
    await sleep(300);
    const row = $$('#model-picker-list .picker-row')
      .find((r) => r.dataset.id && !r.dataset.blend);
    const pickedId = row ? row.dataset.id : null;
    if (row) row.click();
    await sleep(400);
    await leadHere();
    fixture.launchPulls = true;
    fixture.lastInstanceBody = null;
    $('#model-launch').click();
    await sleep(200);
    ok('a launch that sends this machine fetching says Fetching at once',
      pickedId !== null && $('#model-launch').textContent === 'Fetching'
        && !!fixture.lastInstanceBody && fixture.lastInstanceBody.modelId === pickedId,
      $('#model-launch').textContent + ' | sent='
        + JSON.stringify(fixture.lastInstanceBody || {}));
    fixture.launchPulls = false;
    fixture.pull = null;
    fixture.instance = Object.assign({}, savedInstance,
      { state: 'off', modelId: null, port: 0, processId: null });
    await sleep(1400);
  }

  if (await selectFromPicker('duo')) {
    fixture.models = savedModels;
    await sleep(1400);
    ok('a blend the registry no longer carries is dropped',
      $('#model-picker-label').textContent !== 'duo'
        && win.localStorage.getItem('ds4-console-selected-blend') === null,
      $('#model-picker-label').textContent + ' | '
        + String(win.localStorage.getItem('ds4-console-selected-blend')));
  }

  fixture.models = blendModels;
  fixture.peers = busyPeers;
  fixture.seedBlend = 'duo';
  try { win.stopPolling(); } catch (e) { }
  await boot();
  await sleep(1400);
  ok("a remembered blend comes back as the unit; with the strategy it was written with",
    ($('#model-picker-label').textContent === 'duo')
    && (win.document.querySelector('#placement [data-placement="tensor"]')
      .getAttribute('aria-checked') === 'true'),
    ($('#model-picker-label').textContent));
  await selectFromPicker('glm-4.7-air');
  ok('and picking a model leaves the blend, as one choice or the other',
    $('#model-picker-label').textContent !== 'duo'
      && win.localStorage.getItem('ds4-console-selected-blend') === null,
    $('#model-picker-label').textContent);
  fixture.seedBlend = null;
  fixture.models = savedModels;
  fixture.peers = savedPeers;
  fixture.instance = Object.assign({}, savedInstance,
    { state: 'off', modelId: null, port: 0, processId: null });
  setPlacement('single');
  await sleep(1400);
  $('#models-blends-toggle').click();
  await sleep(400);
  ok('no blends is a centred empty state, not a grey row in a table',
    $('#models-empty').hidden === false
      && $('#models-empty-line2').hidden === false
      && $('#models-empty-action').hidden === false
      && $('#models-table-panel').hidden === true,
    'empty shown: ' + !$('#models-empty').hidden
      + ' | ' + $('#models-empty-title').textContent
      + ' | table hidden: ' + $('#models-table-panel').hidden);
  $('#models-empty-action').click();
  await sleep(400);
  $('#tab-models').click();
  await sleep(400);
  $('#models-installed-toggle').click();
  await sleep(400);
  const search = $('#models-search');
  const savedSearch = search.value;
  search.value = 'zzz-no-such-model';
  search.dispatchEvent(new win.Event('input', { bubbles: true }));
  await sleep(400);
  search.value = savedSearch;
  search.dispatchEvent(new win.Event('input', { bubbles: true }));
  await sleep(400);
}

async function peersSuite() {

  console.log('\n== the model selector is in the chrome ==');
  {
    const btn = $('#model-picker-toggle');
    const launch = $('#model-launch');

    btn.click();
    await sleep(400);
    const rows = () => $$('#model-picker-list .picker-row');
    if (!rows().length) {
    } else {
    const search = $('#model-picker-search');
    const term = rows()[0].querySelector('.picker-name').textContent.slice(0, 12);
    search.value = term;
    search.dispatchEvent(new doc.defaultView.Event('input', { bubbles: true }));
    await sleep(300);

    const chosenName = rows()[0].querySelector('.picker-name').textContent;
    rows()[0].click();
    await sleep(400);

    $('#model-picker-toggle').click();
    await sleep(300);
    search.value = '';
    search.dispatchEvent(new doc.defaultView.Event('input', { bubbles: true }));
    await sleep(300);
    const onDisk = rows().find((r) => r.querySelector('.state-dot[data-state="idle"]'));
    ok('an on-disk model can be chosen from the chrome', !!onDisk,
      rows().map((r) => r.textContent.replace(/\s+/g, ' ').slice(0, 50)).join(' | '));
    if (onDisk) {
      const id = onDisk.dataset.id;
      onDisk.click();
      await sleep(500);
      ok('the button becomes Launch for a model on disk',
        launch.textContent === 'Launch' || launch.textContent === 'Stop', launch.textContent);
    }
    if ($('#model-picker').hidden) $('#model-picker-toggle').click();
    await sleep(200);
    doc.dispatchEvent(new doc.defaultView.KeyboardEvent('keydown',
      { key: 'Escape', bubbles: true }));
    await sleep(200);
    }
  }

  console.log('\n== a failed run explains itself ==');
  if (!LIVE && !PLAIN && !LEGACY && !NOMODEL) {
    const before = fixture.instance;
    fixture.instance = {
      state: 'failed', modelId: 'qwen38-27b', port: 58847, processId: null,
      exitCode: 1, exitSignal: null, uptimeSeconds: 0.0, lastUptimeSeconds: 472,
      lastError: 'model process exited with code 1', allowControl: true, log: '',
    };
    if (process.env.PROBE_STARTING) {
      fixture.instance = {
        state: 'starting', modelId: 'qwen38-flash-next', port: 58847,
        processId: 41207, uptimeSeconds: 3.2, allowControl: true, log: '',
      };
    }
    $('#tab-models').click();
    await sleep(1400);
    const bar = $('#models-run').textContent.replace(/\s+/g, ' ');
    const val = (label) => {
      const f = $$('#models-run .runbar-field').find(
        (x) => x.firstChild.textContent === label);
      return f ? f.lastChild.textContent : null;
    };
    const dashes = $$('#models-run .runbar-value').filter(
      (v) => v.textContent === '\u2014');
    fixture.instance = before;
    await sleep(900);
  }

  console.log('\n== the button answers where it is pressed ==');
  {
    fixture.instance = Object.assign({}, fixture.instance,
      { state: 'off', modelId: null, port: 0, processId: null });
    $('#tab-models').click();
    await sleep(1400);
    await leadHere();
    const launch = $('#model-launch');
    const note = $('#model-launch-note');
    if (LIVE || PLAIN || LEGACY) {
      ok('a button that cannot act says why', launch.disabled ? !!launch.title : true,
        launch.title);
    } else {
      ok("a selection arms the button; and it is quiet before a press",
        (launch.disabled === false)
        && (note.textContent === ''),
        (launch.title) + " | " + (note.textContent));
      launch.click();
      const immediateButton = launch.textContent.trim();
      ok("the button answers the press before the request is sent; and nothing repeats it beside the button",
        (/Starting|Stopping/i.test(immediateButton) && launch.disabled === true)
        && (note.textContent === ''),
        (JSON.stringify(immediateButton + ' disabled=' + launch.disabled)) + " | " + (JSON.stringify(note.textContent)));
      await sleep(1200);
      if (!NOMODEL) {
        ok('a press answers in the chrome, on this tab',
          note.textContent.length > 0
            || $('#model-launch').textContent.trim() === 'Stop'
            || $('#model-launch-bar').classList.contains('is-on'),
          JSON.stringify(note.textContent + ' / ' + $('#model-launch').textContent));
      }

      if (LIVE) {
        console.log('  (skipped: a live server serves a real model)');
      } else {
      fixture.instance = Object.assign({}, fixture.instance,
        { state: 'off', modelId: null, port: 0, processId: null });
      fixture.runError = 'metal backend unavailable; aborting startup';
      $('#tab-topology').click();
      await sleep(1500);
      $('#model-launch').click();
      const banner = $('#banner');
      for (let i = 0; i < 40 && !/metal backend unavailable/.test(banner.textContent); i++) {
        await sleep(10);
      }
      const said = banner.textContent + ' ' + banner.title + ' ' + (note.title || '');
      ok("a refused launch says why, without waiting for a poll; and says it in the error tone, not as a status",
        (/metal backend unavailable/.test(said))
        && (banner.dataset.severity === 'error' || banner.dataset.severity === 'warn'),
        (JSON.stringify(said.slice(0, 120))) + " | " + (String(banner.dataset.severity)));
      fixture.runError = null;
      await sleep(1200);

      fixture.instance = Object.assign({}, fixture.instance,
        { state: 'off', modelId: null, port: 0, processId: null });
      await sleep(1200);
      const worker = (extra) => [Object.assign(
        { host: '127.0.0.1', port: 8000, ok: false, status: 0 }, extra)];
      fixture.workers = worker({ downloading: true,
        detail: 'Sending the model. It will start when ready.' });
      await untilReal(() => !$('#model-launch').disabled, 5000);
      $('#model-launch').click();
      await sleep(700);
      ok('a machine fetching the weights is not drawn as a failure',
        !/Sending the model/.test($('#banner').textContent),
        JSON.stringify($('#banner').textContent.slice(0, 120)));

      fixture.instance = Object.assign({}, fixture.instance,
        { state: 'off', modelId: null, port: 0, processId: null });
      await untilReal(() => !$('#model-launch').disabled, 5000);
      await sleep(1200);
      fixture.workers = worker({ status: 404, downloading: true,
        detail: 'Model is already on disk. Starting now.' });
      $('#model-launch').click();
      await sleep(700);
      ok('a machine that already had the model is not drawn as a failure either',
        !/already on disk/.test($('#banner').textContent)
          && !/Failed/.test($('#banner').textContent),
        JSON.stringify($('#banner').textContent.slice(0, 120)));
      fixture.instance = Object.assign({}, fixture.instance,
        { state: 'off', modelId: null, port: 0, processId: null });
      await sleep(1200);
      fixture.workers = worker({ status: 500, detail: 'that machine did not start it' });
      await untilReal(() => !$('#model-launch').disabled, 5000);
      $('#model-launch').click();
      await sleep(700);
      ok('a machine that refused the launch is',
        /did not start it/.test($('#banner').textContent),
        JSON.stringify($('#banner').textContent.slice(0, 120)));
      fixture.workers = null;
      fixture.instance = Object.assign({}, fixture.instance,
        { state: 'off', modelId: null, port: 0, processId: null });
      await sleep(1200);

      {
        const savedPeers = fixture.peers;
        const reachable = (name, nodeId) => ({
          name, nodeId, host: name.toLowerCase() + '.local', port: 8000,
          model: null, seenSecondsAgo: 1, self: false, offline: false,
          probe: { answered: true, cors: true, pull: null,
                   supervisor: { host: { memoryAvailableBytes: 96000000000,
                                         gpuBudgetBytes: 96000000000,
                                         workingSetBytes: 96 * 1024 ** 3,
                                         memoryPhysicalBytes: 137438953472 } } },
        });
        fixture.peers = Object.assign({}, savedPeers, {
          peers: savedPeers.peers.filter((p) => p.self)
            .concat([reachable('Twin', 'ffffffffffffffff'),
                     Object.assign(reachable('Twin', 'ffffffffffffffff'), { host: 'twin-again.local' })]),
          links: [],
        });
        fixture.instance = Object.assign({}, fixture.instance,
          { state: 'off', modelId: null, port: 0, processId: null });
        await sleep(1200);
        $('#tab-topology').click();
        await sleep(300);
        ok('the strategy names each way to spread a model, not a select',
          !!win.document.querySelector('#placement [data-placement="pipeline"]')
          && $('#placement').tagName !== 'SELECT');
        setPlacement('pipeline');
        await sleep(300);
        fixture.lastInstanceBody = null;
        $('#model-launch').click();
        await sleep(900);
        const sent = fixture.lastInstanceBody || {};
        ok("a split launch sends this machine\\'s place in it; and names the machine that takes the rest",
          (typeof sent.role === 'string' && sent.role.length > 0
            && typeof sent.layers === 'string' && typeof sent.listen === 'string')
          && (Array.isArray(sent.workers) && sent.workers.length === 1
            && sent.workers[0].role === 'worker' && !!sent.workers[0].host
            && !!sent.workers[0].layers),
          (JSON.stringify(sent).slice(0, 160) + ' | ' + $('#banner').textContent.slice(0, 80)) + " | " + (JSON.stringify(sent.workers || null).slice(0, 200)));
        {
          const selfNode = 'c3db55a17267f12d';
          const twinNode = 'ffffffffffffffff';
          const fo = Array.isArray(sent.failover) ? sent.failover : [];
          const byLost = new Map(fo.map((e) => [e.lost, e]));
          const shaped = (e, other) => !!e && (typeof e.why === 'string' && e.why.length > 0
            ? !e.body
            : !!e.body && e.body.modelId === sent.modelId && e.node === other
              && !e.body.workers && !e.body.failover && !!e.host && !!e.port);
          ok("the worker is named by the id the failover plan uses; and the launch carries the plan for each machine going; after every field of its own",
            (sent.workers && sent.workers[0] && sent.workers[0].node === twinNode)
            && (fo.length === 2 && shaped(byLost.get(twinNode), selfNode)
              && shaped(byLost.get(selfNode), twinNode))
            && (Object.keys(sent).pop() === 'failover'),
            (JSON.stringify(sent.workers || null).slice(0, 200)) + " | " + (JSON.stringify(fo).slice(0, 400)) + " | " + (Object.keys(sent).join(',')));
        }
        {
          fixture.instance = Object.assign({}, fixture.instance,
            { state: 'off', modelId: null, port: 0, processId: null });
          await sleep(1200);
          setPlacement('tensor');
          await sleep(400);
          setPlacement('pipeline');
          await sleep(400);
        }
        {
          const twinId = 'ffffffffffffffff';
          const ring = (id) => win.document.querySelector(
            '#topo-graph .topo-node[data-node="' + id + '"]');
          const roundSelected = () => ($$('#topo-graph .topo-node')
            .filter((g) => g.getAttribute('aria-current') === 'true')
            .map((g) => g.dataset.node)[0] || 'none');
          const twinRing = ring(twinId);
          ok('the picture offers the other machine to start on', !!twinRing,
            $$('#topo-graph .topo-node').map((g) => g.dataset.node).join(','));
          if (twinRing) {
            const selfRing = $$('#topo-graph .topo-node').find((g) => g.dataset.node !== twinId);
            fixture.instance = Object.assign({}, fixture.instance,
              { state: 'off', modelId: null, port: 0, processId: null });
            await sleep(1200);
            pressToLead(win, twinRing);
            await sleep(500);
            ok('and selecting it is what the launch follows',
              /led by/.test($('#topo-plan').textContent)
              && /Twin/.test($('#topo-plan').textContent),
              $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 140));
            fixture.lastInstanceBody = null;
            fixture.lastClusterLaunch = null;
            $('#model-launch').click();
            await sleep(900);
            const ask = fixture.lastClusterLaunch || {};
            ok("launching sends the placement to that machine, not to this one; and that machine is handed layer 0, this one a worker slice",
              (!!ask.host && !!ask.port && fixture.lastInstanceBody === null)
              && (ask.role === 'coordinator' && /^0:/.test(String(ask.layers))
              && Array.isArray(ask.workers) && ask.workers.length === 1
              && ask.workers[0].role === 'worker' && !!ask.workers[0].layers),
              (JSON.stringify(ask).slice(0, 180)) + " | " + (JSON.stringify({ role: ask.role, layers: ask.layers, workers: ask.workers }).slice(0, 220)));
            fixture.instance = Object.assign({}, fixture.instance,
              { state: 'off', modelId: null, port: 0, processId: null });
            await sleep(1200);
            fixture.leaderNoModel = true;
            fixture.lastClusterLaunch = null;
            $('#model-launch').click();
            await sleep(900);
            ok('a leader without the model says so in its own words',
              /no model named/.test($('#banner').textContent),
              $('#banner').textContent.replace(/\s+/g, ' ').slice(0, 160));
            fixture.leaderNoModel = false;
            fixture.leaderFetching = true;
            $('#model-launch').click();
            await sleep(900);
            const fetchBanner = $('#banner');
            ok('a leader that is sent the weights reads as a download, not a failure',
              !fetchBanner.hidden && fetchBanner.dataset.severity === 'warn'
              && /Sending the model/.test(fetchBanner.textContent)
              && !/\u2014|that machine/.test(fetchBanner.textContent)
              && !/not on this machine|no model named/.test(fetchBanner.textContent),
              fetchBanner.dataset.severity + ' | '
                + fetchBanner.textContent.replace(/\s+/g, ' ').slice(0, 160));
            const prevPeersForPullFail = fixture.peers;
            fixture.peers = Object.assign({}, fixture.peers, {
              peers: fixture.peers.peers.map((p) => (p.nodeId === twinId && p.probe && p.probe.supervisor
                ? Object.assign({}, p, {
                  probe: Object.assign({}, p.probe, {
                    supervisor: Object.assign({}, p.probe.supervisor, {
                      pull: { active: false, stage: 'failed', file: 'big.gguf',
                        error: 'Not enough free disk space for big.gguf (69.8 GiB free, 467.2 GiB needed).' },
                    }),
                  }),
                }) : p)),
            });
            await sleep(1500);
            const pullFailBanner = $('#banner');
            ok('a peer transfer failure clears the sending banner, shows the disk error, and keeps a model selected',
              !pullFailBanner.hidden && pullFailBanner.dataset.severity === 'error'
              && /Not enough free disk space/.test(pullFailBanner.textContent)
              && !/No model selected/.test($('#topo-plan').textContent),
              pullFailBanner.dataset.severity + ' | '
                + pullFailBanner.textContent.replace(/\s+/g, ' ').slice(0, 160)
                + ' | plan=' + $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 80));
            fixture.peers = prevPeersForPullFail;
            fixture.leaderFetching = false;
            fixture.peers = Object.assign({}, fixture.peers, {
              peers: fixture.peers.peers.map((p) => (p.nodeId === twinId
                ? Object.assign({}, p, { offline: true, probe: null }) : p)),
            });
            fixture.instance = Object.assign({}, fixture.instance,
              { state: 'off', modelId: null, port: 0, processId: null });
            const baseState = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'state.json'), 'utf8'));
            const wasState = fixture.state;
            fixture.state = Object.assign({}, baseState, { seq: (baseState.seq || 0) + 5000 });
            await sleep(1500);
            ok("a machine that stopped answering keeps its ring; and the selection stays on it through a poll",
              (!!ring(twinId))
              && (roundSelected() === twinId),
              ($$('#topo-graph .topo-node').map((g) => g.dataset.node).join(',')) + " | " + (roundSelected() + ' | ' + $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 90)));
            fixture.state = wasState;
            fixture.lastInstanceBody = null;
            fixture.lastClusterLaunch = null;
            const button = $('#model-launch');
            const wasDisabled = button.disabled;
            button.click();
            await sleep(900);
            ok('and starting on it is refused, not quietly done here',
              wasDisabled === true
              && fixture.lastInstanceBody === null && fixture.lastClusterLaunch === null,
              button.disabled + ' | title: ' + JSON.stringify(button.title)
                + ' | plan: '
                + $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 60));
            if (selfRing) pressToLead(win, selfRing);
            await sleep(300);
          }
        }
        setPlacement('single');
        fixture.peers = savedPeers;
        fixture.instance = Object.assign({}, fixture.instance,
          { state: 'off', modelId: null, port: 0, processId: null });
        await sleep(1200);
      }

      {
        const savedPeers = fixture.peers;
        const reachable = (name, nodeId) => ({
          name, nodeId, host: name.toLowerCase() + '.local', port: 8000,
          model: null, seenSecondsAgo: 1, self: false, offline: false,
          probe: { answered: true, cors: true, pull: null,
                   supervisor: { host: { memoryAvailableBytes: 96000000000,
                                         gpuBudgetBytes: 96000000000,
                                         workingSetBytes: 96 * 1024 ** 3,
                                         memoryPhysicalBytes: 137438953472 } } },
        });
        fixture.peers = Object.assign({}, savedPeers, {
          peers: [{ name: 'this machine', nodeId: 'c3db55a17267f12d', host: 'localhost',
                    port: 8000, model: null, seenSecondsAgo: 0, self: true,
                    offline: false, probe: null },
                  reachable('Twin', 'ffffffffffffffff')],
          links: [],
        });
        fixture.instance = Object.assign({}, fixture.instance,
          { state: 'off', modelId: null, port: 0, processId: null });
        await sleep(1200);
        $('#tab-topology').click();
        await sleep(300);
        $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(300);
        const airRow = $$('#model-picker-list .picker-row')
          .find((r) => r.dataset.id === 'glm-4.7-air');
        if (airRow) airRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(900);
        setPlacement('tensor');
        await sleep(300);
        fixture.lastInstanceBody = null;
        $('#model-launch').click();
        await sleep(900);
        const tp = fixture.lastInstanceBody || {};
        ok("a tensor launch names the world it is making (+2 more)",
          (tp.role === 'coordinator' && tp.tensorParallel === true
            && tp.tpWorkers === 2 && typeof tp.listen === 'string'
            && !tp.layers)
          && (Array.isArray(tp.workers) && tp.workers.length === 1
            && tp.workers[0].role === 'worker'
            && tp.workers[0].tensorParallel === true
            && !tp.workers[0].listen && !tp.workers[0].layers)
          && (Array.isArray(tp.failover) && tp.failover.length === 2
            && tp.failover.every((e) => !!e.lost && (!!e.why || (!!e.body && !e.body.tensorParallel)))),
          (JSON.stringify(tp).slice(0, 180)) + " | " + (JSON.stringify(tp.workers || null).slice(0, 200)) + " | " + (JSON.stringify(tp.failover || null).slice(0, 300)));
        {
          const savedBench = fixture.benchResults;
          const savedModels = fixture.models;
          fixture.models = Object.assign({}, savedModels, { models: savedModels.models.map((m) => (m.id === 'glm-4.7-air'
            ? Object.assign({}, m, { running: false, gguf: Object.assign({}, m.gguf, { arch: 'qwen4exp' }) }) : m)) });
          fixture.instance = Object.assign({}, fixture.instance,
            { state: 'off', modelId: null, port: 0, processId: null });
          await sleep(1400);
          fixture.benchResults = [
            { id: 'helper-single-here', startedAt: 1792000000, finishedAt: 1792000100,
              status: 'done', error: null, modelId: 'glm-4.7-air', blend: null,
              strategy: 'single', leader: 'this machine', machines: ['this machine'],
              performance: [{ target: 1000, prefillTokensPerSecond: 1000 }], intelligence: [] },
            { id: 'helper-single-twin', startedAt: 1792000001, finishedAt: 1792000101,
              status: 'done', error: null, modelId: 'glm-4.7-air', blend: null,
              strategy: 'single', leader: 'Twin', machines: ['Twin'],
              performance: [{ target: 1000, prefillTokensPerSecond: 500 }], intelligence: [] }];
          await sleep(1400);
          if ($('#model-picker').hidden) $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
          await sleep(300);
          const coRow = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'glm-4.7-air');
          if (coRow) coRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
          await sleep(900);
          setPlacement('helper');
          await sleep(400);
          fixture.lastInstanceBody = null;
          $('#model-launch').click();
          await sleep(900);
          const hb = fixture.lastInstanceBody || {};
          const hw = Array.isArray(hb.workers) && hb.workers.length === 1 ? hb.workers[0] : {};
          ok("a Co-Prefill launch names the helper and leaves the leader every layer",
            hw.role === 'helper' && hw.layers === '0:15' && hw.listen === '0.0.0.0 9920'
              && !hb.role && !hb.layers && !hb.coordinator
              && Array.isArray(hb.failover) && hb.failover.length === 2
              && hb.failover.every((e) => !!e.lost
                && (!!e.why || (!!e.body && !e.body.role && !e.body.layers))),
            JSON.stringify(hb).slice(0, 300) + ' | plan: ' + $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 300));
          fixture.benchResults = savedBench;
          fixture.models = savedModels;
          setPlacement('single');
          await sleep(300);
        }
        if (NOMODEL) {
          console.log('  (skipped: nothing runs on a machine with nothing loaded)');
        } else {
          const beforeFailover = fixture.instance;
          fixture.instance = Object.assign({}, fixture.instance,
            { state: 'ready', modelId: tp.modelId, runId: 'run-after-twin', port: 8000,
              processId: 4242, role: null, layers: null, tensorParallel: false,
              failover: { lost: 'Twin' } });
          await sleep(1500);
          ok('a run that carries on after a machine went says so in the bar',
            !$('#banner').hidden
              && /The model moved off Twin\./.test($('#banner').textContent || '')
              && $('#banner').dataset.severity === 'warn',
            JSON.stringify($('#banner').textContent));
          $('#banner').click();
          await sleep(300);
          fixture.instance = beforeFailover;
        }
        {
          const savedHostClamp = fixture.host;
          fixture.host = Object.assign({}, savedHostClamp, {
            gpuClamped: { clockMHz: 338, maxMHz: 1620, tempC: 54.5 },
          });
          await sleep(1200);
          const localShown = !$('#banner').hidden
            && $('#banner').dataset.severity === 'warn'
            && /338 MHz/.test($('#banner').textContent || '')
            && /Reboot/.test($('#banner').textContent || '');
          $('#banner-close').click();
          fixture.host = Object.assign({}, savedHostClamp, {
            gpuClamped: { clockMHz: 340, maxMHz: 1620, tempC: 54.7 },
          });
          await sleep(1200);
          const stayedShut = $('#banner').hidden === true;
          fixture.host = Object.assign({}, savedHostClamp, { gpuClamped: null });
          const savedPeerSup = fixture.peers.peers[1].probe.supervisor;
          fixture.peers.peers[1].probe.supervisor = Object.assign({}, savedPeerSup, {
            host: Object.assign({}, savedPeerSup.host, {
              gpuClamped: { clockMHz: 338, maxMHz: 1620, tempC: 52.0 },
            }),
          });
          await sleep(1200);
          const peerShown = !$('#banner').hidden
            && $('#banner').dataset.severity === 'warn'
            && /Twin/.test($('#banner').textContent || '')
            && /338 MHz/.test($('#banner').textContent || '');
          fixture.peers.peers[1].probe.supervisor = savedPeerSup;
          fixture.host = savedHostClamp;
          await sleep(1200);
          const cleared = $('#banner').hidden === true;
          ok('a cool macOS GPU clamp warns in the bar for this machine or a peer, holds dismissal across jitter, and clears once normal',
            localShown && stayedShut && peerShown && cleared,
            'local=' + localShown + ' shut=' + stayedShut + ' peer=' + peerShown + ' cleared=' + cleared
              + ' text=' + JSON.stringify($('#banner').textContent));
        }
        {
          const savedHostWired = fixture.host;
          const savedPeerSup = fixture.peers.peers[1].probe.supervisor;
          const MIB = 1024 * 1024;
          const PHYS256 = 256 * 1024 * MIB;
          fixture.host = Object.assign({}, savedHostWired, {
            memoryPhysicalBytes: PHYS256,
            gpuBudgetBytes: 253952 * MIB,
          });
          await sleep(1200);
          const localBanner = !$('#banner').hidden
            && $('#banner').dataset.severity === 'warn'
            && /under 5% headroom/.test($('#banner').textContent || '')
            && /safe max 249036 MB \(95% of 256 GiB\)/.test($('#banner').title || '')
            && /sudo sysctl iogpu\.wired_limit_mb=249036/.test($('#banner').textContent || '');
          $('#tab-engine').click();
          await sleep(400);
          const warnBox = $('#engine-wired-warn');
          const copyBtn = warnBox && warnBox.querySelector('button');
          const engineWarn = !!warnBox && !warnBox.hidden
            && /sudo sysctl iogpu\.wired_limit_mb=249036/.test(warnBox.textContent || '')
            && /Recommended max: 249,036 MB \(95% of RAM\)/.test(warnBox.textContent || '')
            && !!copyBtn && copyBtn.getAttribute('type') === 'button'
            && copyBtn.classList.contains('btn-icon') && copyBtn.textContent === ''
            && !!copyBtn.querySelector('svg')
            && /Copy the command to lower the GPU memory limit/.test(copyBtn.getAttribute('aria-label') || '');
          const wiredCopies = [];
          const hadClipboard = Object.getOwnPropertyDescriptor(win.navigator, 'clipboard');
          Object.defineProperty(win.navigator, 'clipboard', {
            configurable: true,
            value: { writeText: async (t) => { wiredCopies.push(t); } },
          });
          copyBtn.click();
          await sleep(60);
          const firstCopyAria = copyBtn.getAttribute('aria-label');
          const copyWorks = wiredCopies.length === 1
            && wiredCopies[0] === 'sudo sysctl iogpu.wired_limit_mb=249036'
            && copyBtn.classList.contains('is-done') && copyBtn.getAttribute('aria-label') === 'Copied';
          Object.defineProperty(win.navigator, 'clipboard', {
            configurable: true,
            value: { writeText: async () => { throw new Error('denied'); } },
          });
          copyBtn.click();
          await sleep(60);
          const copyFails = copyBtn.classList.contains('is-error')
            && !copyBtn.classList.contains('is-done')
            && copyBtn.getAttribute('aria-label') === 'Copy failed';
          if (hadClipboard) Object.defineProperty(win.navigator, 'clipboard', hadClipboard);
          else delete win.navigator.clipboard;
          $('#tab-topology').click();
          await sleep(300);
          const dismissedKey = $('#banner').dataset.key || '';
          $('#banner-close').click();
          await sleep(1200);
          const persisted = !!dismissedKey
            && (win.localStorage.getItem('ds4-banner-dismissed-v1') || '').includes(dismissedKey);
          const stayedShut = $('#banner').hidden === true;
          fixture.host = Object.assign({}, savedHostWired, {
            memoryPhysicalBytes: PHYS256,
            gpuBudgetBytes: 249036 * MIB,
          });
          await sleep(1200);
          $('#tab-engine').click();
          await sleep(300);
          const safeExactCleared = $('#banner').hidden === true && $('#engine-wired-warn').hidden === true;
          $('#tab-topology').click();
          await sleep(300);
          fixture.host = Object.assign({}, savedHostWired, {
            memoryPhysicalBytes: PHYS256,
            gpuBudgetBytes: 253952 * MIB,
          });
          await sleep(1200);
          const stayedShutAfterClear = $('#banner').hidden === true;
          fixture.host = savedHostWired;
          fixture.peers.peers[1].probe.supervisor = Object.assign({}, savedPeerSup, {
            host: Object.assign({}, savedPeerSup.host, {
              memoryPhysicalBytes: PHYS256,
              gpuBudgetBytes: 253952 * MIB,
            }),
          });
          await sleep(1200);
          const peerBanner = !$('#banner').hidden
            && $('#banner').dataset.severity === 'warn'
            && /Twin/.test($('#banner').textContent || '')
            && /sudo sysctl iogpu\.wired_limit_mb=249036/.test($('#banner').textContent || '');
          fixture.peers.peers[1].probe.supervisor = savedPeerSup;
          fixture.host = savedHostWired;
          try { win.localStorage.removeItem('ds4-banner-dismissed-v1'); } catch (e) {}
          await sleep(1200);
          const cleared = $('#banner').hidden === true;
          let halfBanner = false;
          let halfWarn = false;
          fixture.host = Object.assign({}, savedHostWired, {
            memoryPhysicalBytes: 128 * 1024 * MIB,
            gpuBudgetBytes: 126 * 1024 * MIB,
          });
          await sleep(1200);
          halfBanner = !$('#banner').hidden
            && $('#banner').dataset.severity === 'warn'
            && /safe max 124518 MB \(95% of 128 GiB\)/.test($('#banner').title || '')
            && /sudo sysctl iogpu\.wired_limit_mb=124518/.test($('#banner').textContent || '');
          $('#tab-engine').click();
          await sleep(300);
          halfWarn = !$('#engine-wired-warn').hidden
            && /Recommended max: 124,518 MB \(95% of RAM\)/.test($('#engine-wired-warn').textContent || '')
            && /iogpu\.wired_limit_mb=124518/.test($('#engine-wired-warn').textContent || '');
          fixture.host = Object.assign({}, savedHostWired, {
            memoryPhysicalBytes: PHYS256,
            gpuBudgetBytes: 253952 * MIB,
          });
          await sleep(1200);
          $('#tab-topology').click();
          await sleep(300);
          ok('a GPU wired limit above 95% of RAM warns for this Mac or a peer, uses a copy icon, computes 5% from each Mac\'s RAM, holds dismissal across reload, and clears at 95%',
            localBanner && engineWarn && copyWorks && copyFails && persisted && stayedShut
              && stayedShutAfterClear && safeExactCleared && peerBanner && halfBanner && halfWarn && cleared,
            'local=' + localBanner + ' engine=' + engineWarn + ' persisted=' + persisted + ' shut=' + stayedShut
              + ' resurface=' + stayedShutAfterClear + ' safe95=' + safeExactCleared + ' peer=' + peerBanner
              + ' copy=' + copyWorks + ' copyFail=' + copyFails + ' copies=' + JSON.stringify(wiredCopies)
              + ' firstAria=' + firstCopyAria
              + ' aria=' + (copyBtn ? copyBtn.getAttribute('aria-label') : 'no button')
              + ' halfBanner=' + halfBanner + ' halfWarn=' + halfWarn + ' cleared=' + cleared
              + ' text=' + JSON.stringify($('#banner').textContent));
        }
        setPlacement('single');
        fixture.peers = savedPeers;
        await sleep(1200);
      }

      {
        const savedModels = fixture.models;
        const savedHost = fixture.host;
        const savedInstance = fixture.instance;
        const big = { id: 'qwen38-mixed', model: '/models/qwen38-mixed.gguf', ctx: 163840,
          running: false, mtp: true,
          vision: '/models/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf',
          gguf: { readable: true, arch: 'qwen4exp', blockCount: 30,
                  contextLength: 262144, fileBytes: 202400000000,
                  residentBytes: 100000000000, diskOnlyBytes: 102400000000,
                  ds4Family: true } };
        fixture.models = Object.assign({}, savedModels,
          { models: [big].concat(savedModels.models) });
        fixture.instance = Object.assign({}, fixture.instance,
          { state: 'off', modelId: null, port: 0, processId: null });
        fixture.host = { memoryAvailableBytes: 88000000000,
                         memoryPhysicalBytes: 137438953472,
                         gpuBudgetBytes: 131000000000 };
        await sleep(1200);
        $('#tab-topology').click();
        await sleep(300);
        $('#model-picker-toggle').click();
        await sleep(300);
        const row = $$('#model-picker-list .picker-row')
          .find((r) => r.dataset.id === 'qwen38-mixed');
        ok('a model with a disk-only n-gram region is offered', !!row,
          $$('#model-picker-list .picker-row').map((r) => r.dataset.id).join(','));
        if (row) {
          row.click();
          await sleep(500);
          await leadHere();
          {
            const planName = $('#topo-plan .plan-name');
            const counted = win.__ds4bytes(100000000000);
            ok('and the plan counts the smaller',
              $('#topo-plan').textContent.includes(counted),
              $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 160)
                + ' | title: ' + JSON.stringify(planName ? planName.title : null));
          }
          setPlacement('single');
          await sleep(200);
          fixture.lastInstanceBody = null;
          $('#model-launch').click();
          await sleep(900);
          ok('a model larger than the free memory still launches',
            !!fixture.lastInstanceBody,
            JSON.stringify(fixture.lastInstanceBody || null).slice(0, 120) + ' | '
              + $('#banner').textContent.slice(0, 100));

          big.ngramTables = 'ram';
          fixture.instance = Object.assign({}, fixture.instance,
            { state: 'off', modelId: null, port: 0, processId: null, log: '' });
          fixture.models.models.forEach((m) => { m.running = false; });
          await sleep(1300);
          const ngramSwitch = () => $('#plan-ngrams input');
          ok('n-grams held in RAM that the machine cannot hold turn the button off, the plan saying why',
            $('#model-launch').disabled === true
            && /N-grams in RAM need 188 GiB on .*\. It can hold 89\.6 GiB\./.test($('#topo-plan').textContent)
            && !!ngramSwitch() && ngramSwitch().checked === false,
            JSON.stringify($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 220)));
          if (ngramSwitch()) {
            ngramSwitch().checked = true;
            ngramSwitch().dispatchEvent(new win.Event('change', { bubbles: true }));
          }
          await sleep(1300);
          ok('and the plan\u2019s switch reads them from the SSD for this launch',
            $('#model-launch').disabled === false
            && !/N-grams in RAM/.test($('#topo-plan').textContent)
            && !!ngramSwitch() && ngramSwitch().checked === true,
            JSON.stringify($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 220)));
          fixture.lastInstanceBody = null;
          $('#model-launch').click();
          await sleep(900);
          ok('and the launch carries that choice',
            !!fixture.lastInstanceBody && fixture.lastInstanceBody.ngramTables === 'ssd',
            JSON.stringify(fixture.lastInstanceBody || null).slice(0, 200));
          delete big.ngramTables;

          fixture.host = { memoryAvailableBytes: 88000000000,
                           memoryPhysicalBytes: 34359738368,
                           gpuBudgetBytes: 30000000000 };
          fixture.instance = Object.assign({}, fixture.instance,
            { state: 'off', modelId: null, port: 0, processId: null, log: '' });
          fixture.models.models.forEach((m) => { m.running = false; });
          await sleep(1300);
          fixture.lastInstanceBody = null;
          ok("a model the machine cannot hold turns the button off (+2 more)",
            ($('#model-launch').disabled === true)
            && (/Single needs/.test($('#topo-plan').textContent)
            && /can hold/.test($('#topo-plan').textContent)
            && /Single needs/.test($('#model-launch').title)
            && $('#model-launch-note').textContent === '')
            && (!/sit idle/.test($('#topo-plan').textContent)),
            ($('#model-launch').title) + " | " + (JSON.stringify($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 120))
              + ' | title: ' + JSON.stringify($('#model-launch').title)
              + ' | note: ' + JSON.stringify($('#model-launch-note').textContent)) + " | " + (JSON.stringify($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 160))));

          fixture.host = { memoryAvailableBytes: 200000000000,
                           memoryPhysicalBytes: 274877906944,
                           gpuBudgetBytes: 21474836480 };
          await sleep(1300);
          ok("a wired limit far below the RAM is said, with the command to raise it; and the refusal still names the RAM, which is not the cap",
            ($('#model-launch').disabled === true
            && /macOS lets the GPU use only part/.test($('#topo-plan').textContent)
            && /sudo sysctl iogpu\.wired_limit_mb=245760/.test($('#topo-plan').textContent))
            && (/256 GiB of memory/.test($('#topo-plan').textContent)
            && /can hold/.test($('#topo-plan').textContent)),
            (JSON.stringify($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 220))) + " | " + (JSON.stringify($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 220))));

          fixture.host = { memoryAvailableBytes: 120000000000,
                           memoryPhysicalBytes: 137438953472,
                           gpuBudgetBytes: 128849018880,
                           memoryCeilingBytes: 90 * 1024 ** 3,
                           memoryGuardAvailableBytes: 120000000000, memoryGuard: 'balanced' };
          await sleep(1300);
          ok('the memory guard\u2019s ceiling, not the wired limit, is what a machine can hold',
            $('#model-launch').disabled === true
            && /This (?:Mac|machine) can hold (?:90|8\d\.\d) GiB/.test($('#topo-plan').textContent)
            && !/sudo sysctl/.test($('#topo-plan').textContent),
            JSON.stringify($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 220)));
          fixture.host = Object.assign({}, fixture.host,
            { memoryCeilingBytes: 118 * 1024 ** 3, memoryGuardAvailableBytes: 1024 ** 3 });
          await sleep(1300);
          ok('memory other apps hold now is a warning, and the button stays live',
            $('#model-launch').disabled === false
            && /available now/.test($('#topo-plan').textContent)
            && /This launch needs about [\d.]+ GiB on .+\. It has [\d.]+ GiB available now\./.test($('#topo-plan').textContent),
            JSON.stringify($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 260)));
          fixture.host = { memoryAvailableBytes: 200000000000,
                           memoryPhysicalBytes: 274877906944,
                           gpuBudgetBytes: 21474836480 };
          await sleep(1300);
          ok("a family the engine can stream is offered the SSD streaming way out of the count; the bar is for what happened, not for what the plan cannot do",
            /SSD streaming/.test($('#topo-plan').textContent)
            && !!$('#topo-plan').querySelector('.plan-control')
            && ($('#banner').hidden === true || !/needs/.test($('#banner').textContent)),
            (JSON.stringify($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 200))) + " | " + (JSON.stringify($('#banner').textContent.replace(/\s+/g, ' ').slice(0, 80))));
          $('#model-launch').click();
          await sleep(900);

          {
            setPlacement('pipeline');
            await sleep(600);
            ok('the engine\u2019s own limit no longer refuses Pipeline for this family',
              /Splits .* layers into/.test($('#topo-plan').textContent)
              && $('#model-launch').disabled === false,
              $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 160) + ' | note: '
                + JSON.stringify($('#model-launch-note').textContent));
            setPlacement('single');
            await sleep(400);
            setPlacement('tensor');
            await sleep(600);
            setPlacement('single');
            await sleep(400);
          }
        }
        const streamingModel = (on) => ({ id: 'ds41f-streaming', model: '/models/ds41f.gguf',
          ctx: 163840, running: false, ssdStreaming: on,
          ssdStreamingCacheExperts: '8GB',
          dflash: true, mtpModel: '/models/DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf', extraEnv: 'DS4_STREAMED_DRAFTERS=1',
          drafterGguf: { arch: 'dfly2', mappedTensorBytes: 768 * 1024 ** 2,
            shape: { block_count: 3, block_size: 6,
              embedding_length: 5120, target_kv_layers: [28, 32, 36] } },
          gguf: fixtureStreamTarget({ readable: true, contextLength: 163840, fileBytes: 167503724544,
            residentBytes: 155692564480, diskOnlyBytes: 0, ds4Family: true }, 'deepseek41') });
        {
          fixture.host = { memoryAvailableBytes: 96 * 1024 ** 3, memoryPhysicalBytes: 128 * 1024 ** 3,
            memoryCeilingBytes: 90 * 1024 ** 3, gpuBudgetBytes: 100 * 1024 ** 3,
            workingSetBytes: 94 * 1024 ** 3 };
          fixture.models = Object.assign({}, savedModels,
            { models: [streamingModel(true)].concat(savedModels.models) });
          await sleep(1200);
          if ($('#model-picker').hidden) $('#model-picker-toggle').click();
          await sleep(300);
          const streamRow = $$('#model-picker-list .picker-row')
            .find((r) => r.dataset.id === 'ds41f-streaming');
          ok('a model set to stream is offered', !!streamRow,
            $$('#model-picker-list .picker-row').map((r) => r.dataset.id).join(','));
          if (streamRow) {
            streamRow.click();
            await sleep(500);
            await leadHere();
            setPlacement('single');
            await sleep(400);
            ok("and a model larger than this machine is not refused for it (+2 more)",
              ($('#model-launch').disabled === false
              && !/Single needs/.test($('#topo-plan').textContent))
              && (!/to load/.test($('#topo-plan').textContent)
              && $$('#topo-side .mem-share.is-over').length === 0
              && /40 layers/.test($('#topo-plan').textContent))
              && (!$('#topo-plan').querySelector('.plan-switch input')
              && !/SSD streaming\s*(On|Off)/.test($('#topo-plan').textContent)),
              ($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 160)) + " | " + ($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 160)) + " | " + ($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 160)));
          }
        }
        {
          fixture.models = Object.assign({}, savedModels,
            { models: [streamingModel(false)].concat(savedModels.models) });
          await sleep(1300);
          ok('a model that does not stream is counted, with the way out where the switch is',
            /Single needs/.test($('#topo-plan').textContent)
            && /Turn on SSD streaming to run it from disk\./.test($('#topo-plan').textContent)
            && /SSD streaming\s*Off/.test($('#topo-plan').textContent)
            && !!$('#topo-plan .plan-switch input'),
            $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 220));
          {
            const self = (fixture.peers.peers || []).find((p) => p.self);
            const twin = {
              name: 'Twin', nodeId: 'ffffffffffffffff', host: 'twin.local', port: 8000,
              model: null, seenSecondsAgo: 1, self: false, offline: false,
              probe: { answered: true, cors: true, pull: null,
                       supervisor: { host: { memoryAvailableBytes: 96000000000,
                                             gpuBudgetBytes: 96000000000,
                                             memoryPhysicalBytes: 137438953472 } } },
            };
            const asked = await plannerPost('/plan', {
              model: 'ds41f-streaming', placement: 'tensor', failover: true,
              world: {
                sup: { allowControl: true, nodeId: self && self.nodeId,
                       host: { memoryAvailableBytes: 200000000000,
                               memoryPhysicalBytes: 274877906944,
                               gpuBudgetBytes: 214748364800 } },
                state: { nodeId: self && self.nodeId },
                peers: { thisNode: self && self.nodeId, peers: self ? [self, twin] : [twin] },
                registry: fixture.models, catalog: {}, scan: {}, benchResults: [],
              },
            });
            let fo = [];
            try { fo = JSON.parse(asked.text).failover || []; } catch (e) { fo = []; }
            ok('a failover that cannot hold the file says the count, not streaming as the way out',
              asked.status === 200
              && Array.isArray(fo)
              && fo.some((e) => typeof e.why === 'string' && /Single needs/.test(e.why))
              && fo.every((e) => !e.why || !/Turn on SSD streaming/.test(e.why)),
              asked.status + ' ' + JSON.stringify(fo).slice(0, 400));
          }
          const streamSwitch = () => $('#topo-plan .plan-switch input');
          fixture.lastModelsBody = null;
          streamSwitch().click();
          await sleep(400);
          ok('turning streaming on for the launch drops the count',
            !/Single needs/.test($('#topo-plan').textContent)
            && $('#model-launch').disabled === false
            && /SSD streaming\s*On/.test($('#topo-plan').textContent)
            && !!$('#topo-plan .plan-switch input'),
            $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 160));
          streamSwitch().click();
          await sleep(400);
          ok('turning it back off brings the count back',
            /Single needs/.test($('#topo-plan').textContent)
            && $('#model-launch').disabled === true
            && /SSD streaming\s*Off/.test($('#topo-plan').textContent),
            $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 160));
          streamSwitch().click();
          await sleep(400);
          fixture.lastInstanceBody = null;
          $('#model-launch').click();
          await sleep(900);
          ok("and the launch asks the engine to stream for this run; still without writing it to the model",
            ((fixture.lastInstanceBody || {}).ssdStreaming === true)
            && (fixture.lastModelsBody === null),
            (JSON.stringify(fixture.lastInstanceBody || null).slice(0, 160)) + " | " + (JSON.stringify(fixture.lastModelsBody || null).slice(0, 140)));
          fixture.instance = Object.assign({}, fixture.instance, { state: 'off', modelId: null, port: 0, processId: null });
          fixture.models = Object.assign({}, savedModels, { models: [Object.assign(streamingModel(true), {
            drafterGguf: null,
          })].concat(savedModels.models) });
          fixture.host = Object.assign({}, fixture.host, { memoryCeilingBytes: 64 * 1024 ** 3 });
          await sleep(1500);
          fixture.lastInstanceBody = null;
          $('#model-launch').click();
          ok('Topology refuses a streamed launch when the selected drafter file cannot be measured',
            $('#model-launch').disabled && /Couldn't read the drafter file size needed for SSD streaming/.test($('#topo-plan').textContent)
            && fixture.lastInstanceBody === null, $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 180));
        }
        {
          const savedPeersSplit = fixture.peers;
          const selfPeer = (fixture.peers.peers || []).find((p) => p.self);
          const peerB = {
            name: 'Mac B', nodeId: 'bbbbbbbbbbbbbbbb', host: 'mac-b.local', port: 47291,
            model: null, seenSecondsAgo: 1, self: false, offline: false,
            probe: { answered: true, cors: true, pull: null,
                     supervisor: {
                       role: 'supervisor',
                       slicedHere: ['glm-split-pipe-stream', 'glm-split-fits-tp'],
                       host: { memoryAvailableBytes: 96 * 1024 ** 3, memoryPhysicalBytes: 128 * 1024 ** 3,
                               memoryCeilingBytes: 90 * 1024 ** 3, gpuBudgetBytes: 100 * 1024 ** 3,
                               modelsDiskFreeBytes: 20 * 1024 ** 3 } } },
          };
          fixture.host = { memoryAvailableBytes: 96 * 1024 ** 3, memoryPhysicalBytes: 128 * 1024 ** 3,
            memoryCeilingBytes: 90 * 1024 ** 3, gpuBudgetBytes: 100 * 1024 ** 3,
            modelsDiskFreeBytes: 120 * 1024 ** 3 };
          fixture.peers = { thisNode: selfPeer && selfPeer.nodeId,
            peers: selfPeer ? [selfPeer, peerB] : [peerB],
            links: selfPeer ? [{ a: selfPeer.nodeId, b: peerB.nodeId, answered: true }] : [] };
          fixture.models = Object.assign({}, savedModels, { models: [{
            id: 'glm-split-pipe-stream', model: '/models/GLM-Split-Big.gguf', ctx: 16384,
            running: false, onDisk: false, sliced: true, holders: [], ssdStreaming: false,
            streamsOffered: true, pipelineStreamsOffered: true,
            gguf: { readable: true, arch: 'glm5-next', blockCount: 40, contextLength: 131072,
                    fileBytes: 300 * 1024 ** 3, residentBytes: 300 * 1024 ** 3,
                    expertBytes: 270 * 1024 ** 3, expertCount: 256,
                    expertSlotBytes: Array(40).fill(Math.floor((270 * 1024 ** 3) / (40 * 256))),
                    diskOnlyBytes: 0, ds4Family: true },
          }].concat(savedModels.models) });
          await sleep(1400);
          if ($('#model-picker').hidden) $('#model-picker-toggle').click();
          await sleep(300);
          const spRow = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'glm-split-pipe-stream');
          if (spRow) spRow.click();
          await sleep(400);
          await leadHere();
          setPlacement('pipeline');
          await sleep(600);
          ok('a split-only model exceeding RAM in Pipeline shows the SSD streaming toggle on Topology',
            /Turn on SSD streaming to run it from disk\./.test($('#topo-plan').textContent)
            && !!$('#topo-plan .plan-switch input')
            && $('#topo-plan .plan-switch input').checked === false,
            $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 220));
          const pipeStreamCtrl = $('#plan-stream') || ($('#topo-plan .plan-switch') && $('#topo-plan .plan-switch').closest('.plan-control'));
          const pipeStreamTip = pipeStreamCtrl ? (pipeStreamCtrl.title || '') : '';
          ok('multi-Mac Pipeline SSD streaming tooltip does not say bigger than this machine and avoids internal jargon',
            !!pipeStreamTip && !/bigger than this machine/i.test(pipeStreamTip)
            && !/\b(slice|rank|coordinator|world)\b/i.test(pipeStreamTip),
            JSON.stringify(pipeStreamTip));
          if ($('#topo-plan .plan-switch input')) $('#topo-plan .plan-switch input').click();
          await sleep(600);
          ok('turning SSD streaming on in Pipeline for a split-only model clears the memory warning, avoids Single suggestion, and allows Launch',
            $('#model-launch').disabled === false
            && /SSD streaming\s*On/.test($('#topo-plan').textContent)
            && !/Single avoids network hops/.test($('#topo-plan').textContent)
            && /split across Macs/.test($('#model-picker-sub').textContent),
            'disabled=' + $('#model-launch').disabled + ' sub=' + JSON.stringify($('#model-picker-sub').textContent)
            + ' text=' + $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 220));
          setPlacement('tensor');
          await sleep(600);
          ok('switching that split-only model to Tensor clears the Pipeline streaming override, refuses on memory, and hides the toggle',
            $('#model-launch').disabled === true
            && !$('#topo-plan .plan-switch input')
            && !/Streaming from disk needs/.test($('#topo-plan').textContent),
            'disabled=' + $('#model-launch').disabled + ' text=' + $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 220));
          fixture.models = Object.assign({}, savedModels, { models: [Object.assign(streamingModel(false), {
            id: 'v41-switch-clear', onDisk: true, holders: [{ nodeId: peerB.nodeId, name: peerB.name }],
          })].concat(savedModels.models) });
          await sleep(1400);
          if ($('#model-picker').hidden) $('#model-picker-toggle').click();
          await sleep(300);
          const v41Row = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'v41-switch-clear');
          if (v41Row) v41Row.click();
          await sleep(400);
          await leadHere();
          setPlacement('single');
          await sleep(500);
          if ($('#topo-plan .plan-switch input')) $('#topo-plan .plan-switch input').click();
          await sleep(500);
          const singleStreamOn = /SSD streaming\s*On/.test($('#topo-plan').textContent);
          setPlacement('pipeline');
          await sleep(600);
          ok('switching from streamed Single to Pipeline on DeepSeek V4.1 clears the per-launch override and avoids trapping Launch',
            singleStreamOn
            && $('#model-launch').disabled === false
            && !/does not support SSD streaming/.test($('#topo-plan').textContent),
            'singleOn=' + singleStreamOn + ' disabled=' + $('#model-launch').disabled
            + ' text=' + $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 220));

          {
            const peerC = {
              name: 'Mac C', nodeId: 'cccccccccccccccc', host: 'mac-c.local', port: 47291,
              model: null, seenSecondsAgo: 1, self: false, offline: false,
              probe: { answered: true, cors: true, pull: null,
                       supervisor: {
                         role: 'supervisor',
                         slicedHere: ['glm-split-3mac'],
                         host: { memoryAvailableBytes: 96 * 1024 ** 3, memoryPhysicalBytes: 128 * 1024 ** 3,
                                 memoryCeilingBytes: 90 * 1024 ** 3, gpuBudgetBytes: 100 * 1024 ** 3,
                                 modelsDiskFreeBytes: 200 * 1024 ** 3 } } },
            };
            const peerB3 = Object.assign({}, peerB, {
              probe: Object.assign({}, peerB.probe, {
                supervisor: Object.assign({}, peerB.probe.supervisor, {
                  slicedHere: ['glm-split-3mac'],
                  host: Object.assign({}, peerB.probe.supervisor.host, { modelsDiskFreeBytes: 200 * 1024 ** 3 }),
                }),
              }),
            });
            fixture.host = Object.assign({}, fixture.host, { modelsDiskFreeBytes: 200 * 1024 ** 3 });
            fixture.peers = {
              thisNode: selfPeer && selfPeer.nodeId,
              peers: selfPeer ? [selfPeer, peerB3, peerC] : [peerB3, peerC],
              links: selfPeer ? [
                { a: selfPeer.nodeId, b: peerB3.nodeId, answered: true },
                { a: selfPeer.nodeId, b: peerC.nodeId, answered: true },
                { a: peerB3.nodeId, b: peerC.nodeId, answered: true },
              ] : [],
            };
            fixture.models = Object.assign({}, savedModels, { models: [{
              id: 'glm-split-3mac', model: '/models/GLM-Split-3Mac.gguf', ctx: 16384,
              running: false, onDisk: false, sliced: false, holders: [],
              slicedHolders: [
                { nodeId: peerB3.nodeId, name: peerB3.name, bytes: 150 * 1024 ** 3, layers: '0:19' },
                { nodeId: peerC.nodeId, name: peerC.name, bytes: 150 * 1024 ** 3, layers: '20:39,output' },
              ],
              ssdStreaming: false, streamsOffered: true, pipelineStreamsOffered: true,
              gguf: { readable: true, arch: 'glm5-next', blockCount: 40, contextLength: 131072,
                      fileBytes: 300 * 1024 ** 3, residentBytes: 300 * 1024 ** 3,
                      expertBytes: 270 * 1024 ** 3, expertCount: 256,
                      expertSlotBytes: Array(40).fill(Math.floor((270 * 1024 ** 3) / (40 * 256))),
                      diskOnlyBytes: 0, ds4Family: true },
            }].concat(savedModels.models) });
            await sleep(1400);
            if ($('#model-picker').hidden) $('#model-picker-toggle').click();
            await sleep(300);
            const row3 = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'glm-split-3mac');
            const row3Text = row3 ? row3.textContent.replace(/\s+/g, ' ') : '';
            const row3Missing = !row3 || row3.classList.contains('is-unrunnable') || /not on any machine/i.test(row3Text);
            if (row3) row3.click();
            await sleep(500);
            setPlacement('pipeline');
            await sleep(600);
            if ($('#topo-plan .plan-switch input') && !$('#topo-plan .plan-switch input').checked) {
              $('#topo-plan .plan-switch input').click();
              await sleep(600);
            }
            ok('3rd Mac without local slice sees split-only model as split across Macs and can launch in Pipeline SSD streaming',
              !!row3 && !row3Missing && /split across Macs/.test(row3Text)
              && /split across Macs/.test($('#model-picker-sub').textContent)
              && $('#model-launch').disabled === false,
              'row3=' + JSON.stringify(row3Text) + ' sub=' + JSON.stringify($('#model-picker-sub').textContent)
              + ' disabled=' + $('#model-launch').disabled);

            fixture.peers = { thisNode: selfPeer && selfPeer.nodeId,
              peers: selfPeer ? [selfPeer, peerB] : [peerB],
              links: selfPeer ? [{ a: selfPeer.nodeId, b: peerB.nodeId, answered: true }] : [] };
            fixture.models = Object.assign({}, savedModels, { models: [{
              id: 'glm-split-auto', model: '/models/GLM-Split-Auto.gguf', ctx: 16384,
              running: false, onDisk: false, sliced: true, holders: [],
              slicedHolders: [{ nodeId: peerB.nodeId, name: peerB.name, bytes: 190 * 1024 ** 3, layers: 'token,0:24' }],
              sliceBytes: 205 * 1024 ** 3, sliceLayers: '25:39,output',
              ssdStreaming: false, streamsOffered: true, pipelineStreamsOffered: true,
              gguf: { readable: true, arch: 'glm5-next', blockCount: 40, contextLength: 131072,
                      fileBytes: 300 * 1024 ** 3, residentBytes: 300 * 1024 ** 3,
                      expertBytes: 270 * 1024 ** 3, expertCount: 256,
                      expertSlotBytes: Array(40).fill(Math.floor((270 * 1024 ** 3) / (40 * 256))),
                      diskOnlyBytes: 0, ds4Family: true },
            }].concat(savedModels.models) });
            await sleep(1400);
            if ($('#model-picker').hidden) $('#model-picker-toggle').click();
            await sleep(300);
            const autoSpRow = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'glm-split-auto');
            if (autoSpRow) autoSpRow.click();
            await sleep(400);
            setPlacement('single');
            await sleep(400);
            $('#strategy-toggle').click();
            await sleep(100);
            $('#strategy-auto').click();
            await sleep(800);
            ok('clicking Auto on a split-only huge model picks Pipeline instead of dead-ending on Single and exposes the SSD streaming switch',
              $('#strategy-label').textContent === 'Auto'
              && !!$('#topo-plan .plan-switch input')
              && /Pipeline/.test($('#strategy-toggle').title || ''),
              'label=' + JSON.stringify($('#strategy-label').textContent)
              + ' title=' + JSON.stringify($('#strategy-toggle').title)
              + ' hasSwitch=' + !!$('#topo-plan .plan-switch input'));

            fixture.models = Object.assign({}, savedModels, { models: [Object.assign(streamingModel(false), {
              id: 'v41-stale-tests', onDisk: true, holders: [{ nodeId: peerB.nodeId, name: peerB.name }],
            }), {
              id: 'v41-pipe-blend', blend: 'v41-stale-tests', mode: 'pipeline',
              machines: [{ name: 'this machine' }, { name: peerB.name }],
            }].concat(savedModels.models) });
            await sleep(1400);
            if ($('#model-picker').hidden) $('#model-picker-toggle').click();
            await sleep(300);
            const v41StaleRow = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'v41-stale-tests');
            if (v41StaleRow) v41StaleRow.click();
            await sleep(400);
            await leadHere();
            setPlacement('single');
            await sleep(500);
            if ($('#topo-plan .plan-switch input')) $('#topo-plan .plan-switch input').click();
            await sleep(500);
            const autoPlanBodies = [];
            fixture.observePlanReply = (body) => {
              if (body && body.auto) autoPlanBodies.push(body);
            };
            $('#strategy-toggle').click();
            await sleep(100);
            $('#strategy-auto').click();
            await sleep(800);
            delete fixture.observePlanReply;
            ok('clicking Auto clears stale ui.streamRun before calling preselectStrategy',
              autoPlanBodies.length > 0 && autoPlanBodies[autoPlanBodies.length - 1].streamRun === null
              && $('#model-launch').disabled === false,
              'autoBodies=' + JSON.stringify(autoPlanBodies.map((x) => x.streamRun))
              + ' disabled=' + $('#model-launch').disabled);

            setPlacement('pipeline');
            await sleep(500);
            const peerRing = win.document.querySelector('#topo-graph .topo-node[data-node="' + peerB.nodeId + '"]');
            if (peerRing) peerRing.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(500);
            if ($('#topo-plan .plan-switch input') && !$('#topo-plan .plan-switch input').checked) {
              $('#topo-plan .plan-switch input').click();
              await sleep(500);
            }
            const soloV41Streamed = /SSD streaming\s*On/.test($('#topo-plan').textContent);
            const peerRing2 = win.document.querySelector('#topo-graph .topo-node[data-node="' + peerB.nodeId + '"]');
            if (peerRing2) peerRing2.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(700);
            ok('toggling a 2nd Mac back into DeepSeek V4.1 Pipeline clears ui.streamRun and avoids trapping Launch',
              soloV41Streamed
              && $('#model-launch').disabled === false
              && !/does not support SSD streaming/.test($('#topo-plan').textContent),
              'soloOn=' + soloV41Streamed + ' disabled=' + $('#model-launch').disabled
              + ' text=' + $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 220));

            const peerRing3 = win.document.querySelector('#topo-graph .topo-node[data-node="' + peerB.nodeId + '"]');
            if (peerRing3) peerRing3.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(500);
            if ($('#topo-plan .plan-switch input') && !$('#topo-plan .plan-switch input').checked) {
              $('#topo-plan .plan-switch input').click();
              await sleep(500);
            }
            const beforeBlendStreamed = /SSD streaming\s*On/.test($('#topo-plan').textContent);
            if ($('#model-picker').hidden) $('#model-picker-toggle').click();
            await sleep(300);
            const blendRow = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'v41-pipe-blend');
            if (blendRow) blendRow.click();
            await sleep(700);
            ok('selecting a 2-Mac DeepSeek V4.1 Pipeline blend clears stale ui.streamRun and keeps Launch usable',
              beforeBlendStreamed
              && $('#model-launch').disabled === false
              && !/does not support SSD streaming/.test($('#topo-plan').textContent),
              'before=' + beforeBlendStreamed + ' disabled=' + $('#model-launch').disabled
              + ' text=' + $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 220));
          }
          fixture.peers = savedPeersSplit;
          await sleep(500);
        }
        {
          fixture.host = { memoryAvailableBytes: 68719476736, memoryPhysicalBytes: 68719476736,
                           gpuBudgetBytes: 68719476736 };
          fixture.instance = Object.assign({}, fixture.instance,
            { state: 'off', modelId: null, port: 0, processId: null, log: '' });
          const batchModel = { id: 'v4-batched', model: '/models/v4-batched.gguf', ctx: 131072, running: false,
            gguf: { readable: true, arch: 'deepseek4', blockCount: 40, contextLength: 131072,
                    fileBytes: 42949672960, residentBytes: 42949672960, diskOnlyBytes: 0, ds4Family: true } };
          fixture.models = Object.assign({}, savedModels, { models: [batchModel].concat(savedModels.models) });
          await sleep(1300);
          if ($('#model-picker').hidden) $('#model-picker-toggle').click();
          await sleep(300);
          const batchRow = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'v4-batched');
          if (batchRow) { batchRow.click(); await sleep(500); }
          await leadHere();
          setPlacement('single');
          await sleep(400);
          fixture.batchedSession = 5;
          await sleep(1300);
          let planned = {};
          try { planned = JSON.parse(fixture.lastPlan || '{}'); } catch (e) { }
          const sessions = (planned.plan || {}).sessions || {};
          ok('and five batched sessions refuse nothing: the plan makes as many as fit and says how many',
            $('#model-launch').disabled === false && !/Single needs/.test($('#topo-plan').textContent)
              && sessions.asked === 5 && sessions.fit === 3 && (planned.body || {}).sessionsFit === 3,
            JSON.stringify({ sessions, sessionsFit: (planned.body || {}).sessionsFit }) + ' | '
              + $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 160));
          fixture.batchedSession = 0;
          await sleep(1300);
          {
            const planOf = () => { try { return JSON.parse(fixture.lastPlan || '{}'); } catch (e) { return {}; } };
            const before = ((planOf().plan || {}).per || [])[0] || {};
            const savedScan = fixture.scan;
            fixture.scan = Object.assign({}, savedScan, { files: (savedScan.files || []).concat([
              { file: 'v4-batched-vision.gguf', bytes: 1073741824, modifiedAt: 0, registeredId: null },
              { file: 'v4-batched-dspark.gguf', bytes: 2147483648, modifiedAt: 0, registeredId: null }]) });
            fixture.models = Object.assign({}, savedModels, { models: [Object.assign({}, batchModel, {
              vision: '/models/v4-batched-vision.gguf', mtpModel: '/models/v4-batched-dspark.gguf', dspark: true })]
              .concat(savedModels.models) });
            await sleep(1300);
            const after = ((planOf().plan || {}).per || [])[0] || {};
            ok('and the files the launch maps beside it count as the engine counts them: the encoder, its image cache and the drafter',
              Math.round((after.cost - before.cost) / 1048576) === 1024 + 512 + 2048,
              JSON.stringify({ before: before.cost, after: after.cost }));
            fixture.scan = savedScan;
          }
        }
        fixture.models = savedModels;
        fixture.host = savedHost;
        fixture.instance = savedInstance;
        await sleep(1300);
      }
      }
    }
  }

  console.log('\n== the logs ==');
  {
    $('#tab-logs').click();
    await sleep(900);
    const text = () => $('#logs-text').textContent;
    if (LEGACY || PLAIN) {
      $('#tab-models').click();
      await sleep(300);
      return;
    }
    const opensOnAll = /all runs/.test($('#logs-note').textContent);
    if (!LIVE && !opensOnAll) {
    }
    $('#logs-scope').value = opensOnAll ? 'current' : 'all';
    $('#logs-scope').dispatchEvent(new win.Event('change', { bubbles: true }));
    await sleep(900);
    if (!LIVE && !opensOnAll) {
      ok('all runs shows an earlier failure',
        /metal backend unavailable/.test(text()), text().slice(0, 160));
    }
    $('#logs-scope').value = opensOnAll ? 'all' : 'current';
    $('#logs-scope').dispatchEvent(new win.Event('change', { bubbles: true }));
    await sleep(400);

    const nodeSel = $('#logs-node');
    const peer = Array.from(nodeSel.options).find((o) => /^peer:/.test(o.value));
    ok(peer ? 'the node list offers the other machines' : 'with no other machine the list is this one',
      peer ? true : nodeSel.options.length === 1,
      Array.from(nodeSel.options).map((o) => o.value).join(','));
    if (peer) {
      nodeSel.value = peer.value;
      nodeSel.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }));
      for (let i = 0; i < 20 && $('#logs-text .view-wait'); i++) await sleep(150);
      const where = text() + ' ' + $('#logs-note').textContent;
      nodeSel.value = 'self';
      nodeSel.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }));
      await sleep(300);
    }
  }

  console.log('\n== the page notices a new build ==');
  {
    const reloads = () => errors.filter(
      (e) => /Not implemented: navigation/.test(e)).length;
    const before = reloads();
    await doc.defaultView.__ds4checkConsoleVersion();
    if (!LIVE) {
      const previous = fixture.consoleVersion;
      fixture.consoleVersion = 'a-build-from-tomorrow';
      await doc.defaultView.__ds4checkConsoleVersion();
      ok('a build the page is not running reloads it', reloads() === before + 1,
        String(reloads()));
      fixture.consoleVersion = previous;
      liveDoc();
    }
    if (!LIVE) {
      fixture.pull = { app: true, staged: true };
      await sleep(2600);
      const shown = fixture.down;
      fixture.down = true;
      await sleep(2600);
      const text = $('#banner').textContent.replace(/\s+/g, ' ').trim();
      ok('a restart for an install puts the banner up',
        $('#banner').hidden === false,
        'banner=' + JSON.stringify(text.slice(0, 90)));
      fixture.down = shown;
      await sleep(2600);
      fixture.pull = null;
    }
    for (let i = errors.length - 1; i >= 0; i--) {
      if (/Not implemented: navigation/.test(errors[i])) errors.splice(i, 1);
    }
  }

  console.log('\n== chat says which failure it was ==');
  {
    fixture.instance = Object.assign({}, fixture.instance,
      { state: 'ready', modelId: 'deepseek-v4-flash', port: 58847,
        processId: 41207, uptimeSeconds: 61.0 });
    $('#tab-chat').click();
    await sleep(1400);
  {
    const css = fs.readFileSync(path.join(DIR, '../console', 'styles.css'), 'utf8');
    ok('an answer has no coloured bar down its side',
      !/\.msg\[data-role="assistant"\][^}]*border-left/.test(css),
      (css.match(/\.msg\[data-role="assistant"\][^}]*/) || [''])[0].slice(0, 90));
    if (!$('#chat-context-block').hidden) {
    }
  }
  {
    const n = $$('#chat-log .msg').length;
    const want = n === 0 ? '' : n + (n === 1 ? ' message' : ' messages');
  }
    const lastReply = () => {
      const msgs = $$('#chat-log .msg');
      return msgs.length ? msgs[msgs.length - 1].textContent.replace(/\s+/g, ' ') : '';
    };
    const ask = async () => {
      $('#chat-input').value = 'hi';
      $('#chat-form').dispatchEvent(
        new doc.defaultView.Event('submit', { bubbles: true, cancelable: true }));
      await sleep(700);
    };


    if (!LIVE && !NOMODEL) {
      const input = $('#chat-input');
      const savedInstance = fixture.instance;
      const open = !input.disabled;
      input.focus();
      input.value = 'half a question';
      fixture.instance = Object.assign({}, fixture.instance, { state: 'off', modelId: null });
      await sleep(2600);
      const held = { disabled: input.disabled, focused: doc.activeElement === input, value: input.value };
      fixture.instance = savedInstance;
      input.value = '';
      input.blur();
      await sleep(2600);
      ok('a poll that finds no model leaves the message box to whoever is typing in it, with their words',
        open && !held.disabled && held.focused && held.value === 'half a question', JSON.stringify(Object.assign({ open }, held)));
    }
    if (!LIVE && !NOMODEL) {
      const chatRow = fixture.models.models.find((m) => m.id === 'deepseek-v4-flash');
      const savedRec = chatRow && chatRow.gguf ? chatRow.gguf.recommended : undefined;
      if (chatRow && chatRow.gguf) {
        chatRow.gguf.recommended = { temperature: 1.0, top_p: 0.95, top_k: 20 };
      }
      await sleep(1700);
      fixture.engine = { temperature: '0.7', top_p: '0.8', top_k: '' };
      fixture.chatMode = 'ok';
      fixture.lastChatBody = null;
      await ask();
      const asked = fixture.lastChatBody || {};
      ok('chat sampling applies model > machine Engine settings > family recommended default',
        asked.temperature === 0 && asked.top_p === 0.8 && asked.top_k === 20 && asked.min_p === 0.1,
        JSON.stringify({ temperature: asked.temperature, top_p: asked.top_p, top_k: asked.top_k, min_p: asked.min_p }));
      if (chatRow && chatRow.gguf) {
        if (savedRec === undefined) delete chatRow.gguf.recommended;
        else chatRow.gguf.recommended = savedRec;
      }
      fixture.engine = null;
    }
    if (LIVE) {
      await ask();
      const t = lastReply();
      ok('a refusal quotes the status, not the network',
        /\b\d\d\d\b|closed before|nothing back|no model (is )?loaded|Rejected/i.test(t)
          && !/network|unreachable|is down/i.test(t),
        t.slice(0, 160));
    } else if (NOMODEL) {
      await ask();

      $('#tab-metrics').click();
      await sleep(700);
      ok("with nothing loaded the metrics view invites instead of reporting it (+3 more)",
        ($('#metrics-empty').hidden === false
        && $('#metrics-status').hidden === true)
        && ($('#metrics-actions').hidden === true
        && $('#metrics-gpu-panel').hidden === true
        && $('#metrics-chart-panel').hidden === true)
        && ($('#metrics-empty').closest('.panel') === $('#metrics-summary')
        && $('#metrics-empty').classList.contains('dot-field')
        && !!$('#metrics-empty > .empty-state h3'))
        && ($('#metrics-summary').classList.contains('is-empty')
        && $('#metrics-body').hidden === true
        && $('#metrics-summary').firstElementChild === $('#metrics-head')),
        ('empty hidden=' + $('#metrics-empty').hidden
          + ' status hidden=' + $('#metrics-status').hidden
          + ' | ' + ($('#metrics-empty').textContent || '').replace(/\s+/g, ' ').slice(0, 70)) + " | " + ('actions=' + $('#metrics-actions').hidden
          + ' chart=' + $('#metrics-chart-panel').hidden) + " | " + (($('#metrics-empty') || { className: 'no metrics-empty' }).className
          + ' in ' + (($('#metrics-empty').closest('.panel') || {}).id || 'no panel')) + " | " + ('is-empty=' + $('#metrics-summary').classList.contains('is-empty')
          + ' bodyHidden=' + $('#metrics-body').hidden
          + ' first=' + $('#metrics-summary').firstElementChild.id));

      $('#tab-requests').click();
      await sleep(700);
      ok("with no requests the view invites instead of drawing an empty table; and the export is offered only when there is something to write",
        ($('#req-table').hidden === true
        && $('#req-empty').hidden === false
        && $('#req-empty').classList.contains('dot-field')
        && $('#req-footer').hidden === true)
        && ($('#req-export').disabled === true),
        ('table=' + $('#req-table').hidden + ' empty=' + $('#req-empty').hidden
          + ' class=' + $('#req-empty').className
          + ' | ' + ($('#req-empty').textContent || '').replace(/\s+/g, ' ').slice(0, 80)) + " | " + ('disabled=' + $('#req-export').disabled));
      $('#tab-chat').click();
      await sleep(400);
    } else {
    fixture.chatMode = 'ok';
    await ask();
    ok('a working request is answered', /hi/.test(lastReply()), lastReply().slice(0, 80));

    fixture.chatMode = 'markdown';
    await ask();
    {
      const body = $('#chat-log .msg:last-child .msg-body');
      const code = body && body.querySelector('.md-pre pre code');
      const mathBlock = body && body.querySelector('.md-math-block');
      const mathInline = body ? Array.from(body.querySelectorAll('.md-math')) : [];
      ok('a reply is drawn as markdown: its code a block with a copy press, its list a list, math formatted, and markup in it shown as text',
        !!code && code.textContent === 'ls -la' && !!body.querySelector('.md-pre-copy')
        && !!mathBlock && /P = NP \u27fa SAT \u2208 P/.test(mathBlock.textContent)
        && !/\\\[|\\iff|\\in/.test(body.textContent)
        && mathInline.length === 3 && !!body.querySelector('.md-math sup') && !!body.querySelector('.md-frac')
        && /costs \$5 to \$10\./.test(body.textContent) && /E = mc2 holds\./.test(body.textContent)
        && body.querySelectorAll('ul > li').length === 2 && !!body.querySelector('strong')
        && !body.querySelector('img') && /<img src=x/.test(body.textContent),
        body ? body.innerHTML.slice(0, 320) : 'no reply');
    }

    fixture.chatMode = 'thinking';
    await ask();
    const thought = $('#chat-log').textContent;

    fixture.chatMode = 'thinking';
    fixture.chatHoldAfter = 1;
    $('#chat-input').value = 'hi';
    $('#chat-form').dispatchEvent(
      new doc.defaultView.Event('submit', { bubbles: true, cancelable: true }));
    let held = null;
    for (let i = 0; i < 60 && !held; i++) {
      await sleep(25);
      const box = $('#chat-log .msg:last-child');
      const details = box ? box.querySelector('details.msg-reasoning') : null;
      if (details && /Check the bounds first\./.test(details.textContent)) {
        details.open = false;
        held = { box, details };
      }
    }
    if (held) {
      const think = held.box.querySelector('.msg-reasoning-body');
      if (think) {
        Object.defineProperty(think, 'scrollHeight', { configurable: true, get: () => 1000 });
        Object.defineProperty(think, 'clientHeight', { configurable: true, get: () => 320 });
        think.scrollTop = 680;
        held.think = think;
      }
    }
    if (fixture.chatRelease) fixture.chatRelease();
    await sleep(250);
    const afterDelta = $('#chat-log .msg:last-child');
    const afterDetails = afterDelta.querySelector('details.msg-reasoning');
    ok("a delta is written into the message that is on screen (+2 more)",
      (!!held && afterDelta === held.box && !!afterDetails
      && /Then count\./.test(afterDetails.textContent)
      && !$('#chat-log .msg:last-child .msg-body').textContent)
      && (!!afterDetails && afterDetails.open === false)
      && (!!(held && held.think) && held.think.scrollTop === held.think.scrollHeight),
      ('same node=' + (afterDelta === held.box)
        + ' messages=' + $$('#chat-log .msg').length
        + ' thought=' + (afterDetails ? afterDetails.textContent : 'none')) + " | " + ('open=' + (afterDetails ? afterDetails.open : 'none')) + " | " + ('scrollTop=' + (held && held.think ? held.think.scrollTop : 'none')
        + ' scrollHeight=' + (held && held.think ? held.think.scrollHeight : 'none')));
    if (held && held.think) held.think.scrollTop = 0;
    if (fixture.chatRelease) fixture.chatRelease();
    await sleep(250);
    ok('and a reader who scrolled up in it is not dragged back down',
      !!(held && held.think) && held.think.scrollTop === 0
      && /Then answer\./.test(held.think.textContent),
      'scrollTop=' + (held && held.think ? held.think.scrollTop : 'none')
        + ' text=' + (held && held.think ? held.think.textContent : 'none'));
    const chatLog = $('#chat-log');
    const origLogSH = Object.getOwnPropertyDescriptor(chatLog, 'scrollHeight');
    const origLogCH = Object.getOwnPropertyDescriptor(chatLog, 'clientHeight');
    Object.defineProperty(chatLog, 'scrollHeight', {
      configurable: true,
      get: () => {
        const b = $('#chat-log .msg:last-child .msg-body');
        return b && b.textContent ? 1400 : 1000;
      },
    });
    Object.defineProperty(chatLog, 'clientHeight', { configurable: true, get: () => 500 });
    chatLog.scrollTop = 500;
    chatLog.dispatchEvent(new doc.defaultView.Event('scroll'));
    fixture.chatHoldAfter = null;
    if (fixture.chatRelease) fixture.chatRelease();
    await sleep(400);
    const clampedTop = chatLog.scrollTop;
    if (origLogSH) Object.defineProperty(chatLog, 'scrollHeight', origLogSH);
    else delete chatLog.scrollHeight;
    if (origLogCH) Object.defineProperty(chatLog, 'clientHeight', origLogCH);
    else delete chatLog.clientHeight;
    ok('chat stays clamped to the bottom when moving from thinking to generating even after a user scroll',
      clampedTop === 1400,
      'scrollTop=' + clampedTop);

    fixture.chatMode = 'empty';
    await ask();

    fixture.chatMode = 'repeat';
    await ask();
    ok("a reply the engine cut short ends saying why (+2 more)",
      (/repetitive generation detected after 832 tokens/.test(lastReply()))
      && (/repetitive generation detected/.test(lastReply())
      && !/network|unreachable|is down/i.test(lastReply()))
      && (!!$('#chat-log .msg:last-child .msg-body.err')
      && /The user is deeply entrenched\./.test(lastReply())),
      (lastReply().slice(-160)) + " | " + (lastReply().slice(-160)) + " | " + (($('#chat-log .msg:last-child .msg-body') || {}).className));
    fixture.chatMode = 'ok';

    fixture.chatMode = 'refuse';
    await ask();
    ok('a refusal quotes the status', /\b503\b/.test(lastReply()),
      lastReply().slice(0, 140));

    fixture.instance = Object.assign({}, fixture.instance,
      { state: 'ready', modelId: 'qwen38-mixed', port: 8000,
        log: 'ds4: loading weights\nds4: out of memory' });
    fixture.chatMode = 'drop';
    await sleep(900);
    await ask();
    const dropped = lastReply();
    ok('the failure carries the model\'s own last line',
      /ds4: out of memory/.test(dropped), dropped.slice(0, 200));
    fixture.chatMode = 'die';
    await ask();
    ok('an answer the model died in says it stopped partway, not that it is still running',
      /stopped partway through its answer \(state: failed\)/.test(lastReply()),
      lastReply().slice(0, 200));
    fixture.instance = Object.assign({}, fixture.instance,
      { state: 'off', modelId: null, port: 0, log: '' });

    fixture.chatMode = 'ok';

    {
      const savedPeers = fixture.peers;
      const savedInstance = fixture.instance;
      const remote = (nodeId, name, inst) => ({
        name, nodeId, host: name.toLowerCase() + '.local', port: 8000, model: null,
        seenSecondsAgo: 1, self: false, offline: false,
        probe: { answered: true, cors: true, supervisor: {
          role: 'supervisor', loaded: true, nodeId,
          node: { nodeId, friendlyName: name },
          build: { git: 'ds4-supervisor-peer', epoch: 1000, time: 'now' },
          metrics: {}, host: {}, instance: inst,
        } },
      });
      const here = fixture.peers.peers.find((p) => p.self);
      const serving = remote('peer0001', 'MacBook Pro', { state: 'ready', modelId: 'glm',
        port: 1, role: 'coordinator', loading: {} });
      const idle = remote('peer0002', 'Mac mini', { state: 'off', modelId: null,
        port: 0, loading: {} });
      const point = async (nodeId) => {
        $('#tab-topology').click();
        await sleep(500);
        const ring = $('#topo-graph .topo-node[data-node="' + nodeId + '"]');
        if (ring) pressToLead(win, ring);
        $('#tab-chat').click();
        await sleep(400);
        return !!ring;
      };
      fixture.instance = Object.assign({}, fixture.instance,
        { state: 'off', modelId: null, port: 0, processId: null });
      fixture.peers = { peers: [here, serving, idle] };
      await sleep(1100);
      const drew = await point('peer0001');
      ok('the topology can point this console at another machine', drew,
        'no ring for the serving machine');
      {
        const machBtn = $('#mach-btn');
        machBtn.click();
        const servingRow = $$('#mach-others .mach-row')
          .find((r) => r.dataset.serving === 'true');
        ok('a serving machine\u2019s chip dot is marked serving',
          !!servingRow && servingRow.dataset.serving === 'true',
          $$('#mach-others .mach-row').map((r) => (r.textContent || '')
            + '=' + (r.dataset.serving || 'none')).join(' | '));
        win.document.dispatchEvent(new win.Event('click', { bubbles: true }));
      }
      fixture.chatMode = 'ok';
      fixture.lastChatPath = null;
      await ask();
      {
        fixture.instance = Object.assign({}, fixture.instance,
          { state: 'ready', modelId: 'flash', runId: 'run-here', port: 54575, processId: 4242,
            role: null, layers: null, tensorParallel: false });
        await sleep(1100);
        const choose = $('#chat-target');
        const offered = $('#chat-target-wrap').hidden ? [] : $$('#chat-target option').map((o) => o.value);
        choose.value = 'peer0001';
        choose.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }));
        fixture.lastChatPath = null;
        await ask();
        const toPeer = fixture.lastChatPath;
        choose.value = here.nodeId;
        choose.dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }));
        fixture.lastChatPath = null;
        await ask();
        const toHere = fixture.lastChatPath;
        ok('with a model on this Mac and another on a second Mac, the conversation offers both and goes to the one picked',
          offered.length === 2 && /machine=peer0001/.test(String(toPeer))
            && toHere !== null && !/machine=/.test(String(toHere)),
          JSON.stringify({ offered, toPeer, toHere }));
        fixture.instance = Object.assign({}, fixture.instance,
          { state: 'off', modelId: null, runId: null, port: 0, processId: null });
        await sleep(1100);
      }
      fixture.peers = { peers: [here, idle] };
      await sleep(1100);
      await point('peer0002');
      await ask();
      ok('a machine with nothing loaded refuses, and names itself',
        /Mac mini/.test(lastReply()), lastReply().slice(0, 140));
      fixture.peers = { peers: [here, serving, idle] };
      fixture.instance = Object.assign({}, fixture.instance,
        { state: 'ready', modelId: 'glm', port: 54575, processId: 4242,
          role: 'worker', layers: '42:output', tensorParallel: false });
      await sleep(1100);
      await point(here.nodeId);
      fixture.chatMode = 'ok';
      fixture.lastChatPath = null;
      await ask();
      fixture.peers = savedPeers;
      fixture.instance = Object.assign({}, savedInstance,
        { state: 'ready', modelId: 'flash', port: 8000, log: '' });
      fixture.chatMode = 'ok';
      await sleep(1100);
      await point(here.nodeId);
    }

    const browserHeaderOmpHidden = $('#chat-omp').hidden;
    const ompMessages = [];
    win.webkit = { messageHandlers: { juceeTerminal: { postMessage: (message) => ompMessages.push(message) } } };
    fixture.chatWait = 900;
    $('#chat-input').value = 'hi';
    $('#chat-form').dispatchEvent(
      new doc.defaultView.Event('submit', { bubbles: true, cancelable: true }));
    await sleep(250);
    ok("a reply that has not started shows that it is coming; and no assistant box is drawn before there is a message",
      (!!$('#chat-log .typing'))
      && ($$('#chat-log .msg').every((m) => m.textContent.trim().length > 0)
        && !/streaming/.test($('#chat-log').textContent)),
      ($('#chat-log').textContent.slice(-60)) + " | " + ($('#chat-log').textContent.replace(/\s+/g, ' ').slice(-120)));
    await sleep(1500);
    fixture.chatWait = 0;

    const desktopHeaderOmpShown = !$('#chat-omp').hidden;
    $('#chat-omp').click();

    const chatKey = 'ds4-chat-' + win.location.origin;
    ok('the transcript is kept between visits',
      !!win.localStorage.getItem(chatKey), 'nothing was stored');
    $('#chat-clear').click();
    await sleep(250);
    ok("once messages exist on desktop, Open Project in omp moves to the Conversation header and hides again when cleared or outside the desktop app",
      browserHeaderOmpHidden === true && desktopHeaderOmpShown === true
        && ompMessages.includes('open') && $('#chat-omp').hidden === true
        && !!$('#chat-log .chat-empty .btn-omp'),
      JSON.stringify({ browserHeaderOmpHidden, desktopHeaderOmpShown, ompMessages,
        afterClearHidden: $('#chat-omp').hidden, emptyOmp: !!$('#chat-log .chat-empty .btn-omp') }));
    delete win.webkit;
    ok("clearing takes the kept transcript with it; and the screen is empty",
      (win.localStorage.getItem(chatKey) === null)
      && ($$('#chat-log .msg').length === 0),
      (String(win.localStorage.getItem(chatKey))) + " | " + (String($$('#chat-log .msg').length)));

    {
      const sendPrompt = async (text) => {
        $('#chat-input').value = text;
        $('#chat-form').dispatchEvent(
          new doc.defaultView.Event('submit', { bubbles: true, cancelable: true }));
        await until(() => $('#chat-stop').hidden === true && !$('#chat-send').disabled, 4000);
        await sleep(150);
      };
      const savedInst = fixture.instance;
      fixture.instance = Object.assign({}, fixture.instance,
        { state: 'ready', modelId: 'flash', port: 8000, log: '' });
      fixture.chatMode = 'ok';
      await sleep(1100);

      await sendPrompt('My name is Ada.');
      fixture.lastChatBody = null;
      await sendPrompt('What is my name?');
      const multiTurn = (fixture.lastChatBody && fixture.lastChatBody.messages) || [];
      ok('each message carries the conversation so far',
        multiTurn.length === 3
          && multiTurn[0].role === 'user' && multiTurn[0].content === 'My name is Ada.'
          && multiTurn[1].role === 'assistant' && multiTurn[1].content === 'hi'
          && multiTurn[2].role === 'user' && multiTurn[2].content === 'What is my name?'
          && multiTurn.every((m) => !('reasoning_content' in m)),
        JSON.stringify(multiTurn));

      fixture.chatMode = 'partial';
      fixture.chatHoldAfter = 2;
      $('#chat-input').value = 'Write a poem';
      $('#chat-form').dispatchEvent(
        new doc.defaultView.Event('submit', { bubbles: true, cancelable: true }));
      const gotPartial = await until(() => {
        const b = $('#chat-log .msg:last-child .msg-body');
        return b && /Part one\./.test(b.textContent) && !$('#chat-stop').hidden;
      }, 4000);
      $('#chat-stop').click();
      await until(() => $('#chat-stop').hidden === true, 4000);
      await sleep(150);
      fixture.chatHoldAfter = null;
      const partialKept = ($('#chat-log .msg:last-child .msg-body') || {}).textContent || '';
      const partialMeta = ($('#chat-log .msg:last-child .msg-meta') || {}).textContent || '';

      fixture.instance = Object.assign({}, fixture.instance,
        { state: 'off', modelId: null, port: 0, processId: null });
      await sleep(1100);
      fixture.instance = Object.assign({}, fixture.instance,
        { state: 'ready', modelId: 'qwen38-mixed', port: 8000, processId: 4242 });
      fixture.chatMode = 'ok';
      await sleep(1100);
      fixture.lastChatBody = null;
      await sendPrompt('Continue the poem');
      const afterPartialSwitch = fixture.lastChatBody || {};
      const partialMsgs = afterPartialSwitch.messages || [];
      ok('stopping mid-stream keeps the partial answer and sends the conversation across a model switch',
        gotPartial
          && /Part one\./.test(partialKept) && !/Stopped\./.test(partialKept) && partialMeta === 'stopped'
          && afterPartialSwitch.model === 'qwen38-mixed'
          && partialMsgs.some((m) => m.role === 'user' && m.content === 'My name is Ada.')
          && partialMsgs.some((m) => m.role === 'user' && m.content === 'Write a poem')
          && partialMsgs.some((m) => m.role === 'assistant' && m.content === 'Part one. ')
          && partialMsgs[partialMsgs.length - 1].content === 'Continue the poem'
          && partialMsgs.every((m) => !('reasoning_content' in m)),
        JSON.stringify({ gotPartial, partialKept, partialMeta, model: afterPartialSwitch.model, partialMsgs }));

      fixture.chatMode = 'partial';
      fixture.chatHoldAfter = 0;
      $('#chat-input').value = 'Explain quantum spin';
      $('#chat-form').dispatchEvent(
        new doc.defaultView.Event('submit', { bubbles: true, cancelable: true }));
      const waitingStop = await until(() => !$('#chat-stop').hidden && !$('#chat-stop').disabled, 4000);
      $('#chat-stop').click();
      await until(() => $('#chat-stop').hidden === true, 4000);
      await sleep(150);
      fixture.chatHoldAfter = null;
      const zeroStopBody = $('#chat-log .msg:last-child .msg-body');
      const zeroStopText = zeroStopBody ? zeroStopBody.textContent : '';
      const zeroStopErr = zeroStopBody ? zeroStopBody.classList.contains('err') : true;

      const strictTurns = (msgs) => msgs.length > 0
        && msgs.every((m, idx) => m.role === (idx % 2 === 0 ? 'user' : 'assistant'))
        && msgs[msgs.length - 1].role === 'user';

      fixture.instance = Object.assign({}, fixture.instance,
        { state: 'ready', modelId: 'glm', port: 8000, processId: 4243 });
      fixture.chatMode = 'ok';
      await sleep(1100);
      fixture.lastChatBody = null;
      await sendPrompt('Try again briefly');
      const afterZeroStop = (fixture.lastChatBody && fixture.lastChatBody.messages) || [];
      ok('stopping before any answer shows Stopped. without sending that placeholder to the next model',
        waitingStop && zeroStopText === 'Stopped.' && !zeroStopErr
          && strictTurns(afterZeroStop)
          && /Explain quantum spin/.test(String(afterZeroStop[afterZeroStop.length - 1].content))
          && /Try again briefly/.test(String(afterZeroStop[afterZeroStop.length - 1].content))
          && afterZeroStop.every((m) => m.content !== 'Stopped.'),
        JSON.stringify({ waitingStop, zeroStopText, zeroStopErr, afterZeroStop }));

      fixture.chatMode = 'whitespace';
      fixture.chatHoldAfter = 1;
      $('#chat-input').value = 'Whitespace stop prompt';
      $('#chat-form').dispatchEvent(
        new doc.defaultView.Event('submit', { bubbles: true, cancelable: true }));
      const gotWhitespace = await until(() => !$('#chat-log .typing') && !$('#chat-stop').hidden, 4000);
      $('#chat-stop').click();
      await until(() => $('#chat-stop').hidden === true, 4000);
      await sleep(150);
      fixture.chatHoldAfter = null;
      const wsStopBody = $('#chat-log .msg:last-child .msg-body');
      const wsStopText = wsStopBody ? wsStopBody.textContent : '';
      fixture.chatMode = 'ok';
      fixture.lastChatBody = null;
      await sendPrompt('After whitespace stop');
      const afterWsStop = (fixture.lastChatBody && fixture.lastChatBody.messages) || [];
      ok('stopping after only whitespace shows Stopped. and never sends a blank assistant turn',
        gotWhitespace && wsStopText === 'Stopped.'
          && strictTurns(afterWsStop)
          && afterWsStop.every((m) => String(m.content).trim().length > 0 && m.content !== 'Stopped.')
          && /Whitespace stop prompt/.test(String(afterWsStop[afterWsStop.length - 1].content))
          && /After whitespace stop/.test(String(afterWsStop[afterWsStop.length - 1].content)),
        JSON.stringify({ gotWhitespace, wsStopText, afterWsStop }));

      fixture.chatMode = 'repeat';
      fixture.chatHoldAfter = 3;
      $('#chat-input').value = 'Trigger SSE error then stop';
      $('#chat-form').dispatchEvent(
        new doc.defaultView.Event('submit', { bubbles: true, cancelable: true }));
      const gotSseErr = await until(() => {
        const b = $('#chat-log .msg:last-child .msg-body');
        return b && /The model stopped early:/.test(b.textContent) && !$('#chat-stop').hidden;
      }, 4000);
      $('#chat-stop').click();
      await until(() => $('#chat-stop').hidden === true, 4000);
      await sleep(150);
      fixture.chatHoldAfter = null;
      const sseStopBody = $('#chat-log .msg:last-child .msg-body');
      const sseStopErr = sseStopBody ? sseStopBody.classList.contains('err') : false;
      const sseStopText = sseStopBody ? sseStopBody.textContent : '';
      fixture.chatMode = 'ok';
      fixture.lastChatBody = null;
      await sendPrompt('After SSE error stop');
      const afterSseStop = (fixture.lastChatBody && fixture.lastChatBody.messages) || [];
      ok('stopping after an SSE error preserves the error state and omits it from later requests',
        gotSseErr && sseStopErr && /The model stopped early:/.test(sseStopText)
          && strictTurns(afterSseStop)
          && afterSseStop.every((m) => !/The model stopped early:|deeply entrenched/.test(String(m.content))),
        JSON.stringify({ gotSseErr, sseStopErr, sseStopText: sseStopText.slice(-80), afterSseStop }));

      fixture.chatMode = 'refuse';
      await sendPrompt('Will fail');
      fixture.chatMode = 'ok';
      fixture.lastChatBody = null;
      await sendPrompt('After failure');
      const afterFailure = (fixture.lastChatBody && fixture.lastChatBody.messages) || [];
      ok('error replies stay out of later requests',
        strictTurns(afterFailure)
          && afterFailure.every((m) => !/Rejected \(HTTP 503\)/.test(String(m.content)))
          && /After failure/.test(String(afterFailure[afterFailure.length - 1].content)),
        JSON.stringify(afterFailure));

      const savedTranscript = win.localStorage.getItem(chatKey);
      fixture.seedChat = savedTranscript;
      try { win.stopPolling(); } catch (e) { }
      await boot();
      await sleep(1200);
      $('#tab-chat').click();
      await sleep(400);
      fixture.lastChatBody = null;
      await sendPrompt('After reload');
      const afterReload = (fixture.lastChatBody && fixture.lastChatBody.messages) || [];
      ok('reloading restores the kept transcript as conversation context without stopped or error placeholders',
        strictTurns(afterReload)
          && afterReload.some((m) => m.role === 'user' && m.content === 'My name is Ada.')
          && afterReload.some((m) => m.role === 'assistant' && m.content === 'Part one. ')
          && afterReload.some((m) => m.role === 'user' && /Explain quantum spin/.test(m.content))
          && afterReload[afterReload.length - 1].content === 'After reload'
          && afterReload.every((m) => m.content !== 'Stopped.' && !/Rejected \(HTTP 503\)/.test(String(m.content))),
        JSON.stringify(afterReload));

      fixture.seedChat = JSON.stringify([
        { role: 'assistant', text: 'Truncated leading reply' },
        { role: 'user', text: '', hasImage: true, image: 'data:image/jpeg;base64,AA==' },
        { role: 'assistant', text: 'I see a cat.' },
        { role: 'user', text: 'Legacy stop prompt' },
        { role: 'assistant', text: 'Stopped.', meta: 'stopped', error: false },
      ]);
      try { win.stopPolling(); } catch (e) { }
      await boot();
      await sleep(1200);
      $('#tab-chat').click();
      await sleep(400);
      fixture.lastChatBody = null;
      await sendPrompt('What color was it?');
      const afterLegacy = (fixture.lastChatBody && fixture.lastChatBody.messages) || [];
      ok('restored transcripts drop leading assistant replies, keep image-only user turns as [image], and omit legacy Stopped. placeholders',
        strictTurns(afterLegacy)
          && afterLegacy.length === 3
          && afterLegacy[0].role === 'user' && afterLegacy[0].content === '[image]'
          && afterLegacy[1].role === 'assistant' && afterLegacy[1].content === 'I see a cat.'
          && afterLegacy[2].role === 'user'
          && afterLegacy[2].content === 'Legacy stop prompt\n\nWhat color was it?'
          && afterLegacy.every((m) => m.content !== 'Truncated leading reply' && m.content !== 'Stopped.'),
        JSON.stringify(afterLegacy));

      $('#chat-clear').click();
      await sleep(250);
      fixture.lastChatBody = null;
      await sendPrompt('Fresh start');
      const afterClear = (fixture.lastChatBody && fixture.lastChatBody.messages) || [];
      ok('clearing chat starts the next request with a fresh history',
        afterClear.length === 1 && afterClear[0].role === 'user' && afterClear[0].content === 'Fresh start',
        JSON.stringify(afterClear));

      $('#chat-clear').click();
      await sleep(250);
      fixture.seedChat = null;
      fixture.chatHoldAfter = null;
      fixture.chatMode = 'ok';
      fixture.instance = savedInst;
      await sleep(1100);
    }

    fixture.instance = Object.assign({}, fixture.instance,
      { state: 'failed', modelId: 'deepseek-32k', port: 0 });
    await sleep(1200);
    const failedEmpty = $('#chat-log .chat-empty');
    ok('after a failed run with no messages, Chat shows No model running and keeps the composer placeholder blank',
      !!failedEmpty && /No model running/.test(failedEmpty.textContent)
        && $('#chat-input').disabled === true && $('#chat-input').placeholder === '',
      JSON.stringify({ empty: failedEmpty ? failedEmpty.textContent.replace(/\s+/g, ' ') : null,
        disabled: $('#chat-input').disabled, placeholder: $('#chat-input').placeholder }));

    fixture.instance = Object.assign({}, fixture.instance,
      { state: 'starting', modelId: 'deepseek-32k', port: 53384 });
    await sleep(1200);
    ok('the send control is off while the model loads',
      $('#chat-send').disabled === true
      && $('#chat-send').classList.contains('is-icon')
      && !!$('#chat-send svg.action-face')
      && !$('#chat-send .action-face-rest')
      && $('#chat-stop').classList.contains('is-icon')
      && !!$('#chat-stop svg.action-face')
      && !$('#chat-stop .action-face-rest'),
      String($('#chat-send').disabled) + ' | ' + $('#chat-send').innerHTML + ' | ' + $('#chat-stop').innerHTML);
    const beforeCount = $$('#chat-log .msg').length;
    $('#chat-input').value = 'hi';
    $('#chat-input').dispatchEvent(
      new doc.defaultView.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    $('#chat-form').dispatchEvent(
      new doc.defaultView.Event('submit', { bubbles: true, cancelable: true }));
    await sleep(400);
    ok('and Enter or submit while loading keeps the draft in the box without adding an error message',
      $('#chat-input').value === 'hi'
      && $$('#chat-log .msg').length === beforeCount
      && /Loading model/.test($('#chat-input').placeholder),
      JSON.stringify({ value: $('#chat-input').value, count: $$('#chat-log .msg').length,
                       beforeCount, placeholder: $('#chat-input').placeholder }));
    $('#chat-input').value = '';
    fixture.instance = Object.assign({}, fixture.instance,
      { state: 'ready', modelId: 'deepseek-v4-flash', port: 58847 });
    await sleep(1200);
    }
    $('#tab-models').click();
    await sleep(300);
  }

  console.log('\n== the other machines on the network ==');
  {
    $('#tab-topology').click();
    await sleep(1400);
    const drawn = rings();
    {
      const note = $('#topo-note').textContent;
      for (const ring of drawn) {
        const name = ring.querySelector('.topo-name');
        const role = ring.querySelector('.topo-role');
      }
      const side = $('#topo-side');
      const other = drawn.find((r) => r.getAttribute('aria-current') !== 'true');
      if (other) {
        other.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(300);
        const picked = $('#topo-side .side-name');
        const want = other.querySelector('.topo-name').textContent.replace(/\u2026$/, '');
      }
      {
        const selfRing = rings()[0];
        if (selfRing) pressToLead(win, selfRing);
        await sleep(300);
        const tag = $('#topo-side .side-tag');
      }
      if (MODE === '--fixtures') {
        const mini = ringFor('Mac mini');
        if (mini) pressToLead(win, mini);
        await sleep(300);
        const labels = $$('#topo-graph .topo-link-label').map((t) => t.getAttribute('aria-label') || t.textContent);
        const plates = $$('#topo-graph .topo-link-label-bg');
        const pathLine = $('#topo-side .lk-path');
        {
          const breaks = $$('#topo-graph .topo-link-break');
          const stroke = /M[\d.-]+ [\d.-]+L[\d.-]+ [\d.-]+/g;
          {
            const d = ($$('#topo-graph .topo-link.is-miss')[0] || {}).getAttribute
              ? $$('#topo-graph .topo-link.is-miss')[0].getAttribute('d') : '';
            const nums = (d.match(/-?\d+(\.\d+)?/g) || []).map(Number);
            const mark = ((breaks[0] || {}).getAttribute
              ? breaks[0].getAttribute('d') : '').match(/-?\d+(\.\d+)?/g) || [];
            const pts = mark.map(Number);
            const far = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
            const leftGap = pts.length === 8
              ? Math.min(far([nums[0], nums[1]], [pts[0], pts[1]]),
                         far([nums[0], nums[1]], [pts[2], pts[3]])) : NaN;
            const rightGap = pts.length === 8
              ? Math.min(far([nums[4], nums[5]], [pts[4], pts[5]]),
                         far([nums[4], nums[5]], [pts[6], pts[7]])) : NaN;
          }
          ok('and the line is drawn broken, not just dashed',
            breaks.length >= 1
            && ((breaks[0].getAttribute('d') || '').match(stroke) || []).length === 2
            && $$('#topo-graph .topo-link.is-act .topo-link-break').length === 0,
            breaks.map((b) => b.getAttribute('d')).join(' | ').slice(0, 160));
          const key = $('#topo-legend .ln-cut');
          ok('and the key says it in characters, the way the mark looks',
            !!key && key.textContent === '--//--',
            key ? key.textContent : 'no key mark');
        }
        {
          const order = Array.from($('.topo-main').children)
            .map((n) => n.id).filter(Boolean);
        }
        ok("a machine you can reach offers its console in its own row; and the control is the last thing in that row",
          (!!$('#topo-side .side-head a[href^="http"]'))
          && ((() => {
            const kids = Array.from($('#topo-side .side-head').children)
              .map((n) => n.className || n.tagName);
            return kids.length > 2 && /side-tag/.test(kids[kids.length - 2])
              && /side-open/.test(kids[kids.length - 1]);
          })()),
          ($('#topo-side .side-head')
            ? $('#topo-side .side-head').textContent : 'no header') + " | " + (Array.from($('#topo-side .side-head').children)
            .map((n) => n.className || n.tagName).join(' > ')));
        {
          const link = $('#topo-side .side-head a[href^="http"]');
          const icon = link && link.querySelector('svg');
          const tm = /[?&]tab=([^&]+)/.exec(win.location.search);
          const tab = tm ? tm[1] : 'topology';
        }
        {
          const usage = () => ($('#topo-side .usage') || {}).textContent || '';
          const studio = ringFor('Mac Studio');
          if (studio) pressToLead(win, studio);
          await sleep(300);
        }
        {
          const side = $('#topo-side');
          const body = () => $('#topo-side .side-body');
          let stored = 0;
          Object.defineProperty(body(), 'scrollTop', {
            configurable: true,
            get() { return stored; },
            set(v) { stored = v; },
          });
          const realRemove = side.removeChild.bind(side);
          side.removeChild = (child) => {
            const out = realRemove(child);
            if (child.classList && child.classList.contains('side-body')) stored = 0;
            return out;
          };
          const mini = ringFor('Mac mini');
          if (mini) pressToLead(win, mini);
          await sleep(300);
          body().scrollTop = 140;
          await sleep(400);
          Object.defineProperty($('#topo-side .side-body'), 'scrollTop', { configurable: true, value: 0, writable: true });
        }
        const worker = ringFor('peer@10.99.0.2');
        if (worker) pressToLead(win, worker);
        await sleep(300);
        const engineLinks = $$('#topo-side .lk-item').map((r) => r.textContent.replace(/\s+/g, ' '));
      }
    }
  }

}

async function readonlySuite() {
  await sleep(1200);
  $('#tab-engine').click();
  await sleep(700);
  const roCtl = $$('#engine-form input, #engine-form [data-engine-browse]');
  ok('read-only engine settings can be viewed but not edited',
    roCtl.length > 0 && roCtl.every((input) => input.disabled)
      && $('#engine-kvMemCache-range').disabled && $('#engine-kvDiskSpaceMb-range').disabled
      && $('#engine-save').disabled);
  $('#tab-models').click();
  $('#tab-topology').click();
  await sleep(600);
  ok('a read-only supervisor says why nothing can start, in the plan',
    /read-only/.test($('#topo-plan').textContent)
    && /can't start them/.test($('#topo-plan').textContent),
    $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 140));
  $('#tab-models').click();
  await sleep(400);
  ok('the read-only note is the one that is visible',
    !!$('#models-registry-note .note-warn')
    && $('#models-run-note').textContent === '',
    JSON.stringify($('#models-registry-note').textContent.slice(0, 90)) + ' | run note: '
      + JSON.stringify($('#models-run-note').textContent));
  const removes = $$('#models-table tbody tr button[data-action="remove-model"]');
  ok("every Remove button is disabled; no row Run button is shown; Add model and Fetch model are hidden; no page errors",
    (removes.length >= 3 && removes.every((b) => b.disabled))
    && ($$('#models-table tbody tr button[data-action="run"]').length === 0)
    && ($('#models-add-toggle').hidden === true)
    && ($('#models-fetch-toggle').hidden === true)
    && (errors.length === 0),
    (String(removes.filter((b) => !b.disabled).length) + ' enabled') + " | " + (errors.join(' | ')));
}

async function updateDirectionSuite() {
  console.log('\n== an update is offered by the build, not by the clock ==');
  const decide = win.__ds4peerUpdateAction;
  if (typeof decide !== 'function') {
    ok('the page can be asked which way an update goes', false);
    return;
  }
  const MINE = { git: 'ds4-supervisor-1111111', epoch: 1000 };
  const peer = (git, epoch) => ({ probe: { answered: true, cors: true,
    supervisor: { build: { git, epoch, time: 'Sep 21 2026 13:00:00' } } } });
  const same = peer(MINE.git, MINE.epoch - 4);
  const older = peer('ds4-supervisor-2222222', 900);
  const newer = peer('ds4-supervisor-3333333', 1100);
  const untimed = peer('ds4-supervisor-4444444', null);
  const silent = { probe: { answered: false } };

  ok("the same commit is not an update (+5 more)",
    (decide(same, MINE) === null)
    && (decide(older, MINE) === 'peer')
    && (decide(newer, MINE) === 'self')
    && (decide(untimed, MINE) === null)
    && (decide(silent, MINE) === null)
    && (decide(older, null) === null),
    (String(decide(same, MINE))) + " | " + (String(decide(older, MINE))) + " | " + (String(decide(newer, MINE))) + " | " + (String(decide(untimed, MINE))) + " | " + (String(decide(silent, MINE))) + " | " + (String(decide(older, null))));

  if (LIVE) return;
  const savedPeers = fixture.peers;
  const savedBuild = fixture.localBuild;
  const twin = (git, epoch) => ({
    name: 'Twin', nodeId: 'ffffffffffffffff', host: 'twin.local', port: 8000,
    model: null, seenSecondsAgo: 1, self: false, offline: false,
    probe: { answered: true, cors: true, build: git, pull: null,
             supervisor: { build: { git, epoch, time: 'Sep 21 2026 13:00:00' } } },
  });
  const showTopology = async () => {
    await sleep(900);
    $('#tab-models').click();
    await sleep(200);
    $('#tab-topology').click();
    await sleep(600);
  };
  const selectSelf = async () => {
    const self = rings()[0];
    if (self) pressToLead(win, self);
    await sleep(300);
  };
  try {
    fixture.localBuild = MINE;
    fixture.peers = Object.assign({}, savedPeers,
      { peers: savedPeers.peers.filter((p) => p.self).concat([twin(MINE.git, MINE.epoch - 4)]) });
    await showTopology();
    let twin_ = ringFor('Twin');
    await selectSelf();
    ok('a machine on this very build is not offered an update',
      !twin_ || !/newer build/.test($('#topo-side').textContent),
      $('#topo-side').textContent.replace(/\s+/g, ' ').slice(0, 160));

    fixture.peers = Object.assign({}, savedPeers,
      { peers: savedPeers.peers.filter((p) => p.self).concat([twin('ds4-supervisor-2222222', 900)]) });
    await showTopology();
    twin_ = ringFor('Twin');
    await selectSelf();

    fixture.peers = Object.assign({}, savedPeers,
      { peers: savedPeers.peers.filter((p) => p.self).concat([twin('ds4-supervisor-3333333', MINE.epoch + 500)]) });
    await showTopology();
    await selectSelf();
    ok('a machine ahead of this one is said on this machine\'s column',
      /newer build/i.test($('#topo-side').textContent),
      $('#topo-side').textContent.replace(/\s+/g, ' ').slice(0, 200));
  } finally {
    fixture.peers = savedPeers;
    fixture.localBuild = savedBuild;
    $('#tab-topology').click();
    await sleep(600);
  }
}

function cssVariablesSuite() {
  console.log('\n== every colour the sheet asks for is a colour it defines ==');
  const css = fs.readFileSync(path.join(DIR, 'styles.css'), 'utf8');
  const defined = new Set((css.match(/(--[a-z0-9-]+)\s*:/g) || [])
    .map((m) => m.replace(/\s*:$/, '')));
  const bare = (css.match(/var\(\s*--[a-z0-9-]+\s*\)/g) || [])
    .map((m) => m.replace(/var\(\s*|\s*\)/g, ''));
  const missing = Array.from(new Set(bare)).filter((v) => !defined.has(v));
  ok('nothing is drawn with a colour that does not exist',
    missing.length === 0, missing.join(', '));
  const icon = (css.match(/\.btn\.btn-icon\s*\{[^}]*\}/) || [''])[0];
  const danger = (css.match(/\.btn\.btn-icon\.btn-danger\s*\{[^}]*\}/) || [''])[0];
  ok('an icon control has no box',
    /background:\s*none/.test(icon) && /border-color:\s*transparent/.test(icon)
    && /border-color:\s*transparent/.test(danger) && /background:\s*none/.test(danger),
    (icon + ' | ' + danger).slice(0, 200));
  ok('no progress bar is animated by its width',
    !/transition:\s*[^;}]*\bwidth\b/.test(css),
    (css.match(/transition:\s*[^;}]*\bwidth\b[^;}]*/g) || [''])[0]);
  const field = (css.match(/\.dot-field\s*\{[^}]*\}/) || [''])[0];
  ok('the empty screens are one dotted field, declared once',
    /background-image:\s*radial-gradient\(/.test(field)
    && (css.match(/radial-gradient\(var\(--border\)/g) || []).length === 1
    && ['topo', 'metrics-empty'].every((id) => $('#' + id) && $('#' + id).classList.contains('dot-field')),
    field.slice(0, 120) + ' dots=' + String((css.match(/radial-gradient\(var\(--border\)/g) || []).length));
  ok('nothing is shouted',
    !/\.side-tag\s*\{[^}]*text-transform/.test(css)
    && !/\.banner\s*\{[^}]*text-transform/.test(css),
    'a tag or the banner is uppercased');
  const fieldRule = (css.match(/:where\(input:not\(\[type="checkbox"\], \[type="radio"\], \[type="range"\]\), select, textarea\)\s*\{[^}]*\}/) || [''])[0];
  const seg = (css.match(/(^|\n)\.seg\s*\{[^}]*\}/) || [''])[0];
  ok('every field, menu and box is the one control',
    /appearance:\s*none/.test(fieldRule) && /height:\s*var\(--ctl-h\)/.test(fieldRule)
    && /border:\s*1px solid var\(--border-control\)/.test(fieldRule)
    && /\.model-picker-btn\s*\{[^}]*height:\s*var\(--ctl-h\)/.test(css)
    && /height:\s*var\(--ctl-h\)/.test(seg),
    (fieldRule + ' | ' + seg).slice(0, 160) || 'there is no field rule');
  ok('reduced motion disables spin animations and touch viewports enforce 16px inputs',
    /@media\s*\(prefers-reduced-motion:\s*reduce\)/.test(css)
    && /animation:\s*none/.test(css)
    && /font-size:\s*16px\s*!important/.test(css),
    'missing prefers-reduced-motion or 16px touch input rule');
  const html = fs.readFileSync(path.join(DIR, 'index.html'), 'utf8');
  const fileInputs = html.match(/<input[^>]*type=["']file["'][^>]*>/gi) || [];
  ok('no file input exists outside the chat image attachment picker',
    fileInputs.every((tag) => /id="chat-image-file"/.test(tag)),
    fileInputs.join(' | '));
  const staticVisibleText = html.replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<[^>]+>/g, ' ');
  ok('static console markup uses plain user language without internal engine jargon',
    !/\b(?:wired limit|coordinator|hand-back)\b/i.test(staticVisibleText),
    (staticVisibleText.match(/\b(?:wired limit|coordinator|hand-back)\b/gi) || []).join(', '));
  const tablist = win.document.querySelector('.rail-group[role="tablist"]');
  const tabs = Array.from(tablist.querySelectorAll('[role="tab"]')).filter((b) => !b.hidden);
  const startTab = tabs[0].dataset.tab;
  tabs[0].click();
  tablist.dispatchEvent(new win.KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
  const afterDown = tabs.find((b) => b.getAttribute('aria-selected') === 'true')?.dataset.tab;
  tablist.dispatchEvent(new win.KeyboardEvent('keydown', { key: 'End', bubbles: true }));
  const afterEnd = tabs.find((b) => b.getAttribute('aria-selected') === 'true')?.dataset.tab;
  tablist.dispatchEvent(new win.KeyboardEvent('keydown', { key: 'Home', bubbles: true }));
  const afterHome = tabs.find((b) => b.getAttribute('aria-selected') === 'true')?.dataset.tab;
  ok('rail tablist moves across views with ArrowDown, End, and Home',
    afterDown === tabs[1].dataset.tab && afterEnd === tabs[tabs.length - 1].dataset.tab && afterHome === startTab,
    [afterDown, afterEnd, afterHome].join(' -> '));
}


async function logsSuite() {
  console.log('\n== the log is read when the tab is opened ==');
  if (LIVE || PLAIN || LEGACY || READONLY) {
    console.log('  (fixtures only: the read has to be countable)');
    return;
  }
  fixture.logFetches = 0;
  $('#tab-models').click();
  await sleep(700);
  const before = fixture.logFetches;
  $('#tab-logs').click();
  await sleep(60);
  ok('opening the log reads it at once',
    fixture.logFetches > before, before + ' -> ' + fixture.logFetches);
  await sleep(500);
  const savedLogs = fixture.logs;
  const wrapped = '09:40:45 ds4-supervisor: 0923 09:40:45 jucee-engine: prefill chunk 17/17 avg=46.55 t/s';
  fixture.logs = { ...savedLogs, text: 'previous run\n' + wrapped + '\n'
    + '09:40:46 ds4-supervisor: launch: the engine is given: jucee-engine --ctx 8192\n'
    + '09:40:48 jucee-engine: THINKING decoding chunk=20.04 t/s\n'
    + '09:40:49 jucee-supervisor: cannot listen: Address already in use\n' };
  const change = (id, value) => {
    $('#' + id).value = value;
    $('#' + id).dispatchEvent(new win.Event(id === 'logs-search' ? 'input' : 'change', { bubbles: true }));
  };
  await sleep(1100);
  change('logs-voice', 'model');
  ok("forwarded engine lines belong to the model; the original phase colors remain; wrapper timestamps and sources are separate from the message",
    ($$('#logs-text .log-entry').length === 2)
    && (!!$('#logs-text .k-work') && !!$('#logs-text .k-think'))
    && ($('#logs-text .log-time').textContent === '09:40:45'
    && $('#logs-text .log-source').textContent === 'jucee-engine'
    && $('#logs-text .log-message').textContent === 'prefill chunk 17/17 avg=46.55 t/s'));
  change('logs-voice', 'supervisor');
  change('logs-voice', 'all');
  change('logs-level', 'error');
  change('logs-level', 'all');
  change('logs-search', 'prefill');
  let copied = '', exported = '';
  Object.defineProperty(win.navigator, 'clipboard', { configurable: true, value: { writeText: async t => { copied = t; } } });
  $('#logs-copy').click(); await sleep(40);
  const oldBlob = win.Blob, oldCreate = win.URL.createObjectURL, oldRevoke = win.URL.revokeObjectURL;
  const oldClick = win.HTMLAnchorElement.prototype.click;
  win.Blob = class { constructor(parts) { exported = parts.join(''); } };
  win.URL.createObjectURL = () => 'blob:logs'; win.URL.revokeObjectURL = () => {};
  win.HTMLAnchorElement.prototype.click = function () {};
  $('#logs-export').click();
  win.Blob = oldBlob; win.URL.createObjectURL = oldCreate;
  win.HTMLAnchorElement.prototype.click = oldClick;
  await new Promise(resolve => setTimeout(resolve, 1100)); win.URL.revokeObjectURL = oldRevoke;
  change('logs-search', '');
  $('#logs-follow').click();
  fixture.logs.text += '09:40:50 jucee-engine: decoding chunk=19.50 t/s\n';
  await sleep(1100);
  $('#logs-latest').click();
  ok('jump resumes following', $('#logs-follow').textContent === 'Following' && $('#logs-latest').hidden);
  $('#logs-wrap').click();
  ok('wrapping can be disabled', $('#logs-text').classList.contains('logs-nowrap'));
  $('#logs-wrap').click();
  fixture.logs = savedLogs;
  $('#tab-models').click();
  await sleep(300);
}

async function requestsSuite() {
  console.log('\n== request inspection and export ==');
  if (MODE !== '--fixtures') return;
  $('#tab-requests').click(); await sleep(300);
  ok('the Requests search prompts in grey and labels itself only for a screen reader; its export is an icon dropdown offering each format',
    $('#search').getAttribute('placeholder') === 'Search requests'
    && $('label[for="search"]').classList.contains('sr-only')
    && $('#req-export').classList.contains('btn-icon')
    && !$('#req-export').textContent.trim()
    && !!$('#req-export svg')
    && $('#req-export').getAttribute('aria-haspopup') === 'menu'
    && $$('#req-export-menu [data-format]').map((b) => b.dataset.format).join(',') === 'csv,json');
  const rows = () => $$('#req-table .req-row');
  if (!rows().length) return;
  rows()[0].dispatchEvent(new win.KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
  rows()[0].dispatchEvent(new win.KeyboardEvent('keydown', { key: ' ', bubbles: true }));
  {
    const savedState = fixture.state;
    const savedInstance = fixture.instance;
    const baseState = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'state.json'), 'utf8'));
    const metrics = Object.assign({}, baseState.engine.metrics, {
      recent: [{ at: 1790029000, endpoint: 'chat', model: 'glm', promptTokens: 338,
                 completionTokens: 1000, seconds: 20, tokensPerSecond: 16.9,
                 prefillTokensPerSecond: 293, ttftSeconds: 1.2, stream: true, ok: true }],
    });
    fixture.state = Object.assign({}, baseState,
      { engine: Object.assign({}, baseState.engine, { metrics }) });
    fixture.instance = Object.assign({}, fixture.instance,
      { state: 'ready', modelId: 'glm', port: 58847 });
    await sleep(1300);
    $('#tab-requests').click();
    await sleep(300);
    rows()[0].dispatchEvent(new win.KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    const opened = !!$('#req-table .req-detail');
    const detail = $('#req-table .req-detail') ? $('#req-table .req-detail').textContent : '';
    metrics.recent[0].completionTokens += 250;
    metrics.recent[0].seconds += 5;
    metrics.recent[0].tokensPerSecond = 15.2;
    await sleep(2500);
    metrics.recent = [
      { at: 1790029100, endpoint: 'chat', model: 'glm', userAgent: 'omp/18.8.6',
        promptRawTokens: 12310, promptTokens: 3240, specPrefill: true, ttftSeconds: 1.84,
        prefillTokensPerSecond: 1762, tokensPerSecond: 48.2, completionTokens: 912, seconds: 21.3, ok: true,
        specPrefillTokensPerSecond: 12649, specPrefillSeconds: 0.229 },
      { at: 1790029050, endpoint: 'chat', model: 'glm', userAgent: 'pi (darwin 27.0.0; arm64)',
        promptTokens: 1966, cachedTokens: 39904, ttftSeconds: 17.9,
        prefillTokensPerSecond: 2130, tokensPerSecond: 46.1, completionTokens: 388, seconds: 30, ok: true },
      { at: 1790029000, endpoint: 'chat', model: 'glm', client: 'console', userAgent: 'Mozilla/5.0 (Macintosh)',
        promptTokens: 212, ttftSeconds: 0.18, tokensPerSecond: 70.4, completionTokens: 64, seconds: 1.1, ok: true },
    ];
    await sleep(1800);
    const cells = (i) => rows()[i] ? Array.from(rows()[i].querySelectorAll('td')).map((td) => td.textContent.replace(/\s+/g, ' ').trim()) : [];
    ok("each request names who sent it (+3 more)",
      ($$('#req-head th')[1].textContent.startsWith('Client')
      && cells(0)[1] === 'omp' && cells(1)[1] === 'pi' && cells(2)[1] === 'Console chat')
      && (/^12,310 → 3,240 ?spec$/.test(cells(0)[2]) && /^41,870 ?39,904 cached$/.test(cells(1)[2]) && cells(2)[2] === '212')
      && (cells(0)[3] === '1.84 s' && cells(0)[4] === '1,762 tok/s' && cells(1)[3] === '17.90 s'
      && rows()[1].querySelectorAll('td')[3].classList.contains('req-slow')
      && !rows()[0].querySelectorAll('td')[3].classList.contains('req-slow'))
      && (!$('#req-run').hidden && /glm/.test($('#req-run').textContent) && /Single/.test($('#req-run').textContent)
      && !rows().some((r) => /Single/.test(r.textContent))),
      (JSON.stringify([cells(0)[1], cells(1)[1], cells(2)[1]])) + " | " + (JSON.stringify([cells(0)[2], cells(1)[2], cells(2)[2]])) + " | " + (JSON.stringify([cells(0).slice(3, 5), cells(1)[3]])) + " | " + ($('#req-run').textContent));
    rows()[0].dispatchEvent(new win.KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    const det = $('#req-table .req-detail') ? $('#req-table .req-detail').textContent.replace(/\s+/g, ' ') : '';
    rows()[0].dispatchEvent(new win.KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    const clientMenu = $('#req-client');
    ok('the clients there are can be picked one at a time',
      !clientMenu.hidden && Array.from(clientMenu.options).map((o) => o.textContent).join('|') === 'Every client|Console chat|omp|pi',
      Array.from(clientMenu.options).map((o) => o.textContent).join('|'));
    clientMenu.value = 'pi';
    clientMenu.dispatchEvent(new win.Event('change', { bubbles: true }));
    await sleep(150);
    ok('and picking one keeps only its requests', rows().length === 1 && cells(0)[1] === 'pi',
      String(rows().length));
    clientMenu.value = '';
    clientMenu.dispatchEvent(new win.Event('change', { bubbles: true }));
    fixture.state = savedState;
    fixture.instance = savedInstance;
    await sleep(1300);
  }
  $('#req-head th button').click();
  $('#search').value = 'zzz';
  $('#search').dispatchEvent(new win.Event('input', { bubbles: true }));
  await sleep(150);
  ok('a filter that matches nothing uses the centered empty state and offers the way back',
    $('#req-table').hidden === true
    && $('#req-empty').classList.contains('dot-field')
    && !!$('#req-empty > .empty-state h3')
    && !!$('#req-empty button'),
    ($('#req-empty').textContent || '').replace(/\s+/g, ' ').slice(0, 90));
  $('#req-empty button').click();
  await sleep(150);
  $('#search').value = 'deep';
  $('#search').dispatchEvent(new win.Event('input', { bubbles: true }));
  $('#filter-errors').checked = true;
  $('#filter-errors').dispatchEvent(new win.Event('change', { bubbles: true }));
  $('#search').value = '';
  $('#search').dispatchEvent(new win.Event('input', { bubbles: true }));
  $('#filter-errors').checked = false;
  $('#filter-errors').dispatchEvent(new win.Event('change', { bubbles: true }));
}

async function metricsSuite() {
  console.log('\n== the numbers, here and on the other machine ==');
  if (LIVE || PLAIN || LEGACY || READONLY) {
    console.log('  (fixtures only: the numbers have to be known before they can be checked)');
    return;
  }
  const savedState = fixture.state;
  const savedPeers = fixture.peers;
  const savedInstance = fixture.instance;
  const baseState = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'state.json'), 'utf8'));
  const tilesText = () => $('#tiles').textContent.replace(/\s+/g, ' ');

  fixture.instance = Object.assign({}, fixture.instance,
    { state: 'ready', modelId: 'deepseek-v4-flash', port: 58847, processId: 41207, uptimeSeconds: 61 });
  fixture.state = Object.assign({}, baseState, {
    engine: Object.assign({}, baseState.engine, {
      metrics: Object.assign({}, baseState.engine.metrics,
        { requestsTotal: 42, lastTokensPerSecond: 41.7 }),
    }),
  });
  await sleep(1300);
  $('#tab-metrics').click();
  await sleep(500);

  console.log('\n== the graph draws the samples it was given ==');
  const chartPoints = () => $$('#chart circle.sample').length;
  const chartSpecPoints = () => $$('#chart circle.spec').length;
  const chartRunPoints = () => chartPoints() - chartSpecPoints();
  const keyLabels = () => $$('#chart .key-label').map((t) => t.textContent).sort().join(' + ');
  ok("the spec-prefilled requests are drawn as their own line, keyed; and the measure is the one a prefill share is read with",
    ($$('#chart polyline').length === 2 && chartSpecPoints() === 2
    && keyLabels() === 'Prefill + Spec prefill')
    && (!$('#measure-label').hidden && $('#measure').value === 'share'),
    ($$('#chart polyline').length + ' lines, ' + chartSpecPoints() + ' spec points, '
      + 'key=' + keyLabels()) + " | " + ($('#measure').value));
  {
    const plot = $('#metrics-chart-panel .plot');
    Object.defineProperty(plot, 'clientHeight', { value: 700, configurable: true });
    $('#view-decode').click();
    await sleep(300);
    const box = ($('#chart').getAttribute('viewBox') || '').split(' ').map(Number);
    delete plot.clientHeight;
    $('#view-prefill').click();
    await sleep(300);
  }
  for (const [measure, unit] of [['speed', 'Prefill speed (tok/s)'],
                                 ['duration', 'Prefill duration (s)']]) {
    $('#measure').value = measure;
    $('#measure').dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }));
    await sleep(250);
  }
  $('#measure').value = 'share';
  $('#measure').dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }));
  await sleep(250);
  $('#view-decode').click();
  await sleep(300);
  $('#view-memory').click();
  await sleep(300);
  ok("the memory view draws the sampled series, not the requests; and a memory series has no spec-prefilled subset, so no key",
    (chartPoints() === 9 && /Run memory \(GiB\)/.test($('#chart').textContent)
    && /Peak · 151/.test($('#chart').textContent))
    && ($$('#chart polyline').length === 1 && !/Spec prefill/.test($('#chart').textContent)),
    (chartPoints() + ' points, ' + $('#chart').textContent.slice(0, 120)) + " | " + ($$('#chart polyline').length + ' lines, ' + $('#chart').textContent.slice(0, 80)));
  $('#scale').checked = false;
  $('#scale').dispatchEvent(new doc.defaultView.Event('change', { bubbles: true }));
  await sleep(300);
  $('#view-prefill').click();
  await sleep(300);
  const specDot = $('#chart circle.spec');
  if (specDot) {
    const hit = $$('#chart circle.chart-hit')
      .find((h) => h.getAttribute('cx') === specDot.getAttribute('cx')
        && h.getAttribute('cy') === specDot.getAttribute('cy'));
    const detailBefore = $('#chart-detail').textContent;
    if (hit) hit.dispatchEvent(new win.MouseEvent('mouseenter', { bubbles: true }));
    if (hit) hit.dispatchEvent(new win.MouseEvent('mouseleave', { bubbles: true }));
    if (hit) hit.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
  }

  fixture.state = Object.assign({}, baseState, {
    engine: Object.assign({}, baseState.engine, {
      metrics: Object.assign({}, baseState.engine.metrics,
        { requestsTotal: 4242, lastTokensPerSecond: 99.9 }),
    }),
  });
  await sleep(2600);


  const peerMetrics = {
    requestsTotal: 7, requestsErrors: 0, requestsActive: 0,
    promptTokensTotal: 7, completionTokensTotal: 900,
    avgTokensPerSecond: 23.8, lastTokensPerSecond: 24.2, peakTokensPerSecond: 24.5,
    lastLatencySeconds: 14.8, peakLatencySeconds: 14.8,
    samples: [{ at: 1790029000, tps: 24.2, tokens: 50, seconds: 2.1 }],
    recent: [{ at: 1790029000, endpoint: 'chat', model: 'deepseek-32k', promptTokens: 7,
               completionTokens: 351, seconds: 14.8, stream: true, ok: true,
               tokensPerSecond: 24.2, prefillTokensPerSecond: 310.5, ttftSeconds: 0.9 }],
    processMemoryBytes: 17000000000,
    peakProcessMemoryBytes: 18253611008,
    peakProcessMemory: { tokens: 50, phase: 'decode' },
    memorySamples: [{ at: 1790029000, bytes: 18253611008, tokens: 50, phase: 'decode' }],
  };
  fixture.peers = Object.assign({}, savedPeers, {
    peers: savedPeers.peers.concat([{
      name: 'Mac mini (worker)', nodeId: 'mini-0001', host: 'mini-worker.local', port: 8000,
      model: 'deepseek-32k', seenSecondsAgo: 1, self: false, offline: false,
      probe: { answered: true, cors: true, pull: null, build: 'ds4-supervisor-peer',
        supervisor: {
          role: 'supervisor',
          node: { friendlyName: 'Mac mini (worker)' },
          host: { memoryAvailableBytes: 8000000000, memoryUsedBytes: 17000000000,
                  memoryPhysicalBytes: 25769803776, gpuBudgetBytes: 20000000000,
                  diskFreeBytes: 100000000000, diskTotalBytes: 400000000000, load1m: 0.5 },
          instance: { state: 'ready', modelId: 'deepseek-32k', port: 53384 },
          metrics: peerMetrics,
        } },
    }]),
  });
  await sleep(1300);
  $('#tab-topology').click();
  await sleep(500);
  const mini = ringFor('Mac mini (worker)');
  {
    const blue = mini && mini.querySelector('.topo-sel-ring');
    ok('a machine serving a Single model carries the leader\u2019s ring, turning',
      !!mini && mini.classList.contains('is-leader') && mini.classList.contains('is-active')
      && !!blue && /^-\d/.test(blue.style.animationDelay || ''),
      mini ? mini.getAttribute('class') + ' | ' + (blue ? blue.style.animationDelay : 'no ring') : 'no ring');
  }
  if (mini) pressToLead(win, mini);
  await sleep(500);
  $('#tab-metrics').click();
  await sleep(500);
  $('#tab-requests').click();
  await sleep(500);

  const peerWith = (metrics, instance) => Object.assign({}, fixture.peers, {
    peers: fixture.peers.peers.map((p) => (p.nodeId !== 'mini-0001' ? p
      : Object.assign({}, p, { probe: Object.assign({}, p.probe, {
        supervisor: Object.assign({}, p.probe.supervisor, { metrics,
          instance: Object.assign({}, p.probe.supervisor.instance, instance || {}) }) }) }))),
  });
  fixture.peers = peerWith(Object.assign({}, peerMetrics, { requestsActive: 1,
    currentTokensPerSecond: 31.5, currentPrefillTokensPerSecond: 512.3, currentPromptTokens: 9000 }));
  await sleep(1300);
  $('#tab-metrics').click();
  await sleep(500);

  fixture.instance = Object.assign({}, fixture.instance, { runId: 'run-mini', role: 'worker', layers: '30:output' });
  fixture.peers = peerWith(peerMetrics, { runId: 'run-mini', role: 'coordinator', layers: '0:29' });
  await sleep(1300);
  $('#tab-topology').click();
  await sleep(500);
  const here = rings().find((r) => r !== ringFor('Mac mini (worker)'));
  if (here) pressToLead(win, here);
  await sleep(500);
  $('#tab-metrics').click();
  await sleep(500);
  ok('with this machine chosen, a run led elsewhere is drawn from the machine that leads it',
    /24\.2/.test(tilesText()) && !/41\.7/.test(tilesText()), tilesText().slice(0, 180));

  fixture.state = savedState;
  fixture.peers = savedPeers;
  fixture.instance = savedInstance;
  await sleep(1000);
}

async function loginSuite() {
  console.log('\n== a browser on another machine of a cluster logs in with its API key ==');
  if (LIVE || PLAIN || LEGACY || READONLY) {
    console.log('  (fixtures only: a login is asked by a keyed machine, which these runs are not)');
    return;
  }
  fixture.loginRequired = true;
  fixture.loginAsked = 0;
  fixture.loginPaths = [];
  await sleep(2500);
  const asked = fixture.loginAsked;
  ok('the console asks for the API key when the machine answers login_required',
    $('#login-dialog').open === true, 'open=' + $('#login-dialog').open);
  const lockCss = fs.readFileSync(path.join(DIR, 'styles.css'), 'utf8');
  const lockRule = (lockCss.match(/body\.locked \.banner[^{]*\{[^}]*\}/) || [''])[0];
  ok('behind the login only the brand is drawn: no machines, no models, no connection bar',
    doc.body.classList.contains('locked') && /visibility:\s*hidden/.test(lockRule)
      && ['.banner', '.rail', '.canvas', '.header > :not(.header-brand)'].every((sel) => lockRule.includes('body.locked ' + sel)),
    'locked=' + doc.body.classList.contains('locked') + ' rule=' + lockRule);
  await sleep(1500);
  ok('and the page stops asking while it waits for the key', fixture.loginAsked === asked,
    'asked ' + asked + ' then ' + fixture.loginAsked + ': ' + fixture.loginPaths.slice(asked).join(', '));
  $('#login-key').value = 'wrong';
  $('#login-form').dispatchEvent(new win.Event('submit', { cancelable: true }));
  await sleep(400);
  ok('a wrong key is refused in the supervisor\u2019s own sentence',
    $('#login-error').hidden === false && /not this cluster/.test($('#login-error').textContent),
    $('#login-error').textContent);
  $('#login-key').value = 'a'.repeat(64);
  $('#login-remember').checked = true;
  $('#login-form').dispatchEvent(new win.Event('submit', { cancelable: true }));
  await sleep(1500);
  ok('the right key logs in: the login sends it with remember, and the page reads again',
    $('#login-dialog').open === false && fixture.lastLogin && fixture.lastLogin.key === 'a'.repeat(64)
      && fixture.lastLogin.remember === true && fixture.loginRequired === false
      && !doc.body.classList.contains('locked'),
    JSON.stringify(fixture.lastLogin) + ' open=' + $('#login-dialog').open);
  fixture.clusterKeyed = true;
  $('#tab-topology').click();
  await sleep(2500);
  fixture.directReads = [];
  await sleep(4500);
  ok('a keyed machine\u2019s console reads no other machine straight from the page',
    (fixture.directReads || []).filter((u) => /\/supervisor$/.test(u)).length === 0, (fixture.directReads || []).slice(0, 3));
  $('#tab-engine').click();
  await sleep(1200);
  const akRow = () => $('#engine-apikey-row');
  const maskedInitially = $('#engine-apikey-value').type === 'password';
  $('#engine-apikey-toggle').click();
  const revealedByEye = $('#engine-apikey-value').type === 'text' && $('#engine-apikey-toggle').getAttribute('aria-pressed') === 'true';
  $('#engine-apikey-toggle').click();
  const remaskedByEye = $('#engine-apikey-value').type === 'password' && $('#engine-apikey-toggle').getAttribute('aria-pressed') === 'false';
  ok('Engine settings mask the key in use behind an eye toggle, with a copy icon beside it and Save waiting for an edit',
    !!akRow() && !akRow().hidden && $('#engine-apikey-value').value === 'k7m2-x9pd-hw3r-4qvt'
      && maskedInitially && revealedByEye && remaskedByEye
      && !$('#engine-apikey-copy').hidden && !!$('#engine-apikey-copy svg') && $('#engine-apikey-save').disabled
      && !$('#engine-apikey-new').disabled && !$('#engine-apikey-remove').disabled,
    akRow() ? ($('#engine-apikey-value').value + ' | masked=' + maskedInitially + '/' + revealedByEye + '/' + remaskedByEye) : 'no row');
  $('#engine-apikey-value').value = 'short';
  $('#engine-apikey-value').dispatchEvent(new win.Event('input'));
  const shortOff = $('#engine-apikey-save').disabled;
  $('#engine-apikey-value').value = 'My-Own-Key-7';
  $('#engine-apikey-value').dispatchEvent(new win.Event('input'));
  const ownOn = !$('#engine-apikey-save').disabled;
  $('#engine-apikey-save').click();
  await sleep(800);
  ok('your own key is saved as typed, a short one never offered',
    shortOff && ownOn && fixture.apiKeySet === 'My-Own-Key-7', $('#engine-apikey-note').textContent);
  $('#engine-apikey-new').click();
  await sleep(200);
  const newAsks = $('#engine-apikey-new').textContent === 'Log everyone out' && !fixture.apiKeyNew;
  $('#engine-apikey-new').click();
  await sleep(800);
  ok('New key asks first, then makes a random key and shows it',
    newAsks && fixture.apiKeyNew === 1 && $('#engine-apikey-value').value === 'n3w0-k3y0-0000-0001'
      && $('#engine-apikey-new').textContent === 'New key', $('#engine-apikey-value').value);
  $('#engine-apikey-remove').click();
  await sleep(200);
  const rmAsks = $('#engine-apikey-remove').textContent === 'Unlock every Mac' && !fixture.apiKeyRemoved;
  $('#engine-apikey-remove').click();
  await sleep(800);
  fixture.apiKey = undefined; fixture.apiKeySet = undefined;
  $('#tab-topology').click();
  await sleep(1500);
  const a = win.document.createElement('a');
  a.href = 'http://169.254.10.20:8000/?tab=logs';
  win.document.body.appendChild(a);
  a.addEventListener('click', (e) => e.preventDefault());
  a.click();
  a.remove();
  fixture.clusterKeyed = false;
  await sleep(2500);
}

async function portSuite() {
  console.log('\n== the cluster\u2019s port, moved together from the Engine settings ==');
  if (LIVE || PLAIN || LEGACY || READONLY) {
    console.log('  (fixtures only: a move restarts every machine of the cluster)');
    return;
  }
  fixture.port = 8000;
  $('#tab-engine').click();
  await sleep(800);
  const cards = $$('#engine-form > .sec-card');
  const portText = $('#engine-port').textContent;
  ok("the port is the sheet’s first card, Network, above sampling, with one Port row; and Move the cluster waits until another port is typed",
    (cards[0] === $('#engine-port') && cards[1] && cards[1].id === 'engine-sec-samp'
      && $('#engine-port > h2').textContent === 'Network'
      && $$('#engine-port .field-row').map((r) => r.querySelector('.field-head').textContent).join(',') === 'Port,Cluster name,API key'
      && (portText.match(/\bPort\b/g) || []).length === 1
      && $('#engine-nav a') && $('#engine-nav a').textContent === 'Network')
    && ($('#engine-port-move').disabled === true),
    (cards.map((c) => c.id).join(',') + ' | ' + ($('#engine-nav a') ? $('#engine-nav a').textContent : 'no nav')) + " | " + ('disabled=' + $('#engine-port-move').disabled));
  $('#engine-port-value').value = '47291';
  $('#engine-port-value').dispatchEvent(new win.Event('input'));
  ok('then it can be pressed', $('#engine-port-move').disabled === false, 'disabled=' + $('#engine-port-move').disabled);
  fixture.portRefusal = 'Mac Studio is running a model: stop it, then move the port';
  $('#engine-port-move').click();
  await sleep(400);
  ok('a refusal is said in the supervisor\u2019s own sentence, and nothing moves',
    /running a model/.test($('#engine-port-note').textContent) && $('#engine-port-note').hidden === false
      && fixture.lastPortMove && fixture.lastPortMove.port === 47291
      && win.getComputedStyle($('#engine-port-note')).paddingLeft
        === win.getComputedStyle($('#engine-port .field-row')).paddingLeft,
    $('#engine-port-note').textContent + ' | pad=' + win.getComputedStyle($('#engine-port-note')).paddingLeft
      + ' row=' + win.getComputedStyle($('#engine-port .field-row')).paddingLeft);
  fixture.portRefusal = null;
  $('#engine-port-move').click();
  await sleep(400);
  win.__ds4portFollowCancel();
  ok('a move says how many Macs are moving and to which port',
    /\(2\)/.test($('#engine-port-note').textContent) && /47291/.test($('#engine-port-note').textContent),
    $('#engine-port-note').textContent);
  {
    const hostInput = $('#engine-host-value');
    const hostSave = $('#engine-host-save');
    const loadedDefault = !$('#engine-host-row').hidden && hostInput.value === 'jucee' && hostSave.disabled === true;
    hostInput.value = '-bad-name';
    hostInput.dispatchEvent(new win.Event('input'));
    const badOff = hostSave.disabled === true;
    hostInput.value = '.local';
    hostInput.dispatchEvent(new win.Event('input'));
    const dotLocalOff = hostSave.disabled === true;
    hostInput.value = 'Studio-Lab.local';
    hostInput.dispatchEvent(new win.Event('input'));
    const validOn = hostSave.disabled === false;
    hostSave.click();
    await sleep(400);
    const saved = fixture.lastClusterHost === 'studio-lab'
      && hostInput.value === 'studio-lab'
      && hostSave.disabled === true
      && $('#api-addr-text').textContent === 'http://studio-lab.local:8000/v1';
    fixture.clusterHost = 'jucee';
    fixture.clusterHostActive = false;
    ok('cluster name validates, normalizes .local, saves across the cluster, and drives the cluster API URL when active',
      loadedDefault && badOff && dotLocalOff && validOn && saved,
      'default=' + loadedDefault + ' bad=' + badOff + ' dotLocal=' + dotLocalOff + ' valid=' + validOn + ' saved=' + saved
        + ' addr=' + $('#api-addr-text').textContent);
  }
}

async function setupSuite() {
  console.log('\n== the setup wizard picks, downloads and starts the best model for the Macs ==');
  if (LIVE || PLAIN || LEGACY || READONLY) {
    console.log('  (fixtures only: the pick is the supervisor’s, answered here by the fixture)');
    return;
  }
  const GiB = 1073741824;
  const cand = (id, packageName, quant, machines, present, resident, file) =>
    ({ id, packageName, quant, machines, present, residentBytes: resident * GiB, fileBytes: file * GiB,
       joinBytes: 0, limit: machines ? null : 'memory', on: null });
  const savedInstance = fixture.instance;
  const savedRunning = fixture.models.models.map((m) => m.running);
  const savedModels = fixture.models.models.length;
  const body = () => ($('#setup-body') || {}).textContent || '';
  const pressNamed = (t) => $$('#setup-dialog button').find((b) => b.textContent === t);
  const walkToModel = async () => {
    win.__ds4openSetup();
    await sleep(200);
    pressNamed('Get started').click();
    await sleep(150);
    while (pressNamed('Continue')) { pressNamed('Continue').click(); await sleep(250); }
    await sleep(400);
  };
  win.__ds4openSetup();
  await sleep(200);
  const alone = win.document.body.classList.contains('in-setup') && !!$('#setup-dialog').open;
  pressNamed('Get started').click();
  await sleep(150);
  while (pressNamed('Continue') && !/^Your Macs/.test(body())) { pressNamed('Continue').click(); await sleep(250); }
  const accountSaid = ($('#setup-body .setup-account') || {}).textContent || '';
  fixture.account = { status: 'available', cluster: 'other' };
  for (let i = 0; i < 40 && !/another cluster/.test(($('#setup-body .setup-account') || {}).textContent || ''); i++) await sleep(100);
  const otherSaid = ($('#setup-body .setup-account') || {}).textContent || '';
  fixture.account = undefined;
  ok('Your Macs says Macs on this Apple Account join on their own when it holds this cluster',
    /^Your Apple Account/.test(accountSaid) && /join on their own/.test(accountSaid), accountSaid);
  ok('and says so when this Mac is in another cluster than the account\u2019s',
    /another cluster than the one your Apple Account holds/.test(otherSaid), otherSaid);
  for (let i = 0; i < 40 && /another cluster/.test(body()); i++) await sleep(100);
  fixture.localNetworkBlocked = true;
  for (let i = 0; i < 40 && !/Allow Local Network access/.test(body()); i++) await sleep(100);
  const blockedShown = /Allow Local Network access/.test(body());
  fixture.localNetworkBlocked = false;
  for (let i = 0; i < 40 && /Allow Local Network access/.test(body()); i++) await sleep(100);
  const blockedCleared = !/Allow Local Network access/.test(body());
  ok('Your Macs shows and clears the Local Network warning live when localNetworkBlocked toggles',
    blockedShown && blockedCleared, 'shown=' + blockedShown + ' cleared=' + blockedCleared);
  fixture.firewallBlocked = true;
  fixture.firewallEnginePath = '/opt/custom/Jucee.app/Contents/Resources/jucee-engine';
  for (let i = 0; i < 40 && !/Allow incoming connections for jucee-engine/.test(body()); i++) await sleep(100);
  const fwShown = /Allow incoming connections for jucee-engine/.test(body())
    && !/Network > Firewall > Options/.test(body());
  const fwBanner = /Allow incoming connections for jucee-engine on this Mac/.test(($('#banner') || {}).textContent || '')
    && !/Network > Firewall > Options/.test(($('#banner') || {}).textContent || '');
  const savedSysSettings = win.juceeSystemSettings;
  const savedWebkit = win.webkit;
  const sysPosted = [];
  win.juceeSystemSettings = { localNetwork: true, firewall: true };
  win.webkit = { messageHandlers: { juceeSystemSettings: { postMessage: (m) => sysPosted.push(m) } } };
  fixture.firewallBlocked = false;
  await sleep(150);
  fixture.firewallBlocked = true;
  for (let i = 0; i < 40 && (($('#banner .banner-action') || {}).textContent || '') !== 'Allow in Firewall'; i++) await sleep(100);
  const fwBtnShown = (($('#banner .banner-action') || {}).textContent || '') === 'Allow in Firewall';
  if (fwBtnShown) $('#banner').click();
  const setupFwBtn = $$('#setup-body button').find((b) => b.textContent === 'Allow in Firewall');
  const setupFwBtnOk = !!setupFwBtn && setupFwBtn.getAttribute('type') === 'button';
  if (setupFwBtn) setupFwBtn.click();
  fixture.localNetworkBlocked = true;
  for (let i = 0; i < 40 && (($('#banner .banner-action') || {}).textContent || '') !== 'Open Settings'; i++) await sleep(100);
  const fwMaskedByLocalNet = /Allow Local Network access/.test(($('#banner') || {}).textContent || '')
    && (($('#banner .banner-action') || {}).textContent || '') === 'Open Settings'
    && !/Allow incoming connections for jucee-engine/.test(($('#banner') || {}).textContent || '');
  if (fwMaskedByLocalNet) $('#banner').click();
  const setupLnBtn = $$('#setup-body button').find((b) => b.textContent === 'Open Settings');
  const setupLnBtnOk = !!setupLnBtn && setupLnBtn.getAttribute('type') === 'button';
  if (setupLnBtn) setupLnBtn.click();
  if (savedSysSettings === undefined) delete win.juceeSystemSettings; else win.juceeSystemSettings = savedSysSettings;
  if (savedWebkit === undefined) delete win.webkit; else win.webkit = savedWebkit;
  fixture.localNetworkBlocked = false;
  fixture.firewallBlocked = false;
  fixture.firewallEnginePath = undefined;
  for (let i = 0; i < 40 && (/Allow incoming connections for jucee-engine/.test(body()) || /Allow Local Network access/.test(body())); i++) await sleep(100);
  const fwCleared = !/Allow incoming connections for jucee-engine/.test(body())
    && !/Allow incoming connections for jucee-engine/.test(($('#banner') || {}).textContent || '');
  const fwClicks = sysPosted.filter((x) => x === 'firewall').length;
  const lnClicks = sysPosted.filter((x) => x === 'localNetwork').length;
  ok('Your Macs and the top banner show and clear the Firewall warning live with native action buttons when firewallBlocked toggles',
    fwShown && fwBanner && fwBtnShown && setupFwBtnOk && fwMaskedByLocalNet && setupLnBtnOk && fwCleared
    && fwClicks === 2 && lnClicks === 2,
    'shown=' + fwShown + ' banner=' + fwBanner + ' btn=' + fwBtnShown + ' setupFw=' + setupFwBtnOk
    + ' masked=' + fwMaskedByLocalNet + ' setupLn=' + setupLnBtnOk + ' cleared=' + fwCleared
    + ' posted=' + JSON.stringify(sysPosted));
  const need = ($('#setup-body .setup-need') || {}).textContent || '';
  const pendingNames = $$('#setup-body .setup-mac').filter((li) => /Thunderbolt not set up/.test(li.textContent))
    .map((li) => li.querySelector('.setup-mac-name').textContent);
  if (pressNamed('Set up all from here')) pressNamed('Set up all from here').click();
  for (let i = 0; i < 40 && !(pressNamed('Set up') && !pressNamed('Set up').disabled); i++) await sleep(100);
  $('#setup-tb-user').value = 'operator';
  $('#setup-tb-password').value = 'pw one';
  fixture.tbPost = null;
  fixture.tbPosts = 0;
  pressNamed('Set up').click();
  if (pressNamed('Set up')) pressNamed('Set up').click();
  await sleep(800);
  const sent = fixture.tbPost || {};
  const sentMacs = (sent.macs || []).map((m) => m.name + '|' + m.fingerprint).join(',');
  ok('Macs whose Thunderbolt is not set up are counted, and one login and password set them all up, each by the host key shown',
    /^2 Macs need Thunderbolt set up/.test(need) && pendingNames.length === 2
      && sent.user === 'operator' && sent.password === 'pw one' && (sent.macs || []).length === 2
      && fixture.tbPosts === 1
      && (sent.macs || []).every((m) => /^SHA256:fixtureKeyFor/.test(m.fingerprint)),
    need + ' | ' + pendingNames.join(',') + ' | ' + sent.user + ' | ' + sentMacs + ' | posts=' + fixture.tbPosts);
  const signIn = pressNamed('Sign in to ' + ((sent.macs || [])[1] || {}).name);
  ok('each Mac’s result is drawn, and a Mac that refused the login offers its own sign-in',
    /is set up/.test(body()) && /This login was refused there\./.test(body()) && !!signIn,
    body().slice(0, 200));
  pressNamed('Done').click();
  await sleep(200);
  const counted = (($('#setup-body .setup-need') || {}).textContent || '');
  $('#setup-close').click();
  await sleep(200);
  ok('a Mac set up from the wizard counts as set up at once',
    /^1 Mac needs Thunderbolt set up/.test(counted), counted);
  ok('the wizard stands alone while open, the page behind it hidden, and closing it brings the console back',
    alone && !win.document.body.classList.contains('in-setup') && !$('#setup-dialog').open,
    String(alone) + ' | ' + win.document.body.className);
  fixture.tbStatus = null;
  fixture.setupPick = { macs: [{ id: 'self', name: 'Studio', self: true, memoryBytes: 256 * GiB, diskFreeBytes: 900 * GiB }],
    memoryBytes: 256 * GiB, pick: { id: 'glm53-q4', machines: ['self'] }, candidates: [
      cand('ds41f-mxfp4', 'DeepSeek V4.1 Flash', 'MXFP4', 0, false, 278, 467),
      cand('glm53-q4', 'GLM 5.3 Flash', 'Q4_K', 1, false, 173.2, 173.2),
      cand('glm53-q2', 'GLM 5.3 Flash', 'Q2', 1, true, 90, 90),
      cand('qwen38-q4k', 'Qwen3.8 Flash Next', 'Q4', 1, false, 70, 165)] };
  await walkToModel();
  const best = ($('#setup-body .setup-best-name') || {}).textContent;
  const alts = $$('#setup-body .setup-alt-name').map((e) => e.textContent);
  const primary = $$('#setup-foot .btn-primary').map((b) => b.textContent);
  const bestTier = ($('#setup-body .setup-best .setup-tier-name') || {}).textContent;
  const bestTierIcon = !!$('#setup-body .setup-best .setup-tier-col svg');
  ok('the model screen puts the supervisor’s pick first, then one row a model the Macs also hold, and its press downloads the pick',
    best === 'GLM 5.3 Flash' && bestTier === 'Fresh' && bestTierIcon && alts.join(',') === 'Qwen3.8 Flash Next' && primary.join(',') === 'Download GLM 5.3 Flash',
    best + ' (' + bestTier + ', svg=' + bestTierIcon + ') | ' + alts.join(',') + ' | ' + primary.join(','));
  const altBtn = $('#setup-body .setup-alt-btn');
  const cssText = fs.readFileSync(path.join(__dirname, '..', 'console/styles.css'), 'utf8');
  const noShrinkRule = /\.setup-body\s*>\s*\*\s*\{[^}]*flex-shrink\s*:\s*0/.test(cssText);
  altBtn.click();
  await sleep(100);
  const afterAltPrimary = $$('#setup-foot .btn-primary').map((b) => b.textContent).join(',');
  const altHighlighted = $('#setup-body .setup-alt-btn').classList.contains('is-selected')
    && !$('#setup-body .setup-best').classList.contains('is-selected');
  $('#setup-body .setup-best').click();
  await sleep(100);
  const restoredPrimary = $$('#setup-foot .btn-primary').map((b) => b.textContent).join(',');
  ok('clicking another model highlights it and updates the primary button, Skip is offered, and the list does not shrink-clip',
    altHighlighted && afterAltPrimary === 'Download Qwen3.8 Flash Next' && restoredPrimary === 'Download GLM 5.3 Flash'
      && !!pressNamed('Skip') && noShrinkRule,
    altHighlighted + ' | ' + afterAltPrimary + ' | ' + restoredPrimary + ' | noShrinkRule=' + noShrinkRule);
  const q4 = fixture.catalog.items.find((i) => i.id === 'glm53-q4');
  const q4Was = { present: q4.present, weightsPresent: q4.weightsPresent };
  Object.assign(q4, { present: false, weightsPresent: false });
  fixture.dlHold = true;
  try {
    fixture.dl = { state: 'idle', active: false, id: null, percent: null, stage: null };
    pressNamed('Download GLM 5.3 Flash').click();
    await sleep(300);
    fixture.dl = { state: 'running', active: true, id: 'glm53-q4', queue: [], percent: null,
                   stage: '\x1b[32mDownloading GLM-5.3-Flash-Q4_K-AttnQ8.gguf\x1b[0m',
                   error: null, have: 40 * GiB, total: 173.2 * GiB, bytesPerSecond: 100 * 1024 * 1024 };
    for (let i = 0; i < 40 && !/Downloading GLM-5\.3-Flash-Q4_K-AttnQ8\.gguf/.test(body()); i++) await sleep(100);
    const stageShown = ($('#setup-body .setup-stage') || {}).textContent || '';
    const cancelBtn = pressNamed('Cancel');
    if (cancelBtn) cancelBtn.click();
    for (let i = 0; i < 40 && $('#setup-dialog').dataset.step !== 'model'; i++) await sleep(100);
    const returnedToModel = $('#setup-dialog').dataset.step === 'model';
    ok('the wizard shows verbatim download stage and Cancel stops the fetch and returns to the model step',
      stageShown === 'Downloading GLM-5.3-Flash-Q4_K-AttnQ8.gguf' && !!cancelBtn && returnedToModel,
      stageShown + ' | cancel=' + !!cancelBtn + ' | step=' + $('#setup-dialog').dataset.step);

    fixture.dl = { state: 'idle', active: false, id: null, percent: null, stage: null };
    pressNamed('Download GLM 5.3 Flash').click();
    await sleep(300);
    fixture.dl = { state: 'idle', active: false, id: 'glm53-q4', queue: [], percent: null,
                   stage: 'cancelled', error: null, have: 0, total: 173.2 * GiB };
    for (let i = 0; i < 40 && !/cancelled/.test(body()); i++) await sleep(100);
    const extCancelled = /The download was cancelled\./.test(body()) && !!pressNamed('Back') && !!pressNamed('Try again');
    ok('an externally cancelled download exits the 0 B progress bar with Back and Try again',
      extCancelled, body().slice(0, 160));
    if (pressNamed('Back')) pressNamed('Back').click();
    await sleep(150);

    fixture.dl = { state: 'running', active: true, id: 'ds4f-q2', queue: [], percent: 50,
                   stage: 'Downloading other', error: null, have: 40 * GiB, total: 81 * GiB };
    pressNamed('Download GLM 5.3 Flash').click();
    await sleep(300);
    const pollsBefore = fixture.dlPolls || 0;
    fixture.dl = { state: 'queued', active: false, id: 'glm53-q4', queue: ['glm53-q4'],
                   percent: null, stage: 'queued', error: null, have: 0, total: 173.2 * GiB };
    await sleep(700);
    const pollsWhileQueued = (fixture.dlPolls || 0) - pollsBefore;
    Object.assign(q4, { present: true, weightsPresent: true });
    fixture.dl = { state: 'complete', active: false, id: 'glm53-q4', queue: [],
                   percent: 100, stage: 'complete', error: null, have: 173.2 * GiB, total: 173.2 * GiB };
    for (let i = 0; i < 40 && !/^Starting GLM 5\.3 Flash/.test(body()); i++) await sleep(100);
    ok('a queued wizard download keeps polling and advances to starting once complete',
      pollsWhileQueued > 0 && /^Starting GLM 5\.3 Flash/.test(body()),
      'polls=' + pollsWhileQueued + ' | ' + body().slice(0, 120));
    $('#setup-close').click();
    await sleep(200);
  } finally {
    fixture.dlHold = false;
  }
  Object.assign(q4, { present: false, weightsPresent: false });
  fixture.dl = { state: 'idle', active: false, id: null, percent: null, stage: null };
  fixture.lastDownloadBody = null;
  await walkToModel();
  pressNamed('Download GLM 5.3 Flash').click();
  await sleep(600);
  for (let i = 0; i < 60 && !/^Starting GLM 5\.3 Flash/.test(body()); i++) await sleep(100);
  ok('the download press fetches the pick, and once it is on disk the wizard goes on to starting it',
    !!fixture.lastDownloadBody && fixture.lastDownloadBody.id === 'glm53-q4'
      && /^Starting GLM 5\.3 Flash/.test(body()),
    JSON.stringify(fixture.lastDownloadBody) + ' | ' + body().slice(0, 120));
  if (pressNamed('Finish later')) pressNamed('Finish later').click();
  await sleep(200);
  Object.assign(q4, q4Was);
  fixture.setupPick = Object.assign({}, fixture.setupPick, { pick: { id: 'glm-4.7-air', machines: ['self'] },
    candidates: [cand('glm-4.7-air', 'GLM 4.7 Air', 'Q4', 1, true, 60, 60)] });
  fixture.instance = Object.assign({}, fixture.instance, { state: 'off', modelId: null });
  fixture.lastInstanceBody = null;
  fixture.lastClusterLaunch = null;
  await walkToModel();
  fixture.planLog = [];
  pressNamed('Use GLM 4.7 Air').click();
  await sleep(2500);
  const order = fixture.planLog.join(' / ');
  fixture.planLog = null;
  ok('a pick already on this Mac is started at once, through the launch every run takes, on the split Auto chose first',
    (fixture.lastInstanceBody || fixture.lastClusterLaunch || {}).modelId === 'glm-4.7-air' && /GLM 4\.7 Air · Fresh/.test(body())
      && order.indexOf('auto answered: glm-4.7-air') >= 0
      && order.indexOf('auto answered: glm-4.7-air') < order.indexOf('launch asked: glm-4.7-air'),
    JSON.stringify(fixture.lastInstanceBody || fixture.lastClusterLaunch) + ' | ' + order + ' | ' + body().slice(0, 120));
  $('#setup-close').click();
  await sleep(200);
  {
    const msgs = [];
    const savedWebkit = win.webkit;
    const savedFlag = win.juceeSetupWindow;
    const savedTb = win.juceeThunderbolt;
    win.juceeSetupWindow = true;
    win.webkit = { messageHandlers: { juceeSetup: { postMessage: (m) => msgs.push(m) } } };
    $('#add-machines-dialog').setAttribute('open', '');
    win.__ds4openSetup();
    const closedAddMachines = !$('#add-machines-dialog').open;
    const openedCompact = doc.body.classList.contains('in-setup-window')
      && doc.documentElement.classList.contains('in-setup-window')
      && msgs.join(',') === 'open';
    $('#setup-dialog').dispatchEvent(new win.Event('close'));
    const survivedStaleClose = doc.body.classList.contains('in-setup')
      && doc.body.classList.contains('in-setup-window')
      && msgs.join(',') === 'open';
    $('#setup-dialog').dispatchEvent(new win.Event('cancel', { cancelable: true }));
    $('#setup-dialog').removeAttribute('open');
    $('#setup-dialog').dispatchEvent(new win.Event('close'));
    await sleep(100);
    const escCleared = !doc.body.classList.contains('in-setup')
      && !doc.body.classList.contains('in-setup-window')
      && !doc.documentElement.classList.contains('in-setup-window')
      && msgs.join(',') === 'open,close';
    win.juceeThunderbolt = { needed: false, checked: false, applying: false, error: '' };
    win.__ds4openSetup();
    await sleep(150);
    pressNamed('Get started').click();
    await sleep(150);
    pressNamed('Continue').click();
    await sleep(150);
    const checkingShown = /Checking Thunderbolt/.test(body());
    win.juceeThunderboltChanged({ needed: true, checked: true, applying: false, error: 'Thunderbolt Bridge holds en2' });
    await sleep(100);
    const errorShown = /Thunderbolt Bridge holds en2/.test(body());
    win.juceeThunderboltChanged({ needed: true, checked: true, applying: true, error: '' });
    await sleep(100);
    const applyingShown = /Setting up Thunderbolt/.test(body());
    win.juceeThunderboltChanged({ needed: false, checked: true, applying: false, error: '' });
    await sleep(100);
    const doneShown = /Thunderbolt is set up/.test(body());
    $('#setup-close').click();
    await sleep(100);
    if (savedFlag === undefined) delete win.juceeSetupWindow; else win.juceeSetupWindow = savedFlag;
    if (savedWebkit === undefined) delete win.webkit; else win.webkit = savedWebkit;
    if (savedTb === undefined) delete win.juceeThunderbolt; else win.juceeThunderbolt = savedTb;
    win.__ds4openSetup();
    const browserNotCompact = !doc.body.classList.contains('in-setup-window');
    $('#setup-close').click();
    await sleep(100);
    ok('in the desktop app window the setup wizard enters compact window mode, handles Esc/dialog overlap/stale close/Thunderbolt states, and browsers keep the dialog card',
      closedAddMachines && openedCompact && survivedStaleClose && escCleared
        && checkingShown && errorShown && applyingShown && doneShown && browserNotCompact,
      JSON.stringify({ closedAddMachines, openedCompact, survivedStaleClose, escCleared,
        checkingShown, errorShown, applyingShown, doneShown, browserNotCompact, msgs }));
  }
  fixture.instance = savedInstance;
  fixture.models.models.length = savedModels;
  fixture.models.models.forEach((m, i) => { m.running = savedRunning[i]; });
  fixture.setupPick = null;
}

async function wizardSuite() {
  console.log('\n== adding a Mac from this machine’s own window ==');
  if (LIVE || PLAIN || LEGACY || READONLY) {
    console.log('  (fixtures only: the Macs on the network have to be known to be chosen)');
    return;
  }
  const dlg = () => $('#add-machines-dialog');
  const shown = (sel) => { const e = $(sel); return !!e && !e.hidden; };
  const presses = () => $$('#add-machines-dialog .add-machines-foot button').filter((b) => !b.hidden).map((b) => b.textContent);
  const primaries = () => $$('#add-machines-dialog .btn-primary').filter((b) => !b.hidden && !b.closest('[hidden]')).length;
  const said = (li) => [li.querySelector('.add-machines-mac-name'), li.querySelector('.add-machines-mac-what'),
    li.querySelector('button') || li.querySelector('.add-machines-mac-state')].map((e) => (e ? e.textContent : '')).join('|');
  const rowOf = (name) => $$('#add-machines-list li').find((li) => li.querySelector('.add-machines-mac-name').textContent === name);
  const states = () => $$('#add-machines-steps li').map((li) => li.dataset.state).join(',');
  const labels = () => $$('#add-machines-steps li').map((li) => li.textContent).join(',');
  $('#tab-topology').click();
  await sleep(400);

  fixture.candidates = { clusterKeyed: false, remoteLogin: [] };
  $('#topo-add-machines').click();
  await sleep(500);
  $('#add-machines-close').click();
  await sleep(200);

  const savedPeers = fixture.peers;
  const GiB = 1073741824;
  const mac = (friendlyName, host, chipId, mem, keyed, more) => Object.assign({ name: friendlyName + ' (47291)', host,
    port: 47291, self: false, offline: false, probe: { supervisor: Object.assign({ clusterKeyed: keyed,
      node: { friendlyName, chipId, productName: friendlyName }, host: { memoryPhysicalBytes: mem * GiB } },
    (more && more.sup) || {}) } }, (more && more.peer) || {});
  fixture.peers = Object.assign({}, savedPeers, { peers: (savedPeers.peers || []).concat([
    mac('Mac Studio 1', 'Studio1.local', 'Apple M3 Ultra', 512, false),
    mac('Already Joined', 'joined.local', 'Apple M3 Ultra', 512, false, { peer: { member: true } }),
    mac('Mac mini', 'mini.local', 'Apple M4', 32, false),
    mac('MacBook Air', 'air.local', 'Apple M3', 24, true),
    mac('Spare Mac', 'spare.local', 'Apple M1', 16, false, { peer: { offline: true } })]) });
  fixture.candidates = { clusterKeyed: true, user: 'operator', remoteLogin: [
    { name: 'Mac Studio 1', host: 'studio1.local' }, { name: 'Mac mini 2020', host: 'old.local', model: 'Macmini9,1' }] };
  await sleep(1500);
  let release = null;
  fixture.candidatesHold = new Promise((r) => { release = r; });
  $('#topo-add-machines').click();
  await sleep(300);
  release();
  fixture.candidatesHold = null;
  await sleep(500);
  const listed = $$('#add-machines-list li').map(said);
  const want = ['Mac Studio 1|Apple M3 Ultra · 512 GiB|Secure', 'Mac mini|Apple M4 · 32 GiB|Secure',
    'Mac mini 2020|Macmini9,1|Install'];
  ok("only Macs there is something to do on are listed: running Jucee to secure, and to install; none already keyed or already in the cluster (+2 more)",
    (listed.join(' / ') === want.join(' / '))
    && !rowOf('Already Joined')
    && ($$('#add-machines-list .add-machines-group-title').length === 2
      && !rowOf('Spare Mac'))
    && ($$('#add-machines-list li button').length > 0
      && $$('#add-machines-list li button').every((b) => b.classList.contains('btn-primary'))),
    (listed.join(' / ')) + " | " + ($$('#add-machines-list .add-machines-group-title').map((h) => h.textContent).join(',')) + " | " + ($$('#add-machines-list li button').map((b) => b.className).join(' / ')));

  rowOf('Mac Studio 1').querySelector('button').click();
  await sleep(500);
  ok("a Mac running Jucee with Remote Login is secured over SSH: its login, its host key, and no code (+1 more)",
    (shown('#add-machines-login') && /SHA256:fixtureKeyForStudio1local/.test($('#add-machines-hostkey').textContent)
      && !$('#add-machines-key').classList.contains('is-code') && !(fixture.joinPosts || []).length
      && $('#add-machines-title').textContent === 'Secure Mac Studio 1')
    && ($('#add-machines-user').value === 'operator' && !$('#add-machines-user').getAttribute('placeholder')
      && !$('#add-machines-password').getAttribute('placeholder')
      && presses().join(',') === 'Back,Secure' && primaries() === 1),
    ($('#add-machines-title').textContent + ' | ' + $('#add-machines-hostkey').textContent) + " | " + ($('#add-machines-user').value + ' | ' + presses().join(',') + ' | primaries=' + primaries()));
  const back = () => $$('#add-machines-dialog .add-machines-foot button').find((b) => !b.hidden && b.textContent === 'Back');
  const reopenStudio = async (more) => {
    fixture.hostkeyMore = more;
    back().click();
    await sleep(300);
    rowOf('Mac Studio 1').querySelector('button').click();
    await sleep(500);
  };
  await reopenStudio({ keyLogin: true, passwordNeeded: false, user: 'operator' });
  ok('a Mac this one signs in to with its SSH key, its Thunderbolt set up, asks nothing: no field, one Secure',
    !shown('#add-machines-login')
      && presses().join(',') === 'Back,Secure' && primaries() === 1,
    $('#add-machines-note').textContent + ' | ' + $('#add-machines-how').textContent);
  await reopenStudio({ keyLogin: true, passwordNeeded: true, user: 'operator' });
  ok('with its key but Thunderbolt still to set up there, it asks only the password',
    shown('#add-machines-login') && $('#add-machines-user').closest('label').hidden
      && !$('#add-machines-password').closest('label').hidden,
    $('#add-machines-how').textContent);
  await reopenStudio(null);
  ok('and without a key it asks the login and the password again',
    !$('#add-machines-user').closest('label').hidden && !$('#add-machines-password').closest('label').hidden,
    $('#add-machines-how').textContent);
  fixture.addRefusal = 'that host key was not the one shown: ask for it again';
  $('#add-machines-password').value = 'p4ss word';
  $('#add-machines-go').click();
  await sleep(500);
  ok('a refusal is said in the supervisor’s own sentence, and the password field is empty',
    /not the one shown/.test($('#add-machines-note').textContent) && $('#add-machines-password').value === '',
    $('#add-machines-note').textContent);
  fixture.addRefusal = null;
  const secureSteps = ['contact', 'key', 'thunderbolt', 'start'];
  fixture.addState = { active: true, done: false, ok: false, host: 'studio1.local', step: 'key', said: '', steps: secureSteps };
  $('#add-machines-password').value = 'p4ss word';
  $('#add-machines-go').click();
  await sleep(700);
  const sent = fixture.lastClusterAdd || {};
  ok("the add sends the host, the login, the password and the host key it showed, once; the steps drawn are the supervisor’s own list for this add",
    (sent.host === 'Studio1.local' && sent.user === 'operator' && sent.password === 'p4ss word'
      && sent.fingerprint === 'SHA256:fixtureKeyForStudio1local' && $('#add-machines-password').value === '')
    && (states() === 'done,now,later,later'
      && primaries() === 0),
    (JSON.stringify({ host: sent.host, user: sent.user, fingerprint: sent.fingerprint })) + " | " + (labels() + ' | ' + states()));
  fixture.addState = { active: false, done: true, ok: false, host: 'studio1.local', step: 'thunderbolt', steps: secureSteps,
    said: 'sudo refused this login on that Mac: an administrator’s can' };
  await untilReal(() => states() === 'done,done,failed,later', 3000);
  ok('a step that fails is marked and said in the supervisor’s own sentence, and Try again is the one press',
    states() === 'done,done,failed,later' && /an administrator.s can/.test($('#add-machines-note').textContent)
      && presses().join(',') === 'Try again' && primaries() === 1,
    states() + ' | ' + $('#add-machines-note').textContent + ' | ' + presses().join(','));
  $('#add-machines-go').click();
  await sleep(300);
  ok('and Try again goes back to the login, the password empty',
    shown('#add-machines-login') && $('#add-machines-password').value === '' && presses().join(',') === 'Back,Secure',
    presses().join(','));
  $('#add-machines-back').click();
  await sleep(500);
  $('#add-machines-close').click();
  await sleep(200);

  fixture.candidates = Object.assign({}, fixture.candidates, { clusterKeyed: false });
  fixture.addState = { active: false, done: true, ok: true, host: 'old.local', step: 'done', said: '',
    steps: ['contact', 'copy', 'install', 'key', 'thunderbolt', 'start'],
    thunderbolt: 'RDMA over Thunderbolt is off there: it is switched on once, in System Settings > Privacy & Security > '
      + 'Developer Tools on macOS 27 or in macOS Recovery (rdma_ctl enable in its Terminal) on macOS 26, then restart.' };
  $('#topo-add-machines').click();
  await sleep(500);
  rowOf('Mac mini 2020').querySelector('button').click();
  await sleep(500);
  ok('a Mac without Jucee is installed on over SSH',
    $('#add-machines-title').textContent === 'Install on Mac mini 2020' && presses().join(',') === 'Back,Install',
    $('#add-machines-title').textContent + ' | ' + presses().join(','));
  $('#add-machines-password').value = 'p4ss word';
  $('#add-machines-go').click();
  await sleep(700);
  ok("a finished add says what RDMA still needs there, every step done, and Done (+1 more)",
    (states() === 'done,done,done,done,done,done' && $('#add-machines-title').textContent === 'Installed'
      && /RDMA over Thunderbolt is off there: .*Developer Tools on macOS 27 or in macOS Recovery/.test($('#add-machines-note').textContent)
      && presses().join(',') === 'Done' && primaries() === 1)
    && (!shown('#add-machines-after')),
    (states() + ' | ' + $('#add-machines-note').textContent + ' | ' + presses().join(',')) + " | " + ($('#add-machines-after').textContent));
  $('#add-machines-go').click();
  await sleep(200);
  fixture.candidates = Object.assign({}, fixture.candidates, { clusterKeyed: true });

  fixture.joinPosts = [];
  $('#topo-add-machines').click();
  await sleep(500);
  rowOf('Mac mini').querySelector('button').click();
  await sleep(500);
  const inv = (fixture.joinPosts || []).find((x) => x.p === 'cluster/invite') || {};
  ok("a Mac running Jucee with no Remote Login is secured by the code its own screen shows (+1 more)",
    ($('#add-machines-key').textContent === '123 456' && $('#add-machines-title').textContent === 'Secure Mac mini'
      && presses().join(',') === 'Back,Codes match' && primaries() === 1 && !shown('#add-machines-login')
      && inv.body && inv.body.host === 'mini.local' && inv.body.port === '47291')
    && ($('#add-machines-key').querySelectorAll('.code-digit').length === 6
      && $('#add-machines-key').classList.contains('is-code') && $('#add-machines-key').textContent === '123 456'),
    ($('#add-machines-key').textContent + ' | ' + $('#add-machines-note').textContent + ' | ' + presses().join(',')) + " | " + ($('#add-machines-key').innerHTML));
  $('#add-machines-go').click();
  await sleep(500);
  ok('and Codes match gives it the key',
    (fixture.joinPosts || []).some((x) => x.p === 'cluster/invite/confirm' && x.body.host === 'mini.local')
      && !shown('#add-machines-after'),
    $('#add-machines-note').textContent);
  $('#add-machines-close').click();
  await sleep(200);
  fixture.peers = savedPeers;

  fixture.join = { clusterKeyed: false, from: 'Mac Studio', code: '654 321', said: '' };
  await untilReal(() => dlg().open === true && $('#add-machines-key').textContent === '654 321', 5000);
  ok('the joining Mac’s own window asks whose cluster, shows the code, and offers Refuse, not as the primary press',
    dlg().open === true && /Mac Studio/.test($('#add-machines-title').textContent)
      && $('#add-machines-key').textContent === '654 321' && presses().join(',') === 'Refuse' && primaries() === 0,
    dlg().open + ' | ' + $('#add-machines-title').textContent + ' | ' + presses().join(',') + ' | primaries=' + primaries());
  fixture.join = { clusterKeyed: false, state: 'joined', from: 'Mac Studio', said: '' };
  fixture.clusterKeyed = false;
  await untilReal(() => /This Mac is in/.test($('#add-machines-note').textContent), 6000);
  ok('when an unkeyed join completes, it says whose cluster this Mac is in and does not claim a key was added',
    /Mac Studio/.test($('#add-machines-note').textContent) && presses().join(',') === 'Done'
      && !shown('#add-machines-after'),
    $('#add-machines-note').textContent + ' | ' + presses().join(','));
  $('#add-machines-close').click();
  await sleep(200);
  fixture.join = { clusterKeyed: false, from: 'Mac Studio', code: '777 888', said: '' };
  await untilReal(() => dlg().open === true && $('#add-machines-key').textContent === '777 888', 5000);
  $('#add-machines-go').click();
  await sleep(500);
  ok('and Refuse ends a join there and closes the dialog',
    (fixture.joinPosts || []).some((x) => x.p === 'cluster/join/refuse') && dlg().open === false,
    'open=' + dlg().open);
  fixture.join = null;

  const brand = $('.header .header-brand');
  const css = fs.readFileSync(path.join(DIR, 'styles.css'), 'utf8');
  const faces = [...css.matchAll(/@font-face\s*{[^}]*url\("([^"]+)"\)/g)].map((m) => m[1]);
  ok("the header carries the jucee. wordmark and the mark, from the bundle, and no dialog repeats them (+1 more)",
    (!!brand && brand.textContent === 'jucee.' && brand.querySelector('img').getAttribute('src') === 'jucee-web-mark.svg'
      && fs.existsSync(path.join(DIR, 'jucee-web-mark.svg'))
      && !$('#add-machines-dialog img[src="jucee-web-mark.svg"]')
      && !$('.rail img[src="jucee-web-mark.svg"]'))
    && (faces.length === 1 && faces.every((f) => /^[A-Za-z]+\.woff2$/.test(f) && fs.existsSync(path.join(DIR, f)))
      && !/url\(\s*["']?https?:|@import/.test(css)),
    (brand ? brand.outerHTML : 'no brand in the header') + " | " + (faces.join(', ')));

  fixture.candidates = { clusterKeyed: true, remoteLogin: [{ name: 'Mac Studio', host: 'studio.local' }] };
  $('#topo-add-machines').click();
  await sleep(500);
  ok('a browser is not offered the AirDrop send',
    $('#add-machines-airdrop').hidden === true,
    'hidden=' + $('#add-machines-airdrop').hidden + ' | ' + $('#add-machines-other').textContent);
  $('#add-machines-close').click();
  await sleep(200);
  const airdropSent = [];
  win.juceeAirDrop = true;
  win.webkit = { messageHandlers: { juceeAirDrop: { postMessage: (m) => { airdropSent.push(m); } } } };
  $('#topo-add-machines').click();
  await sleep(500);
  const offered = $('#add-machines-airdrop').hidden === false;
  $('#add-machines-airdrop').click();
  await sleep(200);
  ok('the app’s own window offers it, and the press asks the window to send',
    offered && airdropSent.join(',') === 'send',
    'offered=' + offered + ' sent=' + airdropSent.join(',') + ' | ' + $('#add-machines-note').textContent);
  $$('#add-machines-list li button')[0].click();
  await sleep(500);
  $('#add-machines-close').click();
  await sleep(200);
  delete win.juceeAirDrop;
  delete win.webkit;
  fixture.addState = null;
  fixture.candidates = null;
}

async function topologySuite() {
  console.log('\n== the picture by machine count, and where the filters live ==');
  if (LIVE || PLAIN || LEGACY || READONLY) {
    console.log('  (fixtures only: the count has to be known to be chosen)');
    return;
  }
  const doc = win.document;

  const savedInstanceForPlan = fixture.instance;
  fixture.instance = Object.assign({}, fixture.instance,
    { state: 'off', modelId: null, port: 0, processId: null });
  await sleep(1200);

  {
    const savedModels = fixture.models.models;
    fixture.models.models = [];
    $('#tab-models').click();
    await sleep(1400);
    $('#tab-topology').click();
    await sleep(2600);
    ok('with no model picked the strategy is off, as Launch is',
      $('#strategy-toggle').disabled === true && $('#model-launch').disabled === true,
      'strategy disabled=' + $('#strategy-toggle').disabled + ' launch disabled=' + $('#model-launch').disabled);
    fixture.models.models = savedModels;
    $('#tab-models').click();
    await sleep(1400);
    $('#tab-topology').click();
    await sleep(600);
  }

  $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
  await sleep(600);
  const pick = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'glm-4.7-air')
    || $$('#model-picker-list .picker-row')[0];
  if (pick) pick.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
  await sleep(600);
  $('#tab-topology').click();
  await sleep(600);

  {
    const line = (r) => ((r.querySelector('.topo-chip') || {}).textContent || '').trim();
    const named = (re) => rings().find((r) =>
      re.test((r.querySelector('.topo-name') || {}).textContent || ''));
    const selfRing = rings().find((r) => r.dataset.node === 'c3db55a17267f12d');
    const miniRing = named(/Mac mini/);
    const studioRing = named(/Mac Studio/);
    if (selfRing) pressToLead(win, selfRing);
    await sleep(400);
    const kv = {};
    const kids = Array.from($('#topo-side').querySelectorAll('.kv > *'));
    for (let i = 0; i + 1 < kids.length; i += 2) kv[kids[i].textContent] = kids[i + 1].textContent;
  }

  setPlacement('tensor');
  await sleep(1000);
  ok("the strategy keeps the choice it was given; and the plan is the one that choice makes",
    (win.document.querySelector('#placement [data-placement="tensor"]')
      .getAttribute('aria-checked') === 'true')
    && (/tensor/i.test($('#topo-plan').textContent)),
    ($('#placement').textContent.replace(/\s+/g, ' ')) + " | " + ($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 160)));
  {
    const tensorRoles = rings()
      .map((r) => ((r.querySelector('.topo-role') || {}).textContent || '').trim())
      .filter((t) => /^\d/.test(t));
    ok('a tensor share is short on the ring',
      tensorRoles.length > 0 && tensorRoles.every((t) => /^1\/\d+ layers$/.test(t) && t.length <= 12),
      tensorRoles.join(' | '));
    const self = rings()[0];
    if (self) pressToLead(win, self);
    await sleep(300);
  }
  ok('when it is undone the plan follows it back',
    setPlacement('single') && (await sleep(400), /single/i.test($('#topo-plan').textContent)),
    $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 120));
  const roles = rings().map((r) => ((r.querySelector('.topo-role') || {}).textContent || '').trim());
  ok('a single-machine plan is one word on the ring',
    roles.includes('full model'), roles.join(' | '));
  {
    const savedHost = fixture.host;
    fixture.host = { memoryAvailableBytes: 4 * 1024 ** 3,
                     memoryPhysicalBytes: 16 * 1024 ** 3,
                     gpuBudgetBytes: 12 * 1024 ** 3 };
    await sleep(1300);
    $('#tab-models').click();
    await sleep(200);
    $('#tab-topology').click();
    await sleep(500);
    const side = $('#topo-side').textContent.replace(/\s+/g, ' ');
    ok("a model this machine cannot hold says so, not \"runs the full model\"; and the ring says the same thing",
      (/Does not fit on this machine/.test(side) && !/Runs the full model/.test(side))
      && (/does not fit/.test($('#topo-graph').textContent)),
      (side.slice(0, 220)) + " | " + (rings().map((r) => ((r.querySelector('.topo-role') || {}).textContent || '')).join(' | ')));
    fixture.host = savedHost;
    await sleep(1300);
    $('#tab-models').click();
    await sleep(200);
    $('#tab-topology').click();
    await sleep(500);
  }

  $('#tab-topology').click();
  await sleep(600);

  $('#tab-topology').click();
  await sleep(400);
  $('#canvas').focus();
  doc.dispatchEvent(new win.KeyboardEvent('keydown', { key: '/', bubbles: true }));
  await sleep(400);

  {
    const total = $$('#req-table tbody tr').length;
    const input = $('#search');
    input.value = 'messages';
    input.dispatchEvent(new win.Event('input', { bubbles: true }));
    await sleep(300);
    const narrowed = $$('#req-table tbody tr').length;
    input.value = '';
    input.dispatchEvent(new win.Event('input', { bubbles: true }));
    await sleep(300);
    const errBox = $('#filter-errors');
    errBox.checked = true;
    errBox.dispatchEvent(new win.Event('change', { bubbles: true }));
    await sleep(300);
    errBox.checked = false;
    errBox.dispatchEvent(new win.Event('change', { bubbles: true }));
    await sleep(300);
  }

  {
    const saved = fixture.state;
    const base = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'state.json'), 'utf8'));
    const baseMetrics = base.engine.metrics;
    const kept = (baseMetrics.recent || []).slice(-1);
    const metrics = Object.assign({}, baseMetrics, {
      recent: kept,
      requestsTotal: (baseMetrics.requestsTotal || 0) + 1,
    });
    fixture.state = Object.assign({}, base,
      { engine: Object.assign({}, base.engine, { metrics }) });
    await sleep(1500);
    $('#tab-requests').click();
    await sleep(500);
    let stored = '';
    for (let i = 0; i < win.localStorage.length; i++) {
      const key = win.localStorage.key(i);
      if (key && key.indexOf('jucee-requests-') === 0) stored += win.localStorage.getItem(key) || '';
    }
    fixture.state = saved;
    await sleep(1300);
  }

  {
    const savedHost = fixture.host;
    fixture.host = Object.assign({}, savedHost, { interfaces: [
      { name: 'lo0', ipv4: '127.0.0.1', up: true, loopback: true },
      { name: 'en0', ipv4: '192.168.1.20', up: true, loopback: false, kind: 'wifi' }] });
    $('#tab-topology').click();
    await sleep(1300);
    const fold = $('.topo-side .side-more');
    if (fold) fold.open = true;
    const text = fold ? fold.textContent.replace(/\s+/g, ' ') : '';
    ok("a machine's network addresses are in its details, loopback left out",
      /Wi-Fi \(en0\) ?192\.168\.1\.20/.test(text) && !/127\.0\.0\.1/.test(text), text.slice(0, 240));
    if (fold) fold.open = false;
    fixture.host = savedHost;
    await sleep(1300);
  }
  {
    const cards = $$('#topo-graph .topo-node').map((n) => ({
      title: ((n.querySelector('title') || {}).textContent) || '',
      role: ((n.querySelector('.topo-role') || {}).textContent) || '' }));
    const launch = cards.filter((c) => c.role && !/this run|leads it/.test(c.title));
    ok("a machine's hover title says what its card says, and names one leader at most",
      launch.length > 0 && launch.every((c) => c.title.includes(' · ' + c.role))
        && cards.filter((c) => /leads this launch/.test(c.title)).length <= 1,
      cards.map((c) => c.title + ' | ' + c.role).join(' / ').slice(0, 400));
  }
  $('#tab-topology').click();
  await sleep(400);

  {
    const savedPeers = fixture.peers;
    const wasState = fixture.state;
    const base = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'state.json'), 'utf8'));
    const SELF = 'c3db55a17267f12d';
    const machine = (name, id, host) => ({
      name, nodeId: id, host, port: 8000, model: null, seenSecondsAgo: 1, self: false,
      offline: false,
      probe: { answered: true, cors: true, pull: null, rttMs: 2.5,
               supervisor: { host: { memoryAvailableBytes: 64 * 1024 ** 3,
                                     memoryPhysicalBytes: 128 * 1024 ** 3,
                                     gpuBudgetBytes: 96 * 1024 ** 3 } } },
    });
    const A = machine('Alpha', 'aaaaaaa1aaaaaaa1', 'alpha.local');
    const B = machine('Bravo', 'bbbbbbb2bbbbbbb2', 'bravo.local');
    const wired = [
      { a: SELF, b: A.nodeId, answered: true, rttMs: 2.5, from: 'self' },
      { a: SELF, b: B.nodeId, answered: true, rttMs: 2.5, from: 'self' },
      { a: A.nodeId, b: B.nodeId, answered: true, rttMs: 2.5, from: A.nodeId },
    ];
    fixture.state = Object.assign({}, base, {
      seq: (base.seq || 0) + 7000,
      topology: Object.assign({}, base.topology, { nodes: [SELF], connections: {} }),
    });
    fixture.peers = Object.assign({}, savedPeers, {
      peers: [{ name: 'this machine', nodeId: SELF, host: 'localhost', port: 8000,
                model: null, seenSecondsAgo: 0, self: true, offline: false, probe: null },
              A, B],
      links: wired,
    });
    setPlacement('tensor');
    await sleep(1400);
    const meshLinks = () => $$('#topo-graph .topo-link');
    ok("three machines is three rings; tensor draws a link for every pair, with nothing asked first; and the plan says the mesh is what it is doing",
      (rings().length === 3)
      && (meshLinks().length === 3 && meshLinks().every((l) => l.classList.contains('is-act')))
      && (/Splits every layer 3 ways/.test($('#topo-plan').textContent)
      && !/not connected/.test($('#topo-plan').textContent)),
      (String(rings().length)) + " | " + (meshLinks().map((l) => l.getAttribute('class')).join(' | ')) + " | " + ($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 180)));
    const engineState = (transport) => Object.assign({}, fixture.state, {
      seq: (fixture.state.seq || 0) + 1,
      topology: Object.assign({}, fixture.state.topology, {
        connections: { [SELF]: { [A.nodeId]: [Object.assign({ transport },
          transport === 'rdma' ? { sourceRdmaIface: 'rdma_en1' } : {})] } },
      }),
      engine: Object.assign({}, fixture.state.engine || {}, {
        tp: { enabled: true, failed: false, transport, rdmaDevice: transport === 'rdma' ? 'rdma_en1' : null,
              linkLayer: transport === 'rdma' ? 'Thunderbolt' : null,
              linkGbps: transport === 'rdma' ? 80 : null, fallback: null },
      }),
    });
    const linkTexts = () => $$('#topo-graph .topo-link-label').map((t) => t.getAttribute('aria-label') || t.textContent);
    fixture.state = engineState('rdma');
    await sleep(1400);
    ok("a running tensor link says its cable, RDMA and the port\\'s own rate; and not the home network\\'s round trip; and no line names the strategy",
      (linkTexts().includes('Thunderbolt \u00b7 RDMA \u00b7 80 Gb/s'))
      && (!linkTexts().some((t) => /RDMA/.test(t) && /ms/.test(t)))
      && (!linkTexts().some((t) => /tensor|pipeline/.test(t))),
      (linkTexts().join(' | ')) + " | " + (linkTexts().join(' | ')) + " | " + (linkTexts().join(' | ')));
    fixture.state = engineState('tcp');
    await sleep(1400);
    ok('a tensor link that fell back to TCP says so, with no rate it did not measure',
      linkTexts().includes('TCP'), linkTexts().join(' | '));
    fixture.state = Object.assign({}, fixture.state, {
      seq: (fixture.state.seq || 0) + 1,
      topology: Object.assign({}, fixture.state.topology, {
        connections: { [SELF]: { [A.nodeId]: [{ transport: 'tcp', pipeline: true,
          via: 'en3', port: 'Thunderbolt 3' }] } },
      }),
      engine: Object.assign({}, fixture.state.engine || {}, { tp: null }),
    });
    await sleep(1400);
    const pipeTcp = linkTexts();
    fixture.state = Object.assign({}, fixture.state, {
      seq: (fixture.state.seq || 0) + 1,
      topology: Object.assign({}, fixture.state.topology, {
        connections: { [SELF]: { [A.nodeId]: [{ transport: 'rdma', pipeline: true,
          via: 'en3', port: 'Thunderbolt 3', cables: 1 }] } },
      }),
    });
    await sleep(1400);
    ok("a running pipeline link says the kind of port its handoff runs over and how the handoff travels, TCP or RDMA, not its socket number (+1 more)",
      (pipeTcp.includes('Thunderbolt \u00b7 TCP'))
      && (linkTexts().includes('Thunderbolt \u00b7 RDMA'))
      && (!pipeTcp.concat(linkTexts()).some((t) => /^Thunderbolt/.test(t) && /(ms|b\/s|pipeline)/.test(t))),
      (pipeTcp.join(' | ')) + " | " + (linkTexts().join(' | ')));
    {
      const keptHost = fixture.host;
      const keptPeers = fixture.peers;
      const tb = (name, ipv4) => ({ name, ipv4, prefix: 16, up: true, loopback: false,
                                    speedBps: 80e9, kind: 'thunderbolt' });
      fixture.host = { interfaces: [tb('en1', '169.254.53.108'), tb('en2', '169.254.68.241')] };
      const cabledA = Object.assign({}, A, {
        cables: [{ via: 'en1', addr: '169.254.219.32' }, { via: 'en2', addr: '169.254.137.19' }],
        probe: Object.assign({}, A.probe, { supervisor: { role: 'supervisor',
          node: { friendlyName: A.name }, host: Object.assign({},
          A.probe.supervisor.host, { interfaces: [tb('en5', '169.254.219.32'), tb('en6', '169.254.137.19')] }) } }),
      });
      fixture.peers = Object.assign({}, keptPeers, {
        peers: keptPeers.peers.map((p) => (p.nodeId === A.nodeId ? cabledA : p)),
      });
      const runWith = (tp, connections) => Object.assign({}, fixture.state, {
        seq: (fixture.state.seq || 0) + 1,
        topology: Object.assign({}, fixture.state.topology, { connections }),
        engine: Object.assign({}, fixture.state.engine || {}, { tp }),
      });
      const strands = () => $$('#topo-graph .topo-cables .topo-link');
      const cableRowsText = () => ($('#topo-side .lk-cables') || { textContent: '' }).textContent;
      fixture.state = runWith(null, {});
      await sleep(1500);
      ok("two cables between two machines are two strands, and the label says the count once (+2 more)",
        (strands().length === 2
        && linkTexts().includes('2 \u00d7 Thunderbolt \u00b7 80 Gb/s each \u00b7 2.5 ms'))
        && (/en1 \u21c4 en5\s*80 Gb\/s/.test(cableRowsText()) && /en2 \u21c4 en6\s*80 Gb\/s/.test(cableRowsText()))
        && (linkTexts().length === 3 && linkTexts().filter((t) => /Thunderbolt/.test(t)).length === 1),
        (strands().length + ' strands | ' + linkTexts().join(' | ')) + " | " + (cableRowsText()) + " | " + (linkTexts().join(' | ')));
      const tpOn = (cables, unused) => ({ enabled: true, failed: false, transport: 'rdma',
        rdmaDevice: 'rdma_en1', linkLayer: 'Thunderbolt', linkGbps: 80, fallback: null,
        cables, cablesUnused: unused });
      const cable0 = { rank: 0, peerRank: 1, cable: 0, device: 'rdma_en1', mine: '169.254.53.108',
                       peer: '169.254.219.32', linkLayer: 'Thunderbolt', linkGbps: 80 };
      const cable1 = { rank: 0, peerRank: 1, cable: 1, device: 'rdma_en2', mine: '169.254.68.241',
                       peer: '169.254.137.19', linkLayer: 'Thunderbolt', linkGbps: 80 };
      const tensorConn = { [SELF]: { [A.nodeId]: [{ transport: 'rdma', sourceRdmaIface: 'rdma_en1' }] } };
      fixture.state = runWith(tpOn([cable0, cable1], []), tensorConn);
      await sleep(1500);
      const axes = $$('#topo-graph .topo-cables-axis');
      ok("a tensor run on both cables says so once, each rate once and not their sum; and both strands carry the run, with no arrowhead between cards",
        (linkTexts().includes('2 \u00d7 Thunderbolt \u00b7 RDMA \u00b7 80 Gb/s each')
        && !linkTexts().some((t) => /160/.test(t)))
        && (strands().length === 2 && strands().every((l) => l.classList.contains('is-act'))
        && strands().every((l) => !l.getAttribute('marker-end'))
        && axes.every((x) => !x.getAttribute('marker-end') && !x.getAttribute('marker-start'))),
        (linkTexts().join(' | ')) + " | " + (strands().map((l) => l.getAttribute('class')).join(' | ') + ' | ' + axes.length + ' axes'));
      const wrongPeers = fixture.peers;
      fixture.peers = Object.assign({}, wrongPeers, {
        peers: wrongPeers.peers.map((p) => (p.nodeId === A.nodeId
          ? Object.assign({}, p, { cables: [{ via: 'en1', addr: '169.254.137.19' }] }) : p)),
      });
      fixture.state = runWith(tpOn([cable0, cable1], []), tensorConn);
      await sleep(1500);
      ok('a run on two cables is two strands even when the idle reading named one, wrongly',
        strands().length === 2 && strands().every((l) => l.classList.contains('is-act'))
        && linkTexts().includes('2 \u00d7 Thunderbolt \u00b7 RDMA \u00b7 80 Gb/s each'),
        strands().length + ' strands | ' + linkTexts().join(' | '));
      fixture.peers = wrongPeers;
      const left = { rank: 0, peerRank: 1, cable: 1, found: null, mine: '169.254.68.241',
                     why: 'port 169.254.68.241 has no open device' };
      fixture.state = runWith(tpOn([cable0], [left]), tensorConn);
      await sleep(1500);
      const warn = $$('#topo-graph .topo-link-label.is-warn').map((t) => t.getAttribute('aria-label') || t.textContent);
      ok("a run that left a cable says how many of them it is on, as a warning (+2 more)",
        (warn.includes('Thunderbolt \u00b7 RDMA \u00b7 80 Gb/s \u00b7 1 of 2 cables'))
        && (strands().length === 2 && strands().filter((l) => l.classList.contains('is-act')).length === 1
        && strands().filter((l) => l.classList.contains('is-dim')).length === 1)
        && (($('#topo-side .lk-cable-why') || { textContent: '' }).textContent === left.why),
        (linkTexts().join(' | ')) + " | " + (strands().map((l) => l.getAttribute('class')).join(' | ')) + " | " + (cableRowsText()));
      fixture.state = runWith(null, { [SELF]: { [A.nodeId]: [{ transport: 'tcp', pipeline: true,
        via: 'en1', port: 'Thunderbolt 1' }] } });
      await sleep(1500);
      const tcpPipe = linkTexts().includes('Thunderbolt \u00b7 TCP') && !$$('#topo-graph .topo-link-label.is-warn').length
        && strands().filter((l) => l.classList.contains('is-act')).length === 1
        && strands().filter((l) => l.classList.contains('is-dim')).length === 1;
      const tcpPipeSaid = linkTexts().join(' | ') + ' | ' + strands().map((l) => l.getAttribute('class')).join(' | ');
      fixture.state = runWith(null, { [SELF]: { [A.nodeId]: [{ transport: 'rdma', pipeline: true,
        via: 'en1', port: 'Thunderbolt 1', cables: 2 }] } });
      await sleep(1500);
      ok('a pipeline is on the cable its handoff goes over, its other cable spare and not short; over RDMA it is on every cable the engine striped',
        tcpPipe && strands().filter((l) => l.classList.contains('is-act')).length === 2
        && !$$('#topo-graph .topo-link-label.is-warn').length,
        tcpPipeSaid + ' | ' + linkTexts().join(' | ') + ' | ' + strands().map((l) => l.getAttribute('class')).join(' | '));
      fixture.host = keptHost;
      fixture.peers = keptPeers;
    }
    fixture.state = Object.assign({}, fixture.state, {
      seq: (fixture.state.seq || 0) + 1,
      topology: Object.assign({}, fixture.state.topology, { connections: {} }),
      engine: Object.assign({}, fixture.state.engine || {}, { tp: null }),
    });
    await sleep(1400);
    {
      const ringOf = (id) => win.document.querySelector(
        '#topo-graph .topo-node[data-node="' + id + '"]');
      const lead = ringOf('c3db55a17267f12d');
      const member = ringOf(A.nodeId);
      ok('with every machine in the plan, the ones that take part are marked',
        !!lead && lead.classList.contains('is-selected') && !lead.classList.contains('is-member')
        && !!member && member.classList.contains('is-member') && !member.classList.contains('is-out'),
        (lead ? lead.getAttribute('class') : 'no lead') + ' | '
          + (member ? member.getAttribute('class') : 'no member'));
      {
        const smallHost = fixture.host;
        const keptPeers = fixture.peers;
        const shrink = (p) => Object.assign({}, p, {
          probe: Object.assign({}, p.probe, {
            supervisor: { host: { memoryAvailableBytes: 20000000000,
                                  memoryPhysicalBytes: 24000000000,
                                  gpuBudgetBytes: 20000000000 } } }),
        });
        fixture.host = { memoryAvailableBytes: 30000000000,
                         memoryPhysicalBytes: 34359738368,
                         gpuBudgetBytes: 28000000000 };
        fixture.peers = Object.assign({}, keptPeers, {
          peers: keptPeers.peers.map((p) => (p.self ? p : shrink(p))),
        });
        setPlacement('pipeline');
        await sleep(1500);
        ok('a pipeline split the estimate calls short is warned about, not refused',
          !!$('#topo-plan .plan-band.is-warn') && /for \d+ layers; it can hold/.test($('#topo-plan').textContent)
          && $('#model-launch').disabled === false,
          $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 200) + ' | '
            + $('#model-launch').title);
        fixture.host = smallHost;
        fixture.peers = keptPeers;
        await sleep(1300);
        {
          const handoff = $$('#topo-graph .topo-link-label')
            .map((t) => t.getAttribute('aria-label') || t.textContent);
        }
      }

      {
        const mineHost = fixture.host;
        const minePeers = fixture.peers;
        const savedModels = fixture.models;
        const glm53 = {
          id: 'glm53-flash', model: '/Volumes/Models/gguf/GLM-5.3-Flash-Q4.gguf',
          ctx: 65536, vision: null, mtpModel: null, mtpDraft: 0, prefillChunk: 0,
          batchedSession: 0, threads: 0, mtp: false, dspark: false, warmWeights: false,
          ssdStreaming: false, ssdStreamingCacheExperts: null, ssdStreamingFullLayers: '0',
          running: false,
          gguf: { readable: true, arch: 'glm5-next', name: 'GLM 5.3 Flash',
                  blockCount: 45, contextLength: 262144, tensorCount: 492,
                  fileBytes: 45000000000, ds4Family: true, detail: null },
        };
        const glm53Tiny = Object.assign({}, glm53, {
          id: 'glm53-tiny',
          gguf: Object.assign({}, glm53.gguf,
            { name: 'GLM Tiny', blockCount: 2, tensorCount: 12, fileBytes: 4000000000 }),
        });
        fixture.models = Object.assign({}, savedModels,
          { models: [glm53, glm53Tiny].concat(savedModels.models) });
        const sized = (p, host) => Object.assign({}, p, {
          probe: Object.assign({}, p.probe, { supervisor: { host } }),
        });
        const laptop = { memoryAvailableBytes: 8000000000, memoryPhysicalBytes: 18000000000,
                         gpuBudgetBytes: 12000000000 };
        const mini = { memoryAvailableBytes: 16000000000, memoryPhysicalBytes: 32000000000,
                       gpuBudgetBytes: 24000000000 };
        const studio = { memoryAvailableBytes: 50000000000, memoryPhysicalBytes: 64000000000,
                         gpuBudgetBytes: 48000000000 };
        const planPeers = (alphaHost, bravoHost) => Object.assign({}, minePeers, {
          peers: [minePeers.peers[0], sized(A, alphaHost), sized(B, bravoHost)],
        });
        fixture.host = laptop;
        fixture.peers = planPeers(mini, studio);
        const chosenSeg = () => (($('#placement [data-placement][aria-checked="true"]') || {}).dataset || {}).placement;
        const asPlan = async (mode) => {
          setPlacement(mode);
          const home = $$('#topo-graph .topo-node')
            .find((g) => g.dataset.node !== A.nodeId && g.dataset.node !== B.nodeId);
          if (home) pressToLead(win, home);
          await sleep(1400);
        };
        $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(600);
        const glmRow = $$('#model-picker-list .picker-row')
          .find((r) => r.dataset.id === 'glm53-flash');
        if (glmRow) glmRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(1400);
        {
          const plan = $('#topo-plan').textContent.replace(/\s+/g, ' ');
          ok('a model one machine holds starts on Single, led by that machine',
            chosenSeg() === 'single' && /Single on Bravo/.test(plan)
            && $('#model-launch').disabled === false,
            chosenSeg() + ' | ' + plan.slice(0, 200));
        }
        await asPlan('pipeline');
        {
          const mem = $('#topo-plan .plan-mem');
          const memText = mem ? mem.textContent.replace(/\s+/g, ' ') : '';
          const freeText = (($('#topo-plan .plan-free') || {}).textContent || '').replace(/\s+/g, ' ');
          const legend = mem ? $$('#topo-plan .plan-mem-seg > .reveal-pop').map((x) => x.textContent) : [];
          const starts = legend.map((t) => +((/layers (\d+)\u2013/.exec(t) || [])[1]));
          {
            const band = $('#topo-plan .plan-band');
            ok('a launch that will run is marked ready in the band',
              !!band
              && (band.classList.contains('is-ok') || band.classList.contains('is-warn')),
              band ? band.className + ' ' + band.textContent.slice(0, 120) : 'no band');
          }
          ok('a split says the GPU memory its machines have together, and each one\u2019s share of it',
            !!mem && /[\d.]+ GiB free of [\d.]+ GiB for the GPU/.test(freeText)
            && mem.querySelectorAll('.plan-mem-bar .plan-mem-seg').length === 3
            && legend.length === 3 && legend.every((t) => /layers \d+\u2013\d+ \u00b7 [\d.]+ \/ [\d.]+ GiB/.test(t))
            && starts.every((v, i) => i === 0 || v > starts[i - 1])
            && !!mem.querySelector('.sr-only') && /Splits 45 layers/.test(mem.querySelector('.sr-only').textContent)
            && !$$('#topo-plan .plan-msg').some((m) => /Splits 45 layers/.test(m.textContent)),
            freeText + ' | ' + legend.join(' | '));
          fixture.kvMemCache = '16GB';
          await sleep(1400);
          {
            const cacheSegs = $$('#topo-plan .plan-mem-bar .plan-mem-cache');
            const cacheLegend = $$('#topo-plan .plan-mem-legend > span').map((x) => x.textContent)
              .filter((t) => /KV cache in RAM/.test(t));
            const free2 = (($('#topo-plan .plan-free') || {}).textContent || '').replace(/\s+/g, ' ');
            ok('a pipeline\u2019s leader counts its KV cache in RAM on the bar, once',
              cacheSegs.length === 1 && cacheLegend.length === 1
              && /KV cache in RAM · up to 16 GiB, on the leader/.test(cacheLegend[0])
              && /free of [\d.]+ GiB$/.test(free2) && !/for the GPU/.test(free2),
              cacheSegs.length + ' | ' + cacheLegend.join(' | ') + ' | ' + free2);
          }
          setPlacement('tensor');
          await sleep(1400);
          ok('and a tensor run counts it once, on the leader',
            $$('#topo-plan .plan-mem-cache').length === 1, (($('#topo-plan .plan-mem') || {}).textContent || '').slice(0, 160));
          fixture.kvMemCache = null;
          await asPlan('pipeline');
          setPlacement('single');
          await sleep(900);
          ok('and a Single plan draws no such row', !$('#topo-plan .plan-mem'),
            ($('#topo-plan .plan-mem') || { textContent: '' }).textContent.slice(0, 80));
          await asPlan('pipeline');
        }
        const spread = $('#topo-plan').textContent.replace(/\s+/g, ' ');
        ok('the spread gives every machine in the plan its share, tail to the roomiest',
          /Splits 45 layers into 3 stages \(10 \/ 17 \/ 18\)/.test(spread)
          && !/(44 \/ 1|44:1|45:output)/.test(spread)
          && $('#model-launch').disabled === false,
          spread.slice(0, 260) + ' | ' + $('#model-launch').title);

        fixture.peers = planPeers(
          { memoryAvailableBytes: 1000000000, memoryPhysicalBytes: 1200000000,
            gpuBudgetBytes: 1100000000 }, studio);
        await sleep(1400);
        const estimated = $('#topo-plan').textContent.replace(/\s+/g, ' ');
        ok('a pipeline with only estimated memory figures warns but keeps a launch plan',
          /needs .* layers/.test(estimated) && $('#model-launch').disabled === false,
          estimated.slice(0, 260));
        const measuredGlm = Object.assign({}, glm53, { gguf: Object.assign({}, glm53.gguf, {
          layerBytes: Array(45).fill(1200000000), layerPayloadMin: Array(45).fill(1200000000),
          embedPayloadBytes: 0, headPayloadMin: 0, embedHeadOverlapBytes: 0,
        }) });
        fixture.models = Object.assign({}, savedModels,
          { models: [measuredGlm, glm53Tiny].concat(savedModels.models) });
        await sleep(1400);
        {
          const band = $('#topo-plan .plan-band');
          ok('a launch that will not run says so first, in a band with its reason',
            !!band && band === $('#topo-plan .plan').firstElementChild
            && band.classList.contains('is-bad')
            && /Pipeline needs more memory than these Macs can hold/.test(band.textContent)
            && !$$('#topo-plan .plan-msg').some((m) => /Pipeline needs more memory than these Macs can hold/.test(m.textContent))
            && $('#model-launch').disabled === true,
            band ? band.textContent.slice(0, 200) : 'no band');
        }
        fixture.models = Object.assign({}, savedModels,
          { models: [glm53, glm53Tiny].concat(savedModels.models) });

        fixture.peers = planPeers(mini, studio);
        $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(600);
        const tinyRow = $$('#model-picker-list .picker-row')
          .find((r) => r.dataset.id === 'glm53-tiny');
        if (tinyRow) tinyRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(1400);
        ok("a model that fits here starts on Single with no benchmark saying otherwise (+1 more)",
          (chosenSeg() === 'single')
          && (/Single on Bravo/.test($('#topo-plan').textContent)),
          (chosenSeg()) + " | " + ($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 160)));
        {
          const unstreamed = fixture.models;
          fixture.models = Object.assign({}, unstreamed, {
            models: unstreamed.models.map((row) => row.id === 'glm53-tiny'
              ? Object.assign({}, row, { ssdStreaming: true }) : row),
          });
          await asPlan('pipeline');
          const structural = $('#topo-plan .plan-band');
          ok('streaming cannot hide a pipeline with more machines than layers',
            chosenSeg() === 'pipeline' && !!structural && structural.classList.contains('is-bad')
            && /at least one layer/.test(structural.textContent) && $('#model-launch').disabled === true,
            structural ? structural.textContent : 'no band');
          fixture.models = unstreamed;
          await asPlan('single');
        }
        {
          const savedBench = fixture.benchResults;
          const result = (id, strategy, machines, tps) => ({
            id, startedAt: 1792000000 + id.length, finishedAt: 1792000100, status: 'done', error: null,
            modelId: 'glm53-tiny', blend: null, strategy, leader: 'this machine', machines,
            performance: [1000, 4000].map((target) => ({ target, trial: 1, tokensPerSecond: tps })),
            intelligence: [] });
          const pickTiny = async () => {
            $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(600);
            const r = $$('#model-picker-list .picker-row').find((x) => x.dataset.id === 'glm53-tiny');
            if (r) r.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(1400);
          };
          await asPlan('single');
          fixture.benchResults = [
            result('t-single', 'single', ['Bravo'], 40),
            result('t-tensor', 'tensor', ['this machine', 'Alpha', 'Bravo'], 55)];
          await pickTiny();
          const tensorPlan = $('#topo-plan').textContent.replace(/\s+/g, ' ');
          ok('a model the pair measured faster as a tensor split starts on Tensor',
            chosenSeg() === 'tensor', chosenSeg() + ' | ' + tensorPlan.slice(0, 200));
          await asPlan('single');
          fixture.benchResults = [
            result('t-single', 'single', ['Bravo'], 55),
            result('t-tensor', 'tensor', ['this machine', 'Alpha', 'Bravo'], 40)];
          await pickTiny();
          ok('and one measured slower as a split stays on Single', chosenSeg() === 'single', chosenSeg());
          fixture.benchResults = savedBench;
        }
        await asPlan('pipeline');
        const tiny = $('#topo-plan').textContent.replace(/\s+/g, ' ');
        ok('more machines than layers is refused too',
          !!$('#topo-plan').querySelector('.plan-band.is-bad')
          && $('#model-launch').disabled === true,
          tiny.slice(0, 260) + ' | ' + $('#model-launch').title);

        $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(600);
        const againRow = $$('#model-picker-list .picker-row')
          .find((r) => r.dataset.id === 'glm53-flash');
        if (againRow) againRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(900);
        await asPlan('pipeline');
        fixture.peers = planPeers(mini, {
          memoryAvailableBytes: 50000000000, memoryPhysicalBytes: 64000000000,
          gpuBudgetBytes: 30000000000 });
        await sleep(1400);
        const sizedSplit = $('#topo-plan').textContent.replace(/\s+/g, ' ');
        ok('a tail that cannot hold the remainder hands layers back, not a warning',
          /Splits 45 layers into 3 stages \(10 \/ 20 \/ 15\), each stage sized to what its machine can hold/.test(sizedSplit)
          && !!$('#topo-plan').querySelector('.plan-band.is-ok')
          && $('#model-launch').disabled === false,
          sizedSplit.slice(0, 300) + ' | ' + $('#model-launch').title);

        const glm53Heavy = Object.assign({}, glm53, {
          id: 'glm53-heavy',
          gguf: Object.assign({}, glm53.gguf,
            { name: 'GLM Heavy', fileBytes: 90000000000 }),
        });
        fixture.models = Object.assign({}, savedModels,
          { models: [glm53Heavy].concat(savedModels.models) });
        await sleep(1200);
        $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(600);
        const heavyRow = $$('#model-picker-list .picker-row')
          .find((r) => r.dataset.id === 'glm53-heavy');
        if (heavyRow) heavyRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(900);
        await asPlan('pipeline');
        const heavy = $('#topo-plan').textContent.replace(/\s+/g, ' ');
        const shortRows = [...heavy.matchAll(/([\w-]+) needs ([\d.]+) GiB for (\d+) layers; it can hold ([\d.]+) GiB/g)]
          .map((m) => ({ name: m[1], need: +m[2], layers: +m[3], room: +m[4] }));
        const byRoom = shortRows.slice().sort((a, b) => a.room - b.room);
        const excesses = shortRows.map((r) => r.need - r.room);
        ok('a plan no sizing covers shares the load by what each machine holds, and warns, not refuses',
          /Splits 45 layers into 3 stages \(\d+ \/ \d+ \/ \d+\), in proportion to what each machine can hold/.test(heavy)
          && !/15 \/ 15 \/ 15/.test(heavy)
          && shortRows.length === 3
          && byRoom[0].need < byRoom[1].need && byRoom[1].need < byRoom[2].need
          && Math.max(...excesses) - Math.min(...excesses) < 4
          && $('#model-launch').disabled === false,
          heavy.slice(0, 300) + ' | ' + $('#model-launch').title);

        {
          const glm53Giant = Object.assign({}, glm53, {
            id: 'glm53-giant',
            gguf: Object.assign({}, glm53.gguf,
              { name: 'GLM Giant', blockCount: 2, tensorCount: 12, fileBytes: 200000000000 }),
          });
          fixture.models = Object.assign({}, savedModels,
            { models: [glm53Heavy, glm53Giant].concat(savedModels.models) });
          setPlacement('single');
          await sleep(1200);
          if ($('#model-picker').hidden) {
            $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
          }
          await sleep(1400);
          const rowOf = (id) => $$('#model-picker-list .picker-row').find((r) => r.dataset.id === id);
          const marks = () => $$('#model-picker-list .picker-row')
            .map((r) => r.dataset.id + (r.classList.contains('is-unrunnable') ? ' red' : '')).join(', ');
          const red = (id) => !!rowOf(id) && rowOf(id).classList.contains('is-unrunnable');
          const openPicker = async () => {
            if ($('#model-picker').hidden) {
              $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            }
            await sleep(1400);
          };
          const reopenPicker = async (change) => {
            if (!$('#model-picker').hidden) {
              $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            }
            if (change) change();
            await sleep(1200);
            $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
          };
          await reopenPicker();
          const singleSeg = chosenSeg();
          const singleRed = red('glm53-heavy') && red('glm53-giant')
            && rowOf('glm53-heavy')?.querySelector('.state-dot')?.textContent === "won't run";
          const singleMarks = marks();
          await reopenPicker(() => setPlacement('pipeline'));
          const pipeSeg = chosenSeg();
          const pipeRed = !red('glm53-heavy') && red('glm53-giant');
          const pipeMarks = marks();
          setPlacement('single');
          await sleep(1200);
          await openPicker();
          ok("the picker's red follows the lit strategy the moment it opens: under Single a model no machine holds alone is red, under Pipeline the one a pipeline places is not, and one nothing places stays red",
            singleSeg === 'single' && singleRed && pipeSeg === 'pipeline' && pipeRed,
            singleSeg + ' | ' + singleMarks + ' || ' + pipeSeg + ' | ' + pipeMarks);

          {
            const savedModelsAuto = fixture.models;
            const glm53Cluster = Object.assign({}, glm53, {
              id: 'glm53-cluster',
              gguf: Object.assign({}, glm53.gguf,
                { name: 'GLM Cluster', fileBytes: 45000000000, residentBytes: 45000000000 }),
            });
            fixture.models = Object.assign({}, savedModelsAuto,
              { models: [glm53Tiny, glm53Cluster, glm53Giant].concat(savedModels.models) });
            await sleep(1200);
            if ($('#model-picker').hidden) {
              $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
              await sleep(600);
            }
            const tinyAutoRow = rowOf('glm53-tiny');
            if (tinyAutoRow) tinyAutoRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(1600);
            await openPicker();
            const autoClusterNotRed = !red('glm53-cluster');
            const autoGiantStillRed = red('glm53-giant');
            const autoMarks = marks();
            $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(400);
            const singleBtn = $('#placement [data-placement="single"]');
            if (singleBtn) singleBtn.click();
            await sleep(1200);
            await openPicker();
            const explicitSingleRed = red('glm53-cluster') && red('glm53-giant');
            const explicitSingleMarks = marks();
            ok('under Auto (even when the current model uses Single), the picker evaluates each model by its auto-selected strategy so cluster models are not falsely red, while explicit Single still flags them red',
              autoClusterNotRed && autoGiantStillRed && explicitSingleRed,
              'auto=' + autoMarks + ' || explicitSingle=' + explicitSingleMarks);
            fixture.models = savedModelsAuto;
            setPlacement('single');
            await sleep(1200);
            await openPicker();
          }

          {
            const savedCatStream = fixture.catalog;
            const savedBuildStream = fixture.localBuild;
            const savedModelsStream = fixture.models;
            const savedHostStream = fixture.host;
            const savedPeersStream = fixture.peers;
            const streamGib = 1073741824;
            fixture.host = {
              memoryAvailableBytes: 100 * streamGib, memoryPhysicalBytes: 128 * streamGib,
              gpuBudgetBytes: 96 * streamGib,
            };
            fixture.peers = planPeers(
              { memoryAvailableBytes: 50 * streamGib, memoryPhysicalBytes: 64 * streamGib, gpuBudgetBytes: 48 * streamGib },
              { memoryAvailableBytes: 220 * streamGib, memoryPhysicalBytes: 256 * streamGib, gpuBudgetBytes: 210 * streamGib }
            );
            const museStreamRow = Object.assign({}, glm53Giant, {
              id: 'muse-spark-mxfp4',
              onDisk: false,
              ssdStreaming: false,
              streamsOffered: true,
              holders: [{ nodeId: B.nodeId, name: B.name || 'Bravo' }],
              gguf: Object.assign({}, glm53Giant.gguf, {
                name: 'Muse Spark Open', fileBytes: 429 * streamGib, residentBytes: 429 * streamGib,
              }),
            });
            const museTooBigRow = Object.assign({}, museStreamRow, {
              id: 'muse-spark-512stream',
            });
            const museSmallHolderRow = Object.assign({}, museStreamRow, {
              id: 'muse-spark-small-holder',
              holders: [{ nodeId: A.nodeId, name: A.name || 'Alpha' }],
            });
            const museOfflineHolderRow = Object.assign({}, museStreamRow, {
              id: 'muse-spark-offline-holder',
              holders: [{ nodeId: 'offline-peer-id', name: 'Offline Mac' }],
            });
            fixture.catalog = Object.assign({}, savedCatStream, {
              items: (savedCatStream.items || []).concat([
                {
                  id: 'muse-spark-mxfp4', packageName: 'Muse Spark Open', quant: 'MXFP4',
                  label: 'Muse Spark Open MXFP4', size: '429.29 GiB',
                  memory: '512 GB, or 128 GB + SSD streaming',
                  runnable: true, present: false,
                  residentBytes: 429 * streamGib, fileBytes: 429 * streamGib,
                },
                {
                  id: 'muse-spark-512stream', packageName: 'Muse Spark Open', quant: 'Pure',
                  label: 'Muse Spark Open 512', size: '429.29 GiB',
                  memory: '512 GB, or 512 GB + SSD streaming',
                  runnable: true, present: false,
                  residentBytes: 429 * streamGib, fileBytes: 429 * streamGib,
                },
                {
                  id: 'muse-spark-small-holder', packageName: 'Muse Spark Open', quant: 'MXFP4',
                  label: 'Muse Spark Open Small Holder', size: '429.29 GiB',
                  memory: '512 GB, or 128 GB + SSD streaming',
                  runnable: true, present: false,
                  residentBytes: 429 * streamGib, fileBytes: 429 * streamGib,
                },
                {
                  id: 'muse-spark-offline-holder', packageName: 'Muse Spark Open', quant: 'MXFP4',
                  label: 'Muse Spark Open Offline Holder', size: '429.29 GiB',
                  memory: '512 GB, or 128 GB + SSD streaming',
                  runnable: true, present: false,
                  residentBytes: 429 * streamGib, fileBytes: 429 * streamGib,
                },
              ]),
            });
            fixture.localBuild = Object.assign({}, savedBuildStream || {}, { git: 'picker-ssd-stream-check' });
            fixture.models = Object.assign({}, savedModelsStream, {
              models: [museStreamRow, museTooBigRow, museSmallHolderRow, museOfflineHolderRow]
                .concat(savedModelsStream.models || []),
            });
            await sleep(2400);
            await reopenPicker(() => setPlacement('single'));
            await sleep(1000);
            const streamRowEl = rowOf('muse-spark-mxfp4');
            const streamDotEl = streamRowEl && streamRowEl.querySelector('.state-dot');
            const tooBigRowEl = rowOf('muse-spark-512stream');
            const tooBigDotEl = tooBigRowEl && tooBigRowEl.querySelector('.state-dot');
            const smallHolderRowEl = rowOf('muse-spark-small-holder');
            const smallHolderDotEl = smallHolderRowEl && smallHolderRowEl.querySelector('.state-dot');
            const offlineHolderRowEl = rowOf('muse-spark-offline-holder');
            const offlineHolderDotEl = offlineHolderRowEl && offlineHolderRowEl.querySelector('.state-dot');
            ok('the picker marks an unstreamed catalog model that fits via SSD streaming amber as needs SSD streaming instead of red won\'t run, while keeping non-fitting and offline-holder models red',
              !!streamRowEl && !streamRowEl.classList.contains('is-unrunnable')
              && !!streamDotEl && streamDotEl.dataset.state === 'warn'
              && streamDotEl.textContent === 'needs SSD streaming'
              && !!tooBigRowEl && tooBigRowEl.classList.contains('is-unrunnable')
              && !!tooBigDotEl && tooBigDotEl.dataset.state === 'err'
              && tooBigDotEl.textContent === "won't run"
              && !!smallHolderRowEl && smallHolderRowEl.classList.contains('is-unrunnable')
              && !!smallHolderDotEl && smallHolderDotEl.dataset.state === 'err'
              && smallHolderDotEl.textContent === "won't run"
              && !!offlineHolderRowEl && offlineHolderRowEl.classList.contains('is-unrunnable')
              && !!offlineHolderDotEl && offlineHolderDotEl.dataset.state === 'err'
              && offlineHolderDotEl.textContent === "won't run",
              'stream=' + (streamRowEl && streamRowEl.className) + '/' + (streamDotEl && streamDotEl.textContent)
              + ' | tooBig=' + (tooBigRowEl && tooBigRowEl.className) + '/' + (tooBigDotEl && tooBigDotEl.textContent)
              + ' | smallHolder=' + (smallHolderRowEl && smallHolderRowEl.className) + '/' + (smallHolderDotEl && smallHolderDotEl.textContent)
              + ' | offline=' + (offlineHolderRowEl && offlineHolderRowEl.className) + '/' + (offlineHolderDotEl && offlineHolderDotEl.textContent));

            fixture.host = savedHostStream;
            fixture.peers = savedPeersStream;
            fixture.models = savedModelsStream;
            fixture.catalog = savedCatStream;
            fixture.localBuild = savedBuildStream;
            setPlacement('single');
            await sleep(2400);
            await openPicker();
          }
          {
            const tapRow = rowOf('glm53-giant');
            const ringBefore = $('#topo-graph .topo-node');
            if (tapRow) {
              tapRow.dispatchEvent(new win.Event('touchstart', { bubbles: true }));
              tapRow.dispatchEvent(new win.Event('touchend', { bubbles: true }));
              tapRow.dispatchEvent(new win.MouseEvent('mouseover', { bubbles: true }));
              tapRow.dispatchEvent(new win.MouseEvent('mouseenter', { bubbles: false }));
              tapRow.dispatchEvent(new win.MouseEvent('mousemove', { bubbles: true }));
            }
            await new Promise((r) => setTimeout(r, 1100));
            const ringMouse = $('#topo-graph .topo-node');
            if (tapRow) tapRow.dispatchEvent(new win.MouseEvent('mouseenter', { bubbles: false }));
            if (tapRow) tapRow.dispatchEvent(new win.MouseEvent('mouseleave', { bubbles: false }));
            await sleep(300);
          }
          {
            const toggle = $('#model-picker-toggle');
            if (!$('#model-picker').hidden) toggle.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            if (win.document.activeElement && win.document.activeElement.blur) win.document.activeElement.blur();
            toggle.dispatchEvent(new win.Event('touchstart', { bubbles: true }));
            toggle.dispatchEvent(new win.Event('touchend', { bubbles: true }));
            toggle.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            const tapOpen = !$('#model-picker').hidden;
            const tapFocus = win.document.activeElement;
            toggle.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            ok('a tap that opens the picker leaves the keyboard down: its filter takes no focus',
              tapOpen && tapFocus !== $('#model-picker-search'),
              'open=' + tapOpen + ' focus=' + (tapFocus && (tapFocus.id || tapFocus.tagName)));
          }
          {
            const sheet = fs.readFileSync(path.join(DIR, 'styles.css'), 'utf8');
            const coarse = /@media \(pointer: coarse\)\s*\{([\s\S]*?)\n\}/.exec(sheet);
            const body = coarse ? coarse[1] : '';
          }
          const keptInstance = fixture.instance;
          fixture.instance = Object.assign({}, keptInstance, { state: 'ready', modelId: 'glm53-heavy',
            runId: 'run-tp-heavy', port: 8000, processId: 612, uptimeSeconds: 3, role: 'coordinator',
            tensorParallel: true, layers: null });
          await sleep(1800);
          let planned = {};
          try { planned = JSON.parse(fixture.lastPlan || '{}'); } catch (e) { }
          ok('under a live tensor run with Single stored, the plan refuses in the strategy it was sized under',
            (planned.plan || {}).mode === 'tensor' && planned.placement === 'tensor'
              && !/^Single needs/.test(planned.refusal || ''),
            JSON.stringify({ mode: (planned.plan || {}).mode, placement: planned.placement,
              refusal: planned.refusal }).slice(0, 260));
          fixture.instance = keptInstance;
          await sleep(1200);
          if (!$('#model-picker').hidden) {
            $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
          }
          await sleep(400);
        }

        const uniform = Object.assign({}, glm53, {
          id: 'glm53-measured',
          gguf: Object.assign({}, glm53.gguf, {
            name: 'GLM Measured', fileBytes: 72000000000, residentBytes: 72000000000,
            layerBytes: new Array(45).fill(1600000000),
            embedBytes: 500000000, headBytes: 400000000 }),
        });
        const guessed = Object.assign({}, uniform, {
          id: 'glm53-guessed',
          gguf: Object.assign({}, uniform.gguf, { name: 'GLM Guessed',
            layerBytes: undefined, embedBytes: undefined, headBytes: undefined }),
        });
        fixture.models = Object.assign({}, savedModels,
          { models: [uniform, guessed].concat(savedModels.models) });
        fixture.peers = planPeers(mini, studio);
        await sleep(1200);
        const pickPlan = async (id) => {
          $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
          await sleep(600);
          const r = $$('#model-picker-list .picker-row').find((x) => x.dataset.id === id);
          if (r) r.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
          await sleep(1400);
          return $('#topo-plan').textContent.replace(/\s+/g, ' ');
        };
        const measuredPlan = await pickPlan('glm53-measured');
        ok('a split priced by the file\'s own layers fits where every layer is alike',
          /Splits 45 layers into 3 stages \(\d+ \/ \d+ \/ \d+\), each stage sized to what its machine can hold/.test(measuredPlan)
          && !!$('#topo-plan').querySelector('.plan-band.is-ok')
          && $('#model-launch').disabled === false,
          measuredPlan.slice(0, 300));
        const guessedPlan = await pickPlan('glm53-guessed');
        ok('and the same model unmeasured falls back to the heavy-tail estimate',
          !!$('#topo-plan').querySelector('.plan-band.is-warn') && /in proportion to what each machine can hold/.test(guessedPlan),
          guessedPlan.slice(0, 300));

        fixture.models = Object.assign({}, savedModels,
          { models: [glm53, glm53Tiny].concat(savedModels.models) });
        fixture.peers = planPeers(mini, studio);
        $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(600);
        const backRow = $$('#model-picker-list .picker-row')
          .find((r) => r.dataset.id === 'glm53-flash');
        if (backRow) backRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(900);
        await asPlan('pipeline');

        {
          const iface = (name, ipv4, kind, gbps) => ({
            name, ipv4, prefix: 24, up: true, loopback: false, speedBps: gbps * 1e9, kind });
          const wiredPeer = (p, ip, mem, ifaces) => Object.assign({}, p, {
            ip,
            probe: Object.assign({}, p.probe, {
              supervisor: { role: 'supervisor', node: { friendlyName: p.name },
                            host: Object.assign({}, mem, { interfaces: ifaces }) } }),
          });
          fixture.host = Object.assign({}, laptop, { interfaces: [
            iface('en0', '192.168.7.1', 'wifi', 1), iface('en5', '10.70.0.1', 'ethernet', 10)] });
          fixture.peers = Object.assign({}, minePeers, {
            peers: [minePeers.peers[0],
              wiredPeer(A, '192.168.7.2', mini, [iface('en0', '192.168.7.2', 'wifi', 1),
                                                  iface('en6', '10.71.0.2', 'ethernet', 10)]),
              wiredPeer(B, '10.70.0.3', studio, [iface('en5', '10.70.0.3', 'ethernet', 10),
                                                 iface('en6', '10.71.0.3', 'ethernet', 10)])],
          });
          await sleep(1400);
          const routed = $('#topo-plan').textContent.replace(/\s+/g, ' ');
          const roleOf = (id) => {
            const ring = ringOf(id);
            const role = ring && ring.querySelector('.topo-role');
            return role ? role.textContent : '';
          };
          ok('the stages follow the fast links: the Studio second, the mini takes the tail',
            /Splits 45 layers into 3 stages/.test(routed)
            && /out/.test(roleOf(A.nodeId)) && !/out/.test(roleOf(B.nodeId))
            && !/for \d+ layers; it can hold/.test(routed)
            && $('#model-launch').disabled === false,
            'Alpha: ' + roleOf(A.nodeId) + ' | Bravo: ' + roleOf(B.nodeId) + ' | '
              + routed.slice(0, 220));
          const labelled = $$('#topo-graph .topo-link-label');
          const carrying = labelled.filter((t) => !t.classList.contains('is-dim')
            && !t.classList.contains('is-miss')).map((t) => t.getAttribute('aria-label') || t.textContent);
          const idleLinks = labelled.filter((t) => t.classList.contains('is-dim'))
            .map((t) => t.getAttribute('aria-label') || t.textContent);
          const carryingLines = $$('#topo-graph .topo-link.is-act');
          ok("and the handoffs drawn carrying traffic are the two 10 Gb/s links; while the 1 Gb/s link the old order crossed is drawn idle, with all 3 links labelled",
            (carrying.length === 2 && carrying.every((t) => /^10 Gb\/s/.test(t)) && carryingLines.length === 2)
            && (idleLinks.some((t) => /^1 Gb\/s/.test(t))),
            (carrying.join(' | ') + ' | ' + carryingLines.length + ' carrying') + " | " + (idleLinks.join(' | ')));

          fixture.host = Object.assign({}, laptop, { interfaces: [
            iface('en0', '192.168.7.1', 'wifi', 1), iface('en1', '169.254.53.217', 'thunderbolt', 80)] });
          fixture.host.interfaces[1].prefix = 16;
          fixture.peers = Object.assign({}, minePeers, {
            peers: [minePeers.peers[0],
              wiredPeer(A, '192.168.7.2', mini, [iface('en0', '192.168.7.2', 'wifi', 1)]),
              wiredPeer(B, '169.254.201.97', studio, [
                Object.assign(iface('en4', '169.254.201.97', 'thunderbolt', 80), { prefix: 16 })])],
          });
          await sleep(1400);
          const tbRing = ringOf(B.nodeId);
          if (tbRing) pressToLead(win, tbRing);
          await sleep(500);
          const tbPath = $$('#topo-side .lk-path').map((p) => p.textContent).join(' | ');
          ok('a Thunderbolt cable is named Thunderbolt, at the rate it came up at',
            /Thunderbolt 80 Gb\/s ⇄ Thunderbolt 80 Gb\/s/.test(tbPath)
            && !/Ethernet 4\.3/.test($('#topo-side').textContent),
            tbPath || $('#topo-side').textContent.replace(/\s+/g, ' ').slice(0, 200));

          fixture.host = Object.assign({}, laptop, { interfaces: [
            iface('en0', '192.168.7.1', 'wifi', 1),
            Object.assign(iface('en10', '169.254.198.68', 'ethernet', 0.1), { prefix: 16 }),
            Object.assign(iface('en1', '169.254.53.217', 'thunderbolt', 80), { prefix: 16 })] });
          const viaPeer = wiredPeer(B, '192.168.7.3', studio, [
            iface('en0', '192.168.7.3', 'wifi', 1),
            Object.assign(iface('en4', '169.254.201.97', 'thunderbolt', 80), { prefix: 16 })]);
          viaPeer.probe = Object.assign({}, viaPeer.probe, { rttMs: 50 });
          viaPeer.route = { addr: '169.254.201.97', via: 'en1', rttMs: 0.4 };
          fixture.peers = Object.assign({}, minePeers, {
            peers: [minePeers.peers[0],
              wiredPeer(A, '192.168.7.2', mini, [iface('en0', '192.168.7.2', 'wifi', 1)]),
              viaPeer],
          });
          await sleep(1400);
          const viaRing = ringOf(B.nodeId);
          if (viaRing) pressToLead(win, viaRing);
          await sleep(500);
          const viaRows = $$('#topo-side .lk-item').map((r) => r.textContent.replace(/\s+/g, ' '));
          const viaRow = viaRows.find((t) => /⇄/.test(t)) || '';
          ok('a link is drawn over the interface its route goes out of, with the route\u2019s round trip',
            /Thunderbolt 80 Gb\/s ⇄ Thunderbolt 80 Gb\/s/.test(viaRow)
            && /80 Gb\/s \u00b7 0\.4 ms/.test(viaRow)
            && !/Ethernet 100 Mb\/s/.test(viaRow) && !/50 ms/.test(viaRow),
            viaRows.join(' | ') || $('#topo-side').textContent.replace(/\s+/g, ' ').slice(0, 200));
          const homeRing = $$('#topo-graph .topo-node')
            .find((g) => g.dataset.node !== A.nodeId && g.dataset.node !== B.nodeId);
          if (homeRing) pressToLead(win, homeRing);
          await sleep(300);
          fixture.host = laptop;
          fixture.peers = planPeers(mini, studio);
          await sleep(1400);
        }

        {
          const ds41exp = {
            id: 'ds41f-exps', model: '/models/DeepSeek-V4.1-Flash-Q4.gguf',
            ctx: 65536, vision: null, mtpModel: null, mtpDraft: 0, prefillChunk: 0,
            batchedSession: 0, threads: 0, mtp: false, dspark: false, warmWeights: false,
            ssdStreaming: false, ssdStreamingCacheExperts: null, ssdStreamingFullLayers: '0',
            running: false,
            gguf: { readable: true, arch: 'deepseek41', name: 'DeepSeek V4.1 Flash',
                    blockCount: 40, contextLength: 1048576, tensorCount: 1046,
                    fileBytes: 518596067328, residentBytes: 315838021632,
                    diskOnlyBytes: 202758045696, expertBytes: 305764761600,
                    ds4Family: true, detail: null },
          };
          fixture.models = Object.assign({}, savedModels,
            { models: [ds41exp].concat(savedModels.models) });
          await sleep(1200);
          $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
          await sleep(600);
          const expRow = $$('#model-picker-list .picker-row')
            .find((r) => r.dataset.id === 'ds41f-exps');
          if (expRow) expRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
          await sleep(1400);
          {
            const seg = (($('#placement [data-placement][aria-checked="true"]') || {}).dataset || {}).placement;
            ok('a model only a pipeline holds starts on Pipeline (V4.1 over three machines)',
              seg === 'pipeline', seg + ' | ' + $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 200));
          }
          setPlacement('tensor');
          await sleep(1400);
          const expPlan = $('#topo-plan').textContent.replace(/\s+/g, ' ');
          ok('the tensor share is the dense weights once and the experts shared, not the resident bytes split',
            /Tensor needs 104 GiB on every machine/.test(expPlan)
            && !/Tensor needs 98 GiB/.test(expPlan),
            expPlan.slice(0, 220) + ' | ' + $('#model-launch').title);
          fixture.models = Object.assign({}, savedModels, { models: [Object.assign({}, ds41exp,
            { ssdStreaming: true, vision: '/models/DeepSeek-V4.1-Flash-Vision.gguf' })]
            .concat(savedModels.models) });
          await sleep(1200);
          setPlacement('pipeline');
          await sleep(1400);
          const v41Pipe = $('#topo-plan').textContent.replace(/\s+/g, ' ');
          const stages = (/Splits 40 layers into \d+ stages \(([\d /]+)\)/.exec(v41Pipe) || [])[1];
          const starts = [];
          (stages || '').split(' / ').map(Number).reduce((at, n) => { starts.push(at); return at + n; }, 0);
          ok("a V4.1 pipeline is split only where its caches allow, and says so once (+1 more)",
            (!!stages && starts.length === 3
            && starts.every((at) => [0, 1, 2, 8, 14, 20].includes(at))
            && (v41Pipe.match(/splits only at layers 1, 2, 8, 14 and 20/g) || []).length === 1
            && !/not implemented/.test(v41Pipe)
            && $('#model-launch').disabled === false)
            && (/Runs without SSD streaming/.test(v41Pipe) && !/without the image encoder/.test(v41Pipe)
            && !$('#topo-plan').querySelector('.plan-switch input')),
            (v41Pipe.slice(0, 320) + ' | ' + $('#model-launch').title) + " | " + (v41Pipe.slice(0, 400)));
          fixture.lastInstanceBody = null;
          fixture.lastClusterLaunch = null;
          $('#model-launch').click();
          await sleep(900);
          const v41Body = fixture.lastInstanceBody || fixture.lastClusterLaunch || {};
          const sent = [v41Body.layers].concat((v41Body.workers || []).map((w) => w.layers));
          ok('and the launch sends those stages, with streaming off',
            v41Body.ssdStreaming === false && sent.length === 3
            && sent.every((sl) => [0, 1, 2, 8, 14, 20].includes(parseInt(String(sl), 10)))
            && sent.some((sl) => /:output$/.test(String(sl))),
            JSON.stringify({ ssdStreaming: v41Body.ssdStreaming, sent }) + ' | banner: '
              + (($('#banner') || {}).textContent || '').slice(0, 200) + ' | pull: '
              + (($('#pull-weights-note') || {}).textContent || '') + ' | launch: ' + $('#model-launch').title);
          fixture.instance = Object.assign({}, fixture.instance,
            { state: 'off', modelId: null, port: 0, processId: null });
          fixture.models.models.forEach((m) => { m.running = false; });
          await sleep(1200);

          {
            const glmCuts = [0, 1, 2].concat(Array.from({ length: 18 }, (_, i) => 6 + 4 * i));
            const glmFull = {
              id: 'glm53-full-pipe', model: '/models/GLM-5.3-Q2K-Q4K.gguf',
              ctx: 131072, vision: null, mtpModel: null, mtpDraft: 0, prefillChunk: 0,
              batchedSession: 0, threads: 0, mtp: false, dspark: false, warmWeights: false,
              ssdStreaming: false, ssdStreamingCacheExperts: null, ssdStreamingFullLayers: '0',
              running: false,
              gguf: { readable: true, arch: 'glm-dsa', name: 'GLM 5.3',
                      blockCount: 78, contextLength: 1048576, tensorCount: 1800,
                      fileBytes: 275626199424, residentBytes: 275626199424,
                      ds4Family: true, detail: null },
            };
            fixture.models = Object.assign({}, savedModels,
              { models: [glmFull].concat(savedModels.models) });
            await sleep(1200);
            $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(600);
            const glmRow = $$('#model-picker-list .picker-row')
              .find((r) => r.dataset.id === 'glm53-full-pipe');
            if (glmRow) glmRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(900);
            setPlacement('pipeline');
            await sleep(1400);
            const glmPipe = $('#topo-plan').textContent.replace(/\s+/g, ' ');
            const glmStages = (/Splits 78 layers into \d+ stages \(([\d /]+)\)/.exec(glmPipe) || [])[1];
            const glmStarts = [];
            (glmStages || '').split(' / ').map(Number)
              .reduce((at, n) => { glmStarts.push(at); return at + n; }, 0);
            ok('a full GLM-5.3 pipeline starts every stage where a layer chooses its own index, and says so once',
              !!glmStages && glmStarts.length > 1
              && glmStarts.every((at) => glmCuts.includes(at))
              && (glmPipe.match(/splits only at layers 1, 2 and every fourth layer from 6/g) || []).length === 1
              && $('#model-launch').disabled === false,
              glmPipe.slice(0, 320) + ' | ' + $('#model-launch').title);
            fixture.lastInstanceBody = null;
            fixture.lastClusterLaunch = null;
            $('#model-launch').click();
            await sleep(900);
            const glmBody = fixture.lastInstanceBody || fixture.lastClusterLaunch || {};
            const glmSent = [glmBody.layers].concat((glmBody.workers || []).map((w) => w.layers));
            ok('and the launch sends those stages',
              glmSent.length === glmStarts.length
              && glmSent.every((sl) => glmCuts.includes(parseInt(String(sl), 10)))
              && glmSent.some((sl) => /:output$/.test(String(sl))),
              JSON.stringify(glmSent));
            fixture.instance = Object.assign({}, fixture.instance,
              { state: 'off', modelId: null, port: 0, processId: null });
            fixture.models.models.forEach((m) => { m.running = false; });
            await sleep(1200);
            {
              const bravo = ((fixture.peers && fixture.peers.peers) || []).find((pp) => pp.name === 'Bravo') || {};
              const ids = [JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'supervisor.json'), 'utf8')).nodeId]
                .concat(((fixture.peers && fixture.peers.peers) || []).map((pp) => pp.nodeId))
                .filter((id, i, all) => id && all.indexOf(id) === i);
              const rated = (mine, rest) => Object.fromEntries(ids.map((id) => [id, id === bravo.nodeId ? mine : rest]));
              const bravoLayers = async (rates) => {
                if (rates) glmFull.stageRates = rates; else delete glmFull.stageRates;
                glmFull.gguf = Object.assign({}, glmFull.gguf, { fileBytes: 40e9, residentBytes: 40e9 });
                fixture.models = Object.assign({}, savedModels, { models: [glmFull].concat(savedModels.models) });
                await sleep(1200);
                $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
                await sleep(600);
                const r = $$('#model-picker-list .picker-row').find((x) => x.dataset.id === 'glm53-full-pipe');
                if (r) r.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
                await sleep(900);
                setPlacement('pipeline');
                await sleep(1400);
                const txt = $('#topo-plan').textContent.replace(/\s+/g, ' ');
                const m = /Bravo · layers (\d+)–(\d+)/.exec(txt);
                return { n: m ? Number(m[2]) - Number(m[1]) + 1 : 0, fits: !/May not fit|short/.test(txt), txt: txt.slice(0, 400) };
              };
              const balanced = await bravoLayers(null);
              const fast = await bravoLayers(rated(0.5, 2.0));
              const slow = await bravoLayers(rated(2.0, 0.5));
              delete glmFull.stageRates;
              ok('a measured faster machine takes more of a full GLM-5.3 pipeline, where it fits',
                !!bravo.nodeId && fast.fits && slow.fits && balanced.fits
                && fast.n > slow.n && fast.n >= balanced.n && slow.n <= balanced.n,
                JSON.stringify({ balanced: balanced.n, fast: fast.n, slow: slow.n }) + ' | ' + slow.txt);
              fixture.peerInfo = { [bravo.nodeId]: { role: 'supervisor', nodeId: bravo.nodeId,
                stageRates: { 'glm53-full-pipe': rated(0.5, 2.0) } } };
              $('#tab-topology').click();
              await sleep(1500);
              const remote = await bravoLayers(null);
              fixture.peerInfo = {};
              await sleep(1200);
              ok('a press from another console of the plan splits by the leader\'s measured times',
                remote.fits && remote.n === fast.n,
                JSON.stringify({ remote: remote.n, fast: fast.n }) + ' | ' + remote.txt);
              const plainPeers = fixture.peers.peers;
              fixture.peers = Object.assign({}, fixture.peers, { peers: plainPeers.map((pp) => (pp.nodeId === bravo.nodeId
                ? Object.assign({}, pp, { probe: Object.assign({}, pp.probe, { supervisor: Object.assign({}, (pp.probe || {}).supervisor,
                  { kvMemCache: '8GB' }) }) }) : pp)) });
              const cached = await bravoLayers(rated(0.5, 2.0));
              delete glmFull.stageRates;
              fixture.peers = Object.assign({}, fixture.peers, { peers: plainPeers });
              await sleep(1200);
              ok('and a split chosen for speed leaves the leader room for its KV cache in RAM',
                cached.fits && cached.n > 0 && cached.n < fast.n && !/short/.test(cached.txt),
                JSON.stringify({ cached: cached.n, fast: fast.n }) + ' | ' + cached.txt);
            }
          }

          {
            const GiB = 1073741824;
            const allocation = JSON.parse(fs.readFileSync(path.join(__dirname, 'hy4_graph_bytes.json'), 'utf8'));
            const graphAt = (ctx, a, b) => (allocation.grid.find((p) => p[0] === ctx && p[1] === a && p[2] === b) || [])[3];
            const hy4 = {
              id: 'hy4-pipe', model: '/models/Hy4-flash-Q4_K_M.gguf',
              ctx: 65536, vision: null, mtpModel: null, mtpDraft: 0, prefillChunk: 0,
              batchedSession: 0, threads: 0, mtp: false, dspark: false, warmWeights: false,
              ssdStreaming: false, ssdStreamingCacheExperts: null, ssdStreamingFullLayers: '0',
              running: false,
              gguf: { readable: true, arch: 'hy_v4_flash', name: 'HY4-Flash',
                      blockCount: 42, contextLength: 1048576, tensorCount: 1416,
                      fileBytes: 168347133440, residentBytes: 104986517504, diskOnlyBytes: 63360615936,
                      ds4Family: true, detail: null,
                      shape: allocation.shape,
                      layerBytes: [214498560, 2485599488, 2527662464, 2527662464, 2527662464, 2148926720,
                        2216235392, 2527662464, 2216235392, 2148926720, 2527662464, 2241481088, 2216235392,
                        2460353792, 2216235392, 2216235392, 2527662464, 2148926720, 2216235392, 2527662464,
                        2216235392, 2174172416, 2527662464, 2216235392, 2216235392, 2460353792, 2216235392,
                        2216235392, 2527662464, 2148926720, 2216235392, 2552908160, 2216235392, 2148926720,
                        2527662464, 2216235392, 2216235392, 2460353792, 2527662464, 2527662464, 2527662464,
                        2460353792],
                      embedBytes: 394395648, headBytes: 742600768 },
            };
            const room = (gib) => ({ memoryAvailableBytes: gib * GiB, memoryPhysicalBytes: 128 * GiB,
                                     gpuBudgetBytes: gib * GiB, memoryCeilingBytes: gib * GiB });
            const seatsOf = (home, room, peers) => [[home, room], ...[A.nodeId, B.nodeId].flatMap((id) => {
              const peer = peers.find((p) => p.nodeId === id);
              return peer ? [[id, peer.probe.supervisor.host.memoryCeilingBytes]] : [];
            })];
            const scenarioKey = (placement, row, seats) => {
              const draft = row.dflyDraft;
              return JSON.stringify([
                placement, seats, Number(row.ctx) || null, ['on', 'true', '1'].includes(String(row.tpAttnSplit)),
                row.dflash === true, row.mtpModel || null, Number(draft?.fileBytes) || null,
                draft?.target_index_layers ?? null, draft?.target_kv_layers ?? null, row.vision || null,
                row.ssdStreaming === true, row.ssdStreamingCacheExperts || null,
                Number(row.gguf?.expertCount) || null, row.gguf?.expertSlotBytes ?? null,
              ]);
            };
            const replies = new Map();
            fixture.observePlanReply = (body, reply) => {
              if (body.model !== hy4.id || !Array.isArray(body.rows) || body.preview || body.auto || body.bench
                  || body.failover || body.mode !== body.placement || !body.leaderPicked || reply.leader !== body.node
                  || reply.plan?.model !== hy4.id || reply.plan.mode !== body.mode) return;
              const row = body.world.registry.models.find((r) => r.id === hy4.id);
              if (!row) return;
              const seats = seatsOf(body.node, body.world.sup.host.memoryCeilingBytes, body.world.peers.peers);
              const per = reply.plan.per;
              if (per.length === seats.length && seats.every(([id]) => per.some((stage) => stage.id === id)))
                replies.set(scenarioKey(body.placement, row, seats), reply);
            };
            const visibleMeters = () => $('#topo-plan').hidden ? [] :
              $$('#topo-plan .plan-mem-seg:not(.plan-mem-cache)[data-reveal]')
                .map((m) => [m.dataset.reveal, Number(m.style.flexGrow)]);
            const replyMeters = (reply) => reply.plan.per.map((stage) => [
              'seg:' + stage.id, Math.min(stage.cost, reply.ceilings.find((c) => c.id === stage.id)?.ceiling),
            ]);
            const showsReply = (reply) => {
              const visible = visibleMeters();
              const meters = new Map(visible);
              const expected = replyMeters(reply);
              return visible.length === expected.length && expected.every(([id, width]) => meters.get(id) === width);
            };
            const hy4Plan = async (lead, alpha, bravo, { ctx = 65536, placement = 'pipeline', readPer = false } = {}) => {
              hy4.ctx = ctx;
              fixture.host = room(lead);
              fixture.peers = Object.assign({}, minePeers, {
                peers: [minePeers.peers[0], sized(A, room(alpha))].concat(bravo ? [sized(B, room(bravo))] : []),
              });
              fixture.models = Object.assign({}, savedModels, { models: [hy4].concat(savedModels.models) });
              await sleep(1200);
              $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
              await sleep(600);
              const r = $$('#model-picker-list .picker-row').find((x) => x.dataset.id === 'hy4-pipe');
              if (r) r.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
              await sleep(900);
              setPlacement(placement);
              const home = $$('#topo-graph .topo-node')
                .find((g) => g.dataset.node !== A.nodeId && g.dataset.node !== B.nodeId);
              if (home) pressToLead(win, home);
              await sleep(1400);
              let planned, capture;
              if (readPer) {
                const seats = seatsOf(home?.dataset.node, fixture.host.memoryCeilingBytes, fixture.peers.peers);
                const key = scenarioKey(placement, hy4, seats);
                const matched = home && await untilReal(() => {
                  const reply = replies.get(key);
                  if (!reply || !showsReply(reply)) return false;
                  planned = reply.plan;
                  return true;
                }, 5000);
                if (!matched) {
                  const reply = replies.get(key);
                  capture = !home ? 'home seat not visible' : !reply ? 'no qualified planner reply' :
                    'meter mismatch: expected ' + JSON.stringify(replyMeters(reply)) + ', saw ' + JSON.stringify(visibleMeters());
                }
              }
              const txt = $('#topo-plan').textContent.replace(/\s+/g, ' ');
              const sizes = ((/Splits 42 layers into \d+ stages \(([\d /]+)\)/.exec(txt) || [])[1] || '')
                .split(' / ').filter(Boolean).map(Number);
              const free = !/splits only at layers/.test(txt) && !/at most \d+ machines/.test(txt);
              const over = $$('#topo-plan .plan-mem-short').length;
              const per = planned?.per || [];
              const said = (capture ? capture + ' | ' : '') + JSON.stringify(sizes) + ' | over ' + over + ' | ' + txt.slice(0, 360);
              return { sizes, free, txt, over, per, capture, said };
            };
            const submitHy4 = async () => {
              fixture.lastInstanceBody = fixture.lastClusterLaunch = null;
              $('#model-launch').click();
              await sleep(900);
              const body = fixture.lastInstanceBody || fixture.lastClusterLaunch || {};
              fixture.instance = Object.assign({}, fixture.instance,
                { state: 'off', modelId: null, port: 0, processId: null });
              hy4.running = false;
              await sleep(1200);
              return body;
            };
            const one = await hy4Plan(5.6, 60, 60);
            ok('an HY4-Flash pipeline cuts at layer 1 when its leader holds one layer, and splits the rest evenly',
              one.free && JSON.stringify(one.sizes) === '[1,20,21]', one.said);
            const last = await hy4Plan(100, 8.2, 0);
            const lastShort = await hy4Plan(100, 7.1, 0);
            ok('an HY4-Flash pipeline cuts at layer 41, its last trunk layer, when its last machine holds one layer',
              last.free && JSON.stringify(last.sizes) === '[41,1]' && last.over === 0, last.said);
            ok('and a 7.1 GiB last machine cannot hold that layer with the head, so the plan leads from it with layer 0',
              lastShort.free && JSON.stringify(lastShort.sizes) === '[1,41]' && /led by Alpha/.test(lastShort.txt)
                && lastShort.over === 0, lastShort.said);
            const pair = await hy4Plan(60, 60, 0, { readPer: true });
            ok('an HY4-Flash pipeline over two equal machines cuts at layer 21',
              pair.free && JSON.stringify(pair.sizes) === '[21,21]', pair.said);
            {
              const wide = await hy4Plan(60, 60, 0, { ctx: 131072, readPer: true });
              const stages = [];
              for (const [r, ctx] of [[pair, 65536], [wide, 131072]]) {
                for (const [layers, a, b] of [['0:20', 0, 20], ['21:output', 21, 41]]) {
                  const e = r.per.find((x) => x.layers === layers) || {};
                  stages.push({ ctx, layers, plan: e.cost - e.weights - 2 * GiB, engine: graphAt(ctx, a, b), capture: r.capture });
                }
              }
              ok('an HY4-Flash plan prices each stage’s graph at 64K and 128K tokens as the engine allocates it, to the byte',
                JSON.stringify(wide.sizes) === '[21,21]' && JSON.stringify(pair.sizes) === '[21,21]'
                  && stages.every((s) => Number.isFinite(s.plan) && Number.isFinite(s.engine) && s.engine > 0
                    && s.plan === s.engine),
                JSON.stringify(stages) + ' | ' + wide.said.slice(0, 200));
            }
            const three = await hy4Plan(50, 50, 50);
            ok('an HY4-Flash pipeline over three equal machines runs three stages of fourteen layers',
              three.free && JSON.stringify(three.sizes) === '[14,14,14]', three.said);
            const tight = await hy4Plan(104.5, 60, 0, { ctx: 262144 });
            const roomy = await hy4Plan(108.6, 60, 0, { ctx: 262144 });
            ok('an HY4-Flash single at 256K must hold the graph and its half KV ring next to the weights: '
              + 'a 104.5 GiB leader does not hold it by itself and a 108.6 GiB one does',
              !/fits on [^.]* by itself/.test(tight.txt) && /fits on [^.]* by itself/.test(roomy.txt),
              tight.said + ' || ' + roomy.said);
            const resident = hy4.gguf.residentBytes;
            const tensorAt = (heads) => allocation.tensor.find(([ctx, chunk, world, kv, split]) =>
              ctx === 262144 && chunk === 2048 && world === 2 && kv === 2 && Boolean(split) === heads);
            const [, , , , , workerHeld, leadHeld] = tensorAt(false);
            const wholeHeld = tensorAt(true)[5];
            const workerFloor = (resident / 2 + workerHeld) / GiB;
            const wholeFloor = (resident / 2 + wholeHeld) / GiB;
            const shortBy = 1 / GiB;
            const worker = await hy4Plan(100, workerFloor, 0, { ctx: 262144, placement: 'tensor' });
            const small = await hy4Plan(100, workerFloor - shortBy, 0, { ctx: 262144, placement: 'tensor' });
            hy4.tpAttnSplit = 'on';
            const whole = await hy4Plan(100, wholeFloor - shortBy, 0, { ctx: 262144, placement: 'tensor' });
            const wholeRoomy = await hy4Plan(100, wholeFloor, 0, { ctx: 262144, placement: 'tensor' });
            delete hy4.tpAttnSplit;
            ok('an HY4-Flash tensor worker at 256K fits at the measured experts-only scratch and link boundary',
              worker.over === 0 && /Ready to launch/.test(worker.txt)
                && small.over > 0 && /Tensor needs [\d.]+ GiB on every machine(?: at 256K context)?\. Alpha can hold/.test(small.txt),
              worker.said + ' || ' + small.said);
            ok('with the attention split on, the HY4-Flash tensor worker fits at the measured whole graph and link boundary',
              wholeRoomy.over === 0 && /Ready to launch/.test(wholeRoomy.txt)
                && whole.over > 0 && /Tensor needs [\d.]+ GiB on every machine(?: at 256K context)?\. Alpha can hold/.test(whole.txt),
              wholeRoomy.said + ' || ' + whole.said);
            {
              const savedScan = fixture.scan;
              fixture.scan = Object.assign({}, savedScan, { files: (savedScan.files || []).concat([
                { file: 'Hy4-flash-vision.gguf', bytes: 1073741824, modifiedAt: 0, registeredId: null }]) });
              const entry = (r, mine) => r.per.find((e) => (e.id === A.nodeId) === mine) || { capture: r.capture };
              hy4.mtpModel = 'Hy4-flash-DFly2-Q8_0.gguf';
              hy4.dflash = true;
              hy4.dflyDraft = { fileBytes: 271119155, target_index_layers: [25, 29, 33, 37, 41],
                target_kv_layers: [25, 29, 33, 37, 41] };
              const draftBytes = hy4.dflyDraft.fileBytes + 4843024;
              const singleFloor = (resident + graphAt(65536, 0, 41) + draftBytes) / GiB;
              const alone = await hy4Plan(singleFloor, 60, 0, { placement: 'single' });
              const aloneShort = await hy4Plan(singleFloor - shortBy, 60, 0, { placement: 'single' });
              ok('an HY4-Flash single with its DFly2 drafter fits at the cost of the graph, drafter file and its 64K scratch',
                !/Single needs/.test(alone.txt) && /Single needs/.test(aloneShort.txt),
                alone.said + ' || ' + aloneShort.said);
              const staged = await hy4Plan(90, 90, 90, { readPer: true });
              const stageLaunch = await submitHy4();
              const sentStages = [stageLaunch.layers].concat((stageLaunch.workers || []).map((w) => w.layers));
              const tail = sentStages.find((s) => /:output$/.test(s || ''));
              ok('a three-machine HY4-Flash launch sends a DFly2-compatible cut with the drafter’s target layers on the last machine',
                stageLaunch.modelId === 'hy4-pipe' && stageLaunch.ssdStreaming === false
                  && sentStages.length === 3 && tail && Number.parseInt(tail, 10) <= 25
                  && staged.per.map((p) => p.layers).sort().join() === sentStages.sort().join(),
                staged.said + ' | ' + JSON.stringify(stageLaunch));
              const draftedFloor = workerFloor + draftBytes / GiB;
              const drafted = await hy4Plan(100, draftedFloor, 0, { ctx: 262144, placement: 'tensor', readPer: true });
              const draftedShort = await hy4Plan(100, draftedFloor - shortBy, 0, { ctx: 262144, placement: 'tensor', readPer: true });
              ok('an HY4-Flash tensor worker is given the DFly2 drafter file and charged its scratch',
                entry(drafted, true).over === 0 && entry(draftedShort, true).over > 0,
                JSON.stringify([entry(drafted, true), entry(draftedShort, true)]));
              const leadFloor = (resident / 2 + leadHeld) / GiB;
              const ledDraftedFloor = leadFloor + draftBytes / GiB;
              const ledDrafts = await hy4Plan(ledDraftedFloor, 100, 0, { ctx: 262144, placement: 'tensor', readPer: true });
              const ledDraftsShort = await hy4Plan(ledDraftedFloor - shortBy, 100, 0, { ctx: 262144, placement: 'tensor', readPer: true });
              ok('an HY4-Flash tensor leader is charged the DFly2 scratch the engine gives every rank',
                entry(ledDrafts, false).over === 0 && entry(ledDraftsShort, false).over > 0,
                JSON.stringify([entry(ledDrafts, false), entry(ledDraftsShort, false)]));
              delete hy4.dflash;
              delete hy4.dflyDraft;
              hy4.mtpModel = null;
              hy4.vision = '/models/Hy4-flash-vision.gguf';
              const seen = await hy4Plan(100, workerFloor + 1.5, 0, { ctx: 262144, placement: 'tensor', readPer: true });
              const seenShort = await hy4Plan(100, workerFloor + 1.5 - shortBy, 0, { ctx: 262144, placement: 'tensor', readPer: true });
              ok('an HY4-Flash tensor worker is given the vision encoder and its image cache',
                entry(seen, true).over === 0 && entry(seenShort, true).over > 0,
                JSON.stringify([entry(seen, true), entry(seenShort, true)]));
              hy4.vision = null;
              const led = await hy4Plan(leadFloor, 100, 0, { ctx: 262144, placement: 'tensor', readPer: true });
              const ledShort = await hy4Plan(leadFloor - shortBy, 100, 0, { ctx: 262144, placement: 'tensor', readPer: true });
              ok('an HY4-Flash tensor leader fits at the measured boundary including its expert exchange buffers',
                entry(led, false).over === 0 && entry(ledShort, false).over > 0,
                JSON.stringify([entry(led, false), entry(ledShort, false)]));
              hy4.ssdStreaming = true;
              await hy4Plan(40, 40, 0, { placement: 'tensor' });
              const asked = JSON.parse(fixture.lastPlanBody || '{}');
              const shown = await plannerPost('/plan', Object.assign({}, asked, { preview: 'hy4-pipe', rows: ['hy4-pipe'] }));
              let said = {};
              try { said = JSON.parse(shown.text); } catch (e) { }
              const verdict = (said.rows || []).find((r) => r.id === 'hy4-pipe') || {};
              ok('an HY4-Flash tensor plan that does not fit is not saved by SSD streaming a tensor world refuses: '
                + 'the preview does not fit and the picker row is not runnable',
                shown.status === 200 && (said.plan || {}).fits === false && verdict.runnable === false,
                String(shown.status) + ' | ' + JSON.stringify({ fits: (said.plan || {}).fits, verdict }));
              await hy4Plan(100, 70, 0, { placement: 'tensor' });
              const tensorLaunch = await submitHy4();
              ok('pressing Launch for a fitting tensor plan sends a resident launch even with SSD streaming saved on',
                tensorLaunch.modelId === 'hy4-pipe' && tensorLaunch.tensorParallel === true
                  && tensorLaunch.ssdStreaming === false,
                JSON.stringify(tensorLaunch));
              hy4.gguf.expertCount = 512;
              hy4.gguf.expertSlotBytes = [0].concat(Array(41).fill(4000000));
              hy4.ssdStreamingCacheExperts = '8GB';
              const streamed = await hy4Plan(40, 40, 0, { readPer: true });
              const meters = $$('#topo-plan .plan-mem-bar .plan-mem-seg:not(.plan-mem-cache)');
              const oneDecimal = new win.Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
              const launch = $('#model-launch');
              ok('the HY4-Flash Pipeline memory bar uses the 64K streamed costs, not resident weights',
                streamed.per.length === 2 && streamed.per.reduce((n, p) => n + p.weights, 0) > 80 * GiB
                  && streamed.per.every((p) => p.cost < 40 * GiB && p.over === 0)
                  && meters.length === 2 && streamed.per.every((p) => meters.some((meter) =>
                    meter.dataset.reveal === 'seg:' + p.id && Number(meter.style.flexGrow) === p.cost
                      && meter.textContent.endsWith(oneDecimal.format(p.cost / GiB) + ' / '
                        + oneDecimal.format(40) + ' GiB')))
                  && streamed.over === 0 && !!launch && !launch.disabled,
                streamed.said + ' | ' + meters.map((meter) => meter.textContent).join(' | '));
              delete fixture.observePlanReply;
              hy4.ssdStreamingCacheExperts = '1GB';
              const short = await hy4Plan(5, 0, 0, { placement: 'single' });
              fixture.lastInstanceBody = fixture.lastClusterLaunch = null;
              $('#model-launch').click();
              const launchRefused = $('#model-launch').disabled && /(?:Streaming from the SSD|SSD streaming) needs/.test(short.txt);
              $('#model-picker-toggle').click();
              const pickerRefused = $$('#model-picker-list .picker-row')
                .some((r) => r.dataset.id === 'hy4-pipe' && r.classList.contains('is-unrunnable'));
              $('#model-picker-toggle').click();
              $('#tab-bench').click();
              const preset = (id) => $('#bench-presets [data-preset="' + id + '"]');
              const planText = () => $('#topo-plan').textContent;
              const benchRole = () => {
                const home = $$('#topo-graph .topo-node').find((g) => g.dataset.node !== A.nodeId);
                return ((home && home.querySelector('.topo-role')) || {}).textContent || '';
              };
              preset('quick').click();
              await untilReal(() => /(?:Streaming from the SSD|SSD streaming) needs/.test($('#bench-runbar-detail').textContent), 5000);
              const benchWhy = $('#bench-runbar-detail').textContent;
              fixture.lastBenchBody = null;
              $('#bench-run').click();
              await sleep(300);
              ok('a streamed shortfall disables Launch and Benchmark, explains why, marks the picker, and submits nothing',
                launchRefused && pickerRefused && $('#bench-run').disabled && /(?:Streaming from the SSD|SSD streaming) needs/.test(benchWhy)
                  && !fixture.lastInstanceBody && !fixture.lastClusterLaunch && !fixture.lastBenchBody,
                short.said + ' | ' + benchWhy);
              const hover = Object.assign({}, hy4, {
                id: 'hy4-bench-hover', ctx: 1048576,
                gguf: Object.assign({}, hy4.gguf, { contextLength: 131072 }),
              });
              fixture.models = Object.assign({}, fixture.models, { models: fixture.models.models.concat(hover) });

              fixture.host = room(26);
              await untilReal(() => !$('#bench-run').disabled, 5000);
              const quickFits = /Ready to launch/.test(planText()) && benchRole() === 'full model';
              preset('speed').click();
              const pending = $('#bench-run').disabled && /Planning…/.test(planText()) && benchRole() === 'planning';
              await untilReal(() => /(?:Streaming from the SSD|SSD streaming) needs/.test($('#bench-runbar-detail').textContent), 5000);
              const speedWhy = $('#bench-runbar-detail').textContent;
              const speedRefused = $('#bench-run').disabled && planText().includes(speedWhy)
                && benchRole() === 'does not fit';
              const homeOver = () => $$('#topo-graph .topo-node')
                .some((g) => g.dataset.node !== A.nodeId && g.classList.contains('is-over'));
              $('#model-picker-toggle').click();
              const hoverRow = () => $('#model-picker-list [data-id="hy4-bench-hover"]');
              await untilReal(hoverRow, 5000);
              const selectedBanner = planText();
              const selectedOver = homeOver();
              hoverRow().dispatchEvent(new win.MouseEvent('mouseenter'));
              const hoverFits = await untilReal(() => !homeOver() && benchRole() === 'full model', 5000);
              const hoverKeepsSelection = planText() === selectedBanner && $('#bench-run').disabled
                && $('#bench-runbar-detail').textContent === speedWhy;
              hoverRow().dispatchEvent(new win.MouseEvent('mouseleave'));
              const restored = homeOver() && benchRole() === 'does not fit'
                && planText() === selectedBanner && $('#bench-run').disabled;
              $('#model-picker-toggle').click();
              ok('a picker hover previews the row at its benchmark size without changing the selected plan',
                selectedOver && hoverFits && hoverKeepsSelection && restored,
                JSON.stringify({ selectedOver, hoverFits, hoverKeepsSelection, restored }));
              $('#tab-topology').click();
              await untilReal(() => !$('#model-launch').disabled, 5000);
              const chatFits = /Ready to launch/.test(planText()) && benchRole() === 'full model';
              $('#tab-bench').click();
              ok('the Benchmark banner, map and run control follow the chosen tests while Topology uses the chat size',
                quickFits && pending && speedRefused && chatFits,
                JSON.stringify({ quickFits, pending, speedRefused, chatFits, speedWhy }));

              fixture.host = room(80);
              await untilReal(() => !$('#bench-run').disabled, 5000);
              const speedFits = /Ready to launch/.test(planText()) && benchRole() === 'full model';
              $('#bench-run').click();
              await sleep(900);
              const benchmark = fixture.lastBenchBody || {};
              const context = benchmark.performance ? 262144 + benchmark.performance.generationTokens + 512 : 0;
              ok('the same streamed Benchmark shows the fit and submits the sized launch when the footprint fits',
                speedFits && benchmark.launch && benchmark.launch.modelId === 'hy4-pipe' && benchmark.launch.ssdStreaming === true
                  && benchmark.launch.ctx === String(context) && benchmark.plan && benchmark.plan.context === context,
                JSON.stringify({ launch: benchmark.launch, context }));
              fixture.bench = { active: false };
              fixture.benchBrief = null;
              $('#tab-topology').click();
              delete hy4.gguf.expertCount;
              delete hy4.gguf.expertSlotBytes;
              hy4.ssdStreamingCacheExperts = null;
              delete hy4.ssdStreaming;
              fixture.scan = savedScan;
            }
            fixture.host = laptop;
            fixture.peers = planPeers(mini, studio);
            fixture.models = savedModels;
            await sleep(1200);
          }

          {
            const grid = JSON.parse(fs.readFileSync(path.join(__dirname, 'ds41_graph_bytes.json'), 'utf8'));
            const asked = await plannerPost('/plan/stage-bytes', {
              arch: 'deepseek41', shape: grid.shape, points: grid.grid.map(([ctx, a, b]) => [ctx, a, b]) });
            let answer = {};
            try { answer = JSON.parse(asked.text); } catch (e) { }
            if (!Array.isArray(answer.graph)) {
              console.log('  (the planner answered ' + asked.status + ': ' + String(asked.text).slice(0, 300) + ')');
              try {
                console.log(fs.readFileSync(path.join(planner.dir, 'supervisor.log'), 'utf8').split('\n').slice(-15).join('\n'));
              } catch (e) { }
              answer = { graph: [], e4m3: [] };
            }
            const off = grid.grid.filter((p, i) => answer.graph[i] !== p[3] || answer.e4m3[i] !== p[4]);
            ok('the plan counts a V4.1 stage’s buffers exactly as the engine does',
              grid.grid.length > 100 && off.length === 0,
              off.length + ' of ' + grid.grid.length + ' differ, first: ' + JSON.stringify(off[0] || null)
                + (off[0] ? ' plan ' + answer.graph[grid.grid.indexOf(off[0])] + ' / '
                  + answer.e4m3[grid.grid.indexOf(off[0])] : ''));
            const shared = grid.grid.filter((p, i) => (answer.shared || [])[i] !== p[5]);
            ok('and the prefill workspace its batched sessions share exactly as the engine does',
              grid.grid.length > 100 && shared.length === 0,
              shared.length + ' of ' + grid.grid.length + ' differ, first: ' + JSON.stringify(shared[0] || null)
                + (shared[0] ? ' plan ' + (answer.shared || [])[grid.grid.indexOf(shared[0])] : ''));
          }
          for (const [file, arch, name, windowed] of [
            ['muse_graph_bytes.json', 'muse-spark', 'a Muse Spark', (dims) => dims.SLIDING.map((f) => !!f)],
            ['hy4_graph_bytes.json', 'hy4', 'an HY4-Flash', (dims) => dims.SPARSE.map((f) => !f)],
            ['ergo_graph_bytes.json', 'ergo', 'an Amazon Ergo', (dims) => dims.SLIDING.map((f) => !!f)]]) {
            const grid = JSON.parse(fs.readFileSync(path.join(__dirname, file), 'utf8'));
            const answer = JSON.parse((await plannerPost('/plan/stage-bytes', {
              arch, shape: grid.shape, points: grid.grid.map(([ctx, a, b]) => [ctx, a, b]) })).text);
            const off = grid.grid.filter((p, i) => answer.graph[i] !== p[3] || (answer.shared || [])[i] !== p[4]);
            const pattern = windowed(grid.dims).map((f, il) => f === answer.sliding[il]);
            const half64 = 64 * grid.dims.HEAD_SWA * grid.dims.HEAD_DIM * 2;
            const smallRows = arch !== 'hy4' || ([31, 32, 64, 65, 95, 96].every((ctx) =>
              grid.grid.some(([c, a, b]) => c === ctx && a === 0 && b === 41))
              && grid.grid.some(([ctx, a, b, , , process]) => ctx === 64 && a === 0 && b === 41
                && process === half64 + 16 * 1024)
              && grid.grid.some(([ctx, a, b, , , process]) => ctx === 64 && a === 2 && b === 4
                && process === half64));
            ok('the plan counts ' + name + ' stage’s caches, scratch and the workspace its sessions share exactly as the engine does',
              grid.grid.length > 100 && off.length === 0 && pattern.every(Boolean) && smallRows,
              off.length + ' of ' + grid.grid.length + ' differ, first: ' + JSON.stringify(off[0] || null)
                + (off[0] ? ' plan ' + answer.graph[grid.grid.indexOf(off[0])] + ' / '
                  + (answer.shared || [])[grid.grid.indexOf(off[0])] : '')
                + '; small-row half staging and sparse-only sort reserve: ' + smallRows
                + '; sliding pattern off at layers ' + pattern.map((p, il) => (p ? -1 : il)).filter((il) => il >= 0).join(','));
          }
          for (const [file, name] of [['glm53_flash_graph_bytes.json', 'a GLM-5.3 Flash'],
                                      ['glm53_full_graph_bytes.json', 'a full GLM-5.3'],
                                      ['dsv4_graph_bytes.json', 'a DeepSeek V4'],
                                      ['qwen38_graph_bytes.json', 'a Qwen3.8']]) {
            const grid = JSON.parse(fs.readFileSync(path.join(__dirname, file), 'utf8'));
            const answer = JSON.parse((await plannerPost('/plan/stage-bytes', {
              arch: grid.arch, blocks: grid.blocks, shape: grid.shape, drafter: (grid.drafter || {}).shape,
              qwenDraftHead: grid.qwenDraftHead,
              points: grid.grid.map(([ctx, a, b]) => [ctx, a, b]) })).text);
            const kv = grid.grid.filter((p, i) => answer.kv[i] !== p[3]);
            const buf = grid.grid.filter((p, i) => answer.buffers[i] !== p[4]);
            const shared = grid.grid.filter((p, i) => (answer.shared || [])[i] !== p[5]);
            const drafters = grid.grid.filter((p, i) => (answer.mtp || [])[i] !== p[6] || (answer.dflash || [])[i] !== p[7]);
            const drafted = !file.startsWith('glm53_') || grid.grid.some((p) => p[7] > 0);
            const wide = !file.startsWith('qwen38_') ||
              (grid.wideBatch > 0 && answer.wideBatch === grid.wideBatch &&
                Array.isArray(grid.wideShortlist) && grid.wideShortlist.length === 2 &&
                grid.wideShortlist.every((n, i) => n === (answer.wideShortlist || [])[i]) &&
                Array.isArray(grid.wideBatchTables) && grid.wideBatchTables.length === 2 &&
                grid.wideBatchTables.every((n, i) => n === (answer.wideBatchTables || [])[i]) &&
                grid.grid.every((p, i) => p[8] === (answer.wideFrontier || [])[i] &&
                                           p[9] === (answer.widePrime || [])[i]));
            ok('the plan counts ' + name + ' stage’s cache, buffers, the workspace its sessions share and its drafter’s buffers exactly as the engine does',
              grid.grid.length >= 70 && answer.kind > 0 && kv.length === 0 && buf.length === 0 && shared.length === 0
                && drafters.length === 0 && drafted && wide,
              'kind ' + answer.kind + '; cache: ' + kv.length + ' of ' + grid.grid.length + ' differ, first: '
                + JSON.stringify(kv[0] || null) + (kv[0] ? ' plan ' + answer.kv[grid.grid.indexOf(kv[0])] : '')
                + '; buffers: ' + buf.length + ' differ, first: ' + JSON.stringify(buf[0] || null)
                + (buf[0] ? ' plan ' + answer.buffers[grid.grid.indexOf(buf[0])] : '')
                + '; shared: ' + shared.length + ' differ, first: ' + JSON.stringify(shared[0] || null)
                + (shared[0] ? ' plan ' + (answer.shared || [])[grid.grid.indexOf(shared[0])] : '')
                + '; drafter: ' + (drafted ? '' : 'the table carries no drafter; ') + drafters.length + ' differ, first: ' + JSON.stringify(drafters[0] || null)
                + (drafters[0] ? ' plan ' + (answer.mtp || [])[grid.grid.indexOf(drafters[0])] + ' / '
                  + (answer.dflash || [])[grid.grid.indexOf(drafters[0])] : '')
                + (wide ? '' : '; Qwen batch arena, row tables, predictor retention or shortlist differs'));
          }
          {
            const GiB = 1073741824;
            const real = Object.assign({}, ds41exp, { id: 'ds41f-real', ctx: 131072,
              gguf: Object.assign({}, ds41exp.gguf, {
                shape: JSON.parse(fs.readFileSync(path.join(__dirname, 'ds41_graph_bytes.json'), 'utf8')).shape,
                layerBytes: [7826292736, 8141029376, 7847755776, 7826292736, 7826292736,
                  7826292736, 7826292736, 7826292736, 7847755776, 7826292736, 7826292736,
                  7826292736, 7826292736, 7826292736, 8162492416, 7826292736, 7826292736,
                  7826292736, 7826292736, 7826292736, 7842512896, 7826292736, 7826292736,
                  7826292736, 7837106176, 7826292736, 7826292736, 7826292736, 7837106176,
                  7826292736, 7826292736, 7826292736, 7837106176, 7826292736, 7826292736,
                  7826292736, 7837106176, 7826292736, 7826292736, 7826292736],
                embedBytes: 1323827200, headBytes: 703315968 }) });
            Object.assign(real.gguf, { layerPayloadMin: real.gguf.layerBytes.slice(),
              embedPayloadBytes: real.gguf.embedBytes, headPayloadMin: real.gguf.headBytes,
              embedHeadOverlapBytes: 0 });
            fixture.models = Object.assign({}, savedModels, { models: [real].concat(savedModels.models) });
            const bigStudio = { memoryAvailableBytes: 220 * GiB, memoryPhysicalBytes: 256 * GiB,
                                gpuBudgetBytes: 240 * GiB };
            const macbook = (limit) => ({ memoryAvailableBytes: 100 * GiB,
                                          memoryPhysicalBytes: 128 * GiB, gpuBudgetBytes: limit * GiB });
            fixture.host = macbook(122);
            fixture.peers = Object.assign({}, minePeers, {
              peers: [minePeers.peers[0], sized(B, bigStudio)] });
            await sleep(1200);
            $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(600);
            const realRow = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'ds41f-real');
            if (realRow) realRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(900);
            setPlacement('pipeline');
            await sleep(1400);
            const fits = $('#topo-plan').textContent.replace(/\s+/g, ' ');
            ok('V4.1 over a MacBook Pro at its 122 GiB limit and a Studio splits 14 / 26 and fits',
              /Splits 40 layers into 2 stages \(14 \/ 26\), each stage sized/.test(fits)
              && !!$('#topo-plan').querySelector('.plan-band.is-ok'),
              fits.slice(0, 300));
            const ringNode = (id) => $$('#topo-graph .topo-node').find((g) => g.dataset.node === id);
            const studioRing = ringNode(B.nodeId);
            if (studioRing) pressToLead(win, studioRing);
            await sleep(900);
            const ledByStudio = $('#topo-plan').textContent.replace(/\s+/g, ' ');
            fixture.lastInstanceBody = null;
            fixture.lastClusterLaunch = null;
            $('#model-launch').click();
            await sleep(900);
            const autoBody = fixture.lastInstanceBody || {};
            ok('and the launch goes from this machine with layers 0-13, the Studio 14 to the end',
              autoBody.role === 'coordinator' && autoBody.layers === '0:13'
              && Array.isArray(autoBody.workers) && autoBody.workers.length === 1
              && autoBody.workers[0].layers === '14:output' && fixture.lastClusterLaunch === null,
              JSON.stringify({ lead: autoBody.layers, workers: autoBody.workers,
                               forwarded: !!fixture.lastClusterLaunch }).slice(0, 240));
            fixture.instance = Object.assign({}, fixture.instance,
              { state: 'off', modelId: null, port: 0, processId: null });
            fixture.models.models.forEach((m) => { m.running = false; });
            await sleep(1200);
            const backHome = $$('#topo-graph .topo-node').find((g) => g.dataset.node !== B.nodeId);
            if (backHome) pressToLead(win, backHome);
            await sleep(900);
            fixture.host = macbook(112);
            await sleep(1400);
            const short = $('#topo-plan').textContent.replace(/\s+/g, ' ');
            ok('and at 112 GiB no contiguous cut meets the measured payload and graph minimum',
              /Pipeline needs more memory than these Macs can hold/.test(short)
              && !/each stage sized/.test(short) && !/leading it fits/.test(short)
              && $('#model-launch').disabled === true,
              short.slice(0, 300) + ' | ' + $('#model-launch').title);
            fixture.host = macbook(122);
            const there = Object.assign({}, real, { id: 'ds41f-there', onDisk: false,
              holders: [{ nodeId: B.nodeId, name: 'Bravo' }] });
            const withThere = fixture.models;
            fixture.models = Object.assign({}, withThere, { models: [there].concat(withThere.models) });
            await sleep(1400);
            $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(600);
            const thereRow = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'ds41f-there');
            if (thereRow) thereRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(900);
            setPlacement('pipeline');
            await sleep(1400);
            const sent = $('#topo-plan').textContent.replace(/\s+/g, ' ');
            ok('a split only a machine without the file can lead is led from it, and the plan says who sends its layers',
              !!thereRow && /Bravo sends this machine its layers, \d+(\.\d+)? GiB/.test(sent)
              && !/483 GiB/.test(sent)
              && /Splits 40 layers into 2 stages \(14 \/ 26\)/.test(sent)
              && $('#model-launch').disabled === false,
              (thereRow ? '' : 'no row | ') + sent.slice(0, 360) + ' | ' + $('#model-launch').title);
            fixture.lastInstanceBody = null;
            fixture.lastClusterLaunch = null;
            $('#model-launch').click();
            await sleep(600);
            const sliceNote = ($('#pull-weights-note') || {}).textContent || '';
            if ($('#pull-weights-dialog').open) $('#pull-weights-go').click();
            await sleep(900);
            const via = fixture.lastClusterLaunch || {};
            ok('and the launch asks about its layers and goes through the machine that holds them, this machine leading 0-13',
              /layers/.test(sliceNote) && !/483/.test(sliceNote)
              && !!via.viaHost && via.viaPort === 8000 && via.host === '' && via.layers === '0:13'
              && Array.isArray(via.workers) && via.workers.length === 1 && via.workers[0].layers === '14:output'
              && fixture.lastInstanceBody === null,
              sliceNote + ' | ' + JSON.stringify(via).slice(0, 300));
            fixture.instance = Object.assign({}, fixture.instance,
              { state: 'off', modelId: null, port: 0, processId: null });
            fixture.models = withThere;
            fixture.models.models.forEach((m) => { m.running = false; });
            await sleep(1200);
            fixture.host = bigStudio;
            fixture.peers = Object.assign({}, minePeers, {
              peers: [minePeers.peers[0], sized(B, macbook(122))] });
            fixture.models = Object.assign({}, fixture.models, { models: fixture.models.models.concat([{
              id: 'ds41-duo', blend: 'ds41f-real', mode: 'pipeline', status: 'ready', running: false,
              machines: [{ name: 'this machine', self: true }, { name: 'Bravo', nodeId: B.nodeId }] }]) });
            await sleep(1400);
            $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(600);
            const duoRow = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'ds41-duo');
            if (duoRow) duoRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
            await sleep(1400);
            const duo = $('#topo-plan').textContent.replace(/\s+/g, ' ');
            ok('a blend opened on the larger machine leads from the machine whose split fits',
              !!duoRow && /led by Bravo/.test(duo)
              && /Splits 40 layers into 2 stages \(14 \/ 26\), each stage sized/.test(duo)
              && !/Pipeline needs/.test(duo) && $('#model-launch').disabled === false,
              (duoRow ? '' : 'no blend row | ') + duo.slice(0, 320) + ' | ' + $('#model-launch').title);
            fixture.lastInstanceBody = null;
            fixture.lastClusterLaunch = null;
            $('#model-launch').click();
            await sleep(900);
            const duoAsk = fixture.lastClusterLaunch || {};
            ok('and the blend is launched by the machine that leads it',
              /bravo/i.test(String(duoAsk.host || '')) && fixture.lastInstanceBody === null,
              JSON.stringify(duoAsk).slice(0, 240));
            fixture.instance = Object.assign({}, fixture.instance,
              { state: 'off', modelId: null, port: 0, processId: null });
            fixture.models.models.forEach((m) => { m.running = false; });
            await sleep(1200);
            fixture.host = laptop;
            fixture.peers = planPeers(mini, studio);
          }

          const qwenTp = { id: 'qwen38-tp', model: '/models/Qwen3.8-Flash-Next-Q4.gguf', ctx: 65536,
            running: false, mtp: true, vision: '/models/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf',
            gguf: { readable: true, arch: 'qwen4exp', blockCount: 48,
              contextLength: 262144, fileBytes: 80000000000, residentBytes: 75000000000,
              expertBytes: 66000000000, ds4Family: true } };
          fixture.models = Object.assign({}, savedModels, { models: [qwenTp].concat(savedModels.models) });
          await sleep(1200);
          $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
          await sleep(600);
          const qRow = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'qwen38-tp');
          if (qRow) qRow.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
          await sleep(900);
          setPlacement('tensor');
          await sleep(1400);
          const qShort = $('#topo-plan').textContent.replace(/\s+/g, ' ');
          const GiB = 1073741824;
          const roomy = { memoryAvailableBytes: 100 * GiB, memoryPhysicalBytes: 128 * GiB,
                          gpuBudgetBytes: 110 * GiB };
          fixture.host = roomy;
          fixture.peers = planPeers(roomy, roomy);
          await sleep(1400);
          const qPlan = $('#topo-plan').textContent.replace(/\s+/g, ' ');
          ok('and on machines that hold a share it launches, with MTP, and sees: every rank takes the encoder',
            /Splits every layer 3 ways/.test(qPlan)
            && !/Runs without MTP/.test(qPlan)
            && !/Runs without the image encoder/.test(qPlan)
            && $('#model-launch').disabled === false,
            qPlan.slice(0, 320) + ' | ' + $('#model-launch').title);

          const askAgain = async () => {
            for (const id of ['glm-4.7-air', 'qwen38-tp']) {
              $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
              await sleep(500);
              const row = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === id);
              if (row) row.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
              await sleep(700);
            }
            setPlacement('tensor');
          };
          fixture.tensorShares = { measured: false, shares: [248, 247, 17], unmeasured: 'this machine' };
          await askAgain();
          await sleep(1400);
          const capText = win.document.body.textContent.replace(/\s+/g, ' ');
          ok('an unmeasured split capped by memory is drawn like a measured one',
            /17 of 512 experts|17\/512/.test(capText) && $('#model-launch').disabled === false,
            JSON.stringify((fixture.tensorAsks || []).slice(-3)) + ' ' + capText.slice(0, 200));
          fixture.tensorShares = { measured: true, shares: [248, 247, 17], prefillShares: [400, 56, 56] };
          await askAgain();
          await sleep(1400);
          const pfPlan = $('#topo-plan').textContent.replace(/\s+/g, ' ');
          ok('a prompt\u2019s prefill split of its own is named beside decode\u2019s',
            /17 of 512 experts/.test(pfPlan) && /400[^.]*56[^.]*56/.test(pfPlan)
            && $('#model-launch').disabled === false,
            pfPlan.slice(0, 360));
          const idleInstance = fixture.instance;
          fixture.instance = Object.assign({}, idleInstance, { state: 'ready', modelId: 'qwen38-tp',
            runId: 'run-tp-follow', port: 8000, processId: 613, uptimeSeconds: 90, role: 'coordinator',
            tensorParallel: true, layers: null, tpExperts: { count: 236, of: 512 },
            tpSplit: { moves: 3 } });
          await sleep(1800);
          const forceText = win.document.body.textContent.replace(/\s+/g, ' ');
          ok('a running tensor split is drawn as it stands in the run, with how often it moved',
            /tensor \u00b7 236\/512 experts \u00b7 moved 3\u00d7/.test(forceText),
            (forceText.match(/tensor[^|]{0,60}/) || [forceText.slice(0, 200)])[0]);
          fixture.instance = idleInstance;
          await sleep(1200);
          await leadHere();
          fixture.tensorShares = { measured: false, unmeasured: 'this machine',
            short: { rank: 1, every: false, needBytes: 9.5 * GiB, roomBytes: 3 * GiB, split: [250, 200, 62] } };
          await askAgain();
          await sleep(1400);
          const shortPlan = $('#topo-plan').textContent.replace(/\s+/g, ' ');
          const shortRoles = $$('#topo-graph .topo-role').map((x) => x.textContent.replace(/\s+/g, ' '));
          ok('when no split fits, the plan refuses in the supervisor\u2019s figures while showing the attempted split, the button off',
            /Tensor needs 9\.5 GiB on (Alpha|this Mac|this machine)(?: at \S+ context)?\. (Alpha|This Mac|This machine) can hold 3 GiB\./.test(shortPlan)
            && /250 of 512 experts/.test(shortPlan) && /200 of 512 experts/.test(shortPlan)
            && /62 of 512 experts/.test(shortPlan)
            && shortRoles.includes('200/512 experts')
            && !shortRoles.some((r) => /1\/3 layers/.test(r))
            && $('#model-launch').disabled === true,
            shortPlan.slice(0, 320) + ' || roles=' + JSON.stringify(shortRoles));
          fixture.tensorShares = null;
          const tightBal = { memoryAvailableBytes: 72 * GiB, memoryPhysicalBytes: 96 * GiB,
                             memoryUsableBytes: 87 * GiB, workingSetBytes: 88 * GiB,
                             gpuBudgetBytes: 88 * GiB, memoryCeilingBytes: 70 * GiB,
                             systemWiredBytes: 6 * GiB, systemAppBytes: 10 * GiB,
                             memoryGuard: 'balanced' };
          fixture.host = tightBal;
          fixture.peers = planPeers(tightBal, tightBal);
          setPlacement('single');
          await sleep(1400);
          const aggPlan = $('#topo-plan').textContent.replace(/\s+/g, ' ');
          ok('when Aggressive memory guard would bridge a balanced shortfall, the plan notes it beside the refusal',
            /Single needs/.test(aggPlan)
            && /Turning on Aggressive memory guard in Engine settings on (this machine|Alpha|Bravo) would free enough memory to fit in RAM\./.test(aggPlan),
            aggPlan.slice(0, 340));
          fixture.host = roomy;
          fixture.peers = planPeers(roomy, roomy);
          await askAgain();
          await sleep(1400);
        }

        fixture.models = savedModels;
        fixture.host = mineHost;
        fixture.peers = minePeers;
        $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(600);
        const back = $$('#model-picker-list .picker-row')
          .find((r) => r.dataset.id === 'glm-4.7-air');
        if (back) back.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
        await sleep(900);
      }

      const wasPlacement = 'tensor';
      setPlacement('single');
      await sleep(500);
      const idle = ringOf(A.nodeId);
      ok('Single marks only the machine that runs',
        !!idle && !idle.classList.contains('is-member') && !idle.classList.contains('is-out')
        && !!lead && lead.classList.contains('is-selected'),
        (idle ? idle.getAttribute('class') : 'no member') + ' | '
          + (lead ? lead.getAttribute('class') : 'no lead'));
      setPlacement(wasPlacement);
      await sleep(400);
    }
    {
      const small = (p) => Object.assign({}, p, {
        probe: { answered: true, cors: true, pull: null, rttMs: 2.5,
                 supervisor: { host: { memoryAvailableBytes: 8000000000,
                                       memoryPhysicalBytes: 16000000000,
                                       gpuBudgetBytes: 8000000000 } } },
      });
      fixture.peers = Object.assign({}, fixture.peers, {
        peers: [fixture.peers.peers[0], small(A), B],
      });
      await sleep(1400);
      await leadHere();
      await sleep(600);
      ok('a tensor share no machine can hold turns the button off',
        $('#model-launch').disabled === true
        && /Tensor needs/.test($('#topo-plan').textContent)
        && /on every machine/.test($('#topo-plan').textContent)
        && /can hold/.test($('#topo-plan').textContent)
        && /Tensor needs/.test($('#model-launch').title)
        && $('#model-launch-note').textContent === '',
        JSON.stringify($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 140))
          + ' | title: ' + JSON.stringify($('#model-launch').title)
          + ' | note: ' + JSON.stringify($('#model-launch-note').textContent));

      const ringOf = (id) => win.document.querySelector(
        '#topo-graph .topo-node[data-node="' + id + '"]');
      const smallRing = ringOf(A.nodeId);
      ok('the small machine has a ring to command-click', !!smallRing,
        rings().map((r) => r.dataset.node).join(','));
      if (smallRing) {
        smallRing.dispatchEvent(new win.MouseEvent('click', { metaKey: true, bubbles: true }));
        await sleep(500);
        const afterClick = ringOf(A.nodeId) || smallRing;
        ok("command-clicking it takes it out of the plan; and the plan counts what is in and what is out",
          (afterClick.getAttribute('aria-pressed') === 'false'
          && afterClick.classList.contains('is-out'))
          && /2 of 3 machines/.test($('#topo-plan').textContent),
          (afterClick.getAttribute('class') + ' | '
            + afterClick.textContent.replace(/\s+/g, ' ').slice(0, 80)) + " | " + ($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 180)));
        const memberRing = ringOf(B.nodeId);
        const leaderRing = ringOf('c3db55a17267f12d');
        ok("a machine that takes part without leading is marked as taking part; so the three that fit can run it",
          (!!memberRing && memberRing.classList.contains('is-member')
          && !memberRing.classList.contains('is-selected')
          && !!leaderRing && leaderRing.classList.contains('is-selected')
          && !leaderRing.classList.contains('is-member'))
          && ($('#model-launch').disabled === false),
          ((memberRing ? memberRing.getAttribute('class') : 'no B')
            + ' | ' + (leaderRing ? leaderRing.getAttribute('class') : 'no self')) + " | " + ($('#model-launch').title));
        pressToLead(win, smallRing);
        await sleep(500);
        ok("a hold puts it back and leads from it; and the four-way plan is refused again",
          (smallRing.getAttribute('aria-pressed') === 'true'
          && !smallRing.classList.contains('is-out')
          && $('#topo-side .side-name')
          && $('#topo-side .side-name').textContent === 'Alpha')
          && ($('#model-launch').disabled === true),
          (smallRing.getAttribute('class') + ' | '
            + (($('#topo-side .side-name') || {}).textContent || 'no column')) + " | " + ($('#model-launch').title));
        const selfRing = ringOf('c3db55a17267f12d');
        if (selfRing) pressToLead(win, selfRing);
        await sleep(400);
      }

      fixture.peers = Object.assign({}, fixture.peers, {
        peers: [fixture.peers.peers[0], A, B].concat(
          ['Gamma', 'Delta', 'Eta', 'Theta', 'Iota', 'Kappa'].map(
            (name, i) => machine(name, 'cccccccc' + (i + 1) + 'ccccccc', name.toLowerCase() + '.local'))),
      });
      await sleep(1400);
      const worldCap = $('#topo-plan').textContent.replace(/\s+/g, ' ');
      ok('a plan of nine machines is refused in the plan, not sent to the engine',
        !!$('#topo-plan').querySelector('.plan-band.is-bad')
        && $('#model-launch').disabled === true,
        worldCap.slice(0, 140));
      fixture.peers = Object.assign({}, fixture.peers, { peers: [fixture.peers.peers[0], A, B] });
      await sleep(1200);
    }
    fixture.peers = Object.assign({}, fixture.peers, {
      links: wired.filter((l) => !(l.a === A.nodeId && l.b === B.nodeId)),
    });
    await sleep(1400);
    ok("a pair the mesh needs and nobody measured is drawn as a hole; and the plan counts the hole instead of assuming a cable",
      (meshLinks().length === 3
      && meshLinks().filter((l) => l.classList.contains('is-miss')).length === 1)
      && (/Tensor needs every machine to be directly linked/.test($('#topo-plan').textContent)
      && /1 pair isn't connected/.test($('#topo-plan').textContent)),
      (meshLinks().map((l) => l.getAttribute('class')).join(' | ')) + " | " + ($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 180)));
    setPlacement('single');
    fixture.peers = savedPeers;
    fixture.state = wasState;
    await sleep(1200);
  }

  {
    const kept = fixture.instance;
    const keptPeers = fixture.peers;
    fixture.instance = Object.assign({}, fixture.instance, {
      state: 'ready', modelId: 'glm-4.7-air', port: 52775, processId: 4242,
      uptimeSeconds: 130.4, role: 'coordinator', layers: '0:41', tensorParallel: false,
      ctx: 131072,
    });
    fixture.peers = Object.assign({}, keptPeers, {
      peers: keptPeers.peers.map((p) => (p.self ? p : Object.assign({}, p, {
        probe: Object.assign({}, p.probe, {
          supervisor: Object.assign({}, (p.probe || {}).supervisor, {
            instance: { state: 'ready', modelId: 'glm-4.7-air', port: 54575,
                        uptimeSeconds: 129.8, role: 'worker', layers: '42:output',
                        tensorParallel: false, allowControl: true },
          }),
        }),
      }))),
    });
    await sleep(1500);
    $('#tab-models').click();
    await sleep(200);
    $('#tab-topology').click();
    await sleep(600);
    const strip = $('#topo-run');
    ok('a run is unmissable at the top of the panel',
      strip.hidden === false && /Running/.test(strip.textContent)
      && /glm-4\.7-air/.test(strip.textContent)
      && /pipeline/.test(strip.textContent)
      && /ctx 131,072/.test(strip.textContent),
      strip.textContent.replace(/\s+/g, ' ').slice(0, 200));
    const stageRows = $$('#topo-run .run-stage').map((r) =>
      Array.from(r.children).map((c) => c.textContent).join(' '));
    ok("and while every machine serves the strip leaves them to the map; and no next launch is drawn while this machine is in the run",
      stageRows.length === 0
      && ($('#topo-plan').hidden === true),
      (stageRows.join(' | ')) + " | " + ($('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 160)));
    const roleLines = rings().map((r) =>
      ((r.querySelector('.topo-role') || {}).textContent || '').trim());
    ok('the rings say what each machine is doing now',
      roleLines.some((t) => /layers 0\u201341/.test(t))
      && roleLines.some((t) => /layers 42\u2013output/.test(t)),
      roleLines.join(' | '));
    const badgeNums = rings().map((r) =>
      ((r.querySelector('.topo-badge-text') || {}).textContent || '')).filter(Boolean);
    ok("run and plan badges share one numbering, no number twice; and a machine that is serving is drawn as one",
      (badgeNums.sort().join('|') === '1|2|3'
      && new Set(badgeNums).size === badgeNums.length)
      && (rings().filter((r) => r.classList.contains('is-running')).length >= 1),
      (badgeNums.join('|')) + " | " + (rings().map((r) => r.getAttribute('class')).join(' | ')));
    const self = rings().find((r) => r.dataset.node === 'c3db55a17267f12d');
    {
      const serving = rings().filter((r) => r.classList.contains('is-active'));
      const leaders = serving.filter((r) => r.classList.contains('is-leader'));
      const member = self && self.querySelector('.topo-member-ring');
      const blue = self && self.querySelector('.topo-sel-ring');
      ok("a serving machine\\u2019s rings turn, clockwise; and the leader\\u2019s blue ring turns the other way",
        (serving.length >= 2
        && !!member && /^-\d/.test(member.style.animationDelay || ''))
        && (leaders.length === 1 && leaders[0].dataset.node === 'c3db55a17267f12d'
        && !!blue && /^-\d/.test(blue.style.animationDelay || '')
        && !!member && /^-\d/.test(member.style.animationDelay || '')),
        (serving.map((r) => r.getAttribute('class')).join(' | ')) + " | " + (leaders.map((r) => r.dataset.node).join(',') + ' | '
          + (blue ? blue.style.animationDelay : 'no blue')));
    }
    if (self) pressToLead(win, self);
    await sleep(400);
    ok("and the card describes the run, not the plan; and the note beside the button names the machine that leads the run",
      (/Layers 0\u201341/.test($('#topo-side').textContent.replace(/\s+/g, ' '))
      && !/Runs the full model|Does not fit/.test($('#topo-side').textContent))
      && ($('#model-launch-note').textContent.trim() === 'on this machine'
      && !/on\s*,/.test($('#model-launch-note').textContent)),
      ($('#topo-side').textContent.replace(/\s+/g, ' ').slice(0, 200)) + " | " + (JSON.stringify($('#model-launch-note').textContent)));
    {
      const selfWas = fixture.instance;
      const peersWere = fixture.peers;
      fixture.instance = Object.assign({}, fixture.instance, {
        state: 'ready', modelId: 'glm-4.7-air', role: 'worker', layers: '42:output',
        uptimeSeconds: 129.8 });
      fixture.peers = Object.assign({}, keptPeers, {
        peers: keptPeers.peers.map((p) => (p.self ? p : Object.assign({}, p, {
          probe: Object.assign({}, p.probe, {
            supervisor: Object.assign({}, (p.probe || {}).supervisor, {
              instance: { state: 'ready', modelId: 'glm-4.7-air', port: 52775,
                          uptimeSeconds: 130.4, role: 'coordinator', layers: '0:41',
                          tensorParallel: false, allowControl: true },
            }),
          }),
        }))),
      });
      await sleep(1500);
      ok('and when the run is led elsewhere it names that machine, and only it',
        $('#model-launch-note').textContent.trim() === 'on Mac mini'
        && !/this machine/.test($('#model-launch-note').textContent),
        JSON.stringify($('#model-launch-note').textContent));
      fixture.instance = selfWas;
      fixture.peers = peersWere;
      await sleep(1300);
    }
    {
      const seg = (mode) => win.document.querySelector('#placement [data-placement="' + mode + '"]');
      ok('the header shows the running strategy, checked and disabled',
        seg('pipeline').getAttribute('aria-checked') === 'true'
        && seg('pipeline').disabled === true
        && seg('single').disabled === true && seg('tensor').disabled === true,
        ['single', 'pipeline', 'tensor'].map((m) => m + ':' + seg(m).getAttribute('aria-checked')
          + '/' + seg(m).disabled).join(' '));
    }
    ok("and the button stops the run rather than offering another launch; and the chip says where it is running, not \"on disk\"",
      ($('#model-launch').textContent === 'Stop'
      && /Stop glm-4\.7-air/.test($('#model-launch').title))
      && (/running/.test($('#model-picker-sub').textContent)),
      ($('#model-launch').textContent + ' | ' + $('#model-launch').title) + " | " + ($('#model-picker-sub').textContent));
    $('#tab-chat').click();
    await sleep(500);
    $('#tab-topology').click();
    await sleep(400);
    {
      const withCoordinator = fixture.instance;
      fixture.instance = Object.assign({}, fixture.instance, { state: 'off' });
      await sleep(1400);
      const bad = $('#topo-run');
      ok('a run with no coordinator in the cluster is flagged',
        bad.hidden === false && bad.dataset.warn === 'true'
        && /42\u2013output/.test(bad.textContent),
        bad.outerHTML.slice(0, 200));
      fixture.instance = withCoordinator;
      await sleep(1200);
    }
    {
      const withSelf = fixture.instance;
      fixture.instance = Object.assign({}, fixture.instance, { state: 'off' });
      await sleep(1400);
      ok("a run on another machine offers no Stop here; while the strip still reports it",
        ($('#model-launch').textContent === 'Launch'
        && !/on Mac mini/.test($('#model-launch-note').textContent))
        && ($('#topo-run').hidden === false && /Mac mini/.test($('#topo-run').textContent)),
        ($('#model-launch').textContent + ' | '
          + JSON.stringify($('#model-launch-note').textContent)) + " | " + ($('#topo-run').textContent.replace(/\s+/g, ' ').slice(0, 160)));
      const stripStop = runStopFor(/Mac mini/);
      ok('and the arrow beside Launch counts that run and carries its stop',
        !!stripStop && $('#model-launch').textContent === 'Launch'
        && $('#model-runs').hidden === false && /1/.test($('#model-runs-n').textContent),
        $('#model-runs-n').textContent + ' | ' + runsRows().map((r) => r.textContent).join(' | '));
      {
        closeRuns();
        const peersBefore = JSON.stringify(fixture.peers);
        $('#tab-models').click();
        await sleep(800);
        for (const peer of fixture.peers.peers) {
          if (peer.self || !peer.probe || !peer.probe.supervisor) continue;
          peer.probe.supervisor.instance = { ...(peer.probe.supervisor.instance || {}),
            state: 'off', modelId: null, role: null, layers: null, port: 0, uptimeSeconds: 0 };
        }
        await until(() => $('#model-runs').hidden === true, 4000);
        ok('a run that stops on another machine leaves the menu on any screen',
          $('#model-runs').hidden === true,
          $('#model-runs-n').textContent + ' | ' + runsRows().map((r) => r.textContent).join(' | '));
        closeRuns();
        fixture.peers = JSON.parse(peersBefore);
        $('#tab-topology').click();
        await sleep(1400);
      }
      const stopNow = runStopFor(/Mac mini/) || stripStop;
      if (stopNow) {
        fixture.lastClusterStop = null;
        stopNow.click();
        await sleep(1200);
        ok("which asks the machine holding it to stop; and the run goes with it",
          (!!fixture.lastClusterStop && !!fixture.lastClusterStop.host)
          && ($('#topo-run').hidden === true && $('#model-launch').textContent === 'Launch'),
          (JSON.stringify(fixture.lastClusterStop || null)) + " | " + ($('#topo-run').hidden + ' | ' + $('#model-launch').textContent));
      }
      fixture.instance = withSelf;
      await sleep(1200);
    }
    {
      const withSelf = fixture.instance;
      fixture.instance = Object.assign({}, fixture.instance, { state: 'off' });
      fixture.peers = Object.assign({}, keptPeers, {
        peers: keptPeers.peers.map((p) => (p.self ? p : Object.assign({}, p, {
          probe: Object.assign({}, p.probe, {
            supervisor: Object.assign({}, (p.probe || {}).supervisor, {
              instance: { state: 'ready', modelId: 'glm-4.7-air', port: 54575,
                          uptimeSeconds: 129.8, role: 'worker', layers: '42:output',
                          tensorParallel: false, allowControl: true },
            }),
          }),
        }))),
      });
      await sleep(1500);
      const strip = $('#topo-run');
      const stop = runStopFor(/./);
      fixture.holdPeerStop = true;
      fixture.lastClusterStop = null;
      if (stop) stop.click();
      await sleep(1000);
      const again = runStopFor(/./);
      ok('and a stop that has not landed says Stopping, not a broken run',
        !!fixture.lastClusterStop && strip.dataset.stopping === 'true'
        && /Stopping/.test(strip.textContent)
        && !strip.querySelector('.run-bad')
        && (!again || again.disabled === true),
        strip.textContent.replace(/\s+/g, ' ').slice(0, 200));
      closeRuns();
      fixture.holdPeerStop = false;
      fixture.peers = Object.assign({}, keptPeers, {
        peers: keptPeers.peers.map((p) => (p.self ? p : Object.assign({}, p, {
          probe: Object.assign({}, p.probe, {
            supervisor: Object.assign({}, (p.probe || {}).supervisor,
              { instance: { state: 'off', modelId: null, port: 0, role: null,
                            layers: null, uptimeSeconds: 0 } }),
          }),
        }))),
      });
      fixture.instance = withSelf;
      await sleep(1500);
    }

    {
      const withSelf = fixture.instance;
      fixture.instance = Object.assign({}, fixture.instance,
        { state: 'ready', modelId: 'glm-4.7-air', port: 52775,
          role: 'coordinator', layers: '0:41' });
      await sleep(1300);
      const seg = (mode) => win.document.querySelector('#placement [data-placement="' + mode + '"]');
      const label = $('#model-launch').textContent;
      fixture.holdInstanceDelete = true;
      fixture.lastInstanceDelete = null;
      fixture.lastInstanceBody = null;
      $('#model-launch').click();
      await sleep(900);
      ok('a button reading Stop sends a stop, never a launch, and while it lands the next launch\u2019s controls stay live',
        label === 'Stop' && fixture.lastInstanceBody === null
        && fixture.lastInstanceDelete !== null
        && seg('single').disabled === false && seg('pipeline').disabled === false
        && $('#model-launch').textContent === 'Launch',
        'delete=' + JSON.stringify(fixture.lastInstanceDelete)
          + ' single-disabled=' + seg('single').disabled
          + ' button=' + $('#model-launch').textContent);
      const wasPicked = setPlacement('single');
      await sleep(200);
      ok('and the strategy can be changed while the old model unloads',
        wasPicked && seg('single').getAttribute('aria-checked') === 'true'
        && seg('single').disabled === false,
        seg('single').getAttribute('aria-checked') + '/' + seg('single').disabled);
      const hereRow = (r) => r.getAttribute('aria-selected') === 'false'
        && !r.dataset.blend
        && (r.querySelector('.state-dot') || {}).textContent === 'ready';
      $('#model-picker-toggle').click();
      await sleep(250);
      const nowPicked = $$('#model-picker-list .picker-row')
        .find((r) => r.getAttribute('aria-selected') === 'true');
      const other = $$('#model-picker-list .picker-row').find(hereRow);
      const wasLabel = $('#model-picker-label').textContent;
      if (other) other.click();
      await sleep(400);
      ok('and another model can be chosen while the old one unloads',
        !!other && $('#model-picker-label').textContent !== wasLabel,
        wasLabel + ' -> ' + $('#model-picker-label').textContent);
      const latestId = other ? other.dataset.id
        : (nowPicked ? nowPicked.dataset.id : null);
      $('#model-launch').click();
      await sleep(300);
      ok('a launch pressed while the old model unloads is queued, not dropped',
        $('#model-launch').textContent === 'Queued',
        $('#model-launch').textContent + ' | ' + $('#model-launch-note').textContent);
      $('#model-picker-toggle').click();
      await sleep(250);
      const later = $$('#model-picker-list .picker-row').find(hereRow);
      const laterId = later ? later.dataset.id : null;
      if (later) later.click();
      await sleep(400);
      await leadHere();
      ok('and changing the model while it waits replaces what will launch',
        !!laterId && laterId !== latestId
        && $('#model-launch').textContent === 'Queued',
        latestId + ' -> ' + laterId + ' | ' + $('#model-launch').textContent);
      fixture.holdInstanceDelete = false;
      fixture.instance = Object.assign({}, withSelf, { state: 'off', modelId: null,
        role: null, layers: null, port: 0 });
      fixture.lastInstanceBody = null;
      fixture.lastClusterLaunch = null;
      await sleep(1800);
      const sent = fixture.lastInstanceBody || fixture.lastClusterLaunch || {};
      const finalId = laterId || latestId;
      ok('and it launches the latest model and strategy when the machine is free',
        !!finalId && sent.modelId === finalId && (!sent.role || !!fixture.lastClusterLaunch)
        && !$('#model-launch').textContent.includes('Queued'),
        JSON.stringify({ finalId, sent: Object.keys(sent).length ? sent : null,
                         button: $('#model-launch').textContent }).slice(0, 240));
      $('#model-picker-toggle').click();
      await sleep(250);
      const putBack = $$('#model-picker-list .picker-row')
        .find((r) => r.dataset.id === 'glm-4.7-air');
      if (putBack) putBack.click();
      await sleep(400);
      fixture.instance = withSelf;
      await sleep(1300);
    }

    {
      const withSelf = fixture.instance;
      fixture.instance = Object.assign({}, withSelf, { state: 'stopping', role: null, layers: null });
      await sleep(1500);
      await leadHere();
      fixture.lastInstanceBody = null;
      $('#model-launch').click();
      await sleep(300);
      ok('a launch pressed while the machine unloads a run stopped elsewhere is queued, not sent',
        $('#model-launch').textContent === 'Queued' && fixture.lastInstanceBody === null,
        $('#model-launch').textContent + ' | ' + JSON.stringify(fixture.lastInstanceBody));
      fixture.instance = Object.assign({}, withSelf, { state: 'off', modelId: null,
        role: null, layers: null, port: 0 });
      await sleep(1800);
      ok('and it goes on its own once the machine is off',
        !!fixture.lastInstanceBody && !$('#model-launch').textContent.includes('Queued'),
        $('#model-launch').textContent + ' | ' + JSON.stringify(fixture.lastInstanceBody || null).slice(0, 120));
      fixture.instance = withSelf;
      await sleep(1300);
    }

    {
      const withSelf = fixture.instance;
      const leadAt = keptPeers.peers.findIndex((p) => !p.self);
      const leadId = keptPeers.peers[leadAt].nodeId;
      fixture.instance = Object.assign({}, fixture.instance, {
        state: 'ready', modelId: 'glm-4.7-air', port: 53679, uptimeSeconds: 38,
        role: 'helper', layers: '0:9', helper: false, runId: 'cp-run', tensorParallel: false });
      fixture.peers = Object.assign({}, keptPeers, {
        peers: keptPeers.peers.map((p, i) => (p.self ? p : Object.assign({}, p, {
          probe: Object.assign({}, p.probe, {
            supervisor: Object.assign({}, (p.probe || {}).supervisor, {
              instance: i === leadAt
                ? { state: 'ready', modelId: 'glm-4.7-air', port: 56318, uptimeSeconds: 40,
                    role: null, layers: null, helper: true, runId: 'cp-run', tensorParallel: false,
                    allowControl: true }
                : { state: 'off', modelId: null, port: 0, role: null, layers: null },
            }),
          }),
        }))),
      });
      await sleep(1500);
      const strip = $('#topo-run');
      const cpBadges = new Map($$('#topo-graph .topo-node').map((g) => {
        const b = g.querySelector('.topo-badge-text');
        return [g.dataset.node, b ? b.textContent.trim() : ''];
      }));
      const cpLabels = $$('#topo-graph .topo-node').map((g) => g.getAttribute('aria-label') || '');
      ok('a Co-Prefill run is led by the machine that decodes, not called broken for its helper',
        /Running/.test(strip.textContent) && !/broken/.test(strip.textContent)
        && !strip.querySelector('.run-bad') && strip.dataset.warn !== 'true'
        && /Co-Prefill over 2 machines/.test(strip.textContent.replace(/\s+/g, ' '))
        && cpBadges.get(leadId) === '1' && cpBadges.get('c3db55a17267f12d') === '2'
        && /co-prefill/.test($('#chip-run').textContent || '')
        && !cpLabels.some((l) => /Serving, (idle|serving)/i.test(l)),
        strip.textContent.replace(/\s+/g, ' ').slice(0, 200)
          + ' | badges=' + JSON.stringify(Object.fromEntries(cpBadges))
          + ' | chip=' + ($('#chip-run').textContent || '')
          + ' | labels=' + cpLabels.join(' ; '));
      fixture.peers = keptPeers;
      fixture.instance = withSelf;
      await sleep(1500);
    }

    {
      const withSelf = fixture.instance;
      const peersWere = fixture.peers;
      const miniId = '9f1c02e7aa34b8d1';
      fixture.holdInstanceDelete = false;
      fixture.instance = Object.assign({}, fixture.instance, {
        state: 'ready', modelId: 'glm-4.7-air', port: 54575, processId: 9,
        role: 'worker', layers: '42:output', tensorParallel: false });
      fixture.peers = Object.assign({}, keptPeers, {
        peers: keptPeers.peers.map((p) => (p.self ? p : Object.assign({}, p, {
          probe: Object.assign({}, p.probe, {
            supervisor: Object.assign({}, (p.probe || {}).supervisor, {
              instance: p.nodeId === miniId
                ? { state: 'ready', modelId: 'glm-4.7-air', port: 52775,
                    role: 'coordinator', layers: '0:41', allowControl: true }
                : { state: 'off', modelId: null, port: 0, role: null, layers: null },
            }),
          }),
        }))),
      });
      await sleep(1500);
      fixture.stopOrder = [];
      fixture.lastInstanceDelete = null;
      fixture.lastClusterStop = null;
      $('#model-launch').click();
      await sleep(1000);
      ok('a stop on the worker stops this machine first, then asks the leader',
        fixture.stopOrder[0] === 'self'
        && fixture.lastInstanceDelete !== null
        && !!fixture.lastClusterStop
        && /mac-mini/.test(String(fixture.lastClusterStop.host || '')),
        JSON.stringify(fixture.stopOrder) + ' | '
          + JSON.stringify(fixture.lastClusterStop || null));
      fixture.stopOrder = null;
      fixture.instance = Object.assign({}, withSelf, { state: 'off', modelId: null,
        role: null, layers: null, port: 0 });
      fixture.peers = { peers: keptPeers.peers.filter((p) => p.self) };
      await sleep(1400);
      fixture.instance = withSelf;
      fixture.peers = peersWere;
      await sleep(1300);
    }

    {
      const peersWere = fixture.peers;
      const instWas = fixture.instance;
      fixture.peers = Object.assign({}, keptPeers, {
        peers: keptPeers.peers.map((p) => (p.self || !/Mac mini/.test(String(p.name || '')))
          ? p
          : Object.assign({}, p, {
              probe: Object.assign({}, p.probe, {
                supervisor: Object.assign({}, (p.probe || {}).supervisor, {
                  instance: { state: 'starting', modelId: 'glm-4.7-air', port: 54575,
                              uptimeSeconds: 6.0, role: 'worker', layers: '42:output',
                              tensorParallel: false, allowControl: true,
                              loading: { percent: 0, label: 'waiting for layers 42:output',
                                         residentBytes: 0, targetBytes: 0 } },
                }),
              }),
            })),
      });
      await sleep(1500);
      const runBox = $('#topo-run');
      ok('a run whose machines have not all joined says Starting, and names them',
        runBox.dataset.pending === 'true' && /Starting/.test(runBox.textContent)
        && $$('#topo-run .run-stage').some((r) => /^Mac mini/.test(r.textContent)
          && /layers 42\u2013output/.test(r.textContent)
          && r.querySelector('.run-stage-state').textContent === 'loading'),
        runBox.textContent.replace(/\s+/g, ' ').slice(0, 200));
      const offPeer = (p) => Object.assign({}, p, {
        probe: Object.assign({}, p.probe, {
          supervisor: Object.assign({}, (p.probe || {}).supervisor,
            { instance: { state: 'off', modelId: null, port: 0, role: null,
                          layers: null, uptimeSeconds: 0 } }),
        }),
      });
      fixture.peers = Object.assign({}, keptPeers, {
        peers: keptPeers.peers.map((p) => (p.self ? p : offPeer(p))),
      });
      fixture.instance = Object.assign({}, instWas, {
        state: 'starting', role: 'coordinator', layers: '0:44',
        loading: { percent: 0, label: 'waiting for Mac mini (45:output)',
                   residentBytes: 0, targetBytes: 0 },
        waiting: { name: 'Mac mini', layers: '45:output' } });
      await sleep(1500);
      const onlyLead = $('#topo-run');
      ok("and a run names the machine it is waiting for, before it has an instance (+3 more)",
        (onlyLead.dataset.pending === 'true'
        && $$('#topo-run .run-stage').some((r) => /^Mac mini/.test(r.textContent)
          && /layers 45\u2013output/.test(r.textContent)
          && r.querySelector('.run-stage-state').textContent === 'not joined')
        && !$$('#topo-run .run-stage').some((r) => r.querySelector('small')
          && r.querySelector('.run-stage-state').textContent === 'not joined'))
        && ($('#model-launch-bar').classList.contains('is-on')
        && /waiting for Mac mini \(45:output\)/.test($('#model-launch-pct').textContent))
        && (/starting/.test($('#model-picker-sub').textContent)
        && !/running/.test($('#model-picker-sub').textContent))
        && ($('#model-launch').textContent === 'Starting'
        && /glm-4\.7-air/.test($('#model-launch').title)),
        (onlyLead.textContent.replace(/\s+/g, ' ').slice(0, 200)) + " | " + ($('#model-launch-pct').textContent) + " | " + (JSON.stringify($('#model-picker-sub').textContent)) + " | " + ($('#model-launch').textContent + ' | ' + $('#model-launch').title));
      {
        const leadRing = rings().find((g) => g.classList.contains('is-leader'));
        const waitRing = rings().find((g) => g.dataset.node === '9f1c02e7aa34b8d1');
        const idleRing = rings().find((g) => g.dataset.node === 'a41e07c9d5b2803f');
        const member = leadRing && leadRing.querySelector('.topo-member-ring');
        const waitMember = waitRing && waitRing.querySelector('.topo-member-ring');
        ok("a coordinator still loading turns its rings (+2 more)",
          (!!leadRing && leadRing.classList.contains('is-active')
          && !!member && /^-\d/.test(member.style.animationDelay || ''))
          && (!!waitRing && waitRing.classList.contains('is-active')
          && !!waitMember && /^-\d/.test(waitMember.style.animationDelay || '')
          && /layers 45\u2013out/.test((waitRing.querySelector('.topo-role') || {}).textContent || ''))
          && (!!idleRing && !idleRing.classList.contains('is-active')),
          ((leadRing ? leadRing.getAttribute('class') : 'no leader ring') + ' | '
            + (member ? member.style.animationDelay : 'no member ring')) + " | " + ((waitRing ? waitRing.getAttribute('class') : 'no waiting ring') + ' | '
            + (waitRing ? (waitRing.querySelector('.topo-role') || {}).textContent : '')) + " | " + (idleRing ? idleRing.getAttribute('class') : 'no idle ring'));
      }
      {
        const idleRing = rings().find((g) => g.dataset.node === 'a41e07c9d5b2803f');
        ok('a machine outside the run reads idle and carries nothing of the plan',
          !!idleRing && (idleRing.querySelector('.topo-role') || {}).textContent === 'idle'
          && !idleRing.querySelector('.topo-badge') && !idleRing.querySelector('.topo-ring-share')
          && !idleRing.classList.contains('is-member'),
          idleRing ? idleRing.getAttribute('class') + ' | '
            + (idleRing.querySelector('.topo-role') || {}).textContent : 'no ring');
        const instWas = fixture.instance;
        fixture.instance = Object.assign({}, instWas, {
          layers: '0:57',
          loading: { percent: 0, label: 'waiting for localhost (58:output)',
                     residentBytes: 0, targetBytes: 0 },
          waiting: { name: 'localhost', layers: '58:output' } });
        await sleep(1500);
        const rows = $$('#topo-run .run-stage').map((r) =>
          Array.from(r.children).map((c) => c.textContent).join(' '));
        const mini = rings().find((g) => g.dataset.node === '9f1c02e7aa34b8d1');
        ok("a stage waiting on a machine no ring answers to keeps its row; and the machine it did not name is drawn idle, not with a slice",
          (rows.length === 2 && /coordinator layers 0\u201357 loaded/.test(rows[0])
          && rows[1] === 'localhost worker layers 58\u2013output not joined'
          && /pipeline over 2 machines/.test($('#topo-run .run-where').textContent))
          && (!!mini && (mini.querySelector('.topo-role') || {}).textContent === 'idle'
          && !mini.querySelector('.topo-badge')),
          (rows.join(' | ')) + " | " + (mini ? (mini.querySelector('.topo-role') || {}).textContent : 'no ring'));
        fixture.instance = instWas;
        await sleep(1500);
      }
      const logsBefore = $$('#chat-log .msg').length;
      $('#chat-input').value = 'hi';
      $('#chat-form').dispatchEvent(
        new doc.defaultView.Event('submit', { bubbles: true, cancelable: true }));
      await sleep(500);
      const msgs = $$('#chat-log .msg');
      const last = msgs.length > logsBefore
        ? msgs[msgs.length - 1].textContent.replace(/\s+/g, ' ') : '';
      fixture.holdInstanceDelete = true;
      fixture.holdPeerStop = true;
      fixture.lastClusterStop = null;
      fixture.lastInstanceDelete = null;
      $('#model-launch').click();
      await sleep(900);
      ok('and Stop reaches the machine that was receiving the weights',
        !!fixture.lastClusterStop
        && /mac-mini/.test(String(fixture.lastClusterStop.host || '')),
        JSON.stringify(fixture.lastClusterStop || null));
      const midStop = $('#topo-run');
      ok('and while that stop lands the strip says Stopping, not broken',
        midStop.dataset.stopping === 'true' && /Stopping/.test(midStop.textContent)
        && !midStop.querySelector('.run-bad')
        && $('#model-launch').textContent !== 'Stop',
        midStop.textContent.replace(/\s+/g, ' ').slice(0, 200) + ' | '
          + $('#model-launch').textContent);
      fixture.holdInstanceDelete = false;
      fixture.holdPeerStop = false;
      fixture.instance = instWas;
      fixture.peers = peersWere;
      await sleep(1300);
    }

    fixture.instance = kept;
    fixture.peers = keptPeers;
    await sleep(1500);
    ok('and when it stops, the screen goes back to the plan',
      $('#topo-run').hidden === true && !/Next launch/.test($('#topo-plan').textContent)
      && $('#model-launch').textContent === 'Launch',
      $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 120) + ' | '
        + $('#model-launch').textContent);

    {
      const instWas = fixture.instance;
      const peersWere = fixture.peers;
      fixture.instance = Object.assign({}, fixture.instance, {
        state: 'ready', modelId: 'glm-4.7-air', port: 52775, processId: 4242,
        uptimeSeconds: 60, role: null, layers: null, tensorParallel: false,
        runId: 'single-run-here' });
      fixture.peers = Object.assign({}, keptPeers, {
        peers: keptPeers.peers.map((p) => (/Mac mini/.test(String(p.name || ''))
          ? Object.assign({}, p, {
              probe: Object.assign({}, p.probe, {
                supervisor: Object.assign({}, (p.probe || {}).supervisor, {
                  instance: { state: 'ready', modelId: 'qwen38-flash-next', port: 54575,
                              uptimeSeconds: 55, role: null, layers: null,
                              tensorParallel: false, allowControl: true,
                              runId: 'single-run-there' },
                }),
              }),
            })
          : p)),
      });
      await sleep(1600);
      const strips = Array.from($('#topo-run').querySelectorAll('.run-strip'));
      ok("two single models on two machines are two runs, and the panel reports both (+2 more)",
        (strips.length === 2 && /glm-4\.7-air/.test(strips[0].textContent)
          && /this machine/.test(strips[0].textContent)
          && /qwen38-flash-next/.test(strips[1].textContent)
          && /Mac mini/.test(strips[1].textContent)
          && /Running/.test(strips[0].textContent) && /Running/.test(strips[1].textContent))
        && (/41\.7\s*tok\/s decode/.test((strips[0].querySelector('.run-speeds') || {}).textContent || '')
        && /935\s*tok\/s prefill/.test((strips[0].querySelector('.run-speeds') || {}).textContent || ''))
        && (strips[0].querySelectorAll('button').length === 0
          && strips[1].querySelectorAll('button').length === 0
          && $('#model-launch').textContent === 'Stop'
          && /2/.test($('#model-runs-n').textContent) && runsRows().length === 2),
        ($('#topo-run').textContent.replace(/\s+/g, ' ').slice(0, 220)) + " | " + ((strips[0].querySelector('.run-head') || strips[0]).textContent.replace(/\s+/g, ' ').slice(0, 200)) + " | " + (strips.map((s) => s.querySelectorAll('button').length).join(',')
          + ' | ' + $('#model-launch').textContent));
      const active = rings().filter((r) => r.classList.contains('is-active'));
      const activeRoles = active.map((r) =>
        ((r.querySelector('.topo-role') || {}).textContent || '').trim());
      ok('and the machine serving its own run does not read idle',
        active.length >= 2 && activeRoles.every((t) => t && t !== 'idle'),
        activeRoles.join(' | '));
      fixture.stopOrder = [];
      fixture.lastClusterStop = null;
      $('#model-launch').click();
      await sleep(1400);
      ok('and its Stop asks this machine and no other',
        (fixture.stopOrder || []).length === 1 && fixture.stopOrder[0] === 'self'
        && !fixture.lastClusterStop,
        JSON.stringify(fixture.stopOrder) + ' clusterStop='
          + JSON.stringify(fixture.lastClusterStop));
      fixture.stopOrder = null;
      fixture.instance = instWas;
      fixture.peers = peersWere;
      await sleep(1400);
    }

    {
      const instWas = fixture.instance;
      const peersWere = fixture.peers;
      fixture.instance = Object.assign({}, fixture.instance, {
        state: 'off', modelId: null, port: 0, processId: null, role: null,
        layers: null, runId: null, uptimeSeconds: 0 });
      fixture.peers = Object.assign({}, keptPeers, {
        peers: keptPeers.peers.map((p) => (p.self ? p : Object.assign({}, p, {
          probe: Object.assign({}, p.probe, {
            supervisor: Object.assign({}, (p.probe || {}).supervisor, {
              instance: { state: 'ready', modelId: 'qwen38-flash-next', port: 54575,
                          uptimeSeconds: 55, role: null, layers: null,
                          tensorParallel: false, allowControl: true,
                          runId: 'single-run-there' },
            }),
          }),
        }))),
      });
      await sleep(1600);
      win.document.querySelector('#placement [data-placement="tensor"]')
        .dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
      await sleep(600);
      const miniBusy = rings().find((r) =>
        /Mac mini/.test((r.querySelector('.topo-name') || {}).textContent || ''));
      ok('a split beside a machine that is already serving plans over the free machines and leaves it out',
        !/already (?:serving|running)/.test($('#topo-plan').textContent)
        && /Next launch/.test($('#topo-plan').textContent)
        && !!miniBusy && !miniBusy.classList.contains('is-member') && !miniBusy.classList.contains('is-selected'),
        $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 200)
          + ' | ' + (miniBusy ? miniBusy.getAttribute('class') : 'no ring'));
      win.document.querySelector('#placement [data-placement="single"]')
        .dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
      const miniRing = rings().find((r) =>
        /Mac mini/.test((r.querySelector('.topo-name') || {}).textContent || ''));
      if (miniRing) pressToLead(win, miniRing);
      await sleep(600);
      ok('and a machine already serving cannot be led from, in one sentence',
        /is already running qwen38-flash-next\. Stop it first to start another model there\./
          .test($('#topo-plan').textContent)
        && $('#model-launch').disabled === true,
        $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 220)
          + ' | launch disabled=' + $('#model-launch').disabled);
      const selfRing = rings().find((r) => r.dataset.node === 'c3db55a17267f12d');
      if (selfRing) pressToLead(win, selfRing);
      await sleep(400);
      fixture.instance = instWas;
      fixture.peers = peersWere;
      await sleep(1400);
    }

    {
      const instWas = fixture.instance;
      const peersWere = fixture.peers;
      fixture.instance = Object.assign({}, fixture.instance, {
        state: 'off', modelId: null, port: 0, processId: null, role: null,
        layers: null, runId: null, uptimeSeconds: 0 });
      const serve = (p, model, run) => (/Mac mini|Mac Studio/.test(String(p.name || ''))
        ? Object.assign({}, p, {
            probe: Object.assign({}, p.probe, {
              supervisor: Object.assign({}, (p.probe || {}).supervisor, {
                instance: { state: 'ready', modelId: model,
                            port: 54575, uptimeSeconds: 55, role: null, layers: null,
                            tensorParallel: false, allowControl: true, runId: run },
              }),
            }),
          })
        : p);
      fixture.peers = Object.assign({}, keptPeers, {
        peers: keptPeers.peers.map((p) => p.self ? p
          : (/Mac mini/.test(String(p.name || ''))
              ? serve(p, 'qwen38-flash-next', 'mini-run')
              : serve(p, 'glm-4.7-air', 'studio-run'))),
      });
      await sleep(1600);
      const seg = (kind) => win.document.querySelector('#placement [data-placement="' + kind + '"]');
      ok('an idle machine beside runs elsewhere launches on what is free: alone, it offers Single and Launch',
        !!seg('pipeline') && seg('pipeline').hidden && !!seg('tensor') && seg('tensor').hidden
          && $('#model-launch').textContent === 'Launch' && !$('#model-launch').disabled
          && /Next launch/.test($('#topo-plan').textContent),
        [seg('pipeline') && seg('pipeline').hidden, seg('tensor') && seg('tensor').disabled,
          $('#model-launch').textContent, $('#model-launch').disabled].join(' | '));
      const stripOf = (re) => Array.from($('#topo-run').querySelectorAll('.run-strip'))
        .find((s) => re.test(s.textContent)) || null;
      closeRuns();
      ok('and every run is listed beside Launch with a stop of its own, a Stop all under them',
        Array.from($('#topo-run').querySelectorAll('.run-strip')).length === 2
          && !!runStopFor(/Qwen3\.8|qwen38/) && !!runStopFor(/GLM 4\.7 Air|glm-4\.7-air/)
          && $$('#model-runs-pop .runs-stop-all').length === 1,
        runsRows().map((r) => r.textContent.replace(/\s+/g, ' ')).join(' | '));
      fixture.stopOrder = [];
      fixture.lastClusterStop = null;
      fixture.holdPeerStop = true;
      const qwenStop = runStopFor(/Qwen3\.8|qwen38/);
      qwenStop.click();
      await sleep(1000);
      const qwenStrip = stripOf(/qwen38/);
      const glmStrip = stripOf(/glm-4\.7-air/);
      ok("the run it stops says Stopping and offers no second press; and the other run is untouched by that press",
        (!!qwenStrip && qwenStrip.dataset.stopping === 'true'
          && /Stopping/.test(qwenStrip.textContent)
          && (!runStopFor(/Qwen3\.8|qwen38/) || runStopFor(/Qwen3\.8|qwen38/).disabled === true))
        && (!!glmStrip && /Running/.test(glmStrip.textContent)
          && glmStrip.dataset.stopping !== 'true'
          && !!runStopFor(/GLM 4\.7 Air|glm-4\.7-air/) && runStopFor(/GLM 4\.7 Air|glm-4\.7-air/).disabled === false
          && $('#model-launch').textContent === 'Launch'),
        (qwenStrip ? qwenStrip.textContent.replace(/\s+/g, ' ').slice(0, 160) : 'no strip') + " | " + ([glmStrip && glmStrip.textContent.replace(/\s+/g, ' ').slice(0, 120),
          $('#model-launch').textContent].join(' | ')));
      fixture.holdPeerStop = false;
      fixture.peers.peers.forEach((p) => {
        if (!p.self && /Mac mini/.test(String(p.name || '')) && p.probe && p.probe.supervisor) {
          p.probe.supervisor.instance = { state: 'off', modelId: null, port: 0,
            role: null, layers: null, uptimeSeconds: 0 };
        }
      });
      await sleep(1500);
      const left = Array.from($('#topo-run').querySelectorAll('.run-strip'));
      ok('and one run is left when the other has gone',
        left.length === 1 && /glm-4\.7-air/.test(left[0].textContent)
          && $('#topo-run').hidden === false
          && (fixture.stopOrder || []).filter((x) => x === 'self').length === 0,
        JSON.stringify(fixture.stopOrder) + ' | '
          + $('#topo-run').textContent.replace(/\s+/g, ' ').slice(0, 120));
      fixture.stopOrder = null;
      fixture.instance = instWas;
      fixture.peers = peersWere;
      await sleep(1400);
    }

    {
      const instWas = fixture.instance;
      const peersWere = fixture.peers;
      fixture.instance = Object.assign({}, fixture.instance, {
        state: 'starting', modelId: 'glm-4.7-air', port: 52775, processId: 7,
        role: null, layers: null, tensorParallel: false,
        loading: { percent: 0, label: null, residentBytes: 0, targetBytes: 0 } });
      fixture.peers = { peers: keptPeers.peers.filter((p) => p.self) };
      await sleep(1500);
      ok('a machine that has not answered says Starting in the column, not running',
        /Starting/.test($('#topo-side .role-main').textContent)
        && $('#topo-side .role').classList.contains('is-starting')
        && !/Running the full model/.test($('#topo-side').textContent),
        $('#topo-side .role').className + ' | '
          + $('#topo-side .role').textContent.replace(/\s+/g, ' ').slice(0, 120));
      fixture.holdInstanceDelete = true;
      $('#model-launch').click();
      await sleep(1000);
      ok('and a stop it asked for says Stopping in both places',
        /Stopping/.test($('#topo-side .role-main').textContent)
        && $('#topo-side .role').classList.contains('is-stopping')
        && $('#topo-run').dataset.stopping === 'true'
        && /Stopping/.test($('#topo-run').textContent),
        $('#topo-side .role').className + ' | '
          + $('#topo-side .role-main').textContent + ' | '
          + $('#topo-run').textContent.replace(/\s+/g, ' ').slice(0, 120));
      fixture.holdInstanceDelete = false;
      fixture.instance = Object.assign({}, instWas, { state: 'off', modelId: null,
        role: null, layers: null, port: 0 });
      await sleep(1500);
      fixture.instance = instWas;
      fixture.peers = peersWere;
      await sleep(1300);
    }

    {
      const instWas = fixture.instance;
      const peersWere = fixture.peers;
      const modelsWere = fixture.models;
      const hostWas = fixture.host;
      const bigModel = {
        id: 'v41-pair-only',
        model: '/Volumes/Models/gguf/DeepSeek-V4.1-Flash-Pair.gguf',
        ctx: 131072,
        running: false,
        onDisk: true,
        ssdStreaming: false,
        streamsOffered: false,
        gguf: {
          readable: true, arch: 'deepseek4', name: 'DeepSeek V4.1 Flash',
          blockCount: 61, contextLength: 131072,
          fileBytes: 163208757248, residentBytes: 163208757248, diskOnlyBytes: 0,
          ds4Family: true,
        },
      };
      fixture.host = Object.assign({}, hostWas, {
        memoryPhysicalBytes: 137438953472,
        memoryAvailableBytes: 91697553408,
        gpuBudgetBytes: 91697553408,
      });
      fixture.models = Object.assign({}, modelsWere, {
        models: [bigModel].concat(modelsWere.models),
      });
      const peerRunState = (st) => Object.assign({}, keptPeers, {
        peers: keptPeers.peers.map((p) => (p.self ? p : Object.assign({}, p, {
          probe: Object.assign({}, p.probe, {
            supervisor: Object.assign({}, (p.probe || {}).supervisor, {
              instance: {
                state: st, modelId: 'v41-pair-only', port: 54575,
                uptimeSeconds: 12, role: 'worker', layers: null,
                tensorParallel: true, allowControl: true,
              },
            }),
          }),
        }))),
      });
      fixture.instance = Object.assign({}, instWas, {
        state: 'off', modelId: null, port: 0, processId: null, role: null, layers: null, tensorParallel: false,
      });
      fixture.peers = peerRunState('starting');
      await sleep(1400);
      if ($('#model-picker').hidden) $('#model-picker-toggle').click();
      await sleep(300);
      const bigRow = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'v41-pair-only');
      if (bigRow) { bigRow.click(); await sleep(500); }
      const selfRingStart = rings().find((r) => r.dataset.node === 'c3db55a17267f12d');
      if (selfRingStart) { selfRingStart.dispatchEvent(new win.MouseEvent('click', { bubbles: true })); await sleep(300); }
      const selfCardStart = rings().find((r) => r.dataset.node === 'c3db55a17267f12d');
      ok('a pair-only model starting on a peer shows Starting on this machine card and side panel, not Does not fit',
        $('#topo-plan').hidden === true
        && !!$('#topo-side .role')
        && $('#topo-side .role').classList.contains('is-starting')
        && !$('#topo-side .role').classList.contains('is-over')
        && !/Does not fit/i.test($('#topo-side').textContent)
        && !!selfCardStart
        && !selfCardStart.classList.contains('is-over')
        && ((selfCardStart.querySelector('.topo-role') || {}).textContent || '').trim() === 'starting',
        JSON.stringify({
          planHidden: $('#topo-plan').hidden,
          sideCls: ($('#topo-side .role') || {}).className,
          sideText: ($('#topo-side .role') || {}).textContent,
          cardCls: selfCardStart && selfCardStart.getAttribute('class'),
          cardRole: selfCardStart && (selfCardStart.querySelector('.topo-role') || {}).textContent,
        }));
      fixture.peers = peerRunState('stopping');
      await sleep(1400);
      const selfCardStop = rings().find((r) => r.dataset.node === 'c3db55a17267f12d');
      ok('and while that pair-only model is still stopping on the peer, this machine card and side panel show Stopping, not Does not fit',
        $('#topo-plan').hidden === true
        && !!$('#topo-side .role')
        && $('#topo-side .role').classList.contains('is-stopping')
        && !$('#topo-side .role').classList.contains('is-over')
        && !/Does not fit/i.test($('#topo-side').textContent)
        && !!selfCardStop
        && !selfCardStop.classList.contains('is-over')
        && ((selfCardStop.querySelector('.topo-role') || {}).textContent || '').trim() === 'stopping',
        JSON.stringify({
          planHidden: $('#topo-plan').hidden,
          sideCls: ($('#topo-side .role') || {}).className,
          sideText: ($('#topo-side .role') || {}).textContent,
          cardCls: selfCardStop && selfCardStop.getAttribute('class'),
          cardRole: selfCardStop && (selfCardStop.querySelector('.topo-role') || {}).textContent,
        }));
      fixture.models = modelsWere;
      fixture.host = hostWas;
      fixture.instance = instWas;
      fixture.peers = peersWere;
      await sleep(1400);
      if ($('#model-picker').hidden) $('#model-picker-toggle').click();
      await sleep(300);
      const restoreRow = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'glm-4.7-air');
      if (restoreRow) { restoreRow.click(); await sleep(500); }
    }
  }

  {
    const single = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'peers.json'), 'utf8'));
    const keptPeers = fixture.peers;
    const seg = (m) => win.document.querySelector('#placement [data-placement="' + m + '"]');
    const state = {};
    for (const mode of ['single', 'pipeline', 'tensor']) {
      fixture.peers = keptPeers;
      await sleep(1300);
      setPlacement(mode);
      await sleep(500);
      const placed = seg(mode).getAttribute('aria-checked') === 'true';
      fixture.peers = { peers: [single.peers.find((p) => p.self)] };
      await sleep(1300);
      state[mode] = {
        placed,
        enabled: $('#model-launch').disabled === false,
        plan: $('#topo-plan').textContent.replace(/\s+/g, ' '),
      };
    }
    ok('one machine is offered Single, and not the two strategies that need two',
      seg('single').hidden === false && seg('pipeline').hidden === true
      && seg('tensor').hidden === true,
      ['single', 'pipeline', 'tensor'].map((m) => m + ':' + seg(m).hidden).join(' '));
    {
      const mock = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'peers.json'), 'utf8'));
      const mine = mock.peers.find((p) => p.self);
      fixture.peers = { peers: [mine, {
        name: mine.name, nodeId: mine.nodeId, host: 'localhost', port: 8000,
        model: null, seenSecondsAgo: 1, self: false, offline: false,
        probe: { answered: true, cors: true, pull: null, supervisor: {
          role: 'supervisor', loaded: true, nodeId: mine.nodeId,
          host: { memoryAvailableBytes: 96000000000, gpuBudgetBytes: 96000000000,
                  memoryPhysicalBytes: 137438953472 },
          instance: { state: 'off', modelId: null, port: 0, loading: {} },
        } },
      }] };
      await sleep(1400);
      ok('and a machine answering with this machine\u2019s own id is not a second machine',
        seg('pipeline').hidden === true && seg('tensor').hidden === true,
        ['pipeline', 'tensor'].map((m) => m + ':' + seg(m).hidden).join(' '));
      fixture.peers = { peers: [mine] };
      await sleep(1300);
    }
    ok('and it runs the model whichever way the control was left',
      ['single', 'pipeline', 'tensor'].every((m) => state[m].placed && state[m].enabled),
      ['single', 'pipeline', 'tensor'].map((m) => m + ':' + state[m].placed + '/' + state[m].enabled).join(' '));
    {
      const mock = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'peers.json'), 'utf8'));
      const mine = mock.peers.find((p) => p.self);
      const other = 'other00000000000';
      fixture.peers = { peers: [mine, {
        name: 'Other', nodeId: other, host: 'other.local', port: 8000, model: null,
        seenSecondsAgo: 1, self: false, offline: false,
        probe: { answered: true, cors: true, pull: null, supervisor: {
          role: 'supervisor', loaded: true, nodeId: other,
          host: { memoryAvailableBytes: 96000000000, gpuBudgetBytes: 96000000000,
                  memoryPhysicalBytes: 137438953472 },
          instance: { state: 'off', modelId: null, port: 0, loading: {} } } },
      }] };
      await sleep(1400);
      const withBoth = seg('pipeline').hidden === false;
      const ring = $('#topo-graph .topo-node[data-node="' + other + '"]');
      if (ring) {
        ring.dispatchEvent(new win.MouseEvent('click', { bubbles: true, shiftKey: true }));
        await sleep(800);
      }
      ok('two machines offer the strategies that need two, and taking one out keeps them, so the way back stays',
        withBoth && !!ring && seg('pipeline').hidden === false && seg('tensor').hidden === false
        && !!$('#topo-graph .topo-node.is-out[data-node="' + other + '"]'),
        'both=' + withBoth + ' ring=' + !!ring
          + ' hidden=' + ['pipeline', 'tensor'].map((m) => seg(m).hidden).join(',')
          + ' plan=' + $('#topo-plan').textContent.replace(/\s+/g, ' ').slice(0, 100));
      if (ring) {
        ring.dispatchEvent(new win.MouseEvent('click', { bubbles: true, shiftKey: true }));
        await sleep(800);
      }
      ok('and putting it back keeps them where they were',
        seg('pipeline').hidden === false && seg('tensor').hidden === false,
        ['pipeline', 'tensor'].map((m) => m + ':' + seg(m).hidden).join(' '));
      fixture.peers = { peers: [mine] };
      await sleep(1300);
    }
    ok('and all three say the same thing about where it runs',
      ['single', 'pipeline', 'tensor'].every((m) => /Single on this machine/.test(state[m].plan)),
      state.pipeline.plan.slice(0, 120) + ' || ' + state.tensor.plan.slice(0, 120));
    fixture.peers = keptPeers;
    setPlacement('single');
    await sleep(1300);
  }

  const savedPeers = fixture.peers;
  const extra = (n) => Array.from({ length: n }, (_, i) => ({
    name: 'Sample ' + i, nodeId: 'sample' + String(i).padStart(12, '0'),
    host: 'sample' + i + '.local', port: 8000, model: null, seenSecondsAgo: 1,
    self: false, offline: false,
    probe: { answered: true, cors: true, pull: null, rttMs: 0.6,
             supervisor: { host: { memoryAvailableBytes: 16000000000,
                                   memoryPhysicalBytes: 32000000000,
                                   gpuBudgetBytes: 20000000000 } } },
  }));
  try {
    fixture.peers = Object.assign({}, savedPeers, {
      peers: savedPeers.peers.concat(extra(9)),
      links: savedPeers.links.concat(extra(9).map((p) => ({
        a: 'c3db55a17267f12d', b: p.nodeId, answered: true, offline: false,
        rttMs: 0.6, from: 'self',
      }))),
    });
    await sleep(1200);
    $('#tab-models').click();
    await sleep(200);
    $('#tab-topology').click();
    await sleep(600);
    ok('more than eight machines is the compact tier',
      rings().length > 8 && rings().every((r) => r.classList.contains('is-compact')),
      String(rings().length) + ' rings');

    const many = extra(30);
    fixture.peers = Object.assign({}, savedPeers, {
      peers: savedPeers.peers.concat(many),
      links: savedPeers.links.concat(many.map((p) => ({
        a: 'c3db55a17267f12d', b: p.nodeId, answered: true, offline: false,
        rttMs: 0.6, from: 'self',
      }))),
    });
    await sleep(1200);
    $('#tab-models').click();
    await sleep(200);
    $('#tab-topology').click();
    await sleep(600);
    ok("past the map\\u2019s limit there is no map; and a summary instead; and the key for the picture goes with it",
      (rings().length === 0)
      && ($('#topo-state').hidden === false)
      && ($('#topo-legend-wrap').hidden === true),
      (String(rings().length)) + " | " + ($('#topo-state').textContent.replace(/\s+/g, ' ').slice(0, 160)));
    const rows = $$('#topo-state .topo-machine');
    const reported = parseInt(($('#topo-state .topo-state-stats b') || {}).textContent, 10);
    ok("and the machines are listed where the map was; each row carrying its name, its memory and what the plan gives it",
      (rows.length > 16 && rows.length === reported)
      && (rows.length > 0
      && rows.every((r) => (r.querySelector('.topo-machine-name') || {}).textContent)
      && rows.every((r) => (r.querySelector('.topo-machine-role') || {}).textContent)
      && rows.some((r) => /\d+(\.\d+)? (GiB|MiB) free/.test(r.textContent))),
      (rows.length + ' rows for ' + reported + ' machines') + " | " + ((rows[0] ? rows[0].textContent.replace(/\s+/g, ' ') : 'no rows')));
    if (rows.length > 1) {
      const wanted = (rows[1].querySelector('.topo-machine-name') || {}).textContent;
      rows[1].dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
      await sleep(400);
      const selected = $$('#topo-state .topo-machine')
        .filter((r) => r.getAttribute('aria-current') === 'true');
      ok('and a row selects its machine, like a ring does',
        selected.length === 1
        && (selected[0].querySelector('.topo-machine-name') || {}).textContent === wanted
        && ($('#topo-side .side-name') || {}).textContent === wanted,
        wanted + ' -> ' + ((selected[0] || {}).textContent || 'nothing selected')
          + ' | column ' + (($('#topo-side .side-name') || {}).textContent || 'empty'));
    }
  } finally {
    fixture.peers = savedPeers;
    fixture.instance = savedInstanceForPlan;
    await sleep(1200);
    $('#tab-topology').click();
    await sleep(400);
  }
}

const ONLY = (() => {
  const at = process.argv.indexOf('--only');
  const inline = process.argv.find((a) => a.startsWith('--only='));
  const names = inline ? inline.slice('--only='.length) : (at >= 0 ? process.argv[at + 1] : '');
  return String(names || '').split(',').map((n) => n.trim().toLowerCase()).filter(Boolean);
})();
const EXACT = String(process.env.CONSOLE_TEST_SUITES || '').split(',').filter(Boolean);
function wanted(name) {
  if (EXACT.length) return EXACT.includes(name);
  if (!ONLY.length) return true;
  return ONLY.some((only) => name.toLowerCase().indexOf(only) >= 0);
}

async function run(name, suiteFn) {
  if (!wanted(name)) return;
  suite = name;
  await suiteFn();
  suite = '*';
}

function dialogOpensSuite() {
  if (process.env.CONSOLE_TEST_DIALOGS) {
    fs.writeFileSync(process.env.CONSOLE_TEST_DIALOGS, JSON.stringify(dialogOpens));
    return;
  }
  checkDialogOpens(dialogOpens);
}
function checkDialogOpens(dialogOpens) {
  console.log('\n== every dialog the page opened could be seen ==');
  const blind = dialogOpens.filter((d) => d.behind);
  ok('no dialog was opened inside a hidden view', blind.length === 0,
    blind.map((d) => '#' + d.id + ' behind hidden #' + d.behind).join('; ')
      + ' | opens: ' + (dialogOpens.map((d) => d.id).join(',') || 'none'));
}

async function benchScoreSuite() {
  console.log('\n== the benchmark’s score sets: offered for their family, drawn as scores, paired in Compare ==');
  if (LIVE || PLAIN || LEGACY || READONLY) {
    console.log('  (fixtures only: the run is the fixture supervisor’s)');
    return;
  }
  const savedInstance = fixture.instance;
  const savedResults = fixture.benchResults;
  fixture.instance = Object.assign({}, fixture.instance,
    { state: 'off', modelId: null, port: 0, processId: null });
  fixture.benchBrief = null;
  fixture.bench = { active: false };
  fixture.lastBenchBody = null;
  fixture.benchDeletes = [];
  try { win.localStorage.removeItem('jucee-bench-tests'); } catch (e) { }
  const bar = () => $('#bench-runbar').textContent.replace(/\s+/g, ' ');
  const pickModel = async (id) => {
    $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
    await sleep(500);
    const row = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === id);
    if (row) row.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
    await sleep(900);
  };
  const scoreRows = () => $$('#bench-score-sets .bench-set').map((r) => r.dataset.set);
  const questionRows = () => $$('#bench-sets .bench-set').map((r) => r.dataset.set);
  const asks = () => $('#bench-asks').textContent;

  $('#tab-bench').click();
  await sleep(1200);
  await pickModel('deepseek-v4-flash');
  $('#bench-presets [data-preset="speed"]').click();
  await sleep(300);
  $('#bench-edit').click();
  await sleep(300);
  ok('the score set offered is the chosen model’s family’s alone, under its own heading',
    !$('#bench-scoring').hidden && JSON.stringify(scoreRows()) === '["v4-official"]'
    && !questionRows().some((id) => /official/.test(id)) && questionRows().includes('mmlu'),
    JSON.stringify({ score: scoreRows(), questions: questionRows() }));
  const on = $('#bench-set-on-v4-official');
  on.checked = true;
  on.dispatchEvent(new win.Event('change', { bubbles: true }));
  await sleep(300);
  ok('a score set switched on asks every case it holds', $('#bench-set-v4-official').value === '-1'
    && !$$('#bench-presets .bench-preset').some((b) => b.getAttribute('aria-pressed') === 'true'),
    $('#bench-set-v4-official').value);
  $('#bench-edit').click();
  await sleep(300);
  ok("the tests name the score set in a chip, and no thinking for a set that asks nothing; the bar counts its cases apart from questions",
    (/V4 Flash official all/.test(asks()) && !/thinking/.test(asks()))
    && (/5 prompts · 100 cases/.test(bar()) && !/questions/.test(bar())),
    (asks()) + " | " + (bar()));

  await pickModel('qwen38-flash-next');
  $('#bench-edit').click();
  await sleep(300);
  ok('another family’s model is offered its own score set and not this one',
    JSON.stringify(scoreRows()) === '["qwen38-official"]' && !/V4 Flash official/.test(asks()),
    JSON.stringify(scoreRows()) + ' | ' + asks());
  $('#bench-edit').click();
  await sleep(300);

  const v4 = fixture.models.models.find((m) => m.id === 'deepseek-v4-flash');
  const savedGguf = v4.gguf;
  const savedStreaming = v4.ssdStreaming;
  await pickModel('deepseek-v4-flash');
  v4.gguf = fixtureStreamTarget(savedGguf, 'deepseek41');
  v4.ssdStreaming = true;
  $('#tab-topology').click();
  await sleep(2500);
  setPlacement('single');
  $('#tab-bench').click();
  await sleep(1200);
  $('#bench-presets [data-preset="standard"]').click();
  await sleep(300);
  $('#bench-edit').click();
  await sleep(300);
  const readyBeforeResize = !$('#bench-run').disabled;
  const wantedSessions = 2;
  let releaseSized;
  const pendingSized = new Promise((resolve) => { releaseSized = resolve; });
  let askedSized = false;
  fixture.planGate = (body) => {
    if (body.model !== 'deepseek-v4-flash' || body.ctx !== 98373 + 512 || body.sessions !== wantedSessions) return;
    askedSized = true;
    return pendingSized;
  };
  const v41 = $('#bench-set-on-v41-official');
  if (v41) {
    v41.checked = true;
    v41.dispatchEvent(new win.Event('change', { bubbles: true }));
  }
  $('#bench-at-once').value = String(wantedSessions);
  $('#bench-at-once').dispatchEvent(new win.Event('change', { bubbles: true }));
  await until(() => askedSized, 4000);
  ok('a new benchmark context and session count wait for their matching plan with Run disabled',
    readyBeforeResize && askedSized && $('#bench-run').disabled && /Planning/.test(bar()), bar());
  $('#bench-run').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 20));
  ok('even an attempted press during planning sends no benchmark POST', !fixture.lastBenchBody,
    JSON.stringify(fixture.lastBenchBody));
  delete fixture.planGate;
  releaseSized();
  $('#bench-edit').click();
  await until(() => !$('#bench-run').disabled, 4000);
  const runnable = $('#bench-run').disabled === false;
  if (runnable) $('#bench-run').click();
  await sleep(900);
  const sent = fixture.lastBenchBody || {};
  ok('a score set’s longest case sizes the run’s context',
    sent.intelligence && sent.intelligence.sets['v41-official'] === 256
    && sent.launch && sent.launch.ctx === String(98373 + 512) && sent.launch.batchedSessions === wantedSessions
    && sent.plan && sent.plan.context === 98373 + 512,
    JSON.stringify({ runnable, scores: scoreRows(), ctx: sent.launch && sent.launch.ctx,
      plan: sent.plan && sent.plan.context, sets: sent.intelligence && sent.intelligence.sets }));
  ok('Benchmark sends the sized streamed launch body rather than starting a resident run',
    sent.launch && sent.launch.ssdStreaming === true,
    JSON.stringify(sent.launch || null));
  if (runnable) {
    $('#bench-stop').click();
    await sleep(400);
  }
  v4.gguf = savedGguf;
  v4.ssdStreaming = savedStreaming;
  fixture.benchBrief = null;
  fixture.bench = { active: false };
  await sleep(2000);

  {
    const savedCtx = v4.ctx;
    const savedGgufCtx = v4.gguf.contextLength;
    v4.ctx = 262144;
    v4.gguf = Object.assign({}, v4.gguf, { contextLength: 262144 });
    try {
      await sleep(1200);
      $('#bench-edit').click();
      await sleep(300);
      $('#bench-at-once').value = '1';
      $('#bench-at-once').dispatchEvent(new win.Event('change', { bubbles: true }));
      $('#bench-gen').value = '128';
      $('#bench-gen').dispatchEvent(new win.Event('change', { bubbles: true }));
      const setOnlyLengths = (want) => {
        for (const c of $$('#bench-lengths .bench-chip')) {
          const on = c.getAttribute('aria-pressed') === 'true';
          const should = want.includes(Number(c.dataset.length));
          if (on !== should) c.click();
        }
      };
      const setAllIntelOff = () => {
        for (const cb of $$('#bench-sets input[type="checkbox"], #bench-score-sets input[type="checkbox"]')) {
          if (cb.checked) {
            cb.checked = false;
            cb.dispatchEvent(new win.Event('change', { bubbles: true }));
          }
        }
      };
      const runAndReadCtx = async () => {
        fixture.lastBenchBody = null;
        await until(() => !$('#bench-run').hidden && !$('#bench-run').disabled, 4000);
        $('#bench-run').click();
        const got = await untilReal(() => fixture.lastBenchBody, 4000);
        const sentBody = fixture.lastBenchBody || {};
        $('#bench-stop').click();
        await sleep(300);
        fixture.benchBrief = null;
        fixture.bench = { active: false };
        await until(() => !$('#bench-run').hidden, 4000);
        return { got, launchCtx: sentBody.launch && sentBody.launch.ctx,
                 planCtx: sentBody.plan && sentBody.plan.context };
      };
      setAllIntelOff();
      setOnlyLengths([2048]);
      const r2k = await runAndReadCtx();
      setOnlyLengths([32768]);
      const r32k = await runAndReadCtx();
      setOnlyLengths([]);
      const mmluCb = $('#bench-set-on-mmlu');
      if (mmluCb && !mmluCb.checked) {
        mmluCb.checked = true;
        mmluCb.dispatchEvent(new win.Event('change', { bubbles: true }));
      }
      const thinkCb = $('#bench-thinking');
      if (thinkCb && thinkCb.checked) {
        thinkCb.checked = false;
        thinkCb.dispatchEvent(new win.Event('change', { bubbles: true }));
      }
      const rQaPlain = await runAndReadCtx();
      if (thinkCb && !thinkCb.checked) {
        thinkCb.checked = true;
        thinkCb.dispatchEvent(new win.Event('change', { bubbles: true }));
      }
      const rQaThink = await runAndReadCtx();
      if (thinkCb && thinkCb.checked) {
        thinkCb.checked = false;
        thinkCb.dispatchEvent(new win.Event('change', { bubbles: true }));
      }
      ok('Benchmark sizes launch context to chosen tests instead of inheriting saved 262K chat context',
        r2k.got && r2k.launchCtx === '4096' && r2k.planCtx === 4096
        && r32k.got && r32k.launchCtx === String(32768 + 128 + 512) && r32k.planCtx === 32768 + 128 + 512
        && rQaPlain.got && rQaPlain.launchCtx === '4096' && rQaPlain.planCtx === 4096
        && rQaThink.got && rQaThink.launchCtx === String(16384 + 2048) && rQaThink.planCtx === 16384 + 2048,
        JSON.stringify({ r2k, r32k, rQaPlain, rQaThink }));
    } finally {
      if ($('#bench-edit') && $('#bench-edit').getAttribute('aria-expanded') === 'true') {
        $('#bench-edit').click();
      }
      v4.ctx = savedCtx;
      v4.gguf = Object.assign({}, v4.gguf, { contextLength: savedGgufCtx });
      fixture.benchBrief = null;
      fixture.bench = { active: false };
      await sleep(1200);
    }
  }

  const base = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-result.json'), 'utf8'));
  const nll = (lp) => -lp.reduce((a, b) => a + b, 0) / lp.length;
  const make = (id, startedAt, cases, status) => {
    const all = cases.flatMap((c) => c.lp);
    const mean = nll(all);
    const se = Math.sqrt(all.reduce((a, v) => a + (-v - mean) ** 2, 0) / all.length) / Math.sqrt(all.length);
    const score = { set: 'v4-official', label: 'V4 Flash official', kind: 'score', asked: cases.length,
      of: status === 'stopped' ? 100 : cases.length, tokens: all.length, meanNll: +mean.toFixed(6),
      standardError: +se.toFixed(6), seconds: 4.2 };
    const summary = Object.assign({}, base.summary, { id, startedAt, finishedAt: startedAt + 60, status,
      intelligence: base.summary.intelligence.concat([score]) });
    const items = Object.assign({}, base.items, { 'v4-official': cases.map((c) => ({ id: c.id, tokens: c.lp.length,
      meanNll: +nll(c.lp).toFixed(6), lp: c.lp })) });
    return { summary, record: Object.assign({}, base, { summary, items }) };
  };
  const a = make('20261101-100000-sca1', base.summary.startedAt + 9000, [
    { id: 'case_000', lp: [-0.5, -1, -0.25, -2] },
    { id: 'case_001', lp: [-0.1, -0.3, -0.7, -1.1] },
    { id: 'case_002', lp: [-0.4, -0.4, -0.4, -0.4] }], 'done');
  const b = make('20261101-090000-scb1', base.summary.startedAt + 8000, [
    { id: 'case_000', lp: [-0.6, -1.2, -0.35, -2.1] },
    { id: 'case_001', lp: [-0.2, -0.35, -0.8, -1.3] },
    { id: 'case_002', lp: [-0.4, -0.4, -0.4, -0.4, -0.4] }], 'done');
  const cut = make('20261101-080000-scc1', base.summary.startedAt + 7000, [
    { id: 'case_000', lp: [-0.5, -1, -0.25, -2] }], 'stopped');
  fixture.benchResults = [a.summary, b.summary, cut.summary];
  fixture.benchDetails = { [a.summary.id]: a.record, [b.summary.id]: b.record, [cut.summary.id]: cut.record };
  $('#tab-topology').click();
  await sleep(300);
  $('#tab-bench').click();
  await sleep(1500);
  const rows = () => $$('#bench-history-body .bench-row');
  const rowText = (i) => (rows()[i] ? rows()[i].textContent.replace(/\s+/g, ' ') : '');
  const meanA = a.summary.intelligence[2].meanNll.toFixed(4);
  const seA = a.summary.intelligence[2].standardError.toFixed(4);
  ok("a score set’s row is its mean NLL a token with its standard error; a score set a stop cut short says how far it got, with no figure",
    (rowText(0).includes('V4 Flash official ' + meanA + ' ± ' + seA))
    && (/V4 Flash official 1 of 100 cases scored/.test(rowText(2)) && !/V4 Flash official \d\.\d{4}/.test(rowText(2))),
    (rowText(0).slice(0, 300)) + " | " + (rowText(2).slice(0, 300)));
  const latest = $('#bench-latest-bars').textContent.replace(/\s+/g, ' ');

  const compare = async () => {
    for (const r of rows().slice(0, 2)) {
      const cb = r.querySelector('input[type=checkbox]');
      if (cb && !cb.checked) {
        cb.checked = true;
        cb.dispatchEvent(new win.Event('change', { bubbles: true }));
        await sleep(200);
      }
    }
    $('#bench-compare').click();
    await sleep(1200);
  };
  await compare();
  const shiftCard = () => $$('#bench-report-body .bench-card')
    .find((c) => c.querySelector('h2') && c.querySelector('h2').textContent === 'Paired shift');
  const card = shiftCard();
  const cells = card ? $$('#bench-report-body .bench-shift tbody td').map((td) => td.textContent.replace(/\s+/g, ' ')) : [];
  const shifts = [];
  [[0, 0], [1, 1]].forEach(([i]) => a.record.items['v4-official'][i].lp
    .forEach((v, k) => shifts.push(v - b.record.items['v4-official'][i].lp[k])));
  const mean = shifts.reduce((x, y) => x + y, 0) / shifts.length;
  const se = Math.sqrt(shifts.reduce((x, d) => x + (d - mean) ** 2, 0) / shifts.length) / Math.sqrt(shifts.length);
  const firstMean = nll(a.record.items['v4-official'][0].lp.concat(a.record.items['v4-official'][1].lp));
  const want = ['V4 Flash official', '+' + mean.toFixed(5) + ' ± ' + se.toFixed(5),
    '+' + (100 * mean / firstMean).toFixed(2) + '%', 'worse', '2 of 3 8 tokens'];
  ok("Compare pairs the two runs token by token, over the cases that scored the same tokens (+1 more)",
    (JSON.stringify(cells) === JSON.stringify(want))
    && (!/case_00/.test($('#bench-report-body').textContent)
    && $$('#bench-report-body .bench-wrong').length === base.items.mmlu.filter((x) => x.ok === false).length),
    (JSON.stringify({ cells, want })) + " | " + (String($$('#bench-report-body .bench-wrong').length)));
  $('#bench-report-back').click();
  await sleep(400);
  for (const r of rows()) {
    const cb = r.querySelector('input[type=checkbox]');
    if (cb && cb.checked) {
      cb.checked = false;
      cb.dispatchEvent(new win.Event('change', { bubbles: true }));
      await sleep(150);
    }
  }

  const same = make('20261101-110000-scd1', base.summary.startedAt + 9500, [
    { id: 'case_000', lp: [-0.6, -0.9, -0.35, -1.9] },
    { id: 'case_001', lp: [-0.2, -0.2, -0.8, -1.0] },
    { id: 'case_002', lp: [-0.4, -0.4, -0.4, -0.4] }], 'done');
  fixture.benchResults = [same.summary, a.summary];
  fixture.benchDetails = { [same.summary.id]: same.record, [a.summary.id]: a.record };
  $('#tab-topology').click();
  await sleep(300);
  $('#tab-bench').click();
  await sleep(1500);
  await compare();
  const read = $$('#bench-report-body .bench-shift .bench-shift-read').map((td) => td.textContent);
  ok('a shift inside two standard errors reads as no change', JSON.stringify(read) === '["no change"]',
    JSON.stringify(read) + ' ' + (shiftCard() ? shiftCard().textContent.slice(0, 300) : 'no card'));
  $('#bench-report-back').click();
  await sleep(400);

  fixture.benchResults = savedResults;
  delete fixture.benchDetails;
  fixture.instance = savedInstance;
}

async function benchSuite() {
  console.log('\n== the benchmark: setup, tests, the run, the results and the report ==');
  if (LIVE || PLAIN || LEGACY || READONLY) {
    console.log('  (fixtures only: the run is the fixture supervisor’s)');
    return;
  }
  const savedInstance = fixture.instance;
  fixture.instance = Object.assign({}, fixture.instance,
    { state: 'off', modelId: null, port: 0, processId: null });
  fixture.benchBrief = null;
  fixture.bench = { active: false };
  fixture.benchResults = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-results.json'), 'utf8')).results;
  fixture.lastBenchBody = null;
  fixture.benchDeletes = [];
  try { win.localStorage.removeItem('jucee-bench-tests'); } catch (e) { }

  $('#tab-bench').click();
  await sleep(1200);

  $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
  await sleep(500);
  const pick = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'deepseek-v4-flash');
  if (pick) pick.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
  await sleep(900);
  const bar = () => $('#bench-runbar').textContent.replace(/\s+/g, ' ');

  {
    const planNow = () => $('#topo-plan').textContent.replace(/\s+/g, ' ');
    setPlacement('pipeline');
    await sleep(300);
    const was = planNow();
    $('#placement [data-placement="single"]').click();
    await sleep(100);
    const now = planNow();
  }
  setPlacement('pipeline');
  await sleep(700);
  const studioRing = ringFor('Mac Studio');
  if (studioRing) pressToLead(win, studioRing);
  await sleep(700);
  $('#tab-metrics').click();
  await sleep(600);
  $('#tab-bench').click();
  await sleep(900);
  {
    const savedPeers = fixture.peers;
    const worker = '9f1c02e7aa34b8d1';
    const ready = (count) => !$('#bench-run').disabled && bar().includes('Pipeline across ' + count + ' Macs');
    const allReady = await untilReal(() => ready(3), 5000);
    const pending = () => $('#bench-run').disabled
      && $('#bench-runbar-head').textContent === 'Planning…'
      && $('#topo-plan').textContent.includes('Planning…');
    let releasePlan;
    fixture.planHold = new Promise((resolve) => { releasePlan = resolve; });
    let vanished;
    try {
      fixture.peers = { ...savedPeers, peers: savedPeers.peers.filter((p) => p.nodeId !== worker) };
      vanished = await untilReal(pending, 5000);
      $('#bench-run').click();
    } finally {
      delete fixture.planHold;
      releasePlan();
    }
    const afterVanished = await untilReal(() => ready(2), 5000);
    fixture.peers = savedPeers;
    const restored = await untilReal(() => ready(3), 5000);

    const realWorker = savedPeers.peers.find((p) => p.nodeId === worker);
    const badAlias = { ...realWorker, host: 'mini-alias.local', ip: '192.0.2.10', member: false,
      probe: { ...realWorker.probe, supervisor: { ...realWorker.probe.supervisor,
        loadHeldUntil: 4102444800, loadHeldBy: 'queue:nonmember' } } };
    const aliases = [badAlias, ...savedPeers.peers];
    fixture.peers = { ...savedPeers, peers: aliases };
    const aliasReady = await untilReal(() => ready(3) && JSON.parse(fixture.lastPlanBody || '{}')
      .world?.peers?.peers?.some((p) => p.host === badAlias.host), 5000);

    const fetch = win.fetch;
    let releaseLaunch, unfreeze;
    const launch = new Promise((resolve) => { releaseLaunch = resolve; });
    const frozen = new Promise((resolve) => { unfreeze = resolve; });
    let launchAsked = false, pause = false, transfersRead = false, cleanupTick = false, bgInFlight = 0;
    const isBgRead = (path, options) => (!options?.method || options.method === 'GET')
      && path !== '/mock/peers' && path !== '/mock/models/pull' && path !== '/mock/plan';
    win.fetch = (url, options) => {
      const path = new URL(url).pathname;
      if (options?.method === 'POST' && (path === '/mock/cluster/launch' || path === '/mock/instance')) {
        launchAsked = true;
        return launch;
      }
      if (pause && path === '/mock/peers') transfersRead = true;
      if (pause && isBgRead(path, options)) {
        if (transfersRead && path === '/mock/supervisor.json') cleanupTick = true;
        return frozen.then(() => fetch(url, options));
      }
      const response = fetch(url, options);
      if (isBgRead(path, options)) {
        bgInFlight++;
        response.finally(() => { bgInFlight--; }).catch(() => {});
      }
      return path === '/mock/plan' ? response.then((reply) => pause ? frozen.then(() => reply) : reply) : response;
    };
    const refuseLaunch = () => releaseLaunch({ ok: false, status: 503,
      text: async () => '{"error":{"message":"Launch did not start"}}' });
    let stalePressBlocked = false;
    let staleDetail = null;
    try {
      $('#tab-topology').click();
      $('#model-picker-toggle').click();
      const launchModel = () => $('#model-picker-list .picker-row[data-id="deepseek-v4-flash"]');
      if (await untilReal(launchModel, 5000)) launchModel().click();
      setPlacement('pipeline');
      const launchReady = await untilReal(() => !$('#model-launch').hidden && !$('#model-launch').disabled, 5000);
      if (launchReady) $('#model-launch').click();
      if (await untilReal(() => launchAsked, 5000)) {
        $('#tab-bench').click();
        if (await untilReal(() => ready(3), 5000)) {
          pause = true;
          await untilReal(() => bgInFlight === 0, 5000);
          await sleep(50);
          fixture.peers = { ...savedPeers, peers: aliases.map((p) => p === realWorker ? { ...p, member: false } : p) };
          refuseLaunch();
          const currentRoster = await untilReal(() => cleanupTick, 5000);
          const stillArmed = ready(3);
          $('#bench-run').click();
          const pendingAfter = pending();
          staleDetail = { currentRoster, stillArmed, pendingAfter };
          stalePressBlocked = currentRoster && stillArmed && pendingAfter && !fixture.lastBenchBody;
        }
      }
    } finally {
      win.fetch = fetch;
      pause = false;
      refuseLaunch();
      unfreeze();
    }
    const afterNonmember = await untilReal(() => ready(2), 5000);
    fixture.peers = savedPeers;
    const afterRestore = await untilReal(() => ready(3), 5000);
    const results = { allReady, vanished, afterVanished, restored, aliasReady,
      stalePressBlocked, afterNonmember, afterRestore };
    ok('a Benchmark waits for a replacement plan when a worker vanishes or its last live member endpoint is lost',
      Object.values(results).every(Boolean) && !fixture.lastBenchBody,
      JSON.stringify({ ...results, staleDetail }) + ' | ' + bar());
  }
  const miniRing = ringFor('Mac mini');
  if (miniRing) miniRing.dispatchEvent(new win.MouseEvent('click', { bubbles: true, shiftKey: true }));
  await sleep(700);

  {
    const savedPeers = fixture.peers;
    const foreignOffline = { name: 'Foreign VM', nodeId: 'foreign-vm-01', host: 'foreign-vm.local', port: 47291,
      model: null, seenSecondsAgo: 0, self: false, offline: true, member: false, everMember: false,
      ip: null, route: null, cables: [], addresses: [], probe: null };
    const foreignOnline = { name: 'Foreign Mac', nodeId: 'foreign-mac-02', host: 'foreign-mac.local', port: 47291,
      model: null, seenSecondsAgo: 1, self: false, offline: false, member: false, everMember: false,
      ip: '192.168.16.99', route: null, cables: [], addresses: ['192.168.16.99'],
      probe: { answered: true, cors: true, build: 'test', rttMs: 2,
        supervisor: { role: 'supervisor', nodeId: 'foreign-mac-02', localNetworkBlocked: true,
          node: { friendlyName: 'Foreign Mac', productName: 'Mac mini' }, host: { memoryPhysicalBytes: 64 * 1024 ** 3 }, instance: { state: 'off' } } } };
    const foreignFirewall = { name: 'Foreign Firewall', nodeId: 'foreign-fw-04', host: 'foreign-fw.local', port: 47291,
      model: null, seenSecondsAgo: 1, self: false, offline: false, member: false, everMember: false,
      ip: '192.0.2.100', route: null, cables: [], addresses: ['192.0.2.100'],
      probe: { answered: true, cors: true, build: 'test', rttMs: 2,
        supervisor: { role: 'supervisor', nodeId: 'foreign-fw-04', localNetworkBlocked: false, firewallBlocked: true,
          node: { friendlyName: 'Foreign Firewall', productName: 'Mac mini' }, host: { memoryPhysicalBytes: 64 * 1024 ** 3 }, instance: { state: 'off' } } } };
    const offlineMember = { name: 'Offline Member', nodeId: 'offline-mem-03', host: 'offline-mem.local', port: 47291,
      model: null, seenSecondsAgo: 120, self: false, offline: true, member: false, everMember: true,
      ip: null, route: null, cables: [], addresses: [], probe: null };
    fixture.peers = { ...savedPeers, peers: [...savedPeers.peers, foreignOffline, foreignOnline, foreignFirewall, offlineMember],
      links: [...(savedPeers.links || []), { a: 'studio-a', b: 'foreign-vm-01', answered: false, offline: true, rttMs: null, from: 'studio-a', cables: [] }] };
    try {
      $('#tab-topology').click();
      for (let i = 0; i < 40 && !ringFor('Offline Member'); i++) await sleep(100);
      const hasOfflineMember = !!ringFor('Offline Member');
      const hidesForeignOffline = !ringFor('Foreign VM');
      const hidesForeignOnline = !ringFor('Foreign Mac') && !ringFor('Foreign Firewall');
      const bannerText = ($('#banner') || {}).textContent || '';
      const noForeignBanner = !/Foreign Mac/.test(bannerText)
        && !/Foreign Firewall/.test(bannerText)
        && !/Allow Local Network/.test(bannerText)
        && !/Allow incoming connections for jucee-engine/.test(bannerText);
      ok('Topology hides foreign non-member peers while keeping offline cluster members, and ignores foreign Local Network and Firewall banners',
        hasOfflineMember && hidesForeignOffline && hidesForeignOnline && noForeignBanner,
        'offlineMember=' + hasOfflineMember + ' hideForeignOff=' + hidesForeignOffline
        + ' hideForeignOn=' + hidesForeignOnline + ' noForeignBanner=' + noForeignBanner + ' banner=' + bannerText);
    } finally {
      fixture.peers = savedPeers;
      $('#tab-bench').click();
      await sleep(700);
    }
  }

  {
    const savedPeers = fixture.peers;
    const serving = JSON.parse(JSON.stringify(savedPeers));
    const mini = serving.peers.find((p) => p.nodeId === '9f1c02e7aa34b8d1');
    mini.probe.supervisor.instance = { state: 'ready', modelId: 'glm-5.3-flash',
      runId: 'run-glm', port: 8000, processId: 515, uptimeSeconds: 40,
      allowControl: true, role: null, layers: null, tensorParallel: false,
      exitCode: null, exitSignal: null, lastError: null, log: '' };
    fixture.peers = serving;
    await sleep(1400);
    const node = ringFor('Mac mini');
    const role = node ? ((node.querySelector('.topo-role') || {}).textContent || '') : '';
    fixture.peers = savedPeers;
    await sleep(1400);
  }

  const preset = (id) => $('#bench-presets [data-preset="' + id + '"]');
  preset('speed').click();
  await sleep(300);
  preset('standard').click();
  await sleep(300);
  $('#bench-edit').click();
  await sleep(300);
  const chips = () => $$('#bench-lengths .bench-chip');
  const pressed = () => chips().filter((c) => c.getAttribute('aria-pressed') === 'true').map((c) => Number(c.dataset.length));
  const offered = chips().map((c) => Number(c.dataset.length));
  const standard = [1024, 4096, 16384].filter((L) => offered.includes(L));
  const twoK = chips().find((c) => c.dataset.length === '2048');
  if (twoK) twoK.click();
  await sleep(300);
  $('#bench-edit').click();
  await sleep(300);
  ok("Done brings the result back; no field on the Benchmark view carries placeholder text",
    ($('#bench-editor').hidden && !$('#bench-latest').hidden
    && /custom/.test($('#bench-tests-note').textContent))
    && (!$$('#view-bench [placeholder]:not([type="search"])').length));
  const setBenchOption = (id, value) => {
    const option = $(id);
    option.value = String(value);
    option.dispatchEvent(new win.Event('change', { bubbles: true }));
  };
  const toggleLength = (length) => chips().find((c) => Number(c.dataset.length) === length).click();
  const sessions = [1, 2, 4, 8, 16];
  for (const n of sessions) setBenchOption('#bench-at-once', n);
  for (const length of [32768, 65536, 131072]) {
    toggleLength(length);
    for (const gen of [64, 128, 256, 512]) {
      setBenchOption('#bench-gen', gen);
      for (const n of sessions) setBenchOption('#bench-at-once', n);
    }
  }
  const pendingAtCapacity = $('#bench-run').disabled && $('#bench-runbar-head').textContent === 'Planning…';
  const plannedAtCapacity = await untilReal(() => $('#bench-runbar-head').textContent !== 'Planning…'
    && $('#topo-plan .plan-band'), 5000);
  ok('after 65 test sizes the latest queued Benchmark plan still resolves',
    pendingAtCapacity && plannedAtCapacity, bar());
  for (const length of [32768, 65536, 131072]) toggleLength(length);
  setBenchOption('#bench-gen', 128);
  setBenchOption('#bench-at-once', 1);

  const big = chips().find((c) => c.dataset.length === '65536');
  if (big) big.click();
  const sizedReady = await untilReal(() => !$('#bench-run').disabled
    && $('#bench-runbar-status').classList.contains('is-ok'), 5000);
  const bigNow = chips().find((c) => c.dataset.length === '65536');

  ok("a prompt past the model’s saved chat setting can be chosen (+1 more)",
    (!!bigNow && bigNow.getAttribute('aria-pressed') === 'true' && pressed().includes(65536))
    && (sizedReady && $('#bench-run').disabled === false && $('#bench-runbar-status').classList.contains('is-ok')
    && /Single avoids network hops/.test($('#topo-plan').textContent)
    && !/Single avoids network hops/.test(bar())),
    (JSON.stringify(pressed())) + " | " + (bar()));
  {
    setBenchOption('#bench-at-once', 16);
    const crowdRefused = await untilReal(() => $('#bench-run').disabled && /Too many concurrent/.test(bar()), 5000);
    const said = bar();
    const refused = crowdRefused && $('#bench-run').disabled === true && /Too many concurrent/.test(said)
      && /the plan fits 1 batched session in a pipeline, not 16/.test(said);
    setBenchOption('#bench-at-once', 1);
    const readyAgain = await untilReal(() => !$('#bench-run').disabled, 5000);
    ok('a count of requests at once the plan does not fit is not offered as runnable, and the bar says why',
      refused && readyAgain && $('#bench-run').disabled === false, said + ' | ' + bar());
  }
  $('#bench-run').click();
  const submitted = await untilReal(() => fixture.lastBenchBody, 5000);
  const sent = fixture.lastBenchBody || {};
  ok("the press sends the launch the Launch button would (+3 more)",
    submitted && (sent.launch && sent.launch.modelId === 'deepseek-v4-flash' && sent.launch.role === 'coordinator'
    && Array.isArray(sent.launch.workers) && !sent.launch.failover)
    && (sent.launch && sent.launch.ctx === String(65536 + 128 + 512)
    && sent.plan && sent.plan.context === 65536 + 128 + 512)
    && (sent.leader && sent.leader.name === 'Mac Studio'
    && sent.machines && !sent.machines.some((m) => m.name === 'Mac mini') && sent.machines.length >= 2)
    && (sent.plan && sent.plan.strategy === 'pipeline' && sent.plan.machines.every((m) => m.role)
    && sent.plan.machines.some((m) => m.leads && m.name === 'Mac Studio'))
    && fixture.benchOwner === sent.leader.nodeId,
    (JSON.stringify(sent.launch || {}).slice(0, 300)) + " | " + (JSON.stringify({ ctx: sent.launch && sent.launch.ctx, plan: sent.plan && sent.plan.context })) + " | " + (JSON.stringify({ leader: sent.leader, machines: sent.machines }).slice(0, 300)) + " | " + (JSON.stringify(sent.plan || {}).slice(0, 300)));
  ok('one request at once sends the run as it was',
    !!sent.performance && !('atOnce' in sent.performance) && !!sent.launch && sent.launch.batchedSessions === 1
      && !('batchLog' in sent.launch),
    JSON.stringify(sent.performance || null) + ' | ' + JSON.stringify((sent.launch || {}).batchedSessions));
  const wantLengths = [1024, 2048, 4096, 16384, 65536].filter((L) => offered.includes(L));

  const liveReady = await untilReal(() => !$('#bench-progress').hidden && !$('#bench-stop').hidden
    && /7 of 154 requests/.test(bar()), 5000);
  ok("the run takes the tests’ place beside the Cluster panel; and the bar is the run’s line, with its Stop",
    liveReady && ($('#bench-tests').hidden
    && !$('#bench-progress').hidden && !$('#bench-answers').hidden && !$('#bench-live-perf').hidden)
    && ($('#bench-run').hidden && !$('#bench-stop').hidden
    && $('#bench-stop').classList.contains('is-icon') && !!$('#bench-stop svg.action-face')
    && !$('#bench-stop .action-face-rest') && /Stop benchmark/.test($('#bench-stop').getAttribute('aria-label') || '')
    && /7 of 154 requests/.test(bar()) && /MMLU: question 3 of 100/.test(bar()) && /Pipeline/.test(bar())),
    (bar()));
  if (!liveReady) throw new Error('Benchmark did not start: ' + bar());
  const stepText = $$('#bench-steps .bench-step').map((s) => s.querySelector('.bench-step-label').textContent
    + ' ' + s.querySelector('.bench-step-count').textContent + (s.classList.contains('is-now') ? '*' : ''));
  const squares = $$('#bench-live-sets .bench-qgrid')[0];
  {
    const liveHeads = () => $$('#bench-live-table th').map((th) => th.textContent);
    ok('no drafter, no Drafts column', !liveHeads().includes('Drafts'), liveHeads().join('|'));
    const plain = fixture.bench.performance;
    fixture.bench = Object.assign({}, fixture.bench, { performance: [
      Object.assign({}, plain[0], { drafts: { steps: 10, accepted: 6, cycles: 10, proposed: 20 } }),
      Object.assign({}, plain[0], { target: 2048, drafts: { steps: 40, accepted: 23, cycles: 39, proposed: 0 } }),
      ...plain.slice(1),
    ] });
    await sleep(1500);
    const draftTableText = $('#bench-live-table').textContent;
    ok('a row a drafter served says what it kept, of what it proposed, in how many cycles',
      liveHeads().includes('Drafts') && /6 of 20 accepted · 10 cycles/.test(draftTableText)
        && /23 accepted · 39 cycles/.test(draftTableText) && !/of 0 accepted/.test(draftTableText),
      liveHeads().join('|') + ' ' + draftTableText.slice(0, 260));
    fixture.bench = Object.assign({}, fixture.bench, { performance: plain });
    await sleep(1500);
    fixture.bench = Object.assign({}, fixture.bench, { performance: plain.map((p, i) =>
      Object.assign({}, p, { diskRowsWaitSeconds: i === 0 ? 2 : 0 })) });
    await sleep(1500);
    ok('the live performance table calls that column the Engram wait, not a generic disk wait',
      liveHeads().includes('Engram wait') && !liveHeads().includes('Disk wait'), liveHeads().join('|'));
    fixture.bench = Object.assign({}, fixture.bench, { performance: plain });
    await sleep(1500);
    const hiddenNoTelemetry = $('#bench-live-thermals').hidden;
    fixture.bench = Object.assign({}, fixture.bench, {
      telemetry: [{
        nodeId: 'c3db55a17267f12d', name: 'Studio-Machine',
        gpuClockMHz: 1617, gpuClockMHzRange: { min: 1420, max: 1617 },
        gpuTempC: 69.8, gpuTempCRange: { min: 54.0, max: 71.2 },
        cpuTempC: 58.0, cpuTempCRange: { min: 50.5, max: 60.1 },
      }],
    });
    await sleep(1500);
    const liveThermalsText = $('#bench-live-thermals').textContent.replace(/\s+/g, ' ');
    const shownWithTelemetry = !$('#bench-live-thermals').hidden;
    fixture.bench = Object.assign({}, fixture.bench, { telemetry: undefined });
    await sleep(1500);
    ok('live Benchmark Progress shows GPU clock and thermal ranges when reported and hides when absent',
      hiddenNoTelemetry === true && shownWithTelemetry === true && $('#bench-live-thermals').hidden === true
        && /1,617 MHz \(1,420\u20131,617\)/.test(liveThermalsText)
        && /69\.8 \u00b0C \(54\.0\u201371\.2\)/.test(liveThermalsText)
        && /58\.0 \u00b0C \(50\.5\u201360\.1\)/.test(liveThermalsText),
      JSON.stringify({ hiddenNoTelemetry, shownWithTelemetry, after: $('#bench-live-thermals').hidden, liveThermalsText }));
  }
  {
    const liveRowsNow = () => $$('#bench-live-table tbody tr').map((r) => r.textContent.replace(/\s+/g, ' ').trim());
    const second = ((fixture.bench.tests || {}).performance || {}).promptLengths[1];
    fixture.bench = Object.assign({}, fixture.bench, { step: 'Prompt of ' + second + ' tokens' });
    await sleep(1500);
    const liveRows = liveRowsNow();
    const before = fixture.bench;
    const perfTests = Object.assign({}, (before.tests || {}).performance, { texts: ['prose', 'code'] });
    fixture.bench = Object.assign({}, before, {
      tests: Object.assign({}, before.tests, { performance: perfTests }),
      performance: (before.performance || []).slice(0, 1).map((r) => Object.assign({}, r, { text: 'prose' })),
      step: 'Code prompt of ' + perfTests.promptLengths[0] + ' tokens' });
    await sleep(1500);
    const textCol = $$('#bench-live-table th').findIndex((th) => th.textContent === 'Text');
    const coded = liveRowsNow();
    fixture.bench = before;
    await sleep(1500);
    const css = fs.readFileSync(path.join(DIR, 'styles.css'), 'utf8');
  }
  {
    const benchBand = $$('#view-bench .plan-band');
    ok('the Benchmark screen does not call its own benchmark a refusal',
      !benchBand.some((b) => b.classList.contains('is-bad') || /Won.t run/.test(b.textContent)),
      benchBand.map((b) => b.className + ' ' + b.textContent).join(' | '));
    $('#tab-topology').click();
    await sleep(900);
    const topoBand = $('#topo-plan .plan-band');
    ok('and Topology says a benchmark is running, as a state rather than a fault',
      !!topoBand && topoBand.classList.contains('is-busy')
      && /running a benchmark|A benchmark is running/.test(topoBand.textContent) && $('#model-launch').disabled === true
      && /running a benchmark|A benchmark is running/.test($('#model-launch').title),
      topoBand ? topoBand.className + ' ' + topoBand.textContent : 'no band');
    $('#tab-bench').click();
    await sleep(900);
  }
  $('#bench-stop').click();
  await sleep(600);
  ok('Stop benchmark asks the machine that leads the benchmark', fixture.lastClusterBench?.action === 'stop'
    && fixture.lastClusterBench?.port === sent.leader.port,
    JSON.stringify(fixture.lastClusterBench));

  fixture.benchBrief = null;
  fixture.bench = { active: false, id: '20261013-101500-aa01', state: 'done' };
  await sleep(2000);
  fixture.benchOwner = null;
  const tiles = $$('#bench-tiles .bench-tile').map((t) => t.textContent);
  const historyRows = () => $$('#bench-history-body .bench-row');
  {
    const savedResults = fixture.benchResults;
    const listed = savedResults || JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-results.json'), 'utf8')).results;
    const coded = listed.map((r, i) => (i ? r : Object.assign({}, r, { performance: (r.performance || [])
      .flatMap((p) => [Object.assign({}, p, { text: 'prose' }), Object.assign({}, p, { text: 'code',
        tokensPerSecond: p.tokensPerSecond + 50, prefillTokensPerSecond: p.prefillTokensPerSecond - 1 })]) })));
    fixture.benchResults = coded;
    $('#tab-topology').click();
    await sleep(300);
    $('#tab-bench').click();
    await until(() => !!(historyRows()[0] && historyRows()[0].querySelector('.bench-text-line')), 4000);
    const decode = historyRows()[0] ? [...historyRows()[0].querySelectorAll('td')]
      .find((td) => td.querySelector('.bench-text-line')) : null;
    const lines = decode ? [...decode.querySelectorAll('.bench-text-line')].map((l) => l.textContent.replace(/\s+/g, ' ').trim()) : [];
    const bestProse = listed[0].performance.slice().sort((a, b) => b.tokensPerSecond - a.tokensPerSecond)[0];
    const foot = $$('#bench-tiles .bench-tile')[0];
    const keyWords = (id) => ($(id) && !$(id).hidden ? [...$(id).children].map((c) => c.textContent).join(',') : '');
    const pairs = foot ? [...foot.querySelectorAll('.bench-tile-v.is-pair')] : [];
    fixture.benchResults = savedResults;
    $('#tab-topology').click();
    await sleep(300);
    $('#tab-bench').click();
    await until(() => !!(historyRows()[0] && !historyRows()[0].querySelector('.bench-text-line')), 4000);
  }
  {
    const home = $('#bench-home');
    const tilesBox = $('#bench-tiles');
    const removeChild = win.Node.prototype.removeChild;
    let snapped = 0;
    home.scrollTop = 300;
    home.dispatchEvent(new win.Event('scroll'));
    win.Node.prototype.removeChild = function (child) {
      if (this === tilesBox && home.scrollTop) { home.scrollTop = 0; snapped++; }
      return removeChild.call(this, child);
    };
    await sleep(2600);
    win.Node.prototype.removeChild = removeChild;
    ok('a poll that redraws part of a screen puts back where the user scrolled, as WebKit snaps it to the top',
      snapped > 0 && home.scrollTop === 300, 'snapped ' + snapped + ' times, scrollTop ' + home.scrollTop);
    home.scrollTop = 0;
  }
  ok("a row says each set’s own score, not one sum; a row names the build it ran on, and so does the newest result",
    (/MMLU 81% · GSM8K 88%/.test(historyRows()[0].textContent))
    && (historyRows().map((r) => (r.querySelector('td.bench-build') || {}).textContent).join(',') === '2458914,1f0c2a7'
    && /· build 2458914/.test($('#bench-latest-when').textContent)),
    (historyRows()[0].textContent) + " | " + (historyRows().map((r) => r.textContent).join(' | ').slice(0, 300) + ' | ' + $('#bench-latest-when').textContent));
  {
    const row = historyRows()[0];
    const cell = (cls) => row && row.querySelector('td.' + cls);
    const css = fs.readFileSync(path.join(DIR, 'styles.css'), 'utf8');
  }
  {
    const kept = fixture.benchResults;
    const cut = Object.assign({}, kept[0], { id: '20261013-090000-cut1', startedAt: kept[0].startedAt + 3600,
      status: 'stopped', performance: [],
      intelligence: [{ set: 'mmlu', label: 'MMLU', asked: 5, of: 100, correct: 4, unanswered: 0, seconds: 199.7, thinking: false }] });
    fixture.benchResults = [cut].concat(kept);
    $('#tab-topology').click();
    await sleep(300);
    $('#tab-bench').click();
    await sleep(1500);
    const rowText = historyRows()[0] ? historyRows()[0].textContent.replace(/\s+/g, ' ') : '';
    ok('a set a stop cut short says how far it got, not a score',
      /MMLU 4 of 5 right, 5 of 100 asked/.test(rowText) && !/80%/.test(rowText), rowText.slice(0, 200));
    fixture.benchResults = kept;
    $('#tab-topology').click();
    await sleep(300);
    $('#tab-bench').click();
    await sleep(1500);
  }
  {
    const kept = fixture.benchResults;
    const pureRun = Object.assign({}, kept[0], { id: '20261013-091000-pure1', startedAt: kept[0].startedAt + 7200,
      modelId: 'ds41f-mxfp4', blend: null });
    const localRun = Object.assign({}, kept[0], { id: '20261013-090500-loc1', startedAt: kept[0].startedAt + 5400,
      modelId: 'GLM-5.3-Q2K-Q4K', blend: null });
    const prevModels = fixture.models;
    const ds4Model = fixture.models.models.find((m) => m.id === 'deepseek-v4-flash');
    const drawnText = [];
    const drawnImages = [];
    const origGetCtx = win.HTMLCanvasElement.prototype.getContext;
    const origToBlob = win.HTMLCanvasElement.prototype.toBlob;
    const origImage = win.Image;
    const origCreateUrl = win.URL.createObjectURL;
    const origRevokeUrl = win.URL.revokeObjectURL;
    try {
      const baseModels = fixture.models.models.map((m) => (m.id === 'deepseek-v4-flash'
        ? Object.assign({}, m, { title: 'DeepSeek V4 Flash Q4_K_M' }) : m));
      baseModels.push(Object.assign({}, ds4Model || {}, {
        id: 'ds41f-mxfp4', title: 'Office Chat', model: '/tmp/ds41f-mxfp4.gguf',
      }));
      fixture.models = Object.assign({}, fixture.models, { models: baseModels });
      fixture.benchResults = [pureRun, localRun].concat(kept);
      $('#tab-topology').click();
      await sleep(1200);
      $('#tab-bench').click();
      await sleep(1600);
      const rPure = historyRows().find((r) => r.dataset.id === pureRun.id);
      const rLocal = historyRows().find((r) => r.dataset.id === localRun.id);
      const rFresh = historyRows().find((r) => r.dataset.id === kept[0].id);
      const marksOk = rPure?.querySelector('.bench-tier-mark')?.dataset.tier === 'pure'
        && (rPure?.querySelector('.bench-model-text')?.textContent || '') === 'Office Chat'
        && rLocal?.querySelector('.bench-tier-mark')?.dataset.tier === 'local'
        && (rLocal?.querySelector('.bench-model-text')?.textContent || '') === 'GLM-5.3-Q2K-Q4K'
        && rFresh?.querySelector('.bench-tier-mark')?.dataset.tier === 'fresh'
        && (rFresh?.querySelector('.bench-model-text')?.textContent || '') === 'DeepSeek V4 Flash';
      const search = $('#bench-history-search');
      search.value = 'pure';
      search.dispatchEvent(new win.Event('input', { bubbles: true }));
      await sleep(200);
      const searchPureOk = historyRows().length === 1 && historyRows()[0].dataset.id === pureRun.id;
      search.value = '';
      search.dispatchEvent(new win.Event('input', { bubbles: true }));
      await sleep(200);
      win.URL.createObjectURL = () => 'blob:mock';
      win.URL.revokeObjectURL = () => {};
      win.Image = function () {
        const im = { _src: '' };
        Object.defineProperty(im, 'src', {
          get() { return im._src; },
          set(v) { im._src = String(v || ''); setTimeout(() => { if (im.onload) im.onload(); }, 0); },
        });
        return im;
      };
      win.HTMLCanvasElement.prototype.getContext = function () {
        return {
          scale() {}, fillRect() {}, strokeRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
          arcTo() {}, arc() {}, save() {}, restore() {}, setLineDash() {},
          quadraticCurveTo() {}, closePath() {}, fill() {}, stroke() {},
          drawImage: (im) => { drawnImages.push((im && im._src) || ''); },
          measureText: (s) => ({ width: String(s || '').length * 8 }),
          fillText: (s) => { drawnText.push(String(s || '')); },
          set font(v) {}, set fillStyle(v) {}, set strokeStyle(v) {}, set lineWidth(v) {},
          set textAlign(v) {}, set textBaseline(v) {},
        };
      };
      win.HTMLCanvasElement.prototype.toBlob = function (cb) { cb(new win.Blob(['png'])); };
      const freshNow = historyRows().find((r) => r.dataset.id === kept[0].id);
      if (freshNow) freshNow.click();
      await sleep(900);
      const repTag = $('#bench-report-title .bench-tier-tag');
      const reportChipText = $('#bench-report-body .bench-run-chip')?.textContent || '';
      const reportHeadOk = repTag?.dataset.tier === 'fresh'
        && /Fresh/.test(repTag?.textContent || '')
        && /DeepSeek V4 Flash/.test($('#bench-report-title')?.textContent || '')
        && !/Q4/.test($('#bench-report-title')?.textContent || '')
        && /Studio-Machine \(Apple M3 Ultra, 256 GiB\)/.test(reportChipText)
        && /Mac Studio \(Apple M2 Ultra, 192 GiB\)/.test(reportChipText);
      const pngBtn = $('#bench-report-export-menu [data-format="png"]');
      if (pngBtn) pngBtn.click();
      await sleep(250);
      const topLines = drawnText.filter((t) => !/^Quantization:/.test(t));
      const pngOk = drawnText.includes('DeepSeek V4 Flash')
        && drawnText.includes('Fresh')
        && !topLines.some((t) => /Q4_K_M|Q4/.test(t))
        && drawnImages.some((src) => src.startsWith('data:image/svg+xml'))
        && drawnText.some((t) => /Studio-Machine \(Apple M3 Ultra, 256 GiB\)/.test(t))
        && drawnText.some((t) => /Mac Studio \(Apple M2 Ultra, 192 GiB\)/.test(t))
        && drawnText.some((t) => /Quantization: Fresh = Q4/.test(t));
      $('#bench-report-back').click();
      await sleep(400);
      ok('benchmark history, search, report header, and PNG export use clean titles, tier icons, all machines with RAM, and footer quant blurb',
        marksOk && searchPureOk && reportHeadOk && pngOk,
        JSON.stringify({ marksOk, searchPureOk, reportHeadOk, pngOk, topSample: drawnText.slice(0, 8), images: drawnImages.length }));
    } finally {
      fixture.models = prevModels;
      win.URL.createObjectURL = origCreateUrl;
      win.URL.revokeObjectURL = origRevokeUrl;
      win.Image = origImage;
      win.HTMLCanvasElement.prototype.getContext = origGetCtx;
      win.HTMLCanvasElement.prototype.toBlob = origToBlob;
      fixture.benchResults = kept;
      $('#tab-topology').click();
      await sleep(300);
      $('#tab-bench').click();
      await sleep(1500);
    }
  }

  const runThen = async (end) => {
    fixture.benchBrief = { id: 'f1', state: 'running', modelId: 'deepseek-v4-flash', machines: ['Mac Studio'],
      machineIds: ['a41e07c9d5b2803f'] };
    fixture.bench = { active: true, id: 'f1', state: 'running', step: 'Prompt 1 of 3', done: 1, total: 10 };
    await sleep(2000);
    fixture.benchBrief = null;
    fixture.bench = end;
    await sleep(2000);
  };
  await runThen({ active: false, id: 'f1', state: 'failed', error: 'a model is already running' });
  ok('a failed run says so beside the press, in the supervisor’s words, and offers Run again',
    $('#bench-runbar-status').classList.contains('is-err')
    && /a model is already running/.test($('#bench-runbar-detail').textContent)
    && $('#bench-run').textContent === 'Run again', bar());
  await runThen({ active: false, id: '20261012-214502-3f1a', state: 'done' });

  historyRows()[0].click();
  await sleep(900);
  const report = () => $('#bench-report-body').textContent;
  {
    const id = '20261012-214502-3f1a';
    const card = (name) => $$('#bench-report-body .bench-card')
      .find((c) => c.querySelector('h2') && c.querySelector('h2').textContent === name);
    const plain = card('Decode');
    const coded = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-result.json'), 'utf8'));
    const prose = coded.summary.performance.map((p) => Object.assign({}, p, { text: 'prose' }));
    coded.summary.performance = prose.flatMap((p) => [p, Object.assign({}, p, { text: 'code',
      tokensPerSecond: p.tokensPerSecond + 9.5 })]);
    coded.tests.performance.texts = ['prose', 'code'];
    fixture.benchDetails = Object.assign({}, fixture.benchDetails, { [id]: coded });
    $('#bench-report-back').click();
    await sleep(400);
    historyRows()[0].click();
    await sleep(900);
    const decode = card('Decode');
    const keys = decode ? [...decode.querySelectorAll('.bench-legend > span')].map((s) => s.textContent) : [];
    const lengths = prose.length;
    delete fixture.benchDetails[id];
    $('#bench-report-back').click();
    await sleep(400);
    historyRows()[0].click();
    await sleep(900);
  }
  {
    const id = '20261012-214502-3f1a';
    const card = (name) => $$('#bench-report-body .bench-card')
      .find((c) => c.querySelector('h2') && c.querySelector('h2').textContent === name);
    const values = (c) => (c ? [...c.querySelectorAll('.bc-value')].map((t) => t.textContent) : []);
    const waited = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-result.json'), 'utf8'));
    for (const m of waited.machines || []) {
      if (m.instance) m.instance.ranWith = Object.assign({}, m.instance.ranWith, { ssdStreaming: false });
    }
    waited.summary.performance = waited.summary.performance.map((p, i) =>
      Object.assign({}, p, { diskRowsWaitSeconds: i === 1 ? 2 : 0 }));
    const cold = waited.summary.performance[1];
    const whole = (v) => new Intl.NumberFormat(undefined, { minimumFractionDigits: 0, maximumFractionDigits: 0 }).format(v);
    const off = whole(cold.promptTokens / (cold.promptTokens / cold.prefillTokensPerSecond - 2));
    fixture.benchDetails = Object.assign({}, fixture.benchDetails, { [id]: waited });
    $('#bench-report-back').click();
    await sleep(400);
    historyRows()[0].click();
    await sleep(900);
    const waitCard = card('Prefill (Engram wait excluded)');
    const waitNote = waitCard ? waitCard.querySelector('.bench-card-note').textContent : '';
    const drawn = values(waitCard);
    ok('a resident prefill that waited on Engram rows read from disk is drawn again with that specific wait taken off',
      drawn.includes(off) && values(card('Prefill')).includes(whole(cold.prefillTokensPerSecond))
        && drawn.includes(whole(waited.summary.performance[0].prefillTokensPerSecond))
        && /excludes Engram SSD wait/.test(waitNote)
        && !/GPU only|excludes SSD read wait/.test($('#bench-report-body').textContent),
      JSON.stringify({ off, drawn, prefill: values(card('Prefill')), waitNote }));
    delete fixture.benchDetails[id];
    $('#bench-report-back').click();
    await sleep(400);
    historyRows()[0].click();
    await sleep(900);
  }
  {
    const proto = win.Element.prototype;
    const was = ['scrollLeft', 'scrollTop'].map((k) => [k, Object.getOwnPropertyDescriptor(proto, k)]);
    for (const k of ['scrollLeft', 'scrollTop']) {
      const own = '__' + k;
      Object.defineProperty(proto, k, { configurable: true,
        get() { return this[own] || 0; }, set(v) { this[own] = v; } });
    }
    const wrap = $('#bench-report-body .table-wrap');
    const fold = $('#bench-report-body details');
    if (wrap) { wrap.scrollLeft = 140; wrap.dispatchEvent(new win.Event('scroll')); }
    if (fold) { fold.open = true; fold.dispatchEvent(new win.Event('toggle')); }
    await until(() => !!wrap && !wrap.isConnected, 4000);
    const again = $('#bench-report-body .table-wrap');
    const foldAgain = $('#bench-report-body details');
    if (foldAgain) foldAgain.open = false;
    for (const [k, d] of was) { if (d) Object.defineProperty(proto, k, d); else delete proto[k]; }
  }
  {
    const fold = () => $('#bench-report-body .bench-entry');
    const blocks = () => $$('#bench-report-body .bench-entry pre').map((p) => p.textContent);
    ok('a report folds away each machine\u2019s engine command line as its supervisor launched it',
      !!fold()
        && $$('#bench-report-body .bench-entry-machine').length === 2
        && blocks().length === 2
        && blocks()[0].split('\n')[0] === 'jucee-engine'
        && blocks()[0].split('\n').includes('--model DeepSeek-V4-Flash-Q4.gguf')
        && blocks()[0].split('\n').includes('--dspark')
        && blocks()[0].split('\n').includes('--ctx 32768')
        && !blocks()[1].split('\n').includes('--dspark')
        && !/\/Volumes\//.test(fold().textContent) && !/rev = /.test(fold().textContent),
      fold() ? fold().textContent.slice(0, 400) : 'no fold');
    const id = '20261012-214502-3f1a';
    const old = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-result.json'), 'utf8'));
    for (const m of old.machines || []) if (m.instance) delete m.instance.launch;
    fixture.benchDetails = Object.assign({}, fixture.benchDetails, { [id]: old });
    $('#bench-report-back').click();
    await sleep(400);
    historyRows()[0].click();
    await sleep(900);
    ok('a report from before launches were kept shows the saved entry',
      !!fold()
        && /rev = /.test(fold().textContent) && !$$('#bench-report-body .bench-entry-machine').length,
      fold() ? fold().textContent.slice(0, 300) : 'no fold');
    delete fixture.benchDetails[id];
    const ranged = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-result.json'), 'utf8'));
    ranged.machines[0].gpuClockMHz = 1617;
    ranged.machines[0].gpuClockMHzRange = { min: 1420, max: 1617 };
    ranged.machines[0].cpuTempC = 58.0;
    ranged.machines[0].cpuTempCRange = { min: 50.5, max: 60.1 };
    ranged.machines[0].gpuTempC = 69.8;
    ranged.machines[0].gpuTempCRange = { min: 54.0, max: 71.2 };
    ranged.machines[1].gpuClockMHz = 1580;
    ranged.machines[1].gpuTempC = 64.2;
    fixture.benchDetails = Object.assign({}, fixture.benchDetails, { [id]: ranged });
    $('#bench-report-back').click();
    await sleep(400);
    historyRows()[0].click();
    await sleep(900);
    const factsText = ($('#bench-report-body .bench-facts') || { textContent: '' }).textContent.replace(/\s+/g, ' ');
    const tableText = ($('#bench-report-body .bench-machines-table') || { textContent: '' }).textContent.replace(/\s+/g, ' ');
    ok('What it ran on surfaces GPU clock and thermal ranges in the summary grid and machines table, with single-point fallback',
      /GPU clock/.test(factsText) && /1,420\u20131,617 MHz/.test(factsText) && /1,580 MHz/.test(factsText)
        && /Thermals/.test(factsText) && /CPU 50\.5\u201360\.1 \u00b0C/.test(factsText)
        && /GPU 54\.0\u201371\.2 \u00b0C/.test(factsText) && /GPU 64\.2 \u00b0C/.test(factsText)
        && /1,420\u20131,617 MHz/.test(tableText) && /GPU 54\.0\u201371\.2 \u00b0C/.test(tableText),
      JSON.stringify({ factsText, tableText: tableText.slice(0, 300) }));
    const prov = JSON.parse(JSON.stringify(fixture.benchDetails[id]));
    prov.summary.strategy = 'tensor';
    prov.summary.decodeLeader = false;
    for (const m of prov.machines || []) {
      m.residentModelBytes = 64 * 1024 ** 3;
      m.instance = Object.assign({}, m.instance, {
        ranWith: Object.assign({}, (m.instance || {}).ranWith, { ssdStreaming: false }),
        diskTables: [{ table: '', gib: 0, read: '' },
          { table: 'V4.1 Engram table', gib: 94.4, read: 'peer' }],
      });
    }
    fixture.benchDetails[id] = prov;
    $('#bench-report-back').click();
    await sleep(400);
    historyRows()[0].click();
    await sleep(900);
    const fact = (label) => {
      const f = $$('#bench-report-body .bench-fact').find((x) => x.querySelector('dt')
        && x.querySelector('dt').textContent === label);
      return f && f.querySelector('dd') ? f.querySelector('dd').textContent : '';
    };
    ok('the benchmark report says whether decode weights were in RAM, names their resident size, and says which RAM the Engram table is read from',
      fact('Decode weights') === 'held in RAM on every Mac (SSD streaming off)'
        && /Studio-Machine 64(\.0)? GiB/.test(fact('Resident model'))
        && /Mac Studio 64(\.0)? GiB/.test(fact('Resident model'))
        && /read from another Mac.s RAM over the link/.test(fact('Engram table'))
        && fact('Decode work') === 'every Mac decodes the experts it holds',
      JSON.stringify({ decode: fact('Decode weights'), resident: fact('Resident model'),
        table: fact('Engram table'), work: fact('Decode work') }));
    delete fixture.benchDetails[id];
    $('#bench-report-back').click();
    await sleep(400);
    historyRows()[0].click();
    await sleep(900);
  }
  {
    const keep = $$('#bench-report-actions button').find((b) => b.textContent === 'Save as blend');
    ok('a report offers to save what it ran on as a blend', !!keep);
    if (keep) {
      fixture.lastBlendsBody = null;
      keep.click();
      await sleep(60);
      $('#blend-dialog-name').value = 'bench-keep';
      $('#blend-dialog-name').dispatchEvent(new win.Event('input', { bubbles: true }));
      $('#blend-dialog-save').click();
      await sleep(200);
      const b = fixture.lastBlendsBody || {};
      ok('and the blend is the run\u2019s model, strategy and machines, the leader first',
        b.id === 'bench-keep' && b.blend === 'deepseek-v4-flash' && b.mode === 'pipeline'
          && /^Studio-Machine, Mac Studio$/.test(b.machines || ''), JSON.stringify(b));
    }
  }
  ok("a link over two cables reads the count once and each rate once (+4 more)",
    (/rdma · 2 × Thunderbolt · 80 Gb\/s each/.test(report()) && !/160/.test(report())
    && (report().match(/2 × Thunderbolt/g) || []).length === 1)
    && (!$$('#bench-report-body th').some((th) => th.textContent === 'Experts'))
    && ($$('#bench-report-body svg.bench-chart').length >= 2)
    && (/Spec prefillran at 16k/.test(report()))
    && (/mmlu-0002/.test(report()) && /The ulnar nerve/.test(report())),
    (report().slice(0, 900)) + " | " + ($$('#bench-report-body th').map((t) => t.textContent).join('|')) + " | " + (report().slice(0, 400)));
  const ownText = () => ['#bench-report', '.bench-side', '#bench-history', '#bench-runbar']
    .map((sel) => ($(sel) || { textContent: '' }).textContent).join(' ');
  ok('no dash stands in for a value on the view', !/\u2014/.test(ownText()));

  {
    const tbl = $('.bench-machines-table');
    const heads = tbl ? $$('.bench-machines-table thead th').map((th) => th.textContent) : [];
    const col = heads.indexOf('Peak memory');
    const cell = tbl && col >= 0 ? tbl.querySelectorAll('tbody tr')[0].children[col] : null;
  }
  const actions = () => $$('#bench-report-actions button');
  const icon = (label) => actions().find((b) => b.getAttribute('aria-label') === label);
  const glyphs = ['Share this result', 'Export this result', 'Remove this result'].map(icon);
  const back = $('#bench-report-back');
  ok('the report\u2019s actions: icon back button, Save as blend in words, then share, export (PNG/JSON/Shareable JSON) and trash as unboxed glyphs',
    !!back && back.classList.contains('btn-icon') && !!back.querySelector('svg') && !back.textContent.trim()
      && glyphs.every((b) => b && b.classList.contains('btn-icon') && !!b.querySelector('svg') && !b.textContent.trim())
      && $$('#bench-report-export-menu [data-format]').map((b) => b.dataset.format).join(',') === 'png,json,shareable'
      && actions().indexOf(glyphs[0]) < actions().indexOf(glyphs[1]) && actions().indexOf(glyphs[1]) < actions().indexOf(glyphs[2]),
    actions().map((b) => b.getAttribute('aria-label') || b.textContent).join(' / '));
  {
    const mockRecord = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-result.json'), 'utf8'));
    const mockExport = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-export.json'), 'utf8'));
    const products = new Set(['Mac Studio', 'Mac mini', 'Mac Pro', 'MacBook Pro', 'MacBook Air', 'iMac', 'Mac']);
    const needles = new Set();
    const add = (v) => { if (typeof v === 'string' && v.trim().length >= 3 && !products.has(v.trim())) needles.add(v.trim()); };
    const s0 = mockRecord.summary || {};
    [s0.leader, s0.ranOn, s0.ranOnNode].concat(s0.machines || []).forEach(add);
    for (const m of mockRecord.machines || []) {
      [m.nodeId, m.name, m.host, (m.node || {}).nodeId, (m.node || {}).friendlyName].forEach(add);
      for (const a of ((m.instance || {}).launch || [])) if (/\//.test(a)) add(a);
    }
    for (const w of ((mockRecord.launch || {}).workers || [])) { add(w.host); add(w.node); }
    for (const m of ((mockRecord.plan || {}).machines || [])) { add(m.nodeId); add(m.name); }
    const shareGlyph = () => $('#bench-report-share');
    const shareItems = () => $$('#bench-report-share-menu [data-format]');
    const dialog = () => $('#share-dialog');
    const pre = () => $('#share-dialog-json');
    const stateText = () => ($('#share-dialog-state') || { textContent: '' }).textContent;
    const preDoc = () => { try { return JSON.parse(pre().textContent); } catch (e) { return null; } };
    const openShare = async () => {
      shareGlyph().click();
      await sleep(60);
      const item = shareItems().find((b) => b.dataset.format === 'community');
      if (item) item.click();
      await sleep(200);
    };
    const typeInto = async (id, value) => {
      const before = (fixture.exportAsks || []).length;
      $(id).value = value;
      $(id).dispatchEvent(new win.Event('input', { bubbles: true }));
      await untilReal(() => (fixture.exportAsks || []).length > before, 2000);
      await sleep(100);
    };
    const closeShareFromTest = () => {
      const cancel = $('#share-dialog-cancel');
      if (cancel && !cancel.hidden) cancel.click();
      else $('#share-dialog-send').click();
    };
    const escape = async () => {
      dialog().dispatchEvent(new win.Event('cancel', { cancelable: true }));
      dialog().removeAttribute('open');
      dialog().dispatchEvent(new win.Event('close'));
      await sleep(100);
    };

    ok('the share glyph is a menu of PNG and Community benchmarks, named Share this result',
      !!shareGlyph() && shareGlyph().getAttribute('aria-label') === 'Share this result'
        && shareGlyph().getAttribute('aria-haspopup') === 'menu'
        && shareItems().map((b) => b.textContent).join('|') === 'PNG|Community benchmarks'
        && shareItems().every((b) => !b.disabled),
      shareItems().map((b) => b.textContent + (b.disabled ? ' (off)' : '')).join('|'));

    const origCreateUrl = win.URL.createObjectURL;
    const origRevokeUrl = win.URL.revokeObjectURL;
    const origAnchorClick = win.HTMLAnchorElement.prototype.click;
    const blobs = [];
    const saved = [];
    win.URL.createObjectURL = (b) => { blobs.push(b); return 'blob:share-test'; };
    win.URL.revokeObjectURL = () => {};
    win.HTMLAnchorElement.prototype.click = function () { if (this.download) saved.push(this.download); };
    let savedDoc = null;
    try {
      fixture.exportAsks = [];
      $('#bench-report-export').click();
      await sleep(60);
      const formats = $$('#bench-report-export-menu [data-format]').map((b) => b.dataset.format + ':' + b.textContent);
      const item = $('#bench-report-export-menu [data-format="shareable"]');
      if (item) item.click();
      await sleep(300);
      if (blobs.length) {
        const text = await new Promise((resolve) => {
          const reader = new win.FileReader();
          reader.onload = () => resolve(String(reader.result));
          reader.onerror = () => resolve('');
          reader.readAsText(blobs[blobs.length - 1]);
        });
        try { savedDoc = JSON.parse(text); } catch (e) { savedDoc = null; }
      }
      const mockDownload = JSON.parse(JSON.stringify(mockExport));
      delete mockDownload.client.macId;
      ok('the Export menu offers PNG, JSON and Shareable JSON; Shareable JSON downloads the export, without the Mac id',
        formats.join('|') === 'png:PNG|json:JSON|shareable:Shareable JSON'
          && saved.join('|') === 'benchmark-20261012-214502-3f1a-shareable.json'
          && 'macId' in mockExport.client && savedDoc && !('macId' in savedDoc.client)
          && JSON.stringify(savedDoc) === JSON.stringify(mockDownload)
          && fixture.exportAsks.length === 1 && fixture.exportAsks[0].method === 'GET',
        JSON.stringify({ formats, saved, asks: fixture.exportAsks }));
    } finally {
      win.URL.createObjectURL = origCreateUrl;
      win.URL.revokeObjectURL = origRevokeUrl;
      win.HTMLAnchorElement.prototype.click = origAnchorClick;
    }

    fixture.directReads = [];
    fixture.exportAsks = [];
    fixture.shareSends = [];
    await openShare();
    ok('opening Community benchmarks shows the export verbatim: the JSON shown is bench-export.json',
      dialog().open && JSON.stringify(preDoc()) === JSON.stringify(mockExport)
        && fixture.exportAsks.length === 1 && fixture.exportAsks[0].method === 'POST'
        && !$('#share-dialog-send').disabled,
      JSON.stringify({ open: dialog().open, asks: fixture.exportAsks, pre: pre().textContent.slice(0, 120) }));
    const dialogText = dialog().textContent;
    const named = [...needles].filter((n) => dialogText.includes(n));
    ok('the dialog names no machine, host, node id or path from the mock record',
      needles.size > 4 && named.length === 0, JSON.stringify({ named, needles: needles.size }));

    await typeInto('#share-dialog-note', 'rig at 192.0.2.44');
    const noteAsk = fixture.exportAsks[fixture.exportAsks.length - 1] || {};
    ok('typing a note asks the export again, in the body, and shows its scrubbed answer',
      fixture.exportAsks.length === 2 && noteAsk.body && noteAsk.body.note === 'rig at 192.0.2.44'
        && !/192\.0\.2\.44|note=/.test(noteAsk.url) && preDoc() && preDoc().note === 'rig at [removed]',
      JSON.stringify({ asks: fixture.exportAsks.length, ask: noteAsk, note: preDoc() && preDoc().note }));

    await typeInto('#share-dialog-handle', 'Studio-Machine');
    ok('a public name the export refuses says why and turns Share off',
      /looks like a machine name/.test(stateText()) && $('#share-dialog-send').disabled,
      stateText());
    await typeInto('#share-dialog-handle', 'bench-fan');
    ok('nothing is sent while the dialog is open: no other host is asked, and nothing is shared',
      (fixture.directReads || []).length === 0 && fixture.shareSends.length === 0
        && fixture.exportAsks.every((a) => /^bench-export\.json\?id=20261012-214502-3f1a$/.test(a.url)),
      JSON.stringify({ direct: fixture.directReads, sends: fixture.shareSends, urls: fixture.exportAsks.map((a) => a.url) }));

    $('#share-dialog-cancel').click();
    await sleep(100);
    const afterCancel = { open: dialog().open, focus: doc.activeElement === shareGlyph() };
    await openShare();
    await escape();
    const afterEscape = { open: dialog().open, focus: doc.activeElement === shareGlyph() };
    ok('Cancel and Escape send nothing and give focus back to the share glyph',
      !afterCancel.open && afterCancel.focus && !afterEscape.open && afterEscape.focus && fixture.shareSends.length === 0,
      JSON.stringify({ afterCancel, afterEscape, sends: fixture.shareSends.length }));

    await openShare();
    await typeInto('#share-dialog-note', 'Fans on auto');
    const shownText = fixture.exportText;
    fixture.shareAnswer = null;
    $('#share-dialog-send').click();
    await sleep(200);
    const sent = fixture.shareSends[0] || {};
    ok('Share sends exactly the shown JSON, once, as application/json, to this Jucee',
      fixture.shareSends.length === 1 && sent.method === 'POST' && sent.type === 'application/json'
        && sent.url === 'bench-share.json?id=20261012-214502-3f1a'
        && sent.body && sent.body.shown === shownText && sent.body.note === 'Fans on auto'
        && JSON.stringify(JSON.parse(sent.body.shown)) === JSON.stringify(preDoc())
        && (fixture.directReads || []).length === 0,
      JSON.stringify({ sends: fixture.shareSends.length, sent: Object.assign({}, sent, { body: sent.body && Object.keys(sent.body) }) }));
    const link = $('#share-dialog-state a');
    ok('a 201 says Published and links to jucee.ai/benchmarks/#run=<id>; Share becomes Done',
      /^Published\./.test(stateText()) && !!link && link.href === 'https://jucee.ai/benchmarks/#run=abcdefgh23'
        && link.target === '_blank' && /noopener/.test(link.rel) && $('#share-dialog-send').textContent === 'Done'
        && !$('#share-dialog-send').disabled,
      JSON.stringify({ state: stateText(), href: link && link.href, button: $('#share-dialog-send').textContent }));
    $('#share-dialog-send').click();
    await sleep(100);
    const doneClosed = !dialog().open;

    const answers = [];
    for (const answer of [
      { status: 200, body: { code: 202, id: 'abcdefgh24', message: 'Thanks. This run is waiting for a quick human review before it appears.' } },
      { status: 200, body: { code: 409, id: 'abcdefgh23', error: 'duplicate', message: 'This run was already submitted.', link: 'https://jucee.ai/benchmarks/#run=abcdefgh23' } },
      { status: 200, body: { code: 400, error: 'implausible', message: 'These numbers cannot come from a Jucee run.' } },
      { status: 200, body: { code: 429, error: 'rate_limited', message: 'Too many submissions from here. Try again later.', retryAfter: 600 } },
    ]) {
      fixture.shareAnswer = answer;
      await openShare();
      $('#share-dialog-send').click();
      await sleep(200);
      answers.push(stateText());
      closeShareFromTest();
      await sleep(60);
    }
    ok('a 202, a 409, a 400 and a 429 each show the server’s answer; a 400 shows its message',
      doneClosed && /^Waiting for a quick review\.$/.test(answers[0]) && /^Already shared\.Open on jucee\.ai$/.test(answers[1])
        && answers[2] === 'These numbers cannot come from a Jucee run.'
        && answers[3] === 'Too many uploads. Try again in 10 minutes.',
      JSON.stringify({ doneClosed, answers }));

    const unreachable = 'Couldn\'t upload the benchmark. Check your internet connection and try again.';
    const noReply = 'Couldn\'t confirm the upload. Try again.';
    const gone = [];
    for (const answer of [
      { status: 502, body: { error: { type: 'unreachable', code: 'unreachable', message: unreachable } } },
      { status: 504, body: { error: { type: 'no_reply', code: 'no_reply', message: noReply } } },
      { throws: true },
      { status: 403, body: { error: { type: 'read_only', code: 'read_only', message: 'This Jucee is read-only.' } } },
    ]) {
      fixture.shareAnswer = answer;
      await openShare();
      $('#share-dialog-send').click();
      await sleep(200);
      gone.push([stateText(), $('#share-dialog-send').textContent, $('#share-dialog-send').disabled]);
      closeShareFromTest();
      await sleep(60);
    }
    let answerLate = null;
    fixture.shareAnswer = { status: 200, hold: new Promise((r) => { answerLate = r; }),
      body: { code: 201, id: 'abcdefgh24', link: 'https://jucee.ai/benchmarks/#run=abcdefgh24' } };
    const sendsBefore = (fixture.shareSends || []).length;
    await openShare();
    $('#share-dialog-send').click();
    await sleep(60);
    closeShareFromTest();
    await sleep(60);
    fixture.shareAnswer = null;
    await openShare();
    answerLate();
    await sleep(300);
    const reopened = [stateText(), $('#share-dialog-send').textContent, $('#share-dialog-send').disabled,
      (fixture.shareSends || []).length - sendsBefore];
    closeShareFromTest();
    await sleep(60);
    ok('a send that answers after its dialog closed says nothing in the dialog opened after it',
      reopened[0] === '' && reopened[1] === 'Share' && reopened[2] === false && reopened[3] === 1,
      JSON.stringify(reopened));
    fixture.shareAnswer = null;
    ok('a failed upload says so in plain words, and Share can be pressed again; this Jucee’s own refusal is shown as is',
      gone[0][0] === unreachable && gone[1][0] === noReply
        && gone[2][0] === 'Couldn’t confirm the upload. Try again.'
        && gone[3][0] === 'This Jucee is read-only.'
        && gone.slice(0, 3).every((g) => g[1] === 'Share' && g[2] === false),
      JSON.stringify(gone));
  }
  const rm = icon('Remove this result');
  if (rm) rm.click();
  await sleep(300);
  const sure = actions().find((b) => b.getAttribute('aria-label') === 'Remove result');
  if (sure) sure.click();
  await sleep(1200);
  ok('and removes it', fixture.benchDeletes.includes('bench/results/20261012-214502-3f1a')
    && !$('#bench-home').hidden && historyRows().length === 1, JSON.stringify(fixture.benchDeletes));

  fixture.benchResults = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-results.json'), 'utf8')).results;
  fixture.benchDeletes = [];
  $('#tab-topology').click();
  await sleep(300);
  $('#tab-bench').click();
  await sleep(1200);
  {
    const rowTrash = () => historyRows()[0] && historyRows()[0].querySelector('td.bench-row-act button');
    const t = rowTrash();
    if (t) t.click();
    await sleep(300);
    const asks = historyRows()[0] ? Array.from(historyRows()[0].querySelectorAll('td.bench-row-act button'))
      .map((b) => b.getAttribute('aria-label') || b.textContent) : [];
    const cross = asks[0] || '', check = asks[1] || '';
    const yes = historyRows()[0] && Array.from(historyRows()[0].querySelectorAll('button'))
      .find((b) => /^Remove the benchmark of/.test(b.getAttribute('aria-label') || ''));
    if (yes) yes.click();
    await sleep(1200);
  }

  fixture.benchResults = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-results.json'), 'utf8')).results;
  $('#tab-topology').click();
  await sleep(300);
  $('#tab-bench').click();
  await sleep(1200);
  {
    const cell = historyRows()[0].querySelector('td.bench-pick');
    if (cell) cell.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
    await sleep(300);
    const after = historyRows()[0].querySelector('input[type=checkbox]');
    const box = historyRows()[0].querySelector('input[type=checkbox]');
    if (box) box.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
    await sleep(300);
  }
  {
    const stoppedId = '20261011-093011-0b2c';
    const stopped = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-result.json'), 'utf8'));
    stopped.summary = Object.assign({}, stopped.summary, { id: stoppedId, status: 'stopped', error: 'The run was stopped.' });
    fixture.benchDetails = Object.assign({}, fixture.benchDetails, { [stoppedId]: stopped });
    const row = historyRows().find((r) => r.dataset.id === stoppedId);
    if (row) row.click();
    await sleep(900);
    const glyph = $('#bench-report-share');
    if (glyph) glyph.click();
    await sleep(60);
    const item = $('#bench-report-share-menu [data-format="community"]');
    ok('a run that did not finish shows Community benchmarks disabled, with the reason as its title',
      !!item && item.disabled && item.title === 'This run did not finish, so it cannot be shared.',
      item ? item.outerHTML : 'no item');
    delete fixture.benchDetails[stoppedId];
    $('#bench-report-back').click();
    await sleep(400);
  }
  {
    const listed = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-results.json'), 'utf8')).results;
    const id = listed[0].id;
    const seen = async (upload) => {
      fixture.benchResults = listed.map((r) => (r.id === id ? Object.assign({}, r, { upload }) : r));
      $('#tab-topology').click();
      await sleep(300);
      $('#tab-bench').click();
      await sleep(1200);
      const latestBox = $('#bench-latest-upload');
      const latestLine = latestBox && !latestBox.hidden ? latestBox.querySelector('.bench-run-upload') : null;
      const latestLink = latestLine && latestLine.querySelector('a');
      const barDetail = $('#bench-runbar-detail');
      const barLink = barDetail && barDetail.querySelector('a.bench-runbar-link');
      const row = historyRows().find((r) => r.dataset.id === id);
      if (row) row.click();
      await sleep(900);
      const line = $('#bench-report-body .bench-run-upload');
      const glyph = $('#bench-report-share');
      if (glyph) glyph.click();
      await sleep(60);
      const item = $('#bench-report-share-menu [data-format="community"]');
      const link = line && line.querySelector('a');
      const got = { text: line ? line.textContent : null, off: !!line && line.classList.contains('is-off'),
                    link: link ? link.getAttribute('href') : null, item: item ? item.textContent : null,
                    latestText: latestLine ? latestLine.textContent : null,
                    latestOff: !!latestLine && latestLine.classList.contains('is-off'),
                    latestLink: latestLink ? latestLink.getAttribute('href') : null,
                    latestHidden: !!latestBox && latestBox.hidden,
                    barText: barDetail ? barDetail.textContent : null,
                    barLink: barLink ? barLink.getAttribute('href') : null };
      $('#bench-report-back').click();
      await sleep(400);
      return got;
    };
    const published = await seen({ state: 'published', link: 'https://jucee.ai/benchmarks/#run=abcdefgh23' });
    const waiting = await seen({ state: 'retry', message: "Couldn't reach Community Benchmarks.", next: 1 });
    const refused = await seen({ state: 'refused', message: 'These numbers cannot come from a Jucee run.' });
    const older = await seen(undefined);
    ok('a finished run says how its automatic upload went: published with a link, waiting to try again, or refused with the server\u2019s reason',
      published.text === 'On Community Benchmarks. Open' && published.link === 'https://jucee.ai/benchmarks/#run=abcdefgh23'
        && !published.off && published.item === 'Open on Community Benchmarks'
        && published.latestText === 'On Community Benchmarks. Open'
        && published.latestLink === 'https://jucee.ai/benchmarks/#run=abcdefgh23'
        && !published.latestOff && !published.latestHidden
        && /Open the report · Published$/.test(published.barText || '')
        && published.barLink === 'https://jucee.ai/benchmarks/#run=abcdefgh23'
        && waiting.text === "Not on Community Benchmarks yet. Couldn't reach Community Benchmarks. Jucee tries again on its own."
        && !waiting.off && waiting.item === 'Community benchmarks'
        && waiting.latestText === "Not on Community Benchmarks yet. Couldn't reach Community Benchmarks. Jucee tries again on its own."
        && !waiting.latestOff && !waiting.latestHidden
        && !waiting.barLink
        && refused.text === 'Community Benchmarks refused this run: These numbers cannot come from a Jucee run.' && refused.off
        && refused.latestText === 'Community Benchmarks refused this run: These numbers cannot come from a Jucee run.'
        && refused.latestOff && !refused.latestHidden
        && !refused.barLink
        && older.text === null && older.item === 'Community benchmarks'
        && older.latestText === null && older.latestHidden && !older.barLink,
      JSON.stringify({ published, waiting, refused, older }));
    fixture.benchResults = listed;
  }
  for (const r of historyRows().slice(0, 2)) {
    const cb = r.querySelector('input[type=checkbox]');
    cb.checked = true;
    cb.dispatchEvent(new win.Event('change', { bubbles: true }));
    await sleep(200);
  }
  $('#bench-compare').click();
  await sleep(1000);
  ok("the comparison draws both runs, each with its colour; and divides nothing into a percentage of the other",
    ($$('#bench-report-body .bench-run-chip').length === 2 && $$('#bench-report-body .bc-bar.is-b').length > 0
    && $$('#bench-report-body .bench-legend').length > 0)
    && (!/% (faster|slower)|[+-]\d+%/.test(report())),
    (report().slice(0, 300)));
  ok("two runs compared can be shared or saved as a PNG picture, and offer no Community benchmarks",
    !$('#bench-report-share') && !$('#bench-report-share-menu')
      && $$('#bench-report-actions button').some((b) => /^Share a picture of this comparison/.test(b.getAttribute('aria-label') || ''))
      && $$('#bench-report-actions button').some((b) => /^Save a picture of this comparison as PNG/.test(b.getAttribute('aria-label') || '')),
    $$('#bench-report-actions button').map((b) => b.getAttribute('aria-label')).join(' | '));
  $('#bench-report-back').click();
  await sleep(400);

  {
    const keptResults = fixture.benchResults;
    const base = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-result.json'), 'utf8'));
    const n = base.summary.performance.length;
    const run = (id, startedAt, scheme, hashes) => {
      const summary = Object.assign({}, base.summary, { id, startedAt, finishedAt: startedAt + 120 });
      delete summary.promptScheme;
      delete summary.atOnce;
      if (scheme) summary.promptScheme = scheme;
      summary.performance = base.summary.performance.map((pt, i) => Object.assign({}, pt,
        hashes ? { textHash: hashes[i] } : {}));
      return { summary, record: Object.assign({}, base, { summary }) };
    };
    const compareTwo = async () => {
      $('#tab-topology').click();
      await sleep(300);
      $('#tab-bench').click();
      await sleep(1500);
      for (const r of historyRows().slice(0, 2)) {
        const cb = r.querySelector('input[type=checkbox]');
        if (cb && !cb.checked) {
          cb.checked = true;
          cb.dispatchEvent(new win.Event('change', { bubbles: true }));
          await sleep(200);
        }
      }
      $('#bench-compare').click();
      await sleep(1000);
    };
    const heads = () => $$('#bench-report-body .bench-card h2').map((h) => h.textContent);
    const a = run('20261025-100000-fix1', base.summary.startedAt + 7200, 'fixed',
      Array.from({ length: n }, (_, i) => 'aaaa' + i));
    const b = run('20261025-090000-old1', base.summary.startedAt + 3600, null, null);
    fixture.benchResults = [a.summary, b.summary];
    fixture.benchDetails = { [a.summary.id]: a.record, [b.summary.id]: b.record };
    await compareTwo();
    $('#bench-report-back').click();
    await sleep(400);
    const c = run('20261025-080000-fix2', base.summary.startedAt + 1800, 'fixed',
      Array.from({ length: n }, (_, i) => (i === 0 ? 'aaaa0' : 'bbbb' + i)));
    fixture.benchResults = [a.summary, c.summary];
    fixture.benchDetails = { [a.summary.id]: a.record, [c.summary.id]: c.record };
    await compareTwo();
    const decodeCard = $$('#bench-report-body .bench-card')
      .find((cd) => cd.querySelector('h2') && cd.querySelector('h2').textContent === 'Decode');
    const note = decodeCard ? decodeCard.textContent : '';
    $('#bench-report-back').click();
    await sleep(400);
    a.summary.performance = a.summary.performance.map((p) => Object.assign({}, p, {
      requests: 16, tokensPerSecond: 248.4, perStreamTokensPerSecond: 15.5,
      steps: { together: 120, rows: 96, turns: 'the family has no native session batch' },
    }));
    fixture.benchResults = [a.summary, c.summary];
    fixture.benchDetails = { [a.summary.id]: a.record, [c.summary.id]: c.record };
    await compareTwo();
    const cardOf = (title) => $$('#bench-report-body .bench-card')
      .find((cd) => cd.querySelector('h2') && cd.querySelector('h2').textContent === title);
    const decodeCmp = cardOf('Decode') || cardOf('Decode · prose');
    const drawn = decodeCmp ? decodeCmp.querySelector('svg').getAttribute('aria-label') : '';
    const reportText = $('#bench-report-body').textContent;
    ok('Compare puts a 16-concurrent run directly in the main Decode chart beside a 1-stream run and surfaces turns notes',
      !!decodeCmp && !cardOf('Aggregate decode by concurrent streams')
        && /248/.test(drawn) && /16 concurrent/.test(decodeCmp.textContent)
        && /Took turns: the family has no native session batch/.test(reportText),
      drawn + ' | ' + (decodeCmp ? decodeCmp.textContent.slice(0, 200) : 'no decode') + ' | ' + heads().join(','));
    $('#bench-report-back').click();
    await sleep(400);
    fixture.benchResults = keptResults;
    delete fixture.benchDetails;
  }
  {
    const id = '20261012-214502-3f1a';
    const read = () => JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-result.json'), 'utf8'));
    const setSsd = (rec, on) => {
      for (const m of rec.machines || []) {
        if (m.instance) m.instance.ranWith = Object.assign({}, m.instance.ranWith, { ssdStreaming: on });
      }
      return rec;
    };
    const setWait = (rec) => {
      rec.summary.performance = rec.summary.performance.map((p, i) =>
        Object.assign({}, p, { diskRowsWaitSeconds: i === 1 ? 2 : 0 }));
      return rec;
    };
    const titles = () => $$('#bench-report-body .bench-card h2').map((h) => h.textContent);
    const savedResults = fixture.benchResults;

    fixture.benchDetails = { [id]: setSsd(setWait(read()), true) };
    $('#tab-topology').click();
    await sleep(300);
    $('#tab-bench').click();
    await sleep(1500);
    historyRows()[0].click();
    await sleep(900);
    ok('an SSD-streamed report hides the Engram-wait prefill card instead of calling it GPU only',
      !titles().includes('Prefill (Engram wait excluded)') && titles().includes('Prefill')
        && !/GPU only|excludes SSD read wait/.test($('#bench-report-body').textContent),
      titles().join(', ') + ' | ' + $('#bench-report-body').textContent.replace(/\s+/g, ' ').slice(0, 160));
    $('#bench-report-back').click();
    await sleep(400);
    fixture.benchDetails[id] = setWait(read());
    historyRows()[0].click();
    await sleep(900);
    ok('an SSD-streaming state that is missing hides the Engram-wait card rather than guessing',
      !titles().some((t) => /^Prefill \(/.test(t)) && titles().includes('Prefill')
        && !/GPU only|excludes SSD read wait/.test($('#bench-report-body').textContent),
      titles().join(', '));
    $('#bench-report-back').click();
    await sleep(400);

    const make = (rid, ssd) => {
      const rec = setSsd(setWait(read()), ssd);
      rec.summary = Object.assign({}, rec.summary, { id: rid, startedAt: rec.summary.startedAt + 172800,
        finishedAt: rec.summary.finishedAt + 172800 });
      return rec;
    };
    const pick = async () => {
      for (let i = 0; i < historyRows().length; i++) {
        const cb = historyRows()[i].querySelector('input[type=checkbox]');
        if (cb && cb.checked) {
          cb.checked = false;
          cb.dispatchEvent(new win.Event('change', { bubbles: true }));
          await sleep(150);
        }
      }
      for (let i = 0; i < Math.min(2, historyRows().length); i++) {
        const cb = historyRows()[i].querySelector('input[type=checkbox]');
        if (cb && !cb.checked) {
          cb.checked = true;
          cb.dispatchEvent(new win.Event('change', { bubbles: true }));
          await sleep(150);
        }
      }
      $('#bench-compare').click();
      await sleep(1000);
    };
    const a = make('20261026-100000-ssda', true);
    const b = make('20261026-090000-ssdb', false);
    fixture.benchResults = [a.summary, b.summary];
    fixture.benchDetails = { [a.summary.id]: a, [b.summary.id]: b };
    $('#tab-topology').click();
    await sleep(300);
    $('#tab-bench').click();
    await sleep(1500);
    await pick();
    ok('a comparison with one SSD-streamed run also hides the Engram-wait prefill card',
      $$('#bench-report-body .bench-run-chip').length === 2
        && !titles().some((t) => /^Prefill \(/.test(t))
        && !/GPU only|excludes SSD read wait/.test($('#bench-report-body').textContent),
      titles().join(', '));
    $('#bench-report-back').click();
    await sleep(400);
    const b2 = make('20261026-080000-ssdb2', true);
    fixture.benchResults = [a.summary, b2.summary];
    fixture.benchDetails = { [a.summary.id]: a, [b2.summary.id]: b2 };
    $('#tab-topology').click();
    await sleep(300);
    $('#tab-bench').click();
    await sleep(1500);
    await pick();
    ok('a comparison with both runs SSD-streamed hides the Engram-wait prefill card',
      $$('#bench-report-body .bench-run-chip').length === 2
        && !titles().some((t) => /^Prefill \(/.test(t))
        && !/GPU only|excludes SSD read wait/.test($('#bench-report-body').textContent),
      titles().join(', '));
    $('#bench-report-back').click();
    await sleep(400);
    fixture.benchResults = savedResults;
    delete fixture.benchDetails;
  }

  {
    const base = JSON.parse(fs.readFileSync(path.join(DIR, 'mock', 'bench-results.json'), 'utf8')).results;
    fixture.benchResults = Array.from({ length: 23 }, (_, i) => Object.assign({}, base[i % 2], {
      id: 'h-' + i, startedAt: base[0].startedAt - i * 3600,
      modelId: i % 3 === 0 ? 'glm-5.3-flash' : base[i % 2].modelId,
      performance: base[i % 2].performance.map((pt) => Object.assign({}, pt, { tokensPerSecond: 20 + i })),
    }));
    $('#tab-topology').click();
    await sleep(300);
    $('#tab-bench').click();
    await sleep(1500);
    const ids = () => historyRows().map((r) => r.dataset.id);
    const chips = () => $$('#bench-history-picks .bench-pick-chip').map((c) => c.textContent.replace(/\s+/g, ' '));
    const pageButton = (label) => $$('#bench-history-pages button').find((b) => b.textContent.replace(/\s+/g, '') === label);
    const tick = async (row) => {
      const cb = row && row.querySelector('input[type=checkbox]');
      if (!cb) return;
      cb.checked = true;
      cb.dispatchEvent(new win.Event('change', { bubbles: true }));
      await sleep(200);
    };
    const search = async (text) => {
      $('#bench-history-search').value = text;
      $('#bench-history-search').dispatchEvent(new win.Event('input', { bubbles: true }));
      await sleep(200);
    };
    await tick(historyRows()[0]);
    if (pageButton('2')) pageButton('2').click();
    await sleep(200);
    await tick(historyRows()[1]);
    await search('glm');
    await search('glm pipeline studio');
    await search('1f0c2a7');
    await search('');
    const ctx = $('#bench-history-ctx');
    {
      const kept = fixture.benchResults[1].performance;
      fixture.benchResults[1].performance = kept.concat([Object.assign({}, kept[0], { target: 48 })]);
      $('#tab-topology').click();
      await sleep(300);
      $('#tab-bench').click();
      await sleep(1500);
      const offeredCtx = [...ctx.options].map((o) => o.value).filter(Boolean);
      ok('the history narrows by the prompt lengths the tests offer, not every length a run was measured at',
        offeredCtx.length > 0 && !offeredCtx.includes('48'), offeredCtx.join(','));
      fixture.benchResults[1].performance = kept;
      $('#tab-topology').click();
      await sleep(300);
      $('#tab-bench').click();
      await sleep(1500);
    }
    fixture.benchResults[1].performance = fixture.benchResults[1].performance
      .map((pt) => Object.assign({}, pt, { target: 1000 }));
    $('#tab-topology').click();
    await sleep(300);
    $('#tab-bench').click();
    await sleep(1500);
    ctx.value = '16k';
    ctx.dispatchEvent(new win.Event('change', { bubbles: true }));
    await sleep(200);
    ctx.value = '';
    ctx.dispatchEvent(new win.Event('change', { bubbles: true }));
    await sleep(200);
    const sortBy = async (label) => {
      const b = $$('#bench-history-head button.bench-sort').find((x) => x.textContent.startsWith(label));
      if (b) b.click();
      await sleep(200);
    };
    await sortBy('Decode');
    const decodeTh = () => $$('#bench-history-head th').find((t) => /^Decode/.test(t.textContent));
    await sortBy('Decode');
    await search('nothing-like-this');
    const reset = $$('#bench-history-none button').find((b) => b.textContent === 'Clear search');
    if (reset) reset.click();
    await sleep(200);
    await sortBy('Started');
    for (const x of $$('#bench-history-picks .bench-pick-x')) { x.click(); await sleep(100); }
    fixture.benchResults = base;
    $('#tab-topology').click();
    await sleep(300);
    $('#tab-bench').click();
    await sleep(1200);
  }

  fixture.instance = Object.assign({}, savedInstance, { state: 'ready', modelId: 'qwen38-27b' });
  setPlacement('single');
  await sleep(700);
  const selfRing = rings().find((r) => r.dataset.node === 'c3db55a17267f12d');
  if (selfRing) pressToLead(win, selfRing);
  await sleep(1200);
  const localBlocked = $('#bench-run').disabled === true && $('#bench-runbar-status').classList.contains('is-warn')
    && /serving qwen38-27b/.test($('#bench-runbar-detail').textContent);
  fixture.benchBrief = { id: 'local-bench', state: 'running', modelId: 'qwen38-27b',
    machines: ['this machine'], machineIds: ['c3db55a17267f12d'] };
  const spare = ringFor('Mac Studio');
  if (spare) spare.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
  await sleep(1600);
  const switchShown = !$('#bench-switch').hidden && !!$('#bench-switch [data-bench-new]');
  const noteEmpty = $('#model-launch-note').textContent === '';
  const otherReady = !$('#bench-run').hidden && !$('#bench-run').disabled;
  const otherBar = bar();
  fixture.benchBrief = null;
  const local = rings().find((r) => r.dataset.node === 'c3db55a17267f12d');
  if (local) pressToLead(win, local);
  await sleep(1200);
  ok('a benchmark waits for its own busy machines and can start on a different idle machine',
    localBlocked && otherReady && switchShown && noteEmpty,
    String(localBlocked) + ' | switch=' + switchShown + ' note=' + JSON.stringify($('#model-launch-note').textContent) + ' | ' + otherBar);
  fixture.loadHeld = { loadHeldUntil: 4102444800, loadHeldBy: 'queue:gate-x' };
  await sleep(1200);
  ok('a machine a queue job holds cannot be benchmarked, and the bar names the holder',
    $('#bench-run').disabled === true && /reserved by queue:gate-x until/.test($('#bench-runbar-detail').textContent), bar());
  delete fixture.loadHeld;
  await sleep(1200);
  const planText = () => $('#topo-plan').textContent.replace(/\s+/g, ' ');
  const setupWords = () => $('#model-picker-label').textContent + ' | '
    + $$('#placement [data-placement]').filter((b) => b.getAttribute('aria-checked') === 'true')
      .map((b) => b.dataset.placement).join(',');
  const before = setupWords();
  fixture.instance = Object.assign({}, savedInstance,
    { state: 'ready', modelId: 'glm-4.7-air', tensorParallel: true, role: 'coordinator' });
  await sleep(1500);
  ok('a launch made elsewhere does not change the benchmark\u2019s setup', setupWords() === before,
    before + ' -> ' + setupWords());
  $('#tab-topology').click();
  await sleep(600);
  $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
  await sleep(500);
  const other = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'glm-4.7-air');
  if (other) other.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
  await sleep(700);
  const launchChoice = $('#model-picker-label').textContent;
  $('#tab-bench').click();
  await sleep(600);
  ok('a model chosen on Topology to launch is not the benchmark\u2019s, and the view keeps its own setup',
    !!other && launchChoice !== before.split(' | ')[0] && setupWords() === before,
    launchChoice + ' / ' + before + ' -> ' + setupWords());
  $('#tab-topology').click();
  await sleep(500);
  ok('and Topology keeps the launch\u2019s', $('#model-picker-label').textContent === launchChoice,
    $('#model-picker-label').textContent);
  $('#tab-bench').click();
  await sleep(600);
  fixture.instance = Object.assign({}, savedInstance, { state: 'ready', modelId: 'qwen38-27b' });
  await sleep(900);
  $('#tab-bench').click();
  await sleep(600);

  {
    const benchId = 'bench-remote-0001';
    const studio = fixture.peers.peers.find((p) => p.nodeId === 'a41e07c9d5b2803f');
    const savedStudio = studio.probe.supervisor;
    const savedLocalBrief = fixture.benchBrief;
    fixture.benchBrief = null;
    studio.probe.supervisor = Object.assign({}, savedStudio, {
      benchmark: { id: benchId, state: 'running', modelId: 'deepseek-v4-flash',
                   machines: [{ nodeId: 'a41e07c9d5b2803f', name: 'Mac Studio' }] },
      instance: Object.assign({}, savedStudio.instance, {
        state: 'ready', modelId: 'deepseek-v4-flash', runId: 'run-bench-remote',
        benchmark: benchId, role: 'coordinator', layers: '0:60', port: 8000 }),
    });
    $('#tab-topology').click();
    await sleep(1800);
    const studioRing = ringFor('Mac Studio');
    $('#tab-bench').click();
    await sleep(1200);
    const studioNow = ringFor('Mac Studio');
    studio.probe.supervisor = savedStudio;
    fixture.benchBrief = savedLocalBrief;
    await sleep(1200);
  }

  fixture.instance = savedInstance;
  fixture.benchBrief = null;
  fixture.bench = { active: false };
  setPlacement('single');
  await sleep(600);
}

async function transfersSuite() {
  console.log('\n== a model on its way to a machine is on the screen ==');
  if (LIVE || PLAIN || LEGACY || READONLY) {
    console.log('  (fixtures only: a transfer has to be in flight to be drawn)');
    return;
  }
  const mini = fixture.peers.peers.find((p) => p.nodeId === '9f1c02e7aa34b8d1');
  const GiB = 1024 * 1024 * 1024;
  const pull = {
    active: true, file: 'Qwen3.8-Flash-Next-Q4.gguf', host: '192.168.1.20', port: 8000,
    totalBytes: Math.round(50.1 * GiB), haveBytes: Math.round(21.3 * GiB), percent: 42,
    stage: 'receiving', error: null, registered: false, app: false, staged: false,
    generation: 0, bytesPerSecond: Math.round(1.2 * GiB),
    over: '10.99.0.1', via: 'en3', viaPort: 'Thunderbolt 1', step: 3, steps: 3,
  };
  const savedSup = mini.probe.supervisor.pull;
  mini.probe.supervisor.pull = pull;
  $('#tab-chat').click();
  await sleep(1400);
  const bannerText = () => $('#banner').textContent.replace(/\s+/g, ' ').trim();
  ok("the bar says which machine is receiving which file, and how far (+2 more)",
    ($('#banner').hidden === false
      && /Mac mini/.test(bannerText()) && /Qwen3\.8-Flash-Next-Q4\.gguf/.test(bannerText())
      && /42%/.test(bannerText()))
    && ($('#banner').dataset.severity === 'warn')
    && (/Models$/.test(bannerText()) && $('#banner').dataset.go === 'models'),
    (JSON.stringify(bannerText())) + " | " + ($('#banner').dataset.severity) + " | " + (JSON.stringify(bannerText())));
  {
    const twin = Object.assign({}, mini, { host: 'mini-again.local' });
    fixture.peers.peers.push(twin);
    await sleep(1400);
    ok('a machine known by two names is one machine receiving',
      /Mac mini/.test(bannerText()) && /Qwen3\.8-Flash-Next-Q4\.gguf/.test(bannerText()),
      JSON.stringify(bannerText()));
    fixture.peers.peers.splice(fixture.peers.peers.indexOf(twin), 1);
    await sleep(600);
  }

  $('#banner').click();
  await sleep(1000);
  const card = () => $('#models-transfers-list .transfer');
  const cardText = () => (card() ? card().textContent.replace(/\s+/g, ' ').trim() : '');
  ok("the Models screen draws the transfer (+5 more)",
    (!$('#models-transfers').hidden && !!card())
    && ($('#banner').hidden === true || !/receiving/.test(bannerText()))
    && (/Mac mini/.test(cardText()) && /Qwen3\.8-Flash-Next-Q4\.gguf/.test(cardText())
      && /file 3 of 3/.test(cardText()))
    && (/Downloaded 21\.3 \/ 50\.1 GiB/.test(cardText()) && /Speed 1\.2 GiB\/s/.test(cardText())
      && /Time left/.test(cardText()))
    && (/From this machine/.test(cardText()))
    && (/Over Thunderbolt 1 \(en3\)/.test(cardText())),
    (String($('#models-transfers').hidden)) + " | " + (JSON.stringify(bannerText())) + " | " + (cardText()) + " | " + (cardText()) + " | " + (cardText()) + " | " + (cardText()));
  mini.probe.supervisor.pull = Object.assign({}, pull, { viaPort: 'Ethernet Adapter (en3)' });
  await sleep(1400);
  mini.probe.supervisor.pull = pull;
  await sleep(1400);

  const cancelBtn = card() ? card().querySelector('button[data-action="cancel-pull"]') : null;
  mini.probe.supervisor.pull = Object.assign({}, pull, { have: pull.have + 500 * 1024 * 1024, percent: 45 });
  await sleep(1400);
  const cancelAfterTick = card() ? card().querySelector('button[data-action="cancel-pull"]') : null;
  ok('transfer progress ticks update the bar in place without replacing the Cancel button',
    !!cancelBtn && cancelBtn === cancelAfterTick && cancelBtn.isConnected,
    'sameNode=' + String(cancelBtn === cancelAfterTick) + ' connected=' + String(!!(cancelBtn && cancelBtn.isConnected)));
  mini.probe.supervisor.pull = pull;
  await sleep(800);

  const instForLaunch = fixture.instance;
  fixture.instance = Object.assign({}, instForLaunch,
    { state: 'off', modelId: null, role: null, layers: null, port: 0 });
  await sleep(600);
  const launchBtn = $('#model-launch');
  ok('the launch button says the launch is still under way',
    launchBtn.textContent === 'Fetching' && launchBtn.disabled === true
      && /on its way to Mac mini/.test(launchBtn.title || ''),
    launchBtn.textContent + ' disabled=' + launchBtn.disabled + ' | ' + launchBtn.title);
  fixture.instance = instForLaunch;
  await sleep(600);

  const cancelNow = card() ? card().querySelector('button[data-action="cancel-pull"]') : null;
  if (cancelNow) cancelNow.click();
  await sleep(900);
  ok("the cancel asks the machine receiving the weights, by address; and the transfer is gone from the screen",
    (!!fixture.lastPullStop && !!fixture.lastPullStop.host
      && fixture.lastPullStop.port === (mini.port || 8000)
      && (fixture.lastPullStop.host === mini.host || fixture.lastPullStop.host === mini.ip))
    && ($('#models-transfers').hidden === true && !card()),
    (JSON.stringify(fixture.lastPullStop || null)) + " | " + (String($('#models-transfers').hidden)));
  fixture.lastPullStop = null;
  mini.probe.supervisor.pull = pull;
  await sleep(1400);

  mini.probe.supervisor.pull = Object.assign({}, pull,
    { bytesPerSecond: null, over: null, via: null, viaPort: null, step: null, steps: null,
      host: '192.168.1.77' });
  await sleep(1400);
  ok("a transfer with no rate yet draws no speed and no time left (+4 more)",
    (!!card() && !/Speed|Time left/.test(cardText()))
    && (!/Over /.test(cardText()))
    && (!/file \d+ of/.test(cardText()))
    && (/From 192\.168\.1\.77/.test(cardText()))
    && (!/\u2014|\bn\/a\b/.test(cardText())),
    (cardText()) + " | " + (cardText()) + " | " + (cardText()) + " | " + (cardText()) + " | " + (cardText()));

  mini.probe.supervisor.pull = Object.assign({}, pull,
    { stage: 'reconnecting', bytesPerSecond: null, over: null, via: null, viaPort: null });
  await sleep(1400);
  ok("a transfer whose sender went away keeps its bytes; in amber, the way a paused fetch is",
    (/Downloaded 21\.3 \/ 50\.1 GiB/.test(cardText()) && !/Speed/.test(cardText()))
    && (!!card() && card().dataset.paused === 'true'),
    (cardText()) + " | " + (card() ? card().dataset.paused : 'no card'));

  mini.probe.supervisor.pull = pull;
  $('#tab-topology').click();
  await sleep(1400);
  const ring = ringFor('Mac mini');
  const role = ring ? ((ring.querySelector('.topo-role') || {}).textContent || '').trim() : '';
  if (ring) pressToLead(win, ring);
  await sleep(500);
  const side = $('#topo-side').textContent.replace(/\s+/g, ' ');

  const instWas = fixture.instance;
  const miniInstWas = mini.probe.supervisor.instance;
  mini.probe.supervisor.instance = { state: 'off', modelId: null, port: 0, role: null,
                                     layers: null, uptimeSeconds: 0 };
  fixture.instance = Object.assign({}, instWas, {
    state: 'starting', role: 'coordinator', layers: '0:44',
    loading: { percent: 0, label: 'waiting for Mac mini (45:output)',
               residentBytes: 0, targetBytes: 0 },
    waiting: { name: 'Mac mini', layers: '45:output' } });
  await sleep(1500);
  const runRing = ringFor('Mac mini');
  const runRole = runRing ? ((runRing.querySelector('.topo-role') || {}).textContent || '').trim() : '';
  fixture.instance = instWas;
  mini.probe.supervisor.instance = miniInstWas;
  const selfRing = rings().find((r) => r.dataset.node === 'c3db55a17267f12d');
  if (selfRing) pressToLead(win, selfRing);
  await sleep(400);

  mini.probe.supervisor.pull = savedSup;
  fixture.pull = Object.assign({}, pull, { over: null, via: null, viaPort: null, host: '192.168.1.21' });
  $('#tab-chat').click();
  await sleep(1400);

  $('#banner').click();
  await sleep(800);
  const ownCancel = card() ? card().querySelector('button[data-action="cancel-pull"]') : null;
  const ownNow = card() ? card().querySelector('button[data-action="cancel-pull"]') : null;
  if (ownNow) ownNow.click();
  await sleep(900);
  ok("and the press is this machine\\u2019s own delete, not a hop; and the card goes with the transfer",
    (fixture.lastPullDelete === true && fixture.lastPullStop === null)
    && ($('#models-transfers').hidden === true && !card()),
    ('delete=' + fixture.lastPullDelete + ' hop=' + JSON.stringify(fixture.lastPullStop)) + " | " + (String($('#models-transfers').hidden)));
  fixture.lastPullDelete = false;
  $('#tab-chat').click();
  await sleep(300);

  fixture.pull = { active: true, app: true, staged: false, file: null, host: '192.168.1.21',
                   port: 8000, totalBytes: 100, haveBytes: 10, percent: 10 };
  await sleep(1400);
  ok('an app update is not reported as a model', !/receiving/.test(bannerText()),
    JSON.stringify(bannerText()));

  fixture.pull = null;
  await sleep(1400);
  $('#tab-models').click();
  await sleep(1000);

  {
    const now = Date.now() / 1000;
    fixture.partials = [
      { file: 'DeepSeek-V4-Flash-Q2.gguf.part', base: 'DeepSeek-V4-Flash-Q2.gguf', kind: 'download',
        bytes: 13184815824, totalBytes: 97591747456, modifiedAt: now - 10 * 86400, catalogId: 'deepseek-v4-flash' },
      { file: 'GLM-5.3-Flash-Q8_0.gguf.partial', base: 'GLM-5.3-Flash-Q8_0.gguf', kind: 'conversion',
        bytes: 22703913792, modifiedAt: now - 9 * 86400 },
    ];
    fixture.partialDeletes = [];
    $('#tab-topology').click();
    await sleep(300);
    $('#tab-models').click();
    await sleep(2600);
    const rows = () => $$('#models-partials-list .partial-row');
    const rowText = (i) => (rows()[i] ? rows()[i].textContent.replace(/\s+/g, ' ') : '');
    ok('unfinished downloads are listed with what made them, their size and their age',
      !$('#models-partials').hidden && rows().length === 2
      && /DeepSeek-V4-Flash-Q2\.gguf/.test(rowText(0)) && /Download stopped/.test(rowText(0))
      && /12\.3 GiB of 90\.9 GiB/.test(rowText(0)) && /last written 10 days ago|10d ago|10 days/.test(rowText(0))
      && /Conversion stopped/.test(rowText(1)) && /--resume/.test(rowText(1)),
      rowText(0) + ' | ' + rowText(1));
    const buttons = (i) => rows()[i] ? Array.from(rows()[i].querySelectorAll('button')).map((b) => b.textContent.trim() || b.getAttribute('aria-label')) : [];
    ok('a download offers Resume and Delete; a conversion only Delete',
      buttons(0).includes('Resume') && buttons(0).some((t) => /^Delete the unfinished/.test(t))
      && !buttons(1).includes('Resume') && buttons(1).some((t) => /^Delete the unfinished/.test(t)),
      JSON.stringify([buttons(0), buttons(1)]));
    const trash = rows()[1] && rows()[1].querySelector('button.btn-icon');
    if (trash) trash.click();
    await sleep(300);
    ok('Delete asks once, in the row, before anything is sent',
      buttons(1).join('|') === 'Delete|Keep' && fixture.partialDeletes.length === 0,
      buttons(1).join('|') + ' ' + JSON.stringify(fixture.partialDeletes));
    const yes = rows()[1] && Array.from(rows()[1].querySelectorAll('button')).find((b) => b.textContent === 'Delete');
    if (yes) yes.click();
    await sleep(1200);
    ok('and removes that one file, the list redrawn from the answer',
      JSON.stringify(fixture.partialDeletes) === '["GLM-5.3-Flash-Q8_0.gguf.partial"]' && rows().length === 1,
      JSON.stringify(fixture.partialDeletes) + ' rows=' + rows().length);
    fixture.partials = [];
    await sleep(2400);
    ok('and with none left the panel is gone', $('#models-partials').hidden === true, String($('#models-partials').hidden));

    fixture.partials = [
      { file: 'Ergo-MXFP4.gguf.split', base: 'Ergo-MXFP4.gguf', kind: 'split', grouped: true,
        bytes: 80 * 1073741824, totalBytes: 540 * 1073741824, modifiedAt: now - 3600,
        catalogId: 'ergo-mxfp4', nodes: ['Studio 1', 'Studio 2', 'Studio 3'] },
    ];
    fixture.partialDeletes = [];
    await sleep(2400);
    const splitTxt = rowText(0);
    const splitTrash = rows()[0] && rows()[0].querySelector('button.btn-icon');
    const splitTrashLabel = splitTrash ? (splitTrash.getAttribute('aria-label') || '') + ' ' + (splitTrash.title || '') : '';
    ok('grouped split partial download shows one entry naming participating Macs without raw .split jargon',
      !$('#models-partials').hidden && rows().length === 1
      && /Ergo-MXFP4\.gguf/.test(splitTxt)
      && /Split download stopped/.test(splitTxt)
      && /Studio 1, Studio 2, Studio 3/.test(splitTxt)
      && !/\.split\b/.test(splitTrashLabel),
      splitTxt + ' | ' + splitTrashLabel);
    if (splitTrash) splitTrash.click();
    await sleep(300);
    ok('grouped split partial Delete asks once with cluster-wide label before sending',
      buttons(0).join('|') === 'Delete on all Macs|Keep' && fixture.partialDeletes.length === 0,
      buttons(0).join('|') + ' ' + JSON.stringify(fixture.partialDeletes));
    const splitYes = rows()[0] && Array.from(rows()[0].querySelectorAll('button')).find((b) => b.textContent === 'Delete on all Macs');
    if (splitYes) splitYes.click();
    await sleep(1200);
    ok('confirming grouped split partial Delete sends one cluster delete and clears the list',
      JSON.stringify(fixture.partialDeletes) === '["Ergo-MXFP4.gguf.split"]' && rows().length === 0 && $('#models-partials').hidden === true,
      JSON.stringify(fixture.partialDeletes) + ' rows=' + rows().length + ' hidden=' + $('#models-partials').hidden);
    fixture.partials = [];
    await sleep(800);
  }

  {
    const now = Date.now() / 1000;
    fixture.slices = [
      { modelId: 'ergo-mxfp4', model: 'Ergo-MXFP4.gguf', layers: 'token,0:20',
        bytes: 180 * 1073741824, modifiedAt: now - 3600, inUse: false, onlyCopy: true },
    ];
    await sleep(2400);
    const slicesHeading = ($('#models-slices h2') && $('#models-slices h2').textContent.trim()) || '';
    ok('the kept model parts panel heading avoids slice/cached jargon for split-download only-copy parts',
      slicesHeading === 'Model parts kept here' && !/\bslice|cached\b/i.test(slicesHeading),
      JSON.stringify(slicesHeading));
    const sRow = $$('#models-slices-list .partial-row')[0];
    const sTrash = sRow && sRow.querySelector('button.btn-icon');
    if (sTrash) sTrash.click();
    await sleep(300);
    const sConfirmRow = $$('#models-slices-list .partial-row')[0];
    const sConfirmText = sConfirmRow ? sConfirmRow.textContent.replace(/\s+/g, ' ') : '';
    ok('deleting a split model part warns plainly that it removes the cluster\u2019s only copy',
      !!sConfirmRow && /only copy/i.test(sConfirmText),
      sConfirmText);
    fixture.slices = [];
    await sleep(800);
  }

  {
    const now = Date.now() / 1000;
    fixture.slices = [
      { modelId: 'glm-4.7-air', model: 'GLM-4.7-Air-Q4.gguf', layers: 'token,0:13,20:output',
        bytes: 42 * 1073741824, modifiedAt: now - 3 * 86400, inUse: false },
      { model: 'Other-Model.gguf', layers: '14:output', bytes: 20 * 1073741824,
        modifiedAt: now - 3600, inUse: true, inUseLayers: '14:output' },
    ];
    fixture.sliceDeletes = [];
    $('#tab-topology').click();
    await sleep(300);
    $('#tab-models').click();
    await sleep(2600);
    const srows = () => $$('#models-slices-list .partial-row');
    const stext = (i) => (srows()[i] ? srows()[i].textContent.replace(/\s+/g, ' ') : '');
    ok('cached slices are listed: the model, its layers in words, the disk it holds, when it was last used',
      !$('#models-slices').hidden && srows().length === 2
      && /token embeddings, layers 0\u201313, layers 20\u2013output/.test(stext(0)) && /42 GiB/.test(stext(0))
      && /last used 3 days ago|3d ago|3 days/.test(stext(0))
      && /Other-Model\.gguf/.test(stext(1)),
      stext(0) + ' | ' + stext(1));
    const busyTrash = srows()[1] && srows()[1].querySelector('button.btn-icon');
    ok('a slice a running model maps cannot be deleted, and says which layers',
      !!busyTrash && busyTrash.disabled === true && /layers 14\u2013output/.test(stext(1)),
      stext(1));
    const trash = srows()[0] && srows()[0].querySelector('button.btn-icon');
    if (trash) trash.click();
    await sleep(300);
    const yes = srows()[0] && Array.from(srows()[0].querySelectorAll('button')).find((b) => b.textContent === 'Delete');
    ok('Delete asks once, in the row', !!yes && fixture.sliceDeletes.length === 0, JSON.stringify(fixture.sliceDeletes));
    if (yes) yes.click();
    await sleep(1200);
    ok('and gives back that model\u2019s slice',
      JSON.stringify(fixture.sliceDeletes) === '["GLM-4.7-Air-Q4.gguf"]' && srows().length === 1,
      JSON.stringify(fixture.sliceDeletes) + ' rows=' + srows().length);
    fixture.slices = [];
    await sleep(2400);
    ok('and with none kept the panel is gone', $('#models-slices').hidden === true, String($('#models-slices').hidden));
  }
}

async function contextComboboxSuite() {
  console.log('\n== one-launch context combobox ==');
  if (LIVE || NOMODEL || LEGACY || PLAIN || READONLY) {
    console.log('  (fixtures only)');
    return;
  }
  const savedModels = fixture.models;
  const savedHost = fixture.host;
  const savedInstance = fixture.instance;
  const savedOverride = fixture.planOverride;
  const selfNode = (fixture.peers.peers || []).find((p) => p.self);
  const selfId = (selfNode && selfNode.nodeId) || 'c3db55a17267f12d';
  const museModel = {
    id: 'muse-spark-iq2xxs',
    title: 'Muse Spark',
    model: '/models/muse-spark-iq2xxs.gguf',
    ctx: 262144,
    running: false,
    ssdStreaming: false,
    gguf: {
      readable: true,
      arch: 'muse-spark',
      blockCount: 62,
      contextLength: 262144,
      fileBytes: 225485783040,
      residentBytes: 225485783040,
      diskOnlyBytes: 0,
      ds4Family: true,
    },
  };
  const altModel = {
    id: 'muse-spark-small',
    title: 'Muse Spark Small',
    model: '/models/muse-spark-small.gguf',
    ctx: 131072,
    running: false,
    ssdStreaming: false,
    gguf: {
      readable: true,
      arch: 'muse-spark',
      blockCount: 40,
      contextLength: 131072,
      fileBytes: 85899345920,
      residentBytes: 85899345920,
      diskOnlyBytes: 0,
      ds4Family: true,
    },
  };
  const cfg = {
    savedCtx: 262144,
    maxCtx: 262144,
    minCtx: 4096,
    fitCeilingCtx: 245760,
    streamCeilingCtx: 262144,
    streamsOffered: true,
    includeDupes: false,
  };
  const planReqs = [];
  const kFmt = (n) => (n % 1024 === 0 ? (n / 1024) + 'K' : String(n));
  const buildPlan = (body) => {
    if (body.model !== 'muse-spark-iq2xxs') return null;
    if (body.preview || body.bench) return null;
    const rec = Object.assign({}, body);
    delete rec.world;
    planReqs.push(rec);
    const streamed = body.streamRun === true;
    const ceilingCtx = streamed ? cfg.streamCeilingCtx : cfg.fitCeilingCtx;
    const reqCtx = body.ctx > 0 ? Number(body.ctx) : cfg.savedCtx;
    const savedFits = cfg.savedCtx <= ceilingCtx;
    const reqFits = reqCtx <= ceilingCtx;
    const bestFitCtx = ceilingCtx >= 16384
      ? Math.min(cfg.maxCtx, Math.floor(ceilingCtx / 16384) * 16384)
      : null;
    const presets = [cfg.savedCtx, bestFitCtx, 196608, 131072, 65536, 32768].filter((v) => v > 0);
    const contextOptions = [];
    const seen = new Set();
    for (const c of presets) {
      if (!cfg.includeDupes && c > cfg.maxCtx) continue;
      if (!cfg.includeDupes && seen.has(c)) continue;
      const fits = c <= ceilingCtx;
      if (!cfg.includeDupes && !fits) continue;
      seen.add(c);
      const opt = { ctx: c, fits };
      if (c === cfg.savedCtx) opt.saved = true;
      if (bestFitCtx && c === bestFitCtx) opt.bestFit = true;
      contextOptions.push(opt);
    }
    if (!cfg.includeDupes) {
      contextOptions.sort((a, b) => a.ctx - b.ctx);
    } else {
      if (bestFitCtx) contextOptions.push({ ctx: bestFitCtx, fits: true, bestFit: true });
      contextOptions.push({ ctx: cfg.maxCtx + 65536, fits: false });
    }
    const ctxPart = bestFitCtx ? ' at ' + kFmt(reqCtx) + ' context' : '';
    const refusal = reqFits ? null
      : streamed
        ? ('Single needs 235.9 GiB' + ctxPart + '. This Mac can hold 235.7 GiB.'
          + (bestFitCtx ? ' Even with SSD streaming, lower context to ' + kFmt(bestFitCtx) + ' to fit.'
            : ' Too big for this Mac, even with SSD streaming at 32K.'))
        : ('Single needs 235.9 GiB' + ctxPart + '. This Mac can hold 235.7 GiB.'
          + (bestFitCtx ? ' Lower context to ' + kFmt(bestFitCtx) + ' to fit.' : '')
          + (cfg.streamsOffered ? ' Turn on SSD streaming to run it from disk.' : ''));
    const issues = refusal
      ? [{ level: 'error', size: true, text: refusal }]
      : [{ level: 'info', text: 'Fits on this machine.' }];
    const launchBody = reqFits
      ? Object.assign({ mode: body.placement || 'single' },
          streamed ? { ssdStreaming: true } : {},
          body.ctx > 0 ? { ctx: String(body.ctx) } : {})
      : null;
    return {
      leader: selfId,
      picked: selfId,
      streams: streamed,
      launchStreamsOffered: cfg.streamsOffered,
      requestedCtx: reqCtx,
      savedCtx: cfg.savedCtx,
      maxCtx: cfg.maxCtx,
      minCtx: cfg.minCtx,
      bestFitCtx,
      savedCtxFits: savedFits,
      contextOptions,
      refusal,
      kvCache: 0,
      ceilings: [{ id: selfId, ceiling: 253080944640 }],
      planNodes: [selfId],
      body: launchBody,
      plan: {
        model: 'muse-spark-iq2xxs',
        mode: body.placement || 'single',
        ok: reqFits,
        blocks: 62,
        bytes: 225485783040,
        nodes: [{ id: selfId, self: true }],
        leftOut: [],
        per: [{ id: selfId, cost: reqFits ? 245000000000 : 253295693004, layers: '0:output' }],
        issues,
      },
    };
  };
  const waitFor = async (fn, ms = 1600) => {
    const end = Date.now() + ms;
    while (Date.now() < end) {
      if (fn()) return true;
      await sleep(40);
    }
    return !!fn();
  };
  const setInput = (el, val) => {
    el.value = val;
    el.dispatchEvent(new win.Event('input', { bubbles: true }));
  };
  const pressKey = (el, key) => {
    el.dispatchEvent(new win.KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
  };

  try {
    fixture.planOverride = buildPlan;
    fixture.instance = Object.assign({}, savedInstance, { state: 'off', modelId: null, port: 0, processId: null });
    fixture.models = Object.assign({}, savedModels, { canControl: true, models: [museModel, altModel].concat(savedModels.models) });
    fixture.host = {
      memoryAvailableBytes: 253080944640,
      memoryPhysicalBytes: 274877906944,
      memoryCeilingBytes: 253080944640,
      gpuBudgetBytes: 253080944640,
    };
    $('#tab-topology').click();
    await sleep(300);
    if ($('#model-picker').hidden) $('#model-picker-toggle').click();
    await sleep(250);
    const musePick = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'muse-spark-iq2xxs');
    if (musePick) musePick.click();
    await sleep(400);
    setPlacement('single');
    await waitFor(() => !!$('#plan-ctx'));

    const controls = $$('#topo-plan .plan-text > .plan-control');
    const ctxRow = $('#plan-ctx');
    const ctxTrigger = $('#plan-ctx-trigger');
    const ctxPop = $('#plan-ctx-popover');
    const ctxInput = $('#plan-ctx-input');
    const ctxMenu = $('#plan-ctx-listbox');
    const triggerVal = () => (($('#plan-ctx-trigger .plan-ctx-trigger-val') || {}).textContent || '').trim();
    const infoBtn = ctxRow && ctxRow.querySelector('.plan-ctx-info-btn');
    const infoTip = ctxRow && ctxRow.querySelector('.plan-ctx-tip');
    ok('context combobox renders as a .plan-control row above SSD streaming with Context label and exact saved tooltip',
      !!ctxRow && controls.length >= 2 && controls[0] === ctxRow
      && /SSD streaming/.test(controls[1].textContent)
      && !!infoBtn && !!infoTip
      && infoTip.textContent.trim() === 'Only for this launch. Your saved Context (256K) stays the same.'
      && !/262,144|245,760|196,608/.test(ctxRow.textContent),
      JSON.stringify({ count: controls.length, firstId: controls[0] && controls[0].id,
        tip: infoTip && infoTip.textContent.trim(), rowText: ctxRow && ctxRow.textContent.replace(/\s+/g, ' ').slice(0, 140) }));

    ok('closed trigger shows current context in K in red when refused, never auto-lowers, and keeps Launch disabled',
      !!ctxTrigger && triggerVal() === '256K'
      && ctxTrigger.classList.contains('is-err')
      && ctxTrigger.getAttribute('aria-haspopup') === 'dialog'
      && ctxTrigger.getAttribute('aria-expanded') === 'false'
      && ctxTrigger.getAttribute('aria-controls') === 'plan-ctx-popover'
      && !!ctxPop && ctxPop.hidden === true
      && !!ctxInput && ctxInput.getAttribute('role') === 'combobox'
      && ctxInput.getAttribute('aria-controls') === 'plan-ctx-listbox'
      && !!ctxMenu && ctxMenu.getAttribute('role') === 'listbox'
      && $('#model-launch').disabled === true,
      JSON.stringify({ val: triggerVal(), err: ctxTrigger && ctxTrigger.classList.contains('is-err'),
        expanded: ctxTrigger && ctxTrigger.getAttribute('aria-expanded'), launchDisabled: $('#model-launch').disabled }));

    if (infoBtn) infoBtn.click();
    await sleep(60);
    ok('clicking the info icon opens the saved-context tooltip',
      !!ctxRow && ctxRow.querySelector('.plan-ctx-info').classList.contains('is-open')
      && infoBtn.getAttribute('aria-expanded') === 'true',
      String(infoBtn && infoBtn.getAttribute('aria-expanded')));
    pressKey(doc, 'Escape');
    await sleep(60);

    ctxTrigger.click();
    await sleep(60);
    const openOpts = $$('#plan-ctx-listbox [role="option"]');
    const openTexts = openOpts.map((o) => o.textContent.replace(/\s+/g, ' ').trim());
    const bestOpt = openOpts[openOpts.length - 1];
    ok('opening the trigger shows focused empty input inside popover, keeps red trigger, and lists only fitting K presets in ascending order',
      ctxTrigger.getAttribute('aria-expanded') === 'true'
      && ctxTrigger.classList.contains('is-err')
      && ctxPop.hidden === false
      && doc.activeElement === ctxInput
      && ctxInput.value === ''
      && ctxInput.placeholder === 'Type a size (e.g. 200K)'
      && ctxInput.getAttribute('aria-expanded') === 'true'
      && !$('#plan-ctx-opt-custom')
      && !$('#plan-ctx-popover .plan-ctx-hint')
      && openOpts.length === 5
      && openTexts[0] === '32K'
      && openTexts[1] === '64K'
      && openTexts[2] === '128K'
      && openTexts[3] === '192K'
      && openTexts[4] === '240K best fit'
      && openOpts.every((o) => !!o.querySelector('.plan-ctx-dot.is-ok') && !o.querySelector('.is-bad'))
      && !!bestOpt.querySelector('.plan-ctx-tag.is-ok')
      && !/too big|262,144|245,760|196,608|131,072|65,536|32,768/.test(ctxMenu.textContent),
      JSON.stringify({ focused: doc.activeElement === ctxInput, val: ctxInput.value,
        placeholder: ctxInput.placeholder, openTexts }));

    const urlBefore = win.location.href;
    const lsBefore = JSON.stringify(win.localStorage);
    fixture.lastModelsBody = null;
    pressKey(ctxInput, 'ArrowDown');
    await sleep(40);
    const ad0 = ctxInput.getAttribute('aria-activedescendant');
    pressKey(ctxInput, 'ArrowDown');
    await sleep(40);
    const ad1 = ctxInput.getAttribute('aria-activedescendant');
    pressKey(ctxInput, 'ArrowUp');
    await sleep(40);
    const adBack = ctxInput.getAttribute('aria-activedescendant');
    pressKey(ctxInput, 'ArrowUp');
    await sleep(40);
    const adWrap = ctxInput.getAttribute('aria-activedescendant');
    pressKey(ctxInput, 'Enter');
    await waitFor(() => $('#model-launch').disabled === false && triggerVal() === '240K');
    const pickPlanReq = planReqs[planReqs.length - 1] || {};
    ok('ArrowDown/ArrowUp/Enter picks 240K, enables Launch, clears red state, keeps streamRun null and never persists',
      ad0 === 'plan-ctx-opt-0' && ad1 === 'plan-ctx-opt-1' && adBack === 'plan-ctx-opt-0' && adWrap === 'plan-ctx-opt-4'
      && triggerVal() === '240K'
      && !$('#plan-ctx-trigger').classList.contains('is-err')
      && $('#plan-ctx-popover').hidden === true
      && $('#model-launch').disabled === false
      && pickPlanReq.ctx === 245760 && pickPlanReq.streamRun === null
      && win.location.href === urlBefore
      && JSON.stringify(win.localStorage) === lsBefore
      && fixture.lastModelsBody === null,
      JSON.stringify({ ad0, ad1, adBack, adWrap, val: triggerVal(),
        err: $('#plan-ctx-trigger').classList.contains('is-err'),
        launchDisabled: $('#model-launch').disabled, req: pickPlanReq }));

    const trigger2 = $('#plan-ctx-trigger');
    trigger2.focus();
    pressKey(trigger2, 'ArrowDown');
    await sleep(40);
    const input2 = $('#plan-ctx-input');
    const openedByKey = $('#plan-ctx-popover').hidden === false && doc.activeElement === input2;
    const reqCountBefore200 = planReqs.length;
    setInput(input2, '200k');
    await sleep(80);
    const customRowImmediate = $('#plan-ctx-opt-custom');
    const immediateNoProbe = !planReqs.slice(reqCountBefore200).some((r) => r.ctx === 204800);
    await waitFor(() => {
      const pill = $('#plan-ctx-opt-custom .plan-ctx-pill');
      return !!pill && pill.textContent.trim() === 'fits' && pill.classList.contains('is-ok');
    }, 1200);
    const probeReq200 = planReqs.slice(reqCountBefore200).find((r) => r.ctx === 204800);
    const customRow200 = $('#plan-ctx-opt-custom');
    ok('ArrowDown on trigger opens input, and typing 200k shows Use 200K with debounced green fits pill above presets',
      openedByKey && !!customRowImmediate && immediateNoProbe
      && !!probeReq200 && !!customRow200
      && customRow200.textContent.replace(/\s+/g, ' ').trim() === 'Use 200K fits'
      && !!$('#plan-ctx-listbox .plan-ctx-sep'),
      JSON.stringify({ openedByKey, immediateNoProbe, probeReq200,
        text: customRow200 && customRow200.textContent.replace(/\s+/g, ' ').trim() }));

    const ctxNodeBeforePoll = $('#plan-ctx');
    const prevSibBeforePoll = ctxNodeBeforePoll && ctxNodeBeforePoll.previousSibling;
    const titleBeforePoll = $('#topo-plan .plan-title');
    const optNodeBeforePoll = $('#plan-ctx-opt-0');
    await sleep(700);
    ok('background polls while open preserve input, focus, draft, option nodes, and preceding sibling DOM nodes without thrash',
      doc.activeElement === input2 && input2.value === '200k' && $('#plan-ctx-popover').hidden === false
      && $('#plan-ctx') === ctxNodeBeforePoll
      && !!prevSibBeforePoll && $('#plan-ctx').previousSibling === prevSibBeforePoll
      && !!titleBeforePoll && $('#topo-plan .plan-title') === titleBeforePoll
      && $('#plan-ctx-opt-0') === optNodeBeforePoll,
      JSON.stringify({ focused: doc.activeElement === input2, val: input2.value,
        popHidden: $('#plan-ctx-popover').hidden, sameCtxNode: $('#plan-ctx') === ctxNodeBeforePoll,
        samePrevSib: $('#plan-ctx') && $('#plan-ctx').previousSibling === prevSibBeforePoll,
        sameTitle: $('#topo-plan .plan-title') === titleBeforePoll,
        sameOptNode: $('#plan-ctx-opt-0') === optNodeBeforePoll }));

    let parsedAll = true;
    for (const sample of ['200K', '204800', '204,800']) {
      setInput(input2, sample);
      await sleep(40);
      const txt = ($('#plan-ctx-opt-custom .plan-ctx-custom-label') || {}).textContent || '';
      if (txt.replace(/\s+/g, ' ').trim() !== 'Use 200K') parsedAll = false;
    }
    ok('custom input accepts 200K, 204800, and 204,800 identically as Use 200K', parsedAll, String(parsedAll));

    const reqBeforeExact = planReqs.length;
    setInput(input2, '131020');
    await waitFor(() => {
      const pill = $('#plan-ctx-opt-custom .plan-ctx-pill');
      return !!pill && pill.textContent.trim() === 'fits' && pill.classList.contains('is-ok');
    }, 1200);
    const exactLabel = (($('#plan-ctx-opt-custom .plan-ctx-custom-label') || {}).textContent || '').replace(/\s+/g, ' ').trim();
    const exactProbe = planReqs.slice(reqBeforeExact).find((r) => r.ctx === 131020);
    setInput(input2, '131,020');
    await sleep(40);
    const exactCommaLabel = (($('#plan-ctx-opt-custom .plan-ctx-custom-label') || {}).textContent || '').replace(/\s+/g, ' ').trim();
    setInput(input2, '192.5K');
    await sleep(40);
    const fracKLabel = (($('#plan-ctx-opt-custom .plan-ctx-custom-label') || {}).textContent || '').replace(/\s+/g, ' ').trim();
    setInput(input2, '131020');
    await sleep(40);
    pressKey(input2, 'Enter');
    await waitFor(() => triggerVal() === '131,020');
    fixture.lastInstanceBody = null;
    $('#model-launch').click();
    await waitFor(() => !!fixture.lastInstanceBody);
    const exactLaunchCtx = String((fixture.lastInstanceBody || {}).ctx);
    fixture.instance = Object.assign({}, savedInstance, { state: 'off', modelId: null, port: 0, processId: null });
    await waitFor(() => triggerVal() === '256K');
    ok('exact custom input 131020 stays exact without rounding, shows Use 131,020 with fits pill, and launches with exact 131020',
      exactLabel === 'Use 131,020' && exactCommaLabel === 'Use 131,020'
      && !/rounded/.test(exactLabel) && fracKLabel === 'Use 197,120'
      && !!exactProbe && exactLaunchCtx === '131020',
      JSON.stringify({ exactLabel, exactCommaLabel, fracKLabel, exactProbe, exactLaunchCtx }));

    $('#plan-ctx-trigger').click();
    await sleep(40);
    const opt240Again = $$('#plan-ctx-listbox [role="option"]').find((o) => o.dataset.ctx === '245760');
    if (opt240Again) opt240Again.click();
    await waitFor(() => triggerVal() === '240K' && $('#model-launch').disabled === false);
    $('#plan-ctx-trigger').click();
    await sleep(40);
    const input3 = $('#plan-ctx-input');

    const reqCountBad = planReqs.length;
    setInput(input3, '300000');
    await sleep(40);
    const maxStatus = $('#plan-ctx-listbox .plan-ctx-status');
    const maxMsg = maxStatus ? maxStatus.textContent.trim() : '';
    const maxNotOption = !!maxStatus && maxStatus.getAttribute('role') !== 'option' && !$('#plan-ctx-opt-custom');
    setInput(input3, '1000');
    await sleep(40);
    const minStatus = $('#plan-ctx-listbox .plan-ctx-status');
    const minMsg = minStatus ? minStatus.textContent.trim() : '';
    const minNotOption = !!minStatus && minStatus.getAttribute('role') !== 'option' && !$('#plan-ctx-opt-custom');
    let invalidClean = true;
    for (const bad of ['abc', '0']) {
      setInput(input3, bad);
      await sleep(40);
      if ($('#plan-ctx-opt-custom') || $('#plan-ctx-listbox .plan-ctx-status')) invalidClean = false;
    }
    setInput(input3, '300000');
    await sleep(500);
    pressKey(input3, 'Enter');
    await sleep(60);
    const badProbes = planReqs.slice(reqCountBad).filter((r) => r.ctx !== 245760 && r.ctx !== null);
    ok('out-of-range inputs show unselectable Max/Minimum status rows without /plan probes, and Enter ignores them',
      maxMsg === 'Max for this model is 256K' && maxNotOption
      && minMsg === 'Minimum is 4K' && minNotOption
      && invalidClean && badProbes.length === 0 && $('#plan-ctx-popover').hidden === false,
      JSON.stringify({ maxMsg, maxNotOption, minMsg, minNotOption, invalidClean, badProbes }));

    setInput(input3, '250000');
    await waitFor(() => {
      const pill = $('#plan-ctx-opt-custom .plan-ctx-pill');
      return !!pill && pill.textContent.trim() === 'too big' && pill.classList.contains('is-bad');
    }, 1200);
    const label250k = (($('#plan-ctx-opt-custom .plan-ctx-custom-label') || {}).textContent || '').replace(/\s+/g, ' ').trim();
    const pill250 = $('#plan-ctx-opt-custom .plan-ctx-pill');
    ok('typing in-range oversized 250000 yields Use 250,000 with a red too big pill from debounced /plan check',
      label250k === 'Use 250,000' && !!pill250 && pill250.textContent.trim() === 'too big' && pill250.classList.contains('is-bad'),
      JSON.stringify({ label250k, pill: pill250 && pill250.textContent }));

    pressKey(input3, 'Escape');
    await sleep(60);
    ok('Escape closes the popover, restores trigger value, and returns focus to the trigger',
      $('#plan-ctx-popover').hidden === true && triggerVal() === '240K'
      && $('#plan-ctx-trigger').getAttribute('aria-expanded') === 'false'
      && doc.activeElement === $('#plan-ctx-trigger'),
      JSON.stringify({ hidden: $('#plan-ctx-popover').hidden, val: triggerVal(),
        focusedTrigger: doc.activeElement === $('#plan-ctx-trigger') }));

    $('#plan-ctx-trigger').click();
    await sleep(40);
    setInput($('#plan-ctx-input'), '250000');
    await sleep(40);
    pressKey($('#plan-ctx-input'), 'Enter');
    await waitFor(() => $('#model-launch').disabled === true && triggerVal() === '250,000');
    ok('picking an oversized custom context (250000) shows 250,000 in red, refusal banner, and disables Launch',
      triggerVal() === '250,000'
      && $('#plan-ctx-trigger').classList.contains('is-err')
      && /Won\u2019t run/.test($('#topo-plan').textContent)
      && $('#model-launch').disabled === true,
      JSON.stringify({ val: triggerVal(), err: $('#plan-ctx-trigger').classList.contains('is-err'),
        launchDisabled: $('#model-launch').disabled }));

    const streamSwitch = () => $('#topo-plan .plan-switch input');
    streamSwitch().click();
    await waitFor(() => $('#model-launch').disabled === false);
    $('#plan-ctx-trigger').click();
    await sleep(60);
    const streamOpts = $$('#plan-ctx-listbox [role="option"]');
    const streamTexts = streamOpts.map((o) => o.textContent.replace(/\s+/g, ' ').trim());
    const savedAfterStream = streamOpts[streamOpts.length - 1];
    ok('flipping SSD streaming refreshes dots, saved tag, and red/green state in ascending order while keeping active ctxRun independent',
      triggerVal() === '250,000'
      && !$('#plan-ctx-trigger').classList.contains('is-err')
      && streamTexts.join('|') === '32K|64K|128K|192K|256K saved'
      && !!savedAfterStream && !!savedAfterStream.querySelector('.plan-ctx-dot.is-ok'),
      JSON.stringify({ val: triggerVal(), err: $('#plan-ctx-trigger').classList.contains('is-err'),
        streamTexts }));
    savedAfterStream.click();
    await waitFor(() => !$('#plan-ctx'));
    ok('picking saved 256K when SSD streaming makes saved fit clears override and hides the Context row',
      !$('#plan-ctx'), String(!!$('#plan-ctx')));
    streamSwitch().click();
    await waitFor(() => !!$('#plan-ctx') && triggerVal() === '256K');

    cfg.streamCeilingCtx = 131072;
    streamSwitch().click();
    await waitFor(() => !!$('#topo-plan .plan-switch input')
      && $('#topo-plan .plan-switch input').checked === true
      && /Won\u2019t run/.test($('#topo-plan').textContent)
      && /Even with SSD streaming/.test($('#topo-plan').textContent)
      && !!$('#plan-ctx-trigger'));
    const streamedPlanText = $('#topo-plan').textContent.replace(/\s+/g, ' ');
    const streamedTrigger = $('#plan-ctx-trigger');
    ok('when SSD streaming is on and context is still too big, Topology shows Won\u2019t run refusal, red trigger, and disabled Launch',
      /Won\u2019t run/.test(streamedPlanText)
      && /Even with SSD streaming, lower context to 128K to fit\./.test(streamedPlanText)
      && !!streamedTrigger && triggerVal() === '256K' && streamedTrigger.classList.contains('is-err')
      && $('#model-launch').disabled === true,
      JSON.stringify({ text: streamedPlanText.slice(0, 220), val: triggerVal(),
        err: streamedTrigger && streamedTrigger.classList.contains('is-err'), launchDisabled: $('#model-launch').disabled }));
    if (streamedTrigger) {
      streamedTrigger.click();
      await sleep(50);
      const opt128 = $$('#plan-ctx-listbox [role="option"]').find((o) => o.dataset.ctx === '131072');
      if (opt128) opt128.click();
    }
    await waitFor(() => $('#model-launch').disabled === false && triggerVal() === '128K');
    ok('picking fitting 128K while SSD streaming is on clears red state and enables Launch',
      $('#model-launch').disabled === false && !$('#plan-ctx-trigger').classList.contains('is-err')
      && !/Won\u2019t run/.test($('#topo-plan').textContent),
      JSON.stringify({ disabled: $('#model-launch').disabled, err: $('#plan-ctx-trigger').classList.contains('is-err') }));
    cfg.streamCeilingCtx = 262144;
    streamSwitch().click();
    await sleep(250);
    if ($('#plan-ctx-trigger')) {
      $('#plan-ctx-trigger').click();
      await sleep(50);
      const nonFitSavedHidden = !$$('#plan-ctx-listbox [role="option"]').some((o) => o.dataset.ctx === '262144');
      ok('non-fitting saved 256K is omitted from dropdown list when SSD streaming is off', nonFitSavedHidden, String(nonFitSavedHidden));
      setInput($('#plan-ctx-input'), '256K');
      await sleep(40);
      pressKey($('#plan-ctx-input'), 'Enter');
    }
    await waitFor(() => triggerVal() === '256K' && $('#model-launch').disabled === true);

    cfg.maxCtx = 196608;
    cfg.fitCeilingCtx = 131072;
    cfg.savedCtx = 196608;
    cfg.includeDupes = true;
    await sleep(600);
    if ($('#plan-ctx-trigger')) $('#plan-ctx-trigger').click();
    await sleep(60);
    const dedupeTexts = $$('#plan-ctx-listbox [role="option"]').map((o) => o.textContent.replace(/\s+/g, ' ').trim());
    ok('menu dedupes bestFit equal to a preset, strips non-fitting and above-maxCtx options, and sorts ascending',
      dedupeTexts.length === 3
      && dedupeTexts[0] === '32K'
      && dedupeTexts[1] === '64K'
      && dedupeTexts[2] === '128K best fit',
      JSON.stringify(dedupeTexts));
    pressKey($('#plan-ctx-input'), 'Escape');
    await sleep(40);

    cfg.savedCtx = 131072;
    cfg.maxCtx = 262144;
    cfg.fitCeilingCtx = 49152;
    cfg.includeDupes = true;
    await waitFor(() => triggerVal() === '128K' && $('#plan-ctx-trigger').classList.contains('is-err'));
    $('#plan-ctx-trigger').click();
    await sleep(60);
    const tightOpts = $$('#plan-ctx-listbox [role="option"]');
    const tightTexts = tightOpts.map((o) => o.textContent.replace(/\s+/g, ' ').trim());
    const tightNoBad = tightOpts.every((o) => !!o.querySelector('.plan-ctx-dot.is-ok') && !o.querySelector('.is-bad'));
    setInput($('#plan-ctx-input'), '64K');
    await waitFor(() => {
      const pill = $('#plan-ctx-opt-custom .plan-ctx-pill');
      return !!pill && pill.textContent.trim() === 'too big' && pill.classList.contains('is-bad');
    }, 1200);
    const customTooBigRow = ($('#plan-ctx-opt-custom') || {}).textContent.replace(/\s+/g, ' ').trim();
    ok('tight ceiling (saved 128K too big, bestFit 48K) lists only 32K then 48K best fit ascending while custom too-big probe shows red too big pill',
      triggerVal() === '128K'
      && $('#plan-ctx-trigger').classList.contains('is-err')
      && tightTexts.length === 2
      && tightTexts[0] === '32K'
      && tightTexts[1] === '48K best fit'
      && tightNoBad
      && customTooBigRow === 'Use 64K too big',
      JSON.stringify({ val: triggerVal(), tightTexts, tightNoBad, customTooBigRow }));
    pressKey($('#plan-ctx-input'), 'Escape');
    await sleep(40);

    cfg.savedCtx = 100000;
    cfg.maxCtx = 100000;
    cfg.fitCeilingCtx = 65536;
    cfg.includeDupes = false;
    await sleep(600);
    ok('non-1024-multiple saved context formats with commas instead of K',
      triggerVal() === '100,000'
      && /Your saved Context \(100,000\) stays the same\./.test(($('#plan-ctx .plan-ctx-tip') || {}).textContent || ''),
      JSON.stringify({ val: triggerVal(),
        tip: ($('#plan-ctx .plan-ctx-tip') || {}).textContent }));

    cfg.savedCtx = 262144;
    cfg.maxCtx = 262144;
    cfg.fitCeilingCtx = 245760;
    await sleep(600);
    const pick240 = async () => {
      $('#plan-ctx-trigger').click();
      await sleep(50);
      const opt = $$('#plan-ctx-listbox [role="option"]').find((o) => o.dataset.ctx === '245760');
      if (opt) opt.click();
      await waitFor(() => triggerVal() === '240K' && $('#model-launch').disabled === false);
    };

    await pick240();
    fixture.lastInstanceBody = null;
    fixture.lastModelsBody = null;
    $('#model-launch').click();
    await waitFor(() => !!fixture.lastInstanceBody);
    await sleep(400);
    fixture.instance = Object.assign({}, savedInstance, { state: 'off', modelId: null, port: 0, processId: null });
    await waitFor(() => triggerVal() === '256K');
    ok('launching sends ctx in POST /instance without touching POST /models, and resets ctxRun after launch',
      String((fixture.lastInstanceBody || {}).ctx) === '245760'
      && fixture.lastModelsBody === null
      && triggerVal() === '256K',
      JSON.stringify({ inst: fixture.lastInstanceBody, models: fixture.lastModelsBody, val: triggerVal() }));

    await pick240();
    if ($('#model-picker').hidden) $('#model-picker-toggle').click();
    await sleep(200);
    const altPick = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'muse-spark-small');
    if (altPick) altPick.click();
    await sleep(300);
    if ($('#model-picker').hidden) $('#model-picker-toggle').click();
    await sleep(200);
    const museAgain = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === 'muse-spark-iq2xxs');
    if (museAgain) museAgain.click();
    await waitFor(() => triggerVal() === '256K');
    ok('switching models resets ctxRun so returning does not keep the old override',
      triggerVal() === '256K', triggerVal());

    await pick240();
    setPlacement('pipeline');
    await sleep(300);
    setPlacement('single');
    await waitFor(() => triggerVal() === '256K');
    ok('changing strategy resets ctxRun',
      triggerVal() === '256K', triggerVal());

    await pick240();
    $('#tab-models').click();
    await sleep(300);
    const museTr = rowWith('muse-spark-iq2xxs');
    if (museTr) museTr.click();
    await sleep(300);
    const configValBefore = $('#config-ctx').value;
    $('#config-save').click();
    await sleep(400);
    $('#tab-topology').click();
    await waitFor(() => triggerVal() === '256K');
    ok('saving model config keeps #config-ctx on saved value and resets ctxRun',
      configValBefore === '262144' && triggerVal() === '256K',
      JSON.stringify({ configValBefore, val: triggerVal() }));

    $('#tab-bench').click();
    await sleep(400);
    ok('context combobox is hidden in the Benchmark tab', !$('#plan-ctx'), String(!!$('#plan-ctx')));
    $('#tab-topology').click();
    await waitFor(() => !!$('#plan-ctx'));

    fixture.models = Object.assign({}, fixture.models, { canControl: false });
    await sleep(600);
    ok('context combobox is hidden in read-only mode', !$('#plan-ctx'), String(!!$('#plan-ctx')));
    fixture.models = Object.assign({}, fixture.models, { canControl: true });
    await waitFor(() => !!$('#plan-ctx'));

    cfg.fitCeilingCtx = 0;
    await waitFor(() => !$('#plan-ctx') && /Turn on SSD streaming to run it from disk\./.test($('#topo-plan').textContent));
    const noCtxText = $('#topo-plan').textContent.replace(/\s+/g, ' ');
    ok('when no lower context fits, Context combobox is hidden and refusal omits context suffix',
      !$('#plan-ctx') && !/at 256K context/.test(noCtxText) && /Turn on SSD streaming to run it from disk\./.test(noCtxText),
      noCtxText.slice(0, 200));
    cfg.fitCeilingCtx = 245760;
    await waitFor(() => !!$('#plan-ctx'));

    {
      const trig = $('#plan-ctx-trigger');
      trig.click();
      await sleep(40);
      const openFocused = $('#plan-ctx-popover').hidden === false && doc.activeElement === $('#plan-ctx-input');
      const md = new win.MouseEvent('mousedown', { bubbles: true, cancelable: true });
      trig.dispatchEvent(md);
      trig.click();
      await sleep(40);
      const closedByToggle = $('#plan-ctx-popover').hidden === true
        && trig.getAttribute('aria-expanded') === 'false'
        && doc.activeElement !== $('#plan-ctx-input');
      trig.click();
      await sleep(40);
      const reopened = $('#plan-ctx-popover').hidden === false;
      const outsideTarget = $('#topo-graph') || doc.body;
      outsideTarget.dispatchEvent(new win.Event('pointerdown', { bubbles: true }));
      await sleep(40);
      const closedByPointerDown = $('#plan-ctx-popover').hidden === true
        && trig.getAttribute('aria-expanded') === 'false'
        && doc.activeElement !== $('#plan-ctx-input');
      ok('clicking trigger while open prevents mousedown focus race and closes popover cleanly, and outside pointerdown closes popover',
        openFocused && md.defaultPrevented && closedByToggle && reopened && closedByPointerDown,
        JSON.stringify({ openFocused, prevented: md.defaultPrevented, closedByToggle, reopened, closedByPointerDown }));

      if (doc.activeElement && doc.activeElement.blur) doc.activeElement.blur();
      trig.dispatchEvent(new win.Event('touchstart', { bubbles: true }));
      trig.dispatchEvent(new win.Event('touchend', { bubbles: true }));
      trig.click();
      await sleep(40);
      const touchOpenedNoFocus = $('#plan-ctx-popover').hidden === false
        && doc.activeElement !== $('#plan-ctx-input');
      trig.click();
      await sleep(40);
      const touchClosed = $('#plan-ctx-popover').hidden === true;
      trig.focus();
      pressKey(trig, 'ArrowDown');
      await sleep(40);
      const keyOpenedFocus = $('#plan-ctx-popover').hidden === false
        && doc.activeElement === $('#plan-ctx-input');
      pressKey($('#plan-ctx-input'), 'Escape');
      await sleep(40);
      ok('touch open on trigger does not auto-focus input, second tap closes popover, and keyboard open still focuses input',
        touchOpenedNoFocus && touchClosed && keyOpenedFocus,
        JSON.stringify({ touchOpenedNoFocus, touchClosed, keyOpenedFocus }));
    }

    fixture.instance = Object.assign({}, savedInstance, {
      state: 'ready', modelId: 'muse-spark-iq2xxs', ctx: 245760, port: 58847, processId: 41207, uptimeSeconds: 12,
    });
    $('#tab-models').click();
    await sleep(600);
    const museRow2 = rowWith('muse-spark-iq2xxs');
    if (museRow2) museRow2.click();
    await sleep(300);
    const runbarText = $('#models-run').textContent.replace(/\s+/g, ' ');
    ok('Models run bar displays running instance actual inst.ctx while Config drawer stays on saved row.ctx',
      /245,760/.test(runbarText) && !/262,144/.test(runbarText) && $('#config-ctx').value === '262144',
      JSON.stringify({ runbarText, configCtx: $('#config-ctx').value }));
  } finally {
    fixture.planOverride = savedOverride;
    fixture.models = savedModels;
    fixture.host = savedHost;
    fixture.instance = savedInstance;
    $('#tab-topology').click();
    await sleep(400);
  }
}

async function modelUpdateSuite() {
  if (LIVE) return;
  console.log('\n== Model update badges, launch dialog, and switch ==');
  const savedModels = JSON.parse(JSON.stringify(fixture.models));
  const savedCatalog = JSON.parse(JSON.stringify(fixture.catalog));
  const savedDl = JSON.parse(JSON.stringify(fixture.dl));
  const savedInst = JSON.parse(JSON.stringify(fixture.instance));
  const savedPeers = JSON.parse(JSON.stringify(fixture.peers));
  const pickModel = async (id) => {
    $('#model-picker-toggle').dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
    await sleep(150);
    const item = $$('#model-picker-list .picker-row').find((r) => r.dataset.id === id);
    if (item) item.click();
    await sleep(250);
  };
  try {
    try { win.localStorage.removeItem('ds4-model-update-prompt-v1'); } catch (e) {}
    fixture.peers = { peers: [] };
    const updAlongside = {
      state: 'download',
      targetId: 'ds41f-q2',
      currentFile: 'DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf',
      currentBytes: 365713686528,
      currentSliced: false,
      currentOnPeer: false,
      newFile: 'DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf',
      newBytes: 365713686528,
      joinBytes: 0,
      freeBytes: 800000000000,
      needBytes: 365713686528,
      spaceMode: 'alongside',
      companionUpdate: false,
      supportUpdate: true,
    };
    fixture.instance = Object.assign({}, savedInst, { state: 'off', modelId: '' });
    const baseModels = JSON.parse(JSON.stringify(savedModels));
    baseModels.models.forEach((m) => { m.running = false; });
    baseModels.models = baseModels.models.filter((m) => m.id !== 'ds41f-q2').concat([{
      id: 'ds41f-q2',
      streamsOffered: true,
      model: '/Volumes/Models/gguf/DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf',
      ctx: 65536,
      running: false,
      onDisk: true,
      updateAvailable: Object.assign({}, updAlongside),
      gguf: { readable: true, arch: 'deepseek41', name: 'DeepSeek V4.1 Flash', blockCount: 61, contextLength: 163840, fileBytes: 23622320128, ds4Family: true },
    }]);
    const baseCatalog = JSON.parse(JSON.stringify(savedCatalog));
    const catDs = baseCatalog.items.find((i) => i.id === 'ds41f-q2');
    if (catDs) {
      catDs.present = false;
      catDs.weightsPresent = false;
      catDs.updateAvailable = Object.assign({}, updAlongside);
    } else {
      baseCatalog.items.push({
        id: 'ds41f-q2', label: 'DeepSeek V4.1 Flash', packageName: 'DeepSeek V4.1 Flash',
        quant: 'Q2', size: '340.6 GiB', repo: 'jucee/DeepSeek-V4.1-Flash-GGUF',
        path: '/Volumes/Models/gguf/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf',
        runnable: true, present: false, weightsPresent: false, canSplit: true, bytes: null,
        rank: 4, residentBytes: 162951069696, fileBytes: 365713686528, joinBytes: 0,
        files: ['DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf'],
        updateAvailable: Object.assign({}, updAlongside),
      });
    }
    fixture.models = baseModels;
    fixture.catalog = baseCatalog;
    const savedBuildStart = fixture.localBuild;
    fixture.localBuild = Object.assign({}, savedBuildStart, { git: 'model-update-start-build' });
    $('#tab-models').click();
    await sleep(900);
    fixture.localBuild = savedBuildStart;
    if ($('#models-installed-toggle')) $('#models-installed-toggle').click();
    await sleep(500);

    const instRow = rowWith('ds41f-q2');
    const instBadge = instRow && instRow.querySelector('.model-update-badge');
    const instMeta = instRow && instRow.querySelector('.model-meta');
    ok('Installed row displays Newer version badge for outdated model',
      !!instBadge && /Newer version/.test(instBadge.textContent),
      JSON.stringify({ hasRow: !!instRow, badge: instBadge && instBadge.textContent }));
    ok('Installed row meta surfaces checkpoint tag 1017 from on-disk filename',
      !!instMeta && /\b1017\b/.test(instMeta.textContent),
      JSON.stringify({ meta: instMeta && instMeta.textContent }));
    $('#model-picker-toggle').click();
    await sleep(300);
    const pickRow1017 = $('#model-picker-list') && $('#model-picker-list').querySelector('.picker-row[data-id="ds41f-q2"]');
    const pickMeta1017 = pickRow1017 && pickRow1017.querySelector('.picker-meta');
    ok('Top-bar picker meta surfaces checkpoint tag 1017 from on-disk filename',
      !!pickMeta1017 && /\b1017\b/.test(pickMeta1017.textContent),
      JSON.stringify({ pickMeta: pickMeta1017 && pickMeta1017.textContent }));
    $('#model-picker-toggle').click();
    await sleep(200);
    const instBadgeNow = rowWith('ds41f-q2') && rowWith('ds41f-q2').querySelector('.model-update-badge');

    if (instBadgeNow) instBadgeNow.click();
    await sleep(500);
    const dlRow = $('#models-fetch-list') && $('#models-fetch-list').querySelector('.dl-variant[data-variant="ds41f-q2"]');
    const dlBadge = dlRow && dlRow.querySelector('.model-update-badge');
    const dlBtn = dlRow && dlRow.querySelector('.dl-tier-act button');
    const dlNote = dlRow && dlRow.querySelector('.dl-update-note');
    ok('Clicking Installed badge opens Downloads with single row, Newer version badge, and Update button',
      !$('#models-fetch').hidden && !!dlBadge && !!dlBtn && dlBtn.textContent === 'Update'
        && !!dlNote && /Replaces the older version/.test(dlNote.textContent),
      JSON.stringify({ fetchHidden: $('#models-fetch').hidden, dlBtn: dlBtn && dlBtn.textContent, dlNote: dlNote && dlNote.textContent }));

    await pickModel('ds41f-q2');
    $('#model-launch').click();
    await sleep(300);

    const dlg = $('#model-update-dialog');
    const goBtn = $('#model-update-go');
    const laterBtn = $('#model-update-later');
    const closeBtn = $('#model-update-close');
    const compareEl = $('#model-update-compare');
    const curEl = $('#model-update-cur');
    const newEl = $('#model-update-new');
    const keepWrap = $('#model-update-keep-wrap');
    const keepBox = $('#model-update-keep');
    const skipWrap = $('#model-update-skip-wrap');
    const skipBox = $('#model-update-skip');
    const spaceEl = $('#model-update-space');
    ok('Launch opens update dialog with comparison card, unchecked Keep old, Launch current, Update & launch, and close button',
      dlg && dlg.open && goBtn.textContent === 'Update & launch' && goBtn.classList.contains('btn-primary')
        && !compareEl.hidden && /\b1017\b/.test(curEl.textContent) && /\b1214\b/.test(newEl.textContent)
        && !keepWrap.hidden && !keepBox.checked && laterBtn.textContent === 'Launch current'
        && !laterBtn.disabled && !laterBtn.classList.contains('btn-primary') && !!closeBtn
        && spaceEl.hidden,
      JSON.stringify({
        open: dlg && dlg.open, go: goBtn && goBtn.textContent, goPrimary: goBtn && goBtn.classList.contains('btn-primary'),
        later: laterBtn && laterBtn.textContent, laterDisabled: laterBtn && laterBtn.disabled,
        cur: curEl && curEl.textContent, next: newEl && newEl.textContent,
        keepHidden: keepWrap && keepWrap.hidden, keepChecked: keepBox && keepBox.checked,
        spaceHidden: spaceEl && spaceEl.hidden, space: spaceEl && spaceEl.textContent,
      }));

    keepBox.checked = true;
    keepBox.dispatchEvent(new win.Event('change', { bubbles: true }));
    const keepStateOk = spaceEl.hidden
      && skipBox.disabled && skipWrap.classList.contains('is-dim')
      && laterBtn.disabled && !goBtn.disabled && goBtn.classList.contains('btn-primary');
    keepBox.checked = false;
    keepBox.dispatchEvent(new win.Event('change', { bubbles: true }));
    const keepRestoredOk = spaceEl.hidden
      && !skipBox.disabled && !skipWrap.classList.contains('is-dim')
      && !laterBtn.disabled && !goBtn.disabled && goBtn.classList.contains('btn-primary');
    ok('Checking Keep old file disables Launch current + Don\u2019t ask again while keeping space note hidden',
      keepStateOk && keepRestoredOk,
      JSON.stringify({ keepStateOk, keepRestoredOk, spaceHidden: spaceEl && spaceEl.hidden }));

    skipBox.checked = true;
    skipBox.dispatchEvent(new win.Event('change', { bubbles: true }));
    const skipStateOk = keepBox.disabled && keepWrap.classList.contains('is-dim')
      && goBtn.disabled && !goBtn.classList.contains('btn-primary')
      && !laterBtn.disabled && laterBtn.classList.contains('btn-primary')
      && laterBtn.textContent === 'Launch current';
    skipBox.checked = false;
    skipBox.dispatchEvent(new win.Event('change', { bubbles: true }));
    const skipRestoredOk = !keepBox.disabled && !keepWrap.classList.contains('is-dim')
      && !goBtn.disabled && goBtn.classList.contains('btn-primary')
      && !laterBtn.disabled && !laterBtn.classList.contains('btn-primary')
      && laterBtn.textContent === 'Launch current';
    ok('Checking Don\u2019t ask again dims Keep old + Update and promotes Launch current to primary',
      skipStateOk && skipRestoredOk,
      JSON.stringify({ skipStateOk, skipRestoredOk }));

    closeBtn.click();
    await sleep(200);
    const closedClean = !dlg.open && fixture.instance.state === 'off'
      && !win.localStorage.getItem('ds4-model-update-prompt-v1');
    ok('Close button dismisses update dialog without launching or recording snooze',
      closedClean,
      JSON.stringify({ open: dlg.open, instState: fixture.instance.state, stored: win.localStorage.getItem('ds4-model-update-prompt-v1') }));

    $('#model-launch').click();
    await sleep(300);
    laterBtn.click();
    await sleep(600);
    const snoozeRaw = JSON.parse(win.localStorage.getItem('ds4-model-update-prompt-v1') || '{}');
    const snoozeKey = 'ds41f-q2:DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf';
    const snoozeEntry = snoozeRaw[snoozeKey];
    const snoozeDays = snoozeEntry ? (snoozeEntry.until - Date.now()) / 86400000 : 0;
    ok('Launch current closes dialog, records ~3-day first snooze, and launches current model',
      !dlg.open && snoozeEntry && snoozeEntry.count === 1 && snoozeDays > 2.8 && snoozeDays < 3.1,
      JSON.stringify({ open: dlg.open, snoozeEntry, snoozeDays }));

    snoozeRaw[snoozeKey] = { count: 1, until: Date.now() - 1000, skip: false };
    win.localStorage.setItem('ds4-model-update-prompt-v1', JSON.stringify(snoozeRaw));
    fixture.instance = Object.assign({}, savedInst, { state: 'off', modelId: '' });
    fixture.models.models.find((m) => m.id === 'ds41f-q2').running = false;
    $('#tab-models').click();
    await sleep(900);
    $('#model-launch').click();
    await sleep(300);
    const reopenedAfterExpiry = dlg.open;
    if (dlg.open) laterBtn.click();
    await sleep(500);
    const snoozeRaw2 = JSON.parse(win.localStorage.getItem('ds4-model-update-prompt-v1') || '{}');
    const snoozeDays2 = snoozeRaw2[snoozeKey] ? (snoozeRaw2[snoozeKey].until - Date.now()) / 86400000 : 0;
    ok('Second Launch current escalates snooze to ~7 days',
      reopenedAfterExpiry && snoozeRaw2[snoozeKey]?.count === 2 && snoozeDays2 > 6.8 && snoozeDays2 < 7.1,
      JSON.stringify({ reopenedAfterExpiry, btnText: $('#model-launch').textContent, btnDisabled: $('#model-launch').disabled, picked: $('#model-picker-label').textContent, entry: snoozeRaw2[snoozeKey], snoozeDays2 }));

    win.localStorage.removeItem('ds4-model-update-prompt-v1');
    const updTight = Object.assign({}, updAlongside, { freeBytes: 150000000000, spaceMode: 'replace_first' });
    fixture.models.models.find((m) => m.id === 'ds41f-q2').running = false;
    fixture.models.models.find((m) => m.id === 'ds41f-q2').updateAvailable = updTight;
    fixture.catalog.items.find((i) => i.id === 'ds41f-q2').updateAvailable = updTight;
    fixture.instance = Object.assign({}, savedInst, { state: 'off', modelId: '' });
    fixture.lastDownloadBody = null;
    $('#tab-models').click();
    await sleep(900);
    $('#model-launch').click();
    await sleep(300);
    const replaceLabelOk = dlg.open && goBtn.textContent === 'Replace & launch' && keepWrap.hidden
      && /removes the old file first/i.test($('#model-update-space').textContent);
    fixture.dlHold = true;
    goBtn.click();
    await sleep(600);
    const sentBefore = fixture.lastDownloadBody && fixture.lastDownloadBody.id === 'ds41f-q2'
      && fixture.lastDownloadBody.replaceOld === 'before';
    $('#tab-chat').click();
    await sleep(500);
    const bannerEl = $('#banner');
    const bannerShowsDl = bannerEl && !bannerEl.hidden && /Downloading/.test(bannerEl.textContent)
      && /will launch when ready/.test(bannerEl.textContent);
    ok('Replace & launch closes dialog, sends replaceOld=before, and shows active download banner on other tabs',
      replaceLabelOk && !dlg.open && sentBefore && bannerShowsDl,
      JSON.stringify({ replaceLabelOk, open: dlg.open, body: fixture.lastDownloadBody, banner: bannerEl && bannerEl.textContent }));

    fixture.dlHold = false;
    fixture.models.models.find((m) => m.id === 'ds41f-q2').updateAvailable = null;
    fixture.catalog.items.find((i) => i.id === 'ds41f-q2').updateAvailable = null;
    fixture.dl = Object.assign({}, fixture.dl, { active: false, state: 'complete', stage: 'complete', registered: true, id: 'ds41f-q2', percent: 100 });
    await sleep(1600);
    ok('Completing update download auto-launches the updated model',
      fixture.instance && fixture.instance.modelId === 'ds41f-q2',
      JSON.stringify({ modelId: fixture.instance && fixture.instance.modelId, state: fixture.instance && fixture.instance.state, lastInst: fixture.lastInstanceBody, banner: $('#banner') && $('#banner').textContent, dl: fixture.dl }));

    const updShort = Object.assign({}, updAlongside, { freeBytes: 1000000000, currentBytes: 1000000000, spaceMode: 'insufficient' });
    fixture.instance = Object.assign({}, savedInst, { state: 'off', modelId: '' });
    fixture.models.models.find((m) => m.id === 'ds41f-q2').running = false;
    fixture.models.models.find((m) => m.id === 'ds41f-q2').updateAvailable = updShort;
    $('#tab-models').click();
    await sleep(900);
    $('#model-launch').click();
    await sleep(300);
    const insuffOk = dlg.open && goBtn.disabled && !goBtn.classList.contains('btn-primary')
      && laterBtn.classList.contains('btn-primary')
      && /Not enough free disk space/i.test($('#model-update-space').textContent);
    skipBox.checked = true;
    skipBox.dispatchEvent(new win.Event('change', { bubbles: true }));
    skipBox.checked = false;
    skipBox.dispatchEvent(new win.Event('change', { bubbles: true }));
    const insuffStaysDisabled = goBtn.disabled && !goBtn.classList.contains('btn-primary')
      && laterBtn.classList.contains('btn-primary');
    if (dlg.open) dlg.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
    await sleep(250);
    ok('Insufficient space disables Update button, promotes Launch current, and backdrop click closes without launching',
      insuffOk && insuffStaysDisabled && !dlg.open && fixture.instance.state === 'off',
      JSON.stringify({ insuffOk, insuffStaysDisabled, open: dlg.open, instState: fixture.instance.state }));

    const savedHostSplit = fixture.host ? JSON.parse(JSON.stringify(fixture.host)) : undefined;
    const savedPeersSplit = fixture.peers ? JSON.parse(JSON.stringify(fixture.peers)) : null;
    const GIB_UPD = 1073741824;
    fixture.host = Object.assign({}, fixture.host || {}, {
      diskFreeBytes: 300 * GIB_UPD,
      modelsDiskFreeBytes: 300 * GIB_UPD,
      modelsDiskFloorBytes: 20 * GIB_UPD,
    });
    fixture.peers = {
      peers: [{
        id: 'studio-b', nodeId: 'studio-b', name: 'Studio B', host: '10.0.0.2', port: 18080,
        self: false, offline: false,
        probe: {
          answered: true,
          supervisor: {
            host: {
              memoryPhysicalBytes: 256 * GIB_UPD, memoryAvailableBytes: 220 * GIB_UPD,
              gpuBudgetBytes: 200 * GIB_UPD,
              diskFreeBytes: 280 * GIB_UPD, modelsDiskFreeBytes: 280 * GIB_UPD, modelsDiskFloorBytes: 0,
            },
          },
        },
      }],
    };
    const savedBuildDp = fixture.localBuild;
    fixture.localBuild = Object.assign({}, savedBuildDp, { git: 'split-upd-refresh-build' });
    await sleep(1500);
    fixture.localBuild = savedBuildDp;
    $('#model-launch').click();
    await sleep(300);
    const splitUpdOk = dlg.open && !goBtn.disabled && /Splits the download across your Macs/i.test($('#model-update-space').textContent);
    if (dlg.open) dlg.dispatchEvent(new win.MouseEvent('click', { bubbles: true }));
    await sleep(250);
    if (savedHostSplit === undefined) delete fixture.host;
    else fixture.host = savedHostSplit;
    fixture.peers = savedPeersSplit;
    ok('Cluster split placement keeps Update enabled when single-Mac spaceMode is insufficient',
      splitUpdOk && !dlg.open,
      JSON.stringify({ splitUpdOk, open: dlg.open, spaceText: $('#model-update-space') && $('#model-update-space').textContent }));

    const updSwitch = Object.assign({}, updAlongside, { state: 'switch' });
    fixture.models.models.find((m) => m.id === 'ds41f-q2').updateAvailable = updSwitch;
    fixture.catalog.items.find((i) => i.id === 'ds41f-q2').updateAvailable = updSwitch;
    fixture.lastSwitchBody = null;
    const savedBuild = fixture.localBuild;
    fixture.localBuild = Object.assign({}, savedBuild, { git: 'switch-refresh-build' });
    await sleep(900);
    fixture.localBuild = savedBuild;
    if ($('#models-fetch-toggle')) $('#models-fetch-toggle').click();
    await sleep(900);
    const swBtn = $('#models-fetch-list .dl-variant[data-variant="ds41f-q2"] .dl-tier-act button');
    const swBtnOk = !!swBtn && swBtn.textContent === 'Switch';
    if (swBtn) swBtn.click();
    await sleep(300);
    keepBox.checked = true;
    keepBox.dispatchEvent(new win.Event('change', { bubbles: true }));
    const directCancelStaysEnabled = !laterBtn.disabled && laterBtn.textContent === 'Cancel';
    keepBox.checked = false;
    keepBox.dispatchEvent(new win.Event('change', { bubbles: true }));
    const swDlgOk = dlg.open && goBtn.textContent === 'Switch' && goBtn.classList.contains('btn-primary')
      && directCancelStaysEnabled && $('#model-update-skip-wrap').hidden;
    if (dlg.open) goBtn.click();
    await sleep(500);
    ok('Switch state renders Switch button and calls POST /models/switch with removeOld',
      swBtnOk && swDlgOk && fixture.lastSwitchBody && fixture.lastSwitchBody.id === 'ds41f-q2'
        && fixture.lastSwitchBody.removeOld === true,
      JSON.stringify({ swBtnOk, swDlgOk, body: fixture.lastSwitchBody }));
  } finally {
    fixture.dlHold = false;
    try { win.localStorage.removeItem('ds4-model-update-prompt-v1'); } catch (e) {}
    fixture.models = savedModels;
    fixture.catalog = savedCatalog;
    fixture.dl = savedDl;
    fixture.instance = savedInst;
    fixture.peers = savedPeers;
    fixture.lastDownloadBody = null;
    fixture.lastSwitchBody = null;
    $('#tab-models').click();
    await until(() => !rowWith('ds41f-q2') && !!rowWith('deepseek-v4-flash'), 4000);
    await pickModel(savedInst && savedInst.modelId ? savedInst.modelId : 'deepseek-v4-flash');
    $('#tab-topology').click();
    await sleep(400);
  }
}

function mainSuites() {
  return [
    LEGACY ? ['legacy', legacySuite]
      : PLAIN ? ['plain', plainSuite]
      : READONLY ? ['readonly', readonlySuite]
      : ['supervisor', supervisorSuite],
    ['chromenav', chromeNavSuite],
    ['blends', blendsSuite],
    ['wizard', wizardSuite],
    ['setup', setupSuite],
    ['login', loginSuite],
    ['port', portSuite],
    ['peers', peersSuite],
    ['topology', topologySuite],
    ['context-combobox', contextComboboxSuite],
    ['update', updateDirectionSuite],
    ['model-update', modelUpdateSuite],
    ['transfers', transfersSuite],
    ['bench', benchSuite],
    ['bench-score', benchScoreSuite],
    ['metrics', metricsSuite],
    ['requests', requestsSuite],
    ['logs', logsSuite],
    ['css', cssVariablesSuite],
    ['rail', railSuite],
  ];
}

function jobsWanted() {
  const at = process.argv.indexOf('--jobs');
  const inline = process.argv.find((a) => a.startsWith('--jobs='));
  const given = !!inline || at >= 0;
  const text = inline ? inline.slice('--jobs='.length)
    : at >= 0 ? process.argv[at + 1] : process.env.CONSOLE_TEST_JOBS;
  const whole = MODE === '--fixtures' && !ONLY.length && !EXACT.length;
  if (given && (text === undefined || text === '' || text.startsWith('--'))) {
    console.error('console ui: --jobs wants a whole number from 1 up');
    process.exit(2);
  }
  if (text === undefined || text === '') return whole ? 4 : 1;
  const n = Number(text);
  if (!Number.isInteger(n) || n < 1) {
    console.error('console ui: --jobs wants a whole number from 1 up, not ' + JSON.stringify(text));
    process.exit(2);
  }
  if (n > 1 && !whole) {
    console.log('(--jobs ' + n + ' splits only a whole --fixtures run; this one runs in one process)');
    return 1;
  }
  return n;
}

const SUITE_SECONDS = {
  supervisor: 26, chromenav: 1, blends: 6, wizard: 8, setup: 2, login: 2, port: 1, peers: 36, topology: 59,
  'context-combobox': 4, update: 1, 'model-update': 2, transfers: 5, bench: 17, 'bench-score': 4,
  metrics: 2, requests: 1, logs: 2, css: 1, rail: 1,
};

function splitSuites(names, n) {
  const w = names.map((name) => SUITE_SECONDS[name] || 10);
  const k = Math.min(n, names.length);
  const sum = (a, b) => w.slice(a, b).reduce((s, x) => s + x, 0);
  const best = Array.from({ length: k + 1 }, () => new Array(names.length + 1).fill(Infinity));
  const cut = Array.from({ length: k + 1 }, () => new Array(names.length + 1).fill(0));
  best[0][0] = 0;
  for (let j = 1; j <= k; j++) {
    for (let i = j; i <= names.length; i++) {
      for (let c = j - 1; c < i; c++) {
        const load = Math.max(best[j - 1][c], sum(c, i));
        if (load < best[j][i]) { best[j][i] = load; cut[j][i] = c; }
      }
    }
  }
  const shards = [];
  for (let j = k, i = names.length; j > 0; i = cut[j][i], j--) shards.unshift(names.slice(cut[j][i], i));
  return shards;
}

function readDialogs(file) {
  try { return JSON.parse(fs.readFileSync(file, 'utf8')); } catch (e) { return null; }
}

async function runSharded(jobs) {
  const { spawn, spawnSync } = require('child_process');
  const env = Object.assign({}, process.env);
  if (!env.DS4_PLANNER_BIN) {
    const sup = path.join(__dirname, '..', 'supervisor');
    const made = spawnSync('make', ['-s', '-C', sup], { stdio: ['ignore', 2, 2] });
    if (made.status !== 0) {
      console.error('console ui: the supervisor did not build');
      process.exit(2);
    }
    env.DS4_PLANNER_BIN = path.join(sup, 'jucee-supervisor');
  }
  const tmp = fs.mkdtempSync(path.join(require('os').tmpdir(), 'ds4-console-shards.'));
  for (const f of fs.existsSync(path.join(__dirname, 'out')) ? fs.readdirSync(path.join(__dirname, 'out')) : []) {
    if (/^console-fixtures-shard.*\.log$/.test(f)) fs.rmSync(path.join(__dirname, 'out', f), { force: true });
  }
  const shards = splitSuites(mainSuites().map(([name]) => name), jobs);
  const children = new Set();
  const stop = (code) => {
    for (const c of children) { try { c.kill('SIGTERM'); } catch (e) { } }
    try { fs.rmSync(tmp, { recursive: true, force: true }); } catch (e) { }
    process.exit(code);
  };
  process.on('SIGINT', () => stop(130));
  process.on('SIGTERM', () => stop(143));
  const t0 = Date.now();
  console.log('against the ?mock=1 fixtures, in ' + shards.length + ' processes at once');
  const results = await Promise.all(shards.map((suites, i) => new Promise((resolve) => {
    const label = 'shard ' + (i + 1) + '/' + shards.length;
    const record = path.join(tmp, 'record' + i);
    const dialogs = path.join(tmp, 'dialogs' + i + '.json');
    const child = spawn(process.execPath, [__filename, '--fixtures', '--jobs', '1'], {
      env: Object.assign({}, env, {
        CONSOLE_TEST_SUITES: suites.join(','), CONSOLE_TEST_DIALOGS: dialogs, CONSOLE_UI_RECORD: record,
      }),
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    children.add(child);
    let out = '';
    child.stdout.on('data', (c) => { out += c; });
    child.stderr.on('data', (c) => { out += c; });
    const started = Date.now();
    child.on('close', (code, signal) => {
      children.delete(child);
      const m = [...out.matchAll(/^(\d+) passed, (\d+) failed$/gm)].pop();
      const r = {
        label, suites, out, code: code === null ? 1 : code, signal,
        pass: m ? Number(m[1]) : 0, fail: m ? Number(m[2]) : 0,
        secs: (Date.now() - started) / 1000,
        record: fs.existsSync(record) ? fs.readFileSync(record, 'utf8') : '',
        dialogs: readDialogs(dialogs),
      };
      if (r.code !== 0 && !r.fail) r.fail = 1;
      console.log('  ' + label + '  ' + String(r.pass).padStart(4) + ' passed, ' + r.fail + ' failed  '
        + r.secs.toFixed(1) + 's  ' + (r.code === 0 ? 'ok' : 'FAILED (' + (signal || 'exit ' + code) + ')')
        + '  [' + suites.join(', ') + ']');
      resolve(r);
    });
  })));

  const recordFile = process.env.CONSOLE_UI_RECORD;
  for (const r of results) {
    pass += r.pass;
    fail += r.fail;
    if (recordFile && r.code !== 0) {
      fs.appendFileSync(recordFile, r.record || r.suites.map((s) => 'fixtures ' + s + '\n').join(''));
    }
    if (r.code === 0) continue;
    const keep = path.join(__dirname, 'out', 'console-fixtures-shard' + r.label.replace(/\D+/g, '-').replace(/^-|-$/g, '') + '.log');
    try { fs.mkdirSync(path.dirname(keep), { recursive: true }); fs.writeFileSync(keep, r.out); } catch (e) { }
    console.log('\n==== ' + r.label + ' failed; its whole output: ' + keep);
    let section = '', shown = '';
    for (const line of r.out.split('\n')) {
      if (/^== .* ==$/.test(line)) section = line;
      else if (/^  FAIL  |^harness failed/.test(line)) {
        if (section !== shown) { console.log(section); shown = section; }
        console.log(line);
      }
    }
    console.log('---- its last lines:\n' + r.out.trimEnd().split('\n').slice(-15).join('\n'));
  }
  const seen = results.filter((r) => r.dialogs);
  if (seen.length === results.length) checkDialogOpens([].concat(...seen.map((r) => r.dialogs)));
  try { fs.rmSync(tmp, { recursive: true, force: true }); } catch (e) { }
  console.log('\n(' + shards.length + ' processes, ' + ((Date.now() - t0) / 1000).toFixed(1) + 's wall)');
  finish();
}

(async () => {
  const jobs = jobsWanted();
  if (jobs > 1) return runSharded(jobs);
  process.on('SIGINT', () => process.exit(130));
  process.on('SIGTERM', () => process.exit(143));
  if (!LIVE) await startPlanner();
  await boot();
  console.log(LEGACY ? 'against a server without the contract at ' + LIVE
    : PLAIN ? 'against a plain server at ' + LIVE
    : (LIVE ? 'against the supervisor at ' + LIVE : 'against the ?mock=1 fixtures'));
  if (NOMODEL) {
    await run('idle', idleMachineSuite);
    await run('peers', peersSuite);
    await run('update', updateDirectionSuite);
    dialogOpensSuite();
    finish();
  }
  for (const [name, suiteFn] of mainSuites()) await run(name, suiteFn);
  dialogOpensSuite();
  finish();
})().catch((e) => { console.error('harness failed:', e); recordFailed(['*']); process.exit(2); });
